//! WebP encode and decode through libwebp. FFI `unsafe` is confined to this module.

#![expect(
    clippy::little_endian_bytes,
    reason = "RIFF container specifies little-endian byte order"
)]

use std::marker::PhantomData;
use std::ptr;
use std::time::Duration;

use image::metadata::Orientation;
use libwebp_sys::VP8StatusCode;
use libwebp_sys::WEBP_CSP_MODE;
use libwebp_sys::WebPAnimDecoder;
use libwebp_sys::WebPBitstreamFeatures;
use libwebp_sys::WebPDecoderConfig;

use crate::image::pixels;
use crate::image::pixels::Format;
use crate::image::pixels::Image;
use crate::image::pixels::Subsampling;

/// `features.format` value for lossy VP8 bitstreams (`decode.h`).
const WEBP_FORMAT_LOSSY: i32 = 1;

pub(super) fn decode(
    bytes: &[u8],
    max_threads: usize,
) -> anyhow::Result<Image> {
    let (features, dims) = read_features(bytes)?;
    let orientation = exif_orientation(bytes);
    let use_threads = max_threads > 1;

    if features.has_animation != 0 {
        return decode_animated_first_frame(
            bytes,
            orientation,
            use_threads,
        );
    }
    if features.format == WEBP_FORMAT_LOSSY && features.has_alpha == 0 {
        return decode_yuv(bytes, dims, orientation, use_threads);
    }
    decode_rgba(bytes, dims, orientation, use_threads)
}

fn rgba_stride(width: u32) -> anyhow::Result<i32> {
    let bytes_per_pixel = u32::try_from(pixels::RGBA_BYTES_PER_PIXEL)?;
    let stride = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| anyhow::anyhow!("webp: stride overflows u32"))?;
    Ok(i32::try_from(stride)?)
}

pub fn encode_rgba(
    dims: (u32, u32),
    rgba: &[u8],
    quality: f32,
) -> anyhow::Result<Vec<u8>> {
    use std::mem::DropGuard;
    use std::mem::MaybeUninit;
    use std::slice;

    use libwebp_sys::WebPConfig;
    use libwebp_sys::WebPEncode;
    use libwebp_sys::WebPMemoryWrite;
    use libwebp_sys::WebPMemoryWriter;
    use libwebp_sys::WebPMemoryWriterClear;
    use libwebp_sys::WebPMemoryWriterInit;
    use libwebp_sys::WebPPicture;
    use libwebp_sys::WebPPictureFree;
    use libwebp_sys::WebPPictureImportRGBA;
    use libwebp_sys::WebPPreset;
    use libwebp_sys::WebPValidateConfig;

    const FAST_ENCODE_METHOD: i32 = 1;

    let expected_bytes = pixels::rgba_byte_len(dims.0, dims.1)?;
    if rgba.len() != expected_bytes {
        anyhow::bail!("webp: unexpected rgba buffer size");
    }
    let stride = rgba_stride(dims.0)?;
    let width = i32::try_from(dims.0)?;
    let height = i32::try_from(dims.1)?;

    let mut config = WebPConfig::new_with_preset(
        WebPPreset::WEBP_PRESET_DEFAULT,
        quality,
    )
    .map_err(|()| anyhow::anyhow!("webp: config init failed"))?;
    config.method = FAST_ENCODE_METHOD;
    // SAFETY: `config` was initialized by `WebPConfig::new_with_preset`.
    if unsafe { WebPValidateConfig(&raw const config) } == 0 {
        anyhow::bail!("webp: invalid encode config");
    }

    let mut uninit_writer = MaybeUninit::<WebPMemoryWriter>::uninit();
    // SAFETY: `uninit_writer` is valid aligned storage for `WebPMemoryWriter`.
    unsafe {
        WebPMemoryWriterInit(uninit_writer.as_mut_ptr());
    }
    // SAFETY: `WebPMemoryWriterInit` initialized every field.
    let mut writer = DropGuard::new(
        unsafe { uninit_writer.assume_init() },
        |mut writer| {
            // SAFETY: initialized by `WebPMemoryWriterInit` and cleared once.
            unsafe {
                WebPMemoryWriterClear(&raw mut writer);
            }
        },
    );

    // Drop `picture` before `writer` because `picture.custom_ptr` points to `writer`.
    let mut picture = DropGuard::new(
        WebPPicture::new()
            .map_err(|()| anyhow::anyhow!("webp: picture init failed"))?,
        |mut picture| {
            // SAFETY: initialized by `WebPPicture::new` and freed once.
            unsafe {
                WebPPictureFree(&raw mut picture);
            }
        },
    );
    picture.width = width;
    picture.height = height;
    // SAFETY: `picture` is initialized and `rgba` holds `width * height * 4` bytes.
    if unsafe {
        WebPPictureImportRGBA(&raw mut *picture, rgba.as_ptr(), stride)
    } == 0
    {
        anyhow::bail!("webp: picture import failed");
    }
    picture.writer = Some(WebPMemoryWrite);
    picture.custom_ptr = (&raw mut *writer).cast();

    // SAFETY: `config`, `picture`, and `writer` are live for the call.
    let encoded_ok =
        unsafe { WebPEncode(&raw const config, &raw mut *picture) } != 0;
    if !encoded_ok || writer.mem.is_null() || writer.size == 0 {
        anyhow::bail!("webp: encode failed");
    }
    // SAFETY: `WebPEncode` succeeded with a non-null buffer of `writer.size` bytes.
    Ok(unsafe { slice::from_raw_parts(writer.mem, writer.size) }.to_vec())
}

fn dims(bytes: &[u8]) -> anyhow::Result<(u32, u32)> {
    use libwebp_sys::WebPGetInfo;

    let mut raw_width = 0_i32;
    let mut raw_height = 0_i32;
    // SAFETY: `bytes` is live and both dimension out-pointers are valid.
    let header_ok = unsafe {
        WebPGetInfo(
            bytes.as_ptr(),
            bytes.len(),
            &raw mut raw_width,
            &raw mut raw_height,
        )
    };
    if header_ok == 0 {
        anyhow::bail!("webp: invalid header");
    }
    let (Ok(width), Ok(height)) =
        (u32::try_from(raw_width), u32::try_from(raw_height))
    else {
        anyhow::bail!("webp: bad dimensions");
    };
    if width == 0 || height == 0 {
        anyhow::bail!("webp: bad dimensions");
    }
    Ok((width, height))
}

pub fn decode_rgba_bounded(
    bytes: &[u8],
    max_edge: u32,
) -> anyhow::Result<((u32, u32), Vec<u8>)> {
    use libwebp_sys::WebPDecodeRGBAInto;

    let (width, height) = dims(bytes)?;
    if width > max_edge || height > max_edge {
        anyhow::bail!("webp: dimensions exceed limit");
    }

    let byte_len = pixels::rgba_byte_len(width, height)?;
    let stride = rgba_stride(width)?;
    let mut rgba = vec![0_u8; byte_len];
    // SAFETY: `bytes` is live and `rgba` has `byte_len` bytes matching `width * height * 4`.
    let decoded_pointer = unsafe {
        WebPDecodeRGBAInto(
            bytes.as_ptr(),
            bytes.len(),
            rgba.as_mut_ptr(),
            rgba.len(),
            stride,
        )
    };
    if decoded_pointer.is_null() {
        anyhow::bail!("webp: decode failed");
    }
    Ok(((width, height), rgba))
}

fn read_features(
    bytes: &[u8],
) -> anyhow::Result<(WebPBitstreamFeatures, (u32, u32))> {
    use libwebp_sys::WebPGetFeatures;

    let mut features = WebPBitstreamFeatures {
        width: 0,
        height: 0,
        has_alpha: 0,
        has_animation: 0,
        format: 0,
        pad: [0; 5],
    };
    // SAFETY: `bytes` is live and `features` is initialized.
    let status = unsafe {
        WebPGetFeatures(bytes.as_ptr(), bytes.len(), &raw mut features)
    };
    check_status(status, "webp header")?;
    let (Ok(width), Ok(height)) = (
        u32::try_from(features.width),
        u32::try_from(features.height),
    ) else {
        anyhow::bail!("webp: bad dimensions");
    };
    pixels::admit_dims(width, height, "webp: bad dimensions")?;
    Ok((features, (width, height)))
}

fn init_external_config(
    guard: &mut DecoderConfigGuard,
    dims: (u32, u32),
    colorspace: WEBP_CSP_MODE,
    use_threads: bool,
) -> anyhow::Result<()> {
    let config = &mut guard.0;
    config.options.use_threads = i32::from(use_threads);
    config.output.colorspace = colorspace;
    config.output.width = i32::try_from(dims.0)?;
    config.output.height = i32::try_from(dims.1)?;
    config.output.is_external_memory = 1;
    Ok(())
}

fn decode_yuv(
    bytes: &[u8],
    dims: (u32, u32),
    orientation: Orientation,
    use_threads: bool,
) -> anyhow::Result<Image> {
    use libwebp_sys::WebPDecode;
    use libwebp_sys::WebPYUVABuffer;

    use crate::image::pixels::Depth;
    use crate::image::pixels::Matrix;
    use crate::image::pixels::Plane;
    use crate::image::pixels::PlaneSet;
    use crate::image::pixels::Transfer;
    use crate::image::pixels::YuvSpec;

    let ((luma_width, luma_height), (chroma_width, chroma_height)) =
        pixels::plane_dims(dims, Subsampling::Yuv420);
    let mut luma = vec![0_u8; luma_width as usize * luma_height as usize];
    let mut cb =
        vec![0_u8; chroma_width as usize * chroma_height as usize];
    let mut cr =
        vec![0_u8; chroma_width as usize * chroma_height as usize];

    let mut guard = DecoderConfigGuard::new()?;
    init_external_config(
        &mut guard,
        dims,
        WEBP_CSP_MODE::MODE_YUV,
        use_threads,
    )?;
    let luma_stride = i32::try_from(luma_width)?;
    let chroma_stride = i32::try_from(chroma_width)?;
    guard.0.output.u.YUVA = WebPYUVABuffer {
        y: luma.as_mut_ptr(),
        u: cb.as_mut_ptr(),
        v: cr.as_mut_ptr(),
        a: ptr::null_mut(),
        y_stride: luma_stride,
        u_stride: chroma_stride,
        v_stride: chroma_stride,
        a_stride: 0,
        y_size: luma.len(),
        u_size: cb.len(),
        v_size: cr.len(),
        a_size: 0,
    };

    // SAFETY: `YUVA` points into live `luma`, `cb`, and `cr` matching `dims`
    // with `is_external_memory = 1`.
    let status = unsafe {
        WebPDecode(bytes.as_ptr(), bytes.len(), &raw mut guard.0)
    };
    drop(guard);
    check_status(status, "webp decode")?;

    Ok(Image::yuv(
        dims.0,
        dims.1,
        Format::Webp,
        Transfer::Srgb,
        YuvSpec {
            subsampling: Subsampling::Yuv420,
            full_range: false,
            matrix: Matrix::Bt601,
        },
        PlaneSet {
            depth: Depth::D8,
            planes: [
                Plane::U8(luma.into_boxed_slice()),
                Plane::U8(cb.into_boxed_slice()),
                Plane::U8(cr.into_boxed_slice()),
            ],
            alpha: None,
        },
    )?
    .apply_orientation(orientation))
}

fn decode_rgba(
    bytes: &[u8],
    dims: (u32, u32),
    orientation: Orientation,
    use_threads: bool,
) -> anyhow::Result<Image> {
    use libwebp_sys::WebPDecode;
    use libwebp_sys::WebPRGBABuffer;

    let byte_len = pixels::rgba_byte_len(dims.0, dims.1)?;
    let mut rgba = vec![0_u8; byte_len];

    let mut guard = DecoderConfigGuard::new()?;
    init_external_config(
        &mut guard,
        dims,
        WEBP_CSP_MODE::MODE_RGBA,
        use_threads,
    )?;
    let stride = rgba_stride(dims.0)?;
    guard.0.output.u.RGBA = WebPRGBABuffer {
        rgba: rgba.as_mut_ptr(),
        stride,
        size: rgba.len(),
    };

    // SAFETY: `RGBA` points into live `rgba` sized for `dims` with
    // `is_external_memory = 1`.
    let status = unsafe {
        WebPDecode(bytes.as_ptr(), bytes.len(), &raw mut guard.0)
    };
    drop(guard);
    check_status(status, "webp decode")?;

    finish_rgba(rgba.into_boxed_slice(), dims, orientation)
}

fn finish_rgba(
    rgba: Box<[u8]>,
    dims: (u32, u32),
    orientation: Orientation,
) -> anyhow::Result<Image> {
    use crate::image::pixels::Transfer;

    Ok(
        Image::rgba(dims.0, dims.1, Format::Webp, Transfer::Srgb, rgba)?
            .apply_orientation(orientation),
    )
}

/// Stream composited animated WebP frames in a loop until `on_frame`
/// returns `false`. `ANIM.loop_count` is intentionally ignored so
/// multi-frame animations loop indefinitely. Still WebP images return
/// immediately with zero frames.
pub(super) fn play(
    bytes: &[u8],
    on_frame: &mut dyn FnMut(Image, Duration) -> bool,
) -> anyhow::Result<()> {
    let (features, _) = read_features(bytes)?;
    if features.has_animation == 0 {
        return Ok(());
    }
    let orientation = exif_orientation(bytes);
    let mut decoder = AnimDecoderGuard::open(bytes, false)?;

    loop {
        let mut frame_count = 0_usize;
        let mut previous_timestamp_ms = 0_i32;
        while decoder.has_more_frames() {
            let (rgba, timestamp_ms) = decoder.next_frame()?;
            let delay_ms = u64::try_from(
                timestamp_ms.saturating_sub(previous_timestamp_ms),
            )
            .unwrap_or(0);
            previous_timestamp_ms = timestamp_ms;
            let image = finish_rgba(rgba, decoder.dims, orientation)?;
            frame_count += 1;
            if !on_frame(image, Duration::from_millis(delay_ms)) {
                return Ok(());
            }
        }
        if frame_count <= 1 {
            return Ok(());
        }
        decoder.reset();
    }
}

fn decode_animated_first_frame(
    bytes: &[u8],
    orientation: Orientation,
    use_threads: bool,
) -> anyhow::Result<Image> {
    let mut decoder = AnimDecoderGuard::open(bytes, use_threads)?;
    if !decoder.has_more_frames() {
        anyhow::bail!("missing animation frame");
    }
    let (rgba, _timestamp_ms) = decoder.next_frame()?;
    Ok(finish_rgba(rgba, decoder.dims, orientation)?
        .with_animated(decoder.frame_count > 1))
}

struct DecoderConfigGuard(WebPDecoderConfig);

impl DecoderConfigGuard {
    fn new() -> anyhow::Result<Self> {
        WebPDecoderConfig::new()
            .map(Self)
            .map_err(|()| anyhow::anyhow!("webp: decoder config init failed"))
    }
}

impl Drop for DecoderConfigGuard {
    fn drop(&mut self) {
        use libwebp_sys::WebPFreeDecBuffer;

        // SAFETY: `self.0.output` was initialized by `WebPDecoderConfig::new`.
        unsafe {
            WebPFreeDecBuffer(&raw mut self.0.output);
        }
    }
}

struct AnimDecoderGuard<'bytes> {
    decoder: *mut WebPAnimDecoder,
    dims: (u32, u32),
    frame_count: u32,
    frame_byte_len: usize,
    _bytes: PhantomData<&'bytes [u8]>,
}

impl<'bytes> AnimDecoderGuard<'bytes> {
    fn open(bytes: &'bytes [u8], use_threads: bool) -> anyhow::Result<Self> {
        use std::mem::MaybeUninit;

        use libwebp_sys::WebPAnimDecoderGetInfo;
        use libwebp_sys::WebPAnimDecoderNew;
        use libwebp_sys::WebPAnimDecoderOptions;
        use libwebp_sys::WebPAnimDecoderOptionsInit;
        use libwebp_sys::WebPAnimInfo;
        use libwebp_sys::WebPData;

        let mut options = MaybeUninit::<WebPAnimDecoderOptions>::uninit();
        // SAFETY: `options` points to aligned uninitialized `WebPAnimDecoderOptions`.
        let init_ok =
            unsafe { WebPAnimDecoderOptionsInit(options.as_mut_ptr()) };
        if init_ok == 0 {
            anyhow::bail!("webp: anim options init failed");
        }
        // SAFETY: `WebPAnimDecoderOptionsInit` succeeded.
        let mut options = unsafe { options.assume_init() };
        options.color_mode = WEBP_CSP_MODE::MODE_RGBA;
        options.use_threads = i32::from(use_threads);

        let data = WebPData {
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        };
        // SAFETY: `data` (`bytes` outlives the guard via `'bytes`) and `options` are initialized.
        let decoder = unsafe {
            WebPAnimDecoderNew(&raw const data, &raw const options)
        };
        if decoder.is_null() {
            anyhow::bail!("webp: anim decoder init failed");
        }
        let mut guard = Self {
            decoder,
            dims: (0, 0),
            frame_count: 0,
            frame_byte_len: 0,
            _bytes: PhantomData,
        };

        let mut info = WebPAnimInfo::default();
        // SAFETY: `guard.decoder` is live and `info` is initialized.
        let info_ok = unsafe {
            WebPAnimDecoderGetInfo(guard.decoder, &raw mut info)
        };
        if info_ok == 0 {
            anyhow::bail!("webp: anim info unavailable");
        }
        guard.dims = (info.canvas_width, info.canvas_height);
        guard.frame_count = info.frame_count;
        guard.frame_byte_len =
            pixels::rgba_byte_len(info.canvas_width, info.canvas_height)?;
        Ok(guard)
    }

    fn has_more_frames(&self) -> bool {
        use libwebp_sys::WebPAnimDecoderHasMoreFrames;

        // SAFETY: `self.decoder` is live (`AnimDecoderGuard::open`).
        unsafe { WebPAnimDecoderHasMoreFrames(self.decoder) != 0 }
    }

    fn next_frame(&mut self) -> anyhow::Result<(Box<[u8]>, i32)> {
        use std::slice;

        use libwebp_sys::WebPAnimDecoderGetNext;

        let mut frame_pointer = ptr::null_mut();
        let mut timestamp_ms = 0_i32;
        // SAFETY: `self.decoder` is live and `bytes` outlives it via `'bytes`.
        let got_frame = unsafe {
            WebPAnimDecoderGetNext(
                self.decoder,
                &raw mut frame_pointer,
                &raw mut timestamp_ms,
            )
        };
        if got_frame == 0 || frame_pointer.is_null() {
            anyhow::bail!("webp: missing animation frame");
        }
        // SAFETY: `WebPAnimDecoderGetNext` returned `self.frame_byte_len` RGBA bytes
        // owned by `self.decoder` while it remains live.
        let frame_slice = unsafe {
            slice::from_raw_parts(frame_pointer, self.frame_byte_len)
        };
        Ok((frame_slice.to_vec().into_boxed_slice(), timestamp_ms))
    }

    fn reset(&mut self) {
        use libwebp_sys::WebPAnimDecoderReset;

        // SAFETY: `self.decoder` is live (`AnimDecoderGuard::open`).
        unsafe {
            WebPAnimDecoderReset(self.decoder);
        }
    }
}

impl Drop for AnimDecoderGuard<'_> {
    fn drop(&mut self) {
        use libwebp_sys::WebPAnimDecoderDelete;

        // SAFETY: `self.decoder` is uniquely owned from `WebPAnimDecoderNew`.
        unsafe {
            WebPAnimDecoderDelete(self.decoder);
        }
    }
}

fn check_status(
    status: VP8StatusCode,
    what: &'static str,
) -> anyhow::Result<()> {
    match status {
        VP8StatusCode::VP8_STATUS_OK => Ok(()),
        VP8StatusCode::VP8_STATUS_OUT_OF_MEMORY => {
            anyhow::bail!("{what}: out of memory")
        }
        VP8StatusCode::VP8_STATUS_INVALID_PARAM => {
            anyhow::bail!("{what}: invalid parameter")
        }
        VP8StatusCode::VP8_STATUS_BITSTREAM_ERROR => {
            anyhow::bail!("{what}: corrupt bitstream")
        }
        VP8StatusCode::VP8_STATUS_UNSUPPORTED_FEATURE => {
            anyhow::bail!("{what}: unsupported feature")
        }
        VP8StatusCode::VP8_STATUS_SUSPENDED => {
            anyhow::bail!("{what}: suspended")
        }
        VP8StatusCode::VP8_STATUS_USER_ABORT => {
            anyhow::bail!("{what}: aborted")
        }
        VP8StatusCode::VP8_STATUS_NOT_ENOUGH_DATA => {
            anyhow::bail!("{what}: truncated data")
        }
    }
}

fn exif_orientation(bytes: &[u8]) -> Orientation {
    find_exif_chunk(bytes)
        .map(|chunk| chunk.strip_prefix(b"Exif\0\0").unwrap_or(chunk))
        .and_then(Orientation::from_exif_chunk)
        .unwrap_or(Orientation::NoTransforms)
}

const RIFF_HEADER_BYTES: usize = 12;
const CHUNK_HEADER_BYTES: usize = 8;
const FOURCC_BYTES: usize = 4;

// WebP RIFF spec: only `VP8X` extended containers may carry an `EXIF` chunk.
fn find_exif_chunk(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.get(..FOURCC_BYTES) != Some(b"RIFF")
        || bytes.get(CHUNK_HEADER_BYTES..RIFF_HEADER_BYTES)
            != Some(b"WEBP")
    {
        return None;
    }
    if bytes.get(RIFF_HEADER_BYTES..RIFF_HEADER_BYTES + FOURCC_BYTES)
        != Some(b"VP8X")
    {
        return None;
    }
    let mut offset = RIFF_HEADER_BYTES;
    while let Some(header) =
        bytes.get(offset..offset.checked_add(CHUNK_HEADER_BYTES)?)
    {
        let (fourcc, rest) = header.split_first_chunk::<FOURCC_BYTES>()?;
        let len_bytes = rest.first_chunk::<FOURCC_BYTES>()?;
        let chunk_len = u32::from_le_bytes(*len_bytes) as usize;
        let payload_start = offset.checked_add(CHUNK_HEADER_BYTES)?;
        let payload_end = payload_start.checked_add(chunk_len)?;
        if fourcc == b"EXIF" {
            return bytes.get(payload_start..payload_end);
        }
        let pad_byte = chunk_len & 1;
        let padded_len = chunk_len.checked_add(pad_byte)?;
        offset = payload_start.checked_add(padded_len)?;
    }
    None
}

#[cfg(test)]
#[expect(
    clippy::big_endian_bytes,
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential and EXIF test fixtures write big-endian TIFF headers"
)]
mod tests {
    use super::*;
    use crate::image::decode::codec;

    const VP8X_EXIF_FLAG: u8 = 0x08;

    fn encode_rgba(
        width: u32,
        height: u32,
        rgba: &[u8],
        lossless: bool,
    ) -> Vec<u8> {
        use std::slice;

        use libwebp_sys::WebPEncodeLosslessRGBA;
        use libwebp_sys::WebPFree;

        const LOSSY_QUALITY: f32 = 90.0;

        if !lossless {
            return super::encode_rgba(
                (width, height),
                rgba,
                LOSSY_QUALITY,
            )
            .expect("webp test encode failed");
        }
        let stride = i32::try_from(width * 4).expect("stride fits i32");
        let width = i32::try_from(width).expect("width fits i32");
        let height = i32::try_from(height).expect("height fits i32");
        let mut out_ptr = ptr::null_mut();
        // SAFETY: `rgba` holds `width * height * 4` bytes for this call.
        let len = unsafe {
            WebPEncodeLosslessRGBA(
                rgba.as_ptr(),
                width,
                height,
                stride,
                &raw mut out_ptr,
            )
        };
        assert!(len > 0 && !out_ptr.is_null(), "webp test encode failed");
        // SAFETY: libwebp returned a non-null buffer of `len` bytes.
        let owned =
            unsafe { slice::from_raw_parts(out_ptr, len) }.to_vec();
        // SAFETY: `out_ptr` was allocated by libwebp.
        unsafe {
            WebPFree(out_ptr.cast());
        }
        owned
    }

    fn riff_webp(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (fourcc, payload) in chunks {
            body.extend_from_slice(fourcc);
            body.extend_from_slice(
                &u32::try_from(payload.len())
                    .expect("chunk fits u32")
                    .to_le_bytes(),
            );
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(
            &u32::try_from(4 + body.len())
                .expect("riff fits u32")
                .to_le_bytes(),
        );
        riff.extend_from_slice(b"WEBP");
        riff.extend_from_slice(&body);
        riff
    }

    fn vp8x_payload(flags: u8, width: u32, height: u32) -> [u8; 10] {
        let mut vp8x = [0_u8; 10];
        vp8x[0] = flags;
        let width_m1 = (width - 1).to_le_bytes();
        let height_m1 = (height - 1).to_le_bytes();
        vp8x[4..7].copy_from_slice(&width_m1[..3]);
        vp8x[7..10].copy_from_slice(&height_m1[..3]);
        vp8x
    }

    fn exif_orientation_payload(orientation: u16) -> Vec<u8> {
        let mut exif = Vec::new();
        exif.extend_from_slice(b"Exif\0\0MM\0*\0\0\0\x08");
        exif.extend_from_slice(&1_u16.to_be_bytes());
        exif.extend_from_slice(&0x0112_u16.to_be_bytes());
        exif.extend_from_slice(&3_u16.to_be_bytes());
        exif.extend_from_slice(&1_u32.to_be_bytes());
        exif.extend_from_slice(&orientation.to_be_bytes());
        exif.extend_from_slice(&[0_u8; 2]);
        exif
    }

    fn wrap_vp8x_with_exif(
        plain_webp: &[u8],
        width: u32,
        height: u32,
        orientation: u16,
    ) -> Vec<u8> {
        let vp8x = vp8x_payload(VP8X_EXIF_FLAG, width, height);
        let chunk_start = RIFF_HEADER_BYTES;
        let fourcc: [u8; FOURCC_BYTES] = plain_webp
            .get(chunk_start..chunk_start + FOURCC_BYTES)
            .expect("chunk fourcc present")
            .try_into()
            .expect("fourcc fits");
        let len_bytes: [u8; FOURCC_BYTES] = plain_webp
            .get(
                chunk_start + FOURCC_BYTES
                    ..chunk_start + CHUNK_HEADER_BYTES,
            )
            .expect("chunk length present")
            .try_into()
            .expect("length fits");
        let payload_start = chunk_start + CHUNK_HEADER_BYTES;
        let payload_len = u32::from_le_bytes(len_bytes) as usize;
        let bitstream = plain_webp
            .get(payload_start..payload_start + payload_len)
            .expect("bitstream payload present");
        let exif = exif_orientation_payload(orientation);

        riff_webp(&[
            (*b"VP8X", &vp8x),
            (fourcc, bitstream),
            (*b"EXIF", &exif),
        ])
    }

    #[test]
    fn find_exif_chunk_and_orientation_parse_safely() {
        let vp8x = vp8x_payload(0x08, 4, 2);
        for (code, expected) in [
            (1, Orientation::NoTransforms),
            (2, Orientation::FlipHorizontal),
            (3, Orientation::Rotate180),
            (4, Orientation::FlipVertical),
            (5, Orientation::Rotate90FlipH),
            (6, Orientation::Rotate90),
            (7, Orientation::Rotate270FlipH),
            (8, Orientation::Rotate270),
        ] {
            let exif = exif_orientation_payload(code);
            let webp = riff_webp(&[
                (*b"VP8X", &vp8x),
                (*b"JUNK", &[1, 2, 3]),
                (*b"EXIF", &exif),
            ]);
            assert_eq!(find_exif_chunk(&webp), Some(exif.as_slice()));
            assert_eq!(exif_orientation(&webp), expected, "code {code}");
        }

        let plain = riff_webp(&[(*b"VP8 ", &[0, 0, 0])]);
        assert_eq!(find_exif_chunk(&plain), None);
        assert_eq!(find_exif_chunk(b"RIFF\x00\x00\x00\x00"), None);
        assert_eq!(find_exif_chunk(b"not a riff"), None);

        let mut overflow = riff_webp(&[(*b"VP8X", &vp8x)]);
        overflow.extend_from_slice(b"EXIF");
        overflow.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(find_exif_chunk(&overflow), None);
    }

    fn wrap_animated_webp(
        frames: &[&[u8]],
        dims: (u32, u32),
        orientation: Option<u16>,
    ) -> Vec<u8> {
        const VP8X_ANIMATION_FLAG: u8 = 0x02;
        const ANIM_PAYLOAD_BYTES: usize = 6;
        const ANMF_HEADER_BYTES: usize = 16;
        const ANMF_ORIGIN_BYTES: [u8; 6] = [0; 6];
        const ANMF_FLAGS: u8 = 0;
        const FRAME_DURATION_MS: u32 = 50;

        let flags = if orientation.is_some() {
            VP8X_ANIMATION_FLAG | VP8X_EXIF_FLAG
        } else {
            VP8X_ANIMATION_FLAG
        };
        let vp8x = vp8x_payload(flags, dims.0, dims.1);
        let anim = [0_u8; ANIM_PAYLOAD_BYTES];
        let width_minus_one = (dims.0 - 1).to_le_bytes();
        let height_minus_one = (dims.1 - 1).to_le_bytes();
        let duration_bytes = FRAME_DURATION_MS.to_le_bytes();
        let anmf_payloads: Vec<Vec<u8>> = frames
            .iter()
            .map(|frame| {
                let mut anmf =
                    Vec::with_capacity(ANMF_HEADER_BYTES + frame.len());
                anmf.extend_from_slice(&ANMF_ORIGIN_BYTES);
                anmf.extend_from_slice(&[
                    width_minus_one[0],
                    width_minus_one[1],
                    width_minus_one[2],
                ]);
                anmf.extend_from_slice(&[
                    height_minus_one[0],
                    height_minus_one[1],
                    height_minus_one[2],
                ]);
                anmf.extend_from_slice(&[
                    duration_bytes[0],
                    duration_bytes[1],
                    duration_bytes[2],
                ]);
                anmf.push(ANMF_FLAGS);
                anmf.extend_from_slice(
                    frame
                        .get(RIFF_HEADER_BYTES..)
                        .expect("frame riff header present"),
                );
                anmf
            })
            .collect();
        let mut chunks: Vec<([u8; 4], &[u8])> = Vec::new();
        chunks.push((*b"VP8X", &vp8x));
        chunks.push((*b"ANIM", &anim));
        for anmf in &anmf_payloads {
            chunks.push((*b"ANMF", anmf));
        }
        let exif = orientation.map(exif_orientation_payload);
        if let Some(exif_payload) = &exif {
            chunks.push((*b"EXIF", exif_payload));
        }
        riff_webp(&chunks)
    }

    #[test]
    fn webp_decodes_yuv_rgba_and_animation() {
        use crate::image::pixels::Depth;
        use crate::image::pixels::Matrix;
        use crate::image::pixels::Pixels;
        use crate::image::pixels::PlaneSet;

        let lossy =
            encode_rgba(5, 3, &[200_u8, 120, 60, 255].repeat(15), false);
        let decoded_lossy =
            codec::still(&lossy, "page.webp").expect("lossy webp");
        assert!(!decoded_lossy.animated());
        assert_eq!(decoded_lossy.format(), Format::Webp);
        assert_eq!(
            (decoded_lossy.width(), decoded_lossy.height()),
            (5, 3)
        );
        let Pixels::Yuv { spec, planes } = decoded_lossy.pixels() else {
            panic!("opaque lossy webp must decode to yuv");
        };
        assert_eq!(spec.subsampling, Subsampling::Yuv420);
        assert_eq!(spec.matrix, Matrix::Bt601);
        assert!(!spec.full_range);
        assert!(matches!(
            planes,
            PlaneSet {
                depth: Depth::D8,
                alpha: None,
                ..
            }
        ));

        let lossless =
            encode_rgba(4, 2, &[10_u8, 20, 30, 255].repeat(8), true);
        let decoded_lossless =
            codec::still(&lossless, "lossless.webp").expect("lossless");
        let Pixels::Rgba8(lossless_bytes) = decoded_lossless.pixels()
        else {
            panic!("lossless webp must decode to rgba");
        };
        assert_eq!(lossless_bytes.get(..4), Some(&[10, 20, 30, 255][..]));

        let alpha_plane =
            encode_rgba(3, 2, &[40_u8, 80, 120, 128].repeat(6), false);
        let decoded_alpha =
            codec::still(&alpha_plane, "alpha.webp").expect("alpha webp");
        let Pixels::Rgba8(alpha_bytes) = decoded_alpha.pixels() else {
            panic!("alpha webp must decode to rgba");
        };
        assert_eq!(alpha_bytes.len(), 3 * 2 * 4);

        let second_frame =
            encode_rgba(4, 2, &[200_u8, 100, 50, 255].repeat(8), true);
        let animated =
            wrap_animated_webp(&[&lossless, &second_frame], (4, 2), None);
        let decoded_animated =
            codec::still(&animated, "anim.webp").expect("anim webp");
        assert!(decoded_animated.animated());
        let Pixels::Rgba8(animated_bytes) = decoded_animated.pixels()
        else {
            panic!("animated webp must decode to rgba");
        };
        assert_eq!(animated_bytes.get(..4), Some(&[10, 20, 30, 255][..]));

        let single_frame_animated =
            wrap_animated_webp(&[&lossless], (4, 2), None);
        assert!(
            !codec::still(&single_frame_animated, "single.webp")
                .expect("single-frame anim webp decodes")
                .animated()
        );
    }

    #[test]
    fn exif_orientation_rotates_webp_output() {
        let plain =
            encode_rgba(4, 2, &[50_u8, 100, 150, 255].repeat(8), false);
        // Orientation 6 = 90 deg CW: 4x2 becomes 2x4.
        let rotated = wrap_vp8x_with_exif(&plain, 4, 2, 6);
        let decoded = codec::still(&rotated, "rot.webp")
            .expect("rotated webp decodes");
        assert_eq!((decoded.width(), decoded.height()), (2, 4));
    }

    #[test]
    fn webp_play_loops_computes_deltas_and_skips_still() {
        use crate::testkit;

        let still =
            encode_rgba(4, 2, &[10_u8, 20, 30, 255].repeat(8), true);
        let mut still_frame_count = 0_usize;
        play(&still, &mut |_, _| {
            still_frame_count += 1;
            true
        })
        .expect("still webp play");
        assert_eq!(still_frame_count, 0);

        let second_frame =
            encode_rgba(4, 2, &[200_u8, 100, 50, 255].repeat(8), true);
        let animated =
            wrap_animated_webp(&[&still, &second_frame], (4, 2), None);
        let mut seen_colors = Vec::new();
        play(&animated, &mut |image, delay| {
            assert_eq!((image.width(), image.height()), (4, 2));
            assert_eq!(delay, Duration::from_millis(50));
            seen_colors.push(testkit::first_rgba_pixel(&image));
            seen_colors.len() < 4
        })
        .expect("animated webp play");
        assert_eq!(
            seen_colors,
            vec![
                [10, 20, 30, 255],
                [200, 100, 50, 255],
                [10, 20, 30, 255],
                [200, 100, 50, 255],
            ]
        );
    }

    #[test]
    fn animated_webp_play_applies_exif_orientation() {
        const EXIF_ROTATE_90_CW: u16 = 6;

        let first_frame_webp =
            encode_rgba(4, 2, &[10_u8, 20, 30, 255].repeat(8), true);
        let second_frame_webp =
            encode_rgba(4, 2, &[200_u8, 100, 50, 255].repeat(8), true);
        // 90 deg CW: 4x2 becomes 2x4.
        let rotated = wrap_animated_webp(
            &[&first_frame_webp, &second_frame_webp],
            (4, 2),
            Some(EXIF_ROTATE_90_CW),
        );
        let mut dims = None;
        play(&rotated, &mut |image, _| {
            dims = Some((image.width(), image.height()));
            false
        })
        .expect("rotated animated webp plays");
        assert_eq!(dims, Some((2, 4)));
    }
}
