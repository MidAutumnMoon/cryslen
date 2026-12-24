//! Raster still decoders via the `image` crate (JPEG, PNG, GIF, BMP, TIFF)
//! and GIF/APNG frame streaming.

use std::time::Duration;

use image::Frames;
use image::Limits;
use image::metadata::Orientation;

use crate::image::pixels::Format;
use crate::image::pixels::Image;

/// Decode with a concrete decoder so EXIF orientation is readable, then
/// apply it. Multi-frame APNGs decode their first animation frame.
pub fn decode(bytes: &[u8], format: Format) -> eros::Result<Image> {
    use std::io::Cursor;

    use image::DynamicImage;
    use image::ImageDecoder as _;
    use image::ImageFormat;
    use image::ImageReader;

    use crate::image::pixels;
    use crate::image::pixels::Transfer;
    use crate::image::pixels::WideDepth;

    if format == Format::Png && is_animated_png(bytes) {
        return decode_apng_first_frame(bytes)
            .map(|image| image.with_animated(true));
    }

    let image_format = match format {
        Format::Jpeg => ImageFormat::Jpeg,
        Format::Png => ImageFormat::Png,
        Format::Gif => ImageFormat::Gif,
        Format::Bmp => ImageFormat::Bmp,
        Format::Tiff => ImageFormat::Tiff,
        Format::Avif | Format::Jxl | Format::Webp => {
            eros::bail!("unsupported internal dispatch");
        }
    };
    let reader =
        ImageReader::with_format(Cursor::new(bytes), image_format);
    let mut decoder = reader.into_decoder()?;
    // Orientation only swaps width and height, and the cap checks both, so
    // this pre-orientation check catches rotated pages too.
    let (width, height) = decoder.dimensions();
    pixels::admit_dims(width, height, "bad dimensions")?;
    let orientation = decoder.orientation()?;
    let mut oriented = DynamicImage::from_decoder(decoder)?;
    oriented.apply_orientation(orientation);
    let image = if let DynamicImage::ImageLuma8(gray) = oriented {
        Image::gray_u8(
            gray.width(),
            gray.height(),
            format,
            Transfer::Srgb,
            gray.into_raw().into_boxed_slice(),
        )?
    } else if let DynamicImage::ImageLuma16(gray) = oriented {
        Image::gray_u16(
            gray.width(),
            gray.height(),
            format,
            Transfer::Srgb,
            WideDepth::D16,
            gray.into_raw().into_boxed_slice(),
        )?
    } else {
        let rgba = oriented.into_rgba8();
        Image::rgba(
            rgba.width(),
            rgba.height(),
            format,
            Transfer::Srgb,
            rgba.into_raw().into_boxed_slice(),
        )?
    };
    let animated = format == Format::Gif && is_animated_gif(bytes);
    Ok(image.with_animated(animated))
}

/// Checks for a valid `acTL` chunk with `num_frames > 1` before `IDAT` and
/// 8-bit-or-lower sample depth (`image`'s `ApngDecoder` cannot composite 16-bit).
fn is_animated_png(bytes: &[u8]) -> bool {
    use std::io::Cursor;

    use png::BitDepth;

    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.read_info().is_ok_and(|reader| {
        let info = reader.info();
        info.bit_depth != BitDepth::Sixteen
            && info
                .animation_control
                .is_some_and(|animation| animation.num_frames > 1)
    })
}

fn is_animated_gif(bytes: &[u8]) -> bool {
    use std::io::Cursor;

    let mut options = gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    options
        .read_info(Cursor::new(bytes))
        .is_ok_and(|mut decoder| {
            matches!(decoder.next_frame_info(), Ok(Some(_)))
                && matches!(decoder.next_frame_info(), Ok(Some(_)))
        })
}

fn animation_limits(dims: (u32, u32)) -> eros::Result<Limits> {
    use crate::image::pixels;
    use crate::image::pixels::MAX_PIXELS;
    use crate::image::pixels::RGBA_BYTES_PER_PIXEL;

    const CANVAS_BUFFER_COUNT: u64 = 2;

    pixels::admit_dims(dims.0, dims.1, "bad dimensions")?;
    let screen_bytes = u64::from(dims.0)
        * u64::from(dims.1)
        * RGBA_BYTES_PER_PIXEL as u64;
    let max_frame_bytes =
        u64::from(MAX_PIXELS) * RGBA_BYTES_PER_PIXEL as u64;
    let mut limits = Limits::default();
    limits.max_alloc =
        Some(screen_bytes * CANVAS_BUFFER_COUNT + max_frame_bytes);
    Ok(limits)
}

fn open_gif_frames(
    bytes: &[u8],
) -> eros::Result<(Frames<'_>, Orientation)> {
    use std::io::Cursor;

    use image::AnimationDecoder as _;
    use image::ImageDecoder as _;
    use image::codecs::gif::GifDecoder;

    let mut decoder = GifDecoder::new(Cursor::new(bytes))?;
    let limits = animation_limits(decoder.dimensions())?;
    decoder.set_limits(limits)?;
    Ok((decoder.into_frames(), Orientation::NoTransforms))
}

fn open_apng_frames(
    bytes: &[u8],
) -> eros::Result<(Frames<'_>, Orientation)> {
    use std::io::Cursor;

    use image::AnimationDecoder as _;
    use image::ImageDecoder as _;
    use image::codecs::png::PngDecoder;

    use crate::image::pixels::MAX_PIXELS;
    use crate::image::pixels::RGBA_BYTES_PER_PIXEL;

    const INITIAL_FRAME_BUFFER_COUNT: u64 = 3;

    let max_frame_bytes =
        u64::from(MAX_PIXELS) * RGBA_BYTES_PER_PIXEL as u64;
    let mut initial_limits = Limits::default();
    initial_limits.max_alloc =
        Some(max_frame_bytes * INITIAL_FRAME_BUFFER_COUNT);
    let mut decoder =
        PngDecoder::with_limits(Cursor::new(bytes), initial_limits)?;
    let limits = animation_limits(decoder.dimensions())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;
    Ok((decoder.apng()?.into_frames(), orientation))
}

fn frame_to_image(
    frame: image::Frame,
    format: Format,
    orientation: Orientation,
) -> eros::Result<Image> {
    use crate::image::pixels::Transfer;

    let buffer = frame.into_buffer();
    let (width, height) = buffer.dimensions();
    let rgba = buffer.into_raw().into_boxed_slice();
    Ok(Image::rgba(width, height, format, Transfer::Srgb, rgba)?
        .apply_orientation(orientation))
}

fn decode_apng_first_frame(bytes: &[u8]) -> eros::Result<Image> {
    let (mut frames, orientation) = open_apng_frames(bytes)?;
    let frame = frames
        .next()
        .ok_or_else(|| eros::error!("missing animation frame"))??;
    frame_to_image(frame, Format::Png, orientation)
}

fn play_image_frames<'bytes>(
    format: Format,
    on_frame: &mut dyn FnMut(Image, Duration) -> bool,
    mut open_frames: impl FnMut()
        -> eros::Result<(Frames<'bytes>, Orientation)>,
) -> eros::Result<()> {
    loop {
        let (frames, orientation) = open_frames()?;
        let mut frame_count = 0_usize;
        for frame in frames {
            let frame = frame?;
            let delay = Duration::from(frame.delay());
            let image = frame_to_image(frame, format, orientation)?;
            frame_count += 1;
            if !on_frame(image, delay) {
                return Ok(());
            }
        }
        if frame_count <= 1 {
            return Ok(());
        }
    }
}

/// Stream composited GIF or 8-bit APNG frames in a loop until `on_frame`
/// returns `false`. File loop counts (`NETSCAPE2.0`, `acTL.num_plays`) are
/// intentionally ignored so multi-frame animations loop indefinitely.
/// Still and 16-bit PNGs return with zero frames; a single-frame GIF stops
/// after emitting its frame.
pub(super) fn play(
    bytes: &[u8],
    format: Format,
    on_frame: &mut dyn FnMut(Image, Duration) -> bool,
) -> eros::Result<()> {
    match format {
        Format::Gif => {
            play_image_frames(format, on_frame, || open_gif_frames(bytes))
        }
        Format::Png => {
            if !is_animated_png(bytes) {
                return Ok(());
            }
            play_image_frames(format, on_frame, || open_apng_frames(bytes))
        }
        Format::Jpeg
        | Format::Bmp
        | Format::Tiff
        | Format::Avif
        | Format::Jxl
        | Format::Webp => Ok(()),
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;
    use crate::image::decode::codec;
    use crate::image::pixels::Pixels;

    const APNG_INFINITE_PLAYS: u32 = 0;

    #[test]
    fn encoder_roundtrips() {
        use image::ImageFormat;

        use crate::testkit;

        let png = testkit::tiny_png(4, 3, [10, 20, 30, 255]);
        let png_page = codec::decode(&png, "p.png").expect("png decodes");
        assert_eq!((png_page.width(), png_page.height()), (4, 3));
        assert_eq!(png_page.format(), Format::Png);
        match png_page.pixels() {
            Pixels::Rgba8(bytes) => {
                assert_eq!(bytes.len(), 4 * 4 * 3);
                assert_eq!(bytes.get(..4), Some(&[10, 20, 30, 255][..]));
            }
            Pixels::Gray { .. } | Pixels::Yuv { .. } => {
                panic!("png must decode to rgba")
            }
        }

        for (name, encoder_format, expected_format, dims) in [
            ("p.jpg", ImageFormat::Jpeg, Format::Jpeg, (5, 2)),
            ("p.gif", ImageFormat::Gif, Format::Gif, (3, 2)),
            ("p.bmp", ImageFormat::Bmp, Format::Bmp, (2, 3)),
            ("p.tiff", ImageFormat::Tiff, Format::Tiff, (3, 1)),
        ] {
            let bytes = testkit::tiny_rgb(
                dims.0,
                dims.1,
                [200, 100, 50],
                encoder_format,
            );
            let page = codec::decode(&bytes, name).expect("decodes");
            assert_eq!(page.format(), expected_format, "{name}");
            assert_eq!((page.width(), page.height()), dims, "{name}");
        }
    }

    #[test]
    fn opaque_grayscale_png_decodes_to_gray() {
        use std::io::Cursor;

        use image::DynamicImage;
        use image::GrayImage;
        use image::ImageBuffer;
        use image::ImageFormat;
        use image::Luma;

        use crate::image::pixels::SamplePlanes;

        {
            let mut png = Vec::new();
            let image =
                GrayImage::from_raw(3, 2, vec![0, 40, 80, 120, 160, 200])
                    .expect("gray8 dims");
            DynamicImage::ImageLuma8(image)
                .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
                .expect("encode 8-bit grayscale png");
            let page =
                codec::decode(&png, "g8.png").expect("luma8 decodes");
            let Pixels::Gray {
                full_range,
                planes:
                    SamplePlanes::U8 {
                        planes: [luma],
                        alpha,
                    },
            } = page.pixels()
            else {
                panic!("opaque luma8 png must decode to U8 gray");
            };
            assert!(*full_range);
            assert!(alpha.is_none());
            assert_eq!(&**luma, [0, 40, 80, 120, 160, 200]);
        }

        {
            use crate::image::pixels::WideDepth;

            let mut png = Vec::new();
            let image = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(
                2,
                2,
                vec![0, 15000, 30000, 45000],
            )
            .expect("gray16 dims");
            DynamicImage::ImageLuma16(image)
                .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
                .expect("encode 16-bit grayscale png");

            let page =
                codec::decode(&png, "g16.png").expect("luma16 decodes");
            let Pixels::Gray {
                full_range,
                planes:
                    SamplePlanes::U16 {
                        depth,
                        planes: [luma],
                        alpha,
                    },
            } = page.pixels()
            else {
                panic!("opaque luma16 png must decode to U16 gray");
            };
            assert!(*full_range);
            assert_eq!(*depth, WideDepth::D16);
            assert!(alpha.is_none());
            assert_eq!(&**luma, [0, 15000, 30000, 45000]);
        }
    }

    fn tiny_apng(
        width: u32,
        height: u32,
        colors: &[[u8; 4]],
        delay_ms: u16,
    ) -> Vec<u8> {
        use png::BitDepth;
        use png::ColorType;

        const MILLIS_PER_SECOND: u16 = 1000;

        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder
            .set_animated(
                u32::try_from(colors.len()).expect("frame count"),
                APNG_INFINITE_PLAYS,
            )
            .expect("animated header");
        encoder
            .set_frame_delay(delay_ms, MILLIS_PER_SECOND)
            .expect("delay");
        let mut writer = encoder.write_header().expect("header");
        for &color in colors {
            let rgba = color.repeat((width * height) as usize);
            writer.write_image_data(&rgba).expect("frame data");
        }
        writer.finish().expect("finish");
        bytes
    }

    #[test]
    fn apng_decodes_frame_zero_loops_and_skips_still_and_16bit() {
        use png::BitDepth;
        use png::ColorType;

        use crate::testkit;

        let still = testkit::tiny_png(2, 2, [1, 2, 3, 255]);
        assert!(
            !codec::decode(&still, "still.png")
                .expect("still png decodes")
                .animated()
        );
        let mut still_frame_count = 0_usize;
        play(&still, Format::Png, &mut |_, _| {
            still_frame_count += 1;
            true
        })
        .expect("still png play");
        assert_eq!(still_frame_count, 0);

        let samples = [[0_u8, 1], [0, 2]];
        let mut apng16 = Vec::new();
        let mut encoder = png::Encoder::new(&mut apng16, 2, 2);
        encoder.set_color(ColorType::Grayscale);
        encoder.set_depth(BitDepth::Sixteen);
        encoder
            .set_animated(
                u32::try_from(samples.len()).expect("frame count"),
                APNG_INFINITE_PLAYS,
            )
            .expect("16-bit animated header");
        let mut writer = encoder.write_header().expect("16-bit header");
        for pixel in samples {
            writer
                .write_image_data(&pixel.repeat(2 * 2))
                .expect("16-bit frame data");
        }
        writer.finish().expect("16-bit finish");
        assert!(
            !codec::decode(&apng16, "g16.png")
                .expect("apng16 decodes")
                .animated()
        );
        let mut apng16_frame_count = 0_usize;
        play(&apng16, Format::Png, &mut |_, _| {
            apng16_frame_count += 1;
            true
        })
        .expect("apng16 play");
        assert_eq!(apng16_frame_count, 0);

        let colors = [[255, 0, 0, 255], [0, 255, 0, 255]];
        let single_apng = tiny_apng(2, 2, &[colors[0]], 50);
        assert!(
            !codec::decode(&single_apng, "single.png")
                .expect("single apng decodes")
                .animated()
        );

        let apng = tiny_apng(2, 2, &colors, 50);
        let first_frame =
            codec::decode(&apng, "anim.png").expect("apng decodes");
        assert!(first_frame.animated());
        assert_eq!(testkit::first_rgba_pixel(&first_frame), colors[0]);

        let mut seen_colors = Vec::new();
        play(&apng, Format::Png, &mut |image, delay| {
            assert_eq!(delay, Duration::from_millis(50));
            seen_colors.push(testkit::first_rgba_pixel(&image));
            seen_colors.len() < 3
        })
        .expect("apng plays");
        assert_eq!(seen_colors, vec![colors[0], colors[1], colors[0]]);
    }

    #[test]
    fn still_gif_emits_one_frame_and_stops() {
        use image::ImageFormat;

        use crate::testkit;

        let still =
            testkit::tiny_rgb(2, 2, [10, 20, 30], ImageFormat::Gif);
        assert!(
            !codec::decode(&still, "still.gif")
                .expect("still gif decodes")
                .animated()
        );
        let mut frame_count = 0_usize;
        play(&still, Format::Gif, &mut |image, _| {
            assert_eq!((image.width(), image.height()), (2, 2));
            frame_count += 1;
            true
        })
        .expect("still gif plays");
        assert_eq!(frame_count, 1);
    }

    #[test]
    fn animated_gif_loops_composited_frames_until_stopped() {
        use image::codecs::gif::Repeat;

        use crate::testkit;

        let colors =
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        let bytes = testkit::tiny_animated_gif(
            4,
            3,
            &colors,
            50,
            Repeat::Finite(0),
        );
        assert!(
            codec::decode(&bytes, "anim.gif")
                .expect("animated gif decodes")
                .animated()
        );
        let mut seen_colors = Vec::new();
        play(&bytes, Format::Gif, &mut |image, delay| {
            assert_eq!((image.width(), image.height()), (4, 3));
            assert_eq!(delay, Duration::from_millis(50));
            seen_colors.push(testkit::first_rgba_pixel(&image));
            seen_colors.len() < 5
        })
        .expect("animated gif plays");
        assert_eq!(
            seen_colors,
            vec![colors[0], colors[1], colors[2], colors[0], colors[1]]
        );
    }

    #[test]
    fn oversized_gif_frame_is_rejected_by_limits() {
        let bytes = vec![
            b'G', b'I', b'F', b'8', b'9', b'a', // header
            0x01, 0x00, 0x01, 0x00, // 1x1 logical screen
            0x80, 0x00, 0x00, // GCT flag, 2 colors
            0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, // 2 RGB colors
            0x2C, // image separator
            0x00, 0x00, 0x00, 0x00, // left, top = 0, 0
            0x20, 0x4E, 0x20,
            0x4E, // width, height = 20000, 20000 (LE)
            0x00, // local color table = 0
            0x02, 0x00, // LZW min code size 2, terminator
            0x3B, // trailer
        ];
        let result = play(&bytes, Format::Gif, &mut |_, _| true);
        assert!(result.is_err(), "oversized frame must hit memory limit");
    }
}
