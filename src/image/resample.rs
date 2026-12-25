//! Box downsampling for texture-edge clamping and compact WebP thumbnails.

use std::borrow::Cow;

use crate::image::color;
use crate::image::color::Transform;
use crate::image::pixels;
use crate::image::pixels::EncodedThumb;
use crate::image::pixels::Format;
use crate::image::pixels::Image;
use crate::image::pixels::PageInfo;
use crate::image::pixels::Pixels;
use crate::image::pixels::Plane;
use crate::image::pixels::RGBA_BYTES_PER_PIXEL;
use crate::image::pixels::Subsampling;
use crate::image::pixels::THUMB_EDGE;
use crate::image::pixels::TextureFault;
use crate::image::pixels::ThumbImage;
use crate::image::pixels::Transfer;

const THUMB_WEBP_QUALITY: f32 = 78.0;
const MAX_SAMPLES_PER_AXIS: usize = 4;

/// Return `page` unchanged when it fits `max_texture_edge`, otherwise
/// box-downsample into sRGB RGBA8 within that limit.
pub fn clamp_to_max_edge(
    page: Image,
    max_texture_edge: u32,
) -> Result<Image, TextureFault> {
    let max_edge = max_texture_edge.max(THUMB_EDGE);
    let dims = (page.width(), page.height());
    if dims.0 <= max_edge && dims.1 <= max_edge {
        return Ok(page);
    }
    let target = fit_dims(dims, (max_edge, max_edge));
    let rgba = downsample_to_rgba8(&page, target);
    page.with_resized_rgba(target.0, target.1, rgba.into_boxed_slice())
        .map_err(|error| {
            tracing::warn!(%error, ?dims, ?target, max_edge, "edge clamp failed");
            TextureFault { dims, max_edge }
        })
}

/// Derive a compact WebP thumbnail (`<= THUMB_EDGE` per axis) from `page`.
pub fn derive_thumb(page: &Image) -> eros::Result<EncodedThumb> {
    use crate::image::decode::webp;

    let dims = (page.width(), page.height());
    let target = fit_dims(dims, (THUMB_EDGE, THUMB_EDGE));
    let rgba: Cow<'_, [u8]> = if target == dims
        && page.transfer() == Transfer::Srgb
        && let Pixels::Rgba8(raw) = page.pixels()
    {
        Cow::Borrowed(raw)
    } else {
        Cow::Owned(downsample_to_rgba8(page, target))
    };
    let webp = webp::encode_rgba(target, &rgba, THUMB_WEBP_QUALITY)?;
    let encoded = EncodedThumb {
        page_dims: page.page_dims(),
        format: page.format(),
        webp,
    };
    if !encoded.is_valid_size() {
        eros::bail!("thumb payload exceeds cap");
    }
    Ok(encoded)
}

/// Decode a compact WebP thumbnail (`<= THUMB_EDGE` per axis) and validate
/// its recorded original page dimensions.
pub fn decode_thumb(
    page_dims: (u32, u32),
    format: Format,
    webp_bytes: &[u8],
) -> eros::Result<ThumbImage> {
    use crate::image::decode::webp;

    pixels::admit_dims(page_dims.0, page_dims.1, "thumb page dimensions")?;
    let (dims, rgba) = webp::decode_rgba_bounded(webp_bytes, THUMB_EDGE)?;
    Ok(ThumbImage {
        dims,
        info: PageInfo {
            dims: page_dims,
            format,
        },
        rgba,
    })
}

#[expect(
    clippy::integer_division,
    reason = "box scaling is integer pixel arithmetic"
)]
fn fit_dims(dims: (u32, u32), bounds: (u32, u32)) -> (u32, u32) {
    let (width, height) = (u64::from(dims.0), u64::from(dims.1));
    let (max_width, max_height) =
        (u64::from(bounds.0), u64::from(bounds.1));
    if width <= max_width && height <= max_height {
        return dims;
    }
    if width * max_height >= height * max_width {
        let scaled_height = (height * max_width + width / 2) / width;
        let target_height =
            u32::try_from(scaled_height.clamp(1, max_height))
                .unwrap_or(bounds.1);
        (bounds.0, target_height)
    } else {
        let scaled_width = (width * max_height + height / 2) / height;
        let target_width = u32::try_from(scaled_width.clamp(1, max_width))
            .unwrap_or(bounds.0);
        (target_width, bounds.1)
    }
}

enum SourceSampler<'image> {
    Rgba8 {
        bytes: &'image [u8],
        width: usize,
        transfer: Transfer,
    },
    Planar {
        width: usize,
        chroma_width: usize,
        chroma_height: usize,
        chroma_shift_x: u32,
        chroma_shift_y: u32,
        storage_max: f32,
        alpha_normalization: f32,
        transfer: Transfer,
        conversion: Transform,
        luma: &'image Plane,
        chroma: Option<(&'image Plane, &'image Plane)>,
        alpha: Option<&'image Plane>,
    },
}

impl<'image> SourceSampler<'image> {
    fn from_image(page: &'image Image) -> Self {
        let dims = (page.width(), page.height());
        let transfer = page.transfer();
        match page.pixels() {
            Pixels::Rgba8(bytes) => Self::Rgba8 {
                bytes,
                width: dims.0 as usize,
                transfer,
            },
            Pixels::Gray { full_range, planes } => {
                let depth = planes.depth;
                Self::Planar {
                    width: dims.0 as usize,
                    chroma_width: dims.0 as usize,
                    chroma_height: dims.1 as usize,
                    chroma_shift_x: 0,
                    chroma_shift_y: 0,
                    storage_max: color::max_storage_code(depth),
                    alpha_normalization: color::depth_normalization(depth),
                    transfer,
                    conversion: color::gray_color_conversion(
                        depth,
                        *full_range,
                    ),
                    luma: &planes.planes[0],
                    chroma: None,
                    alpha: planes.alpha.as_ref(),
                }
            }
            Pixels::Yuv { spec, planes } => {
                let depth = planes.depth;
                let (_, chroma_dims) =
                    pixels::plane_dims(dims, spec.subsampling);
                let (chroma_shift_x, chroma_shift_y) =
                    match spec.subsampling {
                        Subsampling::Yuv444 => (0_u32, 0_u32),
                        Subsampling::Yuv422 => (1, 0),
                        Subsampling::Yuv420 => (1, 1),
                    };
                let [luma, cb, cr] = &planes.planes;
                Self::Planar {
                    width: dims.0 as usize,
                    chroma_width: chroma_dims.0 as usize,
                    chroma_height: chroma_dims.1 as usize,
                    chroma_shift_x,
                    chroma_shift_y,
                    storage_max: color::max_storage_code(depth),
                    alpha_normalization: color::depth_normalization(depth),
                    transfer,
                    conversion: color::yuv_color_conversion(
                        depth,
                        spec.full_range,
                        spec.matrix,
                    ),
                    luma,
                    chroma: Some((cb, cr)),
                    alpha: planes.alpha.as_ref(),
                }
            }
        }
    }

    fn sample_srgb(&self, column: usize, row: usize) -> [f32; 4] {
        match *self {
            Self::Rgba8 {
                bytes,
                width,
                transfer,
            } => {
                let offset = (row * width + column) * RGBA_BYTES_PER_PIXEL;
                let [red, green, blue, alpha] = bytes
                    .get(offset..offset + RGBA_BYTES_PER_PIXEL)
                    .and_then(|pixel_bytes| pixel_bytes.try_into().ok())
                    .unwrap_or([0, 0, 0, u8::MAX]);
                let rgb = [red, green, blue].map(|channel| {
                    apply_transfer(
                        f32::from(channel) / color::R8_STORAGE_MAX,
                        transfer,
                    )
                });
                let alpha = f32::from(alpha) / color::R8_STORAGE_MAX;
                [rgb[0], rgb[1], rgb[2], alpha]
            }
            Self::Planar {
                width,
                chroma_width,
                chroma_height,
                chroma_shift_x,
                chroma_shift_y,
                storage_max,
                alpha_normalization,
                transfer,
                conversion,
                luma,
                chroma,
                alpha,
            } => {
                let luma_index = row * width + column;
                let luma_sample =
                    luma.sample_f32(luma_index) / storage_max;
                let (blue_chroma, red_chroma) =
                    chroma.map_or((0.0, 0.0), |(cb, cr)| {
                        let chroma_row = (row >> chroma_shift_y)
                            .min(chroma_height.saturating_sub(1));
                        let chroma_column = (column >> chroma_shift_x)
                            .min(chroma_width.saturating_sub(1));
                        let chroma_index =
                            chroma_row * chroma_width + chroma_column;
                        (
                            cb.sample_f32(chroma_index) / storage_max,
                            cr.sample_f32(chroma_index) / storage_max,
                        )
                    });
                let rgb = conversion
                    .apply([luma_sample, blue_chroma, red_chroma])
                    .map(|value| {
                        apply_transfer(value.clamp(0.0, 1.0), transfer)
                    });
                let alpha_unit = alpha.map_or(1.0, |plane| {
                    (plane.sample_f32(luma_index) / storage_max
                        * alpha_normalization)
                        .clamp(0.0, 1.0)
                });
                [rgb[0], rgb[1], rgb[2], alpha_unit]
            }
        }
    }
}

fn downsample_to_rgba8(page: &Image, target: (u32, u32)) -> Vec<u8> {
    let source_width = page.width() as usize;
    let source_height = page.height() as usize;
    let target_width = target.0 as usize;
    let target_height = target.1 as usize;
    let sampler = SourceSampler::from_image(page);
    let mut rgba = Vec::with_capacity(
        target_width * target_height * RGBA_BYTES_PER_PIXEL,
    );

    for target_y in 0..target_height {
        let (row_start, row_end) =
            box_span(target_y, source_height, target_height);
        let row_samples = axis_samples(row_start, row_end);
        for target_x in 0..target_width {
            let (column_start, column_end) =
                box_span(target_x, source_width, target_width);
            let column_samples = axis_samples(column_start, column_end);
            let mut channel_sums = [0.0_f32; 4];
            let mut sample_count = 0_u32;
            for sample_row in row_samples.into_iter().flatten() {
                for sample_column in column_samples.into_iter().flatten() {
                    let pixel =
                        sampler.sample_srgb(sample_column, sample_row);
                    for (sum_slot, value) in
                        channel_sums.iter_mut().zip(pixel)
                    {
                        *sum_slot += value;
                    }
                    sample_count += 1;
                }
            }
            let sample_divisor =
                f32::from(u16::try_from(sample_count).unwrap_or(1));
            for channel in channel_sums {
                rgba.push(quantize_unit(channel / sample_divisor));
            }
        }
    }
    rgba
}

#[expect(
    clippy::integer_division,
    reason = "box downsampling uses integer grid coordinates"
)]
fn box_span(
    index: usize,
    source_len: usize,
    target_len: usize,
) -> (usize, usize) {
    let start = index * source_len / target_len;
    let end = ((index + 1) * source_len)
        .div_ceil(target_len)
        .max(start + 1)
        .min(source_len);
    (start, end)
}

#[expect(
    clippy::integer_division,
    reason = "box downsampling uses integer grid coordinates"
)]
fn axis_samples(
    start: usize,
    end: usize,
) -> [Option<usize>; MAX_SAMPLES_PER_AXIS] {
    let span = end.saturating_sub(start);
    let mut sample_positions = [None; MAX_SAMPLES_PER_AXIS];
    if span <= MAX_SAMPLES_PER_AXIS {
        for (offset, slot) in
            sample_positions.iter_mut().take(span).enumerate()
        {
            *slot = Some(start + offset);
        }
    } else {
        for (index, slot) in sample_positions.iter_mut().enumerate() {
            *slot = Some(
                start
                    + (index * 2 + 1) * span / (MAX_SAMPLES_PER_AXIS * 2),
            );
        }
    }
    sample_positions
}

fn apply_transfer(channel: f32, transfer: Transfer) -> f32 {
    match transfer {
        Transfer::Srgb => channel,
        Transfer::Pq => color::pq_to_srgb_channel(channel),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "channel is clamped to 0.0..=1.0 before scaling to 0..=255"
)]
fn quantize_unit(channel: f32) -> u8 {
    (channel.clamp(0.0, 1.0) * color::R8_STORAGE_MAX).round() as u8
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::prelude::Strategy;

    use super::*;
    use crate::image::decode::webp as webp_decode;
    use crate::image::pixels::Depth;
    use crate::image::pixels::Format;
    use crate::image::pixels::Matrix;
    use crate::image::pixels::PlaneSet;
    use crate::image::pixels::YuvSpec;
    use crate::testkit;

    fn flat_yuv_page(
        width: u32,
        height: u32,
        subsampling: Subsampling,
        values: [u16; 4],
    ) -> Image {
        let (_, (chroma_width, chroma_height)) =
            pixels::plane_dims((width, height), subsampling);
        let plane = |count: usize, value: u16| {
            Plane::U16(vec![value; count].into_boxed_slice())
        };
        let luma_count = (width as usize) * (height as usize);
        let chroma_count =
            (chroma_width as usize) * (chroma_height as usize);
        Image::yuv(
            width,
            height,
            Format::Avif,
            Transfer::Pq,
            YuvSpec {
                subsampling,
                full_range: false,
                matrix: Matrix::Bt709,
            },
            PlaneSet {
                depth: Depth::D10,
                planes: [
                    plane(luma_count, values[0]),
                    plane(chroma_count, values[1]),
                    plane(chroma_count, values[2]),
                ],
                alpha: Some(plane(luma_count, values[3])),
            },
        )
        .expect("yuv page")
    }

    #[test]
    fn clamp_to_max_edge_keeps_fitting_pages_and_shrinks_oversized() {
        let small = testkit::rgba_page(500, 200);
        let kept =
            clamp_to_max_edge(small.clone(), 1000).expect("keeps small");
        assert!(kept == small);

        let wide = testkit::rgba_page(1000, 200);
        let clamped =
            clamp_to_max_edge(wide, 500).expect("clamps wide page");
        assert_eq!((clamped.width(), clamped.height()), (500, 100));
        assert_eq!(clamped.page_dims(), (1000, 200));
        assert_eq!(clamped.transfer(), Transfer::Srgb);
    }

    #[test]
    fn derive_thumb_converts_planar_pages_to_8bit_srgb() {
        let assert_rgba_close =
            |bytes: &[u8], expected: [u8; 4], tolerance: u8| {
                for pixel in bytes.as_chunks::<4>().0 {
                    for (&channel, target) in pixel.iter().zip(expected) {
                        assert!(
                            channel.abs_diff(target) <= tolerance,
                            "expected ~{expected:?}, got {pixel:?}"
                        );
                    }
                }
            };

        let pq_black =
            flat_yuv_page(4, 2, Subsampling::Yuv420, [64, 512, 512, 1023]);
        assert_rgba_close(
            &downsample_to_rgba8(&pq_black, (4, 2)),
            [0, 0, 0, 255],
            1,
        );

        let pq_white =
            flat_yuv_page(4, 2, Subsampling::Yuv420, [940, 512, 512, 512]);
        assert_rgba_close(
            &downsample_to_rgba8(&pq_white, (4, 2)),
            [255, 255, 255, 128],
            1,
        );

        let pixel_count = 400_usize * 200;
        let gray10 = Image::gray(
            400,
            200,
            Format::Avif,
            Transfer::Srgb,
            true,
            PlaneSet {
                depth: Depth::D10,
                planes: [Plane::U16(
                    vec![1023_u16; pixel_count].into_boxed_slice(),
                )],
                alpha: Some(Plane::U16(
                    vec![512_u16; pixel_count].into_boxed_slice(),
                )),
            },
        )
        .expect("gray10");
        let encoded = derive_thumb(&gray10).expect("gray10 webp thumb");
        let (dims, rgba) =
            webp_decode::decode_rgba_bounded(&encoded.webp, THUMB_EDGE)
                .expect("decoded gray10 webp");
        assert_eq!(dims, (THUMB_EDGE, 96));
        assert_rgba_close(&rgba, [255, 255, 255, 128], 4);
    }

    fn dimension_strategy() -> impl Strategy<Value = u32> {
        proptest::prop_oneof![1_u32..=10_000, 1_u32..=u32::MAX]
    }

    proptest::proptest! {
        #[test]
        fn fit_dims_preserves_bounds_and_half_pixel_rounding(
            width in dimension_strategy(),
            height in dimension_strategy(),
            max_width in dimension_strategy(),
            max_height in dimension_strategy(),
        ) {
            use proptest::prop_assert;
            use proptest::prop_assert_eq;

            let (out_width, out_height) =
                fit_dims((width, height), (max_width, max_height));
            prop_assert!((1..=max_width).contains(&out_width));
            prop_assert!((1..=max_height).contains(&out_height));

            if width <= max_width && height <= max_height {
                prop_assert_eq!((out_width, out_height), (width, height));
            } else {
                let source_width = u128::from(width);
                let source_height = u128::from(height);
                let target_width = u128::from(out_width);
                let target_height = u128::from(out_height);
                let bound_width = u128::from(max_width);
                let bound_height = u128::from(max_height);
                let (
                    major_source,
                    minor_source,
                    major_target,
                    minor_target,
                    major_bound,
                ) = if source_width * bound_height
                    >= source_height * bound_width
                {
                    (
                        source_width,
                        source_height,
                        target_width,
                        target_height,
                        bound_width,
                    )
                } else {
                    (
                        source_height,
                        source_width,
                        target_height,
                        target_width,
                        bound_height,
                    )
                };
                prop_assert_eq!(major_target, major_bound);
                let exact_scaled = minor_source * major_target;
                prop_assert!(
                    (minor_target == 1 && exact_scaled <= major_source)
                        || (minor_target * major_source)
                            .abs_diff(exact_scaled)
                            * 2
                            <= major_source
                );
            }
        }
    }
}
