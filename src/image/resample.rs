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
pub fn derive_thumb(page: &Image) -> anyhow::Result<EncodedThumb> {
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
        anyhow::bail!("thumb payload exceeds cap");
    }
    Ok(encoded)
}

/// Decode a compact WebP thumbnail (`<= THUMB_EDGE` per axis) and validate
/// its recorded original page dimensions.
pub fn decode_thumb(
    page_dims: (u32, u32),
    format: Format,
    webp_bytes: &[u8],
) -> anyhow::Result<ThumbImage> {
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

fn downsample_to_rgba8(page: &Image, target: (u32, u32)) -> Vec<u8> {
    use crate::image::pixels::Depth;

    let source_dims = (page.width() as usize, page.height() as usize);
    let target_dims = (target.0 as usize, target.1 as usize);
    let transfer = page.transfer();

    match (page.pixels(), transfer) {
        (Pixels::Rgba8(bytes), _) => {
            downsample_grid(source_dims, target_dims, |rows, columns| {
                let mut channel_sums = [0_u32; RGBA_BYTES_PER_PIXEL];
                for &row in rows.as_slice() {
                    for &column in columns.as_slice() {
                        let offset = (row * source_dims.0 + column)
                            * RGBA_BYTES_PER_PIXEL;
                        let pixel = bytes
                            .get(offset..offset + RGBA_BYTES_PER_PIXEL)
                            .and_then(|slice| {
                                <[u8; RGBA_BYTES_PER_PIXEL]>::try_from(
                                    slice,
                                )
                                .ok()
                            })
                            .unwrap_or([0, 0, 0, u8::MAX]);
                        for (sum, value) in
                            channel_sums.iter_mut().zip(pixel)
                        {
                            *sum += u32::from(value);
                        }
                    }
                }
                match transfer {
                    Transfer::Srgb => {
                        let sample_count = u32::from(rows.count)
                            * u32::from(columns.count);
                        channel_sums
                            .map(|sum| average_u8(sum, sample_count))
                    }
                    Transfer::Pq => {
                        let divisor = f32::from(rows.count)
                            * f32::from(columns.count)
                            * color::R8_STORAGE_MAX;
                        let [red, green, blue, alpha] =
                            channel_sums.map(|sum| {
                                f32::from(u16::try_from(sum).unwrap_or(0))
                                    / divisor
                            });
                        [
                            color::pq_to_srgb_channel(red),
                            color::pq_to_srgb_channel(green),
                            color::pq_to_srgb_channel(blue),
                            alpha,
                        ]
                        .map(quantize_unit)
                    }
                }
            })
        }
        (
            Pixels::Gray {
                full_range: true,
                planes,
            },
            Transfer::Srgb,
        ) if planes.depth == Depth::D8
            && planes.alpha.is_none()
            && let Plane::U8(luma) = &planes.planes[0] =>
        {
            downsample_grid(source_dims, target_dims, |rows, columns| {
                let sum = sum_plane(luma, source_dims.0, rows, columns);
                let sample_count =
                    u32::from(rows.count) * u32::from(columns.count);
                let gray = average_u8(sum, sample_count);
                [gray, gray, gray, u8::MAX]
            })
        }
        (Pixels::Gray { full_range, planes }, _) => downsample_planar(
            page,
            target_dims,
            color::gray_color_conversion(planes.depth, *full_range),
            &planes.planes[0],
            None,
            planes.alpha.as_ref(),
        ),
        (Pixels::Yuv { spec, planes }, _) => {
            let [luma, cb, cr] = &planes.planes;
            downsample_planar(
                page,
                target_dims,
                color::yuv_color_conversion(
                    planes.depth,
                    spec.full_range,
                    spec.matrix,
                ),
                luma,
                Some((cb, cr, spec.subsampling)),
                planes.alpha.as_ref(),
            )
        }
    }
}

#[derive(Clone, Copy)]
struct AxisSamples {
    positions: [usize; MAX_SAMPLES_PER_AXIS],
    count: u8,
}

impl AxisSamples {
    #[expect(
        clippy::integer_division,
        clippy::cast_possible_truncation,
        reason = "box downsampling uses integer grid coordinates and at most MAX_SAMPLES_PER_AXIS samples"
    )]
    fn for_box(
        target_index: usize,
        source_extent: usize,
        target_extent: usize,
    ) -> Self {
        let start = target_index * source_extent / target_extent;
        let end = ((target_index + 1) * source_extent)
            .div_ceil(target_extent)
            .max(start + 1)
            .min(source_extent);
        let span = end.saturating_sub(start);
        let mut positions = [0_usize; MAX_SAMPLES_PER_AXIS];
        let count = if span <= MAX_SAMPLES_PER_AXIS {
            for (offset, slot) in
                positions.iter_mut().take(span).enumerate()
            {
                *slot = start + offset;
            }
            span as u8
        } else {
            for (offset, slot) in positions.iter_mut().enumerate() {
                *slot = start
                    + (offset * 2 + 1) * span / (MAX_SAMPLES_PER_AXIS * 2);
            }
            MAX_SAMPLES_PER_AXIS as u8
        };
        Self { positions, count }
    }

    fn as_slice(&self) -> &[usize] {
        self.positions.get(..usize::from(self.count)).unwrap_or(&[])
    }

    fn shifted(self, shift: u32, extent: usize) -> Self {
        let max_index = extent.saturating_sub(1);
        Self {
            positions: self
                .positions
                .map(|index| (index >> shift).min(max_index)),
            count: self.count,
        }
    }
}

fn downsample_grid(
    source_dims: (usize, usize),
    target_dims: (usize, usize),
    mut sample_box: impl FnMut(
        AxisSamples,
        AxisSamples,
    ) -> [u8; RGBA_BYTES_PER_PIXEL],
) -> Vec<u8> {
    let column_samples: Vec<AxisSamples> = (0..target_dims.0)
        .map(|target_x| {
            AxisSamples::for_box(target_x, source_dims.0, target_dims.0)
        })
        .collect();
    let mut rgba = Vec::with_capacity(
        target_dims.0 * target_dims.1 * RGBA_BYTES_PER_PIXEL,
    );
    for target_y in 0..target_dims.1 {
        let rows =
            AxisSamples::for_box(target_y, source_dims.1, target_dims.1);
        for &columns in &column_samples {
            rgba.extend_from_slice(&sample_box(rows, columns));
        }
    }
    rgba
}

#[expect(
    clippy::integer_division,
    clippy::cast_possible_truncation,
    reason = "averaged u8 sum fits u8 after dividing by positive count"
)]
fn average_u8(sum: u32, sample_count: u32) -> u8 {
    let sample_count = sample_count.max(1);
    ((sum + sample_count / 2) / sample_count) as u8
}

fn sum_plane<Sample>(
    samples: &[Sample],
    width: usize,
    rows: AxisSamples,
    columns: AxisSamples,
) -> u32
where
    Sample: Copy + Into<u32>,
{
    let mut sum = 0_u32;
    for &row in rows.as_slice() {
        for &column in columns.as_slice() {
            sum += samples
                .get(row * width + column)
                .copied()
                .map_or(0, Into::into);
        }
    }
    sum
}

#[expect(
    clippy::cast_precision_loss,
    reason = "at most 16 u16 samples sum to <= 1_048_560, exact in f32"
)]
fn average_plane(
    plane: &Plane,
    width: usize,
    rows: AxisSamples,
    columns: AxisSamples,
) -> f32 {
    let sum = match plane {
        Plane::U8(samples) => sum_plane(samples, width, rows, columns),
        Plane::U16(samples) => sum_plane(samples, width, rows, columns),
    };
    (sum as f32) / (f32::from(rows.count) * f32::from(columns.count))
}

fn downsample_planar(
    page: &Image,
    target_dims: (usize, usize),
    conversion: Transform,
    luma: &Plane,
    chroma: Option<(&Plane, &Plane, Subsampling)>,
    alpha: Option<&Plane>,
) -> Vec<u8> {
    let source_dims = (page.width() as usize, page.height() as usize);
    let depth = page.pixels().depth();
    let storage_max = color::max_storage_code(depth);
    let alpha_normalization = color::depth_normalization(depth);
    let transfer = page.transfer();
    let chroma_layout = chroma.map(|(cb, cr, subsampling)| {
        let (_, chroma_dims) =
            pixels::plane_dims((page.width(), page.height()), subsampling);
        let (shift_x, shift_y) = match subsampling {
            Subsampling::Yuv444 => (0_u32, 0_u32),
            Subsampling::Yuv422 => (1, 0),
            Subsampling::Yuv420 => (1, 1),
        };
        (
            cb,
            cr,
            chroma_dims.0 as usize,
            chroma_dims.1 as usize,
            shift_x,
            shift_y,
        )
    });
    downsample_grid(source_dims, target_dims, |rows, columns| {
        let luma_unit = average_plane(luma, source_dims.0, rows, columns)
            / storage_max;
        let (blue_chroma, red_chroma) = chroma_layout.map_or(
            (0.0, 0.0),
            |(cb, cr, chroma_width, chroma_height, shift_x, shift_y)| {
                let chroma_rows = rows.shifted(shift_y, chroma_height);
                let chroma_columns =
                    columns.shifted(shift_x, chroma_width);
                (
                    average_plane(
                        cb,
                        chroma_width,
                        chroma_rows,
                        chroma_columns,
                    ) / storage_max,
                    average_plane(
                        cr,
                        chroma_width,
                        chroma_rows,
                        chroma_columns,
                    ) / storage_max,
                )
            },
        );
        let rgb = conversion
            .apply([luma_unit, blue_chroma, red_chroma])
            .map(|value| apply_transfer(value.clamp(0.0, 1.0), transfer));
        let alpha_unit = alpha.map_or(1.0, |plane| {
            (average_plane(plane, source_dims.0, rows, columns)
                / storage_max
                * alpha_normalization)
                .clamp(0.0, 1.0)
        });
        [rgb[0], rgb[1], rgb[2], alpha_unit].map(quantize_unit)
    })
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

    #[test]
    fn downsample_handles_srgb_rgba8_and_gray8_with_integer_rounding() {
        let rgba_pixels = vec![
            0, 100, 200, 255, 10, 100, 201, 255, 20, 101, 202, 128, 30,
            101, 203, 127,
        ]
        .into_boxed_slice();
        let rgba_page =
            Image::rgba(2, 2, Format::Png, Transfer::Srgb, rgba_pixels)
                .expect("rgba8 page");
        assert_eq!(
            downsample_to_rgba8(&rgba_page, (1, 1)),
            vec![15, 101, 202, 191]
        );

        let gray_page = Image::gray_u8(
            2,
            2,
            Format::Jpeg,
            Transfer::Srgb,
            vec![0, 50, 100, 200].into_boxed_slice(),
        )
        .expect("gray8 page");
        assert_eq!(
            downsample_to_rgba8(&gray_page, (1, 1)),
            vec![88, 88, 88, 255]
        );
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
