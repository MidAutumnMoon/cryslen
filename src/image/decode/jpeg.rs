//! JPEG decode through `zune-jpeg`.

use crate::image::pixels::Format;
use crate::image::pixels::Image;

pub fn decode(bytes: &[u8]) -> eros::Result<Image> {
    use image::metadata::Orientation;
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;

    use crate::image::pixels;
    use crate::image::pixels::Transfer;

    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX);
    let mut decoder =
        JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers()?;

    let (raw_width, raw_height) = decoder
        .dimensions()
        .ok_or_else(|| eros::error!("jpeg: missing dimensions"))?;
    let (Ok(width), Ok(height)) =
        (u32::try_from(raw_width), u32::try_from(raw_height))
    else {
        eros::bail!("jpeg: bad dimensions");
    };
    pixels::admit_dims(width, height, "jpeg: bad dimensions")?;

    let orientation = decoder
        .exif()
        .and_then(|exif| Orientation::from_exif_chunk(exif))
        .unwrap_or(Orientation::NoTransforms);
    let is_grayscale = decoder.input_colorspace() == Some(ColorSpace::Luma);
    let output_colorspace = if is_grayscale {
        ColorSpace::Luma
    } else {
        ColorSpace::RGBA
    };
    decoder.set_options(
        decoder.options().jpeg_set_out_colorspace(output_colorspace),
    );

    let pixel_bytes = decoder.decode()?.into_boxed_slice();
    let image = if is_grayscale {
        Image::gray_u8(
            width,
            height,
            Format::Jpeg,
            Transfer::Srgb,
            pixel_bytes,
        )?
    } else {
        Image::rgba(
            width,
            height,
            Format::Jpeg,
            Transfer::Srgb,
            pixel_bytes,
        )?
    };
    Ok(image.apply_orientation(orientation))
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
    use crate::testkit;

    #[test]
    fn jpeg_decodes_rgb_gray_and_exif_orientation() {
        use std::io::Cursor;

        use image::DynamicImage;
        use image::GrayImage;
        use image::ImageFormat;

        use crate::image::pixels::RGBA_BYTES_PER_PIXEL;

        const JPEG_SOI_BYTES: usize = 2;
        const APP1_ROTATE90: [u8; 36] = [
            0xFF, 0xE1, 0x00, 0x22, // APP1 marker + length (34)
            b'E', b'x', b'i', b'f', 0x00, 0x00, // Exif header
            b'M', b'M', 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08, // TIFF BE
            0x00, 0x01, // 1 IFD entry
            0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06,
            0x00, 0x00, // tag 0x0112 (Orientation) = 6 (Rotate90)
            0x00, 0x00, 0x00, 0x00, // next IFD = 0
        ];

        let rgb_jpeg = testkit::tiny_rgb(
            6,
            2,
            [10, 200, 30],
            ImageFormat::Jpeg,
        );
        let mut oriented =
            Vec::with_capacity(rgb_jpeg.len() + APP1_ROTATE90.len());
        oriented.extend_from_slice(
            rgb_jpeg.get(..JPEG_SOI_BYTES).expect("SOI"),
        );
        oriented.extend_from_slice(&APP1_ROTATE90);
        oriented.extend_from_slice(
            rgb_jpeg.get(JPEG_SOI_BYTES..).expect("body"),
        );

        let page = codec::still(&oriented, "rot.jpg")
            .expect("oriented jpeg decodes");
        assert_eq!(page.format(), Format::Jpeg);
        assert_eq!((page.width(), page.height()), (2, 6));
        let Pixels::Rgba8(bytes) = page.pixels() else {
            panic!("rgb jpeg must decode to rgba8")
        };
        assert!(
            bytes
                .as_chunks::<RGBA_BYTES_PER_PIXEL>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 255)
        );

        let mut gray_jpeg = Vec::new();
        let gray_image = GrayImage::from_raw(4, 3, vec![128_u8; 4 * 3])
            .expect("gray dims");
        DynamicImage::ImageLuma8(gray_image)
            .write_to(&mut Cursor::new(&mut gray_jpeg), ImageFormat::Jpeg)
            .expect("encode gray jpeg");
        let gray_page = codec::still(&gray_jpeg, "g.jpg")
            .expect("gray jpeg decodes");
        assert_eq!(gray_page.format(), Format::Jpeg);
        assert_eq!((gray_page.width(), gray_page.height()), (4, 3));
        assert!(matches!(gray_page.pixels(), Pixels::Gray { .. }));
    }
}
