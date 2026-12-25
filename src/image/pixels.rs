//! Core image types, validation bounds, and EXIF orientation transforms.

use std::error::Error;
use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

use eros::MsgError;
use image::metadata::Orientation;
use strum::FromRepr;
use strum::IntoStaticStr;

pub const RGBA_BYTES_PER_PIXEL: usize = 4;
pub const THUMB_EDGE: u32 = 192;
const MAX_THUMB_BYTES: usize = 256 * 1024;

/// The image crate's 512 MiB allocation ceiling, as RGBA pixels.
pub const MAX_PIXELS: u32 =
    (512 * 1024 * 1024) >> RGBA_BYTES_PER_PIXEL.ilog2();

#[derive(Debug, Clone, Copy, PartialEq, Eq, IntoStaticStr, FromRepr)]
#[repr(u8)]
#[strum(serialize_all = "lowercase")]
pub enum Format {
    Jpeg = 0,
    Png = 1,
    Gif = 2,
    Webp = 3,
    Bmp = 4,
    Tiff = 5,
    Avif = 6,
    Jxl = 7,
}

impl Format {
    /// Format for a page filename's extension. The same table decides what can
    /// decode and what gets listed as a page.
    pub fn from_name(name: &str) -> Option<Self> {
        use std::path::Path;

        let extension = Path::new(name)
            .extension()
            .and_then(|extension| extension.to_str())?
            .to_ascii_lowercase();
        Some(match extension.as_str() {
            "jpg" | "jpeg" => Self::Jpeg,
            "png" => Self::Png,
            "gif" => Self::Gif,
            "webp" => Self::Webp,
            "bmp" => Self::Bmp,
            "tif" | "tiff" => Self::Tiff,
            "avif" | "avifs" => Self::Avif,
            "jxl" => Self::Jxl,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    D8,
    D10,
    D12,
    D16,
}

impl Depth {
    pub const fn is_wide(self) -> bool {
        !matches!(self, Self::D8)
    }

    pub const fn bits(self) -> u8 {
        match self {
            Self::D8 => 8,
            Self::D10 => 10,
            Self::D12 => 12,
            Self::D16 => 16,
        }
    }

    pub const fn sample_bytes(self) -> usize {
        if self.is_wide() {
            size_of::<u16>()
        } else {
            size_of::<u8>()
        }
    }
}

/// Sample encoding. SDR pages are sRGB-class gamma; PQ pages are
/// absolute-luminance HDR, tone-mapped to SDR in the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    Srgb,
    Pq,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subsampling {
    Yuv420,
    Yuv422,
    Yuv444,
}

impl Subsampling {
    /// Chroma texels per luma texel on each axis.
    pub fn chroma_ratio(self) -> (f64, f64) {
        match self {
            Self::Yuv444 => (1.0, 1.0),
            Self::Yuv420 => (0.5, 0.5),
            Self::Yuv422 => (0.5, 1.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
    Identity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvSpec {
    pub subsampling: Subsampling,
    /// Limited (video) or full (JPEG) range quantization.
    pub full_range: bool,
    pub matrix: Matrix,
}

/// Native page dimensions and decoded format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageInfo {
    pub dims: (u32, u32),
    pub format: Format,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImageMeta {
    /// Decoded dimensions of this representation; may be downsampled from `page_dims`.
    pub width: u32,
    pub height: u32,
    /// Original unscaled page dimensions.
    pub page_dims: (u32, u32),
    pub format: Format,
    /// Sample encoding the renderer must undo before the framebuffer.
    pub transfer: Transfer,
    /// True when the decoded source has more than one frame.
    pub animated: bool,
}

impl ImageMeta {
    const fn still(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
    ) -> Self {
        Self {
            width,
            height,
            page_dims: (width, height),
            format,
            transfer,
            animated: false,
        }
    }

    pub const fn page_info(self) -> PageInfo {
        PageInfo {
            dims: self.page_dims,
            format: self.format,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureFault {
    pub dims: (u32, u32),
    pub max_edge: u32,
}

impl TextureFault {
    pub fn check_dims(
        dims: (u32, u32),
        max_edge: u32,
    ) -> Result<(), Self> {
        if dims.0 == 0
            || dims.1 == 0
            || dims.0 > max_edge
            || dims.1 > max_edge
        {
            return Err(Self { dims, max_edge });
        }
        Ok(())
    }
}

impl Display for TextureFault {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}x{} exceeds this GPU's {}-texel texture edge limit",
            self.dims.0, self.dims.1, self.max_edge
        )
    }
}

impl Error for TextureFault {}

/// Raw sample storage for a single image plane.
#[derive(Clone, PartialEq, Eq)]
pub enum Plane {
    U8(Box<[u8]>),
    U16(Box<[u16]>),
}

impl Plane {
    pub const fn is_wide(&self) -> bool {
        matches!(self, Self::U16(_))
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::U8(samples) => size_of_val(samples.as_ref()),
            Self::U16(samples) => size_of_val(samples.as_ref()),
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::U8(samples) => samples,
            Self::U16(samples) => bytemuck::cast_slice(samples),
        }
    }

    pub fn sample_f32(&self, index: usize) -> f32 {
        match self {
            Self::U8(samples) => {
                samples.get(index).copied().map_or(0.0, f32::from)
            }
            Self::U16(samples) => {
                samples.get(index).copied().map_or(0.0, f32::from)
            }
        }
    }

    pub fn transform(
        &self,
        dims: (u32, u32),
        orientation: Orientation,
    ) -> Self {
        match self {
            Self::U8(samples) => {
                Self::U8(transform_samples(samples, dims, orientation))
            }
            Self::U16(samples) => {
                Self::U16(transform_samples(samples, dims, orientation))
            }
        }
    }
}

/// Sample planes sharing one bit depth across color and optional alpha.
#[derive(Clone, PartialEq, Eq)]
pub struct PlaneSet<const PLANES: usize> {
    pub depth: Depth,
    pub planes: [Plane; PLANES],
    pub alpha: Option<Plane>,
}

#[derive(Clone, PartialEq, Eq)]
pub enum Pixels {
    /// Interleaved RGBA, `4 * width * height` bytes, row-major, top-first.
    Rgba8(Box<[u8]>),
    /// Planar grayscale, converted to RGB in the renderer's shader.
    Gray {
        full_range: bool,
        planes: PlaneSet<1>,
    },
    /// Planar YUV, converted to RGB in the renderer's shader.
    Yuv { spec: YuvSpec, planes: PlaneSet<3> },
}

impl Pixels {
    pub const fn depth(&self) -> Depth {
        match self {
            Self::Rgba8(_) => Depth::D8,
            Self::Gray { planes, .. } => planes.depth,
            Self::Yuv { planes, .. } => planes.depth,
        }
    }
}

/// Decoded image whose pixel extents and sample widths passed validation.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    meta: ImageMeta,
    pixels: Pixels,
}

impl Image {
    pub const fn page_info(&self) -> PageInfo {
        self.meta.page_info()
    }

    pub const fn width(&self) -> u32 {
        self.meta.width
    }

    pub const fn height(&self) -> u32 {
        self.meta.height
    }

    pub const fn pixels(&self) -> &Pixels {
        &self.pixels
    }

    pub const fn transfer(&self) -> Transfer {
        self.meta.transfer
    }

    pub const fn format(&self) -> Format {
        self.meta.format
    }

    pub const fn page_dims(&self) -> (u32, u32) {
        self.meta.page_dims
    }

    pub const fn animated(&self) -> bool {
        self.meta.animated
    }

    #[must_use = "discarding the result drops the image"]
    pub const fn with_animated(mut self, animated: bool) -> Self {
        self.meta.animated = animated;
        self
    }

    /// Build an sRGB RGBA8 resized representation of `self`, preserving
    /// `page_dims`, `format`, and `animated`.
    pub fn with_resized_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: Box<[u8]>,
    ) -> Result<Self, MsgError> {
        Self::from_parts(
            ImageMeta {
                width,
                height,
                transfer: Transfer::Srgb,
                ..self.meta
            },
            Pixels::Rgba8(rgba),
        )
    }

    fn from_parts(
        meta: ImageMeta,
        pixels: Pixels,
    ) -> Result<Self, MsgError> {
        const GRAY_PLANE_EXTENT_ERROR: &str = "gray plane extent";
        const YUV_PLANE_EXTENT_ERROR: &str = "yuv plane extent";

        let dims = (meta.width, meta.height);
        match &pixels {
            Pixels::Rgba8(bytes) => {
                validate_rgba_extent(
                    meta.width,
                    meta.height,
                    bytes.len(),
                )?;
            }
            Pixels::Gray { planes, .. } => {
                let expected = expected_plane_bytes(
                    dims,
                    planes.depth,
                    GRAY_PLANE_EXTENT_ERROR,
                )?;
                validate_plane(
                    &planes.planes[0],
                    planes.depth,
                    expected,
                    GRAY_PLANE_EXTENT_ERROR,
                )?;
                if let Some(alpha) = &planes.alpha {
                    validate_plane(
                        alpha,
                        planes.depth,
                        expected,
                        GRAY_PLANE_EXTENT_ERROR,
                    )?;
                }
            }
            Pixels::Yuv { spec, planes } => {
                let (_, chroma_dims) = plane_dims(dims, spec.subsampling);
                let expected_luma = expected_plane_bytes(
                    dims,
                    planes.depth,
                    YUV_PLANE_EXTENT_ERROR,
                )?;
                let expected_chroma = expected_plane_bytes(
                    chroma_dims,
                    planes.depth,
                    YUV_PLANE_EXTENT_ERROR,
                )?;
                let [luma, cb, cr] = &planes.planes;
                validate_plane(
                    luma,
                    planes.depth,
                    expected_luma,
                    YUV_PLANE_EXTENT_ERROR,
                )?;
                for chroma in [cb, cr] {
                    validate_plane(
                        chroma,
                        planes.depth,
                        expected_chroma,
                        YUV_PLANE_EXTENT_ERROR,
                    )?;
                }
                if let Some(alpha) = &planes.alpha {
                    validate_plane(
                        alpha,
                        planes.depth,
                        expected_luma,
                        YUV_PLANE_EXTENT_ERROR,
                    )?;
                }
            }
        }
        Ok(Self { meta, pixels })
    }

    pub fn rgba(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
        bytes: Box<[u8]>,
    ) -> Result<Self, MsgError> {
        Self::from_parts(
            ImageMeta::still(width, height, format, transfer),
            Pixels::Rgba8(bytes),
        )
    }

    pub fn gray(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
        full_range: bool,
        planes: PlaneSet<1>,
    ) -> Result<Self, MsgError> {
        Self::from_parts(
            ImageMeta::still(width, height, format, transfer),
            Pixels::Gray { full_range, planes },
        )
    }

    pub fn yuv(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
        spec: YuvSpec,
        planes: PlaneSet<3>,
    ) -> Result<Self, MsgError> {
        Self::from_parts(
            ImageMeta::still(width, height, format, transfer),
            Pixels::Yuv { spec, planes },
        )
    }

    pub fn gray_u8(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
        luma: Box<[u8]>,
    ) -> Result<Self, MsgError> {
        Self::gray(
            width,
            height,
            format,
            transfer,
            true,
            PlaneSet {
                depth: Depth::D8,
                planes: [Plane::U8(luma)],
                alpha: None,
            },
        )
    }

    pub fn gray_u16(
        width: u32,
        height: u32,
        format: Format,
        transfer: Transfer,
        depth: Depth,
        luma: Box<[u16]>,
    ) -> Result<Self, MsgError> {
        Self::gray(
            width,
            height,
            format,
            transfer,
            true,
            PlaneSet {
                depth,
                planes: [Plane::U16(luma)],
                alpha: None,
            },
        )
    }

    #[must_use = "discarding the result drops the image"]
    pub fn apply_orientation(mut self, orientation: Orientation) -> Self {
        if orientation == Orientation::NoTransforms {
            return self;
        }
        let dims = (self.meta.width, self.meta.height);
        debug_assert!(
            !(orientation_swaps_dims(orientation)
                && matches!(
                    &self.pixels,
                    Pixels::Yuv { spec, .. }
                        if spec.subsampling == Subsampling::Yuv422
                )),
            "rotated 4:2:2 must be rejected before orientation"
        );
        self.pixels = match &self.pixels {
            Pixels::Rgba8(bytes) => {
                Pixels::Rgba8(transform_rgba(bytes, dims, orientation))
            }
            Pixels::Gray { full_range, planes } => Pixels::Gray {
                full_range: *full_range,
                planes: PlaneSet {
                    depth: planes.depth,
                    planes: [planes.planes[0].transform(dims, orientation)],
                    alpha: planes
                        .alpha
                        .as_ref()
                        .map(|plane| plane.transform(dims, orientation)),
                },
            },
            Pixels::Yuv { spec, planes } => {
                let (luma_dims, chroma_dims) =
                    plane_dims(dims, spec.subsampling);
                let [luma, cb, cr] = &planes.planes;
                Pixels::Yuv {
                    spec: *spec,
                    planes: PlaneSet {
                        depth: planes.depth,
                        planes: [
                            luma.transform(luma_dims, orientation),
                            cb.transform(chroma_dims, orientation),
                            cr.transform(chroma_dims, orientation),
                        ],
                        alpha: planes.alpha.as_ref().map(|plane| {
                            plane.transform(luma_dims, orientation)
                        }),
                    },
                }
            }
        };
        let target_dims = oriented_dims(orientation, dims);
        self.meta.width = target_dims.0;
        self.meta.height = target_dims.1;
        self.meta.page_dims = target_dims;
        self
    }
}

/// Decoded 8-bit sRGB thumbnail ready for GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThumbImage {
    pub dims: (u32, u32),
    pub info: PageInfo,
    pub rgba: Vec<u8>,
}

/// Compact WebP thumbnail stored in the shared thumbnail database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedThumb {
    pub page_dims: (u32, u32),
    pub format: Format,
    pub webp: Vec<u8>,
}

impl EncodedThumb {
    pub fn is_valid_size(&self) -> bool {
        !self.webp.is_empty() && self.webp.len() <= MAX_THUMB_BYTES
    }
}

/// Pixel count of `(width, height)` when non-empty and within [`MAX_PIXELS`].
fn pixel_count(width: u32, height: u32) -> Option<u32> {
    width
        .checked_mul(height)
        .filter(|&count| (1..=MAX_PIXELS).contains(&count))
}

pub fn admit_dims(
    width: u32,
    height: u32,
    bad_dims_reason: &'static str,
) -> Result<u32, MsgError> {
    pixel_count(width, height)
        .ok_or_else(|| MsgError::from_static(bad_dims_reason))
}

pub fn rgba_byte_len(width: u32, height: u32) -> Result<usize, MsgError> {
    let pixels = admit_dims(width, height, "bad dimensions")?;
    (pixels as usize)
        .checked_mul(RGBA_BYTES_PER_PIXEL)
        .ok_or_else(|| MsgError::from_static("bad dimensions"))
}

fn validate_rgba_extent(
    width: u32,
    height: u32,
    bytes: usize,
) -> Result<(), MsgError> {
    if bytes != rgba_byte_len(width, height)? {
        return Err(MsgError::from_static("rgba extent"));
    }
    Ok(())
}

fn expected_plane_bytes(
    dims: (u32, u32),
    depth: Depth,
    extent_reason: &'static str,
) -> Result<usize, MsgError> {
    let samples = admit_dims(dims.0, dims.1, "bad dimensions")? as usize;
    samples
        .checked_mul(depth.sample_bytes())
        .ok_or_else(|| MsgError::from_static(extent_reason))
}

fn validate_plane(
    plane: &Plane,
    depth: Depth,
    expected_bytes: usize,
    extent_reason: &'static str,
) -> Result<(), MsgError> {
    if plane.is_wide() != depth.is_wide() {
        return Err(MsgError::from_static("plane depth mismatch"));
    }
    if plane.byte_len() != expected_bytes {
        return Err(MsgError::from_static(extent_reason));
    }
    Ok(())
}

pub fn plane_dims(
    size: (u32, u32),
    subsampling: Subsampling,
) -> ((u32, u32), (u32, u32)) {
    let (width, height) = size;
    match subsampling {
        Subsampling::Yuv420 => {
            ((width, height), (width.div_ceil(2), height.div_ceil(2)))
        }
        Subsampling::Yuv422 => {
            ((width, height), (width.div_ceil(2), height))
        }
        Subsampling::Yuv444 => ((width, height), (width, height)),
    }
}

pub fn orientation_swaps_dims(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

fn oriented_dims(
    orientation: Orientation,
    (width, height): (u32, u32),
) -> (u32, u32) {
    if orientation_swaps_dims(orientation) {
        (height, width)
    } else {
        (width, height)
    }
}

fn transform_rgba(
    bytes: &[u8],
    dims: (u32, u32),
    orientation: Orientation,
) -> Box<[u8]> {
    if bytes.is_empty() {
        return Box::new([]);
    }
    let (pixels, tail) = bytes.as_chunks::<RGBA_BYTES_PER_PIXEL>();
    debug_assert!(tail.is_empty(), "rgba buffer must be 4-byte aligned");
    transform_samples(pixels, dims, orientation)
        .into_vec()
        .into_flattened()
        .into_boxed_slice()
}

fn transform_samples<Sample>(
    samples: &[Sample],
    (width, height): (u32, u32),
    orientation: Orientation,
) -> Box<[Sample]>
where
    Sample: Copy,
{
    let (target_width, target_height) =
        oriented_dims(orientation, (width, height));
    let (width, height) = (width as usize, height as usize);
    debug_assert_eq!(
        samples.len(),
        width * height,
        "plane sample count must match dimensions"
    );
    let mut target_samples = Vec::with_capacity(samples.len());
    for target_y in 0..target_height as usize {
        for target_x in 0..target_width as usize {
            let (source_x, source_y) = match orientation {
                Orientation::NoTransforms => (target_x, target_y),
                Orientation::Rotate90 => (target_y, height - 1 - target_x),
                Orientation::Rotate180 => {
                    (width - 1 - target_x, height - 1 - target_y)
                }
                Orientation::Rotate270 => (width - 1 - target_y, target_x),
                Orientation::FlipHorizontal => {
                    (width - 1 - target_x, target_y)
                }
                Orientation::FlipVertical => {
                    (target_x, height - 1 - target_y)
                }
                Orientation::Rotate90FlipH => (target_y, target_x),
                Orientation::Rotate270FlipH => {
                    (width - 1 - target_y, height - 1 - target_x)
                }
            };
            #[expect(
                clippy::indexing_slicing,
                reason = "source coordinates stay within (width, height)"
            )]
            target_samples.push(samples[source_y * width + source_x]);
        }
    }
    target_samples.into_boxed_slice()
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;

    #[test]
    fn format_from_name_matches_supported_extensions() {
        assert_eq!(Format::from_name("a.JPG"), Some(Format::Jpeg));
        assert_eq!(Format::from_name("a.tiff"), Some(Format::Tiff));
        assert_eq!(Format::from_name("a.avif"), Some(Format::Avif));
        assert_eq!(Format::from_name("a.jxl"), Some(Format::Jxl));
        assert_eq!(Format::from_name("cover.cbz"), None);
        assert_eq!(Format::from_name("noext"), None);
    }

    #[test]
    fn constructor_caps() {
        const WIDE_EDGE: u32 = 32_768;

        Image::rgba(
            WIDE_EDGE,
            1,
            Format::Png,
            Transfer::Srgb,
            vec![0_u8; 4 * WIDE_EDGE as usize].into_boxed_slice(),
        )
        .expect("tall or wide strip under MAX_PIXELS constructs");
        assert_eq!(
            Image::rgba(
                0,
                10,
                Format::Png,
                Transfer::Srgb,
                Box::default(),
            )
            .err(),
            Some(MsgError::from_static("bad dimensions"))
        );
        // Over the pixel-count cap must reject the page before any buffer
        // is sized for it.
        assert_eq!(
            Image::rgba(
                WIDE_EDGE,
                WIDE_EDGE,
                Format::Png,
                Transfer::Srgb,
                Box::default()
            )
            .err(),
            Some(MsgError::from_static("bad dimensions"))
        );
    }

    #[test]
    fn gray_and_yuv_planes() {
        assert_eq!(
            plane_dims((5, 3), Subsampling::Yuv420),
            ((5, 3), (3, 2))
        );
        assert_eq!(
            plane_dims((5, 3), Subsampling::Yuv422),
            ((5, 3), (3, 3))
        );
        assert_eq!(
            plane_dims((5, 3), Subsampling::Yuv444),
            ((5, 3), (5, 3))
        );

        let _page = Image::gray(
            32,
            16,
            Format::Avif,
            Transfer::Srgb,
            true,
            PlaneSet {
                depth: Depth::D10,
                planes: [Plane::U16(vec![0; 32 * 16].into_boxed_slice())],
                alpha: None,
            },
        )
        .expect("gray page constructs");

        assert_eq!(
            Image::gray(
                32,
                16,
                Format::Avif,
                Transfer::Srgb,
                true,
                PlaneSet {
                    depth: Depth::D10,
                    planes: [Plane::U16(Box::new([]))],
                    alpha: None,
                },
            )
            .err(),
            Some(MsgError::from_static("gray plane extent"))
        );
        assert_eq!(
            Image::gray(
                32,
                16,
                Format::Avif,
                Transfer::Srgb,
                true,
                PlaneSet {
                    depth: Depth::D10,
                    planes: [Plane::U16(
                        vec![0; 32 * 16].into_boxed_slice()
                    )],
                    alpha: Some(Plane::U16(vec![0; 5].into_boxed_slice())),
                },
            )
            .err(),
            Some(MsgError::from_static("gray plane extent"))
        );
        assert_eq!(
            Image::gray(
                4,
                2,
                Format::Avif,
                Transfer::Srgb,
                true,
                PlaneSet {
                    depth: Depth::D10,
                    planes: [Plane::U8(vec![0; 4 * 2].into_boxed_slice())],
                    alpha: None,
                },
            )
            .err(),
            Some(MsgError::from_static("plane depth mismatch"))
        );
        assert_eq!(
            Image::yuv(
                4,
                2,
                Format::Avif,
                Transfer::Srgb,
                YuvSpec {
                    subsampling: Subsampling::Yuv420,
                    full_range: true,
                    matrix: Matrix::Bt601,
                },
                PlaneSet {
                    depth: Depth::D8,
                    planes: [
                        Plane::U8(vec![0; 4 * 2].into_boxed_slice()),
                        Plane::U8(Box::new([])),
                        Plane::U8(Box::new([])),
                    ],
                    alpha: None,
                },
            )
            .err(),
            Some(MsgError::from_static("yuv plane extent"))
        );
    }

    #[test]
    fn orientation_maps_samples() {
        use image::DynamicImage;
        use image::GrayImage;

        const ALL_ORIENTATIONS: [Orientation; 8] = [
            Orientation::NoTransforms,
            Orientation::Rotate90,
            Orientation::Rotate180,
            Orientation::Rotate270,
            Orientation::FlipHorizontal,
            Orientation::FlipVertical,
            Orientation::Rotate90FlipH,
            Orientation::Rotate270FlipH,
        ];

        for (dims, samples) in [
            ((3_u32, 2_u32), b"ABCDEF".as_slice()),
            ((1_u32, 1_u32), b"Z".as_slice()),
        ] {
            for orientation in ALL_ORIENTATIONS {
                let page = Image::gray_u8(
                    dims.0,
                    dims.1,
                    Format::Avif,
                    Transfer::Srgb,
                    samples.to_vec().into_boxed_slice(),
                )
                .expect("gray page constructs")
                .apply_orientation(orientation);
                let mut reference = DynamicImage::ImageLuma8(
                    GrayImage::from_raw(dims.0, dims.1, samples.to_vec())
                        .expect("reference gray dims"),
                );
                reference.apply_orientation(orientation);
                let expected_dims = if orientation_swaps_dims(orientation)
                {
                    (dims.1, dims.0)
                } else {
                    dims
                };
                assert_eq!(
                    (page.width(), page.height()),
                    expected_dims,
                    "{dims:?} {orientation:?}"
                );
                assert_eq!(
                    page.page_dims(),
                    expected_dims,
                    "{dims:?} {orientation:?}"
                );
                assert_eq!(
                    (reference.width(), reference.height()),
                    expected_dims,
                    "{dims:?} {orientation:?}"
                );
                let expected_bytes = reference.into_luma8().into_raw();
                assert!(matches!(
                    page.pixels(),
                    Pixels::Gray {
                        planes: PlaneSet {
                            planes: [Plane::U8(luma)],
                            ..
                        },
                        ..
                    } if **luma == *expected_bytes
                ));
            }
        }
    }
}
