//! GPU page textures, shared 1x1 stubs, source uniforms, and upload helpers.

#![expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "scoped to GL helpers sharing one current-context invariant"
)]

use std::sync::Arc;

use egui_glow::glow;
use egui_glow::glow::Context;
use egui_glow::glow::HasContext as _;
use egui_glow::glow::PixelUnpackData;
use egui_glow::glow::Program;
use egui_glow::glow::Texture;
use egui_glow::glow::UniformLocation;
use indoc::indoc;

use super::cache::Role;
use super::gl;
use super::gl::BASE_MIP_LEVEL;
use super::gl::NO_BORDER;
use crate::image::color;
use crate::image::color::Transform;
use crate::image::pixels::Depth;
use crate::image::pixels::Image;
use crate::image::pixels::Pixels;
use crate::image::pixels::Plane;
use crate::image::pixels::RGBA_BYTES_PER_PIXEL;
use crate::image::pixels::ThumbImage;
use crate::image::pixels::Transfer;

const RGBA_UNPACK_ALIGNMENT: i32 = 4;
const PLANE_UNPACK_ALIGNMENT: i32 = 1;

const PIXEL_LAYOUT_RGBA: i32 = 0;
const PIXEL_LAYOUT_PLANAR: i32 = 1;

const TRANSFER_SRGB: i32 = 0;
const TRANSFER_PQ: i32 = 1;

pub const SOURCE_SAMPLERS: [(i32, &str); 4] = [
    (0, "u_rgba_or_luma"),
    (1, "u_cb"),
    (2, "u_cr"),
    (3, "u_alpha"),
];

pub const GLSL_SOURCE_HEADER: &str = indoc! {"
    uniform int u_transfer_code;             // TRANSFER_SRGB or TRANSFER_PQ
    uniform int u_pixel_layout;              // PIXEL_LAYOUT_RGBA or PIXEL_LAYOUT_PLANAR
    uniform vec2 u_chroma_uv_per_step;       // step -> chroma texture UV
    uniform mat3 u_color_matrix;             // storage samples -> gamma RGB
    uniform vec3 u_color_offset;             // u_color_matrix times the quantization anchors
    uniform float u_alpha_normalization;     // depth normalize of the alpha sample; 1.0 for 8-bit storage
    uniform sampler2D u_rgba_or_luma;
    uniform sampler2D u_cb;
    uniform sampler2D u_cr;
    uniform sampler2D u_alpha;
    const int PIXEL_LAYOUT_RGBA = 0;
    const int PIXEL_LAYOUT_PLANAR = 1;
    const int TRANSFER_SRGB = 0;
    const int TRANSFER_PQ = 1;
    // ST 2084 constants.
    const float PQ_M1 = 2610.0 / 16384.0;
    const float PQ_M2 = 2523.0 / 4096.0 * 128.0;
    const float PQ_C1 = 3424.0 / 4096.0;
    const float PQ_C2 = 2413.0 / 4096.0 * 32.0;
    const float PQ_C3 = 2392.0 / 4096.0 * 32.0;
    // PQ is absolute: diffuse white (203 nit) maps to display white and
    // brighter highlights clip, the fixed HDR->SDR compromise.
    const float PQ_DIFFUSE_WHITE_NITS = 203.0;
    const float PQ_PEAK_NITS = 10000.0;
    const float SRGB_LINEAR_THRESHOLD = 0.0031308;
    const float SRGB_LINEAR_SLOPE = 12.92;
    const float SRGB_GAMMA_SCALE = 1.055;
    const float SRGB_GAMMA_OFFSET = 0.055;
    const float SRGB_GAMMA_EXPONENT = 2.4;
    vec3 to_srgb(vec3 encoded_rgb) {
        if (u_transfer_code == TRANSFER_SRGB) {
            return encoded_rgb;
        }
        vec3 pq_scaled = pow(clamp(encoded_rgb, 0.0, 1.0), vec3(1.0 / PQ_M2));
        vec3 luminance_nits = PQ_PEAK_NITS * pow(max(pq_scaled - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * pq_scaled), vec3(1.0 / PQ_M1));
        vec3 sdr_linear = clamp(luminance_nits / PQ_DIFFUSE_WHITE_NITS, 0.0, 1.0);
        return mix(
            sdr_linear * SRGB_LINEAR_SLOPE,
            SRGB_GAMMA_SCALE * pow(sdr_linear, vec3(1.0 / SRGB_GAMMA_EXPONENT)) - SRGB_GAMMA_OFFSET,
            step(vec3(SRGB_LINEAR_THRESHOLD), sdr_linear));
    }
"};

const fn transfer_code(transfer: Transfer) -> i32 {
    match transfer {
        Transfer::Srgb => TRANSFER_SRGB,
        Transfer::Pq => TRANSFER_PQ,
    }
}

pub struct SharedStubs {
    gl: Arc<Context>,
    opaque_alpha: Texture,
    neutral_chroma: Texture,
}

impl SharedStubs {
    pub fn new(gl: Arc<Context>) -> Self {
        const OPAQUE_ALPHA_8BIT: u8 = u8::MAX;
        const STUB_DIMS: (u32, u32) = (1, 1);

        let opaque_alpha = upload_plane_bytes(
            &gl,
            &[OPAQUE_ALPHA_8BIT],
            false,
            STUB_DIMS,
            MagnificationFilter::Linear,
        );
        gl::label(
            &gl,
            glow::TEXTURE,
            opaque_alpha.0.get(),
            "stub opaque alpha",
        );
        let neutral_chroma = upload_plane_bytes(
            &gl,
            &[color::CHROMA_NEUTRAL_8BIT],
            false,
            STUB_DIMS,
            MagnificationFilter::Linear,
        );
        gl::label(
            &gl,
            glow::TEXTURE,
            neutral_chroma.0.get(),
            "stub neutral chroma",
        );
        Self {
            gl,
            opaque_alpha,
            neutral_chroma,
        }
    }
}

impl Drop for SharedStubs {
    fn drop(&mut self) {
        // SAFETY: Context is current (`PageRenderer` drops before `Window`'s
        // context) and `self` owns both stub textures.
        unsafe {
            self.gl.delete_texture(self.opaque_alpha);
            self.gl.delete_texture(self.neutral_chroma);
        }
    }
}

struct PlanarTexture {
    luma: Texture,
    cb: Option<Texture>,
    cr: Option<Texture>,
    alpha: Option<Texture>,
    /// Luma texel -> chroma UV, subsample-folded for this texture's dims.
    chroma_uv_per_luma_texel: (f64, f64),
    color_conversion: Transform,
    /// Storage-sample normalization for the alpha plane.
    alpha_normalization: f32,
}

enum PixelLayout {
    Rgba { texture: Texture },
    Planar(PlanarTexture),
}

pub struct SourceUniforms {
    transfer_code: UniformLocation,
    pixel_layout: UniformLocation,
    chroma_uv_per_step: UniformLocation,
    color_matrix: UniformLocation,
    color_offset: UniformLocation,
    alpha_normalization: UniformLocation,
}

impl SourceUniforms {
    pub fn lookup(gl: &Context, program: Program) -> Self {
        let location =
            |name: &str| gl::uniform_location(gl, program, name);
        Self {
            transfer_code: location("u_transfer_code"),
            pixel_layout: location("u_pixel_layout"),
            chroma_uv_per_step: location("u_chroma_uv_per_step"),
            color_matrix: location("u_color_matrix"),
            color_offset: location("u_color_offset"),
            alpha_normalization: location("u_alpha_normalization"),
        }
    }

    pub fn bind(
        &self,
        gl: &Context,
        source: &PageTexture,
        stubs: &SharedStubs,
        luma_texels_per_step: (f64, f64),
    ) {
        // SAFETY: Context is current; `self` belongs to the active program and textures are live.
        unsafe {
            gl.uniform_1_i32(
                Some(&self.transfer_code),
                transfer_code(source.transfer),
            );
            match &source.layout {
                PixelLayout::Rgba { texture } => {
                    gl.uniform_1_i32(
                        Some(&self.pixel_layout),
                        PIXEL_LAYOUT_RGBA,
                    );
                    gl.active_texture(glow::TEXTURE0);
                    gl.bind_texture(glow::TEXTURE_2D, Some(*texture));
                }
                PixelLayout::Planar(planar) => {
                    gl.uniform_1_i32(
                        Some(&self.pixel_layout),
                        PIXEL_LAYOUT_PLANAR,
                    );
                    gl.uniform_2_f32(
                        Some(&self.chroma_uv_per_step),
                        gl::coord(
                            planar.chroma_uv_per_luma_texel.0
                                * luma_texels_per_step.0,
                        ),
                        gl::coord(
                            planar.chroma_uv_per_luma_texel.1
                                * luma_texels_per_step.1,
                        ),
                    );
                    gl.uniform_1_f32(
                        Some(&self.alpha_normalization),
                        planar.alpha_normalization,
                    );
                    gl.uniform_matrix_3_f32_slice(
                        Some(&self.color_matrix),
                        false,
                        &planar.color_conversion.matrix,
                    );
                    gl.uniform_3_f32(
                        Some(&self.color_offset),
                        planar.color_conversion.offset[0],
                        planar.color_conversion.offset[1],
                        planar.color_conversion.offset[2],
                    );
                    for (unit, texture) in [
                        (glow::TEXTURE0, planar.luma),
                        (
                            glow::TEXTURE1,
                            planar.cb.unwrap_or(stubs.neutral_chroma),
                        ),
                        (
                            glow::TEXTURE2,
                            planar.cr.unwrap_or(stubs.neutral_chroma),
                        ),
                        (
                            glow::TEXTURE3,
                            planar.alpha.unwrap_or(stubs.opaque_alpha),
                        ),
                    ] {
                        gl.active_texture(unit);
                        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                    }
                }
            }
        }
    }
}

/// GPU texture state for one cached page role.
pub struct PageTexture {
    gl: Arc<Context>,
    dims: (u32, u32),
    transfer: Transfer,
    needs_dither: bool,
    layout: PixelLayout,
}

impl PageTexture {
    pub const fn dims(&self) -> (u32, u32) {
        self.dims
    }

    pub const fn needs_dither(&self) -> bool {
        self.needs_dither
    }

    pub fn upload_page(gl: Arc<Context>, image: &Image) -> Self {
        use crate::image::pixels;

        let dims = (image.width(), image.height());
        let magnification = magnification_filter(dims, image.page_dims());
        let layout = match image.pixels() {
            Pixels::Rgba8(rgba_bytes) => PixelLayout::Rgba {
                texture: upload_rgba(&gl, rgba_bytes, dims, magnification),
            },
            Pixels::Gray { full_range, planes } => upload_planar_layout(
                &gl,
                &planes.planes[0],
                None,
                planes.alpha.as_ref(),
                planes.depth,
                color::gray_color_conversion(planes.depth, *full_range),
                (dims, magnification),
            ),
            Pixels::Yuv { spec, planes } => {
                let [luma, cb, cr] = &planes.planes;
                let (luma_dims, chroma_dims) =
                    pixels::plane_dims(dims, spec.subsampling);
                upload_planar_layout(
                    &gl,
                    luma,
                    Some(ChromaPlanes {
                        cb,
                        cr,
                        dims: chroma_dims,
                        ratio: spec.subsampling.chroma_ratio(),
                    }),
                    planes.alpha.as_ref(),
                    planes.depth,
                    color::yuv_color_conversion(
                        planes.depth,
                        spec.full_range,
                        spec.matrix,
                    ),
                    (luma_dims, magnification),
                )
            }
        };
        Self {
            gl,
            dims,
            transfer: image.transfer(),
            needs_dither: needs_dither(
                image.transfer(),
                image.pixels().depth(),
            ),
            layout,
        }
    }

    pub fn upload_thumb(gl: Arc<Context>, thumb: &ThumbImage) -> Self {
        let magnification =
            magnification_filter(thumb.dims, thumb.info.dims);
        let texture =
            upload_rgba(&gl, &thumb.rgba, thumb.dims, magnification);
        Self {
            gl,
            dims: thumb.dims,
            transfer: Transfer::Srgb,
            needs_dither: false,
            layout: PixelLayout::Rgba { texture },
        }
    }

    pub fn try_update_rgba(&self, image: &Image) -> bool {
        let texture_dims = (image.width(), image.height());
        if let PixelLayout::Rgba { texture } = self.layout
            && self.dims == texture_dims
            && self.transfer == image.transfer()
            && let Pixels::Rgba8(bytes) = image.pixels()
        {
            update_rgba(&self.gl, texture, bytes, texture_dims);
            true
        } else {
            false
        }
    }

    pub fn label(&self, page: usize, role: Role) {
        if !self.gl.supports_debug() {
            return;
        }
        let slot_label: &'static str = role.into();
        match &self.layout {
            PixelLayout::Rgba { texture } => gl::label(
                &self.gl,
                glow::TEXTURE,
                texture.0.get(),
                &format!("page {page} {slot_label} rgba"),
            ),
            PixelLayout::Planar(planar) => {
                gl::label(
                    &self.gl,
                    glow::TEXTURE,
                    planar.luma.0.get(),
                    &format!("page {page} {slot_label} luma"),
                );
                for (texture, name) in [
                    (planar.cb, "cb"),
                    (planar.cr, "cr"),
                    (planar.alpha, "alpha"),
                ] {
                    if let Some(plane_texture) = texture {
                        gl::label(
                            &self.gl,
                            glow::TEXTURE,
                            plane_texture.0.get(),
                            &format!("page {page} {slot_label} {name}"),
                        );
                    }
                }
            }
        }
    }
}

impl Drop for PageTexture {
    fn drop(&mut self) {
        // SAFETY: `Session` drops `PageRenderer` while `Window`'s context is
        // still current and alive, and `self` owns these texture handles
        // uniquely (`None` slots point to shared stubs owned by `PageRenderer`).
        unsafe {
            match &self.layout {
                PixelLayout::Rgba { texture } => {
                    self.gl.delete_texture(*texture);
                }
                PixelLayout::Planar(planar) => {
                    self.gl.delete_texture(planar.luma);
                    for texture in [planar.cb, planar.cr, planar.alpha]
                        .into_iter()
                        .flatten()
                    {
                        self.gl.delete_texture(texture);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum MagnificationFilter {
    Nearest,
    Linear,
}

impl MagnificationFilter {
    fn gl_filter(self) -> u32 {
        match self {
            Self::Nearest => glow::NEAREST,
            Self::Linear => glow::LINEAR,
        }
    }
}

fn magnification_filter(
    texture_dims: (u32, u32),
    page_dims: (u32, u32),
) -> MagnificationFilter {
    if texture_dims == page_dims {
        MagnificationFilter::Nearest
    } else {
        MagnificationFilter::Linear
    }
}

/// Dither hides precision loss from a PQ or >8-bit source; 8-bit sRGB
/// has none.
const fn needs_dither(transfer: Transfer, depth: Depth) -> bool {
    matches!(transfer, Transfer::Pq) || depth.is_wide()
}

fn upload_rgba(
    gl: &Context,
    data: &[u8],
    texture_dims: (u32, u32),
    magnification: MagnificationFilter,
) -> Texture {
    assert_eq!(
        data.len(),
        texture_dims.0 as usize
            * texture_dims.1 as usize
            * RGBA_BYTES_PER_PIXEL,
        "rgba byte length"
    );
    let texture = gl::create_2d_texture(
        gl,
        glow::LINEAR,
        magnification.gl_filter(),
        None,
    );
    // SAFETY: `create_2d_texture` leaves `texture` bound on the current
    // context and `data` matches `texture_dims.0 * texture_dims.1 * 4` RGBA8 bytes.
    unsafe {
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, RGBA_UNPACK_ALIGNMENT);
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            BASE_MIP_LEVEL,
            glow::RGBA8.cast_signed(),
            gl::size(texture_dims.0),
            gl::size(texture_dims.1),
            NO_BORDER,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            PixelUnpackData::Slice(Some(data)),
        );
    }
    texture
}

fn update_rgba(
    gl: &Context,
    texture: Texture,
    data: &[u8],
    texture_dims: (u32, u32),
) {
    assert_eq!(
        data.len(),
        texture_dims.0 as usize
            * texture_dims.1 as usize
            * RGBA_BYTES_PER_PIXEL,
        "rgba byte length"
    );
    // SAFETY: `texture` is owned live by a `PageTexture` entry on the current
    // context, and `data` matches `texture_dims.0 * texture_dims.1 * 4` RGBA8 bytes.
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, RGBA_UNPACK_ALIGNMENT);
        gl.tex_sub_image_2d(
            glow::TEXTURE_2D,
            BASE_MIP_LEVEL,
            0,
            0,
            gl::size(texture_dims.0),
            gl::size(texture_dims.1),
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            PixelUnpackData::Slice(Some(data)),
        );
    }
}

fn upload_plane(
    gl: &Context,
    plane: &Plane,
    plane_dims: (u32, u32),
    magnification: MagnificationFilter,
) -> Texture {
    upload_plane_bytes(
        gl,
        plane.as_bytes(),
        plane.is_wide(),
        plane_dims,
        magnification,
    )
}

fn upload_plane_bytes(
    gl: &Context,
    data: &[u8],
    is_wide: bool,
    plane_dims: (u32, u32),
    magnification: MagnificationFilter,
) -> Texture {
    let sample_bytes = if is_wide {
        size_of::<u16>()
    } else {
        size_of::<u8>()
    };
    let (internal_format, pixel_type) = if is_wide {
        (glow::R16, glow::UNSIGNED_SHORT)
    } else {
        (glow::R8, glow::UNSIGNED_BYTE)
    };
    assert_eq!(
        data.len(),
        plane_dims.0 as usize * plane_dims.1 as usize * sample_bytes,
        "plane byte length"
    );
    let texture = gl::create_2d_texture(
        gl,
        glow::LINEAR,
        magnification.gl_filter(),
        None,
    );
    // SAFETY: `create_2d_texture` leaves `texture` bound on the current
    // context and `data` matches `plane_dims.0 * plane_dims.1 * sample_bytes` bytes.
    unsafe {
        // Odd row widths: GL's default 4-byte unpack alignment would desync
        // every row after the first.
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, PLANE_UNPACK_ALIGNMENT);
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            BASE_MIP_LEVEL,
            internal_format.cast_signed(),
            gl::size(plane_dims.0),
            gl::size(plane_dims.1),
            NO_BORDER,
            glow::RED,
            pixel_type,
            PixelUnpackData::Slice(Some(data)),
        );
    }
    texture
}

struct ChromaPlanes<'planes> {
    cb: &'planes Plane,
    cr: &'planes Plane,
    dims: (u32, u32),
    ratio: (f64, f64),
}

fn upload_planar_layout(
    gl: &Context,
    luma: &Plane,
    chroma: Option<ChromaPlanes<'_>>,
    alpha: Option<&Plane>,
    depth: Depth,
    color_conversion: Transform,
    luma_target: ((u32, u32), MagnificationFilter),
) -> PixelLayout {
    const UNUSED_CHROMA_UV_PER_LUMA_TEXEL: (f64, f64) = (1.0, 1.0);

    let (texture_dims, magnification) = luma_target;
    let luma_texture = upload_plane(gl, luma, texture_dims, magnification);
    let (
        blue_chroma_texture,
        red_chroma_texture,
        chroma_uv_per_luma_texel,
    ) = chroma.map_or(
        (None, None, UNUSED_CHROMA_UV_PER_LUMA_TEXEL),
        |planes| {
            let chroma_texels =
                (f64::from(planes.dims.0), f64::from(planes.dims.1));
            (
                Some(upload_plane(
                    gl,
                    planes.cb,
                    planes.dims,
                    MagnificationFilter::Linear,
                )),
                Some(upload_plane(
                    gl,
                    planes.cr,
                    planes.dims,
                    MagnificationFilter::Linear,
                )),
                (
                    planes.ratio.0 / chroma_texels.0,
                    planes.ratio.1 / chroma_texels.1,
                ),
            )
        },
    );
    let (alpha_texture, alpha_normalization) = alpha.map_or_else(
        || (None, color::depth_normalization(Depth::D8)),
        |alpha_plane| {
            (
                Some(upload_plane(
                    gl,
                    alpha_plane,
                    texture_dims,
                    magnification,
                )),
                color::depth_normalization(depth),
            )
        },
    );
    PixelLayout::Planar(PlanarTexture {
        luma: luma_texture,
        cb: blue_chroma_texture,
        cr: red_chroma_texture,
        alpha: alpha_texture,
        chroma_uv_per_luma_texel,
        color_conversion,
        alpha_normalization,
    })
}
