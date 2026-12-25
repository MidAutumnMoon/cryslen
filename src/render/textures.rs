//! GPU page texture store, upload/update, shared 1x1 stubs, and direct quad pass.

#![expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "scoped to GL helpers sharing one current-context invariant"
)]

use std::sync::Arc;

use egui_glow::glow;
use egui_glow::glow::Context;
use egui_glow::glow::HasContext as _;
use egui_glow::glow::PixelUnpackData;
use egui_glow::glow::Texture;
use egui_glow::glow::UniformLocation;
use indoc::indoc;

use crate::image::color;
use crate::image::color::Transform;
use crate::image::pixels::Depth;
use crate::image::pixels::Image;
use crate::image::pixels::PageInfo;
use crate::image::pixels::Pixels;
use crate::image::pixels::Plane;
use crate::image::pixels::RGBA_BYTES_PER_PIXEL;
use crate::image::pixels::TextureFault;
use crate::image::pixels::ThumbImage;
use crate::image::pixels::Transfer;
use crate::render::cache::Role;
use crate::render::cache::Slot;
use crate::render::cache::SlotTable;
use crate::render::lanczos::Resampler;
use crate::render::program;
use crate::render::program::BASE_MIP_LEVEL;
use crate::render::program::DrawSource;
use crate::render::program::DrawTarget;
use crate::render::program::EmptyVao;
use crate::render::program::PixelLayout;
use crate::render::program::PlanarTexture;
use crate::render::program::QuadUniforms;
use crate::render::program::SeatGeometry;
use crate::render::program::ShaderPipeline;
use crate::render::program::SourceUniforms;
use crate::render::program::StubTextures;

const RGBA_UNPACK_ALIGNMENT: i32 = 4;
const PLANE_UNPACK_ALIGNMENT: i32 = 1;

const PAGE_FRAGMENT_BODY: &str = indoc! {"
    in vec2 v_seat_px;
    layout(location = 0) out vec4 out_color;
    uniform vec2 u_page_uv_per_screen_px;
    uniform int u_dither;                    // 0 = 8-bit sRGB, 1 = PQ or >8-bit source
    void main() {
        // Fragment centers land on texel centers at 1:1 zoom with
        // whole-pixel origins.
        vec2 seat_px = v_seat_px;
        float dither = 0.0;
        if (u_dither != 0) {
            dither = dither_offset(gl_FragCoord.xy);
        }
        if (u_pixel_layout == PIXEL_LAYOUT_RGBA) {
            vec4 rgba_texel = texture(u_rgba_or_luma, seat_px * u_page_uv_per_screen_px);
            vec3 rgb = clamp(to_srgb(rgba_texel.rgb) + dither, 0.0, 1.0);
            out_color = vec4(rgb * rgba_texel.a, rgba_texel.a);
            return;
        }
        vec3 planar_samples = vec3(
            texture(u_rgba_or_luma, seat_px * u_page_uv_per_screen_px).r,
            texture(u_cb, seat_px * u_chroma_uv_per_step).r,
            texture(u_cr, seat_px * u_chroma_uv_per_step).r);
        float alpha = texture(u_alpha, seat_px * u_page_uv_per_screen_px).r * u_alpha_normalization;
        vec3 rgb = clamp(to_srgb(u_color_matrix * planar_samples - u_color_offset) + dither, 0.0, 1.0);
        out_color = vec4(rgb * alpha, alpha);
    }
"};

#[derive(Debug, Clone, Copy)]
pub struct DrawQuad {
    pub page: usize,
    pub origin: (f64, f64),
    pub size: (f64, f64),
}

struct SharedStubs {
    gl: Arc<Context>,
    textures: StubTextures,
}

impl SharedStubs {
    fn new(gl: Arc<Context>) -> Self {
        const OPAQUE_ALPHA_8BIT: u8 = u8::MAX;
        const STUB_DIMS: (u32, u32) = (1, 1);

        let opaque_alpha = upload_plane_bytes(
            &gl,
            &[OPAQUE_ALPHA_8BIT],
            false,
            STUB_DIMS,
            MagnificationFilter::Linear,
        );
        program::label(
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
        program::label(
            &gl,
            glow::TEXTURE,
            neutral_chroma.0.get(),
            "stub neutral chroma",
        );
        Self {
            gl,
            textures: StubTextures {
                opaque_alpha,
                neutral_chroma,
            },
        }
    }
}

impl Drop for SharedStubs {
    fn drop(&mut self) {
        // SAFETY: Context is current (`Window` drop order) and `self` owns both stub textures.
        unsafe {
            self.gl.delete_texture(self.textures.opaque_alpha);
            self.gl.delete_texture(self.textures.neutral_chroma);
        }
    }
}

struct Pipeline {
    shader: ShaderPipeline,
    quad: QuadUniforms,
    page_uv_per_screen_px: UniformLocation,
    dither: UniformLocation,
    source: SourceUniforms,
}

fn create_pipeline(gl: Arc<Context>) -> eros::Result<Pipeline> {
    use crate::render::program::GLSL_BAYER4;
    use crate::render::program::GLSL_SOURCE_HEADER;
    use crate::render::program::GLSL_VERSION;
    use crate::render::program::SOURCE_SAMPLERS;
    use crate::render::program::VERTEX_SHADER_SOURCE;

    let shader = program::link(
        gl,
        VERTEX_SHADER_SOURCE,
        &[
            GLSL_VERSION,
            GLSL_SOURCE_HEADER,
            GLSL_BAYER4,
            PAGE_FRAGMENT_BODY,
        ],
        &SOURCE_SAMPLERS,
        "page program",
    )?;
    let location = |name: &str| {
        program::uniform_location(&shader.gl, shader.program, name)
    };
    let quad = QuadUniforms::lookup(&shader.gl, shader.program);
    let source = SourceUniforms::lookup(&shader.gl, shader.program);
    Ok(Pipeline {
        quad,
        page_uv_per_screen_px: location("u_page_uv_per_screen_px"),
        dither: location("u_dither"),
        source,
        shader,
    })
}

/// One cached role's GPU state.
pub struct PageTexture {
    gl: Arc<Context>,
    texture_dims: (u32, u32),
    page_info: PageInfo,
    animated: bool,
    transfer: Transfer,
    needs_dither: bool,
    layout: PixelLayout,
}

impl PageTexture {
    const fn as_draw_source(&self) -> DrawSource<'_> {
        DrawSource {
            dims: self.texture_dims,
            transfer: self.transfer,
            needs_dither: self.needs_dither,
            layout: &self.layout,
        }
    }
}

impl Slot for PageTexture {
    fn page_info(&self) -> PageInfo {
        self.page_info
    }

    fn is_animated(&self) -> bool {
        self.animated
    }
}

impl Drop for PageTexture {
    fn drop(&mut self) {
        // SAFETY: `Window` drops `PageRenderer` while the context is still
        // current and alive, and `self` owns these texture handles uniquely
        // (`None` slots point to shared stubs owned by `PageRenderer`).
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

pub struct PageRenderer {
    gl: Arc<Context>,
    vao: EmptyVao,
    pipeline: Pipeline,
    resampler: Resampler,
    stubs: SharedStubs,
    cache: SlotTable<PageTexture>,
    max_texture_edge: u32,
}

impl PageRenderer {
    pub fn new(gl: Arc<Context>) -> eros::Result<Self> {
        use crate::image::pixels::THUMB_EDGE;

        // SAFETY: MAX_TEXTURE_SIZE is a pure query on the current context.
        let gl_max_edge =
            unsafe { gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) };
        let Ok(max_texture_edge) = u32::try_from(gl_max_edge) else {
            eros::bail!("GL MAX_TEXTURE_SIZE is not a positive GLint");
        };
        if max_texture_edge < THUMB_EDGE {
            return Err(eros::error!(
                "GL MAX_TEXTURE_SIZE ({max_texture_edge}) is below THUMB_EDGE ({THUMB_EDGE})",
            ));
        }
        let vao = EmptyVao::new(Arc::clone(&gl), "page quad")?;
        let pipeline = create_pipeline(Arc::clone(&gl))?;
        let resampler = Resampler::new(Arc::clone(&gl), gl_max_edge)?;
        let stubs = SharedStubs::new(Arc::clone(&gl));
        Ok(Self {
            gl,
            vao,
            pipeline,
            resampler,
            stubs,
            cache: SlotTable::default(),
            max_texture_edge,
        })
    }

    #[must_use]
    pub const fn max_texture_edge(&self) -> u32 {
        self.max_texture_edge
    }

    #[must_use]
    pub const fn cache(&self) -> &SlotTable<PageTexture> {
        &self.cache
    }

    pub const fn cache_mut(&mut self) -> &mut SlotTable<PageTexture> {
        &mut self.cache
    }

    /// Upload `image` as `page`'s `Role::Page`; returns `false` if already present.
    pub fn insert_image(
        &mut self,
        page: usize,
        image: &Image,
    ) -> Result<bool, TextureFault> {
        use std::time::Duration;
        use std::time::Instant;

        const SLOW_UPLOAD_THRESHOLD: Duration = Duration::from_millis(30);

        if self.cache.has(page, Role::Page) {
            return Ok(false);
        }
        let texture_dims = (image.width(), image.height());
        TextureFault::check_dims(texture_dims, self.max_texture_edge)?;
        let upload_started = Instant::now();
        let page_texture =
            upload_page_texture(Arc::clone(&self.gl), image);
        let elapsed = upload_started.elapsed();
        tracing::debug!(
            page,
            width = texture_dims.0,
            height = texture_dims.1,
            ?elapsed,
            "uploaded"
        );
        if elapsed >= SLOW_UPLOAD_THRESHOLD {
            tracing::info!(
                page,
                width = texture_dims.0,
                height = texture_dims.1,
                ?elapsed,
                "slow upload"
            );
        }
        label_entry(&self.gl, page, Role::Page.into(), &page_texture);
        Ok(self.cache.insert(page, Role::Page, page_texture))
    }

    /// Upload an 8-bit sRGB thumbnail to `page`'s `Role::Thumb` slot.
    pub fn insert_thumb(&mut self, page: usize, thumb: &ThumbImage) {
        if self.cache.has(page, Role::Thumb) {
            return;
        }
        debug_assert!(
            TextureFault::check_dims(thumb.dims, self.max_texture_edge)
                .is_ok(),
            "ThumbImage ({:?}) must fit max_texture_edge ({})",
            thumb.dims,
            self.max_texture_edge
        );
        let page_texture =
            upload_thumb_texture(Arc::clone(&self.gl), thumb);
        label_entry(&self.gl, page, Role::Thumb.into(), &page_texture);
        self.cache.insert(page, Role::Thumb, page_texture);
    }

    pub fn update_page_frame(
        &mut self,
        page: usize,
        image: &Image,
    ) -> Result<(), TextureFault> {
        let texture_dims = (image.width(), image.height());
        TextureFault::check_dims(texture_dims, self.max_texture_edge)?;
        let gl = &self.gl;
        self.cache.update_page_frame(
            page,
            |present_texture| {
                if let PixelLayout::Rgba { texture } =
                    present_texture.layout
                    && present_texture.texture_dims == texture_dims
                    && present_texture.page_info == image.page_info()
                    && present_texture.transfer == image.transfer()
                    && let Pixels::Rgba8(bytes) = image.pixels()
                {
                    update_rgba(gl, texture, bytes, texture_dims);
                    true
                } else {
                    false
                }
            },
            || {
                let mut page_texture =
                    upload_page_texture(Arc::clone(gl), image);
                page_texture.animated = true;
                label_entry(gl, page, Role::Page.into(), &page_texture);
                page_texture
            },
        );
        Ok(())
    }

    /// Does not clear the framebuffer.
    pub fn draw(
        &mut self,
        window_size: (u32, u32),
        clip_size: (u32, u32),
        quads: &[DrawQuad],
    ) {
        use crate::render::lanczos;

        let Some(target) = DrawTarget::new(window_size, clip_size) else {
            return;
        };
        program::begin_frame(&self.gl, self.vao.handle(), target);
        for quad in quads {
            let Some(page_texture) = self.cache.best_slot(quad.page)
            else {
                continue;
            };
            let seat = SeatGeometry {
                origin: quad.origin,
                size: quad.size,
            };
            let Some(slice) = lanczos::compute_visible_slice(
                seat,
                target.clip,
                page_texture.texture_dims,
            ) else {
                continue;
            };
            let drew_minified = slice.is_minified()
                && self.resampler.draw_minified(
                    target,
                    self.stubs.textures,
                    page_texture.as_draw_source(),
                    seat,
                    &slice,
                );
            if !drew_minified {
                draw_page(
                    &self.gl,
                    &self.pipeline,
                    self.stubs.textures,
                    target,
                    page_texture,
                    seat,
                    slice.source_per_screen,
                );
            }
        }
        // SAFETY: Context is current; restore default FBO, unclipped
        // raster state, and texture unit 0 before egui paints.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.active_texture(glow::TEXTURE0);
        }
    }
}

fn draw_page(
    gl: &Context,
    pipeline: &Pipeline,
    stubs: StubTextures,
    target: DrawTarget,
    page_texture: &PageTexture,
    seat: SeatGeometry,
    source_per_screen_px: (f64, f64),
) {
    use crate::render::program::FIRST_VERTEX_INDEX;
    use crate::render::program::QUAD_VERTEX_COUNT;

    // SAFETY: Context is current; `pipeline` and `page_texture` own live objects
    // and `begin_frame` bound the empty VAO.
    unsafe {
        gl.use_program(Some(pipeline.shader.program));
        pipeline.quad.bind(gl, target.window, seat);
        gl.uniform_2_f32(
            Some(&pipeline.page_uv_per_screen_px),
            program::gl_f32(1.0 / seat.size.0),
            program::gl_f32(1.0 / seat.size.1),
        );
        gl.uniform_1_i32(
            Some(&pipeline.dither),
            i32::from(page_texture.needs_dither),
        );
        pipeline.source.bind(
            gl,
            page_texture.as_draw_source(),
            stubs,
            source_per_screen_px,
        );
        gl.draw_arrays(
            glow::TRIANGLE_STRIP,
            FIRST_VERTEX_INDEX,
            QUAD_VERTEX_COUNT,
        );
    }
}

fn label_entry(
    gl: &Context,
    page: usize,
    slot_label: &str,
    page_texture: &PageTexture,
) {
    if !gl.supports_debug() {
        return;
    }
    match &page_texture.layout {
        PixelLayout::Rgba { texture } => program::label(
            gl,
            glow::TEXTURE,
            texture.0.get(),
            &format!("page {page} {slot_label} rgba"),
        ),
        PixelLayout::Planar(planar) => {
            program::label(
                gl,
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
                    program::label(
                        gl,
                        glow::TEXTURE,
                        plane_texture.0.get(),
                        &format!("page {page} {slot_label} {name}"),
                    );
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
    use crate::render::program::NO_BORDER;

    assert_eq!(
        data.len(),
        texture_dims.0 as usize
            * texture_dims.1 as usize
            * RGBA_BYTES_PER_PIXEL,
        "rgba byte length"
    );
    let texture = program::create_2d_texture(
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
            program::gl_size(texture_dims.0),
            program::gl_size(texture_dims.1),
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
            program::gl_size(texture_dims.0),
            program::gl_size(texture_dims.1),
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
    use crate::render::program::NO_BORDER;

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
    let texture = program::create_2d_texture(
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
            program::gl_size(plane_dims.0),
            program::gl_size(plane_dims.1),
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

fn upload_page_texture(gl: Arc<Context>, image: &Image) -> PageTexture {
    use crate::image::pixels;

    let texture_dims = (image.width(), image.height());
    let page_dims = image.page_dims();
    let magnification = magnification_filter(texture_dims, page_dims);
    let layout = match image.pixels() {
        Pixels::Rgba8(rgba_bytes) => PixelLayout::Rgba {
            texture: upload_rgba(
                &gl,
                rgba_bytes,
                texture_dims,
                magnification,
            ),
        },
        Pixels::Gray { full_range, planes } => upload_planar_layout(
            &gl,
            &planes.planes[0],
            None,
            planes.alpha.as_ref(),
            planes.depth,
            color::gray_color_conversion(planes.depth, *full_range),
            (texture_dims, magnification),
        ),
        Pixels::Yuv { spec, planes } => {
            let [luma, cb, cr] = &planes.planes;
            let (luma_dims, chroma_dims) =
                pixels::plane_dims(texture_dims, spec.subsampling);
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
    PageTexture {
        gl,
        texture_dims,
        page_info: image.page_info(),
        animated: image.animated(),
        transfer: image.transfer(),
        needs_dither: needs_dither(
            image.transfer(),
            image.pixels().depth(),
        ),
        layout,
    }
}

fn upload_thumb_texture(
    gl: Arc<Context>,
    thumb: &ThumbImage,
) -> PageTexture {
    let magnification = magnification_filter(thumb.dims, thumb.info.dims);
    let texture = upload_rgba(&gl, &thumb.rgba, thumb.dims, magnification);
    PageTexture {
        gl,
        texture_dims: thumb.dims,
        page_info: thumb.info,
        animated: false,
        transfer: Transfer::Srgb,
        needs_dither: false,
        layout: PixelLayout::Rgba { texture },
    }
}
