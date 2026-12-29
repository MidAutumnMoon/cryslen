//! Page renderer orchestrating direct quad pass and Lanczos3 minification.

#![expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "scoped to GL helpers sharing one current-context invariant"
)]

use std::sync::Arc;

use egui_glow::glow;
use egui_glow::glow::Context;
use egui_glow::glow::HasContext as _;
use egui_glow::glow::UniformLocation;
use egui_glow::glow::VertexArray;
use indoc::indoc;

use super::cache::Role;
use super::cache::SlotEntry;
use super::cache::SlotTable;
use super::gl;
use super::gl::DrawTarget;
use super::gl::QuadUniforms;
use super::gl::ShaderPipeline;
use super::lanczos::MinifyOutcome;
use super::lanczos::Resampler;
use super::textures::PageTexture;
use super::textures::SharedStubs;
use super::textures::SourceUniforms;
use crate::image::pixels::Image;
use crate::image::pixels::TextureFault;
use crate::image::pixels::ThumbImage;

#[derive(Debug, Clone, Copy)]
pub struct DrawQuad {
    pub page: usize,
    pub origin: (f64, f64),
    pub size: (f64, f64),
}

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

struct Pipeline {
    shader: ShaderPipeline,
    quad: QuadUniforms,
    page_uv_per_screen_px: UniformLocation,
    dither: UniformLocation,
    source: SourceUniforms,
}

impl Pipeline {
    fn new(gl: Arc<Context>) -> anyhow::Result<Self> {
        use super::gl::GLSL_BAYER4;
        use super::gl::GLSL_VERSION;
        use super::gl::VERTEX_SHADER_SOURCE;
        use super::textures::GLSL_SOURCE_HEADER;
        use super::textures::SOURCE_SAMPLERS;

        let shader = gl::link(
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
            gl::uniform_location(&shader.gl, shader.program, name)
        };
        let quad = QuadUniforms::lookup(&shader.gl, shader.program);
        let source = SourceUniforms::lookup(&shader.gl, shader.program);
        Ok(Self {
            quad,
            page_uv_per_screen_px: location("u_page_uv_per_screen_px"),
            dither: location("u_dither"),
            source,
            shader,
        })
    }

    fn draw(
        &self,
        stubs: &SharedStubs,
        target: DrawTarget,
        page_texture: &PageTexture,
        quad: DrawQuad,
        source_per_screen_px: (f64, f64),
    ) {
        let gl = &self.shader.gl;
        // SAFETY: Context is current; `self` and `page_texture` own live objects
        // and `PageRenderer::draw` bound the empty VAO.
        unsafe {
            gl.use_program(Some(self.shader.program));
            self.quad.bind(gl, target.window, quad.origin, quad.size);
            gl.uniform_2_f32(
                Some(&self.page_uv_per_screen_px),
                gl::coord(1.0 / quad.size.0),
                gl::coord(1.0 / quad.size.1),
            );
            gl.uniform_1_i32(
                Some(&self.dither),
                i32::from(page_texture.needs_dither()),
            );
            self.source.bind(
                gl,
                page_texture,
                stubs,
                source_per_screen_px,
            );
        }
        gl::draw_quad(gl);
    }
}

pub struct PageRenderer {
    gl: Arc<Context>,
    vao: VertexArray,
    pipeline: Pipeline,
    resampler: Resampler,
    stubs: SharedStubs,
    cache: SlotTable<PageTexture>,
    max_texture_edge: u32,
}

impl Drop for PageRenderer {
    fn drop(&mut self) {
        // SAFETY: Context is current (`Session` drop order) and `self` owns `vao`.
        unsafe {
            self.gl.delete_vertex_array(self.vao);
        }
    }
}

impl PageRenderer {
    pub fn new(gl: Arc<Context>) -> anyhow::Result<Self> {
        use crate::image::pixels::THUMB_EDGE;

        // SAFETY: MAX_TEXTURE_SIZE is a pure query on the current context.
        let gl_max_edge =
            unsafe { gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) };
        let Ok(max_texture_edge) = u32::try_from(gl_max_edge) else {
            anyhow::bail!("GL MAX_TEXTURE_SIZE is not a positive GLint");
        };
        if max_texture_edge < THUMB_EDGE {
            anyhow::bail!(
                "GL MAX_TEXTURE_SIZE ({max_texture_edge}) is below THUMB_EDGE ({THUMB_EDGE})",
            );
        }
        let pipeline = Pipeline::new(Arc::clone(&gl))?;
        let resampler = Resampler::new(Arc::clone(&gl), gl_max_edge)?;
        let stubs = SharedStubs::new(Arc::clone(&gl));
        // Keep VAO creation as the last fallible step so `vao` cannot leak
        // without `PageRenderer::drop` running.
        // SAFETY: Context is current.
        let vao = unsafe { gl.create_vertex_array() }.map_err(|error| {
            anyhow::anyhow!(
                "GL vertex array object creation failed: {error}"
            )
        })?;
        gl::label(&gl, glow::VERTEX_ARRAY, vao.0.get(), "page quad");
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

    pub const fn max_texture_edge(&self) -> u32 {
        self.max_texture_edge
    }

    pub const fn cache(&self) -> &SlotTable<PageTexture> {
        &self.cache
    }

    pub const fn cache_mut(&mut self) -> &mut SlotTable<PageTexture> {
        &mut self.cache
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.resampler.release_scratch();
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
            PageTexture::upload_page(Arc::clone(&self.gl), image);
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
        page_texture.label(page, Role::Page);
        Ok(self.cache.insert(
            page,
            Role::Page,
            image.page_info(),
            image.animated(),
            page_texture,
        ))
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
            PageTexture::upload_thumb(Arc::clone(&self.gl), thumb);
        page_texture.label(page, Role::Thumb);
        self.cache.insert(
            page,
            Role::Thumb,
            thumb.info,
            false,
            page_texture,
        );
    }

    pub fn update_page_frame(
        &mut self,
        page: usize,
        image: &Image,
    ) -> Result<(), TextureFault> {
        let texture_dims = (image.width(), image.height());
        TextureFault::check_dims(texture_dims, self.max_texture_edge)?;
        let gl = &self.gl;
        let slot = self.cache.slot_mut(page, Role::Page);
        if let Some(entry) = slot.as_ref()
            && entry.info == image.page_info()
            && entry.item.try_update_rgba(image)
        {
            return Ok(());
        }
        let page_texture = PageTexture::upload_page(Arc::clone(gl), image);
        page_texture.label(page, Role::Page);
        *slot = Some(SlotEntry {
            info: image.page_info(),
            animated: true,
            item: page_texture,
        });
        Ok(())
    }

    /// Does not clear the framebuffer.
    pub fn draw(
        &mut self,
        window_size: (u32, u32),
        clip_size: (u32, u32),
        quads: &[DrawQuad],
    ) {
        let Some(target) = DrawTarget::new(window_size, clip_size) else {
            return;
        };
        gl::restore_screen_state(&self.gl, target);
        // SAFETY: Context is current and `self.vao` is owned by `PageRenderer`.
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
        }
        for quad in quads {
            let Some(page_texture) = self.cache.best_slot(quad.page)
            else {
                continue;
            };
            if let MinifyOutcome::DrawDirect { source_per_screen } =
                self.resampler.try_minify(
                    target,
                    &self.stubs,
                    page_texture,
                    quad.origin,
                    quad.size,
                )
            {
                self.pipeline.draw(
                    &self.stubs,
                    target,
                    page_texture,
                    *quad,
                    source_per_screen,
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
