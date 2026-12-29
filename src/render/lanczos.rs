//! Two-pass separable Lanczos3 GL minifier.

#![expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "scoped to GL helpers sharing one current-context invariant"
)]

use core::ops::Range;
use std::sync::Arc;

use egui_glow::glow;
use egui_glow::glow::Context;
use egui_glow::glow::Framebuffer;
use egui_glow::glow::HasContext as _;
use egui_glow::glow::Texture;
use egui_glow::glow::UniformLocation;
use indoc::indoc;

use super::gl;
use super::gl::BASE_MIP_LEVEL;
use super::gl::DrawTarget;
use super::gl::GLSL_VERSION;
use super::gl::QuadUniforms;
use super::gl::ShaderPipeline;
use super::textures::PageTexture;
use super::textures::SharedStubs;
use super::textures::SourceUniforms;

const MINIFY_SCALE_TOLERANCE: f64 = 1e-3;
const SLICE_PAD_TEXELS: f64 = 1.0;
const LANCZOS_RADIUS: f64 = 3.0;
const SCRATCH_SAMPLER_UNIT: i32 = 0;
const MAX_SCRATCH_BYTES: u64 = 128 * 1024 * 1024;
/// Bytes per texel in the `RGBA16F` horizontal scratch target (4 channels × 2 bytes).
const SCRATCH_BYTES_PER_TEXEL: u64 = 4 * 2;
const MAX_SCRATCH_TEXELS: u64 =
    MAX_SCRATCH_BYTES >> SCRATCH_BYTES_PER_TEXEL.ilog2();

const FULLSCREEN_VERTEX_SHADER_SOURCE: &str = indoc! {"
    #version 330 core

    void main() {
        vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
        gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
    }
"};

const GLSL_LANCZOS3: &str = indoc! {"
    const float LANCZOS_RADIUS = 3.0;
    const float LANCZOS_CENTER_EPSILON = 1e-4;
    const float TEXEL_CENTER_OFFSET = 0.5;
    const float PI = 3.14159265358979323846;
    const float MIN_WEIGHT_SUM = 1e-6;
    float lanczos3(float distance) {
        if (distance < LANCZOS_CENTER_EPSILON) {
            return 1.0;
        }
        if (distance >= LANCZOS_RADIUS) {
            return 0.0;
        }
        float angle = PI * distance;
        return LANCZOS_RADIUS * sin(angle) * sin(angle / LANCZOS_RADIUS) / (angle * angle);
    }
"};

const HORIZONTAL_BODY: &str = indoc! {"
    layout(location = 0) out vec4 out_color;
    uniform int u_visible_origin_x_px;
    uniform int u_source_y_start;
    uniform ivec2 u_texture_dims_texels;
    uniform float u_seat_origin_x_px;
    uniform float u_source_per_screen_x;
    void main() {
        float filter_source_per_screen = max(1.0, u_source_per_screen_x);
        float screen_per_source = 1.0 / filter_source_per_screen;
        float support_radius = LANCZOS_RADIUS * filter_source_per_screen;
        float screen_x = float(u_visible_origin_x_px) + gl_FragCoord.x;
        float center_x = (screen_x - u_seat_origin_x_px) * u_source_per_screen_x;
        int first_source_x = max(0, int(floor(center_x - support_radius)));
        int last_source_x = min(u_texture_dims_texels.x - 1, int(ceil(center_x + support_radius)));
        int source_y = clamp(u_source_y_start + int(floor(gl_FragCoord.y)), 0, u_texture_dims_texels.y - 1);
        vec2 texture_dims_texels = vec2(u_texture_dims_texels);
        vec4 accumulated = vec4(0.0);
        float weight_sum = 0.0;
        for (int source_x = first_source_x; source_x <= last_source_x; ++source_x) {
            float distance = abs(((float(source_x) + TEXEL_CENTER_OFFSET) - center_x) * screen_per_source);
            float weight = lanczos3(distance);
            vec4 premultiplied_texel;
            if (u_pixel_layout == PIXEL_LAYOUT_RGBA) {
                vec4 rgba_texel = texelFetch(u_rgba_or_luma, ivec2(source_x, source_y), 0);
                premultiplied_texel = vec4(to_srgb(rgba_texel.rgb) * rgba_texel.a, rgba_texel.a);
            } else {
                vec2 luma_texel = vec2(float(source_x) + TEXEL_CENTER_OFFSET, float(source_y) + TEXEL_CENTER_OFFSET);
                vec2 chroma_uv = luma_texel * u_chroma_uv_per_step;
                vec3 planar_samples = vec3(
                    texelFetch(u_rgba_or_luma, ivec2(source_x, source_y), 0).r,
                    texture(u_cb, chroma_uv).r,
                    texture(u_cr, chroma_uv).r);
                float alpha = texture(u_alpha, luma_texel / texture_dims_texels).r * u_alpha_normalization;
                vec3 rgb = to_srgb(u_color_matrix * planar_samples - u_color_offset);
                premultiplied_texel = vec4(rgb * alpha, alpha);
            }
            accumulated += premultiplied_texel * weight;
            weight_sum += weight;
        }
        // Keep signed negative Lanczos lobes in the float16 scratch target until pass 2.
        out_color = accumulated / max(weight_sum, MIN_WEIGHT_SUM);
    }
"};

const VERTICAL_BODY: &str = indoc! {"
    in vec2 v_seat_px;
    layout(location = 0) out vec4 out_color;
    uniform int u_visible_origin_x_px;
    uniform int u_visible_width_px;
    uniform int u_source_y_start;
    uniform int u_source_y_end;
    uniform float u_source_per_screen_y;
    uniform int u_dither;
    uniform sampler2D u_scratch;
    void main() {
        float filter_source_per_screen = max(1.0, u_source_per_screen_y);
        float screen_per_source = 1.0 / filter_source_per_screen;
        float support_radius = LANCZOS_RADIUS * filter_source_per_screen;
        float center_y = v_seat_px.y * u_source_per_screen_y;
        int first_source_y = max(u_source_y_start, int(floor(center_y - support_radius)));
        int last_source_y = min(u_source_y_end - 1, int(ceil(center_y + support_radius)));
        int scratch_x = clamp(int(floor(gl_FragCoord.x)) - u_visible_origin_x_px, 0, u_visible_width_px - 1);
        vec4 accumulated = vec4(0.0);
        float weight_sum = 0.0;
        for (int source_y = first_source_y; source_y <= last_source_y; ++source_y) {
            float distance = abs(((float(source_y) + TEXEL_CENTER_OFFSET) - center_y) * screen_per_source);
            float weight = lanczos3(distance);
            vec4 sample_row = texelFetch(u_scratch, ivec2(scratch_x, source_y - u_source_y_start), 0);
            accumulated += sample_row * weight;
            weight_sum += weight;
        }
        vec4 premultiplied = accumulated / max(weight_sum, MIN_WEIGHT_SUM);
        float alpha = clamp(premultiplied.a, 0.0, 1.0);
        vec3 rgb = clamp(premultiplied.rgb, vec3(0.0), vec3(alpha));
        if (u_dither != 0) {
            rgb = clamp(rgb + dither_offset(gl_FragCoord.xy) * alpha, vec3(0.0), vec3(alpha));
        }
        out_color = vec4(rgb, alpha);
    }
"};

#[derive(Debug, Clone, PartialEq)]
struct VisibleSlice {
    origin_x_px: i32,
    width_px: i32,
    source_y_range: Range<i32>,
    source_per_screen: (f64, f64),
}

impl VisibleSlice {
    fn source_row_count(&self) -> i32 {
        self.source_y_range.end - self.source_y_range.start
    }
}

fn is_minified(source_per_screen: (f64, f64)) -> bool {
    source_per_screen.0 > 1.0 + MINIFY_SCALE_TOLERANCE
        || source_per_screen.1 > 1.0 + MINIFY_SCALE_TOLERANCE
}

pub enum MinifyOutcome {
    OffScreen,
    Drawn,
    DrawDirect { source_per_screen: (f64, f64) },
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "both endpoints are whole numbers clamped to 0..=limit (i32)"
)]
fn clip_span(start: f64, end: f64, limit: i32) -> Option<Range<i32>> {
    if limit <= 0 || start.is_nan() || end.is_nan() {
        return None;
    }
    let max_bound = f64::from(limit);
    let clamped_start = start.floor().clamp(0.0, max_bound);
    let clamped_end = end.ceil().clamp(0.0, max_bound);
    (clamped_end > clamped_start)
        .then_some(clamped_start as i32..clamped_end as i32)
}

fn compute_visible_slice(
    origin: (f64, f64),
    size: (f64, f64),
    clip_size: (i32, i32),
    texture_dims: (u32, u32),
) -> Option<VisibleSlice> {
    const PIXEL_CENTER_OFFSET: f64 = 0.5;
    const INCLUSIVE_TO_EXCLUSIVE_OFFSET: f64 = 1.0;

    if size.0 <= 0.0
        || size.1 <= 0.0
        || !origin.0.is_finite()
        || !origin.1.is_finite()
        || !size.0.is_finite()
        || !size.1.is_finite()
        || texture_dims.0 == 0
        || texture_dims.1 == 0
    {
        return None;
    }
    let horizontal_span =
        clip_span(origin.0, origin.0 + size.0, clip_size.0)?;
    let vertical_span =
        clip_span(origin.1, origin.1 + size.1, clip_size.1)?;
    let source_per_screen_x = f64::from(texture_dims.0) / size.0;
    let source_per_screen_y = f64::from(texture_dims.1) / size.1;
    let support_radius_y = LANCZOS_RADIUS
        .mul_add(source_per_screen_y.max(1.0), SLICE_PAD_TEXELS);
    let center_y_start =
        (f64::from(vertical_span.start) + PIXEL_CENTER_OFFSET - origin.1)
            * source_per_screen_y;
    let center_y_end =
        (f64::from(vertical_span.end) - PIXEL_CENTER_OFFSET - origin.1)
            * source_per_screen_y;
    let texture_height = gl::size(texture_dims.1);
    let source_y_range = clip_span(
        (center_y_start - support_radius_y)
            .min(f64::from(texture_height - 1)),
        center_y_end + support_radius_y + INCLUSIVE_TO_EXCLUSIVE_OFFSET,
        texture_height,
    )?;
    Some(VisibleSlice {
        origin_x_px: horizontal_span.start,
        width_px: horizontal_span.end - horizontal_span.start,
        source_y_range,
        source_per_screen: (source_per_screen_x, source_per_screen_y),
    })
}

struct HorizontalProgram {
    program: ShaderPipeline,
    visible_origin_x_px: UniformLocation,
    source_y_start: UniformLocation,
    texture_dims_texels: UniformLocation,
    seat_origin_x_px: UniformLocation,
    source_per_screen_x: UniformLocation,
    source: SourceUniforms,
}

impl HorizontalProgram {
    fn create(gl: Arc<Context>) -> anyhow::Result<Self> {
        use super::textures::GLSL_SOURCE_HEADER;
        use super::textures::SOURCE_SAMPLERS;

        let shader = gl::link(
            gl,
            FULLSCREEN_VERTEX_SHADER_SOURCE,
            &[
                GLSL_VERSION,
                GLSL_SOURCE_HEADER,
                GLSL_LANCZOS3,
                HORIZONTAL_BODY,
            ],
            &SOURCE_SAMPLERS,
            "lanczos horizontal",
        )?;
        let location = |name: &str| {
            gl::uniform_location(&shader.gl, shader.program, name)
        };
        let source = SourceUniforms::lookup(&shader.gl, shader.program);
        Ok(Self {
            visible_origin_x_px: location("u_visible_origin_x_px"),
            source_y_start: location("u_source_y_start"),
            texture_dims_texels: location("u_texture_dims_texels"),
            seat_origin_x_px: location("u_seat_origin_x_px"),
            source_per_screen_x: location("u_source_per_screen_x"),
            source,
            program: shader,
        })
    }

    fn bind(
        &self,
        slice: &VisibleSlice,
        texture_dims: (u32, u32),
        seat_origin_x_px: f64,
    ) {
        let gl = &self.program.gl;
        // SAFETY: Context is current and `self` owns the bound program.
        unsafe {
            gl.use_program(Some(self.program.program));
            gl.uniform_1_i32(
                Some(&self.visible_origin_x_px),
                slice.origin_x_px,
            );
            gl.uniform_1_i32(
                Some(&self.source_y_start),
                slice.source_y_range.start,
            );
            gl.uniform_2_i32(
                Some(&self.texture_dims_texels),
                gl::size(texture_dims.0),
                gl::size(texture_dims.1),
            );
            gl.uniform_1_f32(
                Some(&self.seat_origin_x_px),
                gl::coord(seat_origin_x_px),
            );
            gl.uniform_1_f32(
                Some(&self.source_per_screen_x),
                gl::coord(slice.source_per_screen.0),
            );
        }
    }
}

struct VerticalProgram {
    program: ShaderPipeline,
    quad: QuadUniforms,
    visible_origin_x_px: UniformLocation,
    visible_width_px: UniformLocation,
    source_y_start: UniformLocation,
    source_y_end: UniformLocation,
    source_per_screen_y: UniformLocation,
    dither: UniformLocation,
}

impl VerticalProgram {
    fn create(gl: Arc<Context>) -> anyhow::Result<Self> {
        use super::gl::GLSL_BAYER4;
        use super::gl::VERTEX_SHADER_SOURCE;

        let shader = gl::link(
            gl,
            VERTEX_SHADER_SOURCE,
            &[GLSL_VERSION, GLSL_BAYER4, GLSL_LANCZOS3, VERTICAL_BODY],
            &[(SCRATCH_SAMPLER_UNIT, "u_scratch")],
            "lanczos vertical",
        )?;
        let location = |name: &str| {
            gl::uniform_location(&shader.gl, shader.program, name)
        };
        Ok(Self {
            quad: QuadUniforms::lookup(&shader.gl, shader.program),
            visible_origin_x_px: location("u_visible_origin_x_px"),
            visible_width_px: location("u_visible_width_px"),
            source_y_start: location("u_source_y_start"),
            source_y_end: location("u_source_y_end"),
            source_per_screen_y: location("u_source_per_screen_y"),
            dither: location("u_dither"),
            program: shader,
        })
    }
}

#[derive(Clone, Copy)]
struct ScratchTarget {
    texture: Texture,
    capacity: (i32, i32),
}

pub struct Resampler {
    gl: Arc<Context>,
    max_texture_edge: i32,
    scratch_framebuffer: Framebuffer,
    scratch: Option<ScratchTarget>,
    horizontal: HorizontalProgram,
    vertical: VerticalProgram,
}

impl Drop for Resampler {
    fn drop(&mut self) {
        // SAFETY: `PageRenderer` drops while `Window`'s context is current;
        // `self` owns `scratch` and `scratch_framebuffer`.
        unsafe {
            if let Some(scratch) = self.scratch {
                self.gl.delete_texture(scratch.texture);
            }
            self.gl.delete_framebuffer(self.scratch_framebuffer);
        }
    }
}

impl Resampler {
    pub fn new(
        gl: Arc<Context>,
        max_texture_edge: i32,
    ) -> anyhow::Result<Self> {
        let horizontal = HorizontalProgram::create(Arc::clone(&gl))?;
        let vertical = VerticalProgram::create(Arc::clone(&gl))?;
        // SAFETY: Context is current.
        let scratch_framebuffer = unsafe { gl.create_framebuffer() }
            .map_err(|error| {
                anyhow::anyhow!("GL framebuffer creation failed: {error}")
            })?;
        gl::label(
            &gl,
            glow::FRAMEBUFFER,
            scratch_framebuffer.0.get(),
            "lanczos scratch framebuffer",
        );
        Ok(Self {
            gl,
            max_texture_edge,
            scratch_framebuffer,
            scratch: None,
            horizontal,
            vertical,
        })
    }

    fn detach_and_delete_scratch(&self, texture: Texture) {
        // SAFETY: Caller has `self.scratch_framebuffer` bound on the current context.
        unsafe {
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                None,
                BASE_MIP_LEVEL,
            );
            self.gl.delete_texture(texture);
        }
    }

    pub fn release_scratch(&mut self) {
        let Some(scratch) = self.scratch.take() else {
            return;
        };
        // SAFETY: Context is current; `self` owns `scratch_framebuffer` and `scratch.texture`.
        unsafe {
            self.gl.bind_framebuffer(
                glow::FRAMEBUFFER,
                Some(self.scratch_framebuffer),
            );
        }
        self.detach_and_delete_scratch(scratch.texture);
        // SAFETY: Context is current; restore default framebuffer.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
    }

    /// Leaves `self.scratch_framebuffer` bound on success; restores `FRAMEBUFFER = 0` on failure.
    fn bind_scratch_framebuffer(
        &mut self,
        dims: (i32, i32),
    ) -> Option<Texture> {
        let current_capacity =
            self.scratch.map_or((0, 0), |scratch| scratch.capacity);
        let next_capacity = plan_scratch_capacity(
            current_capacity,
            dims,
            self.max_texture_edge,
        )?;
        // SAFETY: Context is current; `self.scratch_framebuffer` and any `scratch.texture` are live.
        unsafe {
            self.gl.bind_framebuffer(
                glow::FRAMEBUFFER,
                Some(self.scratch_framebuffer),
            );
        }
        if let Some(scratch) = self.scratch
            && next_capacity == scratch.capacity
        {
            return Some(scratch.texture);
        }
        if let Some(previous) = self.scratch.take() {
            self.detach_and_delete_scratch(previous.texture);
        }
        let texture = allocate_scratch_texture(&self.gl, next_capacity);
        // SAFETY: Context is current; `self.scratch_framebuffer` is bound and `texture` is live.
        let status = unsafe {
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture),
                BASE_MIP_LEVEL,
            );
            self.gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            self.gl.check_framebuffer_status(glow::FRAMEBUFFER)
        };
        if status != glow::FRAMEBUFFER_COMPLETE {
            tracing::debug!(
                status,
                ?dims,
                "lanczos scratch framebuffer incomplete; falling back"
            );
            self.detach_and_delete_scratch(texture);
            // SAFETY: Context is current; restore default framebuffer.
            unsafe {
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            }
            return None;
        }
        self.scratch = Some(ScratchTarget {
            texture,
            capacity: next_capacity,
        });
        Some(texture)
    }

    pub fn try_minify(
        &mut self,
        target: DrawTarget,
        stubs: &SharedStubs,
        source: &PageTexture,
        origin: (f64, f64),
        size: (f64, f64),
    ) -> MinifyOutcome {
        const ONE_TEXEL_PER_STEP: (f64, f64) = (1.0, 1.0);

        let Some(slice) = compute_visible_slice(
            origin,
            size,
            target.clip,
            source.dims(),
        ) else {
            return MinifyOutcome::OffScreen;
        };
        if !is_minified(slice.source_per_screen) {
            return MinifyOutcome::DrawDirect {
                source_per_screen: slice.source_per_screen,
            };
        }
        let scratch_dims = (slice.width_px, slice.source_row_count());
        let Some(scratch_texture) =
            self.bind_scratch_framebuffer(scratch_dims)
        else {
            return MinifyOutcome::DrawDirect {
                source_per_screen: slice.source_per_screen,
            };
        };

        // Scratch rows carry signed lobes outside viewport bounds.
        // SAFETY: Context is current; `self.scratch_framebuffer` is complete and bound.
        unsafe {
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.disable(glow::BLEND);
            self.gl.viewport(0, 0, scratch_dims.0, scratch_dims.1);
            self.horizontal.bind(&slice, source.dims(), origin.0);
            self.horizontal.source.bind(
                &self.gl,
                source,
                stubs,
                ONE_TEXEL_PER_STEP,
            );
        }
        gl::draw_quad(&self.gl);

        gl::restore_screen_state(&self.gl, target);
        // SAFETY: Context is current and default FBO is restored.
        unsafe {
            self.gl.use_program(Some(self.vertical.program.program));
            self.vertical
                .quad
                .bind(&self.gl, target.window, origin, size);
            self.gl.uniform_1_i32(
                Some(&self.vertical.visible_origin_x_px),
                slice.origin_x_px,
            );
            self.gl.uniform_1_i32(
                Some(&self.vertical.visible_width_px),
                slice.width_px,
            );
            self.gl.uniform_1_i32(
                Some(&self.vertical.source_y_start),
                slice.source_y_range.start,
            );
            self.gl.uniform_1_i32(
                Some(&self.vertical.source_y_end),
                slice.source_y_range.end,
            );
            self.gl.uniform_1_f32(
                Some(&self.vertical.source_per_screen_y),
                gl::coord(slice.source_per_screen.1),
            );
            self.gl.uniform_1_i32(
                Some(&self.vertical.dither),
                i32::from(source.needs_dither()),
            );
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(scratch_texture));
        }
        gl::draw_quad(&self.gl);
        MinifyOutcome::Drawn
    }
}

fn fits_scratch_budget(dims: (i32, i32)) -> bool {
    if dims.0 <= 0 || dims.1 <= 0 {
        return false;
    }
    u64::from(dims.0.cast_unsigned())
        .checked_mul(u64::from(dims.1.cast_unsigned()))
        .is_some_and(|texels| texels <= MAX_SCRATCH_TEXELS)
}

fn plan_scratch_capacity(
    current: (i32, i32),
    needed: (i32, i32),
    max_edge: i32,
) -> Option<(i32, i32)> {
    if needed.0 <= 0
        || needed.1 <= 0
        || needed.0 > max_edge
        || needed.1 > max_edge
    {
        return None;
    }
    if needed.0 <= current.0 && needed.1 <= current.1 {
        return Some(current);
    }
    let expanded = (
        grow_scratch_axis(current.0, needed.0, max_edge),
        grow_scratch_axis(current.1, needed.1, max_edge),
    );
    if fits_scratch_budget(expanded) {
        return Some(expanded);
    }
    let rounded_needed = (
        grow_scratch_axis(0, needed.0, max_edge),
        grow_scratch_axis(0, needed.1, max_edge),
    );
    if fits_scratch_budget(rounded_needed) {
        return Some(rounded_needed);
    }
    fits_scratch_budget(needed).then_some(needed)
}

fn grow_scratch_axis(current: i32, needed: i32, max_edge: i32) -> i32 {
    const CAPACITY_STEP_TEXELS: u32 = 512;

    if needed <= current {
        return current;
    }
    needed
        .cast_unsigned()
        .checked_next_multiple_of(CAPACITY_STEP_TEXELS)
        .and_then(|capacity| i32::try_from(capacity).ok())
        .map_or(max_edge, |capacity| capacity.min(max_edge))
}

fn allocate_scratch_texture(gl: &Context, dims: (i32, i32)) -> Texture {
    use super::gl::NO_BORDER;
    use egui_glow::glow::PixelUnpackData;

    let texture = gl::create_2d_texture(
        gl,
        glow::NEAREST,
        glow::NEAREST,
        Some("lanczos scratch"),
    );
    // SAFETY: Context is current; `create_2d_texture` leaves `texture` bound
    // and caller keeps `dims` within `1..=max_texture_edge`.
    unsafe {
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            BASE_MIP_LEVEL,
            glow::RGBA16F.cast_signed(),
            dims.0,
            dims.1,
            NO_BORDER,
            glow::RGBA,
            glow::FLOAT,
            PixelUnpackData::Slice(None),
        );
    }
    texture
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::prelude::Strategy;

    use super::*;

    #[test]
    fn scratch_capacity_bounds_outer_product_and_budget() {
        let max_edge = 16_384;
        assert_eq!(
            plan_scratch_capacity((0, 0), (1200, 1800), max_edge),
            Some((1536, 2048))
        );
        assert_eq!(
            plan_scratch_capacity((1536, 2048), (1800, 1200), max_edge),
            Some((2048, 2048))
        );
        assert_eq!(
            plan_scratch_capacity((2048, 2048), (1000, 1000), max_edge),
            Some((2048, 2048))
        );
        assert_eq!(
            plan_scratch_capacity((512, 16_384), (3840, 2000), max_edge),
            Some((4096, 2048))
        );
        // 4096 * 4096 = 16M texels (exact 128 MiB budget); rounding 4097 up exceeds it.
        assert_eq!(
            plan_scratch_capacity((0, 0), (4097, 4095), max_edge),
            Some((4097, 4095))
        );
        assert_eq!(
            plan_scratch_capacity((0, 0), (4097, 4097), max_edge),
            None
        );
        assert_eq!(
            plan_scratch_capacity((0, 0), (16_385, 512), max_edge),
            None
        );
        assert_eq!(
            plan_scratch_capacity((0, 0), (0, 512), max_edge),
            None
        );
    }

    #[test]
    fn visible_slice_clips_viewport_and_pads_source_rows() {
        let panned = compute_visible_slice(
            (-200.0, -500.0),
            (2031.0, 2880.0),
            (1280, 1000),
            (4062, 5760),
        )
        .expect("panned slice");
        assert_eq!(panned.origin_x_px, 0);
        assert_eq!(panned.width_px, 1280);
        assert!((900..=994).contains(&panned.source_y_range.start));
        assert!((3007..=3100).contains(&panned.source_y_range.end));
        assert!(is_minified(panned.source_per_screen));

        let exact = compute_visible_slice(
            (0.0, 0.0),
            (1805.0, 2560.0),
            (2560, 1440),
            (1805, 2560),
        )
        .expect("1:1 slice");
        assert!(!is_minified(exact.source_per_screen));
        assert!(
            compute_visible_slice(
                (2600.0, 0.0),
                (500.0, 500.0),
                (2560, 1440),
                (1805, 2560),
            )
            .is_none()
        );

        let huge_pan = compute_visible_slice(
            (-1e12, -1e12),
            (2e12, 2e12),
            (1280, 1000),
            (4062, 5760),
        )
        .expect("huge pan still covers viewport");
        assert_eq!(huge_pan.origin_x_px, 0);
        assert_eq!(huge_pan.width_px, 1280);
        assert!(
            0 <= huge_pan.source_y_range.start
                && huge_pan.source_y_range.start
                    < huge_pan.source_y_range.end
                && huge_pan.source_y_range.end <= 5760
        );

        let tiny_scale = compute_visible_slice(
            (0.0, 0.0),
            (1e-9, 1e-9),
            (1280, 1000),
            (4062, 5760),
        )
        .expect("tiny scale covers one pixel");
        assert!(
            0 <= tiny_scale.source_y_range.start
                && tiny_scale.source_y_range.start
                    < tiny_scale.source_y_range.end
                && tiny_scale.source_y_range.end <= 5760
        );
    }

    #[test]
    fn visible_slice_rejects_invalid_inputs() {
        let valid_clip = (1280, 720);
        let valid_texture_dims = (1920, 1080);
        let assert_none =
            |origin: (f64, f64),
             size: (f64, f64),
             clip: (i32, i32),
             texture_dims: (u32, u32)| {
                assert!(
                    compute_visible_slice(
                        origin,
                        size,
                        clip,
                        texture_dims,
                    )
                    .is_none(),
                    "origin {origin:?} size {size:?} clip {clip:?} texture_dims {texture_dims:?}"
                );
            };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_none(
                (bad, 0.0),
                (100.0, 100.0),
                valid_clip,
                valid_texture_dims,
            );
            assert_none(
                (0.0, bad),
                (100.0, 100.0),
                valid_clip,
                valid_texture_dims,
            );
            assert_none(
                (0.0, 0.0),
                (bad, 100.0),
                valid_clip,
                valid_texture_dims,
            );
            assert_none(
                (0.0, 0.0),
                (100.0, bad),
                valid_clip,
                valid_texture_dims,
            );
        }
        for non_positive in [-1.0, 0.0] {
            assert_none(
                (0.0, 0.0),
                (non_positive, 100.0),
                valid_clip,
                valid_texture_dims,
            );
            assert_none(
                (0.0, 0.0),
                (100.0, non_positive),
                valid_clip,
                valid_texture_dims,
            );
        }
        for clip in [(0, 720), (1280, 0), (-1, 720)] {
            assert_none(
                (0.0, 0.0),
                (100.0, 100.0),
                clip,
                valid_texture_dims,
            );
        }
        for texture_dims in [(0, 1080), (1920, 0)] {
            assert_none(
                (0.0, 0.0),
                (100.0, 100.0),
                valid_clip,
                texture_dims,
            );
        }
    }

    fn texture_dimension_strategy() -> impl Strategy<Value = u32> {
        proptest::prop_oneof![1_u32..=65_536, 1_u32..=u32::MAX]
    }

    proptest::proptest! {
        #[test]
        fn visible_slice_stays_in_clip_and_texture_bounds(
            origin_x in -1e12_f64..=1e12,
            origin_y in -1e12_f64..=1e12,
            size_x in 1e-9_f64..=1e12,
            size_y in 1e-9_f64..=1e12,
            clip_width in 1_i32..=16_384,
            clip_height in 1_i32..=16_384,
            texture_width in texture_dimension_strategy(),
            texture_height in texture_dimension_strategy(),
        ) {
            use proptest::prop_assert;

            if let Some(slice) = compute_visible_slice(
                (origin_x, origin_y),
                (size_x, size_y),
                (clip_width, clip_height),
                (texture_width, texture_height),
            ) {
                prop_assert!(slice.origin_x_px >= 0);
                prop_assert!(slice.width_px > 0);
                prop_assert!(
                    slice.origin_x_px.saturating_add(slice.width_px)
                        <= clip_width
                );
                let gl_height = gl::size(texture_height);
                prop_assert!(slice.source_y_range.start >= 0);
                prop_assert!(
                    slice.source_y_range.start < slice.source_y_range.end
                );
                prop_assert!(slice.source_y_range.end <= gl_height);
            }
        }
    }
}
