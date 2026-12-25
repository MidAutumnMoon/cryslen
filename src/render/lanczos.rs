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

use crate::render::program;
use crate::render::program::BASE_MIP_LEVEL;
use crate::render::program::DrawSource;
use crate::render::program::DrawTarget;
use crate::render::program::GLSL_VERSION;
use crate::render::program::QuadUniforms;
use crate::render::program::SeatGeometry;
use crate::render::program::ShaderPipeline;
use crate::render::program::SourceUniforms;
use crate::render::program::StubTextures;

const MINIFY_SCALE_TOLERANCE: f64 = 1e-3;
const SLICE_PAD_TEXELS: f64 = 1.0;
const LANCZOS_RADIUS: f64 = 3.0;
const SCRATCH_SAMPLER_UNIT: i32 = 0;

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
pub struct VisibleSlice {
    pub origin_x_px: i32,
    pub width_px: i32,
    pub source_y_range: Range<i32>,
    pub source_per_screen: (f64, f64),
}

impl VisibleSlice {
    fn source_row_count(&self) -> i32 {
        self.source_y_range.end - self.source_y_range.start
    }

    pub fn is_minified(&self) -> bool {
        self.source_per_screen.0 > 1.0 + MINIFY_SCALE_TOLERANCE
            || self.source_per_screen.1 > 1.0 + MINIFY_SCALE_TOLERANCE
    }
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

pub fn compute_visible_slice(
    seat: SeatGeometry,
    clip_size: (i32, i32),
    texture_dims: (u32, u32),
) -> Option<VisibleSlice> {
    const PIXEL_CENTER_OFFSET: f64 = 0.5;
    const INCLUSIVE_TO_EXCLUSIVE_OFFSET: f64 = 1.0;

    if seat.size.0 <= 0.0
        || seat.size.1 <= 0.0
        || !seat.origin.0.is_finite()
        || !seat.origin.1.is_finite()
        || !seat.size.0.is_finite()
        || !seat.size.1.is_finite()
        || texture_dims.0 == 0
        || texture_dims.1 == 0
    {
        return None;
    }
    let horizontal_span = clip_span(
        seat.origin.0,
        seat.origin.0 + seat.size.0,
        clip_size.0,
    )?;
    let vertical_span = clip_span(
        seat.origin.1,
        seat.origin.1 + seat.size.1,
        clip_size.1,
    )?;
    let source_per_screen_x = f64::from(texture_dims.0) / seat.size.0;
    let source_per_screen_y = f64::from(texture_dims.1) / seat.size.1;
    let support_radius_y = LANCZOS_RADIUS
        .mul_add(source_per_screen_y.max(1.0), SLICE_PAD_TEXELS);
    let center_y_start = (f64::from(vertical_span.start)
        + PIXEL_CENTER_OFFSET
        - seat.origin.1)
        * source_per_screen_y;
    let center_y_end = (f64::from(vertical_span.end)
        - PIXEL_CENTER_OFFSET
        - seat.origin.1)
        * source_per_screen_y;
    let texture_height = program::gl_size(texture_dims.1);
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
    fn create(gl: Arc<Context>) -> eros::Result<Self> {
        use crate::render::program::FULLSCREEN_VERTEX_SHADER_SOURCE;
        use crate::render::program::GLSL_SOURCE_HEADER;
        use crate::render::program::SOURCE_SAMPLERS;

        let shader = program::link(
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
            program::uniform_location(&shader.gl, shader.program, name)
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
                program::gl_size(texture_dims.0),
                program::gl_size(texture_dims.1),
            );
            gl.uniform_1_f32(
                Some(&self.seat_origin_x_px),
                program::gl_f32(seat_origin_x_px),
            );
            gl.uniform_1_f32(
                Some(&self.source_per_screen_x),
                program::gl_f32(slice.source_per_screen.0),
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
    fn create(gl: Arc<Context>) -> eros::Result<Self> {
        use crate::render::program::GLSL_BAYER4;
        use crate::render::program::VERTEX_SHADER_SOURCE;

        let shader = program::link(
            gl,
            VERTEX_SHADER_SOURCE,
            &[GLSL_VERSION, GLSL_BAYER4, GLSL_LANCZOS3, VERTICAL_BODY],
            &[(SCRATCH_SAMPLER_UNIT, "u_scratch")],
            "lanczos vertical",
        )?;
        let location = |name: &str| {
            program::uniform_location(&shader.gl, shader.program, name)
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
        // SAFETY: Context is current (`Window` drop order); `self` owns `scratch` and `scratch_framebuffer`.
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
    ) -> eros::Result<Self> {
        let horizontal = HorizontalProgram::create(Arc::clone(&gl))?;
        let vertical = VerticalProgram::create(Arc::clone(&gl))?;
        // SAFETY: Context is current.
        let scratch_framebuffer = unsafe { gl.create_framebuffer() }
            .map_err(|error| {
                eros::error!("GL framebuffer creation failed: {error}")
            })?;
        program::label(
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

    /// Leaves `self.scratch_framebuffer` bound on success; restores `FRAMEBUFFER = 0` on failure.
    fn bind_scratch_framebuffer(
        &mut self,
        dims: (i32, i32),
    ) -> Option<Texture> {
        if dims.0 <= 0
            || dims.1 <= 0
            || dims.0 > self.max_texture_edge
            || dims.1 > self.max_texture_edge
        {
            return None;
        }
        let current_capacity =
            self.scratch.map_or((0, 0), |scratch| scratch.capacity);
        let next_capacity = (
            grow_scratch_axis(
                current_capacity.0,
                dims.0,
                self.max_texture_edge,
            ),
            grow_scratch_axis(
                current_capacity.1,
                dims.1,
                self.max_texture_edge,
            ),
        );
        // SAFETY: Context is current; `self.scratch_framebuffer` and any `scratch.texture` are live.
        unsafe {
            self.gl.bind_framebuffer(
                glow::FRAMEBUFFER,
                Some(self.scratch_framebuffer),
            );
            if let Some(scratch) = self.scratch
                && next_capacity == scratch.capacity
            {
                return Some(scratch.texture);
            }
            let texture = allocate_scratch_texture(
                &self.gl,
                self.scratch.map(|scratch| scratch.texture),
                next_capacity,
            );
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture),
                BASE_MIP_LEVEL,
            );
            self.gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            let status =
                self.gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                tracing::debug!(
                    status,
                    ?dims,
                    "lanczos scratch framebuffer incomplete; falling back"
                );
                self.gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    None,
                    BASE_MIP_LEVEL,
                );
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                self.gl.delete_texture(texture);
                self.scratch = None;
                return None;
            }
            self.scratch = Some(ScratchTarget {
                texture,
                capacity: next_capacity,
            });
            Some(texture)
        }
    }

    pub fn draw_minified(
        &mut self,
        target: DrawTarget,
        stubs: StubTextures,
        source: DrawSource<'_>,
        seat: SeatGeometry,
        slice: &VisibleSlice,
    ) -> bool {
        use crate::render::program::FIRST_VERTEX_INDEX;
        use crate::render::program::QUAD_VERTEX_COUNT;

        const ONE_TEXEL_PER_STEP: (f64, f64) = (1.0, 1.0);

        let scratch_dims = (slice.width_px, slice.source_row_count());
        let Some(scratch_texture) =
            self.bind_scratch_framebuffer(scratch_dims)
        else {
            return false;
        };

        // Scratch rows carry signed lobes outside viewport bounds.
        // SAFETY: Context is current; `self.scratch_framebuffer` is complete and bound.
        unsafe {
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.disable(glow::BLEND);
            self.gl.viewport(0, 0, scratch_dims.0, scratch_dims.1);
            self.horizontal.bind(slice, source.dims, seat.origin.0);
            self.horizontal.source.bind(
                &self.gl,
                source,
                stubs,
                ONE_TEXEL_PER_STEP,
            );
            self.gl.draw_arrays(
                glow::TRIANGLE_STRIP,
                FIRST_VERTEX_INDEX,
                QUAD_VERTEX_COUNT,
            );
        }

        program::restore_screen_state(&self.gl, target);
        // SAFETY: Context is current and default FBO is restored.
        unsafe {
            self.gl.use_program(Some(self.vertical.program.program));
            self.vertical.quad.bind(&self.gl, target.window, seat);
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
                program::gl_f32(slice.source_per_screen.1),
            );
            self.gl.uniform_1_i32(
                Some(&self.vertical.dither),
                i32::from(source.needs_dither),
            );
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(scratch_texture));
            self.gl.draw_arrays(
                glow::TRIANGLE_STRIP,
                FIRST_VERTEX_INDEX,
                QUAD_VERTEX_COUNT,
            );
        }
        true
    }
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

fn allocate_scratch_texture(
    gl: &Context,
    existing: Option<Texture>,
    dims: (i32, i32),
) -> Texture {
    use crate::render::program::NO_BORDER;
    use egui_glow::glow::PixelUnpackData;

    // SAFETY: Context is current; caller keeps `dims` within `1..=max_texture_edge`.
    unsafe {
        let texture = existing.unwrap_or_else(|| {
            program::create_2d_texture(
                gl,
                glow::NEAREST,
                glow::NEAREST,
                Some("lanczos scratch"),
            )
        });
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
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
        texture
    }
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
    fn visible_slice_clips_viewport_and_pads_source_rows() {
        let panned = compute_visible_slice(
            SeatGeometry {
                origin: (-200.0, -500.0),
                size: (2031.0, 2880.0),
            },
            (1280, 1000),
            (4062, 5760),
        )
        .expect("panned slice");
        assert_eq!(panned.origin_x_px, 0);
        assert_eq!(panned.width_px, 1280);
        assert!((900..=994).contains(&panned.source_y_range.start));
        assert!((3007..=3100).contains(&panned.source_y_range.end));
        assert!(panned.is_minified());

        let exact = compute_visible_slice(
            SeatGeometry {
                origin: (0.0, 0.0),
                size: (1805.0, 2560.0),
            },
            (2560, 1440),
            (1805, 2560),
        )
        .expect("1:1 slice");
        assert!(!exact.is_minified());
        assert!(
            compute_visible_slice(
                SeatGeometry {
                    origin: (2600.0, 0.0),
                    size: (500.0, 500.0),
                },
                (2560, 1440),
                (1805, 2560),
            )
            .is_none()
        );

        let huge_pan = compute_visible_slice(
            SeatGeometry {
                origin: (-1e12, -1e12),
                size: (2e12, 2e12),
            },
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
            SeatGeometry {
                origin: (0.0, 0.0),
                size: (1e-9, 1e-9),
            },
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
                        SeatGeometry { origin, size },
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

            let seat = SeatGeometry {
                origin: (origin_x, origin_y),
                size: (size_x, size_y),
            };
            if let Some(slice) = compute_visible_slice(
                seat,
                (clip_width, clip_height),
                (texture_width, texture_height),
            ) {
                prop_assert!(slice.origin_x_px >= 0);
                prop_assert!(slice.width_px > 0);
                prop_assert!(
                    slice.origin_x_px.saturating_add(slice.width_px)
                        <= clip_width
                );
                let gl_height = program::gl_size(texture_height);
                prop_assert!(slice.source_y_range.start >= 0);
                prop_assert!(
                    slice.source_y_range.start < slice.source_y_range.end
                );
                prop_assert!(slice.source_y_range.end <= gl_height);
            }
        }
    }
}
