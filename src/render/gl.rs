//! Generic GL plumbing: shader compilation, empty VAO, frame state, and base GLSL.

#![expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "scoped to GL helpers sharing one current-context invariant"
)]

use std::sync::Arc;

use egui_glow::glow;
use egui_glow::glow::Context;
use egui_glow::glow::HasContext as _;
use egui_glow::glow::Program;
use egui_glow::glow::Shader;
use egui_glow::glow::Texture;
use egui_glow::glow::UniformLocation;
use egui_glow::glow::VertexArray;
use indoc::indoc;

const QUAD_VERTEX_COUNT: i32 = 4;
const FIRST_VERTEX_INDEX: i32 = 0;

pub const BASE_MIP_LEVEL: i32 = 0;
pub const NO_BORDER: i32 = 0;

pub const GLSL_VERSION: &str = "#version 330 core\n";

// The quad is a fixed -1..1 strip generated from gl_VertexID; uniforms
// place it at the seat rect. Clip space is bottom-origin; winit coords
// are top-origin.
pub const VERTEX_SHADER_SOURCE: &str = indoc! {"
    #version 330 core

    uniform vec2 u_window_size_px;
    uniform vec2 u_seat_origin_px;
    uniform vec2 u_seat_size_px;
    out vec2 v_seat_px;
    void main() {
        vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
        vec2 seat_px = corner * u_seat_size_px;
        v_seat_px = seat_px;
        vec2 screen_px = u_seat_origin_px + seat_px;
        gl_Position = vec4(screen_px.x / u_window_size_px.x * 2.0 - 1.0,
                           1.0 - screen_px.y / u_window_size_px.y * 2.0,
                           0.0, 1.0);
    }
"};

pub const FULLSCREEN_VERTEX_SHADER_SOURCE: &str = indoc! {"
    #version 330 core

    void main() {
        vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
        gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
    }
"};

pub const GLSL_BAYER4: &str = indoc! {"
    const int BAYER_SIDE = 4;
    const int BAYER_MASK = BAYER_SIDE - 1;
    const float BAYER_CELL_COUNT = float(BAYER_SIDE * BAYER_SIDE);
    const float DITHER_CENTER_BIAS = 0.5;
    const float OUTPUT_8BIT_MAX = 255.0;
    float dither_offset(vec2 fragment_px) {
        float thresholds[16] = float[16](
            0.0, 8.0, 2.0, 10.0,
            12.0, 4.0, 14.0, 6.0,
            3.0, 11.0, 1.0, 9.0,
            15.0, 7.0, 13.0, 5.0
        );
        ivec2 cell = ivec2(fragment_px) & BAYER_MASK;
        float bayer_unit = thresholds[cell.x + BAYER_SIDE * cell.y] / BAYER_CELL_COUNT;
        return (bayer_unit - DITHER_CENTER_BIAS) / OUTPUT_8BIT_MAX;
    }
"};

pub fn size(value: u32) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "GL uniforms and textures take f32; narrowing happens at this boundary"
)]
pub fn coord(value: f64) -> f32 {
    value as f32
}

/// Name one object when the driver exposes `KHR_debug`.
pub fn label(
    gl: &Context,
    object_namespace: u32,
    object_id: u32,
    debug_label: &str,
) {
    if gl.supports_debug() {
        // SAFETY: `gl` is current with `KHR_debug` supported and `object_id` is live.
        unsafe {
            gl.object_label(
                object_namespace,
                object_id,
                Some(debug_label),
            );
        }
    }
}

pub struct EmptyVao {
    gl: Arc<Context>,
    handle: VertexArray,
}

impl EmptyVao {
    pub const fn handle(&self) -> VertexArray {
        self.handle
    }

    pub fn new(
        gl: Arc<Context>,
        debug_name: &str,
    ) -> eros::Result<Self> {
        // SAFETY: Context is current (`Window` invariant).
        let vertex_array =
            unsafe { gl.create_vertex_array() }.map_err(|error| {
                eros::error!(
                    "GL vertex array object creation failed: {error}"
                )
            })?;
        label(&gl, glow::VERTEX_ARRAY, vertex_array.0.get(), debug_name);
        // SAFETY: Context is current and `vertex_array` was just created.
        unsafe {
            gl.bind_vertex_array(Some(vertex_array));
        }
        Ok(Self {
            gl,
            handle: vertex_array,
        })
    }
}

impl Drop for EmptyVao {
    fn drop(&mut self) {
        // SAFETY: Context is current (`Window` drop order) and `self` owns `handle`.
        unsafe {
            self.gl.delete_vertex_array(self.handle);
        }
    }
}

struct ShaderGuard<'context> {
    gl: &'context Context,
    shader: Shader,
}

impl Drop for ShaderGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.gl` is the current context and `self.shader` is owned
        // uniquely by this guard.
        unsafe {
            self.gl.delete_shader(self.shader);
        }
    }
}

fn compile_shader<'context>(
    gl: &'context Context,
    shader_stage: u32,
    sources: &[&str],
) -> eros::Result<ShaderGuard<'context>> {
    // SAFETY: Caller ensures the GL context is current on the render thread.
    let shader =
        unsafe { gl.create_shader(shader_stage) }.map_err(|error| {
            eros::error!("GL shader object creation failed: {error}")
        })?;
    let guard = ShaderGuard { gl, shader };
    let source = sources.concat();
    // SAFETY: `guard.shader` was just created on the current context.
    unsafe {
        gl.shader_source(guard.shader, &source);
        gl.compile_shader(guard.shader);
        if !gl.get_shader_compile_status(guard.shader) {
            let info_log = gl.get_shader_info_log(guard.shader);
            return Err(eros::error!(
                "GL shader compile failed: {info_log}"
            ));
        }
    }
    Ok(guard)
}

pub struct ShaderPipeline {
    pub gl: Arc<Context>,
    pub program: Program,
}

impl Drop for ShaderPipeline {
    fn drop(&mut self) {
        // SAFETY: Context is current (`Window` drop order) and `self` owns `program`.
        unsafe {
            self.gl.delete_program(self.program);
        }
    }
}

pub fn uniform_location(
    gl: &Context,
    program: Program,
    name: &str,
) -> UniformLocation {
    // SAFETY: Context is current and `program` is linked.
    let found = unsafe { gl.get_uniform_location(program, name) };
    #[expect(
        clippy::expect_used,
        reason = "declared and used in the in-tree shader sources, so a miss is an in-tree regression"
    )]
    found.expect("uniform location in shader")
}

pub fn link(
    gl: Arc<Context>,
    vertex_source: &str,
    fragment_sources: &[&str],
    samplers: &[(i32, &str)],
    debug_name: &str,
) -> eros::Result<ShaderPipeline> {
    // SAFETY: Context is current.
    let program = unsafe { gl.create_program() }.map_err(|error| {
        eros::error!("GL program object creation failed: {error}")
    })?;
    let gl_program = ShaderPipeline { gl, program };
    {
        let vertex_shader = compile_shader(
            &gl_program.gl,
            glow::VERTEX_SHADER,
            &[vertex_source],
        )?;
        let fragment_shader = compile_shader(
            &gl_program.gl,
            glow::FRAGMENT_SHADER,
            fragment_sources,
        )?;
        // SAFETY: Context is current; `gl_program.program` and both shaders are live.
        unsafe {
            gl_program
                .gl
                .attach_shader(gl_program.program, vertex_shader.shader);
            gl_program
                .gl
                .attach_shader(gl_program.program, fragment_shader.shader);
            gl_program.gl.link_program(gl_program.program);
            if !gl_program.gl.get_program_link_status(gl_program.program) {
                let info_log =
                    gl_program.gl.get_program_info_log(gl_program.program);
                return Err(eros::error!(
                    "GL program link failed ({debug_name}): {info_log}"
                ));
            }
        }
    }
    // Sampler units are fixed; draw calls rebind textures only.
    // SAFETY: Context is current and `gl_program.program` is linked.
    unsafe {
        gl_program.gl.use_program(Some(gl_program.program));
        for &(unit, name) in samplers {
            let location =
                uniform_location(&gl_program.gl, gl_program.program, name);
            gl_program.gl.uniform_1_i32(Some(&location), unit);
        }
    }
    label(
        &gl_program.gl,
        glow::PROGRAM,
        gl_program.program.0.get(),
        debug_name,
    );
    Ok(gl_program)
}

#[derive(Clone, Copy)]
pub struct DrawTarget {
    pub window: (i32, i32),
    pub clip: (i32, i32),
}

impl DrawTarget {
    pub fn new(
        window: (u32, u32),
        clip_size: (u32, u32),
    ) -> Option<Self> {
        let window = (size(window.0), size(window.1));
        let clip = (
            size(clip_size.0).min(window.0),
            size(clip_size.1).min(window.1),
        );
        (clip.0 > 0 && clip.1 > 0).then_some(Self { window, clip })
    }
}

pub fn restore_screen_state(gl: &Context, target: DrawTarget) {
    // SAFETY: Context is current.
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.viewport(0, 0, target.window.0, target.window.1);
        gl.enable(glow::SCISSOR_TEST);
        // GL scissor is bottom-origin; viewport sits at the window's top-left.
        gl.scissor(
            0,
            target.window.1 - target.clip.1,
            target.clip.0,
            target.clip.1,
        );
        gl.enable(glow::BLEND);
        gl.blend_func_separate(
            glow::ONE,
            glow::ONE_MINUS_SRC_ALPHA,
            glow::ONE,
            glow::ONE_MINUS_SRC_ALPHA,
        );
    }
}

pub fn begin_frame(
    gl: &Context,
    vao: VertexArray,
    target: DrawTarget,
) {
    restore_screen_state(gl, target);
    // SAFETY: Context is current and `vao` is owned by `PageRenderer`.
    unsafe {
        gl.bind_vertex_array(Some(vao));
    }
}

pub fn draw_quad(gl: &Context) {
    // SAFETY: Context is current, the active program and empty VAO are bound.
    unsafe {
        gl.draw_arrays(
            glow::TRIANGLE_STRIP,
            FIRST_VERTEX_INDEX,
            QUAD_VERTEX_COUNT,
        );
    }
}

pub struct QuadUniforms {
    window_size: UniformLocation,
    seat_origin: UniformLocation,
    seat_size: UniformLocation,
}

impl QuadUniforms {
    pub fn lookup(gl: &Context, program: Program) -> Self {
        let location = |name: &str| uniform_location(gl, program, name);
        Self {
            window_size: location("u_window_size_px"),
            seat_origin: location("u_seat_origin_px"),
            seat_size: location("u_seat_size_px"),
        }
    }

    pub fn bind(
        &self,
        gl: &Context,
        window: (i32, i32),
        origin: (f64, f64),
        quad_size: (f64, f64),
    ) {
        // SAFETY: Context is current; `self` belongs to the active program.
        unsafe {
            gl.uniform_2_f32(
                Some(&self.window_size),
                coord(f64::from(window.0)),
                coord(f64::from(window.1)),
            );
            gl.uniform_2_f32(
                Some(&self.seat_origin),
                coord(origin.0),
                coord(origin.1),
            );
            gl.uniform_2_f32(
                Some(&self.seat_size),
                coord(quad_size.0),
                coord(quad_size.1),
            );
        }
    }
}

/// Create and configure a single-level 2D texture bound to `TEXTURE_2D`.
pub fn create_2d_texture(
    gl: &Context,
    minification_filter: u32,
    magnification_filter: u32,
    debug_name: Option<&str>,
) -> Texture {
    // SAFETY: Context is current.
    unsafe {
        #[expect(
            clippy::expect_used,
            reason = "texture-creation failure panics by policy"
        )]
        let texture = gl.create_texture().expect("GL texture object");
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        for (parameter, value) in [
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_MIN_FILTER, minification_filter),
            (glow::TEXTURE_MAG_FILTER, magnification_filter),
        ] {
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                parameter,
                value.cast_signed(),
            );
        }
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_BASE_LEVEL,
            BASE_MIP_LEVEL,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MAX_LEVEL,
            BASE_MIP_LEVEL,
        );
        if let Some(text) = debug_name {
            label(gl, glow::TEXTURE, texture.0.get(), text);
        }
        texture
    }
}
