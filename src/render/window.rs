//! Wayland window, EGL context, and egui host.
//! Drops `painter` while `context` is current, then GL/surface/winit.

use core::num::NonZeroU32;
use std::sync::Arc;

use egui::Color32;
use egui::Context as EguiContext;
use egui::FontProvider;
use egui_glow::Painter;
use egui_glow::ShaderVersion;
#[cfg(debug_assertions)]
use egui_glow::glow;
use egui_glow::glow::Context as GlowContext;
#[cfg(debug_assertions)]
use egui_glow::glow::HasContext as _;
use glutin::context::PossiblyCurrentContext;
use glutin::surface::Surface;
use glutin::surface::WindowSurface;
use winit::dpi::PhysicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::event_loop::OwnedDisplayHandle;
use winit::window::Window as WinitWindow;

/// Initial window size, logical px.
const INITIAL_WINDOW_WIDTH: f64 = 1000.0;
const INITIAL_WINDOW_HEIGHT: f64 = 750.0;

const WAYLAND_APP_ID: &str = "cryslen";
const WINDOW_TITLE: &str = "cryslen";

const OPENGL_MAJOR_VERSION: u8 = 3;
const OPENGL_MINOR_VERSION: u8 = 3;
const TRANSLUCENT_CONFIG_ALPHA_BITS: u8 = 8;
const MIN_CONFIG_ALPHA_BITS: u8 = 0;
const CONFIG_DEPTH_BITS: u8 = 0;
const CONFIG_STENCIL_BITS: u8 = 0;

const OPAQUE_BACKGROUND_COLOR: Color32 = Color32::from_rgb(20, 20, 23);
const TRANSLUCENT_BACKGROUND_ALPHA: u8 = 179;
const TRANSLUCENT_BACKGROUND_COLOR: Color32 =
    Color32::from_rgba_unmultiplied_const(
        OPAQUE_BACKGROUND_COLOR.r(),
        OPAQUE_BACKGROUND_COLOR.g(),
        OPAQUE_BACKGROUND_COLOR.b(),
        TRANSLUCENT_BACKGROUND_ALPHA,
    );

const DEFAULT_FONT_WEIGHT: f32 = 450.0;

fn create_font_provider() -> Arc<dyn FontProvider> {
    use egui::FallbackRequest;
    use egui::FontInsert;
    use egui::epaint::text::VariationCoords;
    use egui_system_font_provider::SystemFontProvider;

    let system_fonts = SystemFontProvider::new();
    Arc::new(move |request: &FallbackRequest<'_>| -> Option<FontInsert> {
        let mut insert = system_fonts.font_for(request)?;
        // Variable CJK fonts such as Noto Sans CJK VF default to weight 100 (Thin).
        insert.data.tweak.coords =
            VariationCoords::new([(b"wght", DEFAULT_FONT_WEIGHT)]);
        Some(insert)
    })
}

#[must_use = "call finish() to paint egui and swap buffers"]
pub struct Frame<'window> {
    window: &'window mut Window,
    size: PhysicalSize<u32>,
    scale_factor: f64,
}

impl Frame<'_> {
    pub const fn size(&self) -> (u32, u32) {
        (self.size.width, self.size.height)
    }

    pub const fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    pub fn finish(
        self,
        paint_ui: impl FnMut(&EguiContext),
    ) -> anyhow::Result<()> {
        use egui::Pos2;
        use egui::RawInput;
        use egui::Rect;
        use egui::ViewportId;
        use glutin::prelude::GlSurface as _;

        #[expect(
            clippy::cast_possible_truncation,
            reason = "egui pixels_per_point is f32"
        )]
        let pixels_per_point = self.scale_factor as f32;
        let logical_size =
            self.size.to_logical::<f32>(self.scale_factor);
        let screen = Rect::from_min_size(
            Pos2::ZERO,
            egui::vec2(logical_size.width, logical_size.height),
        );
        let mut input = RawInput {
            screen_rect: screen.is_positive().then_some(screen),
            max_texture_side: Some(self.window.painter.max_texture_side()),
            ..Default::default()
        };
        input
            .viewports
            .entry(ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(pixels_per_point);
        let mut output =
            self.window.egui_context.run_pass(input, paint_ui);
        let clipped_primitives = self
            .window
            .egui_context
            .tessellate(output.shapes, output.pixels_per_point);
        self.window.painter.paint_and_update_textures(
            [self.size.width, self.size.height],
            output.pixels_per_point,
            &clipped_primitives,
            &mut output.textures_delta,
        );
        self.window.winit.pre_present_notify();
        self.window.surface.swap_buffers(&self.window.context)?;
        Ok(())
    }
}

/// Window, EGL context, and egui host. vsync is `DontWait`; call
/// `begin_frame()` and `Frame::finish()` to draw and swap buffers.
pub struct Window {
    // Drop order: `painter` destroyed in `Drop` while `context` is current,
    // `gl` before `context` (unsets debug callback), `context` before
    // `surface`, `surface` before `winit`, and `_display` last.
    egui_context: EguiContext,
    painter: Painter,
    gl: Arc<GlowContext>,
    context: PossiblyCurrentContext,
    surface: Surface<WindowSurface>,
    winit: WinitWindow,
    _display: OwnedDisplayHandle,
    /// Premultiplied framebuffer clear color (Wayland ARGB convention).
    /// Opaque fallback ignores any alpha bits carried by the matched config.
    clear_color: [f32; 4],
    /// Size the surface was last resized to. Creation counts as the
    /// first resize.
    resized_to: (NonZeroU32, NonZeroU32),
}

impl Drop for Window {
    fn drop(&mut self) {
        // egui_glow reports leaked resources if destroy never runs.
        self.painter.destroy();
    }
}

impl Window {
    /// Create the window with a desktop OpenGL 3.3 core context.
    pub fn new(event_loop: &ActiveEventLoop) -> anyhow::Result<Self> {
        use std::ffi::CString;

        use glutin::config::Api as ConfigApi;
        use glutin::config::ConfigTemplateBuilder;
        use glutin::config::GlConfig as _;
        use glutin::context::ContextApi;
        use glutin::context::ContextAttributesBuilder;
        use glutin::context::GlProfile;
        use glutin::context::NotCurrentGlContext as _;
        use glutin::context::Version;
        use glutin::display::Display;
        use glutin::display::DisplayApiPreference;
        use glutin::display::GlDisplay as _;
        use glutin::prelude::GlSurface as _;
        use glutin::surface::SurfaceAttributesBuilder;
        use glutin::surface::SwapInterval;
        use winit::dpi::LogicalSize;
        use winit::platform::wayland::WindowAttributesExtWayland as _;
        use winit::raw_window_handle::HasDisplayHandle as _;
        use winit::raw_window_handle::HasWindowHandle as _;
        use winit::window::WindowAttributes;

        const EGUI_SHADER_PREFIX: &str = "";
        const EGUI_DITHERING: bool = true;

        let display = event_loop.owned_display_handle();
        let raw_display = display.display_handle()?.as_raw();
        // SAFETY: `display` outlives `gl_display` locally and `_display` drops
        // last in `Window`.
        let gl_display = unsafe {
            Display::new(raw_display, DisplayApiPreference::Egl)
        }?;
        // Prefer a config with alpha so the desktop shows through; a machine
        // without one runs opaque.
        let config_template = ConfigTemplateBuilder::new()
            .with_api(ConfigApi::OPENGL)
            .with_alpha_size(MIN_CONFIG_ALPHA_BITS)
            .with_depth_size(CONFIG_DEPTH_BITS)
            .with_stencil_size(CONFIG_STENCIL_BITS)
            .build();
        let mut opaque_fallback = None;
        let mut translucent_config = None;
        // SAFETY: `config_template` sets no raw window handle.
        for config in unsafe { gl_display.find_configs(config_template) }?
        {
            if config.alpha_size() >= TRANSLUCENT_CONFIG_ALPHA_BITS {
                translucent_config = Some(config);
                break;
            }
            opaque_fallback.get_or_insert(config);
        }
        let (gl_config, translucent) = translucent_config
            .map(|config| (config, true))
            .or_else(|| opaque_fallback.map(|config| (config, false)))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no desktop OpenGL config on this EGL display"
                )
            })?;

        let window_attributes = WindowAttributes::default()
            .with_name(WAYLAND_APP_ID, WAYLAND_APP_ID)
            .with_resizable(true)
            .with_inner_size(LogicalSize {
                width: INITIAL_WINDOW_WIDTH,
                height: INITIAL_WINDOW_HEIGHT,
            })
            .with_title(WINDOW_TITLE)
            .with_transparent(translucent);

        let window = event_loop.create_window(window_attributes)?;
        let raw_window = window.window_handle()?.as_raw();
        let context_attributes = ContextAttributesBuilder::new()
            .with_context_api(ContextApi::OpenGl(Some(Version::new(
                OPENGL_MAJOR_VERSION,
                OPENGL_MINOR_VERSION,
            ))))
            .with_profile(GlProfile::Core)
            .build(Some(raw_window));
        // SAFETY: `window` owns `raw_window` and outlives the context.
        let pending_context = unsafe {
            gl_display.create_context(&gl_config, &context_attributes)
        }?;

        let inner_size = window.inner_size();
        let width = NonZeroU32::new(inner_size.width)
            .ok_or_else(|| anyhow::anyhow!("window width is zero"))?;
        let height = NonZeroU32::new(inner_size.height)
            .ok_or_else(|| anyhow::anyhow!("window height is zero"))?;
        let surface_attributes =
            SurfaceAttributesBuilder::<WindowSurface>::new()
                .build(raw_window, width, height);
        // SAFETY: `window` owns `raw_window` and outlives `surface`.
        let surface = unsafe {
            gl_display
                .create_window_surface(&gl_config, &surface_attributes)
        }?;
        let context = pending_context.make_current(&surface)?;
        surface.set_swap_interval(&context, SwapInterval::DontWait)?;

        // SAFETY: `context` is current and `gl_display` is alive for lookups.
        let gl = unsafe {
            GlowContext::from_loader_function(|symbol| {
                #[expect(
                    clippy::expect_used,
                    reason = "symbol names are static ASCII GL entry points, NUL-free by construction"
                )]
                let symbol = CString::new(symbol)
                    .expect("GL proc name without interior NUL");
                gl_display.get_proc_address(&symbol)
            })
        };
        #[cfg(debug_assertions)]
        let mut gl = gl;
        #[cfg(debug_assertions)]
        if gl.supports_debug() {
            // SAFETY: the context is current, supports debug output, and the
            // callback only logs.
            unsafe {
                gl.debug_message_callback(
                    |source, kind, id, severity, message| {
                        if severity == glow::DEBUG_SEVERITY_NOTIFICATION {
                            return;
                        }
                        tracing::debug!(
                            source,
                            kind,
                            id,
                            severity,
                            message = message,
                            "GL debug message"
                        );
                    },
                );
            }
            // SAFETY: the context is current and debug output callback is installed.
            unsafe {
                gl.enable(glow::DEBUG_OUTPUT);
            }
        }
        let gl = Arc::new(gl);
        let egui_context = EguiContext::default();
        egui_context.add_font_provider(create_font_provider());
        let clear_color = if translucent {
            TRANSLUCENT_BACKGROUND_COLOR
        } else {
            OPAQUE_BACKGROUND_COLOR
        }
        .to_normalized_gamma_f32();
        // Keep `Painter::new` as the last fallible step so `painter` cannot
        // leak without `Window::drop` running.
        let painter = Painter::new(
            Arc::clone(&gl),
            EGUI_SHADER_PREFIX,
            Some(ShaderVersion::Gl140),
            EGUI_DITHERING,
        )?;
        Ok(Self {
            egui_context,
            painter,
            gl,
            context,
            surface,
            winit: window,
            _display: display,
            clear_color,
            resized_to: (width, height),
        })
    }

    pub fn gl(&self) -> Arc<GlowContext> {
        Arc::clone(&self.gl)
    }

    pub const fn winit(&self) -> &WinitWindow {
        &self.winit
    }

    pub fn begin_frame(&mut self) -> Option<Frame<'_>> {
        use glutin::prelude::GlSurface as _;

        let size = self.winit.inner_size();
        let width = NonZeroU32::new(size.width)?;
        let height = NonZeroU32::new(size.height)?;
        if (width, height) != self.resized_to {
            self.surface.resize(&self.context, width, height);
            self.resized_to = (width, height);
        }
        self.painter.clear([size.width, size.height], self.clear_color);
        let scale_factor = self.winit.scale_factor();
        Some(Frame {
            window: self,
            size,
            scale_factor,
        })
    }
}
