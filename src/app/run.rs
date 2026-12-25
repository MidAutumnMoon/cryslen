use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::ElementState;
use winit::event::KeyEvent;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::KeyCode;
use winit::keyboard::ModifiersState;
use winit::keyboard::PhysicalKey;
use winit::window::WindowId;

use crate::app::chrome;
use crate::app::chrome::ReadingStatus;
use crate::app::chrome::StatusLine;
use crate::app::input;
use crate::app::input::Action;
use crate::app::input::JumpOutcome;
use crate::app::input::PointerState;
use crate::app::layout::FitMode;
use crate::app::layout::ReadingMode;
use crate::app::layout::Viewport;
use crate::app::reading::Reading;
use crate::book::catalog;
use crate::book::loader::DecodePool;
use crate::book::loader::PageEvent;
use crate::book::playback::Playback;
use crate::book::source::PreparedBook;
use crate::book::source::Source;
use crate::book::thumbs::ThumbHandle;
use crate::book::thumbs::ThumbStore;
use crate::render::cache::Role;
use crate::render::cache::Slot;
use crate::render::cache::SlotTable;
use crate::render::textures::DrawQuad;
use crate::render::textures::PageRenderer;
use crate::render::window::Window;

#[derive(Debug, Clone, Copy)]
struct Wake;

struct BookStep {
    needs_redraw: bool,
    next_deadline: Option<Instant>,
}

fn reading_status_line<'text, Item>(
    reading: &'text Reading,
    jump_digits: Option<&'text str>,
    zoom_scale: f64,
    open_fault: Option<&'text str>,
    cache: &SlotTable<Item>,
) -> StatusLine<'text>
where
    Item: Slot,
{
    use crate::image::decode::codec;

    let on_screen = reading.on_screen();
    let page_fault = reading.on_screen_fault();
    let status_page = if page_fault.is_some() {
        None
    } else {
        on_screen.pages().find_map(|page| {
            cache.page_info(page).map(|info| (page, info))
        })
    };
    let named_page = page_fault.map_or_else(
        || status_page.map_or(on_screen.first, |(page, _)| page),
        |(page, _)| page,
    );
    let entry = reading.page_entry(named_page);
    let (page_dims, actual_format) = match status_page {
        Some((_, info)) => {
            let claimed_format = codec::format_from_name(entry);
            let actual_format = (claimed_format != Some(info.format))
                .then_some(info.format);
            (Some(info.dims), actual_format)
        }
        None => (None, None),
    };
    let fault = open_fault.or_else(|| page_fault.map(|(_, text)| text));
    StatusLine {
        reading: Some(ReadingStatus {
            page_count: reading.page_count(),
            spread: on_screen,
            mode: reading.mode(),
            page_dims,
            actual_format,
            active_fit: reading.active_fit(),
            zoom_scale,
            jump_digits,
        }),
        book: reading.book_name(),
        entry,
        show_loading: fault.is_none() && reading.show_loading(),
        fault,
    }
}

struct LoadedBook {
    source: Arc<Source>,
    thumb_handle: Option<Arc<ThumbHandle>>,
    reading: Reading,
    loader: DecodePool,
    playback: Playback,
    jump_digits: Option<String>,
}

impl LoadedBook {
    fn open(
        path: PathBuf,
        land_on: Option<&str>,
        prepared: PreparedBook,
        book_thumbs: Option<ThumbHandle>,
        max_texture_edge: u32,
        previous_view: Option<(ReadingMode, FitMode)>,
        wake: &Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        let is_archive = prepared.is_archive();
        let (mode, fit_mode) = previous_view.unwrap_or_else(|| {
            let mode = if is_archive {
                ReadingMode::Manga
            } else {
                ReadingMode::Normal
            };
            (mode, FitMode::default())
        });
        let names = prepared.names().clone();
        let source = Arc::new(prepared.start());
        let thumb_handle = book_thumbs.map(Arc::new);
        let (reading, initial_plan) = Reading::open(
            path,
            is_archive,
            names,
            land_on,
            mode,
            fit_mode,
            thumb_handle.is_some(),
        );
        let loader = DecodePool::start(
            Arc::clone(&source),
            thumb_handle.clone(),
            max_texture_edge,
            initial_plan,
            Arc::clone(wake),
        );
        tracing::debug!(
            path = %reading.path().display(),
            count = reading.page_count().get(),
            "book adopted"
        );
        let playback = Playback::new(
            Arc::clone(&source),
            max_texture_edge,
            Arc::clone(wake),
        );
        Self {
            source,
            thumb_handle,
            reading,
            loader,
            playback,
            jump_digits: None,
        }
    }

    fn reconcile(
        &mut self,
        pages: &mut PageRenderer,
        is_skimming: bool,
        now: Instant,
    ) -> BookStep {
        let mut needs_redraw = false;
        let mut updated_pages = Vec::new();
        for event in self.loader.drain() {
            match event {
                PageEvent::Ready { page, image } => {
                    match pages.insert_image(page, &image) {
                        Ok(false) => {}
                        Ok(true) => {
                            updated_pages.push(page);
                        }
                        Err(fault) => {
                            tracing::warn!(
                                page,
                                %fault,
                                "texture upload refused"
                            );
                            if !pages.cache().has(page, Role::Page) {
                                self.reading
                                    .record_fault(page, fault.to_string());
                                needs_redraw = true;
                            }
                        }
                    }
                }
                PageEvent::Failed { page, fault } => {
                    self.reading.record_fault(page, fault);
                    needs_redraw = true;
                }
            }
        }

        if let Some(thumb_handle) = &self.thumb_handle {
            let pages_to_hydrate =
                self.reading.thumbs_to_hydrate(is_skimming, pages.cache());
            for page in pages_to_hydrate {
                if let Some(thumb) = thumb_handle.load(page) {
                    pages.insert_thumb(page, &thumb);
                    updated_pages.push(page);
                }
            }
        }

        let view_step = self.reading.reconcile_view(
            pages.cache_mut(),
            is_skimming,
            self.thumb_handle.is_some(),
            now,
        );
        if view_step.needs_redraw
            || updated_pages
                .iter()
                .any(|&page| self.reading.on_screen().contains(page))
        {
            needs_redraw = true;
        }
        if let Some(plan) = view_step.next_plan {
            self.loader.set_work(plan);
        }

        if self.playback.step(view_step.playback_pages, |page, image| {
            if let Err(error) = pages.update_page_frame(page, image) {
                tracing::warn!(
                    page,
                    %error,
                    "playback frame upload failed"
                );
            }
        }) {
            needs_redraw = true;
        }
        BookStep {
            needs_redraw,
            next_deadline: view_step.next_deadline,
        }
    }

    fn resolve_frame<'text, Item>(
        &'text self,
        viewport: Viewport,
        open_fault: Option<&'text str>,
        cache: &SlotTable<Item>,
    ) -> (Vec<DrawQuad>, StatusLine<'text>)
    where
        Item: Slot,
    {
        let (zoom_scale, quads) =
            self.reading.resolve_frame(viewport, cache);
        let status = reading_status_line(
            &self.reading,
            self.jump_digits.as_deref(),
            zoom_scale,
            open_fault,
            cache,
        );
        (quads, status)
    }

    fn stop_and_join(mut self) {
        self.loader.stop();
        self.playback.stop_and_join();
        self.loader.stop_and_join();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpeningLabel {
    book: Option<String>,
    entry: String,
}

impl OpeningLabel {
    fn from_path(path: &Path) -> Self {
        let normalized = catalog::normalize_path(path);
        let book = normalized
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned());
        let entry = normalized.file_name().map_or_else(
            || normalized.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Self { book, entry }
    }

    fn status_line<'text>(
        &'text self,
        open_fault: Option<&'text str>,
    ) -> StatusLine<'text> {
        StatusLine {
            reading: None,
            book: self.book.as_deref(),
            entry: &self.entry,
            show_loading: false,
            fault: open_fault,
        }
    }
}

pub struct App {
    initial_open: Option<(PathBuf, Option<String>)>,
    opening_label: OpeningLabel,
    wake: Arc<dyn Fn() + Send + Sync>,
    window: Option<Window>,
    thumb_store: Option<ThumbStore>,
    book: Option<Box<LoadedBook>>,
    open_fault: Option<String>,
    viewport: Viewport,
    modifiers: ModifiersState,
    pointer: PointerState,
    skimming_turn_keys: HashSet<KeyCode>,
    needs_redraw: bool,
    fatal_error: Option<eros::ErrorUnion>,
}

impl App {
    pub fn run(path: &Path) -> eros::Result<()> {
        use winit::event_loop::EventLoop;

        let opening_label = OpeningLabel::from_path(path);
        let initial_open = resolve_source_target(path);
        let event_loop = EventLoop::<Wake>::with_user_event().build()?;
        let proxy = event_loop.create_proxy();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if proxy.send_event(Wake).is_err() {
                tracing::trace!("event loop closed");
            }
        });
        let mut app = Self {
            initial_open: Some(initial_open),
            opening_label,
            wake,
            window: None,
            thumb_store: None,
            book: None,
            open_fault: None,
            viewport: Viewport::default(),
            modifiers: ModifiersState::empty(),
            pointer: PointerState::default(),
            skimming_turn_keys: HashSet::new(),
            needs_redraw: false,
            fatal_error: None,
        };
        event_loop.run_app(&mut app)?;
        app.fatal_error.map_or(Ok(()), Err)
    }

    fn fail(
        &mut self,
        error: eros::ErrorUnion,
        event_loop: &ActiveEventLoop,
    ) {
        self.fatal_error = Some(error);
        event_loop.exit();
    }

    fn open_book(&mut self, path: PathBuf, land_on: Option<&str>) {
        let Some(max_texture_edge) =
            self.window.as_ref().map(Window::max_texture_edge)
        else {
            return;
        };
        let reclaimable_bytes = self
            .book
            .as_deref()
            .map_or(0, |book| book.source.archive_resident_bytes());
        let prepared = match Source::prepare(&path, reclaimable_bytes) {
            Ok(prepared) => prepared,
            Err(fault) => {
                tracing::warn!(%fault, path = %path.display(), "book open failed");
                self.open_fault = Some(fault.to_string());
                self.needs_redraw = true;
                return;
            }
        };
        let book_thumbs = self.thumb_store.as_ref().and_then(|store| {
            store.open_book(&path, prepared.is_archive(), prepared.names())
        });
        let previous_view = self.book.take().map(|previous| {
            (previous.reading.mode(), previous.reading.fit_mode())
        });
        if let Some(window) = &mut self.window {
            window.pages_mut().cache_mut().clear();
        }

        let loaded = LoadedBook::open(
            path,
            land_on,
            prepared,
            book_thumbs,
            max_texture_edge,
            previous_view,
            &self.wake,
        );
        self.open_fault = None;
        self.skimming_turn_keys.clear();
        self.set_dragging(false);
        self.book = Some(Box::new(loaded));
        self.needs_redraw = true;
    }

    fn is_fullscreen(&self) -> bool {
        self.window
            .as_ref()
            .is_some_and(|window| window.winit().fullscreen().is_some())
    }

    fn is_jumping(&self) -> bool {
        self.book
            .as_deref()
            .is_some_and(|book| book.jump_digits.is_some())
    }

    fn show_status_bar(&self) -> bool {
        !self.is_fullscreen()
            || self.open_fault.is_some()
            || self
                .book
                .as_deref()
                .and_then(|book| book.reading.on_screen_fault())
                .is_some()
    }

    fn sync_viewport(&mut self) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let size = window.winit().inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let next = chrome::page_viewport(
            (size.width, size.height),
            window.winit().scale_factor(),
            self.show_status_bar(),
        );
        if next != self.viewport {
            self.viewport = next;
            self.needs_redraw = true;
        }
    }

    fn set_dragging(&mut self, dragging: bool) {
        use winit::window::CursorIcon;

        if self.pointer.dragging == dragging {
            return;
        }
        self.pointer.dragging = dragging;
        if let Some(window) = self.window.as_ref() {
            let icon = if dragging {
                CursorIcon::Move
            } else {
                CursorIcon::Default
            };
            window.winit().set_cursor(icon);
        }
    }

    fn cursor_in_viewport(&self) -> Option<(f64, f64)> {
        let cursor = self.pointer.position?;
        let (width, height) = self.viewport.size();
        (width > 0
            && height > 0
            && cursor.0 >= 0.0
            && cursor.1 >= 0.0
            && cursor.0 < f64::from(width)
            && cursor.1 < f64::from(height))
        .then_some(cursor)
    }

    fn browsing_cursor(&self) -> Option<(f64, f64)> {
        (!self.is_jumping())
            .then(|| self.cursor_in_viewport())
            .flatten()
    }

    fn zoom_at(&mut self, factor: f64, cursor: (f64, f64)) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let Some(book) = self.book.as_deref_mut() else {
            return;
        };
        if book.reading.zoom(
            factor,
            cursor,
            self.viewport,
            window.pages().cache(),
        ) {
            self.needs_redraw = true;
        }
    }

    fn pan_by(&mut self, delta: (f64, f64)) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let Some(book) = self.book.as_deref_mut() else {
            return;
        };
        if book
            .reading
            .pan(delta, self.viewport, window.pages().cache())
        {
            self.needs_redraw = true;
        }
    }

    fn reconcile(&mut self, event_loop: &ActiveEventLoop) {
        use winit::event_loop::ControlFlow;

        if self.window.is_none() {
            return;
        }
        self.sync_viewport();
        let now = Instant::now();
        let Self {
            book,
            window,
            skimming_turn_keys,
            needs_redraw,
            ..
        } = self;
        let Some(window) = window.as_mut() else {
            return;
        };
        let is_skimming = !skimming_turn_keys.is_empty();

        let deadline = book.as_mut().and_then(|loaded_book| {
            let step = loaded_book.reconcile(
                window.pages_mut(),
                is_skimming,
                now,
            );
            if step.needs_redraw {
                *needs_redraw = true;
            }
            step.next_deadline
        });

        if *needs_redraw {
            window.winit().request_redraw();
        }
        event_loop.set_control_flow(
            deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }

    fn draw_frame(&mut self) -> eros::Result<()> {
        const SLOW_FRAME_THRESHOLD: Duration = Duration::from_millis(50);

        if self.window.is_none() {
            return Ok(());
        }
        self.needs_redraw = false;
        self.sync_viewport();
        let show_status_bar = self.show_status_bar();
        let frame_started = Instant::now();
        let Self {
            book,
            opening_label,
            window,
            viewport,
            open_fault,
            ..
        } = self;
        let Some(window) = window.as_mut() else {
            return Ok(());
        };
        let cache = window.pages().cache();
        let (quads, status) = book.as_deref().map_or_else(
            || {
                (
                    Vec::new(),
                    opening_label.status_line(open_fault.as_deref()),
                )
            },
            |loaded_book| {
                loaded_book.resolve_frame(
                    *viewport,
                    open_fault.as_deref(),
                    cache,
                )
            },
        );
        window.present(viewport.size(), &quads, |egui_ctx| {
            chrome::paint(egui_ctx, &status, show_status_bar);
        })?;
        if let Some(loaded_book) = book.as_deref_mut() {
            loaded_book.playback.on_frame_presented();
        }
        let elapsed = frame_started.elapsed();
        if elapsed >= SLOW_FRAME_THRESHOLD {
            tracing::info!(
                total = ?elapsed,
                shown = ?self.book.as_deref().and_then(|loaded_book| loaded_book.reading.shown()),
                "slow frame"
            );
        }
        Ok(())
    }

    fn on_key(
        &mut self,
        key: &KeyEvent,
        is_synthetic: bool,
        event_loop: &ActiveEventLoop,
    ) {
        if is_synthetic && key.state == ElementState::Pressed {
            return;
        }
        match key.state {
            ElementState::Pressed => {
                if let Some(book) = self.book.as_deref_mut()
                    && let Some(digits) = &mut book.jump_digits
                {
                    let page_count = book.reading.page_count();
                    match input::step_jump(
                        digits,
                        key.text.as_deref(),
                        key.physical_key,
                        key.repeat,
                        self.modifiers,
                        page_count,
                    ) {
                        JumpOutcome::Ignored => {}
                        JumpOutcome::Edited => self.needs_redraw = true,
                        JumpOutcome::Canceled => {
                            book.jump_digits = None;
                            self.needs_redraw = true;
                        }
                        JumpOutcome::Committed(target_page) => {
                            book.jump_digits = None;
                            self.open_fault = None;
                            book.reading
                                .jump_to_page(target_page, Instant::now());
                            self.needs_redraw = true;
                        }
                    }
                    return;
                }
                if input::is_jump_trigger(
                    key.text.as_deref(),
                    key.repeat,
                    self.modifiers,
                ) {
                    if let Some(book) = self.book.as_deref_mut() {
                        book.jump_digits = Some(String::new());
                        self.skimming_turn_keys.clear();
                        self.set_dragging(false);
                        self.needs_redraw = true;
                    }
                    return;
                }
                let PhysicalKey::Code(code) = key.physical_key else {
                    return;
                };
                let Some(action) = Action::from_key(code, self.modifiers)
                else {
                    return;
                };
                if key.repeat && !matches!(action, Action::Turn(_)) {
                    return;
                }
                if key.repeat && matches!(action, Action::Turn(_)) {
                    self.skimming_turn_keys.insert(code);
                }
                self.dispatch(action, key.repeat, event_loop);
            }
            ElementState::Released => {
                let PhysicalKey::Code(code) = key.physical_key else {
                    return;
                };
                self.skimming_turn_keys.remove(&code);
            }
        }
    }

    fn dispatch(
        &mut self,
        action: Action,
        is_repeat: bool,
        event_loop: &ActiveEventLoop,
    ) {
        match action {
            Action::Quit => event_loop.exit(),
            Action::Escape => {
                if self.is_fullscreen() {
                    if let Some(window) = self.window.as_ref() {
                        window.winit().set_fullscreen(None);
                    }
                    self.needs_redraw = true;
                } else {
                    event_loop.exit();
                }
            }
            Action::ToggleFullscreen => {
                use winit::window::Fullscreen;

                if let Some(window) = self.window.as_ref() {
                    let fullscreen_target = (!self.is_fullscreen())
                        .then_some(Fullscreen::Borderless(None));
                    window.winit().set_fullscreen(fullscreen_target);
                }
                self.needs_redraw = true;
            }
            Action::SelectFit(fit_mode) => {
                if let Some(book) = self.book.as_deref_mut() {
                    self.open_fault = None;
                    book.reading.select_fit(fit_mode);
                    self.needs_redraw = true;
                }
            }
            Action::SelectMode(mode) => {
                if let Some(book) = self.book.as_deref_mut() {
                    self.open_fault = None;
                    book.reading.select_mode(mode);
                    self.needs_redraw = true;
                }
            }
            Action::First => {
                if let Some(book) = self.book.as_deref_mut() {
                    self.open_fault = None;
                    book.reading.jump_to_first(Instant::now());
                    self.needs_redraw = true;
                }
            }
            Action::Last => {
                if let Some(book) = self.book.as_deref_mut() {
                    self.open_fault = None;
                    book.reading.jump_to_last(Instant::now());
                    self.needs_redraw = true;
                }
            }
            Action::SwitchBook(direction) => {
                let Some(path) = self
                    .book
                    .as_deref()
                    .and_then(|book| book.reading.sibling(direction))
                else {
                    return;
                };
                tracing::debug!(path = %path.display(), "book switch");
                self.open_book(path, None);
            }
            Action::Turn(turn) => {
                let Some(book) = self.book.as_deref_mut() else {
                    return;
                };
                self.open_fault = None;
                let direction = turn.direction(book.reading.mode());
                if book.reading.turn(direction, is_repeat, Instant::now())
                {
                    self.needs_redraw = true;
                }
            }
        }
    }
}

impl ApplicationHandler<Wake> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = match Window::new(event_loop) {
            Ok(window) => window,
            Err(error) => {
                self.fail(error, event_loop);
                return;
            }
        };
        self.thumb_store = ThumbStore::open();
        self.window = Some(window);
        self.needs_redraw = true;
        if let Some((path, land_on)) = self.initial_open.take() {
            self.open_book(path, land_on.as_deref());
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: Wake) {
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.reconcile(event_loop);
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(book) = self.book.take() {
            book.stop_and_join();
        }
        self.window = None;
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "winit's unhandled WindowEvent variants need no work"
    )]
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        use winit::event::MouseButton;

        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                event_loop.exit();
            }
            WindowEvent::Resized(_) => {
                if let Some(window) = &mut self.window {
                    let _size = window.sync_surface_size();
                }
                self.sync_viewport();
                self.needs_redraw = true;
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                self.sync_viewport();
                self.needs_redraw = true;
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput {
                event: key,
                is_synthetic,
                ..
            } => {
                self.on_key(&key, is_synthetic, event_loop);
            }
            WindowEvent::CursorMoved { position, .. } => {
                let current = (position.x, position.y);
                if let Some(previous) =
                    self.pointer.position.replace(current)
                    && self.pointer.dragging
                    && !self.is_jumping()
                {
                    self.pan_by((
                        current.0 - previous.0,
                        current.1 - previous.1,
                    ));
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.pointer.position = None;
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed => {
                    if self.book.is_some()
                        && self.browsing_cursor().is_some()
                    {
                        self.set_dragging(true);
                    }
                }
                ElementState::Released => self.set_dragging(false),
            },
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some(cursor) = self.browsing_cursor()
                    && let Some(window) = self.window.as_ref()
                {
                    let factor = input::wheel_zoom_factor(
                        delta,
                        window.winit().scale_factor(),
                    );
                    self.zoom_at(factor, cursor);
                }
            }
            WindowEvent::PinchGesture { delta, .. } => {
                if let Some(cursor) = self.browsing_cursor() {
                    self.zoom_at(delta.exp(), cursor);
                }
            }
            WindowEvent::Focused(false) => {
                self.skimming_turn_keys.clear();
                self.set_dragging(false);
                self.modifiers = ModifiersState::empty();
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.draw_frame() {
                    self.fail(error, event_loop);
                }
            }
            _ => {}
        }
    }
}

fn resolve_source_target(path: &Path) -> (PathBuf, Option<String>) {
    use crate::image::decode::codec;

    let normalized = catalog::normalize_path(path);
    if let Some(name) = normalized.file_name() {
        let name = name.to_string_lossy();
        if codec::format_from_name(&name).is_some() && normalized.is_file()
        {
            let parent = normalized
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            return (parent.to_path_buf(), Some(name.into_owned()));
        }
    }
    (normalized, None)
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;

    #[test]
    fn classify_argument_kinds() {
        use std::env;
        use std::fs;
        use std::os::unix::fs as unix_fs;
        use tempfile::TempDir;

        let dir = TempDir::new().expect("create temp dir");
        fs::write(dir.path().join("page.png"), b"x")
            .expect("write page.png");
        fs::write(dir.path().join("book.cbz"), b"not really a zip")
            .expect("write book.cbz");
        fs::write(dir.path().join("notes.txt"), b"not a page")
            .expect("write notes.txt");
        fs::create_dir_all(dir.path().join("sub")).expect("mkdir sub");
        unix_fs::symlink(
            dir.path().join("page.png"),
            dir.path().join("link.png"),
        )
        .expect("symlink page");
        unix_fs::symlink(
            dir.path().join("sub"),
            dir.path().join("link_dir"),
        )
        .expect("symlink dir");
        unix_fs::symlink(
            dir.path().join("missing.png"),
            dir.path().join("broken.png"),
        )
        .expect("broken symlink");

        let cases = [
            (
                dir.path().join("page.png"),
                (dir.path().to_path_buf(), Some(String::from("page.png"))),
            ),
            (
                dir.path().join("link.png"),
                (dir.path().to_path_buf(), Some(String::from("link.png"))),
            ),
            (
                dir.path().join("book.cbz"),
                (dir.path().join("book.cbz"), None),
            ),
            (dir.path().to_path_buf(), (dir.path().to_path_buf(), None)),
            (
                dir.path().join("link_dir/."),
                (dir.path().join("link_dir"), None),
            ),
            (
                dir.path().join("broken.png"),
                (dir.path().join("broken.png"), None),
            ),
            (
                dir.path().join("notes.txt"),
                (dir.path().join("notes.txt"), None),
            ),
            (
                PathBuf::from("."),
                (env::current_dir().expect("current dir"), None),
            ),
        ];
        for (path, expected) in cases {
            assert_eq!(
                resolve_source_target(&path),
                expected,
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn opening_label_handles_archive_and_image_targets() {
        assert_eq!(
            OpeningLabel::from_path(Path::new("/shelf/vol.cbz")),
            OpeningLabel {
                book: Some(String::from("shelf")),
                entry: String::from("vol.cbz"),
            }
        );
        assert_eq!(
            OpeningLabel::from_path(Path::new("/shelf/vol/002.png")),
            OpeningLabel {
                book: Some(String::from("vol")),
                entry: String::from("002.png"),
            }
        );
    }

    #[test]
    fn status_line_covers_unloaded_waiting_format_and_faults() {
        use crate::app::layout::Spread;
        use crate::book::catalog::Direction;
        use crate::book::catalog::PageNames;
        use crate::image::pixels::Format;
        use crate::image::pixels::PageInfo;
        use crate::testkit;

        let opening = OpeningLabel::from_path(Path::new("/shelf/vol.cbz"));

        let idle_open = opening.status_line(None);
        assert!(idle_open.reading.is_none());
        assert_eq!(idle_open.book, Some("shelf"));
        assert_eq!(idle_open.entry, "vol.cbz");
        assert!(!idle_open.show_loading);
        assert_eq!(idle_open.fault, None);

        let failed_open = opening.status_line(Some("cannot open"));
        assert!(!failed_open.show_loading);
        assert_eq!(failed_open.fault, Some("cannot open"));

        let names = PageNames::new(
            (0..6).map(|index| format!("ch1/{index:03}.png")).collect(),
        )
        .expect("non-empty test book");
        let (mut reading, _) = Reading::open(
            PathBuf::from("/shelf/vol_03.cbz"),
            true,
            names,
            None,
            ReadingMode::Manga,
            FitMode::Page,
            false,
        );
        let mut cache = SlotTable::default();
        cache.insert(
            0,
            Role::Page,
            PageInfo {
                dims: (800, 600),
                format: Format::Jxl,
            },
        );
        let now = Instant::now();
        let _initial_step =
            reading.reconcile_view(&mut cache, false, false, now);
        assert!(reading.turn(Direction::Forward, false, now));
        let _wait_step = reading.reconcile_view(
            &mut cache,
            false,
            false,
            now + Duration::from_millis(200),
        );

        let slow_turn =
            reading_status_line(&reading, None, 0.75, None, &cache);
        let slow_reading =
            slow_turn.reading.expect("loaded reading status");
        assert_eq!(slow_reading.mode, ReadingMode::Manga);
        assert_eq!(slow_reading.page_count, testkit::nz(6));
        assert_eq!(slow_reading.spread, Spread::single(0));
        assert_eq!(slow_reading.page_dims, Some((800, 600)));
        assert_eq!(slow_reading.actual_format, Some(Format::Jxl));
        assert!(slow_turn.show_loading);
        assert_eq!(slow_turn.book, Some("vol_03.cbz"));
        assert_eq!(slow_turn.entry, "ch1/000.png");

        reading.jump_to_first(now);
        reading.record_fault(0, String::from("bad page"));
        let faulted =
            reading_status_line(&reading, Some("3"), 0.75, None, &cache);
        assert!(!faulted.show_loading);
        assert_eq!(faulted.fault, Some("bad page"));
        let fault_reading =
            faulted.reading.expect("loaded reading status");
        assert_eq!(fault_reading.page_dims, None);
        assert_eq!(fault_reading.jump_digits, Some("3"));
    }
}
