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
use crate::app::chrome::JumpStatus;
use crate::app::chrome::ReadingStatus;
use crate::app::chrome::StatusLine;
use crate::app::input::Action;
use crate::app::input::JumpOutcome;
use crate::app::input::JumpPrompt;
use crate::app::input::PointerState;
use crate::app::layout::FitMode;
use crate::app::layout::ReadingMode;
use crate::app::layout::Viewport;
use crate::app::reading::Reading;
use crate::book::loader::DecodePool;
use crate::book::loader::PageEvent;
use crate::book::order::PageNames;
use crate::book::playback::Playback;
use crate::book::source;
use crate::book::source::PreparedBook;
use crate::book::source::Source;
use crate::book::thumbs::ThumbHandle;
use crate::book::thumbs::ThumbStore;
use crate::image::pixels::Format;
use crate::render::cache::Role;
use crate::render::cache::SlotTable;
use crate::render::frame::DrawQuad;
use crate::render::frame::PageRenderer;
use crate::render::window::Window;

#[derive(Debug, Clone, Copy)]
struct Wake;

struct BookStep {
    needs_redraw: bool,
    next_deadline: Option<Instant>,
}

fn reading_status_line<'text, Item>(
    reading: &'text Reading,
    book_name: Option<&'text str>,
    page_names: &'text PageNames,
    jump: Option<&'text JumpPrompt>,
    zoom_scale: f64,
    open_fault: Option<&'text str>,
    cache: &SlotTable<Item>,
) -> StatusLine<'text> {
    let page_count = reading.page_count();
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
    let entry = page_names.entry(named_page);
    let (page_dims, actual_format) = match status_page {
        Some((_, info)) => {
            let claimed_format = Format::from_name(entry);
            let actual_format = (claimed_format != Some(info.format))
                .then_some(info.format);
            (Some(info.dims), actual_format)
        }
        None => (None, None),
    };
    let fault = open_fault.or_else(|| page_fault.map(|(_, text)| text));
    let jump = jump.map(|prompt| JumpStatus {
        digits: prompt.digits(),
        target: prompt.target(page_count),
        max_digits: JumpPrompt::max_digits(page_count),
    });
    StatusLine {
        reading: Some(ReadingStatus {
            page_count,
            spread: on_screen,
            mode: reading.mode(),
            page_dims,
            actual_format,
            active_fit: reading.active_fit(),
            zoom_scale,
            jump,
        }),
        book: book_name,
        entry,
        show_loading: fault.is_none() && reading.show_loading(),
        fault,
    }
}

struct LoadedBook {
    book_name: Option<String>,
    source: Arc<Source>,
    reading: Reading,
    playback: Playback,
    jump: Option<JumpPrompt>,
    thumb_handle: Option<Arc<ThumbHandle>>,
}

impl LoadedBook {
    fn reconcile(
        &mut self,
        decoder: &DecodePool,
        pages: &mut PageRenderer,
        is_skimming: bool,
        now: Instant,
    ) -> BookStep {
        let mut needs_redraw = false;
        let mut updated_pages = Vec::new();
        pages
            .cache_mut()
            .retain(|page, role| self.reading.retains(page, role));
        for event in decoder.drain() {
            match event {
                PageEvent::Ready { page, image } => {
                    if !self.reading.retains(page, Role::Page) {
                        continue;
                    }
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
                            self.reading
                                .record_fault(page, fault.to_string());
                            needs_redraw = true;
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
            decoder.set_work(plan);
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
    ) -> (Vec<DrawQuad>, StatusLine<'text>) {
        let (zoom_scale, quads) =
            self.reading.resolve_frame(viewport, cache);
        let status = reading_status_line(
            &self.reading,
            self.book_name.as_deref(),
            self.source.names(),
            self.jump.as_ref(),
            zoom_scale,
            open_fault,
            cache,
        );
        (quads, status)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpeningLabel {
    book: Option<String>,
    entry: String,
}

impl OpeningLabel {
    fn from_path(path: &Path) -> Self {
        let normalized = source::normalize_path(path);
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

struct Session {
    // Drop order: workers stop (`book`, `decoder`) and thumb DB closes
    // before GL objects (`pages`) drop while `window`'s context is current.
    book: Option<Box<LoadedBook>>,
    decoder: DecodePool,
    thumb_store: Option<ThumbStore>,
    pages: PageRenderer,
    window: Window,
    opening_label: OpeningLabel,
    wake: Arc<dyn Fn() + Send + Sync>,
    open_fault: Option<String>,
    modifiers: ModifiersState,
    pointer: PointerState,
    skimming_turn_keys: HashSet<KeyCode>,
    needs_redraw: bool,
}

impl Session {
    fn open(
        event_loop: &ActiveEventLoop,
        path: &Path,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> anyhow::Result<Self> {
        let window = Window::new(event_loop)?;
        let pages = PageRenderer::new(window.gl())?;
        let decoder =
            DecodePool::new(pages.max_texture_edge(), Arc::clone(&wake))?;
        let thumb_store = ThumbStore::open();
        let mut session = Self {
            book: None,
            decoder,
            thumb_store,
            pages,
            window,
            opening_label: OpeningLabel::from_path(path),
            wake,
            open_fault: None,
            modifiers: ModifiersState::empty(),
            pointer: PointerState::default(),
            skimming_turn_keys: HashSet::new(),
            needs_redraw: true,
        };
        match PreparedBook::open(path) {
            Ok(prepared) => session.adopt_book(prepared),
            Err(fault) => {
                tracing::warn!(%fault, path = %path.display(), "book open failed");
                session.open_fault = Some(fault.to_string());
            }
        }
        Ok(session)
    }

    fn shutdown(mut self) {
        if let Some(mut book) = self.book.take() {
            book.playback.stop_and_join();
        }
        self.decoder.stop_and_join();
    }

    fn adopt_book(&mut self, prepared: PreparedBook) {
        let max_texture_edge = self.pages.max_texture_edge();
        let book_thumbs = self.thumb_store.as_ref().and_then(|store| {
            store.open_book(prepared.thumb_key()?, prepared.names().len())
        });
        let previous_view = self.book.take().map(|previous| {
            (previous.reading.mode(), previous.reading.fit_mode())
        });
        self.pages.clear();
        let default_mode = if prepared.is_archive() {
            ReadingMode::Manga
        } else {
            ReadingMode::Normal
        };
        let (mode, fit_mode) = previous_view
            .unwrap_or_else(|| (default_mode, FitMode::default()));
        let book_name = prepared
            .path()
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        let (reading, initial_plan) = Reading::open(
            prepared.names(),
            prepared.land_on(),
            mode,
            fit_mode,
        );
        let thumb_handle = book_thumbs.map(Arc::new);
        let source = self.decoder.open_book(
            prepared,
            thumb_handle.clone(),
            initial_plan,
        );
        tracing::debug!(
            path = %source.path().display(),
            count = reading.page_count().get(),
            "book adopted"
        );
        let playback = Playback::new(
            Arc::clone(&source),
            max_texture_edge,
            Arc::clone(&self.wake),
        );
        let loaded_book = LoadedBook {
            book_name,
            source,
            reading,
            playback,
            jump: None,
            thumb_handle,
        };
        self.open_fault = None;
        self.skimming_turn_keys.clear();
        self.set_dragging(false);
        self.book = Some(Box::new(loaded_book));
        self.needs_redraw = true;
    }

    fn is_fullscreen(&self) -> bool {
        self.window.winit().fullscreen().is_some()
    }

    fn is_jumping(&self) -> bool {
        self.book.as_deref().is_some_and(|book| book.jump.is_some())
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

    fn viewport(&self) -> Viewport {
        let size = self.window.winit().inner_size();
        if size.width == 0 || size.height == 0 {
            return Viewport::default();
        }
        chrome::page_viewport(
            (size.width, size.height),
            self.window.winit().scale_factor(),
            self.show_status_bar(),
        )
    }

    fn set_dragging(&mut self, dragging: bool) {
        use winit::window::CursorIcon;

        if self.pointer.dragging == dragging {
            return;
        }
        self.pointer.dragging = dragging;
        let icon = if dragging {
            CursorIcon::Move
        } else {
            CursorIcon::Default
        };
        self.window.winit().set_cursor(icon);
    }

    fn browsing_cursor(&self) -> Option<(f64, f64)> {
        if self.is_jumping() {
            return None;
        }
        let cursor = self.pointer.position?;
        let (width, height) = self.viewport().size();
        (width > 0
            && height > 0
            && cursor.0 >= 0.0
            && cursor.1 >= 0.0
            && cursor.0 < f64::from(width)
            && cursor.1 < f64::from(height))
        .then_some(cursor)
    }

    fn zoom_at(&mut self, factor: f64, cursor: (f64, f64)) {
        let viewport = self.viewport();
        let Some(book) = self.book.as_deref_mut() else {
            return;
        };
        if book.reading.zoom(
            factor,
            cursor,
            viewport,
            self.pages.cache(),
        ) {
            self.needs_redraw = true;
        }
    }

    fn reconcile(&mut self, event_loop: &ActiveEventLoop) {
        use winit::event_loop::ControlFlow;

        let now = Instant::now();
        let is_skimming = !self.skimming_turn_keys.is_empty();
        let deadline = self.book.as_mut().and_then(|loaded_book| {
            let step = loaded_book.reconcile(
                &self.decoder,
                &mut self.pages,
                is_skimming,
                now,
            );
            if step.needs_redraw {
                self.needs_redraw = true;
            }
            step.next_deadline
        });

        if self.needs_redraw {
            self.window.winit().request_redraw();
        }
        event_loop.set_control_flow(
            deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }

    fn draw_frame(&mut self) -> anyhow::Result<()> {
        const SLOW_FRAME_THRESHOLD: Duration = Duration::from_millis(50);

        self.needs_redraw = false;
        let show_status_bar = self.show_status_bar();
        let frame_started = Instant::now();
        let Self {
            book,
            opening_label,
            pages,
            window,
            open_fault,
            ..
        } = self;
        let Some(frame) = window.begin_frame() else {
            return Ok(());
        };
        let viewport = chrome::page_viewport(
            frame.size(),
            frame.scale_factor(),
            show_status_bar,
        );
        let (quads, status) = book.as_deref().map_or_else(
            || {
                (
                    Vec::new(),
                    opening_label.status_line(open_fault.as_deref()),
                )
            },
            |loaded_book| {
                loaded_book.resolve_frame(
                    viewport,
                    open_fault.as_deref(),
                    pages.cache(),
                )
            },
        );
        if !quads.is_empty() {
            pages.draw(frame.size(), viewport.size(), &quads);
        }
        frame.finish(|egui_context| {
            chrome::paint(egui_context, &status, show_status_bar);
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
                    && let Some(jump) = &mut book.jump
                {
                    let page_count = book.reading.page_count();
                    match jump.step(
                        key.text.as_deref(),
                        key.physical_key,
                        key.repeat,
                        self.modifiers,
                        page_count,
                    ) {
                        JumpOutcome::Ignored => {}
                        JumpOutcome::Edited => self.needs_redraw = true,
                        JumpOutcome::Canceled => {
                            book.jump = None;
                            self.needs_redraw = true;
                        }
                        JumpOutcome::Committed(target_page) => {
                            book.jump = None;
                            self.open_fault = None;
                            book.reading
                                .jump_to_page(target_page, Instant::now());
                            self.needs_redraw = true;
                        }
                    }
                    return;
                }
                if let Some(jump) = JumpPrompt::try_open(
                    key.text.as_deref(),
                    key.repeat,
                    self.modifiers,
                ) {
                    if let Some(book) = self.book.as_deref_mut() {
                        book.jump = Some(jump);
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
                if key.repeat {
                    if !matches!(action, Action::Turn(_)) {
                        return;
                    }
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
            Action::Quit => {
                event_loop.exit();
                return;
            }
            Action::Escape => {
                if self.is_fullscreen() {
                    self.window.winit().set_fullscreen(None);
                    self.needs_redraw = true;
                } else {
                    event_loop.exit();
                }
                return;
            }
            Action::ToggleFullscreen => {
                use winit::window::Fullscreen;

                let fullscreen_target = (!self.is_fullscreen())
                    .then_some(Fullscreen::Borderless(None));
                self.window.winit().set_fullscreen(fullscreen_target);
                self.needs_redraw = true;
                return;
            }
            Action::SwitchBook(direction) => {
                let Some(prepared) =
                    self.book.as_deref().and_then(|book| {
                        PreparedBook::open_sibling(
                            book.source.path(),
                            direction,
                            book.source.archive_resident_bytes(),
                        )
                    })
                else {
                    return;
                };
                tracing::debug!(path = %prepared.path().display(), "book switch");
                self.adopt_book(prepared);
                return;
            }
            Action::SelectFit(_)
            | Action::SelectMode(_)
            | Action::First
            | Action::Last
            | Action::Turn(_) => {}
        }
        let Some(book) = self.book.as_deref_mut() else {
            return;
        };
        if let Action::Turn(turn) = action {
            if self.open_fault.take().is_some() {
                self.needs_redraw = true;
            }
            let direction = turn.direction(book.reading.mode());
            if book.reading.turn(direction, is_repeat, Instant::now()) {
                self.needs_redraw = true;
            }
            return;
        }
        self.open_fault = None;
        self.needs_redraw = true;
        match action {
            Action::SelectFit(fit_mode) => {
                book.reading.select_fit(fit_mode);
            }
            Action::SelectMode(mode) => book.reading.select_mode(mode),
            Action::First => book.reading.jump_to_first(Instant::now()),
            Action::Last => book.reading.jump_to_last(Instant::now()),
            Action::Quit
            | Action::Escape
            | Action::ToggleFullscreen
            | Action::SwitchBook(_)
            | Action::Turn(_) => {}
        }
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "winit's unhandled WindowEvent variants need no work"
    )]
    fn on_window_event(
        &mut self,
        event: WindowEvent,
        event_loop: &ActiveEventLoop,
    ) -> anyhow::Result<()> {
        use winit::event::MouseButton;

        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                event_loop.exit();
            }
            WindowEvent::Resized(_)
            | WindowEvent::ScaleFactorChanged { .. } => {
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
                    let delta =
                        (current.0 - previous.0, current.1 - previous.1);
                    let viewport = self.viewport();
                    if let Some(book) = self.book.as_deref_mut()
                        && book.reading.pan(
                            delta,
                            viewport,
                            self.pages.cache(),
                        )
                    {
                        self.needs_redraw = true;
                    }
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
                use crate::app::input;

                if let Some(cursor) = self.browsing_cursor() {
                    let factor = input::wheel_zoom_factor(
                        delta,
                        self.window.winit().scale_factor(),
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
                self.draw_frame()?;
            }
            _ => {}
        }
        Ok(())
    }
}

pub struct App {
    initial_path: Option<PathBuf>,
    wake: Arc<dyn Fn() + Send + Sync>,
    session: Option<Session>,
    fatal_error: Option<anyhow::Error>,
}

impl App {
    pub fn run(path: &Path) -> anyhow::Result<()> {
        use winit::event_loop::EventLoop;

        let event_loop = EventLoop::<Wake>::with_user_event().build()?;
        let proxy = event_loop.create_proxy();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if proxy.send_event(Wake).is_err() {
                tracing::trace!("event loop closed");
            }
        });
        let mut app = Self {
            initial_path: Some(path.to_path_buf()),
            wake,
            session: None,
            fatal_error: None,
        };
        event_loop.run_app(&mut app)?;
        app.fatal_error.map_or(Ok(()), Err)
    }

    fn fail(
        &mut self,
        error: anyhow::Error,
        event_loop: &ActiveEventLoop,
    ) {
        self.fatal_error = Some(error);
        event_loop.exit();
    }
}

impl ApplicationHandler<Wake> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_some() {
            return;
        }
        let Some(path) = self.initial_path.take() else {
            return;
        };
        match Session::open(event_loop, &path, Arc::clone(&self.wake)) {
            Ok(session) => self.session = Some(session),
            Err(error) => self.fail(error, event_loop),
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: Wake) {
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(session) = self.session.as_mut() {
            session.reconcile(event_loop);
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(session) = self.session.take() {
            session.shutdown();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        let Some(session) = self.session.as_mut() else {
            if matches!(
                event,
                WindowEvent::CloseRequested | WindowEvent::Destroyed
            ) {
                event_loop.exit();
            }
            return;
        };
        if let Err(error) = session.on_window_event(event, event_loop) {
            self.fail(error, event_loop);
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;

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
        use crate::book::order::Direction;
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
        let (mut reading, _) =
            Reading::open(&names, None, ReadingMode::Manga, FitMode::Page);
        let mut cache = SlotTable::default();
        cache.insert(
            0,
            Role::Page,
            PageInfo {
                dims: (800, 600),
                format: Format::Jxl,
            },
            false,
            (),
        );
        let now = Instant::now();
        let _initial_step = reading.reconcile_view(&mut cache, false, now);
        assert!(reading.turn(Direction::Forward, false, now));
        let _wait_step = reading.reconcile_view(
            &mut cache,
            false,
            now + Duration::from_millis(200),
        );

        let slow_turn = reading_status_line(
            &reading,
            Some("vol_03.cbz"),
            &names,
            None,
            0.75,
            None,
            &cache,
        );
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
        let jump = JumpPrompt::from_digits("3");
        let faulted = reading_status_line(
            &reading,
            Some("vol_03.cbz"),
            &names,
            Some(&jump),
            0.75,
            None,
            &cache,
        );
        assert!(!faulted.show_loading);
        assert_eq!(faulted.fault, Some("bad page"));
        let fault_reading =
            faulted.reading.expect("loaded reading status");
        assert_eq!(fault_reading.page_dims, None);
        let fault_jump = fault_reading.jump.expect("jump status");
        assert_eq!(fault_jump.digits, "3");
        assert_eq!(fault_jump.target, Some(testkit::nz(3)));
        assert_eq!(fault_jump.max_digits, 3);
    }
}
