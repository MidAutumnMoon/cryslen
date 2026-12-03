//! Windowed application runner, CLI entry, event loop, and book switching.

use std::collections::BTreeSet;
use std::collections::HashSet;
use std::ffi::OsString;
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::TryRecvError;
use winit::application::ApplicationHandler;
use winit::event::ElementState;
use winit::event::KeyEvent;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::event_loop::EventLoopProxy;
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
use crate::book::playback::GifPlayer;
use crate::book::playback::GifTick;
use crate::book::source::ListedBook;
use crate::book::source::Source;
use crate::book::thumbs::ThumbHandle;
use crate::book::thumbs::ThumbStore;
use crate::image::pixels::ImageLimits;
use crate::image::resample;
use crate::render::cache::InsertOutcome;
use crate::render::cache::Slot;
use crate::render::cache::SlotTable;
use crate::render::textures::PageRenderer;
use crate::render::window::Window;

#[derive(Debug, Clone, Copy)]
enum Wake {
    Notify,
}

fn create_wake_notifier(
    proxy: &EventLoopProxy<Wake>,
) -> Arc<dyn Fn() + Send + Sync> {
    let proxy = proxy.clone();
    Arc::new(move || {
        if proxy.send_event(Wake::Notify).is_err() {
            tracing::trace!("event loop closed");
        }
    })
}

type OpenResult = eros::Result<(ListedBook, Option<ThumbHandle>)>;

struct PendingOpen {
    path: PathBuf,
    land_on: Option<String>,
    result_receiver: Receiver<OpenResult>,
}

struct PagePlayer {
    page: usize,
    player: GifPlayer,
}

struct BookStep {
    needs_redraw: bool,
    is_waiting: bool,
    next_deadline: Option<Instant>,
}

struct LoadedBook {
    source: Arc<Source>,
    thumb_handle: Option<Arc<ThumbHandle>>,
    reading: Reading,
    loader: DecodePool,
    players: [Option<PagePlayer>; 2],
    refused_playback: BTreeSet<usize>,
    jump_digits: Option<String>,
}

impl LoadedBook {
    fn open(
        path: PathBuf,
        land_on: Option<&str>,
        listed: ListedBook,
        book_thumbs: Option<ThumbHandle>,
        limits: ImageLimits,
        (mode, fit_mode): (ReadingMode, FitMode),
        wake: &Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        let is_archive = listed.is_archive();
        let names = listed.names().clone();
        let source = Arc::new(listed.start());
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
            limits,
            initial_plan,
            Arc::clone(wake),
        );
        tracing::debug!(
            path = %reading.path().display(),
            count = reading.page_count().get(),
            "book adopted"
        );
        Self {
            source,
            thumb_handle,
            reading,
            loader,
            players: [None, None],
            refused_playback: BTreeSet::new(),
            jump_digits: None,
        }
    }

    fn reconcile(
        &mut self,
        pages: &mut PageRenderer,
        viewport: Viewport,
        limits: ImageLimits,
        is_skimming: bool,
        wake: &Arc<dyn Fn() + Send + Sync>,
        now: Instant,
    ) -> BookStep {
        let mut needs_redraw = false;
        let mut updated_pages = Vec::new();
        for event in self.loader.drain() {
            match event {
                PageEvent::Ready { page, role, image } => {
                    const STALE_THUMB_THREADS: usize = 1;

                    updated_pages.push(page);
                    match pages.insert_image(page, role, &image) {
                        Ok(outcome) => {
                            if outcome == InsertOutcome::EvictedStaleThumb
                            {
                                tracing::debug!(
                                    page,
                                    ?role,
                                    "evicted stale cached thumb"
                                );
                                if let Some(thumb_handle) =
                                    &self.thumb_handle
                                {
                                    match resample::derive_thumb(
                                        &image,
                                        STALE_THUMB_THREADS,
                                    ) {
                                        Ok(encoded_thumb) => {
                                            thumb_handle.record_overwrite(
                                                page,
                                                encoded_thumb,
                                            );
                                        }
                                        Err(error) => {
                                            tracing::debug!(
                                                page,
                                                %error,
                                                "stale thumb derive failed"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Err(fault) => {
                            tracing::warn!(
                                page,
                                ?role,
                                %fault,
                                "texture upload refused"
                            );
                            if !pages.cache().has_settled_image(page) {
                                self.reading
                                    .record_fault(page, fault.to_string());
                            }
                        }
                    }
                }
                PageEvent::Failed { page, fault } => {
                    self.reading.record_fault(page, fault);
                    self.refused_playback.insert(page);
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
            viewport,
            limits,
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

        self.sync_playback(view_step.animated_pages, limits, wake);
        let (playback_deadline, playback_updated) =
            self.tick_playback(now, pages);
        let playback_dropped =
            pages.cache_mut().retain_playback(&|page| {
                self.players
                    .iter()
                    .flatten()
                    .any(|player| player.page == page)
            });
        if playback_updated || playback_dropped {
            needs_redraw = true;
        }
        let next_deadline = [playback_deadline, view_step.grace_deadline]
            .into_iter()
            .flatten()
            .min();
        BookStep {
            needs_redraw,
            is_waiting: view_step.is_waiting,
            next_deadline,
        }
    }

    fn sync_playback(
        &mut self,
        animated_pages: [Option<usize>; 2],
        limits: ImageLimits,
        wake: &Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut next_players: [Option<PagePlayer>; 2] = [None, None];
        for (seat_index, (animated_page, player_slot)) in animated_pages
            .into_iter()
            .zip(&mut next_players)
            .enumerate()
        {
            let Some(page) = animated_page else {
                continue;
            };
            if self.refused_playback.contains(&page) {
                continue;
            }
            if let Some(existing) =
                self.players.iter_mut().find_map(|entry| {
                    entry.take_if(|player| player.page == page)
                })
            {
                *player_slot = Some(existing);
                continue;
            }
            let Ok(bytes) = self.source.bytes(page) else {
                self.refused_playback.insert(page);
                continue;
            };
            tracing::debug!(
                page,
                seat = seat_index,
                "playback player start"
            );
            *player_slot = Some(PagePlayer {
                page,
                player: GifPlayer::start(bytes, limits, Arc::clone(wake)),
            });
        }
        self.players = next_players;
    }

    fn tick_playback(
        &mut self,
        now: Instant,
        pages: &mut PageRenderer,
    ) -> (Option<Instant>, bool) {
        let mut next_deadline: Option<Instant> = None;
        let mut updated = false;
        for player_slot in &mut self.players {
            let Some(page_player) = player_slot else {
                continue;
            };
            let page = page_player.page;
            match page_player.player.tick(now) {
                GifTick::Show { image, next_due } => {
                    if let Err(error) = pages.update_playback(page, &image)
                    {
                        tracing::warn!(
                            page,
                            %error,
                            "playback frame upload failed"
                        );
                        self.refused_playback.insert(page);
                        *player_slot = None;
                        continue;
                    }
                    updated = true;
                    next_deadline =
                        Some(min_deadline(next_deadline, next_due));
                }
                GifTick::Wait(next_due) => {
                    next_deadline =
                        Some(min_deadline(next_deadline, next_due));
                }
                GifTick::Idle => {}
                GifTick::Failed => {
                    tracing::warn!(page, "playback failed");
                    self.refused_playback.insert(page);
                    *player_slot = None;
                }
            }
        }
        (next_deadline, updated)
    }

    fn stop(mut self) {
        self.players = [None, None];
        self.loader.stop();
        self.source.cancel();
    }

    fn stop_and_join(mut self) {
        self.players = [None, None];
        self.source.cancel();
        self.loader.stop_and_join();
    }
}

const WAIT_INDICATOR_GRACE: Duration = Duration::from_millis(150);

#[derive(Clone, Copy, Default)]
enum WaitIndicator {
    #[default]
    Hidden,
    Grace(Instant),
    Shown,
}

impl WaitIndicator {
    const fn is_shown(self) -> bool {
        matches!(self, Self::Shown)
    }

    /// `true` when the shown state flipped.
    fn tick(&mut self, now: Instant, waiting: bool) -> bool {
        let was_shown = self.is_shown();
        *self = if waiting {
            match *self {
                Self::Hidden => Self::Grace(now + WAIT_INDICATOR_GRACE),
                Self::Grace(deadline) if now >= deadline => Self::Shown,
                state @ (Self::Grace(_) | Self::Shown) => state,
            }
        } else {
            Self::Hidden
        };
        self.is_shown() != was_shown
    }

    const fn next_deadline(&self) -> Option<Instant> {
        match self {
            Self::Grace(deadline) => Some(*deadline),
            Self::Hidden | Self::Shown => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpeningLabel {
    book: Option<String>,
    entry: String,
}

impl OpeningLabel {
    fn from_target(path: &Path, land_on: Option<&str>) -> Self {
        let book_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        if let Some(entry) = land_on {
            return Self {
                book: book_name,
                entry: entry.to_owned(),
            };
        }
        let parent_dir = path
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned());
        let entry =
            book_name.unwrap_or_else(|| path.display().to_string());
        Self {
            book: parent_dir,
            entry,
        }
    }
}

enum ActiveBook {
    Unloaded {
        mode: ReadingMode,
        fit_mode: FitMode,
    },
    Loaded(Box<LoadedBook>),
}

impl ActiveBook {
    fn mode(&self) -> ReadingMode {
        match self {
            Self::Unloaded { mode, .. } => *mode,
            Self::Loaded(book) => book.reading.mode(),
        }
    }

    fn fit_mode(&self) -> FitMode {
        match self {
            Self::Unloaded { fit_mode, .. } => *fit_mode,
            Self::Loaded(book) => book.reading.fit_mode(),
        }
    }

    fn select_mode(&mut self, next: ReadingMode) {
        match self {
            Self::Unloaded { mode, .. } => *mode = next,
            Self::Loaded(book) => {
                book.reading.select_mode(next);
            }
        }
    }

    fn select_fit(&mut self, next: FitMode) {
        match self {
            Self::Unloaded { fit_mode, .. } => *fit_mode = next,
            Self::Loaded(book) => book.reading.select_fit(next),
        }
    }

    fn reading(&self) -> Option<&Reading> {
        match self {
            Self::Unloaded { .. } => None,
            Self::Loaded(book) => Some(&book.reading),
        }
    }

    fn reading_mut(&mut self) -> Option<&mut Reading> {
        match self {
            Self::Unloaded { .. } => None,
            Self::Loaded(book) => Some(&mut book.reading),
        }
    }

    fn take_loaded(&mut self) -> Option<LoadedBook> {
        use std::mem;

        let previous = mem::replace(
            self,
            Self::Unloaded {
                mode: self.mode(),
                fit_mode: self.fit_mode(),
            },
        );
        match previous {
            Self::Unloaded { .. } => None,
            Self::Loaded(loaded) => Some(*loaded),
        }
    }
}

struct App {
    initial_open: Option<(PathBuf, Option<String>)>,
    opening_label: OpeningLabel,
    wake: Arc<dyn Fn() + Send + Sync>,
    window: Option<Window>,
    thumb_store: Option<ThumbStore>,
    book: ActiveBook,
    pending_open: Option<PendingOpen>,
    open_fault: Option<String>,
    viewport: Viewport,
    wait_indicator: WaitIndicator,
    modifiers: ModifiersState,
    pointer: PointerState,
    skimming_turn_keys: HashSet<KeyCode>,
    needs_redraw: bool,
    fatal_error: Option<eros::ErrorUnion>,
}

impl App {
    fn new(
        open_path: &Path,
        land_on: Option<&str>,
        proxy: &EventLoopProxy<Wake>,
    ) -> Self {
        Self {
            initial_open: Some((
                open_path.to_path_buf(),
                land_on.map(str::to_owned),
            )),
            opening_label: OpeningLabel::from_target(open_path, land_on),
            wake: create_wake_notifier(proxy),
            window: None,
            thumb_store: None,
            book: ActiveBook::Unloaded {
                mode: ReadingMode::default(),
                fit_mode: FitMode::default(),
            },
            pending_open: None,
            open_fault: None,
            viewport: Viewport::default(),
            wait_indicator: WaitIndicator::default(),
            modifiers: ModifiersState::empty(),
            pointer: PointerState::default(),
            skimming_turn_keys: HashSet::new(),
            needs_redraw: false,
            fatal_error: None,
        }
    }

    fn take_fatal_error(&mut self) -> Option<eros::ErrorUnion> {
        self.fatal_error.take()
    }

    fn fail(
        &mut self,
        error: eros::ErrorUnion,
        event_loop: &ActiveEventLoop,
    ) {
        self.fatal_error = Some(error);
        event_loop.exit();
    }

    fn start_open(&mut self, path: &Path, land_on: Option<&str>) {
        self.open_fault = None;
        let path_owned = path.to_path_buf();
        let path_for_thread = path_owned.clone();
        let thumb_store = self.thumb_store.clone();
        let wake = Arc::clone(&self.wake);
        let reclaimable_bytes = match &self.book {
            ActiveBook::Unloaded { .. } => 0,
            ActiveBook::Loaded(book) => {
                book.source.archive_resident_bytes()
            }
        };
        let (result_sender, result_receiver) =
            crossbeam_channel::bounded(1);
        let spawned = thread::Builder::new()
            .name(String::from("cy-open"))
            .spawn(move || {
                let result = Source::open_listed(
                    &path_for_thread,
                    reclaimable_bytes,
                )
                .map(|listed| {
                    let book_thumbs = thumb_store.and_then(|store| {
                        store.open_book(
                            &path_for_thread,
                            listed.is_archive(),
                            listed.names(),
                        )
                    });
                    (listed, book_thumbs)
                });
                if result_sender.send(result).is_err() {
                    tracing::debug!("book opener receiver dropped");
                }
                wake();
            });
        if let Err(error) = spawned {
            self.open_fault =
                Some(format!("could not spawn book opener: {error}"));
            self.needs_redraw = true;
            return;
        }
        self.pending_open = Some(PendingOpen {
            path: path_owned,
            land_on: land_on.map(str::to_owned),
            result_receiver,
        });
    }

    fn poll_open(&mut self) {
        let Some(pending) = &self.pending_open else {
            return;
        };
        let result = match pending.result_receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                Err(eros::error!("book opener terminated unexpectedly"))
            }
        };
        let Some(opened) = self.pending_open.take() else {
            return;
        };
        let Some(limits) = self.window.as_ref().map(Window::limits) else {
            return;
        };
        match result {
            Ok((listed, book_thumbs)) => {
                self.adopt_book(
                    opened.path,
                    opened.land_on.as_deref(),
                    listed,
                    book_thumbs,
                    limits,
                );
            }
            Err(fault) => {
                tracing::warn!(%fault, "book open failed");
                self.open_fault = Some(fault.to_string());
                self.needs_redraw = true;
            }
        }
    }

    fn adopt_book(
        &mut self,
        path: PathBuf,
        land_on: Option<&str>,
        listed: ListedBook,
        book_thumbs: Option<ThumbHandle>,
        limits: ImageLimits,
    ) {
        let mode = self.book.mode();
        let fit_mode = self.book.fit_mode();
        if let Some(previous) = self.book.take_loaded() {
            previous.stop();
        }
        if let Some(window) = &mut self.window {
            window.pages_mut().cache_mut().clear();
        }

        let loaded = LoadedBook::open(
            path,
            land_on,
            listed,
            book_thumbs,
            limits,
            (mode, fit_mode),
            &self.wake,
        );
        self.open_fault = None;
        self.skimming_turn_keys.clear();
        self.set_dragging(false);
        self.book = ActiveBook::Loaded(Box::new(loaded));
        self.needs_redraw = true;
    }

    fn is_fullscreen(&self) -> bool {
        self.window
            .as_ref()
            .is_some_and(|window| window.winit().fullscreen().is_some())
    }

    fn is_jumping(&self) -> bool {
        matches!(
            &self.book,
            ActiveBook::Loaded(book) if book.jump_digits.is_some()
        )
    }

    fn show_status_bar(&self) -> bool {
        !self.is_fullscreen()
            || self.open_fault.is_some()
            || self
                .book
                .reading()
                .and_then(Reading::on_screen_fault)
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
        let Some(reading) = self.book.reading_mut() else {
            return;
        };
        if reading.zoom(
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
        let Some(reading) = self.book.reading_mut() else {
            return;
        };
        if reading.pan(delta, self.viewport, window.pages().cache()) {
            self.needs_redraw = true;
        }
    }

    fn reconcile(&mut self, event_loop: &ActiveEventLoop) {
        use winit::event_loop::ControlFlow;

        if self.window.is_none() {
            return;
        }
        self.poll_open();
        self.sync_viewport();
        let now = Instant::now();
        let Self {
            book,
            window,
            viewport,
            wait_indicator,
            skimming_turn_keys,
            needs_redraw,
            open_fault,
            pending_open,
            wake,
            ..
        } = self;
        let Some(window) = window.as_mut() else {
            return;
        };
        let limits = window.limits();
        let is_skimming = !skimming_turn_keys.is_empty();

        let (waiting, reconcile_deadline) = match book {
            ActiveBook::Unloaded { .. } => {
                (pending_open.is_some() && open_fault.is_none(), None)
            }
            ActiveBook::Loaded(loaded_book) => {
                let step = loaded_book.reconcile(
                    window.pages_mut(),
                    *viewport,
                    limits,
                    is_skimming,
                    wake,
                    now,
                );
                if step.needs_redraw {
                    *needs_redraw = true;
                }
                (step.is_waiting, step.next_deadline)
            }
        };

        let wait_changed = wait_indicator.tick(now, waiting);
        if wait_changed {
            *needs_redraw = true;
        }
        let deadline =
            [reconcile_deadline, wait_indicator.next_deadline()]
                .into_iter()
                .flatten()
                .min();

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
            wait_indicator,
            open_fault,
            ..
        } = self;
        let Some(window) = window.as_mut() else {
            return Ok(());
        };
        let cache = window.pages().cache();
        let (zoom_scale, quads) = match book {
            ActiveBook::Unloaded { .. } => (1.0, Vec::new()),
            ActiveBook::Loaded(loaded_book) => {
                loaded_book.reading.resolve_frame(*viewport, cache)
            }
        };
        let status = build_status_line(
            book,
            opening_label,
            zoom_scale,
            wait_indicator.is_shown(),
            open_fault.as_deref(),
            cache,
        );
        window.present(viewport.size(), &quads, |egui_ctx| {
            chrome::paint(egui_ctx, &status, show_status_bar);
        })?;
        let elapsed = frame_started.elapsed();
        if elapsed >= SLOW_FRAME_THRESHOLD {
            tracing::info!(
                total = ?elapsed,
                shown = ?self.book.reading().and_then(Reading::shown),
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
                if let ActiveBook::Loaded(loaded_book) = &mut self.book
                    && let Some(digits) = &mut loaded_book.jump_digits
                {
                    let page_count = loaded_book.reading.page_count();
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
                            loaded_book.jump_digits = None;
                            self.needs_redraw = true;
                        }
                        JumpOutcome::Committed(target_page) => {
                            loaded_book.jump_digits = None;
                            self.open_fault = None;
                            loaded_book
                                .reading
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
                    if let ActiveBook::Loaded(loaded_book) = &mut self.book
                    {
                        loaded_book.jump_digits = Some(String::new());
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
                self.book.select_fit(fit_mode);
                self.needs_redraw = true;
            }
            Action::SelectMode(mode) => {
                self.open_fault = None;
                self.book.select_mode(mode);
                self.needs_redraw = true;
            }
            Action::First => {
                self.open_fault = None;
                if let Some(reading) = self.book.reading_mut() {
                    reading.jump_to_first(Instant::now());
                }
                self.needs_redraw = true;
            }
            Action::Last => {
                self.open_fault = None;
                if let Some(reading) = self.book.reading_mut() {
                    reading.jump_to_last(Instant::now());
                }
                self.needs_redraw = true;
            }
            Action::SwitchBook(direction) => {
                if self.pending_open.is_some() {
                    return;
                }
                let Some(path) = self
                    .book
                    .reading()
                    .and_then(|reading| reading.sibling(direction))
                else {
                    return;
                };
                tracing::debug!(path = %path.display(), "book switch");
                self.start_open(&path, None);
            }
            Action::Turn(turn) => {
                self.open_fault = None;
                let direction = turn.direction(self.book.mode());
                let Some(reading) = self.book.reading_mut() else {
                    return;
                };
                if reading.turn(direction, is_repeat, Instant::now()) {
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
            self.start_open(&path, land_on.as_deref());
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: Wake) {
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.reconcile(event_loop);
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.pending_open = None;
        if let Some(loaded_book) = self.book.take_loaded() {
            loaded_book.stop_and_join();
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
                    if self.book.reading().is_some()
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

fn build_status_line<'book, Item>(
    book: &'book ActiveBook,
    opening: &'book OpeningLabel,
    zoom_scale: f64,
    wait_shown: bool,
    open_fault: Option<&'book str>,
    cache: &SlotTable<Item>,
) -> StatusLine<'book>
where
    Item: Slot,
{
    use crate::image::decode::codec;

    let ActiveBook::Loaded(loaded_book) = book else {
        return StatusLine {
            reading: None,
            mode: book.mode(),
            book: opening.book.as_deref(),
            entry: &opening.entry,
            show_loading: open_fault.is_none() && wait_shown,
            fault: open_fault,
        };
    };
    let reading = &loaded_book.reading;
    let on_screen = reading.on_screen();
    let page_fault = reading.on_screen_fault();
    let status_page = if page_fault.is_some() {
        None
    } else {
        on_screen.pages().find_map(|page| {
            cache
                .has_any(page)
                .then(|| cache.page_info(page).map(|info| (page, info)))
                .flatten()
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
            page_dims,
            actual_format,
            active_fit: reading.active_fit(),
            zoom_scale,
            jump_digits: loaded_book.jump_digits.as_deref(),
        }),
        mode: reading.mode(),
        book: reading.book_name(),
        entry,
        show_loading: fault.is_none()
            && reading.is_waiting()
            && wait_shown,
        fault,
    }
}

fn min_deadline(current: Option<Instant>, candidate: Instant) -> Instant {
    current.map_or(candidate, |deadline| deadline.min(candidate))
}

#[expect(
    clippy::use_debug,
    reason = "the fatal exit prints the full error report"
)]
pub fn main(args: &[OsString]) -> ExitCode {
    const USAGE_EXIT_CODE: u8 = 2;

    let Some(argument) = args.get(1) else {
        eprintln!("usage: cy <dir | archive | image-file>");
        return ExitCode::from(USAGE_EXIT_CODE);
    };
    let (open_path, land_on) =
        match resolve_source_target(Path::new(argument)) {
            Ok(target) => target,
            Err(error) => {
                eprintln!("cy: {error}");
                return ExitCode::FAILURE;
            }
        };

    match run(&open_path, land_on.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // `RUST_BACKTRACE` arms the backtrace in the Debug report.
            eprintln!("cy: {error:?}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_source_target(
    path: &Path,
) -> eros::Result<(PathBuf, Option<String>)> {
    use crate::image::decode::codec;

    let normalized_path = catalog::normalize_path(path);
    let Some(name) = normalized_path.file_name() else {
        return Ok((normalized_path, None));
    };
    if !normalized_path.is_file() || catalog::is_archive(&normalized_path)
    {
        return Ok((normalized_path, None));
    }
    let name = name.to_string_lossy().into_owned();
    if codec::format_from_name(&name).is_none() {
        eros::bail!("unsupported source: {}", normalized_path.display());
    }
    let parent_directory = normalized_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    Ok((parent_directory.to_path_buf(), Some(name)))
}

fn run(open_path: &Path, land_on: Option<&str>) -> eros::Result<()> {
    use winit::event_loop::EventLoop;

    let event_loop = EventLoop::<Wake>::with_user_event().build()?;
    let mut app = App::new(open_path, land_on, &event_loop.create_proxy());
    event_loop.run_app(&mut app)?;
    if let Some(error) = app.take_fatal_error() {
        return Err(error);
    }
    Ok(())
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
                PathBuf::from("."),
                (env::current_dir().expect("current dir"), None),
            ),
        ];
        for (path, expected) in cases {
            assert_eq!(
                resolve_source_target(&path).ok(),
                Some(expected),
                "{}",
                path.display()
            );
        }
        let unsupported =
            resolve_source_target(&dir.path().join("notes.txt"))
                .expect_err("non-image file must refuse");
        assert!(unsupported.to_string().contains("unsupported source"));
    }

    #[test]
    fn wait_indicator_lifecycle() {
        let start = Instant::now();
        let mut indicator = WaitIndicator::default();

        assert!(!indicator.tick(start, true));
        assert_eq!(
            indicator.next_deadline(),
            Some(start + WAIT_INDICATOR_GRACE)
        );
        assert!(!indicator.is_shown());
        assert!(indicator.tick(start + WAIT_INDICATOR_GRACE, true));
        assert_eq!(indicator.next_deadline(), None);
        assert!(indicator.is_shown());
        assert!(indicator.tick(start + WAIT_INDICATOR_GRACE * 2, false));
        assert_eq!(indicator.next_deadline(), None);
        assert!(!indicator.is_shown());
    }

    #[test]
    fn opening_label_handles_archive_and_image_targets() {
        assert_eq!(
            OpeningLabel::from_target(Path::new("/shelf/vol.cbz"), None),
            OpeningLabel {
                book: Some(String::from("shelf")),
                entry: String::from("vol.cbz"),
            }
        );
        assert_eq!(
            OpeningLabel::from_target(
                Path::new("/shelf/vol"),
                Some("002.png")
            ),
            OpeningLabel {
                book: Some(String::from("vol")),
                entry: String::from("002.png"),
            }
        );
    }

    #[test]
    fn status_line_covers_unloaded_waiting_format_and_faults() {
        use std::fs;
        use std::num::NonZeroUsize;

        use crate::app::layout::Spread;
        use crate::book::catalog::Direction;
        use crate::image::pixels::Format;
        use crate::image::pixels::ImageLimits;
        use crate::image::pixels::PageInfo;
        use crate::render::cache::Role;
        use crate::render::cache::Slot;
        use crate::testkit;

        #[derive(Clone, Copy)]
        struct TestSlot(PageInfo);

        impl Slot for TestSlot {
            fn dims(&self) -> (u32, u32) {
                self.0.dims
            }

            fn page_info(&self) -> PageInfo {
                self.0
            }

            fn bytes(&self) -> usize {
                1024
            }
        }

        let opening =
            OpeningLabel::from_target(Path::new("/shelf/vol.cbz"), None);
        let unloaded = ActiveBook::Unloaded {
            mode: ReadingMode::Manga,
            fit_mode: FitMode::Page,
        };
        let empty_cache = SlotTable::<TestSlot>::default();

        let waiting_open = build_status_line(
            &unloaded,
            &opening,
            1.0,
            true,
            None,
            &empty_cache,
        );
        assert!(waiting_open.reading.is_none());
        assert_eq!(waiting_open.book, Some("shelf"));
        assert_eq!(waiting_open.entry, "vol.cbz");
        assert!(waiting_open.show_loading);
        assert_eq!(waiting_open.fault, None);

        let failed_open = build_status_line(
            &unloaded,
            &opening,
            1.0,
            true,
            Some("cannot open"),
            &empty_cache,
        );
        assert!(!failed_open.show_loading);
        assert_eq!(failed_open.fault, Some("cannot open"));

        let temp = tempfile::TempDir::new().expect("temp dir");
        let archive_path = temp.path().join("vol_03.cbz");
        let png = testkit::tiny_png(1, 1, [0, 0, 0, 255]);
        {
            use std::io::Write as _;

            use zip::ZipWriter;
            use zip::write::SimpleFileOptions;

            let file =
                fs::File::create(&archive_path).expect("zip creates");
            let mut zip = ZipWriter::new(file);
            for index in 0..6 {
                zip.start_file(
                    format!("ch1/{index:03}.png"),
                    SimpleFileOptions::default(),
                )
                .expect("entry starts");
                zip.write_all(&png).expect("entry writes");
            }
            zip.finish().expect("zip finishes");
        }
        let listed = Source::open_listed(&archive_path, 0)
            .expect("open test archive");
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
        let limits = ImageLimits::new((1920, 1080), 4096);
        let mut book = ActiveBook::Loaded(Box::new(LoadedBook::open(
            archive_path,
            None,
            listed,
            None,
            limits,
            (ReadingMode::Manga, FitMode::Page),
            &wake,
        )));

        let mut cache = SlotTable::default();
        cache.insert(
            0,
            Role::Fit,
            TestSlot(PageInfo {
                dims: (800, 600),
                format: Format::Jxl,
                animated: false,
            }),
        );
        if let Some(reading) = book.reading_mut() {
            let now = Instant::now();
            let _step = reading.reconcile_view(
                &mut cache,
                Viewport::above_bottom_bar((1000, 800), 800.0),
                limits,
                false,
                false,
                now,
            );
            assert!(reading.turn(Direction::Forward, false, now));
        }

        let slow_turn =
            build_status_line(&book, &opening, 0.75, true, None, &cache);
        let slow_reading =
            slow_turn.reading.expect("loaded reading status");
        assert_eq!(
            slow_reading.page_count,
            NonZeroUsize::new(6).expect("non-zero")
        );
        assert_eq!(slow_reading.spread, Spread::single(0));
        assert_eq!(slow_reading.page_dims, Some((800, 600)));
        assert_eq!(slow_reading.actual_format, Some(Format::Jxl));
        assert!(slow_turn.show_loading);
        assert_eq!(slow_turn.book, Some("vol_03.cbz"));
        assert_eq!(slow_turn.entry, "ch1/000.png");

        if let ActiveBook::Loaded(loaded) = &mut book {
            loaded.jump_digits = Some(String::from("3"));
            loaded.reading.jump_to_first(Instant::now());
            loaded.reading.record_fault(0, String::from("bad page"));
        }
        let faulted =
            build_status_line(&book, &opening, 0.75, true, None, &cache);
        assert!(!faulted.show_loading);
        assert_eq!(faulted.fault, Some("bad page"));
        let fault_reading =
            faulted.reading.expect("loaded reading status");
        assert_eq!(fault_reading.page_dims, None);
        assert_eq!(fault_reading.jump_digits, Some("3"));

        if let Some(loaded) = book.take_loaded() {
            loaded.stop_and_join();
        }
    }
}
