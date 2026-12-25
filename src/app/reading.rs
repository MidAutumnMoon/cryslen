//! Current book reading state, spread/fit tracking, VRAM retention, and load planning.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;

use crate::app::layout;
use crate::app::layout::Fit;
use crate::app::layout::FitMode;
use crate::app::layout::ReadingMode;
use crate::app::layout::Spread;
use crate::app::layout::Spreads;
use crate::app::layout::Viewport;
use crate::book::catalog::Direction;
use crate::book::catalog::PageNames;
use crate::book::loader::WorkPlan;
use crate::render::cache::Role;
use crate::render::cache::Slot;
use crate::render::cache::SlotTable;
use crate::render::textures::DrawQuad;

const THUMB_FALLBACK_GRACE: Duration = Duration::from_millis(50);
const WAIT_INDICATOR_GRACE: Duration = Duration::from_millis(150);
const HOLD_LOG_THRESHOLD: Duration = Duration::from_millis(250);
const LOOKAHEAD_FORWARD_PAGES: usize = 8;
const LOOKAHEAD_BACKWARD_PAGES: usize = 4;
const PAGE_RETAIN_PAGES: usize = LOOKAHEAD_FORWARD_PAGES;
const THUMB_RETAIN_PAGES: usize = 64;

const _: () = {
    assert!(
        PAGE_RETAIN_PAGES >= LOOKAHEAD_FORWARD_PAGES,
        "PAGE_RETAIN_PAGES must cover forward lookahead"
    );
    assert!(
        PAGE_RETAIN_PAGES >= LOOKAHEAD_BACKWARD_PAGES,
        "PAGE_RETAIN_PAGES must cover backward lookahead"
    );
};

pub struct ViewStep {
    pub next_plan: Option<WorkPlan>,
    pub playback_pages: [Option<usize>; 2],
    pub needs_redraw: bool,
    pub next_deadline: Option<Instant>,
}

struct WaitState {
    since: Instant,
    loading_shown: bool,
    hold_logged: bool,
}

impl WaitState {
    const fn start(now: Instant) -> Self {
        Self {
            since: now,
            loading_shown: false,
            hold_logged: false,
        }
    }
}

pub struct Reading {
    path: PathBuf,
    is_archive: bool,
    book_name: Option<String>,
    page_names: PageNames,
    mode: ReadingMode,
    spreads: Spreads,
    target_page: usize,
    direction: Direction,
    fit: Fit,
    shown: Option<Spread>,
    /// Sticky page faults so later uploads cannot hide a decode/upload failure.
    faults: BTreeMap<usize, String>,
    wait: Option<WaitState>,
    last_work_plan: WorkPlan,
}

impl Reading {
    #[must_use]
    pub fn open(
        path: PathBuf,
        is_archive: bool,
        page_names: PageNames,
        land_on: Option<&str>,
        mode: ReadingMode,
        fit_mode: FitMode,
        has_thumbs: bool,
    ) -> (Self, WorkPlan) {
        let book_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        let target_page =
            land_on.map_or(0, |name| page_names.landing(name));
        let spreads = Spreads::from_names(&page_names);
        let target_spread = spreads.for_page(target_page, mode);
        let work = initial_work_plan(target_spread, mode, has_thumbs);
        let reading = Self {
            path,
            is_archive,
            book_name,
            page_names,
            mode,
            spreads,
            target_page: target_spread.first,
            direction: Direction::Forward,
            fit: Fit::new(fit_mode),
            shown: None,
            faults: BTreeMap::new(),
            wait: Some(WaitState::start(Instant::now())),
            last_work_plan: work.clone(),
        };
        (reading, work)
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn mode(&self) -> ReadingMode {
        self.mode
    }

    #[must_use]
    pub const fn fit_mode(&self) -> FitMode {
        self.fit.mode()
    }

    #[must_use]
    pub const fn active_fit(&self) -> Option<FitMode> {
        self.fit.active_mode()
    }

    pub fn show_loading(&self) -> bool {
        self.wait.as_ref().is_some_and(|wait| wait.loading_shown)
    }

    #[must_use]
    pub fn book_name(&self) -> Option<&str> {
        self.book_name.as_deref()
    }

    #[must_use]
    pub fn page_entry(&self, page: usize) -> &str {
        self.page_names.entry(page)
    }

    #[must_use]
    pub fn on_screen_fault(&self) -> Option<(usize, &str)> {
        self.on_screen().pages().find_map(|page| {
            self.faults.get(&page).map(|fault| (page, fault.as_str()))
        })
    }

    pub fn resolve_frame<Item>(
        &self,
        viewport: Viewport,
        cache: &SlotTable<Item>,
    ) -> (f64, Vec<DrawQuad>)
    where
        Item: Slot,
    {
        let spread_layout = layout::layout(self.seat_dims(cache));
        let placement = self.fit.resolve(spread_layout.total(), viewport);
        let quads = self.shown.map_or_else(Vec::new, |spread| {
            spread_layout.draw_quads(spread.seats(self.mode), &placement)
        });
        (placement.scale, quads)
    }

    pub fn zoom<Item>(
        &mut self,
        zoom_factor: f64,
        cursor: (f64, f64),
        viewport: Viewport,
        cache: &SlotTable<Item>,
    ) -> bool
    where
        Item: Slot,
    {
        if (zoom_factor - 1.0).abs() <= f64::EPSILON {
            return false;
        }
        self.adjust_fit(viewport, cache, |fit, spread_size, viewport| {
            fit.zoom(zoom_factor, cursor, spread_size, viewport);
        })
    }

    pub fn pan<Item>(
        &mut self,
        delta: (f64, f64),
        viewport: Viewport,
        cache: &SlotTable<Item>,
    ) -> bool
    where
        Item: Slot,
    {
        if delta == (0.0, 0.0) {
            return false;
        }
        self.adjust_fit(viewport, cache, |fit, spread_size, viewport| {
            fit.pan(delta, spread_size, viewport);
        })
    }

    fn adjust_fit<Item>(
        &mut self,
        viewport: Viewport,
        cache: &SlotTable<Item>,
        update: impl FnOnce(&mut Fit, (f64, f64), Viewport),
    ) -> bool
    where
        Item: Slot,
    {
        let (width, height) = viewport.size();
        if width == 0 || height == 0 {
            return false;
        }
        let spread_size = layout::layout(self.seat_dims(cache)).total();
        if spread_size.0 <= 0.0 || spread_size.1 <= 0.0 {
            return false;
        }
        update(&mut self.fit, spread_size, viewport);
        true
    }

    #[must_use]
    pub fn page_count(&self) -> NonZeroUsize {
        self.page_names.count()
    }

    #[must_use]
    pub const fn shown(&self) -> Option<Spread> {
        self.shown
    }

    #[must_use]
    pub fn target_spread(&self) -> Spread {
        self.spreads.for_page(self.target_page, self.mode)
    }

    #[must_use]
    pub fn on_screen(&self) -> Spread {
        self.shown.unwrap_or_else(|| self.target_spread())
    }

    #[cfg(test)]
    fn is_waiting(&self) -> bool {
        self.shown != Some(self.target_spread())
    }

    fn is_faulted(&self, page: usize) -> bool {
        self.faults.contains_key(&page)
    }

    pub fn record_fault(&mut self, page: usize, fault: String) {
        self.faults.insert(page, fault);
    }

    #[must_use]
    pub fn sibling(&self, direction: Direction) -> Option<PathBuf> {
        use crate::book::catalog;

        catalog::sibling(&self.path, self.is_archive, direction)
    }

    pub fn turn(
        &mut self,
        direction: Direction,
        is_repeat: bool,
        now: Instant,
    ) -> bool {
        let current = self.target_spread();
        let next =
            self.spreads.advance(current.first, direction, self.mode);
        if is_repeat {
            let Some(shown) = self.shown else {
                return false;
            };
            // Pace held key repeats so target stays within one spread of screen.
            let shown_spread =
                self.spreads.for_page(shown.first, self.mode);
            if current != shown_spread && next != shown_spread {
                return false;
            }
        }
        self.move_target(next.first, direction, now);
        true
    }

    pub fn jump_to_first(&mut self, now: Instant) {
        self.move_target(0, Direction::Forward, now);
    }

    pub fn jump_to_last(&mut self, now: Instant) {
        self.move_target(
            self.spreads.last(self.mode).first,
            Direction::Backward,
            now,
        );
    }

    pub fn jump_to_page(
        &mut self,
        page_number: NonZeroUsize,
        now: Instant,
    ) {
        let target_page = self
            .spreads
            .for_page(page_number.get() - 1, self.mode)
            .first;
        let current_page = self.target_spread().first;
        if target_page == current_page {
            return;
        }
        let direction = if target_page > current_page {
            Direction::Forward
        } else {
            Direction::Backward
        };
        self.move_target(target_page, direction, now);
    }

    fn move_target(
        &mut self,
        page: usize,
        direction: Direction,
        now: Instant,
    ) {
        self.target_page = page;
        self.direction = direction;
        tracing::debug!(index = self.target_page, ?direction, "turn");
        if self.shown != Some(self.target_spread()) {
            self.wait = Some(WaitState::start(now));
        }
    }

    pub fn select_fit(&mut self, fit_mode: FitMode) {
        self.fit.select(fit_mode);
    }

    pub fn select_mode(&mut self, next: ReadingMode) {
        if self.mode == next {
            return;
        }
        let pairing_changed = self.mode.pairs() != next.pairs();
        self.mode = next;
        if pairing_changed {
            self.target_page =
                self.spreads.for_page(self.target_page, next).first;
            self.fit.clear_manual();
        }
        self.direction = Direction::Forward;
    }

    #[must_use]
    pub fn thumbs_to_hydrate<Item>(
        &self,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> Vec<usize>
    where
        Item: Slot,
    {
        let target_spread = self.target_spread();
        let next_spread = is_skimming
            .then(|| {
                self.spreads.step(
                    target_spread.first,
                    self.direction,
                    self.mode,
                )
            })
            .flatten();
        let mut pages = Vec::new();
        for spread in
            [Some(target_spread), next_spread].into_iter().flatten()
        {
            for page in spread.seats(self.mode).into_iter().flatten() {
                if self.is_faulted(page)
                    || cache.has_any(page)
                    || pages.contains(&page)
                {
                    continue;
                }
                pages.push(page);
            }
        }
        pages
    }

    pub fn reconcile_view<Item>(
        &mut self,
        cache: &mut SlotTable<Item>,
        is_skimming: bool,
        has_thumbs: bool,
        now: Instant,
    ) -> ViewStep
    where
        Item: Slot,
    {
        let (_shown, shown_changed, thumb_deadline) =
            self.resolve_shown(now, is_skimming, cache);
        if shown_changed {
            self.fit.clear_manual();
        }
        cache.retain(|page, role| self.retains(page, role));

        let next_plan = self.update_work(is_skimming, has_thumbs, cache);
        let (loading_changed, loading_deadline) = self.update_wait(now);
        let playback_pages = self.playback_targets(is_skimming, cache);
        ViewStep {
            next_plan,
            playback_pages,
            needs_redraw: shown_changed || loading_changed,
            next_deadline: [thumb_deadline, loading_deadline]
                .into_iter()
                .flatten()
                .min(),
        }
    }

    fn retains(&self, page: usize, role: Role) -> bool {
        if self.on_screen().contains(page) {
            return true;
        }
        let max_page_distance = match role {
            Role::Page => PAGE_RETAIN_PAGES,
            Role::Thumb => THUMB_RETAIN_PAGES,
        };
        self.spreads.page_distance(
            page,
            self.target_spread().first,
            self.mode,
        ) <= max_page_distance
    }

    fn seat_dims<Item>(
        &self,
        cache: &SlotTable<Item>,
    ) -> [Option<(u32, u32)>; 2]
    where
        Item: Slot,
    {
        self.on_screen().seats(self.mode).map(|seat| {
            let page = seat?;
            cache.page_info(page).map(|info| info.dims)
        })
    }

    fn resolve_shown<Item>(
        &mut self,
        now: Instant,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> (Option<Spread>, bool, Option<Instant>)
    where
        Item: Slot,
    {
        let (shown, deadline) =
            self.choose_presented(now, is_skimming, cache);
        let previous_shown = self.shown;
        let shown_changed = shown != previous_shown;
        if shown_changed {
            let seats = shown.map(|spread| {
                spread.seats(self.mode).map(|seat| {
                    seat.map_or("empty", |page| {
                        cache.best_role(page).map_or("none", Into::into)
                    })
                })
            });
            let turn_elapsed = self
                .wait
                .as_ref()
                .map(|wait| now.saturating_duration_since(wait.since));
            tracing::debug!(
                from = ?previous_shown,
                to = ?shown,
                is_skimming,
                ?seats,
                took = ?turn_elapsed,
                "shown"
            );
        }
        self.shown = shown;
        (shown, shown_changed, deadline)
    }

    fn choose_presented<Item>(
        &self,
        now: Instant,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> (Option<Spread>, Option<Instant>)
    where
        Item: Slot,
    {
        let target_spread = self.target_spread();
        let shown = self.shown;
        let can_show = |candidate: usize, allow_thumb: bool| {
            if self.is_faulted(candidate) {
                return true;
            }
            if allow_thumb {
                cache.has_any(candidate)
            } else {
                cache.has(candidate, Role::Page)
            }
        };
        let seats = target_spread.seats(self.mode);
        if seats
            .into_iter()
            .flatten()
            .all(|page| can_show(page, false))
        {
            return (Some(target_spread), None);
        }
        if seats.into_iter().flatten().all(|page| can_show(page, true)) {
            let grace_elapsed = self.wait.as_ref().is_none_or(|wait| {
                now.saturating_duration_since(wait.since)
                    >= THUMB_FALLBACK_GRACE
            });
            if shown.is_none() || is_skimming || grace_elapsed {
                return (Some(target_spread), None);
            }
            return (
                shown,
                self.wait
                    .as_ref()
                    .map(|wait| wait.since + THUMB_FALLBACK_GRACE),
            );
        }
        (shown, None)
    }

    fn update_work<Item>(
        &mut self,
        is_skimming: bool,
        has_thumbs: bool,
        cache: &SlotTable<Item>,
    ) -> Option<WorkPlan>
    where
        Item: Slot,
    {
        let plan = self.build_work(is_skimming, has_thumbs, cache);
        if plan == self.last_work_plan {
            return None;
        }
        tracing::debug!(
            current = plan.current.len(),
            lookahead = plan.lookahead.len(),
            thumb_anchor = ?plan.thumb_anchor,
            "sent work"
        );
        self.last_work_plan.clone_from(&plan);
        Some(plan)
    }

    fn build_work<Item>(
        &self,
        is_skimming: bool,
        has_thumbs: bool,
        cache: &SlotTable<Item>,
    ) -> WorkPlan
    where
        Item: Slot,
    {
        let target_spread = self.target_spread();
        let on_screen = self.on_screen();
        let needs_page = |page: usize| {
            !self.is_faulted(page) && !cache.has(page, Role::Page)
        };
        let push_needed =
            |pages: &mut Vec<usize>, spread: Spread, exclude: &[usize]| {
                for page in spread.seats(self.mode).into_iter().flatten() {
                    if needs_page(page)
                        && !exclude.contains(&page)
                        && !pages.contains(&page)
                    {
                        pages.push(page);
                    }
                }
            };

        if is_skimming {
            let target_has_preview =
                target_spread.seats(self.mode).into_iter().flatten().all(
                    |page| self.is_faulted(page) || cache.has_any(page),
                );
            if target_has_preview {
                return WorkPlan::default();
            }
            let mut current = Vec::new();
            push_needed(&mut current, target_spread, &[]);
            return WorkPlan {
                current,
                lookahead: Vec::new(),
                thumb_anchor: None,
            };
        }

        let mut current = Vec::new();
        for spread in [target_spread, on_screen] {
            push_needed(&mut current, spread, &[]);
        }

        let ahead = self.spreads.walk(
            target_spread.first,
            self.direction,
            self.mode,
            LOOKAHEAD_FORWARD_PAGES,
        );
        let behind = self.spreads.walk(
            target_spread.first,
            self.direction.opposite(),
            self.mode,
            LOOKAHEAD_BACKWARD_PAGES,
        );
        let prioritized_spreads = ahead
            .first()
            .into_iter()
            .chain(behind.first())
            .chain(ahead.get(1..).into_iter().flatten())
            .chain(behind.get(1..).into_iter().flatten());
        let mut lookahead = Vec::new();
        for spread in prioritized_spreads {
            push_needed(&mut lookahead, *spread, &current);
        }

        WorkPlan {
            current,
            lookahead,
            thumb_anchor: has_thumbs
                .then_some((target_spread.first, self.direction)),
        }
    }

    fn update_wait(&mut self, now: Instant) -> (bool, Option<Instant>) {
        let target = self.target_spread();
        let previous_loading = self.show_loading();
        let loading_deadline = if self.shown == Some(target) {
            self.wait = None;
            None
        } else {
            let wait =
                self.wait.get_or_insert_with(|| WaitState::start(now));
            let waited = now.saturating_duration_since(wait.since);
            if waited >= HOLD_LOG_THRESHOLD && !wait.hold_logged {
                tracing::info!(
                    ?target,
                    shown = ?self.shown,
                    ?waited,
                    "holding for a page"
                );
                wait.hold_logged = true;
            }
            wait.loading_shown = waited >= WAIT_INDICATOR_GRACE;
            (!wait.loading_shown)
                .then_some(wait.since + WAIT_INDICATOR_GRACE)
        };
        (self.show_loading() != previous_loading, loading_deadline)
    }

    fn playback_targets<Item>(
        &self,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> [Option<usize>; 2]
    where
        Item: Slot,
    {
        let settled =
            !is_skimming && self.shown == Some(self.target_spread());
        if !settled {
            return [None, None];
        }
        self.on_screen().seats(self.mode).map(|seat| {
            let page = seat?;
            if self.is_faulted(page) {
                return None;
            }
            cache.is_animated(page).then_some(page)
        })
    }
}

fn initial_work_plan(
    spread: Spread,
    mode: ReadingMode,
    has_thumbs: bool,
) -> WorkPlan {
    let current = spread.seats(mode).into_iter().flatten().collect();
    WorkPlan {
        current,
        lookahead: Vec::new(),
        thumb_anchor: has_thumbs
            .then_some((spread.first, Direction::Forward)),
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;
    use crate::image::pixels::Format;
    use crate::image::pixels::PageInfo;

    #[derive(Clone, Copy)]
    struct TestPage {
        info: PageInfo,
        animated: bool,
    }

    impl Slot for TestPage {
        fn page_info(&self) -> PageInfo {
            self.info
        }

        fn is_animated(&self) -> bool {
            self.animated
        }
    }

    fn png(dims: (u32, u32)) -> TestPage {
        TestPage {
            info: PageInfo {
                dims,
                format: Format::Png,
            },
            animated: false,
        }
    }

    fn animated_png(dims: (u32, u32)) -> TestPage {
        TestPage {
            info: PageInfo {
                dims,
                format: Format::Png,
            },
            animated: true,
        }
    }

    fn reading_with_pages(
        count: usize,
        land_on: Option<&str>,
        mode: ReadingMode,
    ) -> (Reading, WorkPlan) {
        let names = (0..count)
            .map(|index| format!("{index:03}.png"))
            .collect::<Vec<_>>();
        Reading::open(
            PathBuf::from("/tmp/book"),
            false,
            PageNames::new(names).expect("non-empty test book"),
            land_on,
            mode,
            FitMode::Page,
            false,
        )
    }

    #[test]
    fn thumb_presentation_respects_grace_for_taps_and_shows_immediately_on_repeat()
     {
        let mode = ReadingMode::Normal;
        let (mut reading, _) = reading_with_pages(10, None, mode);
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Page, png((100, 100)));
        cache.insert(1, Role::Thumb, png((100, 100)));
        reading.shown = Some(Spread::single(0));

        let start = Instant::now();
        assert!(reading.turn(Direction::Forward, false, start));

        let (shown, _, deadline) =
            reading.resolve_shown(start, false, &cache);
        assert_eq!(shown, Some(Spread::single(0)));
        assert_eq!(deadline, Some(start + THUMB_FALLBACK_GRACE));
        assert!(reading.is_waiting());

        let (shown_while_skimming, _, deadline_while_skimming) =
            reading.resolve_shown(start, true, &cache);
        assert_eq!(shown_while_skimming, Some(Spread::single(1)));
        assert_eq!(deadline_while_skimming, None);

        reading.shown = Some(Spread::single(0));
        let (shown_after_grace, _, deadline_after_grace) = reading
            .resolve_shown(start + THUMB_FALLBACK_GRACE, false, &cache);
        assert_eq!(shown_after_grace, Some(Spread::single(1)));
        assert_eq!(deadline_after_grace, None);
    }

    #[test]
    fn repeat_turn_waits_for_shown_when_one_spread_ahead() {
        let mode = ReadingMode::Manga;
        let now = Instant::now();
        let (mut reading, _) =
            reading_with_pages(10, Some("001.png"), mode);

        assert!(!reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target_page, 1);

        assert!(reading.turn(Direction::Forward, false, now));
        assert_eq!(reading.target_page, 3);

        reading.shown = Some(reading.target_spread());
        assert!(reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target_page, 5);
        assert!(!reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target_page, 5);

        assert!(reading.turn(Direction::Backward, true, now));
        assert_eq!(reading.target_page, 3);
    }

    #[test]
    fn playback_targets_require_settled_animated_page() {
        let mode = ReadingMode::Normal;
        let (mut reading, _) = reading_with_pages(20, None, mode);
        let mut cache = SlotTable::default();
        cache.insert(4, Role::Page, animated_png((2, 2)));
        cache.insert(6, Role::Thumb, animated_png((2, 2)));
        cache.insert(8, Role::Page, png((2, 2)));
        cache.insert(10, Role::Page, animated_png((2, 2)));
        cache.insert(12, Role::Page, animated_png((2, 2)));
        reading.record_fault(10, String::from("bad page"));

        reading.target_page = 6;
        reading.shown = Some(Spread::single(6));
        assert_eq!(reading.playback_targets(false, &cache), [None, None]);

        reading.target_page = 8;
        reading.shown = Some(Spread::single(8));
        assert_eq!(reading.playback_targets(false, &cache), [None, None]);

        reading.target_page = 10;
        reading.shown = Some(Spread::single(10));
        assert_eq!(reading.playback_targets(false, &cache), [None, None]);

        reading.target_page = 12;
        reading.shown = Some(Spread::single(12));
        assert_eq!(reading.playback_targets(true, &cache), [None, None]);

        reading.target_page = 4;
        reading.shown = Some(Spread::single(4));
        assert_eq!(
            reading.playback_targets(false, &cache),
            [Some(4), None]
        );
    }

    #[test]
    fn thumbs_to_hydrate_picks_target_and_next_when_skimming() {
        let (mut reading, _) =
            reading_with_pages(4, None, ReadingMode::Normal);
        let mut cache = SlotTable::default();
        assert_eq!(reading.thumbs_to_hydrate(false, &cache), vec![0]);
        cache.insert(0, Role::Thumb, png((10, 10)));
        assert_eq!(reading.thumbs_to_hydrate(true, &cache), vec![1]);
        reading.record_fault(1, String::from("fault"));
        assert_eq!(
            reading.thumbs_to_hydrate(true, &cache),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn reading_reports_names_faults_and_resolved_quads() {
        let (mut reading, _) =
            reading_with_pages(10, Some("001.png"), ReadingMode::Manga);
        let spread = Spread {
            first: 1,
            second: Some(2),
        };
        reading.shown = Some(spread);

        assert_eq!(reading.book_name(), Some("book"));
        assert_eq!(reading.page_entry(1), "001.png");
        assert_eq!(reading.on_screen_fault(), None);
        assert!(!reading.is_waiting());

        let mut cache = SlotTable::default();
        cache.insert(1, Role::Page, png((800, 600)));
        cache.insert(2, Role::Page, png((800, 600)));
        let (scale, quads) = reading.resolve_frame(
            Viewport::above_bottom_bar((1600, 1200), 1200.0),
            &cache,
        );
        assert!((scale - 1.0).abs() < f64::EPSILON);
        assert_eq!(quads.len(), 2);

        assert!(reading.turn(Direction::Forward, false, Instant::now()));
        assert!(reading.is_waiting());

        reading.target_page = 1;
        reading.record_fault(2, String::from("bad page"));
        assert_eq!(reading.on_screen_fault(), Some((2, "bad page")));
    }

    #[test]
    fn work_plan_prioritizes_lookahead_order_and_distances() {
        let (mut reading, _) =
            reading_with_pages(60, Some("010.png"), ReadingMode::Normal);
        reading.shown = Some(Spread::single(10));

        let mut cache = SlotTable::default();
        cache.insert(10, Role::Page, png((800, 600)));
        let normal_plan = reading.build_work(false, false, &cache);
        let expected_normal: Vec<usize> = [11, 9]
            .into_iter()
            .chain(12..=18)
            .chain((6..=8).rev())
            .collect();
        assert_eq!(normal_plan.lookahead, expected_normal);

        let (mut manga_reading, _) =
            reading_with_pages(60, Some("011.png"), ReadingMode::Manga);
        manga_reading.shown = Some(Spread {
            first: 11,
            second: Some(12),
        });
        let manga_plan = manga_reading.build_work(
            false,
            false,
            &SlotTable::<TestPage>::default(),
        );
        assert_eq!(
            manga_plan.lookahead.get(..4),
            Some([14, 13, 10, 9].as_slice())
        );
        assert_eq!(manga_plan.lookahead.last().copied(), Some(7));
        assert!(manga_plan.lookahead.contains(&19));
        assert!(manga_plan.lookahead.contains(&20));
        assert!(!manga_plan.lookahead.contains(&21));
    }

    #[test]
    fn reconcile_view_retains_on_screen_and_symmetric_windows() {
        const ON_SCREEN_PAGE: usize = 80;
        const TARGET_PAGE: usize = ON_SCREEN_PAGE - 1;
        const PAGE_EDGE_PAGE: usize = TARGET_PAGE + PAGE_RETAIN_PAGES;
        const PAST_PAGE_WINDOW: usize = PAGE_EDGE_PAGE + 1;
        const PAST_THUMB_PAGE: usize =
            TARGET_PAGE - THUMB_RETAIN_PAGES - 1;

        let landing = format!("{ON_SCREEN_PAGE:03}.png");
        let (mut reading, _) =
            reading_with_pages(120, Some(&landing), ReadingMode::Normal);
        reading.shown = Some(Spread::single(ON_SCREEN_PAGE));
        assert!(reading.turn(Direction::Backward, false, Instant::now()));

        let mut cache = SlotTable::default();
        for page in [PAST_THUMB_PAGE, PAGE_EDGE_PAGE, PAST_PAGE_WINDOW] {
            cache.insert(page, Role::Page, png((800, 600)));
            cache.insert(page, Role::Thumb, png((100, 100)));
        }
        cache.insert(ON_SCREEN_PAGE, Role::Page, png((800, 600)));
        let _step = reading.reconcile_view(
            &mut cache,
            false,
            true,
            Instant::now(),
        );
        assert!(
            cache.has(ON_SCREEN_PAGE, Role::Page),
            "on-screen Page retained"
        );
        assert!(
            !cache.has(PAST_THUMB_PAGE, Role::Page),
            "out-of-window Page pruned"
        );
        assert!(
            !cache.has(PAST_THUMB_PAGE, Role::Thumb),
            "out-of-window Thumb pruned"
        );
        assert!(
            cache.has(PAGE_EDGE_PAGE, Role::Page),
            "in-window Page retained"
        );
        assert!(
            !cache.has(PAST_PAGE_WINDOW, Role::Page),
            "past-window Page pruned"
        );
        assert!(
            cache.has(PAST_PAGE_WINDOW, Role::Thumb),
            "in-window Thumb retained"
        );
    }

    #[test]
    fn work_plan_pauses_on_warm_skim_and_focuses_target_on_cold_skim() {
        let mode = ReadingMode::Manga;
        let (reading, _) = reading_with_pages(20, Some("005.png"), mode);
        let mut warm_cache = SlotTable::default();
        warm_cache.insert(5, Role::Thumb, png((10, 10)));
        warm_cache.insert(6, Role::Thumb, png((10, 10)));

        let warm_plan = reading.build_work(true, true, &warm_cache);
        assert_eq!(warm_plan, WorkPlan::default());

        let cold_plan = reading.build_work(
            true,
            true,
            &SlotTable::<TestPage>::default(),
        );
        assert_eq!(cold_plan.current, vec![6, 5]);
        assert_eq!(cold_plan.lookahead, Vec::new());
        assert_eq!(cold_plan.thumb_anchor, None);
    }
}
