//! Current book reading state, page grouping, VRAM retention, and load planning.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::Duration;
use std::time::Instant;

use strum::IntoStaticStr;
use strum::VariantArray;

use crate::book::loader::WorkPlan;
use crate::book::order::Direction;
use crate::book::order::PageNames;
use crate::render::cache::Role;
use crate::render::cache::SlotTable;

const THUMB_FALLBACK_GRACE: Duration = Duration::from_millis(50);
const WAIT_INDICATOR_GRACE: Duration = Duration::from_millis(150);
const HOLD_LOG_THRESHOLD: Duration = Duration::from_millis(250);
const LOOKAHEAD_FORWARD_PAGES: usize = 8;
const LOOKAHEAD_BACKWARD_PAGES: usize = 4;
const PAGE_RETAIN_PAGES: usize = 12;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, IntoStaticStr, VariantArray)]
pub enum ReadingMode {
    Normal,
    Manga,
    Comic,
}

impl ReadingMode {
    pub const fn rtl(self) -> bool {
        matches!(self, Self::Manga)
    }
}

/// One screen's pages, 0-based: a single page or two pages side-by-side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageGroup {
    Single(usize),
    Double(usize, usize),
}

impl PageGroup {
    pub const fn first(self) -> usize {
        match self {
            Self::Single(page) | Self::Double(page, _) => page,
        }
    }

    pub const fn last(self) -> usize {
        match self {
            Self::Single(page) | Self::Double(_, page) => page,
        }
    }

    /// Seat order as `[left, right]` under `mode`.
    pub const fn seats(self, mode: ReadingMode) -> [Option<usize>; 2] {
        match self {
            Self::Single(page) => [Some(page), None],
            Self::Double(first, second) if mode.rtl() => {
                [Some(second), Some(first)]
            }
            Self::Double(first, second) => [Some(first), Some(second)],
        }
    }

    pub fn pages(self) -> impl Iterator<Item = usize> {
        self.seats(ReadingMode::Normal).into_iter().flatten()
    }

    pub const fn contains(self, page: usize) -> bool {
        match self {
            Self::Single(only) => only == page,
            Self::Double(first, second) => first == page || second == page,
        }
    }
}

/// Build the double-page partition of a book (`0..page_count`). Each
/// contiguous directory section opens on a solo cover followed by
/// two-page groups (`1+2`, `3+4`, ...).
fn build_double_pages(names: &PageNames) -> Vec<PageGroup> {
    let mut groups = Vec::new();
    let mut start = 0;
    for section in names.dir_sections() {
        groups.push(PageGroup::Single(start));
        let end = start + section.len();
        for first in (start + 1..end).step_by(2) {
            groups.push(if first + 1 < end {
                PageGroup::Double(first, first + 1)
            } else {
                PageGroup::Single(first)
            });
        }
        start = end;
    }
    groups
}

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
    mode: ReadingMode,
    page_count: NonZeroUsize,
    /// Double-page grouping for Manga and Comic modes; each directory section opens on a solo cover.
    double_page_groups: Vec<PageGroup>,
    target: PageGroup,
    direction: Direction,
    shown: Option<PageGroup>,
    /// Sticky page faults so later uploads cannot hide a decode/upload failure.
    faults: BTreeMap<usize, String>,
    wait: Option<WaitState>,
    last_work_plan: WorkPlan,
}

impl Reading {
    #[must_use = "the reading state and initial work plan are dropped; the plan seeds the decode pool"]
    pub fn open(
        page_names: &PageNames,
        land_on: Option<&str>,
        mode: ReadingMode,
    ) -> (Self, WorkPlan) {
        let target_page =
            land_on.map_or(0, |name| page_names.landing(name));
        let double_page_groups = build_double_pages(page_names);
        let mut reading = Self {
            mode,
            page_count: page_names.count(),
            double_page_groups,
            target: PageGroup::Single(0),
            direction: Direction::Forward,
            shown: None,
            faults: BTreeMap::new(),
            wait: Some(WaitState::start(Instant::now())),
            last_work_plan: WorkPlan::default(),
        };
        reading.target = reading.group_for(target_page);
        let work = reading.build_work(false, &SlotTable::<()>::default());
        reading.last_work_plan.clone_from(&work);
        (reading, work)
    }

    pub const fn mode(&self) -> ReadingMode {
        self.mode
    }

    pub fn show_loading(&self) -> bool {
        self.wait.as_ref().is_some_and(|wait| wait.loading_shown)
    }

    pub fn on_screen_fault(&self) -> Option<(usize, &str)> {
        self.on_screen().pages().find_map(|page| {
            self.faults.get(&page).map(|fault| (page, fault.as_str()))
        })
    }

    pub const fn page_count(&self) -> NonZeroUsize {
        self.page_count
    }

    pub const fn shown(&self) -> Option<PageGroup> {
        self.shown
    }

    pub fn on_screen(&self) -> PageGroup {
        self.shown.unwrap_or(self.target)
    }

    fn group_for(&self, page: usize) -> PageGroup {
        match self.mode {
            ReadingMode::Normal => {
                PageGroup::Single(page.min(self.page_count.get() - 1))
            }
            ReadingMode::Manga | ReadingMode::Comic => {
                let index = self
                    .double_page_groups
                    .partition_point(|group| group.first() <= page)
                    .saturating_sub(1);
                self.double_page_groups
                    .get(index)
                    .copied()
                    .unwrap_or(PageGroup::Single(0))
            }
        }
    }

    fn step_group(
        &self,
        group: PageGroup,
        direction: Direction,
    ) -> Option<PageGroup> {
        let next_page = match direction {
            Direction::Forward => {
                let after = group.last() + 1;
                (after < self.page_count.get()).then_some(after)?
            }
            Direction::Backward => group.first().checked_sub(1)?,
        };
        Some(self.group_for(next_page))
    }

    fn is_faulted(&self, page: usize) -> bool {
        self.faults.contains_key(&page)
    }

    pub fn record_fault(&mut self, page: usize, fault: String) {
        self.faults.insert(page, fault);
    }

    pub fn turn(
        &mut self,
        direction: Direction,
        is_repeat: bool,
        now: Instant,
    ) -> bool {
        let next = self.step_group(self.target, direction).unwrap_or_else(
            || match direction {
                Direction::Forward => PageGroup::Single(0),
                Direction::Backward => {
                    self.group_for(self.page_count.get() - 1)
                }
            },
        );
        if is_repeat {
            let Some(shown) = self.shown else {
                return false;
            };
            // Pace held key repeats so target stays within one turn of screen.
            let shown_group = self.group_for(shown.first());
            if self.target != shown_group && next != shown_group {
                return false;
            }
        }
        self.move_target(next, direction, now);
        true
    }

    pub fn jump_to_first(&mut self, now: Instant) {
        self.move_target(PageGroup::Single(0), Direction::Forward, now);
    }

    pub fn jump_to_last(&mut self, now: Instant) {
        self.move_target(
            self.group_for(self.page_count.get() - 1),
            Direction::Backward,
            now,
        );
    }

    pub fn jump_to_page(
        &mut self,
        page_number: NonZeroUsize,
        now: Instant,
    ) {
        let next = self.group_for(page_number.get() - 1);
        if next == self.target {
            return;
        }
        let direction = if next.first() > self.target.first() {
            Direction::Forward
        } else {
            Direction::Backward
        };
        self.move_target(next, direction, now);
    }

    fn move_target(
        &mut self,
        target: PageGroup,
        direction: Direction,
        now: Instant,
    ) {
        self.target = target;
        self.direction = direction;
        tracing::debug!(index = target.first(), ?direction, "turn");
        if self.shown != Some(target) {
            self.wait = Some(WaitState::start(now));
        }
    }

    pub fn set_mode(&mut self, mode: ReadingMode) -> bool {
        if self.mode == mode {
            return false;
        }
        self.mode = mode;
        self.target = self.group_for(self.target.first());
        self.direction = Direction::Forward;
        true
    }

    #[must_use = "returns the pages whose thumbnails are not cached yet"]
    pub fn thumbs_to_hydrate<Item>(
        &self,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> Vec<usize> {
        let next_group = is_skimming
            .then(|| self.step_group(self.target, self.direction))
            .flatten();
        let mut pages = Vec::new();
        for group in [Some(self.target), next_group].into_iter().flatten()
        {
            for page in group.seats(self.mode).into_iter().flatten() {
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
        now: Instant,
    ) -> ViewStep {
        let (shown_changed, thumb_deadline) =
            self.resolve_shown(now, is_skimming, cache);
        cache.retain(|page, role| self.retains(page, role));

        let plan = self.build_work(is_skimming, cache);
        let next_plan = (plan != self.last_work_plan).then(|| {
            tracing::debug!(
                current = plan.current.len(),
                lookahead = plan.lookahead.len(),
                thumb_anchor = ?plan.thumb_anchor,
                "sent work"
            );
            self.last_work_plan.clone_from(&plan);
            plan
        });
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

    pub fn retains(&self, page: usize, role: Role) -> bool {
        if self.on_screen().contains(page) {
            return true;
        }
        let max_page_distance = match role {
            Role::Page => PAGE_RETAIN_PAGES,
            Role::Thumb => THUMB_RETAIN_PAGES,
        };
        self.group_for(page).first().abs_diff(self.target.first())
            <= max_page_distance
    }

    pub fn shown_seats<Item>(
        &self,
        cache: &SlotTable<Item>,
    ) -> [Option<(usize, (u32, u32))>; 2] {
        let Some(shown) = self.shown else {
            return [None, None];
        };
        shown.seats(self.mode).map(|seat| {
            let page = seat?;
            let info = cache.page_info(page)?;
            Some((page, info.dims))
        })
    }

    fn resolve_shown<Item>(
        &mut self,
        now: Instant,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> (bool, Option<Instant>) {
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
        let (shown, deadline) =
            if self.target.pages().all(|page| can_show(page, false)) {
                (Some(self.target), None)
            } else if self.target.pages().all(|page| can_show(page, true))
            {
                let grace_elapsed =
                    self.wait.as_ref().is_none_or(|wait| {
                        now.saturating_duration_since(wait.since)
                            >= THUMB_FALLBACK_GRACE
                    });
                if self.shown.is_none() || is_skimming || grace_elapsed {
                    (Some(self.target), None)
                } else {
                    (
                        self.shown,
                        self.wait
                            .as_ref()
                            .map(|wait| wait.since + THUMB_FALLBACK_GRACE),
                    )
                }
            } else {
                (self.shown, None)
            };
        let previous_shown = self.shown;
        let shown_changed = shown != previous_shown;
        if shown_changed {
            let seats = shown.map(|group| {
                group.seats(self.mode).map(|seat| {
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
        (shown_changed, deadline)
    }

    fn build_work<Item>(
        &self,
        is_skimming: bool,
        cache: &SlotTable<Item>,
    ) -> WorkPlan {
        let target = self.target;
        let on_screen = self.on_screen();
        let needs_page = |page: usize| {
            !self.is_faulted(page) && !cache.has(page, Role::Page)
        };
        let push_needed =
            |pages: &mut Vec<usize>, group: PageGroup, exclude: &[usize]| {
                for page in group.seats(self.mode).into_iter().flatten() {
                    if needs_page(page)
                        && !exclude.contains(&page)
                        && !pages.contains(&page)
                    {
                        pages.push(page);
                    }
                }
            };

        if is_skimming {
            let target_has_preview = target.pages().all(|page| {
                self.is_faulted(page) || cache.has_any(page)
            });
            if target_has_preview {
                return WorkPlan::default();
            }
            let mut current = Vec::new();
            push_needed(&mut current, target, &[]);
            return WorkPlan {
                current,
                lookahead: Vec::new(),
                thumb_anchor: None,
            };
        }

        let mut current = Vec::new();
        for group in [target, on_screen] {
            push_needed(&mut current, group, &[]);
        }

        let walk = |direction: Direction, max_distance: usize| {
            use std::iter;

            iter::successors(
                self.step_group(target, direction),
                move |&group| self.step_group(group, direction),
            )
            .take_while(move |group| {
                group.first().abs_diff(target.first()) <= max_distance
            })
        };
        let mut ahead = walk(self.direction, LOOKAHEAD_FORWARD_PAGES);
        let mut behind =
            walk(self.direction.opposite(), LOOKAHEAD_BACKWARD_PAGES);
        let mut lookahead = Vec::new();
        for group in ahead
            .next()
            .into_iter()
            .chain(behind.next())
            .chain(ahead)
            .chain(behind)
        {
            push_needed(&mut lookahead, group, &current);
        }

        WorkPlan {
            current,
            lookahead,
            thumb_anchor: Some((target.first(), self.direction)),
        }
    }

    fn update_wait(&mut self, now: Instant) -> (bool, Option<Instant>) {
        let target = self.target;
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
    ) -> [Option<usize>; 2] {
        if is_skimming || self.shown != Some(self.target) {
            return [None, None];
        }
        self.target.seats(self.mode).map(|seat| {
            let page = seat?;
            if self.is_faulted(page) {
                return None;
            }
            cache.is_animated(page).then_some(page)
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::collection;

    use super::*;
    use crate::image::pixels::Format;
    use crate::image::pixels::PageInfo;

    fn png(dims: (u32, u32)) -> PageInfo {
        PageInfo {
            dims,
            format: Format::Png,
        }
    }

    fn page_names(names: &[&str]) -> PageNames {
        let owned = names.iter().map(|&name| String::from(name)).collect();
        PageNames::new(owned).expect("test book is non-empty")
    }

    fn reading_with_pages(
        count: usize,
        land_on: Option<&str>,
        mode: ReadingMode,
    ) -> (Reading, WorkPlan) {
        let names = (0..count)
            .map(|index| format!("{index:03}.png"))
            .collect::<Vec<_>>();
        let page_names =
            PageNames::new(names).expect("non-empty test book");
        Reading::open(&page_names, land_on, mode)
    }

    #[test]
    fn directory_boundaries_start_on_cover() {
        let volumes = build_double_pages(&page_names(&[
            "a/01/1.jpg",
            "a/01/2.jpg",
            "a/01/3.jpg",
            "a/02/1.jpg",
            "a/02/2.jpg",
            "a/02/3.jpg",
            "a/02/4.jpg",
            "a/03/1.jpg",
            "a/03/2.jpg",
            "a/03/3.jpg",
        ]));
        assert_eq!(
            volumes,
            [
                PageGroup::Single(0),
                PageGroup::Double(1, 2),
                PageGroup::Single(3),
                PageGroup::Double(4, 5),
                PageGroup::Single(6),
                PageGroup::Single(7),
                PageGroup::Double(8, 9),
            ]
        );
    }

    #[test]
    fn set_mode_snaps_target_and_reports_change() {
        let (mut reading, _) =
            reading_with_pages(10, Some("002.png"), ReadingMode::Normal);
        assert!(!reading.set_mode(ReadingMode::Normal));

        assert!(reading.set_mode(ReadingMode::Manga));
        assert_eq!(reading.target, PageGroup::Double(1, 2));

        assert!(reading.set_mode(ReadingMode::Comic));
        assert_eq!(reading.target, PageGroup::Double(1, 2));

        assert!(reading.set_mode(ReadingMode::Normal));
        assert_eq!(reading.target, PageGroup::Single(1));
    }

    #[test]
    fn thumb_presentation_respects_grace_for_taps_and_shows_immediately_on_repeat()
     {
        let mode = ReadingMode::Normal;
        let (mut reading, _) = reading_with_pages(10, None, mode);
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Page, png((100, 100)), false, ());
        cache.insert(1, Role::Thumb, png((100, 100)), false, ());
        reading.shown = Some(PageGroup::Single(0));

        let start = Instant::now();
        assert!(reading.turn(Direction::Forward, false, start));

        let (changed, deadline) =
            reading.resolve_shown(start, false, &cache);
        assert!(!changed);
        assert_eq!(reading.shown(), Some(PageGroup::Single(0)));
        assert_eq!(deadline, Some(start + THUMB_FALLBACK_GRACE));
        assert_ne!(reading.shown(), Some(reading.target));

        let (changed_while_skimming, deadline_while_skimming) =
            reading.resolve_shown(start, true, &cache);
        assert!(changed_while_skimming);
        assert_eq!(reading.shown(), Some(PageGroup::Single(1)));
        assert_eq!(deadline_while_skimming, None);

        reading.shown = Some(PageGroup::Single(0));
        let (changed_after_grace, deadline_after_grace) = reading
            .resolve_shown(start + THUMB_FALLBACK_GRACE, false, &cache);
        assert!(changed_after_grace);
        assert_eq!(reading.shown(), Some(PageGroup::Single(1)));
        assert_eq!(deadline_after_grace, None);
    }

    #[test]
    fn repeat_turn_waits_for_shown_when_one_turn_ahead() {
        let mode = ReadingMode::Manga;
        let now = Instant::now();
        let (mut reading, _) =
            reading_with_pages(10, Some("001.png"), mode);

        assert!(!reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target.first(), 1);

        assert!(reading.turn(Direction::Forward, false, now));
        assert_eq!(reading.target.first(), 3);

        reading.shown = Some(reading.target);
        assert!(reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target.first(), 5);
        assert!(!reading.turn(Direction::Forward, true, now));
        assert_eq!(reading.target.first(), 5);

        assert!(reading.turn(Direction::Backward, true, now));
        assert_eq!(reading.target.first(), 3);
    }

    #[test]
    fn playback_targets_require_settled_animated_page() {
        let mode = ReadingMode::Normal;
        let (mut reading, _) = reading_with_pages(20, None, mode);
        let mut cache = SlotTable::default();
        cache.insert(4, Role::Page, png((2, 2)), true, ());
        cache.insert(6, Role::Thumb, png((2, 2)), true, ());
        cache.insert(8, Role::Page, png((2, 2)), false, ());
        cache.insert(10, Role::Page, png((2, 2)), true, ());
        cache.insert(12, Role::Page, png((2, 2)), true, ());
        reading.record_fault(10, String::from("bad page"));

        for (page, is_skimming) in
            [(6, false), (8, false), (10, false), (12, true)]
        {
            reading.target = PageGroup::Single(page);
            reading.shown = Some(PageGroup::Single(page));
            assert_eq!(
                reading.playback_targets(is_skimming, &cache),
                [None, None],
                "page {page} skimming {is_skimming}"
            );
        }

        reading.target = PageGroup::Single(4);
        reading.shown = Some(PageGroup::Single(4));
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
        cache.insert(0, Role::Thumb, png((10, 10)), false, ());
        assert_eq!(reading.thumbs_to_hydrate(true, &cache), vec![1]);
        reading.record_fault(1, String::from("fault"));
        assert_eq!(
            reading.thumbs_to_hydrate(true, &cache),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn reading_reports_faults_and_shown_seats() {
        let (mut reading, _) =
            reading_with_pages(10, Some("001.png"), ReadingMode::Manga);
        let group = PageGroup::Double(1, 2);
        reading.shown = Some(group);

        assert_eq!(reading.on_screen_fault(), None);

        let mut cache = SlotTable::default();
        cache.insert(1, Role::Page, png((800, 600)), false, ());
        cache.insert(2, Role::Page, png((800, 600)), false, ());
        assert_eq!(
            reading.shown_seats(&cache),
            [Some((2, (800, 600))), Some((1, (800, 600)))]
        );

        reading.record_fault(2, String::from("bad page"));
        assert_eq!(reading.on_screen_fault(), Some((2, "bad page")));
    }

    #[test]
    fn work_plan_prioritizes_lookahead_order_and_distances() {
        let (mut reading, _) =
            reading_with_pages(60, Some("010.png"), ReadingMode::Normal);
        reading.shown = Some(PageGroup::Single(10));

        let mut cache = SlotTable::default();
        cache.insert(10, Role::Page, png((800, 600)), false, ());
        let normal_plan = reading.build_work(false, &cache);
        let expected_normal: Vec<usize> = [11, 9]
            .into_iter()
            .chain(12..=18)
            .chain((6..=8).rev())
            .collect();
        assert_eq!(normal_plan.lookahead, expected_normal);

        let (mut manga_reading, _) =
            reading_with_pages(60, Some("011.png"), ReadingMode::Manga);
        manga_reading.shown = Some(PageGroup::Double(11, 12));
        let manga_plan =
            manga_reading.build_work(false, &SlotTable::<()>::default());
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
        reading.shown = Some(PageGroup::Single(ON_SCREEN_PAGE));
        assert!(reading.turn(Direction::Backward, false, Instant::now()));

        let mut cache = SlotTable::default();
        for page in [PAST_THUMB_PAGE, PAGE_EDGE_PAGE, PAST_PAGE_WINDOW] {
            cache.insert(page, Role::Page, png((800, 600)), false, ());
            cache.insert(page, Role::Thumb, png((100, 100)), false, ());
        }
        cache.insert(
            ON_SCREEN_PAGE,
            Role::Page,
            png((800, 600)),
            false,
            (),
        );
        let _step =
            reading.reconcile_view(&mut cache, false, Instant::now());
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
        warm_cache.insert(5, Role::Thumb, png((10, 10)), false, ());
        warm_cache.insert(6, Role::Thumb, png((10, 10)), false, ());

        let warm_plan = reading.build_work(true, &warm_cache);
        assert_eq!(warm_plan, WorkPlan::default());

        let cold_plan =
            reading.build_work(true, &SlotTable::<()>::default());
        assert_eq!(cold_plan.current, vec![6, 5]);
        assert_eq!(cold_plan.lookahead, Vec::new());
        assert_eq!(cold_plan.thumb_anchor, None);
    }

    proptest::proptest! {
        #[test]
        fn double_page_partition_and_step_across_directory_shapes(
            section_lengths in collection::vec(1_usize..=9, 1..=8),
        ) {
            use proptest::prop_assert;
            use proptest::prop_assert_eq;

            let mut raw_names = Vec::new();
            let mut section_ranges = Vec::new();
            let mut running_start = 0_usize;
            for (section_index, &section_length) in
                section_lengths.iter().enumerate()
            {
                section_ranges
                    .push((running_start, running_start + section_length));
                for page_index in 0..section_length {
                    raw_names.push(format!("d{section_index}/{page_index:02}.png"));
                }
                running_start += section_length;
            }
            let names = PageNames::new(raw_names).expect("non-empty sections");
            let total_pages = names.count().get();
            let (mut reading, _) =
                Reading::open(&names, None, ReadingMode::Normal);

            let mut covered = Vec::new();
            for &group in &reading.double_page_groups {
                let first = group.first();
                let &(start, end) = section_ranges
                    .iter()
                    .find(|&&(section_start, section_end)| {
                        first >= section_start && first < section_end
                    })
                    .expect("group start lies in a section");
                let offset_in_section = first - start;
                prop_assert!(
                    offset_in_section == 0 || offset_in_section % 2 == 1
                );
                match group {
                    PageGroup::Single(_) => {
                        prop_assert!(
                            offset_in_section == 0 || first + 1 == end
                        );
                    }
                    PageGroup::Double(_, second) => {
                        prop_assert!(offset_in_section != 0);
                        prop_assert!(second < end);
                        prop_assert_eq!(second, first + 1);
                    }
                }
                covered.extend(group.pages());
            }
            prop_assert_eq!(covered, (0..total_pages).collect::<Vec<_>>());

            for &mode in ReadingMode::VARIANTS {
                reading.set_mode(mode);
                for page in 0..=(total_pages + 2) {
                    let clamped = page.min(total_pages - 1);
                    let group = reading.group_for(page);
                    prop_assert!(group.contains(clamped));
                    for &direction in Direction::VARIANTS {
                        let next = reading.step_group(group, direction);
                        let at_end = match direction {
                            Direction::Forward => {
                                group.last() + 1 == total_pages
                            }
                            Direction::Backward => group.first() == 0,
                        };
                        prop_assert_eq!(next.is_none(), at_end);
                        if let Some(stepped) = next {
                            prop_assert_eq!(
                                reading.group_for(stepped.first()),
                                stepped
                            );
                            prop_assert_eq!(
                                reading.step_group(
                                    stepped,
                                    direction.opposite()
                                ),
                                Some(group)
                            );
                        }
                    }
                }
            }
        }
    }
}
