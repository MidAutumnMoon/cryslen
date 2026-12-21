//! Role-keyed VRAM cache with predicate-based retention.

use std::collections::HashMap;

use enum_map::Enum;
use enum_map::EnumMap;
use strum::IntoStaticStr;

use crate::image::pixels::PageInfo;

const ROLE_COVER_MARGIN_PX: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Enum, IntoStaticStr)]
pub enum Role {
    #[strum(serialize = "thumb")]
    Thumb,
    #[strum(serialize = "view")]
    Fit,
    #[strum(serialize = "native")]
    Full,
}

impl Role {
    /// A fit or full image can fill a settled seat.
    #[must_use]
    pub const fn is_settled(self) -> bool {
        !matches!(self, Self::Thumb)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    Kept,
    EvictedStaleThumb,
}

pub trait Slot {
    fn dims(&self) -> (u32, u32);
    fn page_info(&self) -> PageInfo;
}

#[cfg(test)]
impl Slot for PageInfo {
    fn dims(&self) -> (u32, u32) {
        self.dims
    }

    fn page_info(&self) -> PageInfo {
        *self
    }
}

struct PageSlots<Item> {
    roles: EnumMap<Role, Option<Item>>,
    playback: Option<Item>,
}

impl<Item> Default for PageSlots<Item> {
    fn default() -> Self {
        Self {
            roles: EnumMap::default(),
            playback: None,
        }
    }
}

impl<Item: Slot> PageSlots<Item> {
    fn best_role(&self) -> Option<Role> {
        self.roles
            .iter()
            .rev()
            .find_map(|(role, slot)| slot.as_ref().map(|_| role))
    }

    fn has_any(&self) -> bool {
        self.playback.is_some() || self.roles.values().any(Option::is_some)
    }

    fn page_info(&self) -> Option<PageInfo> {
        self.best_role()
            .and_then(|role| self.roles[role].as_ref())
            .or(self.playback.as_ref())
            .map(Slot::page_info)
    }

    /// Keep `Fit` whenever it covers `quad_size_px` so zooming back out
    /// avoids re-filtering `Full`. A live playback frame takes precedence.
    fn best_slot(&self, quad_size_px: (f64, f64)) -> Option<&Item> {
        if let Some(playback) = self.playback.as_ref() {
            return Some(playback);
        }
        if let Some(fit) = self.roles[Role::Fit].as_ref() {
            let dims = fit.dims();
            if f64::from(dims.0) + ROLE_COVER_MARGIN_PX >= quad_size_px.0
                && f64::from(dims.1) + ROLE_COVER_MARGIN_PX
                    >= quad_size_px.1
            {
                return Some(fit);
            }
        }
        self.roles[self.best_role()?].as_ref()
    }
}

/// Pure role cache parameterized by slot type (`PageTexture` in
/// production, lightweight test slots in unit tests).
pub struct SlotTable<Item> {
    pages: HashMap<usize, PageSlots<Item>>,
}

impl<Item> Default for SlotTable<Item> {
    fn default() -> Self {
        Self {
            pages: HashMap::new(),
        }
    }
}

impl<Item: Slot> SlotTable<Item> {
    #[must_use]
    pub fn best_role(&self, page: usize) -> Option<Role> {
        self.pages.get(&page)?.best_role()
    }

    #[must_use]
    pub fn has_settled_image(&self, page: usize) -> bool {
        self.best_role(page).is_some_and(Role::is_settled)
    }

    #[must_use]
    pub fn has(&self, page: usize, role: Role) -> bool {
        self.pages
            .get(&page)
            .is_some_and(|slots| slots.roles[role].is_some())
    }

    #[must_use]
    pub fn has_any(&self, page: usize) -> bool {
        self.pages.get(&page).is_some_and(PageSlots::has_any)
    }

    #[must_use]
    pub fn page_info(&self, page: usize) -> Option<PageInfo> {
        self.pages.get(&page)?.page_info()
    }

    #[must_use]
    pub fn best_slot(
        &self,
        page: usize,
        quad_size_px: (f64, f64),
    ) -> Option<&Item> {
        self.pages.get(&page)?.best_slot(quad_size_px)
    }

    #[must_use]
    pub fn playback(&self, page: usize) -> Option<&Item> {
        self.pages.get(&page)?.playback.as_ref()
    }

    /// Insert `slot` at `(page, role)`. When a fresh `Fit`/`Full` disagrees
    /// with a cached `Thumb` (e.g. an in-place directory edit), the stale
    /// `Thumb` is evicted so layout and status adopt the real dimensions.
    pub fn insert(
        &mut self,
        page: usize,
        role: Role,
        slot: Item,
    ) -> InsertOutcome {
        let incoming_info = slot.page_info();
        let entry = self.pages.entry(page).or_default();
        entry.roles[role] = Some(slot);

        if role != Role::Thumb
            && let Some(thumb) = &entry.roles[Role::Thumb]
        {
            let thumb_info = thumb.page_info();
            if thumb_info.dims != incoming_info.dims
                || thumb_info.format != incoming_info.format
            {
                entry.roles[Role::Thumb] = None;
                return InsertOutcome::EvictedStaleThumb;
            }
        }
        InsertOutcome::Kept
    }

    pub fn set_playback(&mut self, page: usize, slot: Item) {
        self.pages.entry(page).or_default().playback = Some(slot);
    }

    pub fn clear(&mut self) {
        self.pages.clear();
    }

    pub fn retain(&mut self, mut keep: impl FnMut(usize, Role) -> bool) {
        self.pages.retain(|&page, slots| {
            for (role, slot) in &mut slots.roles {
                if slot.is_some() && !keep(page, role) {
                    *slot = None;
                }
            }
            slots.has_any()
        });
    }

    pub fn retain_playback(
        &mut self,
        mut keep: impl FnMut(usize) -> bool,
    ) -> bool {
        let mut removed = false;
        self.pages.retain(|&page, slots| {
            if slots.playback.is_some() && !keep(page) {
                slots.playback = None;
                removed = true;
            }
            slots.has_any()
        });
        removed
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

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct TestSlot {
        dims: (u32, u32),
        info: PageInfo,
        tag: &'static str,
    }

    impl Slot for TestSlot {
        fn dims(&self) -> (u32, u32) {
            self.dims
        }

        fn page_info(&self) -> PageInfo {
            self.info
        }
    }

    fn slot(
        dims: (u32, u32),
        page_dims: (u32, u32),
        tag: &'static str,
    ) -> TestSlot {
        TestSlot {
            dims,
            info: PageInfo {
                dims: page_dims,
                format: Format::Png,
                animated: false,
            },
            tag,
        }
    }

    #[test]
    fn best_slot_prefers_playback_then_covering_fit_then_best_role() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Thumb, slot((100, 100), (1000, 1000), "t0"));
        cache.insert(0, Role::Fit, slot((500, 500), (1000, 1000), "f0"));
        cache.insert(
            0,
            Role::Full,
            slot((1000, 1000), (1000, 1000), "u0"),
        );

        assert_eq!(
            cache.best_slot(0, (400.0, 400.0)).expect("slot").tag,
            "f0",
            "Fit is preferred while covering screen_size"
        );
        assert_eq!(
            cache.best_slot(0, (700.0, 700.0)).expect("slot").tag,
            "u0",
            "Full takes over once screen_size exceeds Fit"
        );

        cache.set_playback(0, slot((1000, 1000), (1000, 1000), "pb0"));
        assert_eq!(
            cache.best_slot(0, (400.0, 400.0)).expect("slot").tag,
            "pb0",
            "playback overrides static roles"
        );
    }

    #[test]
    fn stale_thumb_evicts_on_dims_or_format_mismatch_and_keeps_match() {
        let mut cache = SlotTable::default();
        cache.insert(1, Role::Thumb, slot((100, 100), (500, 500), "t1"));
        assert_eq!(
            cache.insert(1, Role::Fit, slot((600, 600), (800, 800), "f1")),
            InsertOutcome::EvictedStaleThumb
        );
        assert!(!cache.has(1, Role::Thumb));
        assert_eq!(cache.page_info(1).expect("info").dims, (800, 800));

        cache.insert(2, Role::Thumb, slot((100, 100), (500, 500), "t2"));
        let mut webp = slot((500, 500), (500, 500), "u2");
        webp.info.format = Format::Webp;
        assert_eq!(
            cache.insert(2, Role::Full, webp),
            InsertOutcome::EvictedStaleThumb
        );
        assert!(!cache.has(2, Role::Thumb));

        cache.insert(3, Role::Thumb, slot((100, 100), (500, 500), "t3"));
        assert_eq!(
            cache.insert(3, Role::Fit, slot((500, 500), (500, 500), "f3")),
            InsertOutcome::Kept
        );
        assert!(cache.has(3, Role::Thumb));
    }

    #[test]
    fn retain_and_retain_playback_drop_empty_pages() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Fit, slot((500, 500), (1000, 1000), "f0"));
        cache.insert(
            0,
            Role::Full,
            slot((1000, 1000), (1000, 1000), "u0"),
        );
        cache.set_playback(0, slot((1000, 1000), (1000, 1000), "pb0"));

        let mut anim_slot = slot((500, 500), (1000, 1000), "f7");
        anim_slot.info.animated = true;
        cache.insert(7, Role::Fit, anim_slot);
        cache.set_playback(7, slot((1000, 1000), (1000, 1000), "pb7"));
        assert!(cache.page_info(7).expect("info").animated);
        assert!(!cache.retain_playback(|page| page == 0 || page == 7));
        assert!(cache.retain_playback(|page| page == 0));
        assert!(!cache.retain_playback(|page| page == 0));
        assert!(cache.has(7, Role::Fit));

        cache.insert(1, Role::Thumb, slot((100, 100), (500, 500), "t1"));
        cache.retain(|page, role| {
            !matches!((page, role), (0, Role::Full) | (1, _))
        });
        assert!(cache.playback(0).is_some(), "playback stays untouched");
        assert!(!cache.has(0, Role::Full));
        assert!(cache.has(0, Role::Fit));
        assert!(!cache.has_any(1), "empty page entry removed");
        assert!(cache.has(7, Role::Fit));
    }

    #[test]
    fn has_settled_image_requires_fit_or_full() {
        let mut cache = SlotTable::default();
        assert!(!cache.has_settled_image(0));
        cache.insert(0, Role::Thumb, slot((100, 100), (500, 500), "t0"));
        assert!(!cache.has_settled_image(0));
        cache.set_playback(1, slot((100, 100), (500, 500), "pb1"));
        assert!(!cache.has_settled_image(1));
        cache.insert(2, Role::Fit, slot((500, 500), (500, 500), "f2"));
        assert!(cache.has_settled_image(2));
        cache.insert(3, Role::Full, slot((500, 500), (500, 500), "u3"));
        assert!(cache.has_settled_image(3));
    }
}
