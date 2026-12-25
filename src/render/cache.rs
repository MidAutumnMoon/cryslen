//! Role-keyed VRAM cache with predicate-based retention.

use std::collections::HashMap;

use strum::IntoStaticStr;

use crate::image::pixels::PageInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq, IntoStaticStr)]
pub enum Role {
    #[strum(serialize = "thumb")]
    Thumb,
    #[strum(serialize = "page")]
    Page,
}

pub trait Slot {
    fn page_info(&self) -> PageInfo;
    fn is_animated(&self) -> bool {
        false
    }
}

#[cfg(test)]
impl Slot for PageInfo {
    fn page_info(&self) -> PageInfo {
        *self
    }
}

struct PageSlots<Item> {
    thumb: Option<Item>,
    page: Option<Item>,
}

impl<Item> Default for PageSlots<Item> {
    fn default() -> Self {
        Self {
            thumb: None,
            page: None,
        }
    }
}

impl<Item> PageSlots<Item> {
    const fn slot(&self, role: Role) -> Option<&Item> {
        match role {
            Role::Thumb => self.thumb.as_ref(),
            Role::Page => self.page.as_ref(),
        }
    }

    const fn slot_mut(&mut self, role: Role) -> &mut Option<Item> {
        match role {
            Role::Thumb => &mut self.thumb,
            Role::Page => &mut self.page,
        }
    }
}

impl<Item: Slot> PageSlots<Item> {
    const fn best_role(&self) -> Option<Role> {
        if self.page.is_some() {
            Some(Role::Page)
        } else if self.thumb.is_some() {
            Some(Role::Thumb)
        } else {
            None
        }
    }

    const fn has_any(&self) -> bool {
        self.page.is_some() || self.thumb.is_some()
    }

    fn page_info(&self) -> Option<PageInfo> {
        self.best_slot().map(Slot::page_info)
    }

    fn best_slot(&self) -> Option<&Item> {
        self.page.as_ref().or(self.thumb.as_ref())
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

    pub fn is_animated(&self, page: usize) -> bool {
        self.pages
            .get(&page)
            .and_then(|slots| slots.page.as_ref())
            .is_some_and(Slot::is_animated)
    }

    #[must_use]
    pub fn has(&self, page: usize, role: Role) -> bool {
        self.pages
            .get(&page)
            .is_some_and(|slots| slots.slot(role).is_some())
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
    pub fn best_slot(&self, page: usize) -> Option<&Item> {
        self.pages.get(&page)?.best_slot()
    }

    /// Updates `Page` in place when `try_reuse` succeeds; otherwise inserts
    /// `create_slot()`.
    pub fn update_page_frame(
        &mut self,
        page: usize,
        try_reuse: impl FnOnce(&mut Item) -> bool,
        create_slot: impl FnOnce() -> Item,
    ) {
        let entry = self.pages.entry(page).or_default();
        if let Some(slot) = entry.page.as_mut()
            && try_reuse(slot)
        {
            return;
        }
        entry.page = Some(create_slot());
    }

    /// Insert `slot` at `(page, role)` when vacant; returns `false` if occupied.
    pub fn insert(&mut self, page: usize, role: Role, slot: Item) -> bool {
        let target = self.pages.entry(page).or_default().slot_mut(role);
        if target.is_some() {
            return false;
        }
        *target = Some(slot);
        true
    }

    pub fn clear(&mut self) {
        self.pages.clear();
    }

    pub fn retain(&mut self, mut keep: impl FnMut(usize, Role) -> bool) {
        self.pages.retain(|&page, slots| {
            for role in [Role::Thumb, Role::Page] {
                let target = slots.slot_mut(role);
                if target.is_some() && !keep(page, role) {
                    *target = None;
                }
            }
            slots.has_any()
        });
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
        info: PageInfo,
        tag: &'static str,
    }

    impl Slot for TestSlot {
        fn page_info(&self) -> PageInfo {
            self.info
        }
    }

    fn slot(page_dims: (u32, u32), tag: &'static str) -> TestSlot {
        TestSlot {
            info: PageInfo {
                dims: page_dims,
                format: Format::Png,
            },
            tag,
        }
    }

    #[test]
    fn best_slot_prefers_page_over_thumb() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Thumb, slot((1000, 1000), "t0"));
        assert_eq!(cache.best_slot(0).expect("thumb").tag, "t0");
        cache.insert(0, Role::Page, slot((1000, 1000), "p0"));
        assert_eq!(cache.best_slot(0).expect("page").tag, "p0");
    }

    #[test]
    fn insert_keeps_existing_slot() {
        let mut cache = SlotTable::default();
        assert!(cache.insert(3, Role::Thumb, slot((500, 500), "t3")));
        assert!(cache.insert(3, Role::Page, slot((500, 500), "p3")));
        assert!(!cache.insert(3, Role::Page, slot((500, 500), "dup")));
        assert_eq!(cache.best_slot(3).expect("slot").tag, "p3");
    }

    #[test]
    fn retain_drops_unretained_roles_and_empty_pages() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Page, slot((1000, 1000), "p0"));
        cache.insert(1, Role::Thumb, slot((500, 500), "t1"));
        cache.retain(|page, role| !matches!((page, role), (1, _)));
        assert!(cache.has(0, Role::Page));
        assert!(!cache.has_any(1), "empty page entry removed");
    }
}
