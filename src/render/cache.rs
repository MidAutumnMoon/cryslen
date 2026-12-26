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

pub struct SlotEntry<Item> {
    pub info: PageInfo,
    pub animated: bool,
    pub item: Item,
}

struct PageSlots<Item> {
    thumb: Option<SlotEntry<Item>>,
    page: Option<SlotEntry<Item>>,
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
    const fn slot(&self, role: Role) -> Option<&SlotEntry<Item>> {
        match role {
            Role::Thumb => self.thumb.as_ref(),
            Role::Page => self.page.as_ref(),
        }
    }

    const fn slot_mut(
        &mut self,
        role: Role,
    ) -> &mut Option<SlotEntry<Item>> {
        match role {
            Role::Thumb => &mut self.thumb,
            Role::Page => &mut self.page,
        }
    }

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

    const fn best_entry(&self) -> Option<&SlotEntry<Item>> {
        match &self.page {
            Some(entry) => Some(entry),
            None => self.thumb.as_ref(),
        }
    }

    fn page_info(&self) -> Option<PageInfo> {
        self.best_entry().map(|entry| entry.info)
    }

    fn best_slot(&self) -> Option<&Item> {
        self.best_entry().map(|entry| &entry.item)
    }
}

/// Pure role cache parameterized by slot type (`PageTexture` in
/// production, lightweight values in unit tests).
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

impl<Item> SlotTable<Item> {
    pub fn best_role(&self, page: usize) -> Option<Role> {
        self.pages.get(&page)?.best_role()
    }

    pub fn is_animated(&self, page: usize) -> bool {
        self.pages
            .get(&page)
            .and_then(|slots| slots.page.as_ref())
            .is_some_and(|entry| entry.animated)
    }

    pub fn has(&self, page: usize, role: Role) -> bool {
        self.pages
            .get(&page)
            .is_some_and(|slots| slots.slot(role).is_some())
    }

    pub fn has_any(&self, page: usize) -> bool {
        self.pages.get(&page).is_some_and(PageSlots::has_any)
    }

    pub fn page_info(&self, page: usize) -> Option<PageInfo> {
        self.pages.get(&page)?.page_info()
    }

    pub fn best_slot(&self, page: usize) -> Option<&Item> {
        self.pages.get(&page)?.best_slot()
    }

    pub fn slot_mut(
        &mut self,
        page: usize,
        role: Role,
    ) -> &mut Option<SlotEntry<Item>> {
        self.pages.entry(page).or_default().slot_mut(role)
    }

    /// Insert an entry at `(page, role)` when vacant; returns `false` if occupied.
    pub fn insert(
        &mut self,
        page: usize,
        role: Role,
        info: PageInfo,
        animated: bool,
        item: Item,
    ) -> bool {
        let target = self.slot_mut(page, role);
        if target.is_some() {
            return false;
        }
        *target = Some(SlotEntry {
            info,
            animated,
            item,
        });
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

    fn info(dims: (u32, u32)) -> PageInfo {
        PageInfo {
            dims,
            format: Format::Png,
        }
    }

    #[test]
    fn best_slot_prefers_page_over_thumb() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Thumb, info((1000, 1000)), false, "t0");
        assert_eq!(cache.best_slot(0).copied(), Some("t0"));
        cache.insert(0, Role::Page, info((1000, 1000)), false, "p0");
        assert_eq!(cache.best_slot(0).copied(), Some("p0"));
    }

    #[test]
    fn insert_keeps_existing_slot() {
        let mut cache = SlotTable::default();
        assert!(cache.insert(
            3,
            Role::Thumb,
            info((500, 500)),
            false,
            "t3"
        ));
        assert!(cache.insert(
            3,
            Role::Page,
            info((500, 500)),
            false,
            "p3"
        ));
        assert!(!cache.insert(
            3,
            Role::Page,
            info((500, 500)),
            false,
            "dup"
        ));
        assert_eq!(cache.best_slot(3).copied(), Some("p3"));
    }

    #[test]
    fn retain_drops_unretained_roles_and_empty_pages() {
        let mut cache = SlotTable::default();
        cache.insert(0, Role::Page, info((1000, 1000)), false, "p0");
        cache.insert(1, Role::Thumb, info((500, 500)), false, "t1");
        cache.retain(|page, role| !matches!((page, role), (1, _)));
        assert!(cache.has(0, Role::Page));
        assert!(!cache.has_any(1), "empty page entry removed");
        assert_eq!(
            cache.page_info(0).expect("page info").dims,
            (1000, 1000)
        );
    }
}
