//! Keyboard bindings, page-jump input stepping, pointer tracking, and wheel zoom.

use std::num::NonZeroUsize;

use winit::event::MouseScrollDelta;
use winit::keyboard::KeyCode;
use winit::keyboard::ModifiersState;
use winit::keyboard::PhysicalKey;

use crate::app::layout::FitMode;
use crate::app::layout::ReadingMode;
use crate::book::catalog::Direction;

#[derive(Default)]
pub struct PointerState {
    pub position: Option<(f64, f64)>,
    pub dragging: bool,
}

#[must_use]
pub fn parse_page_number(
    digits: &str,
    page_count: NonZeroUsize,
) -> Option<NonZeroUsize> {
    digits
        .parse::<NonZeroUsize>()
        .ok()
        .filter(|&page| page <= page_count)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    /// Page one spread toward the screen right.
    Right,
    /// Page one spread toward the screen left.
    Left,
    /// Page one spread in reading order.
    ReadingOrder(Direction),
}

impl Turn {
    /// Manga flips the arrows (Left advances); reading-order keys never flip.
    #[must_use]
    pub fn direction(self, mode: ReadingMode) -> Direction {
        match self {
            Self::ReadingOrder(direction) => direction,
            Self::Right => {
                if mode.rtl() {
                    Direction::Backward
                } else {
                    Direction::Forward
                }
            }
            Self::Left => {
                if mode.rtl() {
                    Direction::Forward
                } else {
                    Direction::Backward
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Quit,
    /// Leave fullscreen when fullscreen, quit otherwise.
    Escape,
    SelectMode(ReadingMode),
    ToggleFullscreen,
    SelectFit(FitMode),
    /// The book's first spread.
    First,
    /// The book's last spread.
    Last,
    /// The next or previous sibling book in the parent directory.
    SwitchBook(Direction),
    Turn(Turn),
}

fn has_desktop_modifier(modifiers: ModifiersState) -> bool {
    modifiers.control_key() || modifiers.alt_key() || modifiers.super_key()
}

pub fn is_jump_trigger(
    text: Option<&str>,
    is_repeat: bool,
    modifiers: ModifiersState,
) -> bool {
    !is_repeat && !has_desktop_modifier(modifiers) && text == Some(":")
}

impl Action {
    /// Bindings answer only to bare keys, `Shift+Space` and `Shift+B`
    /// excepted; every other modifier combo (anything the desktop owns)
    /// stays with the desktop.
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "winit's unmapped KeyCode variants map to no action"
    )]
    pub fn from_key(
        key_code: KeyCode,
        modifiers: ModifiersState,
    ) -> Option<Self> {
        use strum::VariantArray as _;

        if modifiers.shift_key() && !has_desktop_modifier(modifiers) {
            return match key_code {
                KeyCode::Space => Some(Self::Turn(Turn::ReadingOrder(
                    Direction::Backward,
                ))),
                KeyCode::KeyB => {
                    Some(Self::SwitchBook(Direction::Backward))
                }
                _ => None,
            };
        }
        if !modifiers.is_empty() {
            return None;
        }
        if let Some(&mode) = ReadingMode::VARIANTS
            .iter()
            .find(|mode| mode.key_code() == key_code)
        {
            return Some(Self::SelectMode(mode));
        }
        if let Some(&fit_mode) = FitMode::VARIANTS
            .iter()
            .find(|fit_mode| fit_mode.key_code() == key_code)
        {
            return Some(Self::SelectFit(fit_mode));
        }
        match key_code {
            KeyCode::KeyQ => Some(Self::Quit),
            KeyCode::Escape => Some(Self::Escape),
            KeyCode::KeyF => Some(Self::ToggleFullscreen),
            KeyCode::KeyB => Some(Self::SwitchBook(Direction::Forward)),
            KeyCode::Home => Some(Self::First),
            KeyCode::End => Some(Self::Last),
            KeyCode::ArrowRight => Some(Self::Turn(Turn::Right)),
            KeyCode::ArrowLeft => Some(Self::Turn(Turn::Left)),
            KeyCode::Space | KeyCode::PageDown => {
                Some(Self::Turn(Turn::ReadingOrder(Direction::Forward)))
            }
            KeyCode::PageUp => {
                Some(Self::Turn(Turn::ReadingOrder(Direction::Backward)))
            }
            _ => None,
        }
    }
}

#[must_use]
pub fn max_jump_digits(page_count: NonZeroUsize) -> usize {
    const MIN_JUMP_DIGITS: usize = 3;
    // One digit wider than the page count, so a number too large to be a
    // page is typed in full and rejected, not cut into a valid page.
    const SPARE_JUMP_DIGITS: usize = 1;

    let page_count_digits =
        usize::try_from(page_count.ilog10()).unwrap_or(0) + 1;
    page_count_digits
        .saturating_add(SPARE_JUMP_DIGITS)
        .max(MIN_JUMP_DIGITS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpOutcome {
    Ignored,
    Edited,
    Canceled,
    Committed(NonZeroUsize),
}

pub fn step_jump(
    digits: &mut String,
    text: Option<&str>,
    physical_key: PhysicalKey,
    is_repeat: bool,
    modifiers: ModifiersState,
    page_count: NonZeroUsize,
) -> JumpOutcome {
    if has_desktop_modifier(modifiers) {
        return JumpOutcome::Ignored;
    }

    // Digits and Backspace repeat at the compositor's rate.
    let digit = text.and_then(|value| {
        let [byte] = value.as_bytes() else {
            return None;
        };
        byte.is_ascii_digit().then(|| char::from(*byte))
    });
    if let Some(digit) = digit {
        if digits.len() >= max_jump_digits(page_count) {
            return JumpOutcome::Ignored;
        }
        digits.push(digit);
        return JumpOutcome::Edited;
    }

    let PhysicalKey::Code(key_code) = physical_key else {
        return JumpOutcome::Ignored;
    };
    if key_code == KeyCode::Backspace {
        digits.pop();
        return JumpOutcome::Edited;
    }
    if is_repeat {
        return JumpOutcome::Ignored;
    }
    if matches!(key_code, KeyCode::Enter | KeyCode::NumpadEnter) {
        if digits.is_empty() {
            JumpOutcome::Canceled
        } else if let Some(target) = parse_page_number(digits, page_count)
        {
            JumpOutcome::Committed(target)
        } else {
            JumpOutcome::Ignored
        }
    } else if key_code == KeyCode::Escape {
        JumpOutcome::Canceled
    } else {
        JumpOutcome::Ignored
    }
}

pub fn wheel_zoom_factor(
    delta: MouseScrollDelta,
    display_scale_factor: f64,
) -> f64 {
    const LOGICAL_PX_PER_LINE: f64 = 40.0;
    const LOG_ZOOM_PER_LINE: f64 = 0.2;

    let wheel_lines = match delta {
        MouseScrollDelta::LineDelta(_, vertical_lines) => {
            f64::from(vertical_lines)
        }
        MouseScrollDelta::PixelDelta(pixels) => {
            pixels.y / display_scale_factor / LOGICAL_PX_PER_LINE
        }
    };
    (wheel_lines * LOG_ZOOM_PER_LINE).exp()
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;

    #[test]
    fn modifier_interactions() {
        let bindings: &[(KeyCode, ModifiersState, Option<Action>)] = &[
            (
                KeyCode::Space,
                ModifiersState::SHIFT,
                Some(Action::Turn(Turn::ReadingOrder(
                    Direction::Backward,
                ))),
            ),
            (
                KeyCode::KeyB,
                ModifiersState::SHIFT,
                Some(Action::SwitchBook(Direction::Backward)),
            ),
            (KeyCode::KeyQ, ModifiersState::CONTROL, None),
            (KeyCode::KeyQ, ModifiersState::SUPER, None),
            (KeyCode::KeyC, ModifiersState::CONTROL, None),
            (KeyCode::Space, ModifiersState::CONTROL, None),
            (KeyCode::ArrowRight, ModifiersState::ALT, None),
            (
                KeyCode::Space,
                ModifiersState::SHIFT | ModifiersState::CONTROL,
                None,
            ),
            (KeyCode::PageDown, ModifiersState::SHIFT, None),
            (KeyCode::PageUp, ModifiersState::SHIFT, None),
        ];
        for (key_code, modifiers, action) in bindings {
            assert_eq!(
                Action::from_key(*key_code, *modifiers),
                *action,
                "{key_code:?} {modifiers:?}"
            );
        }
        let pages = |count: usize| {
            NonZeroUsize::new(count).expect("non-zero test page count")
        };
        assert!(super::parse_page_number("12", pages(20)).is_some());
        assert!(super::parse_page_number("21", pages(20)).is_none());
        assert!(super::is_jump_trigger(
            Some(":"),
            false,
            ModifiersState::SHIFT
        ));
        assert!(!super::is_jump_trigger(
            Some(":"),
            true,
            ModifiersState::SHIFT
        ));
        assert!(!super::is_jump_trigger(
            Some(":"),
            false,
            ModifiersState::CONTROL
        ));
        assert_eq!(super::max_jump_digits(pages(1)), 3);
        assert_eq!(super::max_jump_digits(pages(6)), 3);
        assert_eq!(super::max_jump_digits(pages(99)), 3);
        assert_eq!(super::max_jump_digits(pages(100)), 4);
        assert_eq!(super::max_jump_digits(pages(176)), 4);
        assert_eq!(super::max_jump_digits(pages(999)), 4);
        assert_eq!(super::max_jump_digits(pages(1000)), 5);
        assert_eq!(super::max_jump_digits(pages(1200)), 5);
    }

    #[test]
    fn jump_digits_respect_cap_and_editing() {
        let mut digits = String::new();
        let page_count =
            NonZeroUsize::new(176).expect("non-zero test page count");
        for (text, code) in [
            ("1", KeyCode::Digit1),
            ("2", KeyCode::Digit2),
            ("3", KeyCode::Digit3),
            ("4", KeyCode::Digit4),
        ] {
            assert_eq!(
                super::step_jump(
                    &mut digits,
                    Some(text),
                    PhysicalKey::Code(code),
                    false,
                    ModifiersState::empty(),
                    page_count,
                ),
                JumpOutcome::Edited
            );
        }
        assert_eq!(digits, "1234");
        assert_eq!(
            super::step_jump(
                &mut digits,
                Some("5"),
                PhysicalKey::Code(KeyCode::Digit5),
                false,
                ModifiersState::empty(),
                page_count,
            ),
            JumpOutcome::Ignored
        );
        assert_eq!(digits, "1234");
        assert_eq!(
            super::step_jump(
                &mut digits,
                None,
                PhysicalKey::Code(KeyCode::Enter),
                false,
                ModifiersState::empty(),
                page_count,
            ),
            JumpOutcome::Ignored
        );
        assert_eq!(
            super::step_jump(
                &mut digits,
                None,
                PhysicalKey::Code(KeyCode::Backspace),
                true,
                ModifiersState::empty(),
                page_count,
            ),
            JumpOutcome::Edited
        );
        assert_eq!(digits, "123");
        assert_eq!(
            super::step_jump(
                &mut digits,
                None,
                PhysicalKey::Code(KeyCode::Enter),
                false,
                ModifiersState::empty(),
                page_count,
            ),
            JumpOutcome::Committed(
                NonZeroUsize::new(123).expect("non-zero page")
            )
        );
        assert_eq!(
            super::step_jump(
                &mut digits,
                None,
                PhysicalKey::Code(KeyCode::Escape),
                false,
                ModifiersState::empty(),
                page_count,
            ),
            JumpOutcome::Canceled
        );
    }
}
