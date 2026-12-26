//! Keyboard bindings, page-jump prompt state, pointer tracking, and wheel zoom.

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

const fn reading_mode_key(mode: ReadingMode) -> KeyCode {
    match mode {
        ReadingMode::Normal => KeyCode::KeyN,
        ReadingMode::Manga => KeyCode::KeyM,
        ReadingMode::Comic => KeyCode::KeyC,
    }
}

const fn fit_mode_key(fit_mode: FitMode) -> KeyCode {
    match fit_mode {
        FitMode::Page => KeyCode::KeyR,
        FitMode::Width => KeyCode::KeyW,
        FitMode::Height => KeyCode::KeyH,
        FitMode::Actual => KeyCode::Digit1,
    }
}

fn parse_page_number(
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
            .find(|&&mode| reading_mode_key(mode) == key_code)
        {
            return Some(Self::SelectMode(mode));
        }
        if let Some(&fit_mode) = FitMode::VARIANTS
            .iter()
            .find(|&&fit_mode| fit_mode_key(fit_mode) == key_code)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpOutcome {
    Ignored,
    Edited,
    Canceled,
    Committed(NonZeroUsize),
}

pub struct JumpPrompt {
    digits: String,
}

impl JumpPrompt {
    #[cfg(test)]
    pub fn from_digits(digits: &str) -> Self {
        Self {
            digits: digits.to_owned(),
        }
    }

    pub fn try_open(
        text: Option<&str>,
        is_repeat: bool,
        modifiers: ModifiersState,
    ) -> Option<Self> {
        (!is_repeat
            && !has_desktop_modifier(modifiers)
            && text == Some(":"))
        .then(|| Self {
            digits: String::new(),
        })
    }

    pub fn digits(&self) -> &str {
        &self.digits
    }

    pub fn target(
        &self,
        page_count: NonZeroUsize,
    ) -> Option<NonZeroUsize> {
        parse_page_number(&self.digits, page_count)
    }

    pub fn max_digits(page_count: NonZeroUsize) -> usize {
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

    pub fn step(
        &mut self,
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
            if self.digits.len() >= Self::max_digits(page_count) {
                return JumpOutcome::Ignored;
            }
            self.digits.push(digit);
            return JumpOutcome::Edited;
        }

        let PhysicalKey::Code(key_code) = physical_key else {
            return JumpOutcome::Ignored;
        };
        if key_code == KeyCode::Backspace {
            self.digits.pop();
            return JumpOutcome::Edited;
        }
        if is_repeat {
            return JumpOutcome::Ignored;
        }
        if matches!(key_code, KeyCode::Enter | KeyCode::NumpadEnter) {
            if self.digits.is_empty() {
                JumpOutcome::Canceled
            } else if let Some(target) = self.target(page_count) {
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
mod tests {
    use super::*;
    use crate::testkit;

    #[test]
    fn key_bindings_respect_modifiers() {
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
    }

    #[test]
    fn page_number_parsing_and_digit_cap() {
        assert_eq!(
            parse_page_number("12", testkit::nz(20)),
            Some(testkit::nz(12))
        );
        assert_eq!(
            parse_page_number("20", testkit::nz(20)),
            Some(testkit::nz(20))
        );
        assert_eq!(parse_page_number("21", testkit::nz(20)), None);
        assert_eq!(parse_page_number("0", testkit::nz(20)), None);
        assert_eq!(parse_page_number("", testkit::nz(20)), None);
        let max_text = usize::MAX.to_string();
        assert_eq!(
            parse_page_number(&max_text, NonZeroUsize::MAX),
            Some(NonZeroUsize::MAX)
        );

        for (page_count, expected_digits) in [
            (1, 3),
            (6, 3),
            (99, 3),
            (100, 4),
            (176, 4),
            (999, 4),
            (1000, 5),
            (1200, 5),
        ] {
            assert_eq!(
                JumpPrompt::max_digits(testkit::nz(page_count)),
                expected_digits,
                "page_count {page_count}"
            );
        }
        assert!(
            JumpPrompt::max_digits(NonZeroUsize::MAX) > max_text.len(),
            "digit cap stays wider than usize::MAX"
        );
    }

    #[test]
    fn jump_trigger_rejects_repeats_and_desktop_modifiers() {
        assert!(
            JumpPrompt::try_open(Some(":"), false, ModifiersState::SHIFT)
                .is_some()
        );
        assert!(
            JumpPrompt::try_open(Some(":"), true, ModifiersState::SHIFT)
                .is_none()
        );
        assert!(
            JumpPrompt::try_open(
                Some(":"),
                false,
                ModifiersState::CONTROL
            )
            .is_none()
        );
        assert!(
            JumpPrompt::try_open(
                Some("1"),
                false,
                ModifiersState::empty()
            )
            .is_none()
        );
    }

    #[test]
    fn turn_direction_respects_reading_mode() {
        use strum::VariantArray as _;

        for &mode in ReadingMode::VARIANTS {
            let (left, right) = if mode.rtl() {
                (Direction::Forward, Direction::Backward)
            } else {
                (Direction::Backward, Direction::Forward)
            };
            assert_eq!(Turn::Left.direction(mode), left, "{mode:?}");
            assert_eq!(Turn::Right.direction(mode), right, "{mode:?}");
            for &direction in Direction::VARIANTS {
                assert_eq!(
                    Turn::ReadingOrder(direction).direction(mode),
                    direction,
                    "{mode:?} {direction:?}"
                );
            }
        }
    }

    #[test]
    fn wheel_zoom_factor_scales_lines_and_pixels() {
        use winit::dpi::PhysicalPosition;

        let neutral =
            wheel_zoom_factor(MouseScrollDelta::LineDelta(0.0, 0.0), 1.0);
        assert!((neutral - 1.0).abs() < 1e-12);

        let zoom_in =
            wheel_zoom_factor(MouseScrollDelta::LineDelta(0.0, 1.0), 1.0);
        let zoom_out =
            wheel_zoom_factor(MouseScrollDelta::LineDelta(0.0, -1.0), 1.0);
        assert!(zoom_in > 1.0);
        assert!(zoom_in.mul_add(zoom_out, -1.0).abs() < 1e-12);

        let pixel_zoom = wheel_zoom_factor(
            MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, 80.0)),
            2.0,
        );
        assert!((pixel_zoom - zoom_in).abs() < 1e-12);
    }

    #[test]
    fn jump_digits_respect_cap_and_editing() {
        let mut prompt = JumpPrompt::from_digits("");
        let page_count = testkit::nz(176);
        let step = |buf: &mut JumpPrompt,
                    text: Option<&str>,
                    code: KeyCode,
                    is_repeat: bool| {
            buf.step(
                text,
                PhysicalKey::Code(code),
                is_repeat,
                ModifiersState::empty(),
                page_count,
            )
        };
        for (text, code) in [
            ("1", KeyCode::Digit1),
            ("2", KeyCode::Digit2),
            ("3", KeyCode::Digit3),
            ("4", KeyCode::Digit4),
        ] {
            assert_eq!(
                step(&mut prompt, Some(text), code, false),
                JumpOutcome::Edited
            );
        }
        assert_eq!(prompt.digits(), "1234");
        assert_eq!(
            step(&mut prompt, Some("5"), KeyCode::Digit5, false),
            JumpOutcome::Ignored
        );
        assert_eq!(prompt.digits(), "1234");
        assert_eq!(
            step(&mut prompt, None, KeyCode::Enter, false),
            JumpOutcome::Ignored
        );
        assert_eq!(
            step(&mut prompt, None, KeyCode::Backspace, true),
            JumpOutcome::Edited
        );
        assert_eq!(prompt.digits(), "123");
        assert_eq!(
            step(&mut prompt, None, KeyCode::Enter, false),
            JumpOutcome::Committed(testkit::nz(123))
        );
        assert_eq!(
            step(&mut prompt, None, KeyCode::Escape, false),
            JumpOutcome::Canceled
        );
    }
}
