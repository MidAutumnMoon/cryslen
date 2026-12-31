//! Zoom modes, manual zoom/pan camera state, and quad placement.

use crate::render::frame::DrawQuad;

/// Placement of composed page content: scale is screen px per image px,
/// offset is the top-left corner position in viewport px.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Placement {
    scale: f64,
    offset: (f64, f64),
}

const MIN_ZOOM_SCALE: f64 = 0.05;
const MAX_ZOOM_SCALE: f64 = 40.0;
const MIN_VISIBLE_EDGE_PX: f64 = 64.0;

impl Placement {
    fn zoom_at(mut self, cursor: (f64, f64), factor: f64) -> Self {
        let previous_scale = self.scale;
        self.scale =
            (previous_scale * factor).clamp(MIN_ZOOM_SCALE, MAX_ZOOM_SCALE);
        let applied_factor = self.scale / previous_scale;
        self.offset = (
            (cursor.0 - self.offset.0).mul_add(-applied_factor, cursor.0),
            (cursor.1 - self.offset.1).mul_add(-applied_factor, cursor.1),
        );
        self
    }

    fn clamp(
        self,
        content_size: (f64, f64),
        viewport_size: (f64, f64),
    ) -> Self {
        let scaled_content = (
            content_size.0 * self.scale,
            content_size.1 * self.scale,
        );
        let clamp_axis = |offset: f64, content_span: f64, viewport_span: f64| {
            if content_span <= viewport_span {
                (viewport_span - content_span) / 2.0
            } else {
                offset.clamp(
                    viewport_span - content_span - MIN_VISIBLE_EDGE_PX,
                    MIN_VISIBLE_EDGE_PX,
                )
            }
        };
        Self {
            scale: self.scale,
            offset: (
                clamp_axis(
                    self.offset.0,
                    scaled_content.0,
                    viewport_size.0,
                ),
                clamp_axis(
                    self.offset.1,
                    scaled_content.1,
                    viewport_size.1,
                ),
            ),
        }
    }
}

/// How pages scale to the viewport when the view is not manually placed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ZoomMode {
    #[default]
    Fit,
    Width,
    Height,
    Actual,
}

impl ZoomMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fit => "Fit",
            Self::Width => "Width",
            Self::Height => "Height",
            Self::Actual => "1:1",
        }
    }

    fn placement(
        self,
        content_size: (f64, f64),
        viewport_size: (f64, f64),
    ) -> Placement {
        let scale = match self {
            Self::Fit => (viewport_size.0 / content_size.0)
                .min(viewport_size.1 / content_size.1),
            Self::Width => viewport_size.0 / content_size.0,
            Self::Height => viewport_size.1 / content_size.1,
            Self::Actual => 1.0,
        };
        Placement {
            scale,
            offset: (
                content_size.0.mul_add(-scale, viewport_size.0) / 2.0,
                content_size.1.mul_add(-scale, viewport_size.1) / 2.0,
            ),
        }
    }
}

fn positive_sizes(
    seats: [Option<(usize, (u32, u32))>; 2],
    viewport: (u32, u32),
) -> Option<((f64, f64), (f64, f64))> {
    let content_size = seats.into_iter().flatten().fold(
        (0.0_f64, 0.0_f64),
        |(total_width, max_height), (_, (width, height))| {
            (
                total_width + f64::from(width),
                max_height.max(f64::from(height)),
            )
        },
    );
    (viewport.0 > 0
        && viewport.1 > 0
        && content_size.0 > 0.0
        && content_size.1 > 0.0)
        .then_some((content_size, (f64::from(viewport.0), f64::from(viewport.1))))
}

/// Active zoom mode and optional manual zoom/pan placement.
#[derive(Debug, Clone, Copy, Default)]
pub struct Camera {
    mode: ZoomMode,
    manual: Option<Placement>,
}

impl Camera {
    pub const fn active_mode(&self) -> Option<ZoomMode> {
        if self.manual.is_some() {
            None
        } else {
            Some(self.mode)
        }
    }

    fn resolve(
        &self,
        content_size: (f64, f64),
        viewport_size: (f64, f64),
    ) -> Placement {
        self.manual.map_or_else(
            || self.mode.placement(content_size, viewport_size),
            |placement| placement.clamp(content_size, viewport_size),
        )
    }

    /// Screen quads and scale for visual seats `[left, right]` with
    /// whole-pixel origins so 1:1 nearest sampling stays even.
    pub fn place(
        &self,
        seats: [Option<(usize, (u32, u32))>; 2],
        viewport: (u32, u32),
    ) -> (f64, Vec<DrawQuad>) {
        let Some((content_size, viewport_size)) =
            positive_sizes(seats, viewport)
        else {
            return (1.0, Vec::new());
        };
        let placement = self.resolve(content_size, viewport_size);
        let mut next_seat_x = 0.0_f64;
        let quads = seats
            .into_iter()
            .flatten()
            .map(|(page, (width, height))| {
                let size = (f64::from(width), f64::from(height));
                let quad = DrawQuad {
                    page,
                    origin: (
                        next_seat_x
                            .mul_add(placement.scale, placement.offset.0)
                            .round(),
                        placement.offset.1.round(),
                    ),
                    size: (
                        size.0 * placement.scale,
                        size.1 * placement.scale,
                    ),
                };
                next_seat_x += size.0;
                quad
            })
            .collect();
        (placement.scale, quads)
    }

    fn adjust(
        &mut self,
        seats: [Option<(usize, (u32, u32))>; 2],
        viewport: (u32, u32),
        update: impl FnOnce(Placement) -> Placement,
    ) -> bool {
        let Some((content_size, viewport_size)) =
            positive_sizes(seats, viewport)
        else {
            return false;
        };
        let base = self.resolve(content_size, viewport_size);
        self.manual =
            Some(update(base).clamp(content_size, viewport_size));
        true
    }

    pub fn zoom(
        &mut self,
        factor: f64,
        cursor: (f64, f64),
        seats: [Option<(usize, (u32, u32))>; 2],
        viewport: (u32, u32),
    ) -> bool {
        if (factor - 1.0).abs() <= f64::EPSILON {
            return false;
        }
        self.adjust(seats, viewport, |base| base.zoom_at(cursor, factor))
    }

    pub fn pan(
        &mut self,
        delta: (f64, f64),
        seats: [Option<(usize, (u32, u32))>; 2],
        viewport: (u32, u32),
    ) -> bool {
        if delta == (0.0, 0.0) {
            return false;
        }
        self.adjust(seats, viewport, |base| Placement {
            scale: base.scale,
            offset: (base.offset.0 + delta.0, base.offset.1 + delta.1),
        })
    }

    pub fn set_mode(&mut self, mode: ZoomMode) {
        self.mode = mode;
        self.manual = None;
    }

    pub fn reset(&mut self) {
        self.manual = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type QuadSummary = (usize, (f64, f64), (f64, f64));

    fn summary(quads: Vec<DrawQuad>) -> Vec<QuadSummary> {
        quads
            .into_iter()
            .map(|quad| (quad.page, quad.origin, quad.size))
            .collect()
    }

    #[test]
    fn place_applies_zoom_modes_and_lays_out_seats() {
        let viewport = (500, 500);
        let fit_camera = Camera::default();
        for (seats, viewport_size) in [
            ([None, None], viewport),
            ([Some((0, (0, 100))), None], viewport),
            ([Some((0, (100, 100))), None], (0, 0)),
        ] {
            let (scale, quads) = fit_camera.place(seats, viewport_size);
            assert!((scale - 1.0).abs() < 1e-12);
            assert!(quads.is_empty());
        }

        let cases = [
            (ZoomMode::Fit, (1000, 2000), 0.25, (125.0, 0.0), (250.0, 500.0)),
            (ZoomMode::Fit, (2000, 1000), 0.25, (0.0, 125.0), (500.0, 250.0)),
            (ZoomMode::Width, (2000, 1000), 0.25, (0.0, 125.0), (500.0, 250.0)),
            (ZoomMode::Height, (2000, 1000), 0.5, (-250.0, 0.0), (1000.0, 500.0)),
            (ZoomMode::Actual, (2000, 1000), 1.0, (-750.0, -250.0), (2000.0, 1000.0)),
        ];
        for (mode, dims, expected_scale, expected_origin, expected_size) in cases
        {
            let camera = Camera { mode, manual: None };
            let (scale, quads) =
                camera.place([Some((0, dims)), None], viewport);
            assert!((scale - expected_scale).abs() < 1e-6, "{mode:?} {dims:?}");
            assert_eq!(
                summary(quads),
                vec![(0, expected_origin, expected_size)],
                "{mode:?} {dims:?}"
            );
        }

        let (_, both) = Camera {
            mode: ZoomMode::Actual,
            manual: None,
        }
        .place(
            [Some((3, (100, 300))), Some((4, (200, 150)))],
            (300, 300),
        );
        assert_eq!(
            summary(both),
            vec![
                (3, (0.0, 0.0), (100.0, 300.0)),
                (4, (100.0, 0.0), (200.0, 150.0)),
            ]
        );
    }

    #[test]
    fn zoom_anchors_under_cursor_and_clamps_scale() {
        for (scale, factor) in
            [(2.0_f64, 2.0), (1.0, 0.5), (30.0, 100.0), (0.1, 0.001)]
        {
            let expected_scale =
                (scale * factor).clamp(MIN_ZOOM_SCALE, MAX_ZOOM_SCALE);
            for cursor in
                [(300.0_f64, 200.0), (0.0, 0.0), (1234.0, 4321.0)]
            {
                let before = Placement {
                    scale,
                    offset: (100.0, 50.0),
                };
                let after = before.zoom_at(cursor, factor);
                assert!(
                    (after.scale - expected_scale).abs() < 1e-12,
                    "scale {scale} factor {factor}"
                );
                let under_cursor = |placement: Placement| {
                    (
                        (cursor.0 - placement.offset.0) / placement.scale,
                        (cursor.1 - placement.offset.1) / placement.scale,
                    )
                };
                let (expected_x, expected_y) = under_cursor(before);
                let (actual_x, actual_y) = under_cursor(after);
                assert!(
                    (actual_x - expected_x).abs() < 0.01,
                    "scale {scale} factor {factor} cursor {cursor:?}"
                );
                assert!(
                    (actual_y - expected_y).abs() < 0.01,
                    "scale {scale} factor {factor} cursor {cursor:?}"
                );
            }
        }
    }

    #[test]
    fn manual_zoom_pan_clamp_and_reset() {
        let viewport_size = (500.0, 500.0);
        let viewport = (500, 500);

        let clamped = Placement {
            scale: 1.0,
            offset: (-5000.0, 3000.0),
        }
        .clamp((2000.0, 300.0), viewport_size);
        assert!(
            clamped.offset.0
                >= viewport_size.0 - 2000.0 - MIN_VISIBLE_EDGE_PX - 1e-4
        );
        assert!(clamped.offset.0 <= MIN_VISIBLE_EDGE_PX + 1e-4);
        assert!((clamped.offset.1 - 100.0).abs() < 1e-4);

        let wide_seats = [Some((0, (2000, 1000))), None];
        let mut camera = Camera::default();
        assert!(!camera.zoom(1.0, (10.0, 10.0), wide_seats, viewport));
        assert!(!camera.zoom(2.0, (10.0, 10.0), [None, None], viewport));
        assert!(!camera.pan((0.0, 0.0), wide_seats, viewport));

        let (fit_scale, _) = camera.place(wide_seats, viewport);
        assert!(camera.zoom(4.0, (250.0, 250.0), wide_seats, viewport));
        assert_eq!(camera.active_mode(), None);
        let (zoomed_scale, zoomed_quads) =
            camera.place(wide_seats, viewport);
        assert!(zoomed_scale > fit_scale);

        assert!(camera.pan((-100.0, 0.0), wide_seats, viewport));
        let (panned_scale, panned_quads) =
            camera.place(wide_seats, viewport);
        assert!((panned_scale - zoomed_scale).abs() < 1e-12);
        assert!(
            panned_quads.first().map(|quad| quad.origin.0)
                < zoomed_quads.first().map(|quad| quad.origin.0)
        );

        camera.reset();
        assert_eq!(camera.active_mode(), Some(ZoomMode::Fit));
        assert!(
            (camera.place(wide_seats, viewport).0 - fit_scale).abs()
                < 1e-12
        );

        camera.set_mode(ZoomMode::Height);
        assert_eq!(camera.active_mode(), Some(ZoomMode::Height));
        assert!((camera.place(wide_seats, viewport).0 - 0.5).abs() < 1e-12);
    }
}
