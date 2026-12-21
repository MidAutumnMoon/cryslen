//! Status bar and page-jump card rendering.

use std::num::NonZeroUsize;
use std::sync::Arc;

use egui::Color32;
use egui::Context;
use egui::FontId;
use egui::Galley;
use egui::Painter;
use egui::Pos2;
use egui::Rect;
use egui::Shadow;
use egui::Stroke;
use egui::TextFormat;
use egui::text::LayoutJob;

use crate::app::input;
use crate::app::layout::FitMode;
use crate::app::layout::ReadingMode;
use crate::app::layout::Spread;
use crate::app::layout::Viewport;
use crate::book::order;
use crate::image::pixels::Format;

const BAR_HEIGHT: f32 = 32.0;

#[must_use]
pub fn page_viewport(
    window_size: (u32, u32),
    scale_factor: f64,
    show_status_bar: bool,
) -> Viewport {
    let bar_top_px = if show_status_bar {
        f64::from(BAR_HEIGHT)
            .mul_add(-scale_factor, f64::from(window_size.1))
    } else {
        f64::from(window_size.1)
    };
    Viewport::above_bottom_bar(window_size, bar_top_px)
}

pub struct ReadingStatus<'text> {
    pub page_count: NonZeroUsize,
    pub spread: Spread,
    pub mode: ReadingMode,
    pub page_dims: Option<(u32, u32)>,
    /// Set only when the decoded format differs from the filename extension.
    pub actual_format: Option<Format>,
    pub active_fit: Option<FitMode>,
    /// Placement scale, screen px per image px.
    pub zoom_scale: f64,
    pub jump_digits: Option<&'text str>,
}

pub struct StatusLine<'text> {
    pub reading: Option<ReadingStatus<'text>>,
    pub book: Option<&'text str>,
    pub entry: &'text str,
    pub show_loading: bool,
    pub fault: Option<&'text str>,
}

const TEXT_PRIMARY: Color32 = Color32::from_rgb(245, 245, 250);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(202, 202, 214);
const TEXT_DIM: Color32 = Color32::from_rgb(162, 162, 176);
const TEXT_FAULT: Color32 = Color32::from_rgb(224, 108, 117);
const TEXT_WARN: Color32 = Color32::from_rgb(216, 166, 98);
const TEXT_SHADOW: Color32 = Color32::from_black_alpha(145);
const BAR_FEATHER_BOTTOM: Color32 = Color32::from_black_alpha(72);

const PRIMARY_FONT_WEIGHT: f32 = 560.0;
const TEXT_SHADOW_OFFSET_Y: f32 = 0.85;
const RAIL_BACKING_OFFSET_Y: f32 = 0.75;

const RAIL_BACKING: Color32 = Color32::from_black_alpha(65);
const RAIL_TRACK: Color32 =
    Color32::from_rgba_unmultiplied_const(255, 255, 255, 42);
const RAIL_FILL: Color32 =
    Color32::from_rgba_unmultiplied_const(244, 244, 250, 210);
const RAIL_SUBTLE_FILL: Color32 =
    Color32::from_rgba_unmultiplied_const(255, 255, 255, 52);
const RAIL_FAULT_TRACK: Color32 =
    Color32::from_rgba_unmultiplied_const(224, 108, 117, 60);

const JUMP_BACKDROP_DIM: Color32 = Color32::from_black_alpha(140);
const JUMP_CARD_FILL: Color32 =
    Color32::from_rgba_unmultiplied_const(20, 20, 24, 232);
const JUMP_CARD_BORDER: Color32 =
    Color32::from_rgba_unmultiplied_const(255, 255, 255, 28);
const JUMP_CARD_FAULT_BORDER: Color32 =
    Color32::from_rgba_unmultiplied_const(224, 108, 117, 72);
const JUMP_CARD_SHADOW: Shadow = Shadow {
    offset: [0, 4],
    blur: 20,
    spread: 0,
    color: Color32::from_black_alpha(145),
};

const BAR_SIDE_INSET: f32 = 18.0;
const SECTION_GAP: f32 = 16.0;
const FIT_VALUE_GAP: f32 = 5.0;
const FORMAT_TAG_GAP: f32 = 6.0;
const STATUS_MONO_SIZE: f32 = 12.5;
const STATUS_SANS_SIZE: f32 = 13.0;
const RAIL_HEIGHT: f32 = 1.5;
const BAR_RAIL_BOTTOM_OFFSET: f32 = 2.5;
const BAR_TEXT_UPWARD_BIAS: f32 = 1.5;

const ARROW_WIDTH: f32 = 8.0;
const ARROW_HEAD: f32 = 2.5;
const ARROW_GAP: f32 = 5.0;
const ARROW_STROKE: f32 = 1.1;

const JUMP_CARD_MIN_WIDTH: f32 = 212.0;
const JUMP_CARD_HEIGHT: f32 = 53.0;
const JUMP_CARD_INSET_X: f32 = 16.0;
const JUMP_BASE_CORNER_RADIUS: f32 = 8.0;
const JUMP_BORDER_WIDTH: f32 = 1.0;
const JUMP_MAIN_FONT_SIZE: f32 = 20.0;
const JUMP_TOTAL_FONT_SIZE: f32 = 14.5;
const JUMP_PREFIX_GAP: f32 = 9.0;
const JUMP_MIN_INNER_GAP: f32 = 20.0;
const JUMP_RAIL_BOTTOM_OFFSET: f32 = 4.0;
const JUMP_TEXT_UPWARD_BIAS: f32 = 2.5;
const JUMP_SCALE_REFERENCE_SPAN: f32 = 600.0;
const JUMP_ASPECT_WEIGHT: f32 = 1.5;
const JUMP_MIN_SCALE: f32 = 1.0;
const JUMP_MAX_SCALE: f32 = 2.15;

pub fn paint(
    context: &Context,
    status: &StatusLine<'_>,
    show_status_bar: bool,
) {
    use egui::LayerId;

    let screen = context.content_rect();
    if !screen.is_positive() {
        return;
    }

    let active_jump = status.reading.as_ref().and_then(|reading| {
        reading.jump_digits.map(|digits| (reading, digits))
    });
    let background = context.layer_painter(LayerId::background());
    if active_jump.is_some() {
        // Dim the full window before status text and rails so no seam shows at the borderless bar edge.
        background.rect_filled(screen, 0.0, JUMP_BACKDROP_DIM);
    }

    let (page_area, bar_rect) = if show_status_bar {
        let bar_top = (screen.bottom() - BAR_HEIGHT).max(screen.top());
        let (above, bar) = screen.split_top_bottom_at_y(bar_top);
        (above, Some(bar))
    } else {
        (screen, None)
    };
    if let Some(bar_rect) = bar_rect {
        if active_jump.is_none() {
            paint_bottom_feather(&background, bar_rect);
        }
        paint_status_bar(&background, bar_rect, status);
    }

    if let Some((reading, digits)) = active_jump {
        paint_jump_card(context, page_area, reading, digits);
    }
}

fn paint_bottom_feather(painter: &Painter, bar_rect: Rect) {
    use egui::Mesh;

    let mut mesh = Mesh::default();
    mesh.colored_vertex(bar_rect.left_top(), Color32::TRANSPARENT);
    mesh.colored_vertex(bar_rect.right_top(), Color32::TRANSPARENT);
    mesh.colored_vertex(bar_rect.right_bottom(), BAR_FEATHER_BOTTOM);
    mesh.colored_vertex(bar_rect.left_bottom(), BAR_FEATHER_BOTTOM);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(mesh);
}

fn paint_status_bar(
    painter: &Painter,
    bar_rect: Rect,
    status: &StatusLine<'_>,
) {
    let text_center_y = bar_rect.center().y - BAR_TEXT_UPWARD_BIAS;
    let content_x = bar_rect.x_range().shrink(BAR_SIDE_INSET);
    let left_max_x =
        status.reading.as_ref().map_or(content_x.max, |reading| {
            paint_view_group(
                painter,
                content_x.max,
                text_center_y,
                reading,
            ) - SECTION_GAP
        });
    let available_left_width = (left_max_x - content_x.min).max(0.0);
    if available_left_width > 0.0 {
        let left_galley = painter
            .layout_job(status_content_job(status, available_left_width));
        paint_centered_galley(
            painter,
            left_galley,
            content_x.min,
            text_center_y,
        );
    }

    if let Some(reading) = &status.reading
        && reading.page_count.get() > 1
    {
        let rail_bottom = bar_rect.bottom() - BAR_RAIL_BOTTOM_OFFSET;
        let rail_rect = Rect::from_x_y_ranges(
            content_x,
            (rail_bottom - RAIL_HEIGHT)..=rail_bottom,
        );
        if rail_rect.is_positive() {
            painter.rect_filled(
                rail_rect
                    .translate(egui::vec2(0.0, RAIL_BACKING_OFFSET_Y)),
                0.0,
                RAIL_BACKING,
            );
            paint_rail(
                painter,
                rail_rect,
                RAIL_TRACK,
                Some((
                    progress_fraction(
                        reading.spread.last() + 1,
                        reading.page_count,
                    ),
                    RAIL_FILL,
                )),
                reading.mode.rtl(),
            );
        }
    }
}

fn paint_view_group(
    painter: &Painter,
    right_edge: f32,
    center_y: f32,
    reading: &ReadingStatus<'_>,
) -> f32 {
    let mode_label: &'static str = reading.mode.into();
    let mode_galley = painter.layout_job(LayoutJob::single_section(
        mode_label.to_owned(),
        primary_format(FontId::proportional(STATUS_SANS_SIZE)),
    ));
    let mode_width = mode_galley.size().x;
    let (mode_left, text_left, arrow_left) = match reading.mode {
        ReadingMode::Normal => {
            let text_left = right_edge - mode_width;
            (text_left, text_left, None)
        }
        ReadingMode::Manga => {
            let text_left = right_edge - mode_width;
            let arrow_left = text_left - ARROW_GAP - ARROW_WIDTH;
            (arrow_left, text_left, Some(arrow_left))
        }
        ReadingMode::Comic => {
            let arrow_left = right_edge - ARROW_WIDTH;
            let text_left = arrow_left - ARROW_GAP - mode_width;
            (text_left, text_left, Some(arrow_left))
        }
    };
    paint_centered_galley(painter, mode_galley, text_left, center_y);
    if let Some(arrow_left) = arrow_left {
        paint_horizontal_arrow(
            painter,
            arrow_left,
            center_y,
            reading.mode.rtl(),
        );
    }

    let zoom_text = format!("{:.0}%", reading.zoom_scale * 100.0);
    let zoom_job = if let Some(fit_mode) = reading.active_fit {
        let mut job = LayoutJob::default();
        job.append(
            fit_mode.label(),
            0.0,
            TextFormat::simple(
                FontId::proportional(STATUS_SANS_SIZE),
                TEXT_DIM,
            ),
        );
        job.append(
            &zoom_text,
            FIT_VALUE_GAP,
            TextFormat::simple(
                FontId::monospace(STATUS_MONO_SIZE),
                TEXT_SECONDARY,
            ),
        );
        job
    } else {
        LayoutJob::single_section(
            zoom_text,
            primary_format(FontId::monospace(STATUS_MONO_SIZE)),
        )
    };
    let zoom_galley = painter.layout_job(zoom_job);
    let zoom_left = mode_left - SECTION_GAP - zoom_galley.size().x;
    paint_centered_galley(painter, zoom_galley, zoom_left, center_y);
    zoom_left
}

fn status_content_job(
    status: &StatusLine<'_>,
    max_width: f32,
) -> LayoutJob {
    use egui::text::TextWrapping;

    let mut job = LayoutJob {
        wrap: TextWrapping::truncate_at_width(max_width),
        ..Default::default()
    };
    let mono = FontId::monospace(STATUS_MONO_SIZE);
    let sans = FontId::proportional(STATUS_SANS_SIZE);

    if let Some(reading) = &status.reading {
        match reading.spread.seats(reading.mode) {
            [Some(left_page), Some(right_page)] => {
                job.append(
                    &format!("{}", left_page + 1),
                    0.0,
                    primary_format(mono.clone()),
                );
                job.append(
                    " | ",
                    0.0,
                    TextFormat::simple(sans.clone(), TEXT_DIM),
                );
                job.append(
                    &format!("{}", right_page + 1),
                    0.0,
                    primary_format(mono.clone()),
                );
            }
            [Some(only_page), None] | [None, Some(only_page)] => {
                job.append(
                    &format!("{}", only_page + 1),
                    0.0,
                    primary_format(mono.clone()),
                );
            }
            [None, None] => {}
        }
        job.append(
            &format!("/{}", reading.page_count),
            0.0,
            TextFormat::simple(mono.clone(), TEXT_DIM),
        );
    }

    let mut next_gap = if status.reading.is_some() {
        SECTION_GAP
    } else {
        0.0
    };
    let mut append_name_part = |text: &str, format: TextFormat| {
        job.append(text, next_gap, format);
        next_gap = 0.0;
    };
    if let Some(book) = status.book {
        append_name_part(book, TextFormat::simple(sans.clone(), TEXT_DIM));
        append_name_part(
            " / ",
            TextFormat::simple(sans.clone(), TEXT_DIM),
        );
    }
    let (inner_dir, file_name) = split_entry_dir(status.entry);
    if let Some(inner_dir) = inner_dir {
        append_name_part(
            inner_dir,
            TextFormat::simple(sans.clone(), TEXT_DIM),
        );
        append_name_part(
            " / ",
            TextFormat::simple(sans.clone(), TEXT_DIM),
        );
    }
    let (stem, extension) = order::split_file_extension(file_name);
    append_name_part(stem, primary_format(sans.clone()));
    if !extension.is_empty() {
        append_name_part(
            extension,
            TextFormat::simple(sans.clone(), TEXT_DIM),
        );
    }

    if let Some(reading) = &status.reading
        && let Some((width, height)) = reading.page_dims
    {
        job.append(
            &format!("{width}×{height}"),
            SECTION_GAP,
            TextFormat::simple(mono.clone(), TEXT_SECONDARY),
        );
        if let Some(actual_format) = reading.actual_format {
            let format_label: &'static str = actual_format.into();
            job.append(
                format_label,
                FORMAT_TAG_GAP,
                TextFormat::simple(mono, TEXT_WARN),
            );
        }
    }
    if status.show_loading {
        job.append(
            "loading…",
            SECTION_GAP,
            TextFormat::simple(sans.clone(), TEXT_SECONDARY),
        );
    }
    if let Some(fault) = status.fault {
        job.append(
            fault,
            SECTION_GAP,
            TextFormat::simple(sans, TEXT_FAULT),
        );
    }
    job
}

fn jump_card_scale(page_area: Rect) -> f32 {
    let reference_span = page_area
        .width()
        .min(page_area.height() * JUMP_ASPECT_WEIGHT);
    (reference_span / JUMP_SCALE_REFERENCE_SPAN)
        .clamp(JUMP_MIN_SCALE, JUMP_MAX_SCALE)
}

fn paint_jump_card(
    context: &Context,
    page_area: Rect,
    reading: &ReadingStatus<'_>,
    digits: &str,
) {
    use egui::CornerRadius;
    use egui::Id;
    use egui::LayerId;
    use egui::Order;
    use egui::StrokeKind;

    let foreground = context.layer_painter(LayerId::new(
        Order::Foreground,
        Id::unique("page-jump"),
    ));

    let scale = jump_card_scale(page_area);
    let min_width = JUMP_CARD_MIN_WIDTH * scale;
    let card_height = JUMP_CARD_HEIGHT * scale;
    let inset_x = JUMP_CARD_INSET_X * scale;
    let corner_radius =
        CornerRadius::from(JUMP_BASE_CORNER_RADIUS * scale);
    let border_width = JUMP_BORDER_WIDTH * scale.sqrt();
    let prefix_gap = JUMP_PREFIX_GAP * scale;
    let min_inner_gap = JUMP_MIN_INNER_GAP * scale;
    let rail_height = RAIL_HEIGHT * scale;
    let rail_bottom_offset = JUMP_RAIL_BOTTOM_OFFSET * scale;
    let text_upward_bias = JUMP_TEXT_UPWARD_BIAS * scale;

    let target = input::parse_page_number(digits, reading.page_count);
    let is_empty = digits.is_empty();
    let is_invalid = !is_empty && target.is_none();
    let main_font = FontId::monospace(JUMP_MAIN_FONT_SIZE * scale);
    let total_font = FontId::monospace(JUMP_TOTAL_FONT_SIZE * scale);

    let mut left_job = LayoutJob::default();
    left_job.append(
        ":",
        0.0,
        TextFormat::simple(main_font.clone(), TEXT_SECONDARY),
    );
    if !is_empty {
        let value_format = if is_invalid {
            TextFormat::simple(main_font.clone(), TEXT_FAULT)
        } else {
            primary_format(main_font.clone())
        };
        left_job.append(digits, prefix_gap, value_format);
    }

    // Measure the card width against the page-digit cap so typing never resizes the card.
    let mut cap_job = LayoutJob::default();
    cap_job.append(
        ":",
        0.0,
        TextFormat::simple(main_font.clone(), TEXT_DIM),
    );
    cap_job.append(
        &"9".repeat(input::max_jump_digits(reading.page_count)),
        prefix_gap,
        TextFormat::simple(main_font, TEXT_DIM),
    );
    let range_text = format!("1–{}", reading.page_count);
    let slash_text =
        (!is_empty).then(|| format!("/{}", reading.page_count));
    let (left_galley, cap_left_galley, range_galley, right_galley) =
        foreground.fonts_mut(|fonts| {
            let left = fonts.layout_job(left_job);
            let cap_left = fonts.layout_job(cap_job);
            let range = fonts.layout_no_wrap(
                range_text,
                total_font.clone(),
                TEXT_DIM,
            );
            let right = slash_text.map_or_else(
                || Arc::clone(&range),
                |text| fonts.layout_no_wrap(text, total_font, TEXT_DIM),
            );
            (left, cap_left, range, right)
        });
    let fitted_width = cap_left_galley.size().x
        + min_inner_gap
        + range_galley.size().x
        + inset_x
        + inset_x;
    let card_width = fitted_width.max(min_width);
    let card_rect = Rect::from_center_size(
        page_area.center(),
        egui::vec2(card_width, card_height),
    );
    let content_x = card_rect.x_range().shrink(inset_x);

    let border_color = if is_invalid {
        JUMP_CARD_FAULT_BORDER
    } else {
        JUMP_CARD_BORDER
    };
    foreground.add(JUMP_CARD_SHADOW.as_shape(card_rect, corner_radius));
    foreground.rect(
        card_rect,
        corner_radius,
        JUMP_CARD_FILL,
        Stroke::new(border_width, border_color),
        StrokeKind::Inside,
    );

    let text_center_y = card_rect.center().y - text_upward_bias;
    let left_top_y = text_center_y - left_galley.size().y / 2.0;
    let baseline_y = left_top_y + first_baseline_offset(&left_galley);
    let right_top_y = baseline_y - first_baseline_offset(&right_galley);

    foreground.galley(
        Pos2::new(content_x.min, left_top_y),
        left_galley,
        TEXT_PRIMARY,
    );
    let right_x = content_x.max - right_galley.size().x;
    foreground.galley(
        Pos2::new(right_x, right_top_y),
        right_galley,
        TEXT_DIM,
    );

    if reading.page_count.get() > 1 {
        let rail_bottom = card_rect.bottom() - rail_bottom_offset;
        let rail_rect = Rect::from_x_y_ranges(
            content_x,
            (rail_bottom - rail_height)..=rail_bottom,
        );
        let (track_color, fill) = match (is_empty, target) {
            (true, _) => (
                RAIL_TRACK,
                Some((
                    progress_fraction(
                        reading.spread.last() + 1,
                        reading.page_count,
                    ),
                    RAIL_SUBTLE_FILL,
                )),
            ),
            (false, Some(target_page)) => (
                RAIL_TRACK,
                Some((
                    progress_fraction(
                        target_page.get(),
                        reading.page_count,
                    ),
                    RAIL_FILL,
                )),
            ),
            (false, None) => (RAIL_FAULT_TRACK, None),
        };
        paint_rail(
            &foreground,
            rail_rect,
            track_color,
            fill,
            reading.mode.rtl(),
        );
    }
}

fn primary_format(font: FontId) -> TextFormat {
    use egui::epaint::text::VariationCoords;

    TextFormat {
        coords: VariationCoords::new([(b"wght", PRIMARY_FONT_WEIGHT)]),
        ..TextFormat::simple(font, TEXT_PRIMARY)
    }
}

fn paint_shadowed_galley(
    painter: &Painter,
    pos: Pos2,
    galley: Arc<Galley>,
) {
    painter.galley_with_override_text_color(
        pos + egui::vec2(0.0, TEXT_SHADOW_OFFSET_Y),
        Arc::clone(&galley),
        TEXT_SHADOW,
    );
    painter.galley(pos, galley, TEXT_PRIMARY);
}

fn paint_centered_galley(
    painter: &Painter,
    galley: Arc<Galley>,
    left_x: f32,
    center_y: f32,
) {
    let top_y = center_y - galley.size().y / 2.0;
    paint_shadowed_galley(painter, Pos2::new(left_x, top_y), galley);
}

fn paint_horizontal_arrow(
    painter: &Painter,
    left_x: f32,
    center_y: f32,
    points_left: bool,
) {
    let right_x = left_x + ARROW_WIDTH;
    let (tip_x, barb_x) = if points_left {
        (left_x, left_x + ARROW_HEAD)
    } else {
        (right_x, right_x - ARROW_HEAD)
    };
    let tip = Pos2::new(tip_x, center_y);
    let segments = [
        [Pos2::new(left_x, center_y), Pos2::new(right_x, center_y)],
        [tip, Pos2::new(barb_x, center_y - ARROW_HEAD)],
        [tip, Pos2::new(barb_x, center_y + ARROW_HEAD)],
    ];
    let shadow_offset = egui::vec2(0.0, TEXT_SHADOW_OFFSET_Y);
    let shadow_stroke = Stroke::new(ARROW_STROKE, TEXT_SHADOW);
    for [start, end] in segments {
        painter.line_segment(
            [start + shadow_offset, end + shadow_offset],
            shadow_stroke,
        );
    }
    let stroke = Stroke::new(ARROW_STROKE, TEXT_DIM);
    for segment in segments {
        painter.line_segment(segment, stroke);
    }
}

fn paint_rail(
    painter: &Painter,
    track_rect: Rect,
    track_color: Color32,
    fill: Option<(f32, Color32)>,
    is_rtl: bool,
) {
    if !track_rect.is_positive() {
        return;
    }
    painter.rect_filled(track_rect, 0.0, track_color);
    let Some((fraction, fill_color)) = fill else {
        return;
    };
    if fraction <= 0.0 {
        return;
    }
    let span = track_rect.width();
    let fill_width = (span * fraction.clamp(0.0, 1.0))
        .max(track_rect.height().min(span));
    let fill_rect = if is_rtl {
        track_rect.with_min_x(track_rect.right() - fill_width)
    } else {
        track_rect.with_max_x(track_rect.left() + fill_width)
    };
    painter.rect_filled(fill_rect, 0.0, fill_color);
}

fn progress_fraction(page: usize, page_count: NonZeroUsize) -> f32 {
    // Fixed-point denominator; `u16` converts to `f32` without loss.
    const PROGRESS_SCALE: u16 = u16::MAX;

    let total_pages =
        u128::try_from(page_count.get()).unwrap_or(u128::MAX);
    let clamped =
        u128::try_from(page).unwrap_or(u128::MAX).min(total_pages);
    let scaled = clamped
        .saturating_mul(u128::from(PROGRESS_SCALE))
        .checked_div(total_pages)
        .unwrap_or(0);
    f32::from(u16::try_from(scaled).unwrap_or(PROGRESS_SCALE))
        / f32::from(PROGRESS_SCALE)
}

fn first_baseline_offset(galley: &Galley) -> f32 {
    galley
        .rows
        .first()
        .and_then(|row| row.glyphs.first())
        .map_or_else(|| galley.size().y, |glyph| glyph.pos.y)
}

fn split_entry_dir(entry: &str) -> (Option<&str>, &str) {
    let Some((parent_path, file_name)) = entry.rsplit_once(['/', '\\'])
    else {
        return (None, entry);
    };
    if file_name.is_empty() {
        return (None, entry);
    }
    let inner_dir = parent_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(parent_path);
    ((!inner_dir.is_empty()).then_some(inner_dir), file_name)
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use egui::Shape;

    use super::*;
    use crate::testkit;

    #[test]
    fn page_viewport_respects_bar_visibility() {
        let windowed = page_viewport((1000, 750), 2.0, true);
        assert_eq!(windowed.size(), (1000, 686));
        let fullscreen = page_viewport((1000, 750), 2.0, false);
        assert_eq!(fullscreen.size(), (1000, 750));
    }

    #[test]
    fn split_entry_dir_handles_paths_and_separators() {
        assert_eq!(split_entry_dir("p1.png"), (None, "p1.png"));
        assert_eq!(split_entry_dir("b/010.png"), (Some("b"), "010.png"));
        assert_eq!(
            split_entry_dir("b/deep/005.png"),
            (Some("deep"), "005.png")
        );
        assert_eq!(split_entry_dir("b\\010.png"), (Some("b"), "010.png"));
        assert_eq!(split_entry_dir("/"), (None, "/"));
    }

    #[test]
    fn progress_fraction_boundaries() {
        let count = testkit::nz(10);
        assert!((progress_fraction(0, count) - 0.0).abs() < f32::EPSILON);
        assert!((progress_fraction(10, count) - 1.0).abs() < f32::EPSILON);
        assert!((progress_fraction(99, count) - 1.0).abs() < f32::EPSILON);
        assert!(
            (progress_fraction(1, testkit::nz(1)) - 1.0).abs()
                < f32::EPSILON
        );
        assert!(
            (progress_fraction(usize::MAX, NonZeroUsize::MAX) - 1.0).abs()
                < f32::EPSILON
        );
        let mut previous = 0.0_f32;
        for page in 0..=12 {
            let current = progress_fraction(page, count);
            assert!(current >= previous, "page {page}");
            previous = current;
        }
    }

    fn sample_status(
        jump_digits: Option<&'static str>,
    ) -> StatusLine<'static> {
        StatusLine {
            reading: Some(ReadingStatus {
                page_count: testkit::nz(214),
                spread: Spread {
                    first: 11,
                    second: Some(12),
                },
                mode: ReadingMode::Manga,
                page_dims: Some((6000, 4000)),
                actual_format: Some(Format::Jxl),
                active_fit: Some(FitMode::Page),
                zoom_scale: 0.866,
                jump_digits,
            }),
            book: Some("vol.cbz"),
            entry: "b/010.png",
            show_loading: false,
            fault: None,
        }
    }

    struct TextItem {
        text: String,
        bounds: Rect,
        elided: bool,
    }

    struct RectItem {
        rect: Rect,
        fill: Color32,
    }

    struct LineItem {
        points: [Pos2; 2],
        color: Color32,
    }

    struct PaintedScene {
        texts: Vec<TextItem>,
        rects: Vec<RectItem>,
        lines: Vec<LineItem>,
    }

    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "egui's remaining shape variants are not emitted by chrome"
    )]
    fn collect_shapes(shape: &Shape, scene: &mut PaintedScene) {
        match shape {
            Shape::Text(text_shape) => {
                if text_shape.override_text_color == Some(TEXT_SHADOW) {
                    return;
                }
                scene.texts.push(TextItem {
                    text: text_shape
                        .galley
                        .rows
                        .iter()
                        .map(|row| row.text())
                        .collect::<String>(),
                    bounds: text_shape
                        .galley
                        .rect
                        .translate(text_shape.pos.to_vec2()),
                    elided: text_shape.galley.elided,
                });
            }
            Shape::Rect(rect_shape) => scene.rects.push(RectItem {
                rect: rect_shape.rect,
                fill: rect_shape.fill,
            }),
            Shape::LineSegment { points, stroke } => {
                scene.lines.push(LineItem {
                    points: *points,
                    color: stroke.color,
                });
            }
            Shape::Vec(shapes) => {
                for child in shapes {
                    collect_shapes(child, scene);
                }
            }
            _ => {}
        }
    }

    fn render_scene(
        width: f32,
        height: f32,
        status: &StatusLine<'_>,
        show_status_bar: bool,
    ) -> PaintedScene {
        use std::mem;

        use egui::RawInput;

        let egui_context = Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(width, height),
            )),
            ..Default::default()
        };
        let mut output = egui_context.run_pass(input, |context| {
            paint(context, status, show_status_bar);
        });
        let shapes = mem::take(&mut output.shapes);
        output.drop_without_applying_deltas();
        let mut scene = PaintedScene {
            texts: Vec::new(),
            rects: Vec::new(),
            lines: Vec::new(),
        };
        for clipped in &shapes {
            collect_shapes(&clipped.shape, &mut scene);
        }
        scene
    }

    fn find_text<'items>(
        items: &'items [TextItem],
        prefix: &str,
    ) -> &'items TextItem {
        items
            .iter()
            .find(|item| item.text.starts_with(prefix))
            .expect(prefix)
    }

    fn text_list(scene: &PaintedScene) -> Vec<&str> {
        scene.texts.iter().map(|item| item.text.as_str()).collect()
    }

    fn shape_counts(scene: &PaintedScene) -> (usize, usize, usize) {
        (scene.texts.len(), scene.rects.len(), scene.lines.len())
    }

    const SAMPLE_BAR_TEXT: &str =
        "13 | 12/214vol.cbz / b / 010.png6000×4000jxl";
    const LAYOUT_TOLERANCE: f32 = 0.51;
    const SCREEN_HEIGHT: f32 = 600.0;
    const WIDE_SCREEN_WIDTH: f32 = 1280.0;
    const NARROW_SCREEN_WIDTH: f32 = 480.0;

    #[test]
    fn bar_layout_and_truncation() {
        let base_status = sample_status(None);
        let wide_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &base_status,
            true,
        );
        assert_eq!(
            text_list(&wide_scene),
            ["Manga", "Fit87%", SAMPLE_BAR_TEXT]
        );
        assert_eq!(shape_counts(&wide_scene), (3, 3, 6));
        let left = find_text(&wide_scene.texts, "13 | 12/214");
        assert!(!left.elided);
        assert!(
            (left.bounds.left() - BAR_SIDE_INSET).abs() < LAYOUT_TOLERANCE
        );

        let fit_zoom = find_text(&wide_scene.texts, "Fit");
        let mode_label = find_text(&wide_scene.texts, "Manga");
        assert!(
            (mode_label.bounds.right()
                - (WIDE_SCREEN_WIDTH - BAR_SIDE_INSET))
                .abs()
                < LAYOUT_TOLERANCE
        );
        let foreground_lines: Vec<&LineItem> = wide_scene
            .lines
            .iter()
            .filter(|line| line.color == TEXT_DIM)
            .collect();
        assert_eq!(
            foreground_lines.len(),
            3,
            "Manga arrow uses 3 foreground segments"
        );
        let arrow_left = foreground_lines
            .iter()
            .flat_map(|line| line.points)
            .map(|point| point.x)
            .fold(f32::MAX, f32::min);
        assert!(fit_zoom.bounds.right() < arrow_left);

        let rail_track = wide_scene
            .rects
            .iter()
            .find(|item| item.fill == RAIL_TRACK)
            .expect("under-bar rail track");
        let rail_fill = wide_scene
            .rects
            .iter()
            .find(|item| item.fill == RAIL_FILL)
            .expect("under-bar rail fill");
        assert!(
            (rail_track.rect.left() - BAR_SIDE_INSET).abs()
                < LAYOUT_TOLERANCE
        );
        assert!(
            (rail_track.rect.right()
                - (WIDE_SCREEN_WIDTH - BAR_SIDE_INSET))
                .abs()
                < LAYOUT_TOLERANCE
        );
        assert!(
            (rail_fill.rect.right() - rail_track.rect.right()).abs()
                < LAYOUT_TOLERANCE,
            "Manga rail anchors to the right"
        );

        let mut comic_status = sample_status(None);
        if let Some(reading) = &mut comic_status.reading {
            reading.mode = ReadingMode::Comic;
            reading.active_fit = None;
        }
        let comic_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &comic_status,
            true,
        );
        assert_eq!(
            text_list(&comic_scene),
            [
                "Comic",
                "87%",
                "12 | 13/214vol.cbz / b / 010.png6000×4000jxl",
            ]
        );
        assert_eq!(shape_counts(&comic_scene), (3, 3, 6));
        let comic_fill = comic_scene
            .rects
            .iter()
            .find(|item| item.fill == RAIL_FILL)
            .expect("comic rail fill");
        assert!(
            (comic_fill.rect.left() - BAR_SIDE_INSET).abs()
                < LAYOUT_TOLERANCE,
            "Comic rail anchors to the left"
        );

        let mut single_page_status = sample_status(None);
        if let Some(reading) = &mut single_page_status.reading {
            reading.mode = ReadingMode::Normal;
            reading.page_count = testkit::nz(1);
            reading.spread = Spread::single(0);
        }
        let single_page_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &single_page_status,
            true,
        );
        assert_eq!(
            text_list(&single_page_scene),
            ["Normal", "Fit87%", "1/1vol.cbz / b / 010.png6000×4000jxl"]
        );
        assert_eq!(
            shape_counts(&single_page_scene),
            (3, 0, 0),
            "single-page books hide the progress rail"
        );

        let narrow_scene = render_scene(
            NARROW_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &base_status,
            true,
        );
        assert_eq!(shape_counts(&narrow_scene), (3, 3, 6));
        let narrow_left = find_text(&narrow_scene.texts, "13 | 12");
        let narrow_fit = find_text(&narrow_scene.texts, "Fit");
        assert!(narrow_left.elided);
        assert!(narrow_left.text.ends_with('…'));
        assert!(narrow_left.bounds.right() <= narrow_fit.bounds.left());

        let spaceless_status = StatusLine {
            reading: None,
            book: None,
            entry: "0123456789_very_long_spaceless_archive_filename_vol_01_special_edition.cbz",
            show_loading: false,
            fault: None,
        };
        let spaceless_scene = render_scene(
            NARROW_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &spaceless_status,
            true,
        );
        assert_eq!(shape_counts(&spaceless_scene), (1, 0, 0));
        let spaceless_left =
            find_text(&spaceless_scene.texts, "0123456789");
        assert!(spaceless_left.elided);
        assert!(spaceless_left.text.ends_with('…'));
        assert!(
            spaceless_left.bounds.right()
                <= NARROW_SCREEN_WIDTH - BAR_SIDE_INSET + LAYOUT_TOLERANCE
        );
    }

    #[test]
    fn jump_card_states_and_backdrop_dim() {
        let empty_status = sample_status(Some(""));
        let valid_status = sample_status(Some("42"));
        let invalid_status = sample_status(Some("999"));

        let empty_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &empty_status,
            true,
        );
        let valid_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &valid_status,
            true,
        );
        let invalid_scene = render_scene(
            WIDE_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &invalid_status,
            true,
        );

        let dim_rect = empty_scene
            .rects
            .iter()
            .find(|item| item.fill == JUMP_BACKDROP_DIM)
            .expect("full-window dim");
        assert_eq!(
            dim_rect.rect,
            Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(WIDE_SCREEN_WIDTH, SCREEN_HEIGHT)
            )
        );

        let card_rect = |scene: &PaintedScene| {
            scene
                .rects
                .iter()
                .find(|item| item.fill == JUMP_CARD_FILL)
                .expect("jump card")
                .rect
        };
        assert_eq!(card_rect(&empty_scene), card_rect(&valid_scene));
        assert_eq!(card_rect(&valid_scene), card_rect(&invalid_scene));

        assert_eq!(
            text_list(&empty_scene),
            ["Manga", "Fit87%", SAMPLE_BAR_TEXT, ":", "1–214"]
        );
        assert_eq!(
            text_list(&valid_scene),
            ["Manga", "Fit87%", SAMPLE_BAR_TEXT, ":42", "/214"]
        );
        assert_eq!(
            text_list(&invalid_scene),
            ["Manga", "Fit87%", SAMPLE_BAR_TEXT, ":999", "/214"]
        );
        assert_eq!(shape_counts(&empty_scene), (5, 8, 6));
        assert_eq!(shape_counts(&valid_scene), (5, 8, 6));
        assert_eq!(shape_counts(&invalid_scene), (5, 7, 6));

        assert!(
            empty_scene
                .rects
                .iter()
                .any(|item| item.fill == RAIL_SUBTLE_FILL)
        );
        assert!(
            invalid_scene
                .rects
                .iter()
                .any(|item| item.fill == RAIL_FAULT_TRACK)
        );
        assert!(
            !invalid_scene.rects.iter().any(|item| item.fill == RAIL_FILL
                && item.rect.top() < SCREEN_HEIGHT - BAR_HEIGHT)
        );

        let small_scene = render_scene(
            NARROW_SCREEN_WIDTH,
            SCREEN_HEIGHT,
            &valid_status,
            true,
        );
        let full_window_scene =
            render_scene(2200.0, 1200.0, &valid_status, true);
        let small_card = card_rect(&small_scene);
        let large_card = card_rect(&full_window_scene);
        assert!(large_card.width() > small_card.width() * 1.8);
        assert!(large_card.height() > small_card.height() * 1.8);
        let small_aspect = small_card.width() / small_card.height();
        let large_aspect = large_card.width() / large_card.height();
        assert!((large_aspect - small_aspect).abs() < 0.02);
    }
}
