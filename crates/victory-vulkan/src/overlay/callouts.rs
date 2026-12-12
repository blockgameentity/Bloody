//! The callouts of the controller diagram, in the title's list idiom: one row
//! per control with the title's own glyph and the bound key in its text face,
//! a hairline rule under each row, the selected row as its white fading bar.
//!
//! Rows sit as close to their control's height as they can (relaxed apart so
//! they never overlap), so most leader lines are short and straight; the rest
//! bend once, at knees staggered so no two lines of a column cross.

use super::controller_art::{art_rect, glyph_width, set_name};
use super::controller_diagram::{ControlId, ControllerDiagramState, ControllerStyle, DiagramRect, control_anchor};
use super::sprites::sprite;
use super::{Color, Face, GlyphAtlas, OverlayDrawList, ui_scale};

pub const AMBER: Color = Color::rgba(0.98, 0.72, 0.18, 1.0);
pub const PRESSED: Color = Color::rgba(0.28, 0.90, 0.96, 1.0);
const WHITE: Color = Color::rgba(1.0, 1.0, 1.0, 1.0);
const INK: Color = Color::rgba(0.11, 0.08, 0.13, 1.0);
const PINK: Color = Color::rgba(0.94, 0.48, 0.74, 1.0);
const DEEP_PINK: Color = Color::rgba(0.70, 0.18, 0.50, 1.0);
const DEEP_AMBER: Color = Color::rgba(0.62, 0.38, 0.0, 1.0);

/// Overlay scale the diagram uses for its own sizes inside `rect`.
pub fn diagram_scale(rect: DiagramRect) -> f32 {
    ui_scale((rect.w as u32 * 2, (rect.h * 1.6) as u32))
}

/// Where the controller image goes inside the diagram's `rect`.
pub fn diagram_body(rect: DiagramRect) -> DiagramRect {
    DiagramRect { x: rect.x + rect.w * 0.25, y: rect.y + rect.h * 0.12, w: rect.w * 0.50, h: rect.h * 0.82 }
}

/// Whether control `id`'s row is in the left column.
pub fn on_left(id: ControlId) -> bool {
    use ControlId::*;
    matches!(id, LeftTrigger | LeftBumper | Back | LeftStick | DpadUp | DpadLeft | DpadRight | DpadDown)
}

/// The glyph sprite of `id` in `style`'s set (the title's own for Xbox when cached).
pub fn sprite_name(style: ControllerStyle, id: ControlId) -> String {
    use ControlId::*;
    let ps = style == ControllerStyle::PlayStation;
    let name = match id {
        A if ps => "cross",
        B if ps => "circle",
        X if ps => "square",
        Y if ps => "triangle",
        LeftBumper if ps => "l1",
        RightBumper if ps => "r1",
        LeftTrigger if ps => "l2",
        RightTrigger if ps => "r2",
        Start if ps => "options",
        Back if ps => "share",
        A => "a",
        B => "b",
        X => "x",
        Y => "y",
        LeftBumper => "lb",
        RightBumper => "rb",
        LeftTrigger => "lt",
        RightTrigger => "rt",
        Start => "menu",
        Back => "view",
        LeftStick => "left_stick_click",
        RightStick => "right_stick_click",
        DpadUp => "dpad_up",
        DpadDown => "dpad_down",
        DpadLeft => "dpad_left",
        DpadRight => "dpad_right",
    };
    format!("{}/{name}", set_name(style))
}

/// Row height of the callouts in `rect`.
fn row_height(rect: DiagramRect) -> f32 {
    // Eight rows plus gaps must fit a column: at most ~0.095 of the height.
    (rect.h * 0.066).max(26.0 * diagram_scale(rect)).min(rect.h * 0.095).round()
}

/// Every control's row, indexed like [`ControlId::ALL`].
pub fn rows(rect: DiagramRect, style: ControllerStyle) -> [DiagramRect; 16] {
    let scale = diagram_scale(rect);
    let rh = row_height(rect);
    let w = (rect.w * 0.165).round();
    let step = rh + (rh * 0.12).round();
    let (top, bottom) = (rect.y + rect.h * 0.11 + rh * 0.5, rect.y + rect.h - rh * 0.5 - 4.0 * scale);
    let body = diagram_body(rect);
    let mut out = [DiagramRect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }; 16];
    for left in [true, false] {
        let mut side: Vec<(usize, f32)> = ControlId::ALL
            .iter()
            .enumerate()
            .filter(|(_, id)| on_left(**id) == left)
            .map(|(i, id)| (i, control_anchor(style, body, *id).1))
            .collect();
        side.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let centres = spread(&side.iter().map(|s| s.1).collect::<Vec<_>>(), step, top, bottom);
        let x = if left { rect.x + 12.0 * scale } else { rect.x + rect.w - w - 12.0 * scale };
        for ((i, _), c) in side.iter().zip(centres) {
            out[*i] = DiagramRect { x: x.round(), y: (c - rh * 0.5).round(), w, h: rh };
        }
    }
    out
}

/// Centres as near `want` (sorted) as possible, at least `step` apart, inside `[lo, hi]`.
fn spread(want: &[f32], step: f32, lo: f32, hi: f32) -> Vec<f32> {
    let mut c = want.to_vec();
    for _ in 0..64 {
        for i in 1..c.len() {
            let gap = c[i] - c[i - 1];
            if gap < step {
                let m = (step - gap) * 0.5;
                c[i - 1] -= m;
                c[i] += m;
            }
        }
    }
    for i in 0..c.len() {
        let floor = if i == 0 { lo } else { c[i - 1] + step };
        c[i] = c[i].max(floor);
    }
    for i in (0..c.len()).rev() {
        let ceil = if i + 1 == c.len() { hi } else { c[i + 1] - step };
        c[i] = c[i].min(ceil);
    }
    c
}

/// How far into the gutter each control's knee sits (`0..1`, 1 = next to the controls):
/// lines going down bend deepest for the topmost row, lines going up for the lowest.
fn knee_depths(rect: DiagramRect, style: ControllerStyle, rows: &[DiagramRect; 16]) -> [f32; 16] {
    let body = diagram_body(rect);
    let mut out = [0.5; 16];
    for left in [true, false] {
        for down in [true, false] {
            let mut group: Vec<(usize, f32)> = ControlId::ALL
                .iter()
                .enumerate()
                .filter(|(i, id)| {
                    let cy = rows[*i].y + rows[*i].h * 0.5;
                    on_left(**id) == left && (control_anchor(style, body, **id).1 > cy) == down
                })
                .map(|(i, _)| (i, rows[i].y))
                .collect();
            group.sort_by(|a, b| a.1.total_cmp(&b.1));
            if !down {
                group.reverse();
            }
            let n = group.len() as f32;
            for (rank, (i, _)) in group.iter().enumerate() {
                out[*i] = 1.0 - (rank as f32 + 0.5) / n.max(1.0) * 0.85;
            }
        }
    }
    out
}

impl OverlayDrawList {
    /// Leader lines, anchor dots and rows of every control.
    pub(super) fn push_callouts(&mut self, atlas: &GlyphAtlas, rect: DiagramRect, state: &ControllerDiagramState) {
        let style = state.style;
        let scale = diagram_scale(rect);
        let rows = rows(rect, style);
        let depth = knee_depths(rect, style, &rows);
        let body = diagram_body(rect);
        let art = art_rect(body);
        let t = scale.round().max(1.0);
        for (i, id) in ControlId::ALL.into_iter().enumerate() {
            let row = rows[i];
            let (ax, ay) = control_anchor(style, body, id);
            let left = on_left(id);
            let accent = self::accent(state, id);
            let line = accent.unwrap_or(WHITE.with_alpha(0.42));
            // Leader: row edge -> knee -> anchor, axis-aligned, `t` thick.
            let edge = if left { row.x + row.w } else { row.x };
            let cy = (row.y + row.h * 0.5).round();
            // Knees stay in the gutter between the rows and the controller's outline.
            let deep = if left { art.x + art.w * 0.03 } else { art.x + art.w * 0.97 };
            let reach = if left { deep.min(ax) - edge } else { edge - deep.max(ax) };
            let knee = edge + if left { 1.0 } else { -1.0 } * (8.0 * scale + (reach - 16.0 * scale).max(0.0) * depth[i]);
            let knee = knee.round();
            hline(self, atlas, edge, knee, cy, t, line);
            vline(self, atlas, knee, cy, ay.round(), t, line);
            hline(self, atlas, knee, ax, ay.round(), t, line);
            self.push_ring(atlas, ax, ay, 3.5 * scale, 3.5 * scale, line);
            self.push_callout_row(atlas, state, id, row, left, scale);
        }
    }

    fn push_callout_row(&mut self, atlas: &GlyphAtlas, state: &ControllerDiagramState, id: ControlId, row: DiagramRect, left: bool, scale: f32) {
        let selected = state.selected == Some(id);
        let conflict = state.conflict == Some(id);
        let listening = selected && state.listening_for_rebind;
        let t = scale.round().max(1.0);
        if selected {
            fade(self, atlas, row, left);
            let c = WHITE.with_alpha(0.45);
            self.push_rect(atlas, row.x, row.y, row.w, t, c);
            self.push_rect(atlas, row.x, row.y + row.h - t, row.w, t, c);
            let side = if left { row.x + row.w - t } else { row.x };
            self.push_rect(atlas, side, row.y + t, t, row.h - 2.0 * t, c);
        } else {
            self.push_rect(atlas, row.x, row.y + row.h - t, row.w, t, WHITE.with_alpha(0.2));
        }
        if let Some(a) = accent(state, id).filter(|_| !selected) {
            // A pressed or conflicting control's row gets its colour as a bar on the inner edge.
            let bx = if left { row.x + row.w - 3.0 * t } else { row.x };
            self.push_rect(atlas, bx, row.y, 3.0 * t, row.h - t, a);
        }
        let pad = (10.0 * scale).round();
        let d = (row.h * 0.72).round();
        let cy = row.y + row.h * 0.5;
        let ts = row.h * 0.62 / atlas.line_height;
        let key = state.binding_for(id);
        let (text, colour) = if listening {
            ("Press a key".to_string(), if selected { DEEP_PINK } else { PINK })
        } else if conflict {
            (format!("{key} - in use"), if selected { DEEP_AMBER } else { AMBER })
        } else {
            (key.to_string(), if selected { INK } else { WHITE })
        };
        let gw = sprite(&sprite_name(state.style, id)).map_or(0.0, |s| glyph_width(&s, d));
        let tw = atlas.measure_in(Face::Body, &text, ts);
        // Glyph next to the controller, the key beside it: both columns read towards the pad.
        let (gx, tx) = if left {
            let gx = row.x + row.w - pad - gw;
            (gx, gx - pad * 0.8 - tw)
        } else {
            (row.x + pad, row.x + pad + gw + pad * 0.8)
        };
        if let Some(s) = sprite(&sprite_name(state.style, id)) {
            self.push_sprite(&s, gx.round(), (cy - d * 0.5).round(), gw, d, WHITE);
        } else {
            let label = id.label(state.style);
            self.push_title_button(atlas, gx, cy, d, label);
        }
        let tx = if left { tx.max(row.x + pad * 0.5) } else { tx };
        self.push_text_in(atlas, Face::Body, tx, cy - atlas.line_height * ts * 0.5, ts, colour, &text);
    }
}

/// The colour a control is called out in: pressed, else in conflict, else selected.
pub fn accent(state: &ControllerDiagramState, id: ControlId) -> Option<Color> {
    if state.pressed_mask & id.bit() != 0 {
        Some(PRESSED)
    } else if state.conflict == Some(id) {
        Some(AMBER)
    } else if state.selected == Some(id) {
        Some(WHITE)
    } else {
        None
    }
}

fn hline(list: &mut OverlayDrawList, atlas: &GlyphAtlas, x0: f32, x1: f32, y: f32, t: f32, c: Color) {
    let (a, b) = (x0.min(x1), x0.max(x1));
    if b - a >= 0.5 {
        list.push_rect(atlas, a, y - (t * 0.5).floor(), b - a, t, c);
    }
}

fn vline(list: &mut OverlayDrawList, atlas: &GlyphAtlas, x: f32, y0: f32, y1: f32, t: f32, c: Color) {
    let (a, b) = (y0.min(y1), y0.max(y1));
    if b - a >= 0.5 {
        list.push_rect(atlas, x - (t * 0.5).floor(), a - (t * 0.5).floor(), t, b - a + t, c);
    }
}

/// The title's selected-entry bar.
/// Mirrored for the left column, whose text hugs the right edge.
fn fade(list: &mut OverlayDrawList, atlas: &GlyphAtlas, r: DiagramRect, mirrored: bool) {
    let steps = ((r.w / 6.0).round() as usize).clamp(8, 120);
    let edge = |i: usize| (r.x + r.w * i as f32 / steps as f32).round();
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let t = if mirrored { 1.0 - t } else { t };
        let k = ((t - 0.35) / 0.65).clamp(0.0, 1.0);
        let a = 0.97 * (1.0 - 0.6 * k * k * (3.0 - 2.0 * k));
        let (x0, x1) = (edge(i), edge(i + 1));
        list.push_rect(atlas, x0, r.y, x1 - x0, r.h, WHITE.with_alpha(a));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_never_overlap_and_stay_inside_at_every_size_and_style() {
        for (w, h) in [(1240.0, 620.0), (2480.0, 1240.0), (820.0, 420.0)] {
            let rect = DiagramRect { x: 30.0, y: 40.0, w, h };
            for style in [ControllerStyle::Xbox, ControllerStyle::PlayStation] {
                let r = rows(rect, style);
                for (i, a) in r.iter().enumerate() {
                    assert!(a.y >= rect.y && a.y + a.h <= rect.y + rect.h + 0.5, "{style:?} row {i} {a:?} outside");
                    for b in &r[i + 1..] {
                        let apart = a.x != b.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
                        assert!(apart, "{style:?} {a:?} overlaps {b:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn spread_keeps_free_rows_where_they_want_to_be() {
        let c = spread(&[100.0, 300.0, 305.0, 600.0], 40.0, 0.0, 1000.0);
        assert_eq!(c[0], 100.0);
        assert_eq!(c[3], 600.0);
        assert!((c[2] - c[1] - 40.0).abs() < 0.01 && ((c[1] + c[2]) * 0.5 - 302.5).abs() < 0.01);
    }

    #[test]
    fn every_control_names_a_sprite_of_its_set() {
        for id in ControlId::ALL {
            assert!(sprite_name(ControllerStyle::Xbox, id).starts_with("xbox/"));
            assert!(sprite_name(ControllerStyle::PlayStation, id).starts_with("ps5/"));
        }
    }
}
