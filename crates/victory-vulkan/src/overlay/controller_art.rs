//! Controller art for the remapper page and the button prompts: real images
//! (Xbox Series X|S and PS5 line diagrams and button glyphs, CC0, see
//! `assets/input-prompts/`) drawn as sprites, not shapes.
//!
//! Positions are in "art space": x and y in `0..1` of [`art_rect`], measured
//! on the diagram images, so callout lines, rings and hit-testing share one
//! table with the drawing. Without an installed sprite sheet nothing is drawn
//! for the body (the callouts still work).

use super::controller_diagram::{ControlId, ControllerStyle, DiagramRect};
use super::shapes::round_rect_pts;
use super::sprites::{Sprite, sprite};
use super::{ButtonGlyph, Color, GlyphAtlas, OverlayDrawList};

/// Width / height of the diagram images (1452 x 940).
const ASPECT: f32 = 1452.0 / 940.0;

/// The largest diagram-shaped rectangle centred in `body`.
pub fn art_rect(body: DiagramRect) -> DiagramRect {
    let w = body.w.min(body.h * ASPECT);
    let h = w / ASPECT;
    DiagramRect { x: body.x + (body.w - w) * 0.5, y: body.y + (body.h - h) * 0.5, w, h }
}

/// Sprite-name prefix of a layout.
pub fn set_name(style: ControllerStyle) -> &'static str {
    match style {
        ControllerStyle::Xbox => "xbox",
        ControllerStyle::PlayStation => "ps5",
    }
}

/// Centre of control `id` in art space (measured on the diagram images).
pub fn anchor_norm(style: ControllerStyle, id: ControlId) -> (f32, f32) {
    use ControlId::*;
    match style {
        ControllerStyle::Xbox => match id {
            LeftTrigger => (0.25, 0.07),
            RightTrigger => (0.76, 0.07),
            LeftBumper => (0.28, 0.17),
            RightBumper => (0.73, 0.17),
            Back => (0.433, 0.435),
            Start => (0.571, 0.435),
            LeftStick => (0.257, 0.475),
            DpadUp => (0.369, 0.585),
            DpadDown => (0.369, 0.73),
            DpadLeft => (0.32, 0.656),
            DpadRight => (0.42, 0.656),
            RightStick => (0.629, 0.656),
            Y => (0.753, 0.342),
            A => (0.75, 0.525),
            X => (0.684, 0.43),
            B => (0.817, 0.43),
        },
        ControllerStyle::PlayStation => match id {
            LeftTrigger => (0.22, 0.11),
            RightTrigger => (0.78, 0.11),
            LeftBumper => (0.17, 0.21),
            RightBumper => (0.83, 0.21),
            Back => (0.281, 0.327),
            Start => (0.724, 0.327),
            DpadUp => (0.211, 0.40),
            DpadDown => (0.211, 0.55),
            DpadLeft => (0.155, 0.475),
            DpadRight => (0.268, 0.475),
            LeftStick => (0.35, 0.658),
            RightStick => (0.65, 0.658),
            Y => (0.794, 0.38),
            A => (0.794, 0.57),
            X => (0.726, 0.475),
            B => (0.864, 0.475),
        },
    }
}

/// Draws the controller image for `style` filling `art`.
pub fn push_pad_body(list: &mut OverlayDrawList, _atlas: &GlyphAtlas, art: DiagramRect, style: ControllerStyle) {
    if let Some(s) = sprite(&format!("{}/diagram", set_name(style))) {
        list.push_sprite(&s, art.x, art.y, art.w, art.h, Color::rgba(1.0, 1.0, 1.0, 1.0));
    }
}

/// The sprite for a controller glyph on `style`, if the sheet has it.
pub fn glyph_sprite(style: ControllerStyle, glyph: ButtonGlyph) -> Option<Sprite> {
    let name = match (style, glyph) {
        (ControllerStyle::Xbox, ButtonGlyph::A | ButtonGlyph::PsCross) => "a",
        (ControllerStyle::Xbox, ButtonGlyph::B | ButtonGlyph::PsCircle) => "b",
        (ControllerStyle::Xbox, ButtonGlyph::X | ButtonGlyph::PsSquare) => "x",
        (ControllerStyle::Xbox, ButtonGlyph::Y | ButtonGlyph::PsTriangle) => "y",
        (ControllerStyle::PlayStation, ButtonGlyph::A | ButtonGlyph::PsCross) => "cross",
        (ControllerStyle::PlayStation, ButtonGlyph::B | ButtonGlyph::PsCircle) => "circle",
        (ControllerStyle::PlayStation, ButtonGlyph::X | ButtonGlyph::PsSquare) => "square",
        (ControllerStyle::PlayStation, ButtonGlyph::Y | ButtonGlyph::PsTriangle) => "triangle",
        (ControllerStyle::Xbox, ButtonGlyph::Menu) => "menu",
        (ControllerStyle::PlayStation, ButtonGlyph::Menu) => "options",
        (ControllerStyle::Xbox, ButtonGlyph::View) => "view",
        (ControllerStyle::PlayStation, ButtonGlyph::View) => "share",
        (_, ButtonGlyph::DpadUp) => "dpad_up",
        (_, ButtonGlyph::DpadDown) => "dpad_down",
        (_, ButtonGlyph::DpadLeft) => "dpad_left",
        (_, ButtonGlyph::DpadRight) => "dpad_right",
        _ => return None,
    };
    sprite(&format!("{}/{name}", set_name(style)))
}

impl OverlayDrawList {
    /// A controller prompt glyph with its left edge at `x`, `d` tall and
    /// centred on `cy`. Shoulder pairs (`"LB / RB"`, `"L1 / R1"`) are two
    /// sprites. Returns the width drawn, or `None` when the sheet has no art
    /// for it (the caller falls back to [`Self::push_title_button`]).
    pub fn push_glyph(&mut self, style: ControllerStyle, glyph: ButtonGlyph, x: f32, cy: f32, d: f32) -> Option<f32> {
        let white = Color::rgba(1.0, 1.0, 1.0, 1.0);
        let names: Vec<String> = match glyph {
            ButtonGlyph::Key("LB / RB" | "LB+RB") => vec!["xbox/lb".into(), "xbox/rb".into()],
            ButtonGlyph::Key("L1 / R1" | "L1+R1") => vec!["ps5/l1".into(), "ps5/r1".into()],
            g => {
                let s = glyph_sprite(style, g)?;
                let w = glyph_width(&s, d);
                self.push_sprite(&s, x, cy - d * 0.5, w, d, white);
                return Some(w);
            }
        };
        let mut cx = x;
        for n in names {
            let s = sprite(&n)?;
            let w = glyph_width(&s, d);
            self.push_sprite(&s, cx, cy - d * 0.5, w, d, white);
            cx += w + d * 0.08;
        }
        Some(cx - x - d * 0.08)
    }

    /// A keyboard prompt: a white pill with a dark label (the title's own
    /// prompt look). Returns the width drawn.
    pub fn push_title_button(&mut self, atlas: &GlyphAtlas, x: f32, cy: f32, d: f32, label: &str) -> f32 {
        let scale = title_button_text_scale(atlas, d, label);
        let tw = atlas.measure_width(label, scale);
        let w = (tw + d * 0.7).max(d);
        let white = Color::rgba(0.98, 0.98, 0.98, 1.0);
        self.push_polygon(atlas, &[round_rect_pts(x, cy - d * 0.5, w, d, d * 0.5)], white);
        self.push_text(atlas, x + (w - tw) * 0.5, cy - atlas.line_height * scale * 0.5, scale, Color::rgba(0.07, 0.06, 0.08, 1.0), label);
        w
    }
}

/// Width of a glyph sprite drawn `d` tall (the title's shoulder glyphs are wider than tall).
pub fn glyph_width(s: &Sprite, d: f32) -> f32 {
    if s.h > 0.0 { d * s.w / s.h } else { d }
}

/// Text scale inside a keyboard prompt button of diameter `d`: one letter
/// fills the disc, a word (Enter) is set smaller to fit a pill.
pub fn title_button_text_scale(atlas: &GlyphAtlas, d: f32, label: &str) -> f32 {
    let k = if label.chars().count() > 1 { 0.44 } else { 0.62 };
    d * k / atlas.pixel_height as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_control_has_a_distinct_anchor_inside_the_art_on_both_layouts() {
        for style in [ControllerStyle::Xbox, ControllerStyle::PlayStation] {
            let mut seen: Vec<(f32, f32)> = Vec::new();
            for id in ControlId::ALL {
                let p = anchor_norm(style, id);
                assert!((0.0..=1.0).contains(&p.0) && (0.0..=1.0).contains(&p.1), "{id:?} {p:?}");
                assert!(seen.iter().all(|q| (q.0 - p.0).abs() + (q.1 - p.1).abs() > 0.04), "{id:?} collides");
                seen.push(p);
            }
        }
    }

    #[test]
    fn xbox_has_offset_sticks_and_dualsense_symmetric_ones() {
        let xl = anchor_norm(ControllerStyle::Xbox, ControlId::LeftStick);
        let xr = anchor_norm(ControllerStyle::Xbox, ControlId::RightStick);
        assert!((xl.1 - xr.1).abs() > 0.15);
        let dl = anchor_norm(ControllerStyle::PlayStation, ControlId::LeftStick);
        let dr = anchor_norm(ControllerStyle::PlayStation, ControlId::RightStick);
        assert!((dl.1 - dr.1).abs() < 1e-6 && ((dl.0 + dr.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn art_rect_keeps_the_diagram_aspect() {
        let a = art_rect(DiagramRect { x: 0.0, y: 0.0, w: 800.0, h: 800.0 });
        assert!((a.w / a.h - ASPECT).abs() < 1e-4 && a.w <= 800.0);
    }

    #[test]
    fn glyphs_without_a_sheet_report_no_art_so_callers_fall_back() {
        let mut l = OverlayDrawList::new();
        // Other tests may install a sheet; either way a key label has none.
        assert!(l.push_glyph(ControllerStyle::Xbox, ButtonGlyph::Key("Enter"), 0.0, 0.0, 10.0).is_none());
    }
}
