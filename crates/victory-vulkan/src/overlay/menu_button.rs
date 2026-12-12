//! A front-end style menu button ("Video Settings"), drawn in the title's
//! own idiom (its LEGAL NOTICES "Next" button and list entries): at rest a
//! 2 px white frame around the label in the title's text face; focused or
//! hovered it is the title's selected entry, a white bar fading to the right
//! with dark text. The shortcut sits at the right edge as the title's own
//! glyph (LB RB) or its white key pill (O).

use super::controller_diagram::ControllerStyle;
use super::{ButtonGlyph, Color, Face, GlyphAtlas, OverlayDrawList, PromptHitRect, ui_scale};

/// Interaction state of a [`OverlayDrawList::push_menu_button`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonState {
    Normal,
    /// The mouse is over it.
    Hovered,
    /// Pad / keyboard users: the entry the shortcut targets, drawn as a
    /// highlighted entry with a hint badge.
    Focused,
    /// The mouse button went down on it.
    Pressed,
}

/// Where a menu button sits: the left margin, at a fraction of the height
/// (a menu entry's natural slot: the front-end's lists hang off the left).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ButtonSlot {
    /// Top edge as a fraction of the viewport height.
    pub top: f32,
}

const TEXT_DARK: Color = Color::rgba(0.11, 0.08, 0.13, 1.0);
const WHITE: Color = Color::rgba(1.0, 1.0, 1.0, 1.0);

impl OverlayDrawList {
    /// Draws the button and returns its clickable rectangle.
    pub fn push_menu_button(
        &mut self,
        atlas: &GlyphAtlas,
        viewport: (u32, u32),
        slot: ButtonSlot,
        label: &str,
        hint: ButtonGlyph,
        state: ButtonState,
    ) -> PromptHitRect {
        if viewport.0 == 0 || viewport.1 == 0 {
            return PromptHitRect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 };
        }
        let scale = ui_scale(viewport);
        let text_scale = scale * 0.95;
        let pad_x = 18.0 * scale;
        let h = (64.0 * scale).round();
        let d = (30.0 * scale).round();
        let hint_w = self.measure_hint(atlas, hint, d);
        let text_w = atlas.measure_in(Face::Body, label, text_scale);
        let w = (pad_x * 2.0 + text_w + 24.0 * scale + hint_w).max(440.0 * scale).round();
        let x = (32.0 * scale).round().max((viewport.0 as f32 * 0.017).round());
        let y = (viewport.1 as f32 * slot.top).round().min(viewport.1 as f32 - h - 8.0 * scale);
        let t = (2.0 * scale).round().max(1.0);

        let lit = matches!(state, ButtonState::Hovered | ButtonState::Focused);
        let text = match state {
            ButtonState::Normal => WHITE,
            _ => TEXT_DARK,
        };
        match state {
            // A faint shade keeps the frame readable on a bright picture.
            ButtonState::Normal => self.push_rect(atlas, x, y, w, h, Color::rgba(0.0, 0.0, 0.0, 0.28)),
            ButtonState::Pressed => self.push_rect(atlas, x, y, w, h, Color::rgba(0.8, 0.78, 0.82, 0.96)),
            _ => fade(self, atlas, x, y, w, h, if state == ButtonState::Focused { 0.3 } else { 0.55 }),
        }
        let frame = if lit { WHITE.with_alpha(0.55) } else { WHITE };
        self.push_rect(atlas, x, y, w, t, frame);
        self.push_rect(atlas, x, y + h - t, w, t, frame);
        self.push_rect(atlas, x, y + t, t, h - 2.0 * t, frame);
        self.push_rect(atlas, x + w - t, y + t, t, h - 2.0 * t, frame);
        let ty = y + (h - atlas.line_height * text_scale) * 0.5;
        self.push_text_in(atlas, Face::Body, x + pad_x, ty, text_scale, text, label);
        self.push_hint(atlas, hint, x + w - pad_x - hint_w, y + h * 0.5, d);
        PromptHitRect { x, y, w, h }
    }

    fn measure_hint(&self, atlas: &GlyphAtlas, hint: ButtonGlyph, d: f32) -> f32 {
        let mut probe = OverlayDrawList::new();
        probe
            .push_glyph(ControllerStyle::Xbox, hint, 0.0, 0.0, d)
            .unwrap_or_else(|| probe.push_title_button(atlas, 0.0, 0.0, d, hint.label()))
    }

    fn push_hint(&mut self, atlas: &GlyphAtlas, hint: ButtonGlyph, x: f32, cy: f32, d: f32) {
        if self.push_glyph(ControllerStyle::Xbox, hint, x, cy, d).is_none() {
            self.push_title_button(atlas, x, cy, d, hint.label());
        }
    }
}

/// The title's selected-entry bar: opaque white on the left, fading to `end` alpha on the right.
fn fade(list: &mut OverlayDrawList, atlas: &GlyphAtlas, x: f32, y: f32, w: f32, h: f32, end: f32) {
    let steps = ((w / 6.0).round() as usize).clamp(8, 160);
    let edge = |i: usize| (x + w * i as f32 / steps as f32).round();
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let k = ((t - 0.3) / 0.7).clamp(0.0, 1.0);
        let a = 0.97 * (1.0 + (end - 1.0) * k * k * (3.0 - 2.0 * k));
        let (x0, x1) = (edge(i), edge(i + 1));
        list.push_rect(atlas, x0, y, x1 - x0, h, WHITE.with_alpha(a));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_is_a_wide_bar_inside_the_viewport_for_every_state() {
        let atlas = GlyphAtlas::build_default();
        for vp in [(1280, 720), (1920, 1080), (3840, 2160)] {
            for st in [ButtonState::Normal, ButtonState::Hovered, ButtonState::Focused, ButtonState::Pressed] {
                let mut list = OverlayDrawList::new();
                let r = list.push_menu_button(
                    &atlas,
                    vp,
                    ButtonSlot { top: 0.62 },
                    "Video Settings",
                    ButtonGlyph::Key("O"),
                    st,
                );
                assert!(r.w > r.h * 3.0, "{vp:?} {st:?}: a bar, not a toast");
                assert!(r.x >= 0.0 && r.x + r.w <= vp.0 as f32);
                assert!(r.y >= 0.0 && r.y + r.h <= vp.1 as f32);
                assert!(!list.is_empty());
            }
        }
    }

    #[test]
    fn hover_changes_the_fill_and_zero_viewport_draws_nothing() {
        let atlas = GlyphAtlas::build_default();
        let slot = ButtonSlot { top: 0.5 };
        let mut a = OverlayDrawList::new();
        let mut b = OverlayDrawList::new();
        a.push_menu_button(&atlas, (1920, 1080), slot, "Video Settings", ButtonGlyph::Key("O"), ButtonState::Normal);
        b.push_menu_button(&atlas, (1920, 1080), slot, "Video Settings", ButtonGlyph::Key("O"), ButtonState::Hovered);
        assert_ne!(a.quads.len(), b.quads.len(), "hover drops the border quads");
        let mut z = OverlayDrawList::new();
        let r = z.push_menu_button(&atlas, (0, 0), slot, "x", ButtonGlyph::Key("O"), ButtonState::Normal);
        assert!(z.is_empty() && r.w == 0.0);
    }
}
