//! A front-end style menu button ("Video Settings"), drawn in the title's
//! own idiom: a flat bar that is dark with a thin light border at rest and
//! turns solid white with dark text when hovered or focused, like the
//! highlighted entry of the title's menus.

use super::{ButtonGlyph, Color, GlyphAtlas, OverlayDrawList, PromptHitRect, ui_scale};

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

const TEXT_DARK: Color = Color::rgba(0.07, 0.07, 0.09, 1.0);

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
        let text_scale = scale * 1.0;
        let pad_x = 22.0 * scale;
        let hint_scale = scale * 0.7;
        let text_w = atlas.measure_width(label, text_scale);
        let hint_w = atlas.measure_width(hint.label(), hint_scale * 0.82) + 16.0 * hint_scale;
        let w = (pad_x * 2.0 + text_w + 28.0 * scale + hint_w).max(280.0 * scale).round();
        let h = (atlas.line_height * text_scale + 22.0 * scale).round();
        let x = (56.0 * scale).round();
        let y = (viewport.1 as f32 * slot.top).round().min(viewport.1 as f32 - h - 8.0 * scale);

        let (fill, text, border) = match state {
            ButtonState::Normal => (
                Color::rgba(0.04, 0.04, 0.06, 0.74),
                Color::TEXT,
                Some(Color::rgba(0.96, 0.96, 0.98, 0.55)),
            ),
            ButtonState::Hovered => (Color::rgba(0.96, 0.96, 0.98, 0.95), TEXT_DARK, None),
            ButtonState::Focused => (
                Color::rgba(0.04, 0.04, 0.06, 0.82),
                Color::TEXT,
                Some(Color::rgba(0.96, 0.96, 0.98, 0.95)),
            ),
            ButtonState::Pressed => (Color::rgba(0.78, 0.78, 0.82, 0.95), TEXT_DARK, None),
        };
        self.push_rect(atlas, x, y, w, h, fill);
        if let Some(b) = border {
            let t = if state == ButtonState::Focused { 3.0 * scale } else { 2.0 * scale }.round().max(1.0);
            self.push_rect(atlas, x, y, w, t, b);
            self.push_rect(atlas, x, y + h - t, w, t, b);
            self.push_rect(atlas, x, y, t, h, b);
            self.push_rect(atlas, x + w - t, y, t, h, b);
        }
        self.push_text(atlas, x + pad_x, y + (h - atlas.line_height * text_scale) * 0.5, text_scale, text, label);
        let hint_h = (atlas.line_height * hint_scale * 0.92).round();
        let hx = x + w - pad_x * 0.75 - hint_w;
        self.push_button(atlas, hx, y + (h - hint_h) * 0.5, hint_scale, hint);
        PromptHitRect { x, y, w, h }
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
