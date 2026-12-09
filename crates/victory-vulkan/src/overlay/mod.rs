//! Portable 2D overlay draw list, layout primitives, and button glyphs.
//!
//! **Rule 2 (Zero overhead):** When an [`OverlayDrawList`] is empty, the
//! presenter records zero Vulkan commands, uploads zero bytes, allocates zero
//! buffers, and never initializes the overlay pipeline or glyph atlas.

pub mod atlas;
pub mod controller_art;
pub mod controller_diagram;
pub mod shapes;
pub mod sprites;
pub use sprites::{Sprite, SpriteImage, SpriteSheet, install_sprites, installed_sheet, sprite};
pub mod font_ttf;
pub mod glyphs;
pub mod swf_font;
pub mod swf_raster;
pub mod title_font;

use std::sync::Arc;

use parking_lot::RwLock;

pub use atlas::{DEFAULT_PIXEL_HEIGHT, FontSource, GlyphAtlas, GlyphMetrics};
pub use controller_diagram::{
    ControlId, ControllerDiagramState, ControllerStyle, DiagramRect, control_anchor,
    detect_controller_style, pill_rect,
};

/// Linear/sRGB RGBA colour for overlay quads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub fn rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: f32::from(r) / 255.0,
            g: f32::from(g) / 255.0,
            b: f32::from(b) / 255.0,
            a: f32::from(a) / 255.0,
        }
    }

    pub const PANEL_BG: Self = Self::rgba(0.06, 0.07, 0.09, 0.86);
    pub const ROW_SELECTED: Self = Self::rgba(0.95, 0.95, 0.97, 0.16);
    pub const ACCENT: Self = Self::rgba(0.94, 0.42, 0.62, 1.0);
    pub const TEXT: Self = Self::rgba(0.96, 0.96, 0.98, 1.0);
    pub const MUTED: Self = Self::rgba(0.66, 0.68, 0.74, 1.0);
    pub const BADGE_BG: Self = Self::rgba(0.96, 0.96, 0.98, 0.22);
    pub const TOAST_BG: Self = Self::rgba(0.14, 0.08, 0.10, 0.92);
}

/// One axis-aligned textured quad in window pixel coordinates (top-left origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub color: Color,
}

/// Controller and keyboard button glyph descriptors for menu footers & prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonGlyph {
    A,
    B,
    X,
    Y,
    PsCross,
    PsCircle,
    PsSquare,
    PsTriangle,
    Menu,
    View,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    Key(&'static str),
}

impl ButtonGlyph {
    /// Short label drawn inside the button badge.
    pub fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
            Self::PsCross => "X",
            Self::PsCircle => "O",
            Self::PsSquare => "[]",
            Self::PsTriangle => "^",
            Self::Menu => "MENU",
            Self::View => "VIEW",
            Self::DpadUp => "UP",
            Self::DpadDown => "DN",
            Self::DpadLeft => "LT",
            Self::DpadRight => "RT",
            Self::Key(k) => k,
        }
    }

    /// Accent colour for Xbox / PlayStation face buttons, neutral badge for others.
    pub fn tint(self) -> Color {
        match self {
            Self::A => Color::rgba(0.24, 0.78, 0.36, 0.92),
            Self::B => Color::rgba(0.86, 0.26, 0.28, 0.92),
            Self::X => Color::rgba(0.24, 0.56, 0.92, 0.92),
            Self::Y => Color::rgba(0.94, 0.76, 0.20, 0.92),
            Self::PsCross => Color::rgba(0.28, 0.58, 0.96, 0.95),
            Self::PsCircle => Color::rgba(0.92, 0.30, 0.34, 0.95),
            Self::PsSquare => Color::rgba(0.92, 0.44, 0.72, 0.95),
            Self::PsTriangle => Color::rgba(0.22, 0.80, 0.54, 0.95),
            _ => Color::BADGE_BG,
        }
    }
}

/// Screen-space bounding rectangle of an interactive overlay prompt button,
/// used for mouse hover and click hit-testing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptHitRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl PromptHitRect {
    /// Returns `true` when `(px, py)` lies inside this rectangle.
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

/// One settings row rendered in [`OverlayDrawList::push_menu_panel`].
#[derive(Clone, Debug)]
pub struct MenuRowView<'a> {
    pub label: &'a str,
    pub value: &'a str,
    pub selected: bool,
    pub disabled_reason: Option<&'a str>,
    pub pending_restart: bool,
}

/// Left-column settings menu layout ready to plug into `victory-settings`.
#[derive(Clone, Debug)]
pub struct MenuPanel<'a> {
    pub title: &'a str,
    pub rows: &'a [MenuRowView<'a>],
    pub footer: &'a [(ButtonGlyph, &'a str)],
    pub toast: Option<&'a str>,
}

/// A frame's batched 2D overlay geometry. Empty means hidden (zero GPU work).
#[derive(Clone, Debug, Default)]
pub struct OverlayDrawList {
    pub quads: Vec<Quad>,
}

impl OverlayDrawList {
    pub fn new() -> Self {
        Self { quads: Vec::new() }
    }

    /// Rule 2 gate: when `true`, the presenter emits zero commands and allocates nothing.
    pub fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }

    /// Appends a solid coloured rectangle using the atlas's solid white texel.
    pub fn push_rect(&mut self, atlas: &GlyphAtlas, x: f32, y: f32, w: f32, h: f32, color: Color) {
        if w <= 0.0 || h <= 0.0 || color.a <= 0.0 {
            return;
        }
        let (u, v) = atlas.white_uv;
        self.quads.push(Quad {
            x,
            y,
            w,
            h,
            u0: u,
            v0: v,
            u1: u,
            v1: v,
            color,
        });
    }

    /// Appends textured glyph quads for `text` with top-left baseline at `(x, y)`.
    /// Returns the total horizontal advance in pixels.
    pub fn push_text(
        &mut self,
        atlas: &GlyphAtlas,
        x: f32,
        y: f32,
        scale: f32,
        color: Color,
        text: &str,
    ) -> f32 {
        let mut cursor = x;
        for ch in text.chars() {
            let g = atlas.glyph(ch);
            if g.width > 0.0 && g.height > 0.0 {
                self.quads.push(Quad {
                    x: (cursor + g.bearing_x * scale).round(),
                    y: (y + (atlas.line_height - g.bearing_y) * scale * 0.25).round(),
                    w: g.width * scale,
                    h: g.height * scale,
                    u0: g.u0,
                    v0: g.v0,
                    u1: g.u1,
                    v1: g.v1,
                    color,
                });
            }
            cursor += g.advance * scale;
        }
        cursor - x
    }

    /// Draws a controller or keyboard button badge `(A)`, `(B)`, `(MENU)`, `[F1]`
    /// and returns its total pixel width.
    pub fn push_button(
        &mut self,
        atlas: &GlyphAtlas,
        x: f32,
        y: f32,
        scale: f32,
        glyph: ButtonGlyph,
    ) -> f32 {
        let label = glyph.label();
        let pad_x = (8.0 * scale).round();
        let text_w = atlas.measure_width(label, scale * 0.82);
        let box_w = (text_w + pad_x * 2.0).max(24.0 * scale);
        let box_h = (atlas.line_height * scale * 0.92).round();
        self.push_rect(atlas, x, y, box_w, box_h, glyph.tint());
        self.push_text(
            atlas,
            x + (box_w - text_w) * 0.5,
            y + 2.0 * scale,
            scale * 0.82,
            Color::TEXT,
            label,
        );
        box_w
    }

    /// Draws a single unobtrusive bottom-right status line (for Track 4/5).
    pub fn push_status_line(&mut self, atlas: &GlyphAtlas, viewport: (u32, u32), text: &str) {
        if text.is_empty() || viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let pad_x = 14.0 * scale;
        let pad_y = 8.0 * scale;
        let margin = 20.0 * scale;
        let tw = atlas.measure_width(text, scale * 0.85);
        let th = atlas.line_height * scale * 0.85;
        let w = tw + pad_x * 2.0;
        let h = th + pad_y * 2.0;
        let x = (viewport.0 as f32 - w - margin).max(margin);
        let y = (viewport.1 as f32 - h - margin).max(margin);
        self.push_rect(atlas, x, y, w, h, Color::PANEL_BG);
        self.push_text(atlas, x + pad_x, y + pad_y, scale * 0.85, Color::TEXT, text);
    }

    /// Draws the left-column settings menu panel (ready for `victory-settings`).
    pub fn push_menu_panel(&mut self, atlas: &GlyphAtlas, viewport: (u32, u32), panel: &MenuPanel<'_>) {
        if viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let margin = 32.0 * scale;
        let panel_w = (520.0 * scale).min(viewport.0 as f32 - margin * 2.0);
        let row_h = (40.0 * scale).round();
        let header_h = (56.0 * scale).round();
        let footer_h = (48.0 * scale).round();
        let panel_h = (header_h + row_h * panel.rows.len() as f32 + footer_h + 16.0 * scale)
            .min(viewport.1 as f32 - margin * 2.0);

        self.push_rect(atlas, margin, margin, panel_w, panel_h, Color::PANEL_BG);
        self.push_rect(atlas, margin, margin, panel_w, 3.0 * scale, Color::ACCENT);
        self.push_text(
            atlas,
            margin + 20.0 * scale,
            margin + 14.0 * scale,
            scale * 1.05,
            Color::TEXT,
            panel.title,
        );

        let mut y = margin + header_h;
        for row in panel.rows {
            if y + row_h > margin + panel_h - footer_h {
                break;
            }
            if row.selected {
                self.push_rect(
                    atlas,
                    margin + 8.0 * scale,
                    y,
                    panel_w - 16.0 * scale,
                    row_h - 4.0 * scale,
                    Color::ROW_SELECTED,
                );
                self.push_rect(
                    atlas,
                    margin + 8.0 * scale,
                    y,
                    4.0 * scale,
                    row_h - 4.0 * scale,
                    Color::ACCENT,
                );
            }
            let text_col = if row.disabled_reason.is_some() {
                Color::MUTED
            } else {
                Color::TEXT
            };
            self.push_text(atlas, margin + 22.0 * scale, y + 6.0 * scale, scale * 0.88, text_col, row.label);
            let right_text = row.disabled_reason.unwrap_or(row.value);
            let rw = atlas.measure_width(right_text, scale * 0.88);
            self.push_text(
                atlas,
                margin + panel_w - 22.0 * scale - rw,
                y + 6.0 * scale,
                scale * 0.88,
                if row.pending_restart { Color::ACCENT } else { text_col },
                right_text,
            );
            y += row_h;
        }

        let mut fx = margin + 20.0 * scale;
        let fy = margin + panel_h - footer_h + 10.0 * scale;
        for &(glyph, hint) in panel.footer {
            let bw = self.push_button(atlas, fx, fy, scale * 0.85, glyph);
            fx += bw + 8.0 * scale;
            let hw = self.push_text(atlas, fx, fy + 2.0 * scale, scale * 0.80, Color::MUTED, hint);
            fx += hw + 18.0 * scale;
        }

        if let Some(toast) = panel.toast {
            let ty = margin + panel_h + 12.0 * scale;
            let tw = atlas.measure_width(toast, scale * 0.85) + 28.0 * scale;
            self.push_rect(atlas, margin, ty, tw.min(panel_w), 36.0 * scale, Color::TOAST_BG);
            self.push_text(atlas, margin + 14.0 * scale, ty + 6.0 * scale, scale * 0.85, Color::ACCENT, toast);
        }
    }

    /// Draws a subtle, native-style bottom prompt bar entry (e.g. `[O] PC Settings`
    /// or `(LB+RB) PC Settings`) for the title screen or in-game pause menu,
    /// returning its clickable screen-space hit rectangle.
    pub fn push_native_settings_prompt(
        &mut self,
        atlas: &GlyphAtlas,
        viewport: (u32, u32),
        glyph: ButtonGlyph,
        label: &str,
        hovered: bool,
    ) -> PromptHitRect {
        if viewport.0 == 0 || viewport.1 == 0 {
            return PromptHitRect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 };
        }
        let scale = ui_scale(viewport);
        let pad_x = 14.0 * scale;
        let pad_y = 8.0 * scale;
        let glyph_scale = scale * 0.85;
        let text_scale = scale * 0.88;
        let glyph_w = atlas.measure_width(glyph.label(), glyph_scale * 0.85) + 14.0 * glyph_scale;
        let gap = 10.0 * scale;
        let text_w = atlas.measure_width(label, text_scale);
        let w = (pad_x * 2.0 + glyph_w + gap + text_w).round();
        let h = (atlas.line_height * text_scale + pad_y * 2.0).round();
        let margin_x = 32.0 * scale;
        let margin_y = 26.0 * scale;
        let x = margin_x;
        let y = (viewport.1 as f32 - h - margin_y).max(margin_y);

        let bg = if hovered {
            Color::rgba(0.16, 0.17, 0.22, 0.94)
        } else {
            Color::TOAST_BG
        };
        self.push_rect(atlas, x, y, w, h, bg);
        let accent = if hovered {
            Color::ACCENT
        } else {
            Color::rgba(0.95, 0.96, 0.98, 0.28)
        };
        self.push_rect(atlas, x, y, 3.0 * scale, h, accent);
        let bx = x + pad_x;
        let by = y + pad_y - 1.0 * scale;
        let drawn_bw = self.push_button(atlas, bx, by, glyph_scale, glyph);
        self.push_text(
            atlas,
            bx + drawn_bw + gap,
            y + pad_y + 1.0 * scale,
            text_scale,
            Color::TEXT,
            label,
        );
        PromptHitRect { x, y, w, h }
    }

    /// Built-in spike overlay for `VICTORY_OVERLAY_TEST=1` (Step 1 verification).
    pub fn test_spike(atlas: &GlyphAtlas, viewport: (u32, u32)) -> Self {
        let mut list = Self::new();
        let rows = [
            MenuRowView {
                label: "V-Sync",
                value: "Off (Uncapped)",
                selected: true,
                disabled_reason: None,
                pending_restart: false,
            },
            MenuRowView {
                label: "Overlay Plane",
                value: "Zero-Overhead Spike",
                selected: false,
                disabled_reason: None,
                pending_restart: false,
            },
        ];
        let footer = [
            (ButtonGlyph::A, "Select"),
            (ButtonGlyph::B, "Close"),
            (ButtonGlyph::Key("ESC"), "Close"),
        ];
        list.push_menu_panel(
            atlas,
            viewport,
            &MenuPanel {
                title: "OVERLAY TEST",
                rows: &rows,
                footer: &footer,
                toast: None,
            },
        );
        list
    }
}

/// Scales UI elements cleanly between 720p, 1080p, and 4K viewports.
pub fn ui_scale(viewport: (u32, u32)) -> f32 {
    (viewport.1 as f32 / 1080.0).clamp(0.75, 2.0)
}

/// Callback hook allowing higher layers (`victory-settings`, status lines) to
/// supply per-frame overlay geometry to the window presenter.
pub type OverlayProvider = Arc<dyn Fn(&GlyphAtlas, (u32, u32)) -> OverlayDrawList + Send + Sync>;

static PROVIDER: RwLock<Option<OverlayProvider>> = RwLock::new(None);

/// Installs (or clears) the global overlay provider consulted on windowed presents.
pub fn install_provider(provider: Option<OverlayProvider>) {
    *PROVIDER.write() = provider;
}

/// Whether an overlay provider is currently installed.
pub fn has_provider() -> bool {
    PROVIDER.read().is_some()
}

/// Evaluates the installed overlay provider, returning `None` when none is
/// installed or when the produced draw list is empty (Rule 2).
pub fn build_from_provider(atlas: &GlyphAtlas, viewport: (u32, u32)) -> Option<OverlayDrawList> {
    let provider = PROVIDER.read().clone()?;
    let list = provider(atlas, viewport);
    (!list.is_empty()).then_some(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_draw_list_reports_empty_and_test_spike_emits_quads() {
        let empty = OverlayDrawList::new();
        assert!(empty.is_empty());

        let atlas = GlyphAtlas::build_default();
        let spike = OverlayDrawList::test_spike(&atlas, (1920, 1080));
        assert!(!spike.is_empty());
        assert!(spike.quads.len() > 40);
        for q in &spike.quads {
            assert!(q.w > 0.0 && q.h > 0.0);
            assert!(q.u0 >= 0.0 && q.u1 <= 1.0);
            assert!(q.v0 >= 0.0 && q.v1 <= 1.0);
        }
    }

    #[test]
    fn button_glyph_labels_and_status_line_stay_in_viewport() {
        let atlas = GlyphAtlas::build_default();
        let mut list = OverlayDrawList::new();
        assert_eq!(ButtonGlyph::A.label(), "A");
        assert_eq!(ButtonGlyph::Menu.label(), "MENU");
        assert_eq!(ButtonGlyph::Key("F1").label(), "F1");
        list.push_status_line(&atlas, (1280, 720), "Warming shaders 42/120");
        assert!(!list.is_empty());
        let bg = list.quads[0];
        assert!(bg.x >= 0.0 && bg.x + bg.w <= 1280.0);
        assert!(bg.y >= 0.0 && bg.y + bg.h <= 720.0);
    }
}
