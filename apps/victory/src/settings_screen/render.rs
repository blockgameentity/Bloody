//! Drawing of the settings screen into an [`OverlayDrawList`], styled after the
//! title's own LEGAL NOTICES / settings pages: a plum gradient replacing the
//! picture, a condensed upper-case heading, a left list whose focused entry is
//! a white fade with dark text, thin rules under entries, and prompts
//! bottom-right as `LABEL (button)`.

use victory_settings::{Category, MenuRowView, RowKind};
use victory_vulkan::overlay::{ButtonGlyph, Color, ControllerStyle, DiagramRect, Face, FontSource, GlyphAtlas, OverlayDrawList};

use super::layout::{Hit, Layout, Rect};
use super::{Focus, SettingsScreen};
use crate::keybinds_ui::KeybindsUi;
use crate::ux_polish::ActiveInputDevice;

const WHITE: Color = Color::rgba(1.0, 1.0, 1.0, 1.0);
const MUTED: Color = Color::rgba(1.0, 1.0, 1.0, 0.62);
const RULE: Color = Color::rgba(1.0, 1.0, 1.0, 0.2);
const INK: Color = Color::rgba(0.11, 0.08, 0.13, 1.0);
const PINK: Color = Color::rgba(0.86, 0.45, 0.72, 1.0);

/// What the renderer needs besides the screen's own state.
pub struct Frame<'a> {
    /// Every menu row, in `MenuController::rows` order.
    pub rows: &'a [MenuRowView],
    pub toast: Option<&'a str>,
    pub keybinds: &'a KeybindsUi,
    pub pressed_mask: u32,
    pub device: ActiveInputDevice,
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The plum wash the title paints behind its menus (corners sampled from its
/// LEGAL NOTICES page: dark bottom-left, pink top-right).
fn backdrop(u: f32, v: f32) -> Color {
    let tl = [83.0, 52.0, 90.0];
    let tr = [145.0, 81.0, 135.0];
    let bl = [62.0, 38.0, 75.0];
    let br = [100.0, 62.0, 106.0];
    let c = |i: usize| lerp(lerp(tl[i], tr[i], u), lerp(bl[i], br[i], u), v.powf(0.8)) / 255.0;
    Color::rgba(c(0), c(1), c(2), 1.0)
}

/// Left-to-right fade: opaque to `plateau` of the width, then down to `end_alpha`.
fn fade_rect(list: &mut OverlayDrawList, atlas: &GlyphAtlas, r: Rect, base: Color, plateau: f32, end_alpha: f32) {
    // Strips tile exactly (no overlap, which would double the alpha at seams);
    // about one per 6 px keeps the steps below what an 8-bit display shows.
    let steps = ((r.w / 6.0).round() as usize).clamp(8, 160);
    let edge = |i: usize| (r.x + r.w * i as f32 / steps as f32).round();
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let k = ((t - plateau) / (1.0 - plateau)).clamp(0.0, 1.0);
        let a = base.a * lerp(1.0, end_alpha, k * k * (3.0 - 2.0 * k));
        let (x0, x1) = (edge(i), edge(i + 1));
        list.push_rect(atlas, x0, r.y, x1 - x0, r.h, Color { a, ..base });
    }
}

/// Filled disc as horizontal strips (quads only).
fn disc(list: &mut OverlayDrawList, atlas: &GlyphAtlas, cx: f32, cy: f32, r: f32, color: Color) {
    let strips = (r * 2.0).ceil().max(6.0) as usize;
    let h = 2.0 * r / strips as f32;
    for i in 0..strips {
        let dy = -r + h * (i as f32 + 0.5);
        let half = (r * r - dy * dy).max(0.0).sqrt();
        list.push_rect(atlas, cx - half, cy - r + h * i as f32, half * 2.0, h + 0.5, color);
    }
}

/// `LABEL (button)` as the title writes a prompt, right edge at `right`.
/// Returns the left edge.
#[allow(clippy::too_many_arguments)]
fn prompt(list: &mut OverlayDrawList, atlas: &GlyphAtlas, style: ControllerStyle, right: f32, y: f32, h: f32, unit: f32, glyph: ButtonGlyph, label: &str) -> f32 {
    // The title's footer: condensed caps beside a glyph about as tall as the caps line (BACK (B)).
    let ts = unit * 0.9;
    let d = (unit * 34.0).round();
    let cy = y + h * 0.5;
    // Controller glyphs are real images; keys (and anything the sheet lacks)
    // are the title's white pill.
    let mut probe = OverlayDrawList::new();
    let bx = if let Some(w) = probe.push_glyph(style, glyph, 0.0, cy, d) {
        list.push_glyph(style, glyph, right - w, cy, d);
        right - w
    } else {
        let tw = atlas.measure_width(glyph.label(), victory_vulkan::overlay::controller_art::title_button_text_scale(atlas, d, glyph.label()));
        let bx = right - (tw + d * 0.7).max(d);
        list.push_title_button(atlas, bx, cy, d, glyph.label());
        bx
    };
    let lw = atlas.measure_width(label, ts);
    let lx = bx - unit * 10.0 - lw;
    list.push_text(atlas, lx, cy - atlas.line_height * ts * 0.5, ts, WHITE, label);
    lx
}

/// Scale of list entries and copy in the body face, relative to the layout unit.
const BODY: f32 = 0.92;

/// Offsets to draw a heading at: the built-in face is thin and is drawn twice; the title's
/// condensed face is already bold.
fn fake_bold(atlas: &GlyphAtlas, dx: f32) -> Vec<f32> {
    if matches!(atlas.source, FontSource::TitleUi(_)) { vec![0.0] } else { vec![0.0, dx] }
}

/// The selected entry: a white bar fading right, inside a hairline frame (the title's list).
fn selection(list: &mut OverlayDrawList, atlas: &GlyphAtlas, r: Rect, unit: f32) {
    let r = Rect { y: r.y + 1.0, h: r.h - 3.0, ..r };
    fade_rect(list, atlas, r, WHITE.with_a(0.97), 0.3, 0.3);
    let t = unit.round().max(1.0);
    let c = WHITE.with_a(0.45);
    list.push_rect(atlas, r.x, r.y, r.w, t, c);
    list.push_rect(atlas, r.x, r.bottom() - t, r.w, t, c);
    list.push_rect(atlas, r.right() - t, r.y + t, t, r.h - 2.0 * t, c);
}

fn title_case(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_string() + &c.as_str().to_ascii_lowercase()).unwrap_or_default()
}

fn category_help(c: Category) -> &'static str {
    match c {
        Category::Display => "Window mode, output size, V-Sync and HDR.",
        Category::Graphics => "World quality, ray tracing, DLSS and frame generation.",
        Category::Audio => "Audio output and mixing.",
        Category::Controls => "Rebind the keyboard and mouse, and see the controller layout.",
        Category::Performance => "Shader warm-up and loading behaviour.",
        Category::Advanced => "Startup behaviour, files and resets.",
    }
}

impl SettingsScreen {
    /// Draws the whole screen. Replaces the picture: everything is opaque.
    pub fn render(&mut self, atlas: &GlyphAtlas, viewport: (u32, u32), f: &Frame<'_>, list: &mut OverlayDrawList) {
        if viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        self.viewport = viewport;
        let idxs = self.rows_of(f.rows);
        let lay = self.layout(idxs.len());
        let u = lay.unit;
        let lh = atlas.line_height;
        let (w, h) = lay.viewport;

        // Backdrop: a grid of tinted cells (the quad has one colour each).
        let (nx, ny) = (40usize, 24usize);
        let (cw, ch) = (w / nx as f32, h / ny as f32);
        for j in 0..ny {
            for i in 0..nx {
                let c = backdrop((i as f32 + 0.5) / nx as f32, (j as f32 + 0.5) / ny as f32);
                list.push_rect(atlas, (i as f32 * cw).floor(), (j as f32 * ch).floor(), cw.ceil() + 1.0, ch.ceil() + 1.0, c);
            }
        }

        let hs = u * 1.7;
        for dx in fake_bold(atlas, u * 1.0) {
            list.push_text(atlas, lay.title.x + dx, lay.title.y + (lay.title.h - lh * hs) * 0.4, hs, WHITE, "PC SETTINGS");
        }

        self.draw_tabs(atlas, &lay, list);
        let cat = self.category();
        let pad = (w * 0.012).round();
        let hy = lay.heading.y + (lay.heading.h - lh * u * 1.15) * 0.3;
        for dx in fake_bold(atlas, u * 0.8) {
            list.push_text(atlas, lay.heading.x + dx, hy, u * 1.15, WHITE, cat.label());
        }
        let uy = lay.heading.bottom() - 4.0 * u;
        fade_rect(list, atlas, Rect { x: lay.heading.x, y: uy, w: lay.heading.w, h: (2.0 * u).max(1.0) }, PINK, 0.3, 0.0);

        let mut help = category_help(cat);
        if self.is_remapper() {
            let p = lay.page;
            let rect = DiagramRect { x: p.x, y: p.y, w: p.w, h: p.h };
            f.keybinds.render_in(atlas, rect, true, f.pressed_mask, f.device, list);
            if self.focus == Focus::Rows {
                help = "Pick a control, press Enter, then the key to bind. Tab swaps on a conflict.";
            }
        } else {
            self.draw_rows(atlas, &lay, f.rows, &idxs, pad, list);
            if self.focus == Focus::Rows
                && let Some(&g) = idxs.get(self.row)
            {
                help = f.rows[g].help;
            }
        }
        list.push_text_in(atlas, Face::Body, lay.help.x, lay.help.y + lay.help.h * 0.3, u * BODY * 0.85, MUTED, help);

        // Footer: prompts bottom-right, status text bottom-left.
        let mut right = lay.footer.right();
        let remap_rows = self.is_remapper() && self.focus == Focus::Rows;
        let pad_dev = f.device == ActiveInputDevice::Gamepad;
        let items: Vec<(ButtonGlyph, &str)> = if pad_dev {
            let ps = f.keybinds.effective_style() == ControllerStyle::PlayStation;
            let (a, b) = if ps { (ButtonGlyph::PsCross, ButtonGlyph::PsCircle) } else { (ButtonGlyph::A, ButtonGlyph::B) };
            let mut v = vec![(b, "BACK"), (a, if remap_rows { "REBIND" } else { "SELECT" })];
            if !remap_rows {
                v.push((ButtonGlyph::Key(if ps { "L1 / R1" } else { "LB / RB" }), "CATEGORY"));
            }
            v
        } else {
            let mut v = vec![(ButtonGlyph::Key("Esc"), "BACK"), (ButtonGlyph::Key("Enter"), if remap_rows { "REBIND" } else { "SELECT" })];
            if !remap_rows {
                v.push((ButtonGlyph::Key("Tab"), "CATEGORY"));
            }
            v
        };
        for (glyph, label) in items {
            right = prompt(list, atlas, f.keybinds.effective_style(), right, lay.footer.y, lay.footer.h, u, glyph, label) - u * 34.0;
        }
        if let Some(t) = f.toast {
            list.push_text(atlas, lay.footer.x, lay.footer.y + lay.footer.h * 0.25, u * 0.8, WHITE, t);
        }
    }

    fn draw_tabs(&self, atlas: &GlyphAtlas, lay: &Layout, list: &mut OverlayDrawList) {
        let u = lay.unit;
        for (i, r) in lay.tabs.iter().enumerate() {
            let current = i == self.cat;
            let hovered = self.hover == Some(Hit::Tab(i));
            let focused = current && self.focus == Focus::Tabs;
            let ts = u * BODY;
            let color = if focused {
                selection(list, atlas, *r, u);
                INK
            } else {
                if current {
                    fade_rect(list, atlas, Rect { y: r.y + 1.0, h: r.h - 3.0, ..*r }, WHITE.with_a(0.2), 0.3, 0.0);
                } else if hovered {
                    fade_rect(list, atlas, Rect { y: r.y + 1.0, h: r.h - 3.0, ..*r }, WHITE.with_a(0.1), 0.3, 0.0);
                }
                WHITE
            };
            list.push_text_in(atlas, Face::Body, r.x + r.w * 0.045, r.y + (r.h - atlas.line_height * ts) * 0.5, ts, color, &title_case(Category::ALL[i].label()));
            list.push_rect(atlas, r.x, r.bottom() - 1.0, r.w * 0.96, 1.0, RULE);
        }
    }

    fn draw_rows(&self, atlas: &GlyphAtlas, lay: &Layout, rows: &[MenuRowView], idxs: &[usize], pad: f32, list: &mut OverlayDrawList) {
        let u = lay.unit;
        let first = self.scroll.min(idxs.len().saturating_sub(lay.capacity));
        for (slot, r) in lay.rows.iter().enumerate() {
            let Some(&g) = idxs.get(first + slot) else { break };
            let row = &rows[g];
            let focused = self.focus == Focus::Rows && first + slot == self.row;
            let ts = u * BODY;
            let ty = r.y + (r.h - atlas.line_height * ts) * 0.5;
            let locked = row.read_only;
            if focused {
                selection(list, atlas, *r, u);
            }
            let base = if focused { INK } else if locked { MUTED } else { WHITE };
            list.push_text_in(atlas, Face::Body, r.x + pad, ty, ts, base, &row.label);
            let is_setting = matches!(row.kind, RowKind::Setting { .. });
            let value = match (&row.note, locked) {
                (Some(n), true) => n.as_str(),
                _ => row.value.as_str(),
            };
            let chev = u * 0.9;
            let mut rx = r.right() - pad;
            if is_setting && !locked && (focused || self.hover == Some(Hit::Row(slot))) {
                let cw = atlas.measure_width(">", chev);
                list.push_text(atlas, rx - cw, ty, chev, base, ">");
                rx -= cw + pad * 0.5;
            }
            let vw = atlas.measure_in(Face::Body, value, ts);
            let restart = row.badge == Some("Applies after restart") && is_setting;
            let vcol = if focused { INK } else if locked { MUTED } else { WHITE };
            list.push_text_in(atlas, Face::Body, rx - vw, ty, ts, vcol, value);
            let mut lx = rx - vw - pad * 0.5;
            if is_setting && !locked && (focused || self.hover == Some(Hit::Row(slot))) {
                let cw = atlas.measure_width("<", chev);
                list.push_text(atlas, lx - cw, ty, chev, base, "<");
                lx -= cw + pad * 0.5;
            }
            if restart {
                let tag = "RESTART";
                let tw = atlas.measure_width(tag, u * 0.62);
                list.push_text(atlas, lx - tw - pad * 0.5, ty + u * 4.0, u * 0.62, if focused { INK } else { PINK }, tag);
            }
            list.push_rect(atlas, r.x, r.bottom() - 1.0, r.w, 1.0, RULE);
        }
    }
}

trait WithAlpha {
    fn with_a(self, a: f32) -> Self;
}

impl WithAlpha for Color {
    fn with_a(self, a: f32) -> Self {
        Self { a, ..self }
    }
}
