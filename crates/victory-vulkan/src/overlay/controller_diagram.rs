//! Live interactive Xbox / PlayStation controller remapping diagram for the 2D overlay.

use super::{Color, GlyphAtlas, OverlayDrawList, callouts};

/// Visual controller layout style for the interactive diagram.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControllerStyle {
    #[default]
    Xbox,
    PlayStation,
}

impl ControllerStyle {
    pub fn title(self) -> &'static str {
        match self {
            Self::Xbox => "XBOX",
            Self::PlayStation => "PLAYSTATION",
        }
    }
}

/// Detects Xbox vs PlayStation controller layout from device name and optional USB vendor ID.
pub fn detect_controller_style(name: &str, vendor_id: Option<u16>) -> ControllerStyle {
    if vendor_id == Some(0x054C) {
        return ControllerStyle::PlayStation;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("dualsense")
        || lower.contains("dualshock")
        || lower.contains("playstation")
        || lower.contains("ps4")
        || lower.contains("ps5")
        || lower.contains("sony")
    {
        ControllerStyle::PlayStation
    } else {
        ControllerStyle::Xbox
    }
}

/// Logical console control displayed on the controller diagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControlId {
    A, B, X, Y,
    LeftBumper, RightBumper, LeftTrigger, RightTrigger,
    LeftStick, RightStick,
    DpadUp, DpadDown, DpadLeft, DpadRight,
    Start, Back,
}

impl ControlId {
    pub const ALL: [Self; 16] = [
        Self::LeftTrigger, Self::LeftBumper, Self::Back, Self::LeftStick,
        Self::DpadUp, Self::DpadLeft, Self::DpadRight, Self::DpadDown,
        Self::RightTrigger, Self::RightBumper, Self::Start, Self::Y,
        Self::X, Self::B, Self::A, Self::RightStick,
    ];

    /// Bitmask matching `victory_input::bits` plus triggers (`0x0400` / `0x0800`).
    pub const fn bit(self) -> u32 {
        match self {
            Self::DpadUp => 0x0001,
            Self::DpadDown => 0x0002,
            Self::DpadLeft => 0x0004,
            Self::DpadRight => 0x0008,
            Self::Start => 0x0010,
            Self::Back => 0x0020,
            Self::LeftStick => 0x0040,
            Self::RightStick => 0x0080,
            Self::LeftBumper => 0x0100,
            Self::RightBumper => 0x0200,
            Self::LeftTrigger => 0x0400,
            Self::RightTrigger => 0x0800,
            Self::A => 0x1000,
            Self::B => 0x2000,
            Self::X => 0x4000,
            Self::Y => 0x8000,
        }
    }

    pub const fn label(self, style: ControllerStyle) -> &'static str {
        match (style, self) {
            (ControllerStyle::Xbox, Self::A) => "A",
            (ControllerStyle::Xbox, Self::B) => "B",
            (ControllerStyle::Xbox, Self::X) => "X",
            (ControllerStyle::Xbox, Self::Y) => "Y",
            (ControllerStyle::Xbox, Self::LeftBumper) => "LB",
            (ControllerStyle::Xbox, Self::RightBumper) => "RB",
            (ControllerStyle::Xbox, Self::LeftTrigger) => "LT",
            (ControllerStyle::Xbox, Self::RightTrigger) => "RT",
            (ControllerStyle::Xbox, Self::LeftStick) => "LS",
            (ControllerStyle::Xbox, Self::RightStick) => "RS",
            (ControllerStyle::Xbox, Self::Start) => "Menu",
            (ControllerStyle::Xbox, Self::Back) => "View",
            (ControllerStyle::PlayStation, Self::A) => "Cross",
            (ControllerStyle::PlayStation, Self::B) => "Circle",
            (ControllerStyle::PlayStation, Self::X) => "Square",
            (ControllerStyle::PlayStation, Self::Y) => "Triangle",
            (ControllerStyle::PlayStation, Self::LeftBumper) => "L1",
            (ControllerStyle::PlayStation, Self::RightBumper) => "R1",
            (ControllerStyle::PlayStation, Self::LeftTrigger) => "L2",
            (ControllerStyle::PlayStation, Self::RightTrigger) => "R2",
            (ControllerStyle::PlayStation, Self::LeftStick) => "L3",
            (ControllerStyle::PlayStation, Self::RightStick) => "R3",
            (ControllerStyle::PlayStation, Self::Start) => "Options",
            (ControllerStyle::PlayStation, Self::Back) => "Share",
            (_, Self::DpadUp) => "D-Up",
            (_, Self::DpadDown) => "D-Down",
            (_, Self::DpadLeft) => "D-Left",
            (_, Self::DpadRight) => "D-Right",
        }
    }

    pub const fn short_glyph(self, style: ControllerStyle) -> &'static str {
        match (style, self) {
            (ControllerStyle::PlayStation, Self::A) => "X",
            (ControllerStyle::PlayStation, Self::B) => "O",
            (ControllerStyle::PlayStation, Self::X) => "[]",
            (ControllerStyle::PlayStation, Self::Y) => "^",
            _ => self.label(style),
        }
    }

    pub fn fill_color(self, style: ControllerStyle) -> Color {
        match (style, self) {
            (ControllerStyle::Xbox, Self::A) => Color::rgba(0.24, 0.78, 0.36, 0.95),
            (ControllerStyle::Xbox, Self::B) => Color::rgba(0.86, 0.26, 0.28, 0.95),
            (ControllerStyle::Xbox, Self::X) => Color::rgba(0.24, 0.56, 0.92, 0.95),
            (ControllerStyle::Xbox, Self::Y) => Color::rgba(0.94, 0.76, 0.20, 0.95),
            (ControllerStyle::PlayStation, Self::A) => Color::rgba(0.28, 0.58, 0.96, 0.95),
            (ControllerStyle::PlayStation, Self::B) => Color::rgba(0.92, 0.30, 0.34, 0.95),
            (ControllerStyle::PlayStation, Self::X) => Color::rgba(0.92, 0.44, 0.72, 0.95),
            (ControllerStyle::PlayStation, Self::Y) => Color::rgba(0.22, 0.80, 0.54, 0.95),
            _ => Color::rgba(0.24, 0.26, 0.32, 0.95),
        }
    }
}

/// Rectangle in window pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagramRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Live state rendered by [`OverlayDrawList::push_controller_diagram`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ControllerDiagramState {
    pub style: ControllerStyle,
    pub selected: Option<ControlId>,
    pub pressed_mask: u32,
    pub listening_for_rebind: bool,
    pub conflict: Option<ControlId>,
    pub bindings: Vec<(ControlId, String)>,
    /// Draw no panel shell or header: the page around it supplies them.
    pub bare: bool,
}

/// Callout row of control `id` inside the diagram drawn in `rect` (hit-testing).
pub fn pill_rect(rect: DiagramRect, style: ControllerStyle, id: ControlId) -> DiagramRect {
    let i = ControlId::ALL.iter().position(|c| *c == id).unwrap_or(0);
    callouts::rows(rect, style)[i]
}

impl ControllerDiagramState {
    pub fn binding_for(&self, id: ControlId) -> &str {
        self.bindings
            .iter()
            .find(|(cid, _)| *cid == id)
            .map_or("Unbound", |(_, k)| k.as_str())
    }
}

/// Returns the center `(x, y)` of control `id` inside `body`.
pub fn control_anchor(style: ControllerStyle, body: DiagramRect, id: ControlId) -> (f32, f32) {
    let art = super::controller_art::art_rect(body);
    let (nx, ny) = super::controller_art::anchor_norm(style, id);
    (art.x + art.w * nx, art.y + art.h * ny)
}

impl OverlayDrawList {
    /// Renders the controller with live callouts (the title's glyph and the
    /// bound key per control), pressed-button highlights, the rebind prompt
    /// and conflicts in amber.
    pub fn push_controller_diagram(&mut self, atlas: &GlyphAtlas, rect: DiagramRect, state: &ControllerDiagramState) {
        if rect.w <= 0.0 || rect.h <= 0.0 {
            return;
        }
        let scale = callouts::diagram_scale(rect);
        if !state.bare {
            self.push_rect(atlas, rect.x, rect.y, rect.w, rect.h, Color::PANEL_BG);
            self.push_rect(atlas, rect.x, rect.y, rect.w, 3.0 * scale, Color::ACCENT);
            let header = format!("CONTROLLER & KEYBINDS · {}", state.style.title());
            self.push_text(atlas, rect.x + 18.0 * scale, rect.y + 12.0 * scale, scale * 0.95, Color::TEXT, &header);
        }
        let body = callouts::diagram_body(rect);
        let art = super::controller_art::art_rect(body);
        super::controller_art::push_pad_body(self, atlas, art, state.style);
        for id in ControlId::ALL {
            let Some(col) = callouts::accent(state, id) else { continue };
            let (ax, ay) = control_anchor(state.style, body, id);
            let ring_r = match id {
                ControlId::LeftStick | ControlId::RightStick => art.w * 0.075,
                ControlId::LeftTrigger | ControlId::RightTrigger | ControlId::LeftBumper | ControlId::RightBumper => art.w * 0.06,
                _ => art.w * 0.045,
            };
            self.push_ring(atlas, ax, ay, ring_r, (art.w * 0.006).max(2.0), col);
        }
        self.push_callouts(atlas, rect, state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_sony_vs_xbox_controller_styles() {
        assert_eq!(detect_controller_style("Xbox Series X Controller", None), ControllerStyle::Xbox);
        assert_eq!(detect_controller_style("Generic Pad", Some(0x054C)), ControllerStyle::PlayStation);
        assert_eq!(detect_controller_style("DualSense Wireless Controller", None), ControllerStyle::PlayStation);
        assert_eq!(detect_controller_style("Sony DualShock 4", None), ControllerStyle::PlayStation);
        assert_eq!(detect_controller_style("PS5 Controller", None), ControllerStyle::PlayStation);
    }

    #[test]
    fn xbox_and_playstation_layouts_have_distinct_stick_geometry_and_labels() {
        let body = DiagramRect { x: 100.0, y: 100.0, w: 400.0, h: 300.0 };
        let xbox_ls = control_anchor(ControllerStyle::Xbox, body, ControlId::LeftStick);
        let xbox_dp = control_anchor(ControllerStyle::Xbox, body, ControlId::DpadUp);
        assert!(xbox_ls.1 < xbox_dp.1, "Xbox left stick sits above D-pad");

        let ps_ls = control_anchor(ControllerStyle::PlayStation, body, ControlId::LeftStick);
        let ps_rs = control_anchor(ControllerStyle::PlayStation, body, ControlId::RightStick);
        let ps_dp = control_anchor(ControllerStyle::PlayStation, body, ControlId::DpadUp);
        assert!(ps_dp.1 < ps_ls.1, "PlayStation D-pad sits above left stick");
        assert!((ps_ls.1 - ps_rs.1).abs() < 1e-3, "PlayStation sticks are symmetric");

        assert_eq!(ControlId::A.label(ControllerStyle::Xbox), "A");
        assert_eq!(ControlId::A.label(ControllerStyle::PlayStation), "Cross");
        assert_eq!(ControlId::LeftBumper.label(ControllerStyle::Xbox), "LB");
        assert_eq!(ControlId::LeftBumper.label(ControllerStyle::PlayStation), "L1");
    }

    #[test]
    fn diagram_renders_pressed_highlight_rebind_prompt_and_conflict() {
        let atlas = GlyphAtlas::build_default();
        let rect = DiagramRect { x: 40.0, y: 40.0, w: 1200.0, h: 720.0 };
        let mut list = OverlayDrawList::new();
        let state = ControllerDiagramState {
            style: ControllerStyle::PlayStation,
            selected: Some(ControlId::A),
            pressed_mask: ControlId::A.bit(),
            listening_for_rebind: true,
            conflict: Some(ControlId::B),
            bindings: vec![(ControlId::A, "Space".into()), (ControlId::B, "LeftShift".into())],
            bare: false,
        };
        list.push_controller_diagram(&atlas, rect, &state);
        assert!(list.quads.len() > 80);

        assert!(list.quads.iter().any(|q| q.color == callouts::PRESSED));
        assert!(list.quads.iter().any(|q| q.color == callouts::AMBER));
    }
}
