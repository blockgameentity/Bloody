//! Controller & Keybinds sub-view for the `F1` overlay menu.

use std::path::{Path, PathBuf};
use std::time::Instant;

use victory_remap::{Bindings, Button, Key, SwapOffer};
use victory_vulkan::overlay::{
    ButtonGlyph, Color, ControlId, ControllerDiagramState, ControllerStyle, DiagramRect,
    Face, GlyphAtlas, OverlayDrawList, detect_controller_style, pill_rect, ui_scale,
};

use crate::ux_polish::{ActiveInputDevice, ToastQueue, active_input_device};

const VK_BACK: u8 = 0x08;
const VK_TAB: u8 = 0x09;
const VK_RETURN: u8 = 0x0D;
const VK_SHIFT: u8 = 0x10;
const VK_CONTROL: u8 = 0x11;
const VK_MENU: u8 = 0x12;
const VK_CAPITAL: u8 = 0x14;
const VK_ESCAPE: u8 = 0x1B;
const VK_SPACE: u8 = 0x20;
const VK_PRIOR: u8 = 0x21;
const VK_NEXT: u8 = 0x22;
const VK_END: u8 = 0x23;
const VK_HOME: u8 = 0x24;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_INSERT: u8 = 0x2D;
const VK_DELETE: u8 = 0x2E;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControllerStyleMode {
    #[default]
    Auto,
    Xbox,
    PlayStation,
}

impl ControllerStyleMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Xbox => "Xbox",
            Self::PlayStation => "PlayStation",
        }
    }

    pub fn step(self, delta: isize) -> Self {
        const ALL: [ControllerStyleMode; 3] = [
            ControllerStyleMode::Auto,
            ControllerStyleMode::Xbox,
            ControllerStyleMode::PlayStation,
        ];
        let idx = ALL.iter().position(|&m| m == self).unwrap_or(0) as isize;
        ALL[(idx + delta).rem_euclid(3) as usize]
    }
}

pub fn to_button(id: ControlId) -> Button {
    match id {
        ControlId::A => Button::A,
        ControlId::B => Button::B,
        ControlId::X => Button::X,
        ControlId::Y => Button::Y,
        ControlId::LeftBumper => Button::LeftBumper,
        ControlId::RightBumper => Button::RightBumper,
        ControlId::LeftTrigger => Button::LeftTrigger,
        ControlId::RightTrigger => Button::RightTrigger,
        ControlId::LeftStick => Button::LeftStick,
        ControlId::RightStick => Button::RightStick,
        ControlId::DpadUp => Button::DpadUp,
        ControlId::DpadDown => Button::DpadDown,
        ControlId::DpadLeft => Button::DpadLeft,
        ControlId::DpadRight => Button::DpadRight,
        ControlId::Start => Button::Start,
        ControlId::Back => Button::Back,
    }
}

pub fn from_button(btn: Button) -> ControlId {
    match btn {
        Button::A => ControlId::A,
        Button::B => ControlId::B,
        Button::X => ControlId::X,
        Button::Y => ControlId::Y,
        Button::LeftBumper => ControlId::LeftBumper,
        Button::RightBumper => ControlId::RightBumper,
        Button::LeftTrigger => ControlId::LeftTrigger,
        Button::RightTrigger => ControlId::RightTrigger,
        Button::LeftStick => ControlId::LeftStick,
        Button::RightStick => ControlId::RightStick,
        Button::DpadUp => ControlId::DpadUp,
        Button::DpadDown => ControlId::DpadDown,
        Button::DpadLeft => ControlId::DpadLeft,
        Button::DpadRight => ControlId::DpadRight,
        Button::Start => ControlId::Start,
        Button::Back => ControlId::Back,
    }
}

/// Converts a Win32 virtual-key code from `held_keys` into a [`victory_remap::Key`].
pub fn vk_to_key(vk: u8) -> Option<Key> {
    Some(match vk {
        b'A'..=b'Z' => Key::from_name(&format!("{}", vk as char))?,
        b'0'..=b'9' => Key::from_name(&format!("{}", vk as char))?,
        0x70..=0x7B => Key::Function(vk - 0x6F),
        VK_SPACE => Key::Space,
        VK_SHIFT => Key::LeftShift,
        VK_CONTROL => Key::LeftCtrl,
        VK_MENU => Key::LeftAlt,
        VK_TAB => Key::Tab,
        VK_RETURN => Key::Enter,
        VK_BACK => Key::Backspace,
        VK_CAPITAL => Key::CapsLock,
        VK_UP => Key::Up,
        VK_DOWN => Key::Down,
        VK_LEFT => Key::Left,
        VK_RIGHT => Key::Right,
        VK_INSERT => Key::Insert,
        VK_DELETE => Key::Delete,
        VK_HOME => Key::Home,
        VK_END => Key::End,
        VK_PRIOR => Key::PageUp,
        VK_NEXT => Key::PageDown,
        _ => return None,
    })
}

/// Dynamic Swap prompt glyph matching the active input device & controller style.
pub fn swap_prompt_glyph(device: ActiveInputDevice, style: ControllerStyle) -> ButtonGlyph {
    match device {
        ActiveInputDevice::Keyboard => ButtonGlyph::Key("Tab"),
        ActiveInputDevice::Gamepad => match style {
            ControllerStyle::Xbox => ButtonGlyph::X,
            ControllerStyle::PlayStation => ButtonGlyph::PsSquare,
        },
    }
}

pub struct KeybindsUi {
    pub open: bool,
    pub style_mode: ControllerStyleMode,
    pub detected_style: ControllerStyle,
    pub bindings: Bindings,
    input_toml: PathBuf,
    pub selected_idx: usize,
    pub listening: bool,
    pub pending_conflict: Option<SwapOffer>,
}

impl KeybindsUi {
    pub fn open(folder: &Path) -> Self {
        let input_toml = folder.join("input.toml");
        Self {
            open: false,
            // `VICTORY_UI_PAD_STYLE=ps|xbox` forces a layout (captures without the pad).
            style_mode: match std::env::var("VICTORY_UI_PAD_STYLE").as_deref() {
                Ok("ps") => ControllerStyleMode::PlayStation,
                Ok("xbox") => ControllerStyleMode::Xbox,
                _ => ControllerStyleMode::Auto,
            },
            detected_style: ControllerStyle::Xbox,
            bindings: Bindings::load(&input_toml),
            input_toml,
            selected_idx: 1,
            listening: false,
            pending_conflict: None,
        }
    }

    #[allow(dead_code)]
    pub fn note_pad_name(&mut self, name: Option<&str>) {
        self.detected_style = detect_controller_style(name.unwrap_or(""), None);
    }

    /// The connected pad's name and USB vendor id (045e Microsoft -> Xbox,
    /// 054c Sony -> DualSense); no pad keeps the last style (Xbox at first).
    pub fn note_pad(&mut self, pad: Option<(&str, Option<u16>)>) {
        if let Some((name, vendor)) = pad {
            self.detected_style = detect_controller_style(name, vendor);
        }
    }

    pub fn effective_style(&self) -> ControllerStyle {
        match self.style_mode {
            ControllerStyleMode::Auto => self.detected_style,
            ControllerStyleMode::Xbox => ControllerStyle::Xbox,
            ControllerStyleMode::PlayStation => ControllerStyle::PlayStation,
        }
    }

    pub fn selected_control(&self) -> Option<ControlId> {
        self.selected_idx
            .checked_sub(1)
            .and_then(|i| ControlId::ALL.get(i).copied())
    }

    pub fn to_diagram_state(&self, pressed_mask: u32) -> ControllerDiagramState {
        let bindings = ControlId::ALL
            .iter()
            .map(|&id| (id, self.bindings.key(to_button(id)).name()))
            .collect();
        ControllerDiagramState {
            style: self.effective_style(),
            selected: self.selected_control(),
            pressed_mask,
            listening_for_rebind: self.listening,
            conflict: self.pending_conflict.map(|c| from_button(c.existing)),
            bindings,
            bare: false,
        }
    }

    fn save(&self, toasts: &mut ToastQueue, now: Instant) {
        if let Some(parent) = self.input_toml.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(err) = std::fs::write(&self.input_toml, self.bindings.to_toml()) {
            toasts.push(format!("Save input.toml failed: {err}"), now);
        }
    }

    pub fn handle_inputs(
        &mut self,
        newly_pressed_vks: &[u8],
        pad_new: u32,
        toasts: &mut ToastQueue,
        now: Instant,
    ) {
        let has_vk = |vk: u8| newly_pressed_vks.contains(&vk);

        if self.listening {
            if has_vk(VK_ESCAPE) {
                self.listening = false;
                self.pending_conflict = None;
                return;
            }
            if let Some(key) = newly_pressed_vks.iter().copied().find_map(vk_to_key)
                && let Some(ctrl) = self.selected_control()
            {
                let btn = to_button(ctrl);
                self.listening = false;
                if let Some(offer) = self.bindings.conflict_for(btn, key) {
                    self.pending_conflict = Some(offer);
                    toasts.push(
                        format!("{} already uses {} — conflict (Swap or Cancel)", offer.existing, key.name()),
                        now,
                    );
                } else {
                    self.bindings.bind(btn, key);
                    self.pending_conflict = None;
                    self.save(toasts, now);
                    toasts.push(format!("Bound {} -> {}", btn, key.name()), now);
                }
            }
            return;
        }

        if let Some(offer) = self.pending_conflict
            && (has_vk(VK_TAB) || pad_new & ControlId::X.bit() != 0)
        {
            self.bindings.bind_with_swap(offer.target, offer.key);
            self.pending_conflict = None;
            self.save(toasts, now);
            toasts.push(format!("Swapped {} <-> {}", offer.target, offer.existing), now);
            return;
        }

        let total = 1 + ControlId::ALL.len();
        if has_vk(VK_UP) || pad_new & 0x0001 != 0 {
            self.selected_idx = (self.selected_idx + total - 1) % total;
            self.pending_conflict = None;
        } else if has_vk(VK_DOWN) || pad_new & 0x0002 != 0 {
            self.selected_idx = (self.selected_idx + 1) % total;
            self.pending_conflict = None;
        } else if (has_vk(VK_LEFT) || pad_new & 0x0004 != 0) && self.selected_idx == 0 {
            self.style_mode = self.style_mode.step(-1);
        } else if (has_vk(VK_RIGHT) || pad_new & 0x0008 != 0) && self.selected_idx == 0 {
            self.style_mode = self.style_mode.step(1);
        } else if has_vk(VK_RETURN) || pad_new & 0x1000 != 0 {
            if self.selected_idx == 0 {
                self.style_mode = self.style_mode.step(1);
            } else {
                self.listening = true;
                self.pending_conflict = None;
            }
        } else if has_vk(VK_ESCAPE) || pad_new & 0x2000 != 0 {
            self.open = false;
            self.pending_conflict = None;
        }
    }

    #[allow(dead_code)]
    pub fn render(
        &self,
        atlas: &GlyphAtlas,
        viewport: (u32, u32),
        pressed_mask: u32,
        list: &mut OverlayDrawList,
    ) {
        self.render_with_device(atlas, viewport, pressed_mask, active_input_device(), list);
    }

    #[allow(dead_code)]
    pub fn render_with_device(
        &self,
        atlas: &GlyphAtlas,
        viewport: (u32, u32),
        pressed_mask: u32,
        device: ActiveInputDevice,
        list: &mut OverlayDrawList,
    ) {
        if viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let w = (viewport.0 as f32 - 80.0 * scale).min(1180.0 * scale).max(320.0);
        let h = (viewport.1 as f32 - 110.0 * scale).min(720.0 * scale).max(240.0);
        let x = ((viewport.0 as f32 - w) * 0.5).max(16.0);
        let y = ((viewport.1 as f32 - h) * 0.5).max(16.0);
        self.render_in(atlas, DiagramRect { x, y, w, h }, false, pressed_mask, device, list);
    }

    /// Draws the remapper into `rect`; `bare` leaves out the panel shell so a
    /// page (the settings screen's Controls tab) can supply its own.
    pub fn render_in(
        &self,
        atlas: &GlyphAtlas,
        rect: DiagramRect,
        bare: bool,
        pressed_mask: u32,
        device: ActiveInputDevice,
        list: &mut OverlayDrawList,
    ) {
        let DiagramRect { x, y, w, h } = rect;
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let scale = ui_scale(((w * 1.2) as u32, (h * 1.5) as u32));
        let mut state = self.to_diagram_state(pressed_mask);
        state.bare = bare;
        list.push_controller_diagram(atlas, rect, &state);

        // Controller Style: Auto | Xbox | PlayStation selector pill (row 0)
        let style_txt = format!("Controller Style: {}", self.style_mode.label());
        let sw = atlas.measure_in(Face::Body, &style_txt, scale * 0.78) + 24.0 * scale;
        let sx = x + w - sw - 16.0 * scale;
        let sy = y + 10.0 * scale;
        let selected = self.selected_idx == 0;
        let (fill, ink) = match (bare, selected) {
            (true, true) => (Color::rgba(1.0, 1.0, 1.0, 0.95), Color::rgba(0.11, 0.08, 0.13, 1.0)),
            (true, false) => (Color::rgba(0.0, 0.0, 0.0, 0.2), Color::TEXT),
            (false, _) => (Color::ROW_SELECTED, Color::TEXT),
        };
        if selected && !bare {
            list.push_rect(atlas, sx - 2.0, sy - 2.0, sw + 4.0, 28.0 * scale + 4.0, Color::ACCENT);
        }
        let sh = 30.0 * scale;
        list.push_rect(atlas, sx, sy, sw, sh, fill);
        if bare && !selected {
            // The title's secondary button: a white frame.
            let t = (1.5 * scale).round().max(1.0);
            let c = Color::rgba(1.0, 1.0, 1.0, 0.85);
            list.push_rect(atlas, sx, sy, sw, t, c);
            list.push_rect(atlas, sx, sy + sh - t, sw, t, c);
            list.push_rect(atlas, sx, sy + t, t, sh - 2.0 * t, c);
            list.push_rect(atlas, sx + sw - t, sy + t, t, sh - 2.0 * t, c);
        }
        let ty = sy + (sh - atlas.line_height * scale * 0.78) * 0.5;
        list.push_text_in(atlas, Face::Body, sx + 12.0 * scale, ty, scale * 0.78, ink, &style_txt);

        if self.pending_conflict.is_some() {
            let glyph = swap_prompt_glyph(device, self.effective_style());
            let px = x + 18.0 * scale;
            let cy = y + h - 18.0 * scale;
            let d = (28.0 * scale).round();
            let bw = match list.push_glyph(self.effective_style(), glyph, px, cy, d) {
                Some(w) => w,
                None => list.push_title_button(atlas, px, cy, d, glyph.label()),
            };
            let ts = scale * 0.85;
            list.push_text(atlas, px + bw + 8.0 * scale, cy - atlas.line_height * ts * 0.5, ts, Color::ACCENT, "SWAP");
        }
    }

    /// A left click at `(px, py)` on the remapper drawn in `rect`: the style
    /// pill steps the controller style, a control's callout selects it and (when
    /// it was already selected) starts listening for its new key. Returns
    /// whether the click landed on something.
    pub fn click_in(&mut self, rect: DiagramRect, px: f32, py: f32) -> bool {
        if self.listening {
            self.listening = false;
            return true;
        }
        let scale = ui_scale(((rect.w * 1.2) as u32, (rect.h * 1.5) as u32));
        if py >= rect.y && py <= rect.y + 44.0 * scale && px >= rect.x + rect.w * 0.6 {
            self.selected_idx = 0;
            self.style_mode = self.style_mode.step(1);
            return true;
        }
        for (i, id) in ControlId::ALL.iter().enumerate() {
            let p = pill_rect(rect, self.effective_style(), *id);
            if px >= p.x && px <= p.x + p.w && py >= p.y && py <= p.y + p.h {
                let again = self.selected_idx == i + 1;
                self.selected_idx = i + 1;
                self.pending_conflict = None;
                self.listening = again;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keybinds_ui_rebinds_live_detects_conflicts_and_swaps_with_tab() {
        let dir = tempfile::tempdir().unwrap();
        let mut ui = KeybindsUi::open(dir.path());
        ui.open = true;
        ui.note_pad_name(Some("DualSense Wireless Controller"));
        assert_eq!(ui.effective_style(), ControllerStyle::PlayStation);

        // Select LeftTrigger (index 1) and press Enter -> listening, then 'H' (not conflicting).
        ui.selected_idx = 1;
        let mut toasts = ToastQueue::default();
        let now = Instant::now();
        ui.handle_inputs(&[VK_RETURN], 0, &mut toasts, now);
        assert!(ui.listening);
        ui.handle_inputs(b"H", 0, &mut toasts, now);
        assert!(!ui.listening);
        assert_eq!(ui.pending_conflict, None);
        assert_eq!(ui.to_diagram_state(0).binding_for(ControlId::LeftTrigger), "H");

        // Now bind LeftTrigger to 'Q' (already owned by LeftBumper) -> conflict highlighted, Tab swaps.
        ui.handle_inputs(&[VK_RETURN], 0, &mut toasts, now);
        ui.handle_inputs(b"Q", 0, &mut toasts, now);
        assert_eq!(ui.pending_conflict.map(|c| c.existing), Some(Button::LeftBumper));
        assert_eq!(ui.to_diagram_state(0).conflict, Some(ControlId::LeftBumper));

        ui.handle_inputs(&[VK_TAB], 0, &mut toasts, now);
        assert_eq!(ui.pending_conflict, None);
        assert_eq!(ui.to_diagram_state(0).binding_for(ControlId::LeftTrigger), "Q");
        assert_eq!(ui.to_diagram_state(0).binding_for(ControlId::LeftBumper), "H");

        // Verify persisted to input.toml
        let reloaded = Bindings::load(&dir.path().join("input.toml"));
        assert_eq!(reloaded.key(Button::LeftTrigger), Key::Q);
        assert_eq!(reloaded.key(Button::LeftBumper), Key::H);
    }

    #[test]
    fn conflict_swap_prompt_switches_dynamically_across_keyboard_xbox_and_playstation() {
        assert_eq!(
            swap_prompt_glyph(ActiveInputDevice::Keyboard, ControllerStyle::Xbox),
            ButtonGlyph::Key("Tab")
        );
        assert_eq!(
            swap_prompt_glyph(ActiveInputDevice::Keyboard, ControllerStyle::PlayStation),
            ButtonGlyph::Key("Tab")
        );
        assert_eq!(
            swap_prompt_glyph(ActiveInputDevice::Gamepad, ControllerStyle::Xbox),
            ButtonGlyph::X
        );
        assert_eq!(
            swap_prompt_glyph(ActiveInputDevice::Gamepad, ControllerStyle::PlayStation),
            ButtonGlyph::PsSquare
        );

        let dir = tempfile::tempdir().unwrap();
        let mut ui = KeybindsUi::open(dir.path());
        ui.open = true;
        ui.selected_idx = 1;
        let mut toasts = ToastQueue::default();
        let now = Instant::now();
        ui.handle_inputs(&[VK_RETURN], 0, &mut toasts, now);
        ui.handle_inputs(b"Q", 0, &mut toasts, now);
        assert!(ui.pending_conflict.is_some());

        let atlas = GlyphAtlas::build_default();
        let render_mode = |dev: ActiveInputDevice, style: ControllerStyleMode| {
            let mut copy_list = OverlayDrawList::new();
            let mut state_ui = KeybindsUi::open(dir.path());
            state_ui.style_mode = style;
            state_ui.pending_conflict = ui.pending_conflict;
            state_ui.render_with_device(&atlas, (1920, 1080), 0, dev, &mut copy_list);
            copy_list
        };
        let kb_list = render_mode(ActiveInputDevice::Keyboard, ControllerStyleMode::Xbox);
        let xb_list = render_mode(ActiveInputDevice::Gamepad, ControllerStyleMode::Xbox);
        let ps_list = render_mode(ActiveInputDevice::Gamepad, ControllerStyleMode::PlayStation);

        // The prompt is the device's own glyph (a sprite, or the key pill without a sheet), so the
        // three pictures differ.
        assert_ne!(kb_list.quads, xb_list.quads);
        assert_ne!(xb_list.quads, ps_list.quads);
        assert!(xb_list.quads.iter().any(|q| q.color == Color::ACCENT), "SWAP label");

        // Gamepad X/Square (0x4000) triggers swap when conflict is pending.
        ui.handle_inputs(&[], ControlId::X.bit(), &mut toasts, now);
        assert_eq!(ui.pending_conflict, None);
    }
}
