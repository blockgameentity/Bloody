//! Live host input for a Linux run with a window: the window's keys and the
//! host's gamepads, handed over by the front end.
//!
//! This crate knows neither winit nor gilrs. The front end (`apps/victory`)
//! installs a [`Live`] before the title starts, and [`LiveSource`] turns what
//! it reports into the readings the title's GameInput reads: gamepads in
//! slots 0-3 (a pad's buttons mapped to the title's by [`pad_state`]), and held
//! keys as the keyboard device, which the hub also turns into the stand-in pad
//! (`FALLBACK_BUTTONS`: the documented default keyboard map) while no gamepad
//! is connected, or alongside the pads (`one_pad`).
//!
//! It is chosen only when a [`Live`] is installed (a window exists) and
//! `VICTORY_PAD` is unset or `live`; a script in `VICTORY_PAD`, and every
//! headless run, keep the scripted pad.

use std::sync::OnceLock;

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, Source, UP, VIEW, X, Y,
};

/// One host gamepad, in the console's own numbering (the XInput word, sticks
/// `-32768..=32767` with up positive, triggers `0..=255`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostPad {
    pub buttons: u16,
    pub left: (i16, i16),
    pub right: (i16, i16),
    pub left_trigger: u8,
    pub right_trigger: u8,
}

/// What the front end can read from the host.
pub trait Live: Send + Sync {
    /// The connected gamepads, in the order they connected.
    fn pads(&self) -> Vec<HostPad>;
    /// The keys held while the window has focus, as `(scan code, virtual key)`.
    fn keys(&self) -> Vec<(u32, u8)>;
}

static LIVE: OnceLock<Box<dyn Live>> = OnceLock::new();

/// Installs the process's live input. `false` when it was installed already.
/// Must happen before the title creates its input object (the hub reads the
/// choice once).
pub fn install_live(live: Box<dyn Live>) -> bool {
    LIVE.set(live).is_ok()
}

/// Whether `VICTORY_PAD` (`value`) leaves the pad to live input.
pub(super) fn wanted(value: Option<&str>, installed: bool) -> bool {
    installed && matches!(value.map(str::trim), None | Some("live"))
}

/// The live source, when a run with a window asked for it.
pub(super) fn source() -> Option<Box<dyn Source>> {
    let value = std::env::var("VICTORY_PAD").ok();
    if !wanted(value.as_deref(), LIVE.get().is_some()) {
        return None;
    }
    tracing::info!("live input: the window's keyboard and the host gamepads (VICTORY_PAD unset)");
    Some(Box::new(LiveSource { pads: Vec::new() }))
}

/// The console's button bits and the title's, in `XINPUT_GAMEPAD_*` order.
const BUTTONS: [(u16, u32); 14] = [
    (0x0010, MENU),
    (0x0020, VIEW),
    (0x1000, A),
    (0x2000, B),
    (0x4000, X),
    (0x8000, Y),
    (0x0001, UP),
    (0x0002, DOWN),
    (0x0004, LEFT),
    (0x0008, RIGHT),
    (0x0100, LEFT_SHOULDER),
    (0x0200, RIGHT_SHOULDER),
    (0x0040, LEFT_STICK),
    (0x0080, RIGHT_STICK),
];

/// A host pad as the title's reading: raw values, no dead zone (titles apply
/// their own).
pub(super) fn pad_state(pad: &HostPad) -> PadState {
    let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|(host, _)| pad.buttons & host != 0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: f32::from(pad.left_trigger) / 255.0,
        right_trigger: f32::from(pad.right_trigger) / 255.0,
        left_x: stick(pad.left.0),
        left_y: stick(pad.left.1),
        right_x: stick(pad.right.0),
        right_y: stick(pad.right.1),
    }
}

struct LiveSource {
    /// The pads read at this poll (slot 0 reads them, the others reuse it).
    pads: Vec<HostPad>,
}

impl Source for LiveSource {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            self.pads = LIVE.get().map(|live| live.pads()).unwrap_or_default();
        }
        debug_assert!(slot < PADS);
        self.pads.get(slot).map(pad_state)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        LIVE.get()
            .map(|live| {
                live.keys()
                    .into_iter()
                    .map(|(scan_code, virtual_key)| KeyState {
                        scan_code,
                        code_point: 0,
                        virtual_key,
                        dead_key: false,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn rumble(&mut self, _: usize, _: u16, _: u16) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_input_is_chosen_only_with_a_window_and_no_script() {
        assert!(wanted(None, true));
        assert!(wanted(Some("live"), true));
        assert!(
            !wanted(None, false),
            "a headless run keeps the scripted pad"
        );
        assert!(
            !wanted(Some("2.8:A"), true),
            "a script keeps the scripted pad"
        );
        assert!(!wanted(Some("off"), true));
    }

    #[test]
    fn a_host_pad_becomes_the_titles_reading() {
        let pad = HostPad {
            buttons: 0x1000 | 0x0010 | 0x0008 | 0x0100 | 0x0080,
            left: (32767, -32768),
            right: (0, 16384),
            left_trigger: 255,
            right_trigger: 0,
        };
        let state = pad_state(&pad);
        assert_eq!(
            state.buttons,
            A | MENU | RIGHT | LEFT_SHOULDER | RIGHT_STICK
        );
        assert_eq!((state.left_x, state.left_y), (1.0, -1.0));
        assert!((state.right_y - 0.5).abs() < 1e-3);
        assert_eq!((state.left_trigger, state.right_trigger), (1.0, 0.0));
        // Nothing pressed reads as nothing.
        assert_eq!(pad_state(&HostPad::default()), PadState::default());
    }

    #[test]
    fn every_console_button_has_a_distinct_title_button() {
        let mut host = 0u16;
        let mut title = 0u32;
        for (h, t) in BUTTONS {
            assert_eq!(host & h, 0);
            assert_eq!(title & t, 0);
            host |= h;
            title |= t;
        }
    }
}
