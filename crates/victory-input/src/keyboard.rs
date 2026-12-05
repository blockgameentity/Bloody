//! The keyboard as a stand-in pad, from `device_query`.
//!
//! A title written for a pad has no idea a keyboard exists, so the pad has to be
//! synthesised from keys. `device_query` gives a whole-keyboard snapshot with no
//! window and no event loop — which is what an HLE needs, because the title
//! believes it owns the machine and there may be no window at all.
//!
//! # It can be absent, and that is not an error
//!
//! `device_query`'s Linux backend talks to an X server, and
//! `DeviceState::new()` **panics** — it does not return an error — when there is
//! no `$DISPLAY`. A Wayland-only host, a headless CI runner and a run with no
//! session at all all hit that. A HLE cannot die because of it: the keyboard is a
//! fallback for a pad, and a machine with neither still runs a title, it just
//! leaves its demo mode alone. So [`Keyboard::open`] answers `None` instead, and
//! the panic is caught rather than propagated. Reported upstream; the catch goes
//! away when `device_query` returns a `Result`.
//!
//! The bindings are the ones `victory-remap`'s default file uses, so a player
//! who rebinds a key rebinds it once.

use device_query::{DeviceQuery, DeviceState, Keycode};

use crate::pad::{Pad, PadState, bits};

/// The keyboard, sampled on demand.
pub struct Keyboard {
    state: DeviceState,
    pad: Pad,
    bindings: Vec<(Keycode, u16)>,
}

impl Keyboard {
    /// Opens the keyboard, or answers `None` when the host has none this crate
    /// can read.
    ///
    /// `device_query` panics when it cannot reach a display, so this catches
    /// that panic and reports "no keyboard" — the one thing a caller can act on.
    pub fn open() -> Option<Keyboard> {
        // `catch_unwind` needs the closure to be unwind-safe; `DeviceState` is
        // a plain handle and nothing here is shared, so it is.
        let state = std::panic::catch_unwind(DeviceState::new).ok()?;
        Some(Keyboard {
            state,
            pad: Pad::new(),
            bindings: default_bindings(),
        })
    }

    /// Replaces the bindings. `victory-remap`'s binding file is the source for
    /// these in a run; this is the entry point for one.
    pub fn bind(&mut self, bindings: Vec<(Keycode, u16)>) {
        self.bindings = bindings;
    }

    /// Samples the keyboard and answers the pad it makes.
    pub fn pad(&mut self) -> PadState {
        // `get_keys` is a snapshot of everything held, which is exactly the
        // shape a bitmask needs: no events, no state to maintain between calls.
        let held = self.state.get_keys();
        let mut pad = Pad::new();
        for (key, bit) in &self.bindings {
            if held.contains(key) {
                pad.set(*bit, true);
            }
        }
        self.pad = pad;
        self.pad.state()
    }

    /// The pad from the last sample, without touching the device.
    pub fn last(&self) -> PadState {
        self.pad.state()
    }
}

/// The default keyboard layout: WASD to move, the face buttons under the right
/// hand, the shoulders around them.
///
/// The numbers are `victory-remap`'s defaults, so a player who edits one file
/// changes both the patch and this fallback.
pub fn default_bindings() -> Vec<(Keycode, u16)> {
    vec![
        (Keycode::W, bits::DPAD_UP),
        (Keycode::S, bits::DPAD_DOWN),
        (Keycode::A, bits::DPAD_LEFT),
        (Keycode::D, bits::DPAD_RIGHT),
        (Keycode::Space, bits::A),
        (Keycode::LShift, bits::B),
        (Keycode::F, bits::X),
        (Keycode::R, bits::Y),
        (Keycode::Q, bits::LEFT_BUMPER),
        (Keycode::E, bits::RIGHT_BUMPER),
        (Keycode::G, bits::LEFT_STICK),
        (Keycode::Escape, bits::START),
        (Keycode::Tab, bits::BACK),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bindings are a table, so they are testable with no device at all.
    #[test]
    fn the_bindings_cover_every_button_a_keyboard_can_reach() {
        let bindings = default_bindings();
        let mut bits_set = 0u16;
        for (_, bit) in &bindings {
            assert_eq!(bits_set & bit, 0, "{bit:#x} is bound twice");
            bits_set |= bit;
        }
        for bit in [
            bits::A,
            bits::B,
            bits::X,
            bits::Y,
            bits::DPAD_UP,
            bits::DPAD_DOWN,
            bits::DPAD_LEFT,
            bits::DPAD_RIGHT,
            bits::LEFT_BUMPER,
            bits::RIGHT_BUMPER,
            bits::LEFT_STICK,
            bits::START,
            bits::BACK,
        ] {
            assert!(bits_set & bit != 0, "{bit:#x} is unbound");
        }
    }

    #[test]
    fn a_host_with_no_display_answers_no_keyboard_rather_than_panicking() {
        // Whatever this machine is, `open` either answers a keyboard or `None`;
        // it never panics, which is the whole reason it wraps the constructor.
        let opened = Keyboard::open();
        if let Some(mut keyboard) = opened {
            // A device that did open answers a pad, and its last sample is that
            // pad. Sampling touches the real keyboard, so only the shape is
            // asserted.
            let pad = keyboard.pad();
            assert_eq!(pad, keyboard.last());
        }
        // And a host with no `DISPLAY` is exactly the `None` branch: this test
        // cannot force one, but the catch is what makes the branch reachable
        // instead of a panic.
    }
}
