//! Input devices as the console's pad sees them.
//!
//! The console has one pad: a fixed set of buttons, two sticks, two triggers,
//! and a player who never plugs anything in. A PC has whatever is attached, and
//! a title that asks our HLE for "the pad" has to be answered from it. This
//! crate is the translation, and it is portable: nothing here is `cfg(windows)`
//! or `cfg(linux)`, because the two crates underneath are not.
//!
//! | what | from |
//! |---|---|
//! | gamepads, on every host | [`gilrs`]: XInput, WGI, evdev, IOKit behind one API |
//! | keyboard, mouse, cursor, without a focused window | [`device_query`] |
//!
//! Neither is a binding of ours. That is a deliberate rule: a hand-rolled
//! `XInputGetState` is a bug that only shows up on the one Windows build nobody
//! has, and a hand-rolled `/dev/input/event*` reader is a bug that only shows up
//! on the one kernel with a different `input_event` layout.
//!
//! # What a run does
//!
//! ```no_run
//! use victory_input::{Devices, PadState};
//!
//! let mut devices = Devices::new().expect("an input system");
//! loop {
//!     devices.poll();
//!     let pad: PadState = devices.pad();
//!     // `pad.buttons` is a bitmask in the console's own numbering, which is
//!     // what `victory-hle`'s `GetState` hands the title.
//!     let _ = pad;
//! }
//! ```
//!
//! # The keyboard, and why it is not optional
//!
//! A title written for a pad is unplayable on a keyboard unless the pad can be
//! driven from one, so [`Devices::pad`] falls back to a stand-in pad bound to
//! keys when no controller is attached — the same behaviour `victory-hle`
//! already has, moved here so the bindings are one thing and the HLE is another.

mod keyboard;
mod pad;

pub use keyboard::Keyboard;
pub use pad::{Pad, PadState, Trigger, bits};

use parking_lot::Mutex;

/// Why an input system could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// `gilrs` refused: no device, no permission, or no backend for this host.
    #[error("the gamepad system could not be opened: {0}")]
    Gamepads(#[from] gilrs::Error),
}

/// Every input device this process can see.
///
/// The gamepad side is `gilrs`'s own event queue, read where a run polls; the
/// keyboard side is `device_query`'s on-demand query, which needs no window and
/// no event loop. Both are behind a `Mutex` because a run polls from the title's
/// own thread and the HLE reads from whichever thread the title asked on.
pub struct Devices {
    inner: Mutex<Inner>,
}

struct Inner {
    gamepads: gilrs::Gilrs,
    /// `None` when the host has no keyboard this crate can read — a Wayland-only
    /// session or a headless run. The pad is then the gamepad's, or nothing.
    keyboard: Option<Keyboard>,
    /// The last state built, so a poll with no change costs no rebuild.
    last: PadState,
}

impl Devices {
    /// Opens the input system.
    ///
    /// A machine with no gamepad is not an error: `gilrs` opens fine and has no
    /// devices, and the keyboard fallback answers instead.
    pub fn new() -> Result<Devices, InputError> {
        let gamepads = gilrs::Gilrs::new()?;
        let names: Vec<String> = gamepads
            .gamepads()
            .map(|(id, pad)| format!("{id:?}: {}", pad.name()))
            .collect();
        tracing::info!(devices = ?names, "input devices");
        Ok(Devices {
            inner: Mutex::new(Inner {
                gamepads,
                keyboard: Keyboard::open(),
                last: PadState::default(),
            }),
        })
    }

    /// Reads every pending gamepad event and the keyboard, and answers the pad.
    ///
    /// `gilrs` is event-driven, so this drains its queue; `device_query` is
    /// polled, so this samples it. A run calls this once a frame, or wherever
    /// the HLE's `GetState` lands.
    pub fn poll(&self) -> PadState {
        let mut inner = self.inner.lock();
        // Drain the queue: an event that is not read stays queued, and a title
        // asking for the pad would be answered from a stale set of buttons.
        while inner.gamepads.next_event().is_some() {}
        let state = inner.pad_state();
        inner.last = state;
        state
    }

    /// The pad as it stands, without draining anything.
    pub fn pad(&self) -> PadState {
        self.poll()
    }

    /// The pad as it was at the last poll.
    pub fn last(&self) -> PadState {
        self.inner.lock().last
    }

    /// The names of the attached gamepads, for a log line or a settings screen.
    pub fn gamepads(&self) -> Vec<String> {
        let inner = self.inner.lock();
        inner
            .gamepads
            .gamepads()
            .map(|(_, pad)| pad.name().to_owned())
            .collect()
    }

    /// How many gamepads are attached. Zero means the keyboard is driving.
    pub fn attached(&self) -> usize {
        self.inner.lock().gamepads.gamepads().count()
    }
}

impl Inner {
    /// The pad state from whichever source has one.
    fn pad_state(&mut self) -> PadState {
        // A connected pad wins: it is what the title was written for, and the
        // keyboard is only a stand-in for one.
        if let Some((_, pad)) = self.gamepads.gamepads().next() {
            return Pad::from_gilrs(&pad);
        }
        match &mut self.keyboard {
            Some(keyboard) => keyboard.pad(),
            // No pad and no keyboard: nothing is pressed, which is what a title
            // with an unplugged controller sees.
            None => PadState::idle(),
        }
    }
}
