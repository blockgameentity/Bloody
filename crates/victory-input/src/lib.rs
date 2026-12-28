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
mod registry;

pub use keyboard::Keyboard;
pub use pad::{Pad, PadState, Trigger, bits};
pub use registry::Registry;

use std::collections::HashSet;

use parking_lot::Mutex;

/// Why an input system could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// `gilrs` refused: no device, no permission, or no backend for this host.
    #[error("the gamepad system could not be opened: {0}")]
    Gamepads(Box<gilrs::Error>),
}

impl From<gilrs::Error> for InputError {
    fn from(err: gilrs::Error) -> Self {
        Self::Gamepads(Box::new(err))
    }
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
    /// The connected pads and the state their events built.
    registry: Registry,
    /// Devices already logged as ignored for having no gamepad layout; cleared on disconnect.
    ignored: HashSet<gilrs::GamepadId>,
    /// The last state built, so a poll with no change costs no rebuild.
    last: PadState,
}

// SAFETY: the one field that is not `Send` is `device_query`'s `DeviceState`,
// which holds its X connection in an `Rc`. That `Rc` is created inside
// `Keyboard::open` and never cloned out of it, `Inner` is only reached through
// `Devices`' mutex, and the connection is used by whichever thread holds that
// lock: it is moved, never shared, which is what `Send` asks.
unsafe impl Send for Inner {}

impl Devices {
    /// Opens the input system.
    ///
    /// A machine with no gamepad is not an error: `gilrs` opens fine and has no
    /// devices, and the keyboard fallback answers instead.
    pub fn new() -> Result<Devices, InputError> {
        Devices::open(true)
    }

    /// Only the gamepads. A run that has a window gets its keyboard from the
    /// window'"'"'s own events (focus-aware), and `device_query` reading the
    /// whole keyboard of the machine would answer keys typed elsewhere.
    pub fn gamepads_only() -> Result<Devices, InputError> {
        Devices::open(false)
    }

    fn open(keyboard: bool) -> Result<Devices, InputError> {
        let gamepads = gilrs::Gilrs::new()?;
        let mut registry = Registry::default();
        let mut ignored = HashSet::new();
        for (id, pad) in gamepads.gamepads() {
            if record_usable(&mut ignored, id, pad.name(), is_mapped(&pad)) {
                registry.connected(usize::from(id), pad.name());
            }
        }
        let names: Vec<String> = gamepads
            .gamepads()
            .map(|(id, pad)| format!("{id:?}: {}", pad.name()))
            .collect();
        tracing::info!(devices = ?names, "input devices");
        Ok(Devices {
            inner: Mutex::new(Inner {
                gamepads,
                keyboard: if keyboard { Keyboard::open() } else { None },
                registry,
                ignored,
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
        inner.drain();
        let state = inner.pad_state();
        inner.last = state;
        state
    }

    /// Every connected gamepad, in the order they connected, with its events
    /// applied: what a title that sees one pad per slot reads.
    pub fn pads(&self) -> Vec<PadState> {
        let mut inner = self.inner.lock();
        inner.drain();
        inner.registry.states()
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
        self.inner.lock().registry.names()
    }

    /// Name and USB vendor id (045e Microsoft, 054c Sony) of the first usable
    /// gamepad, for choosing the Xbox or DualSense layout and prompts.
    pub fn first_gamepad_identity(&self) -> Option<(String, Option<u16>)> {
        let inner = self.inner.lock();
        inner
            .gamepads
            .gamepads()
            .find(|(_, pad)| is_mapped(pad))
            .map(|(_, pad)| (pad.name().to_owned(), pad.vendor_id()))
    }

    /// How many gamepads are attached. Zero means the keyboard is driving.
    pub fn attached(&self) -> usize {
        self.inner.lock().registry.names().len()
    }
}

/// Whether `pad` is a pad a title can be played with: one gilrs has a layout
/// for. A keyboard or a mouse with a joystick interface (a QMK board'"'"'s "System
/// Control") shows up as a gamepad with no mapping and only `Unknown` buttons;
/// taking it for player one would answer an idle pad over the keyboard.
fn is_mapped(pad: &gilrs::Gamepad<'_>) -> bool {
    // Without an SDL layout, only a driver that still reports a face button
    // (a kernel-mapped pad) is one.
    match pad.mapping_source() {
        gilrs::MappingSource::SdlMappings => true,
        gilrs::MappingSource::Driver => pad.button_code(gilrs::Button::South).is_some(),
        gilrs::MappingSource::None => false,
    }
}

/// Tracks ignored unmapped devices so `"ignoring a device with no gamepad layout"`
/// is logged at most once per device until it disconnects (or becomes mapped).
fn record_usable<K: Eq + std::hash::Hash>(
    ignored: &mut HashSet<K>,
    id: K,
    name: &str,
    mapped: bool,
) -> bool {
    if mapped {
        ignored.remove(&id);
        true
    } else {
        if ignored.insert(id) {
            tracing::info!(pad = name, "ignoring a device with no gamepad layout");
        }
        false
    }
}

impl Inner {
    /// Reads every queued gamepad event into the registry (connects, drops and
    /// the buttons and axes in between).
    fn drain(&mut self) {
        while let Some(gilrs::Event { id, event, .. }) = self.gamepads.next_event() {
            if matches!(event, gilrs::EventType::Disconnected) {
                self.ignored.remove(&id);
                self.registry.disconnected(usize::from(id));
                continue;
            }
            let pad = self.gamepads.gamepad(id);
            if !record_usable(&mut self.ignored, id, pad.name(), is_mapped(&pad)) {
                continue;
            }
            let name = pad.name().to_owned();
            match event {
                gilrs::EventType::Connected => {
                    self.registry.connected(usize::from(id), &name);
                }
                gilrs::EventType::Disconnected => unreachable!(),
                other => {
                    self.registry.apply(usize::from(id), &name, other);
                }
            }
        }
    }

    /// The pad state from whichever source has one.
    fn pad_state(&mut self) -> PadState {
        // A connected pad wins: it is what the title was written for, and the
        // keyboard is only a stand-in for one. (Its buttons are the ones its
        // events built; this used to read the axes alone and answer no button
        // ever pressed.)
        if let Some(state) = self.registry.states().first() {
            return *state;
        }
        match &mut self.keyboard {
            Some(keyboard) => keyboard.pad(),
            // No pad and no keyboard: nothing is pressed, which is what a title
            // with an unplugged controller sees.
            None => PadState::idle(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tracing::field::Visit;
    use tracing::{Event, Subscriber};
    use tracing_subscriber_stub::CountLayer;

    /// Minimal `tracing::Subscriber` counting `"ignoring a device with no gamepad layout"` events
    /// without adding a dev-dependency to `Cargo.toml`.
    mod tracing_subscriber_stub {
        use super::*;

        pub(super) struct CountLayer(pub(super) &'static AtomicUsize);

        struct MsgVisitor(bool);

        impl Visit for MsgVisitor {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message"
                    && format!("{value:?}").contains("ignoring a device with no gamepad layout")
                {
                    self.0 = true;
                }
            }
        }

        impl Subscriber for CountLayer {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut v = MsgVisitor(false);
                event.record(&mut v);
                if v.0 {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }
    }

    #[test]
    fn unmapped_device_logs_once_per_connection_and_clears_on_disconnect_or_mapping() {
        static LOGGED: AtomicUsize = AtomicUsize::new(0);
        LOGGED.store(0, Ordering::Relaxed);
        let _guard = tracing::subscriber::set_default(CountLayer(&LOGGED));

        let mut ignored = HashSet::new();
        // Repeated events from device 1 emit exactly one INFO log.
        for _ in 0..1000 {
            assert!(!record_usable(&mut ignored, 1usize, "QMK System Control", false));
        }
        assert_eq!(LOGGED.load(Ordering::Relaxed), 1);
        assert!(ignored.contains(&1));

        // Second distinct device logs once too.
        assert!(!record_usable(&mut ignored, 2usize, "Mouse Consumer Control", false));
        assert!(!record_usable(&mut ignored, 2usize, "Mouse Consumer Control", false));
        assert_eq!(LOGGED.load(Ordering::Relaxed), 2);

        // Disconnect clears device 1 so a later unmapped reconnect logs once again.
        ignored.remove(&1);
        assert!(!record_usable(&mut ignored, 1usize, "QMK System Control", false));
        assert!(!record_usable(&mut ignored, 1usize, "QMK System Control", false));
        assert_eq!(LOGGED.load(Ordering::Relaxed), 3);

        // Mapped device succeeds without logging and clears its ignored entry.
        assert!(record_usable(&mut ignored, 2usize, "Xbox Wireless Controller", true));
        assert!(!ignored.contains(&2));
        assert_eq!(LOGGED.load(Ordering::Relaxed), 3);
    }
}
