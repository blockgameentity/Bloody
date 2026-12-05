//! The gamepads that are connected, the state each has built up from its
//! events, and what is worth saying about them.
//!
//! `gilrs` reports a pad as a stream of events, so a pad's buttons exist only
//! as long as someone applied the events to a [`Pad`]. This is that someone,
//! keyed by a plain number (`gilrs`'s `GamepadId` converts into one) so the
//! bookkeeping tests need no device.
//!
//! It also decides the two log lines an interactive run wants: a pad
//! *connected* (with its name, and its slot in the order they appeared), and
//! the *first input* seen from it, so "my pad does nothing" is told apart from
//! "the title ignores it".

use crate::pad::{Pad, PadState};

/// One connected pad.
#[derive(Debug)]
struct Entry {
    id: usize,
    name: String,
    pad: Pad,
    /// Whether the first input has been announced.
    heard: bool,
}

/// Every connected gamepad, in the order they connected.
#[derive(Debug, Default)]
pub struct Registry {
    entries: Vec<Entry>,
}

impl Registry {
    /// A pad appeared. `true` when it was not known (a repeat is ignored, so a
    /// backend that announces a pad twice does not make two players).
    pub fn connected(&mut self, id: usize, name: &str) -> bool {
        if self.entries.iter().any(|e| e.id == id) {
            return false;
        }
        tracing::info!(slot = self.entries.len(), pad = name, "gamepad connected");
        self.entries.push(Entry {
            id,
            name: name.to_owned(),
            pad: Pad::new(),
            heard: false,
        });
        true
    }

    /// A pad went away. `true` when it was known.
    pub fn disconnected(&mut self, id: usize) -> bool {
        let Some(at) = self.entries.iter().position(|e| e.id == id) else {
            return false;
        };
        let gone = self.entries.remove(at);
        tracing::info!(pad = %gone.name, "gamepad disconnected");
        true
    }

    /// Applies a `gilrs` event to pad `id`; a pad not seen yet is connected
    /// first (`name` says what to call it). Returns the description of the
    /// pad's first input when this was it.
    pub fn apply(&mut self, id: usize, name: &str, event: gilrs::EventType) -> Option<String> {
        use gilrs::EventType;
        if matches!(
            event,
            EventType::Connected | EventType::Disconnected | EventType::Dropped
        ) {
            return None;
        }
        self.connected(id, name);
        let entry = self.entries.iter_mut().find(|e| e.id == id)?;
        let before = entry.pad.state();
        entry.pad.apply(event);
        let after = entry.pad.state();
        // A press, a release or an axis that moved: input. (A stick resting at
        // a small offset is a stream of tiny events, so only a *change* counts,
        // once.)
        if entry.heard || after == before {
            return None;
        }
        entry.heard = true;
        let what = describe(before, after);
        tracing::info!(pad = %entry.name, input = %what, "first gamepad input");
        Some(what)
    }

    /// The state of every pad, in connection order.
    pub fn states(&self) -> Vec<PadState> {
        self.entries.iter().map(|e| e.pad.state()).collect()
    }

    /// The names of the pads, in connection order.
    pub fn names(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.name.clone()).collect()
    }
}

/// What changed between two readings, for a log line.
fn describe(before: PadState, after: PadState) -> String {
    let pressed = after.buttons & !before.buttons;
    if pressed != 0 {
        return format!("button bits {pressed:#06x} (console numbering)");
    }
    if after.left != before.left {
        return format!("left stick {:?}", after.left);
    }
    if after.right != before.right {
        return format!("right stick {:?}", after.right);
    }
    if after.left_trigger != before.left_trigger {
        return format!("left trigger {}", after.left_trigger);
    }
    if after.right_trigger != before.right_trigger {
        return format!("right trigger {}", after.right_trigger);
    }
    "a button released".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pad::bits;

    #[test]
    fn pads_are_listed_in_the_order_they_connected_and_once() {
        let mut registry = Registry::default();
        assert!(registry.connected(7, "Xbox Wireless Controller"));
        assert!(registry.connected(3, "DualSense"));
        assert!(
            !registry.connected(7, "Xbox Wireless Controller"),
            "a repeat is not a second pad"
        );
        assert_eq!(registry.names(), ["Xbox Wireless Controller", "DualSense"]);
        assert!(registry.disconnected(7));
        assert!(!registry.disconnected(7));
        assert_eq!(registry.names(), ["DualSense"]);
    }

    #[test]
    fn a_pads_state_is_what_its_events_built() {
        let mut registry = Registry::default();
        registry.connected(1, "pad");
        // `gilrs`'s event payloads carry a code only it can make, so the state
        // is driven the way `Pad::apply` drives it: through the pad.
        registry.entries[0].pad.press(gilrs::Button::South, true);
        registry.entries[0].pad.axis(gilrs::Axis::LeftStickX, 1.0);
        let state = registry.states()[0];
        assert!(state.pressed(bits::A));
        assert_eq!(state.left.0, 32767);
        assert!(registry.states().len() == 1);
    }

    #[test]
    fn the_first_input_is_described_by_what_changed() {
        let idle = PadState::default();
        let pressed = PadState {
            buttons: bits::A,
            ..idle
        };
        assert!(describe(idle, pressed).contains("0x1000"));
        let pushed = PadState {
            left: (100, 0),
            ..idle
        };
        assert!(describe(idle, pushed).contains("left stick"));
        let pulled = PadState {
            right_trigger: 9,
            ..idle
        };
        assert!(describe(idle, pulled).contains("right trigger 9"));
    }
}
