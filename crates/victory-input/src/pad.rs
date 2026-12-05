//! The console's pad, and the one translation from `gilrs`'s shape to it.
//!
//! The console's pad state is a bitmask in its own numbering plus two stick
//! axes and two triggers. `gilrs` gives a `Gamepad` whose buttons arrive as
//! events with `Button` names, so the state has to be *maintained* rather than
//! sampled — which is why [`Pad`] owns the axes and the buttons and is updated
//! from the event loop, and [`PadState`] is the snapshot the HLE reads.

/// A trigger, which the console reports as a byte rather than a bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Trigger {
    Left,
    Right,
}

/// The console's button bits, in the console's own numbering.
///
/// This is what `victory-hle`'s `XInputGetState` hands a title, so the numbers
/// are the title's, not ours: [`PadState::buttons`] is the same word the
/// console's API produces.
pub mod bits {
    pub const DPAD_UP: u16 = 0x0001;
    pub const DPAD_DOWN: u16 = 0x0002;
    pub const DPAD_LEFT: u16 = 0x0004;
    pub const DPAD_RIGHT: u16 = 0x0008;
    pub const START: u16 = 0x0010;
    pub const BACK: u16 = 0x0020;
    pub const LEFT_STICK: u16 = 0x0040;
    pub const RIGHT_STICK: u16 = 0x0080;
    pub const LEFT_BUMPER: u16 = 0x0100;
    pub const RIGHT_BUMPER: u16 = 0x0200;
    pub const A: u16 = 0x1000;
    pub const B: u16 = 0x2000;
    pub const X: u16 = 0x4000;
    pub const Y: u16 = 0x8000;
}

/// One pad reading, as the console's API spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PadState {
    /// The button bits, in the console's numbering ([`bits`]).
    pub buttons: u16,
    /// The left stick, `-32768..=32767` on each axis.
    pub left: (i16, i16),
    /// The right stick.
    pub right: (i16, i16),
    /// The triggers, `0..=255` each.
    pub left_trigger: u8,
    pub right_trigger: u8,
}

impl PadState {
    /// Whether `bit` is set.
    pub fn pressed(&self, bit: u16) -> bool {
        self.buttons & bit != 0
    }

    /// A state with nothing pressed, which is what a disconnected pad reads.
    pub fn idle() -> PadState {
        PadState::default()
    }
}

/// A live pad: the state plus the event handling that maintains it.
#[derive(Debug, Clone)]
pub struct Pad {
    state: PadState,
}

impl Default for Pad {
    fn default() -> Self {
        Self::new()
    }
}

impl Pad {
    pub fn new() -> Pad {
        Pad {
            state: PadState::default(),
        }
    }

    /// The current reading.
    pub fn state(&self) -> PadState {
        self.state
    }

    /// Reads one `gilrs` pad's whole state.
    ///
    /// `gilrs` reports buttons as *events*, not as a queried mask, so a fresh
    /// read of a pad's state is its axes and triggers plus nothing pressed --
    /// the pressed set is what [`Pad::apply`] has been told. This is the
    /// function a run with no event pump would use for axes only.
    pub fn from_gilrs(pad: &gilrs::Gamepad<'_>) -> PadState {
        // `gilrs` gives sticks in `-1.0..=1.0` and triggers in `0.0..=1.0`.
        PadState {
            buttons: 0,
            left: (
                stick_axis(pad.value(gilrs::Axis::LeftStickX)),
                stick_axis(pad.value(gilrs::Axis::LeftStickY)),
            ),
            right: (
                stick_axis(pad.value(gilrs::Axis::RightStickX)),
                stick_axis(pad.value(gilrs::Axis::RightStickY)),
            ),
            left_trigger: trigger_byte(pad.value(gilrs::Axis::LeftZ)),
            right_trigger: trigger_byte(pad.value(gilrs::Axis::RightZ)),
        }
    }

    /// Applies one `gilrs` event, if it is one this pad tracks.
    ///
    /// `gilrs` names a button; the console has a bit for it. A button the
    /// console does not have (`Mode`, the touchpad, the paddles on an Elite
    /// pad) is dropped rather than guessed at.
    pub fn apply(&mut self, event: gilrs::EventType) {
        use gilrs::EventType;
        match event {
            EventType::ButtonPressed(button, _) => self.press(button, true),
            EventType::ButtonReleased(button, _) => self.press(button, false),
            EventType::AxisChanged(axis, value, _) => self.axis(axis, value),
            // A trigger may arrive as a button with a value on some backends
            // (evdev reports it that way before `gilrs` maps it).
            EventType::ButtonChanged(button, value, _) => match button {
                gilrs::Button::LeftTrigger2 => {
                    self.state.left_trigger = trigger_byte(value);
                }
                gilrs::Button::RightTrigger2 => {
                    self.state.right_trigger = trigger_byte(value);
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// Presses or releases one `gilrs` button.
    ///
    /// Separate from [`Pad::apply`] because an event carries a platform-specific
    /// `Code` that cannot be constructed outside `gilrs` — so this is the shape
    /// that can be tested, and the shape a caller with a button name has.
    pub fn press(&mut self, button: gilrs::Button, pressed: bool) {
        // The triggers are axes on the console, so a trigger *press* is a full
        // axis rather than a bit. `LeftTrigger` is the digital half, which on
        // an Xbox pad is the bumper past the analogue range.
        match button {
            gilrs::Button::LeftTrigger2 => {
                if pressed {
                    self.state.left_trigger = 255;
                }
            }
            gilrs::Button::RightTrigger2 => {
                if pressed {
                    self.state.right_trigger = 255;
                }
            }
            _ => {
                if let Some(bit) = button_bit(button) {
                    self.set(bit, pressed);
                }
            }
        }
    }

    /// Moves one `gilrs` axis.
    pub fn axis(&mut self, axis: gilrs::Axis, value: f32) {
        let stick = stick_axis(value);
        let trigger = trigger_byte(value);
        match axis {
            gilrs::Axis::LeftStickX => self.state.left.0 = stick,
            // Both grow upwards: gilrs flips evdev's Y itself (`IS_Y_AXIS_REVERSED`).
            gilrs::Axis::LeftStickY => self.state.left.1 = stick,
            gilrs::Axis::RightStickX => self.state.right.0 = stick,
            gilrs::Axis::RightStickY => self.state.right.1 = stick,
            gilrs::Axis::LeftZ => self.state.left_trigger = trigger,
            gilrs::Axis::RightZ => self.state.right_trigger = trigger,
            // `HAT0X`/`HAT0Y` are a d-pad on some pads; `gilrs` reports those as
            // `Button::DPad*` when it recognises them, so the axes are not a
            // second source.
            _ => {}
        }
    }

    /// Sets a button bit, as the keyboard fallback does.
    pub fn set(&mut self, bit: u16, pressed: bool) {
        if pressed {
            self.state.buttons |= bit;
        } else {
            self.state.buttons &= !bit;
        }
    }
}

/// A `gilrs` stick value (`-1.0..=1.0`) as the console's `i16`.
fn stick_axis(value: f32) -> i16 {
    (value.clamp(-1.0, 1.0) * 32767.0) as i16
}

/// A `gilrs` trigger value (`0.0..=1.0`) as the console's byte.
fn trigger_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The console's bit for a `gilrs` button, or `None` for one it has no bit for.
///
/// The triggers are the two exceptions: the console reads them as axes, so a
/// `LeftTrigger` press sets the axis to full rather than a bit. That is
/// [`Pad::apply`]'s job, and this answers the bits only.
pub fn button_bit(button: gilrs::Button) -> Option<u16> {
    use gilrs::Button;
    Some(match button {
        Button::South => bits::A,
        Button::East => bits::B,
        Button::West => bits::X,
        Button::North => bits::Y,
        Button::LeftTrigger => bits::LEFT_BUMPER,
        Button::RightTrigger => bits::RIGHT_BUMPER,
        Button::LeftThumb => bits::LEFT_STICK,
        Button::RightThumb => bits::RIGHT_STICK,
        Button::Start => bits::START,
        Button::Select => bits::BACK,
        Button::DPadUp => bits::DPAD_UP,
        Button::DPadDown => bits::DPAD_DOWN,
        Button::DPadLeft => bits::DPAD_LEFT,
        Button::DPadRight => bits::DPAD_RIGHT,
        // `Mode` (the guide button) and `Unknown` have no bit in the console's
        // pad state: the console reports the guide button separately, and a
        // title never reads it from `GetState`.
        Button::Mode | Button::Unknown => return None,
        // The triggers' analogue halves, which are axes.
        Button::LeftTrigger2 | Button::RightTrigger2 => return None,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bit_is_distinct_and_matches_the_console() {
        let all = [
            bits::DPAD_UP,
            bits::DPAD_DOWN,
            bits::DPAD_LEFT,
            bits::DPAD_RIGHT,
            bits::START,
            bits::BACK,
            bits::LEFT_STICK,
            bits::RIGHT_STICK,
            bits::LEFT_BUMPER,
            bits::RIGHT_BUMPER,
            bits::A,
            bits::B,
            bits::X,
            bits::Y,
        ];
        let mut seen = 0u16;
        for bit in all {
            assert_eq!(seen & bit, 0, "{bit:#x} is not shared");
            seen |= bit;
        }
        // The console's own numbers, which the title relies on.
        assert_eq!(bits::A, 0x1000);
        assert_eq!(bits::Y, 0x8000);
        assert_eq!(bits::DPAD_UP, 0x0001);
    }

    #[test]
    fn a_pressed_button_sets_its_bit_and_a_release_clears_it() {
        let mut pad = Pad::new();
        pad.press(gilrs::Button::South, true);
        assert!(pad.state().pressed(bits::A));
        pad.press(gilrs::Button::South, false);
        assert!(!pad.state().pressed(bits::A));
        // A guide button has no bit and changes nothing.
        pad.press(gilrs::Button::Mode, true);
        assert_eq!(pad.state().buttons, 0);
        // A trigger is an axis, not a bit.
        pad.press(gilrs::Button::LeftTrigger2, true);
        assert_eq!(pad.state().left_trigger, 255);
        assert_eq!(pad.state().buttons, 0);
    }

    #[test]
    fn the_stick_y_axis_already_grows_upwards_like_the_consoles() {
        let mut pad = Pad::new();
        // gilrs normalises evdev's Y itself (`IS_Y_AXIS_REVERSED`): +1 is up, as on the console.
        pad.axis(gilrs::Axis::LeftStickY, 1.0);
        assert_eq!(pad.state().left.1, 32767);
        pad.axis(gilrs::Axis::LeftStickY, -1.0);
        assert_eq!(pad.state().left.1, -32767);
        // X is the same.
        pad.axis(gilrs::Axis::LeftStickX, 1.0);
        assert_eq!(pad.state().left.0, 32767);
    }

    #[test]
    fn a_trigger_is_a_byte_and_clamps() {
        let mut pad = Pad::new();
        pad.axis(gilrs::Axis::LeftZ, 1.0);
        assert_eq!(pad.state().left_trigger, 255);
        pad.axis(gilrs::Axis::LeftZ, 0.0);
        assert_eq!(pad.state().left_trigger, 0);
        // Out-of-range input is clamped rather than wrapping.
        pad.axis(gilrs::Axis::LeftZ, 4.0);
        assert_eq!(pad.state().left_trigger, 255);
        pad.axis(gilrs::Axis::LeftZ, -4.0);
        assert_eq!(pad.state().left_trigger, 0);
    }

    #[test]
    fn a_gilrs_pad_reads_its_axes_and_starts_with_nothing_pressed() {
        let mut devices = match gilrs::Gilrs::new() {
            Ok(devices) => devices,
            Err(_) => return,
        };
        // Any attached pad; on a machine with none there is nothing to read.
        let Some((_, pad)) = devices.gamepads().next() else {
            return;
        };
        let state = Pad::from_gilrs(&pad);
        assert_eq!(
            state.buttons, 0,
            "a fresh read has no events to have set a bit"
        );
    }
}
