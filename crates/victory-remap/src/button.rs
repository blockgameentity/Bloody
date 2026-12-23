//! The console's controller, by the names a player says rather than the names
//! the API uses.
//!
//! Every part of this crate speaks [`Button`]: the binding file, the glyph
//! table, the patch that swaps a button's texture. The mapping to the
//! console's own button bits is [`Button::bit`], and it is the only place that
//! numbering appears.

use std::fmt;

/// One control on the console's pad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Button {
    /// The bottom face button.
    A,
    /// The right face button.
    B,
    /// The left face button.
    X,
    /// The top face button.
    Y,
    /// The left shoulder.
    LeftBumper,
    /// The right shoulder.
    RightBumper,
    /// The left trigger, which is an axis on the console and a button here.
    LeftTrigger,
    /// The right trigger.
    RightTrigger,
    /// The left stick, pressed.
    LeftStick,
    /// The right stick, pressed.
    RightStick,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    /// The menu button.
    Start,
    /// The view button.
    Back,
}

impl Button {
    /// Every button, in the order a settings screen lists them.
    pub const ALL: [Button; 16] = [
        Button::A,
        Button::B,
        Button::X,
        Button::Y,
        Button::LeftBumper,
        Button::RightBumper,
        Button::LeftTrigger,
        Button::RightTrigger,
        Button::LeftStick,
        Button::RightStick,
        Button::DpadUp,
        Button::DpadDown,
        Button::DpadLeft,
        Button::DpadRight,
        Button::Start,
        Button::Back,
    ];

    /// The bit this button sets in the console's pad state.
    ///
    /// The console's own numbering, which is not the order a player would
    /// guess: the triggers are digital bits here, and the two shoulder buttons
    /// sit between the face buttons and them.
    #[inline]
    pub fn bit(self) -> u16 {
        match self {
            Button::DpadUp => 0x0001,
            Button::DpadDown => 0x0002,
            Button::DpadLeft => 0x0004,
            Button::DpadRight => 0x0008,
            Button::Start => 0x0010,
            Button::Back => 0x0020,
            Button::LeftStick => 0x0040,
            Button::RightStick => 0x0080,
            Button::LeftBumper => 0x0100,
            Button::RightBumper => 0x0200,
            Button::A => 0x1000,
            Button::B => 0x2000,
            Button::X => 0x4000,
            Button::Y => 0x8000,
            // The triggers are not in the low word on the console; they are
            // axes, and the remapper answers them as a full press.
            Button::LeftTrigger => 0x0400,
            Button::RightTrigger => 0x0800,
        }
    }

    /// The name the binding file uses (`left_bumper`, not `LB`), so a file a
    /// player edits reads like the pad.
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Button::A => "a",
            Button::B => "b",
            Button::X => "x",
            Button::Y => "y",
            Button::LeftBumper => "left_bumper",
            Button::RightBumper => "right_bumper",
            Button::LeftTrigger => "left_trigger",
            Button::RightTrigger => "right_trigger",
            Button::LeftStick => "left_stick",
            Button::RightStick => "right_stick",
            Button::DpadUp => "dpad_up",
            Button::DpadDown => "dpad_down",
            Button::DpadLeft => "dpad_left",
            Button::DpadRight => "dpad_right",
            Button::Start => "start",
            Button::Back => "back",
        }
    }

    /// The button a binding file's name means.
    #[inline]
    pub fn from_name(name: &str) -> Option<Button> {
        Some(match name {
            "a" => Button::A,
            "b" => Button::B,
            "x" => Button::X,
            "y" => Button::Y,
            "left_bumper" => Button::LeftBumper,
            "right_bumper" => Button::RightBumper,
            "left_trigger" => Button::LeftTrigger,
            "right_trigger" => Button::RightTrigger,
            "left_stick" => Button::LeftStick,
            "right_stick" => Button::RightStick,
            "dpad_up" => Button::DpadUp,
            "dpad_down" => Button::DpadDown,
            "dpad_left" => Button::DpadLeft,
            "dpad_right" => Button::DpadRight,
            "start" => Button::Start,
            "back" => Button::Back,
            _ => return None,
        })
    }

    /// The glyph a button is drawn with: the face buttons are a letter, the
    /// rest are an abbreviation, and that is what a keyboard replacement has
    /// to keep recognisable.
    #[inline]
    pub fn glyph(self) -> &'static str {
        match self {
            Button::A => "A",
            Button::B => "B",
            Button::X => "X",
            Button::Y => "Y",
            Button::LeftBumper => "LB",
            Button::RightBumper => "RB",
            Button::LeftTrigger => "LT",
            Button::RightTrigger => "RT",
            Button::LeftStick => "LS",
            Button::RightStick => "RS",
            Button::DpadUp => "UP",
            Button::DpadDown => "DN",
            Button::DpadLeft => "LF",
            Button::DpadRight => "RT→",
            Button::Start => "START",
            Button::Back => "BACK",
        }
    }
}

impl fmt::Display for Button {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_button_has_a_name_and_a_bit_that_round_trips() {
        let mut bits = 0u16;
        for button in Button::ALL {
            assert_eq!(Button::from_name(button.name()), Some(button));
            let bit = button.bit();
            assert_ne!(bit, 0, "{} has a bit", button.name());
            assert_eq!(
                bits & bit,
                0,
                "{} shares no bit with another",
                button.name()
            );
            bits |= bit;
        }
        assert_eq!(bits.count_ones(), Button::ALL.len() as u32);
    }

    #[test]
    fn the_face_buttons_are_the_console_bits() {
        // The console's own numbers: Y is the top bit of the low word.
        assert_eq!(Button::A.bit(), 0x1000);
        assert_eq!(Button::B.bit(), 0x2000);
        assert_eq!(Button::X.bit(), 0x4000);
        assert_eq!(Button::Y.bit(), 0x8000);
        assert_eq!(Button::DpadUp.bit(), 0x0001);
        assert_eq!(Button::Start.bit(), 0x0010);
    }

    #[test]
    fn an_unknown_name_is_not_a_button() {
        assert_eq!(Button::from_name("lb"), None);
        assert_eq!(Button::from_name(""), None);
        assert_eq!(Button::from_name("Left_Bumper"), None);
        assert_eq!(Button::from_name("a"), Some(Button::A));
    }

    #[test]
    fn every_glyph_is_short_enough_for_a_button_icon() {
        for button in Button::ALL {
            let glyph = button.glyph();
            assert!(!glyph.is_empty(), "{} draws something", button.name());
            assert!(glyph.chars().count() <= 5, "{}: {glyph}", button.name());
        }
    }
}
