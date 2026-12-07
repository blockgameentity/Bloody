//! The binding file: what a player writes, and what the remapper reads.
//!
//! ```toml
//! # ~/victory/input.toml
//! [keys]
//! a = "Space"
//! b = "LeftShift"
//! x = "F"
//! y = "R"
//! left_bumper = "Q"
//! right_bumper = "E"
//! dpad_up = "W"
//! dpad_down = "S"
//! dpad_left = "A"
//! dpad_right = "D"
//! start = "Escape"
//! back = "Tab"
//!
//! [look]
//! # The right stick, on the mouse.
//! mouse = true
//! sensitivity = 0.42
//! invert_y = false
//! ```
//!
//! The file is optional and partial: a button it does not name keeps the
//! default, so a player who only rebinds `a` writes one line. A name that is
//! not a key is a warning with the line's own text, never a silent default —
//! a mistyped binding that "works" is worse than one that complains.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::button::Button;
use crate::key::Key;

/// The defaults, which are the keyboard layout this crate was written for: the
/// face buttons under the right hand, the movement on WASD, the sticks on the
/// mouse.
pub const DEFAULT_KEYS: &[(Button, Key)] = &[
    (Button::A, Key::Space),
    (Button::B, Key::LeftShift),
    (Button::X, Key::F),
    (Button::Y, Key::R),
    (Button::LeftBumper, Key::Q),
    (Button::RightBumper, Key::E),
    (Button::LeftTrigger, Key::C),
    (Button::RightTrigger, Key::V),
    (Button::LeftStick, Key::G),
    (Button::RightStick, Key::MouseRight),
    (Button::DpadUp, Key::W),
    (Button::DpadDown, Key::S),
    (Button::DpadLeft, Key::A),
    (Button::DpadRight, Key::D),
    (Button::Start, Key::Escape),
    (Button::Back, Key::Tab),
];

/// How the right stick follows the mouse.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Look {
    /// Whether the mouse drives the right stick at all.
    #[serde(default = "look_defaults::mouse")]
    pub mouse: bool,
    /// Degrees of stick travel per mouse count. The console's stick is
    /// normalised, so this is the whole of the feel.
    #[serde(default = "look_defaults::sensitivity")]
    pub sensitivity: f32,
    #[serde(default)]
    pub invert_y: bool,
}

mod look_defaults {
    pub fn mouse() -> bool {
        true
    }
    pub fn sensitivity() -> f32 {
        0.42
    }
}

impl Default for Look {
    fn default() -> Self {
        Look {
            mouse: true,
            sensitivity: 0.42,
            invert_y: false,
        }
    }
}

/// What a binding file says, as written.
///
/// Strings, not [`Key`], because a name that is not a key has to be reported
/// with the button it was meant for rather than failing the whole parse.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Raw {
    #[serde(default)]
    keys: BTreeMap<String, String>,
    #[serde(default)]
    look: Look,
}

/// A file that was read but not entirely understood.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Complaint {
    /// The button whose binding was not used, when there was one.
    pub button: Option<Button>,
    /// What was wrong, in a sentence, with the text that caused it.
    pub what: String,
}

/// A duplicate key assignment where two or more buttons share the same key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conflict {
    pub key: Key,
    pub buttons: Vec<Button>,
}

/// A swap offer produced when binding `target` to a `key` already owned by `existing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapOffer {
    pub target: Button,
    pub existing: Button,
    pub key: Key,
}

/// The bindings in force.
#[derive(Debug, Clone, PartialEq)]
pub struct Bindings {
    keys: BTreeMap<Button, Key>,
    pub look: Look,
    /// The bindings that were not used, in the file's order.
    pub complaints: Vec<Complaint>,
}

impl Default for Bindings {
    fn default() -> Self {
        Bindings {
            keys: DEFAULT_KEYS.iter().copied().collect(),
            look: Look::default(),
            complaints: Vec::new(),
        }
    }
}

impl Bindings {
    /// The key `button` is on.
    pub fn key(&self, button: Button) -> Key {
        self.keys.get(&button).copied().unwrap_or(Key::None)
    }

    /// The button `key` presses, if any. Keyboard first, then the mouse, so a
    /// button bound to a key is never shadowed by one bound to the mouse.
    pub fn button(&self, key: Key) -> Option<Button> {
        self.keys
            .iter()
            .find(|(_, bound)| **bound == key)
            .map(|(button, _)| *button)
    }

    /// Rebinds `button` to `key`.
    pub fn bind(&mut self, button: Button, key: Key) {
        self.keys.insert(button, key);
    }

    /// Whether the file changed anything a player would notice.
    pub fn is_default(&self) -> bool {
        *self == Bindings::default()
    }

    /// Reads the file at `path`, or the defaults when it is absent.
    ///
    /// A file that does not parse is a [`Complaint`] and the defaults, not an
    /// error: a run must not refuse to start because a hand-edited binding
    /// file has a stray bracket.
    pub fn load(path: &Path) -> Bindings {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Bindings::default();
        };
        Bindings::parse(&text)
    }

    /// Parses a binding file's text.
    pub fn parse(text: &str) -> Bindings {
        let raw: Raw = match toml::from_str(text) {
            Ok(raw) => raw,
            Err(e) => {
                return Bindings {
                    complaints: vec![Complaint {
                        button: None,
                        what: format!("the file does not parse: {e}"),
                    }],
                    ..Bindings::default()
                };
            }
        };
        let mut bindings = Bindings {
            look: raw.look,
            ..Bindings::default()
        };
        for (name, key) in raw.keys {
            let Some(button) = Button::from_name(&name) else {
                bindings.complaints.push(Complaint {
                    button: None,
                    what: format!("`{name}` is not a button, so `{key}` binds nothing"),
                });
                continue;
            };
            let Some(key) = Key::from_name(&key) else {
                bindings.complaints.push(Complaint {
                    button: Some(button),
                    what: format!("`{key}` is not a key, so `{name}` keeps its default"),
                });
                continue;
            };
            bindings.keys.insert(button, key);
        }
        bindings
    }

    /// The file a player would write for these bindings, with the defaults
    /// spelled out — the starting point `victory keys dump` writes.
    pub fn to_toml(&self) -> String {
        let mut out = String::from("# victory keyboard bindings\n\n[keys]\n");
        for button in Button::ALL {
            out.push_str(&format!(
                "{} = \"{}\"\n",
                button.name(),
                self.key(button).name()
            ));
        }
        out.push_str("\n[look]\n");
        out.push_str(&format!("mouse = {}\n", self.look.mouse));
        out.push_str(&format!("sensitivity = {}\n", self.look.sensitivity));
        out.push_str(&format!("invert_y = {}\n", self.look.invert_y));
        out
    }

    /// Returns every non-`None` key bound to two or more buttons.
    pub fn conflicts(&self) -> Vec<Conflict> {
        let mut by_key: BTreeMap<Key, Vec<Button>> = BTreeMap::new();
        for button in Button::ALL {
            let key = self.key(button);
            if key != Key::None {
                by_key.entry(key).or_default().push(button);
            }
        }
        by_key
            .into_iter()
            .filter(|(_, buttons)| buttons.len() > 1)
            .map(|(key, buttons)| Conflict { key, buttons })
            .collect()
    }

    /// Checks whether assigning `key` to `target` would conflict with another
    /// button already bound to `key`, returning a [`SwapOffer`] if so.
    pub fn conflict_for(&self, target: Button, key: Key) -> Option<SwapOffer> {
        if key == Key::None {
            return None;
        }
        Button::ALL
            .into_iter()
            .find(|&b| b != target && self.key(b) == key)
            .map(|existing| SwapOffer {
                target,
                existing,
                key,
            })
    }

    /// Binds `target` to `key`; if another button `existing` already owns `key`,
    /// swaps `existing` to `target`'s previous key so no duplicate binding is created.
    pub fn bind_with_swap(&mut self, target: Button, key: Key) -> Option<SwapOffer> {
        let prev = self.key(target);
        let offer = self.conflict_for(target, key);
        if let Some(swap) = offer {
            self.bind(swap.existing, prev);
        }
        self.bind(target, key);
        offer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_bind_every_button_and_no_key_twice() {
        let bindings = Bindings::default();
        let mut seen = BTreeMap::new();
        for button in Button::ALL {
            let key = bindings.key(button);
            assert_ne!(key, Key::None, "{button} has a default");
            assert_eq!(
                seen.insert(key, button),
                None,
                "{button} shares {key} with another button"
            );
            assert_eq!(bindings.button(key), Some(button));
        }
        assert!(bindings.is_default());
    }

    #[test]
    fn a_partial_file_keeps_every_other_default() {
        let bindings = Bindings::parse("[keys]\na = \"Enter\"\n");
        assert_eq!(bindings.key(Button::A), Key::Enter);
        assert_eq!(bindings.key(Button::B), Key::LeftShift, "B is untouched");
        assert!(bindings.complaints.is_empty());
        assert!(!bindings.is_default());
    }

    #[test]
    fn a_name_that_is_not_a_key_is_a_complaint_and_the_default_stands() {
        let bindings = Bindings::parse("[keys]\na = \"NotAKey\"\n");
        assert_eq!(bindings.key(Button::A), Key::Space, "the default is kept");
        assert_eq!(bindings.complaints.len(), 1);
        assert_eq!(bindings.complaints[0].button, Some(Button::A));
        assert!(bindings.complaints[0].what.contains("NotAKey"));
    }

    #[test]
    fn a_name_that_is_not_a_button_binds_nothing() {
        let bindings = Bindings::parse("[keys]\nleft_bummper = \"Q\"\n");
        assert_eq!(bindings.complaints.len(), 1);
        assert_eq!(bindings.complaints[0].button, None);
        assert!(bindings.complaints[0].what.contains("left_bummper"));
    }

    #[test]
    fn an_empty_file_is_the_defaults_and_a_broken_one_is_too() {
        assert!(Bindings::parse("").is_default());
        let broken = Bindings::parse("[keys\na = \"Space\"\n");
        assert_eq!(broken.key(Button::A), Key::Space, "the defaults stand");
        assert_eq!(broken.complaints.len(), 1);
        assert_eq!(broken.complaints[0].button, None);
    }

    #[test]
    fn a_written_file_reads_back_identically() {
        let mut bindings = Bindings::default();
        bindings.bind(Button::A, Key::Enter);
        bindings.look.sensitivity = 0.75;
        bindings.look.invert_y = true;
        let text = bindings.to_toml();
        let read = Bindings::parse(&text);
        assert_eq!(read.key(Button::A), Key::Enter);
        assert_eq!(read.look.sensitivity, 0.75);
        assert!(read.look.invert_y);
        assert!(read.complaints.is_empty(), "{:?}", read.complaints);
    }

    #[test]
    fn a_missing_file_is_the_defaults() {
        assert!(Bindings::load(Path::new("/nonexistent/input.toml")).is_default());
    }

    #[test]
    fn duplicate_bindings_are_detected_and_swap_resolves_conflicts() {
        let mut b = Bindings::default();
        assert!(b.conflicts().is_empty());
        // Directly creating a duplicate binding surfaces in `conflicts()`.
        b.bind(Button::B, Key::Space);
        let conflicts = b.conflicts();
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].key, Key::Space);
        assert_eq!(conflicts[0].buttons, vec![Button::A, Button::B]);

        // Fresh default: `bind_with_swap` swaps A (Space) and B (LeftShift) cleanly.
        let mut clean = Bindings::default();
        let offer = clean.bind_with_swap(Button::B, Key::Space);
        assert_eq!(
            offer,
            Some(SwapOffer {
                target: Button::B,
                existing: Button::A,
                key: Key::Space,
            })
        );
        assert_eq!(clean.key(Button::B), Key::Space);
        assert_eq!(clean.key(Button::A), Key::LeftShift);
        assert!(clean.conflicts().is_empty());
    }
}
