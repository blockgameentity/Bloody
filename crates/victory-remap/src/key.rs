//! Keys, by the name a binding file uses.
//!
//! The names are the ones a player would type — `Space`, `LeftShift`, `F1`,
//! `MouseLeft` — and the console's pad never sees them: [`Key`] is this crate's
//! vocabulary, and the translation to the platform's own scan codes belongs to
//! the platform layer, not here. That is what keeps the remapper portable while
//! the thing it patches into is not.

use std::fmt;

/// A key, or one of the mouse buttons wearing a key's clothes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Key {
    /// Nothing: the button is unbound.
    None,
    // Letters.
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    // Digits, on the number row.
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    // The rest.
    Space,
    LeftShift,
    RightShift,
    LeftCtrl,
    RightCtrl,
    LeftAlt,
    RightAlt,
    Tab,
    Escape,
    Enter,
    Backspace,
    CapsLock,
    Up,
    Down,
    Left,
    Right,
    Insert,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    /// F1..F12, by number.
    Function(u8),
    MouseLeft,
    MouseRight,
    MouseMiddle,
    Mouse4,
    Mouse5,
}

impl Key {
    /// The name a binding file uses.
    pub fn name(self) -> String {
        match self {
            Key::None => "None".into(),
            Key::A => "A".into(),
            Key::B => "B".into(),
            Key::C => "C".into(),
            Key::D => "D".into(),
            Key::E => "E".into(),
            Key::F => "F".into(),
            Key::G => "G".into(),
            Key::H => "H".into(),
            Key::I => "I".into(),
            Key::J => "J".into(),
            Key::K => "K".into(),
            Key::L => "L".into(),
            Key::M => "M".into(),
            Key::N => "N".into(),
            Key::O => "O".into(),
            Key::P => "P".into(),
            Key::Q => "Q".into(),
            Key::R => "R".into(),
            Key::S => "S".into(),
            Key::T => "T".into(),
            Key::U => "U".into(),
            Key::V => "V".into(),
            Key::W => "W".into(),
            Key::X => "X".into(),
            Key::Y => "Y".into(),
            Key::Z => "Z".into(),
            Key::Digit0 => "0".into(),
            Key::Digit1 => "1".into(),
            Key::Digit2 => "2".into(),
            Key::Digit3 => "3".into(),
            Key::Digit4 => "4".into(),
            Key::Digit5 => "5".into(),
            Key::Digit6 => "6".into(),
            Key::Digit7 => "7".into(),
            Key::Digit8 => "8".into(),
            Key::Digit9 => "9".into(),
            Key::Space => "Space".into(),
            Key::LeftShift => "LeftShift".into(),
            Key::RightShift => "RightShift".into(),
            Key::LeftCtrl => "LeftCtrl".into(),
            Key::RightCtrl => "RightCtrl".into(),
            Key::LeftAlt => "LeftAlt".into(),
            Key::RightAlt => "RightAlt".into(),
            Key::Tab => "Tab".into(),
            Key::Escape => "Escape".into(),
            Key::Enter => "Enter".into(),
            Key::Backspace => "Backspace".into(),
            Key::CapsLock => "CapsLock".into(),
            Key::Up => "Up".into(),
            Key::Down => "Down".into(),
            Key::Left => "Left".into(),
            Key::Right => "Right".into(),
            Key::Insert => "Insert".into(),
            Key::Delete => "Delete".into(),
            Key::Home => "Home".into(),
            Key::End => "End".into(),
            Key::PageUp => "PageUp".into(),
            Key::PageDown => "PageDown".into(),
            Key::Function(n) => format!("F{n}"),
            Key::MouseLeft => "MouseLeft".into(),
            Key::MouseRight => "MouseRight".into(),
            Key::MouseMiddle => "MouseMiddle".into(),
            Key::Mouse4 => "Mouse4".into(),
            Key::Mouse5 => "Mouse5".into(),
        }
    }

    /// The key a binding file's name means.
    ///
    /// Case-sensitive on purpose: a file that writes `space` and a file that
    /// writes `Space` should not silently be two different things, so the name
    /// is exact and [`Key::from_name_lenient`] is the one that forgives.
    pub fn from_name(name: &str) -> Option<Key> {
        if let Some(n) = name.strip_prefix('F')
            && let Ok(n) = n.parse::<u8>()
            && (1..=12).contains(&n)
        {
            return Some(Key::Function(n));
        }
        Some(match name {
            "None" => Key::None,
            "A" => Key::A,
            "B" => Key::B,
            "C" => Key::C,
            "D" => Key::D,
            "E" => Key::E,
            "F" => Key::F,
            "G" => Key::G,
            "H" => Key::H,
            "I" => Key::I,
            "J" => Key::J,
            "K" => Key::K,
            "L" => Key::L,
            "M" => Key::M,
            "N" => Key::N,
            "O" => Key::O,
            "P" => Key::P,
            "Q" => Key::Q,
            "R" => Key::R,
            "S" => Key::S,
            "T" => Key::T,
            "U" => Key::U,
            "V" => Key::V,
            "W" => Key::W,
            "X" => Key::X,
            "Y" => Key::Y,
            "Z" => Key::Z,
            "0" => Key::Digit0,
            "1" => Key::Digit1,
            "2" => Key::Digit2,
            "3" => Key::Digit3,
            "4" => Key::Digit4,
            "5" => Key::Digit5,
            "6" => Key::Digit6,
            "7" => Key::Digit7,
            "8" => Key::Digit8,
            "9" => Key::Digit9,
            "Space" => Key::Space,
            "LeftShift" => Key::LeftShift,
            "RightShift" => Key::RightShift,
            "LeftCtrl" => Key::LeftCtrl,
            "RightCtrl" => Key::RightCtrl,
            "LeftAlt" => Key::LeftAlt,
            "RightAlt" => Key::RightAlt,
            "Tab" => Key::Tab,
            "Escape" => Key::Escape,
            "Enter" => Key::Enter,
            "Backspace" => Key::Backspace,
            "CapsLock" => Key::CapsLock,
            "Up" => Key::Up,
            "Down" => Key::Down,
            "Left" => Key::Left,
            "Right" => Key::Right,
            "Insert" => Key::Insert,
            "Delete" => Key::Delete,
            "Home" => Key::Home,
            "End" => Key::End,
            "PageUp" => Key::PageUp,
            "PageDown" => Key::PageDown,
            "MouseLeft" => Key::MouseLeft,
            "MouseRight" => Key::MouseRight,
            "MouseMiddle" => Key::MouseMiddle,
            "Mouse4" => Key::Mouse4,
            "Mouse5" => Key::Mouse5,
            _ => return None,
        })
    }

    /// The same, accepting any capitalisation: `space`, `SPACE` and `Space`.
    ///
    /// For a binding a player typed by hand, where the intent is clear even if
    /// the shift key was not.
    pub fn from_name_lenient(name: &str) -> Option<Key> {
        Key::from_name(name).or_else(|| {
            // A single character is a letter or a digit by its own name.
            let mut chars = name.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) if c.is_ascii_alphabetic() => {
                    Key::from_name(&c.to_ascii_uppercase().to_string())
                }
                (Some(c), None) if c.is_ascii_digit() => Key::from_name(&c.to_string()),
                _ => {
                    // `leftshift`, `LEFT_SHIFT`, `left-shift`: fold the case and
                    // the separators, then match a canonical name folded the
                    // same way.
                    let fold = |s: &str| {
                        s.chars()
                            .filter(|c| c.is_ascii_alphanumeric())
                            .map(|c| c.to_ascii_lowercase())
                            .collect::<String>()
                    };
                    let wanted = fold(name);
                    Key::all()
                        .into_iter()
                        .find(|key| fold(&key.name()) == wanted)
                }
            }
        })
    }

    /// Every key, for the folding search and for a test that the names are
    /// unique.
    pub fn all() -> Vec<Key> {
        let mut keys = vec![
            Key::None,
            Key::Space,
            Key::Tab,
            Key::Escape,
            Key::Enter,
            Key::Backspace,
            Key::CapsLock,
            Key::LeftShift,
            Key::RightShift,
            Key::LeftCtrl,
            Key::RightCtrl,
            Key::LeftAlt,
            Key::RightAlt,
            Key::Up,
            Key::Down,
            Key::Left,
            Key::Right,
            Key::Insert,
            Key::Delete,
            Key::Home,
            Key::End,
            Key::PageUp,
            Key::PageDown,
            Key::MouseLeft,
            Key::MouseRight,
            Key::MouseMiddle,
            Key::Mouse4,
            Key::Mouse5,
        ];
        for c in b'A'..=b'Z' {
            keys.push(Key::from_name(&(c as char).to_string()).expect("a letter"));
        }
        for d in 0..10u8 {
            keys.push(Key::from_name(&d.to_string()).expect("a digit"));
        }
        for n in 1..=12 {
            keys.push(Key::Function(n));
        }
        keys
    }

    /// Whether this is a mouse button rather than a key.
    pub fn is_mouse(self) -> bool {
        matches!(
            self,
            Key::MouseLeft | Key::MouseRight | Key::MouseMiddle | Key::Mouse4 | Key::Mouse5
        )
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_key_round_trips_through_its_own_name() {
        for key in Key::all() {
            assert_eq!(Key::from_name(&key.name()), Some(key), "{}", key.name());
        }
    }

    #[test]
    fn no_two_keys_share_a_name() {
        let mut seen = BTreeSet::new();
        for key in Key::all() {
            assert!(seen.insert(key.name()), "{} is not unique", key.name());
        }
    }

    #[test]
    fn a_function_key_only_goes_up_to_twelve() {
        assert_eq!(Key::from_name("F1"), Some(Key::Function(1)));
        assert_eq!(Key::from_name("F12"), Some(Key::Function(12)));
        assert_eq!(Key::from_name("F13"), None);
        assert_eq!(Key::from_name("F0"), None);
        assert_eq!(Key::from_name("F"), Some(Key::F), "F alone is the letter");
    }

    #[test]
    fn the_lenient_form_folds_case_and_separators() {
        assert_eq!(Key::from_name_lenient("space"), Some(Key::Space));
        assert_eq!(Key::from_name_lenient("LEFT_SHIFT"), Some(Key::LeftShift));
        assert_eq!(Key::from_name_lenient("left-shift"), Some(Key::LeftShift));
        assert_eq!(Key::from_name_lenient("q"), Some(Key::Q));
        assert_eq!(Key::from_name_lenient("7"), Some(Key::Digit7));
        assert_eq!(Key::from_name_lenient("nonsense"), None);
        assert_eq!(Key::from_name_lenient(""), None);
    }

    #[test]
    fn a_mouse_button_knows_it_is_one() {
        assert!(Key::MouseLeft.is_mouse());
        assert!(Key::Mouse5.is_mouse());
        assert!(!Key::Space.is_mouse());
        assert!(!Key::None.is_mouse());
    }
}
