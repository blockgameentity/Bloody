//! A key by position, in the console's terms.
//!
//! winit's [`KeyCode`] names the *physical* key (`KeyW` is the key a US layout
//! prints W on, whatever the layout says); the title's GameInput wants a PC
//! scan code (set 1, `0xE0xx` for the extended keys) and a virtual key, which
//! is what `victory-hle`'s keyboard device and its stand-in pad read. This is
//! the table between them, for the keys the stand-in pad and a title's text and
//! menu input use.

pub use winit::keyboard::KeyCode;

/// `(scan code, virtual key)` of `code`, or `None` for a key the table does
/// not carry. Letters' virtual keys are their uppercase ASCII, digits' their
/// ASCII, the rest Windows' (`VK_ESCAPE` 0x1B, `VK_LEFT` 0x25, ...).
pub fn scan_and_vk(code: KeyCode) -> Option<(u32, u8)> {
    use KeyCode::*;
    let letter = |scan: u32, letter: u8| Some((scan, letter));
    match code {
        KeyQ => letter(0x10, b'Q'),
        KeyW => letter(0x11, b'W'),
        KeyE => letter(0x12, b'E'),
        KeyR => letter(0x13, b'R'),
        KeyT => letter(0x14, b'T'),
        KeyY => letter(0x15, b'Y'),
        KeyU => letter(0x16, b'U'),
        KeyI => letter(0x17, b'I'),
        KeyO => letter(0x18, b'O'),
        KeyP => letter(0x19, b'P'),
        KeyA => letter(0x1E, b'A'),
        KeyS => letter(0x1F, b'S'),
        KeyD => letter(0x20, b'D'),
        KeyF => letter(0x21, b'F'),
        KeyG => letter(0x22, b'G'),
        KeyH => letter(0x23, b'H'),
        KeyJ => letter(0x24, b'J'),
        KeyK => letter(0x25, b'K'),
        KeyL => letter(0x26, b'L'),
        KeyZ => letter(0x2C, b'Z'),
        KeyX => letter(0x2D, b'X'),
        KeyC => letter(0x2E, b'C'),
        KeyV => letter(0x2F, b'V'),
        KeyB => letter(0x30, b'B'),
        KeyN => letter(0x31, b'N'),
        KeyM => letter(0x32, b'M'),
        Digit1 => Some((0x02, b'1')),
        Digit2 => Some((0x03, b'2')),
        Digit3 => Some((0x04, b'3')),
        Digit4 => Some((0x05, b'4')),
        Digit5 => Some((0x06, b'5')),
        Digit6 => Some((0x07, b'6')),
        Digit7 => Some((0x08, b'7')),
        Digit8 => Some((0x09, b'8')),
        Digit9 => Some((0x0A, b'9')),
        Digit0 => Some((0x0B, b'0')),
        Escape => Some((0x01, 0x1B)),
        Backspace => Some((0x0E, 0x08)),
        Tab => Some((0x0F, 0x09)),
        Enter => Some((0x1C, 0x0D)),
        Space => Some((0x39, 0x20)),
        ShiftLeft => Some((0x2A, 0x10)),
        ControlLeft => Some((0x1D, 0x11)),
        AltLeft => Some((0x38, 0x12)),
        ArrowUp => Some((0xE048, 0x26)),
        ArrowLeft => Some((0xE04B, 0x25)),
        ArrowRight => Some((0xE04D, 0x27)),
        ArrowDown => Some((0xE050, 0x28)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stand-in pad's keys, which `victory-hle`'s `LETTER_POSITIONS` and
    /// `FALLBACK_BUTTONS` read: the scan codes and virtual keys have to agree
    /// with that table, or a key on the keyboard presses another button.
    #[test]
    fn the_stand_in_pads_keys_carry_the_codes_the_hle_reads() {
        // (physical key, scan code, virtual key) as gameinput.rs lists them.
        for (code, scan, vk) in [
            (KeyCode::KeyQ, 0x10, b'Q'),
            (KeyCode::KeyW, 0x11, b'W'),
            (KeyCode::KeyE, 0x12, b'E'),
            (KeyCode::KeyI, 0x17, b'I'),
            (KeyCode::KeyA, 0x1E, b'A'),
            (KeyCode::KeyS, 0x1F, b'S'),
            (KeyCode::KeyD, 0x20, b'D'),
            (KeyCode::KeyF, 0x21, b'F'),
            (KeyCode::KeyH, 0x23, b'H'),
            (KeyCode::KeyJ, 0x24, b'J'),
            (KeyCode::KeyK, 0x25, b'K'),
            (KeyCode::KeyL, 0x26, b'L'),
            (KeyCode::KeyZ, 0x2C, b'Z'),
            (KeyCode::KeyX, 0x2D, b'X'),
            (KeyCode::KeyC, 0x2E, b'C'),
            (KeyCode::Escape, 0x01, 0x1B),
            (KeyCode::Tab, 0x0F, 0x09),
            (KeyCode::Enter, 0x1C, 0x0D),
            (KeyCode::Backspace, 0x0E, 0x08),
            (KeyCode::ArrowUp, 0xE048, 0x26),
            (KeyCode::ArrowDown, 0xE050, 0x28),
            (KeyCode::ArrowLeft, 0xE04B, 0x25),
            (KeyCode::ArrowRight, 0xE04D, 0x27),
        ] {
            assert_eq!(scan_and_vk(code), Some((scan, vk)), "{code:?}");
        }
    }

    #[test]
    fn every_key_has_its_own_scan_code() {
        let all = [
            KeyCode::KeyQ,
            KeyCode::KeyW,
            KeyCode::KeyE,
            KeyCode::KeyR,
            KeyCode::KeyT,
            KeyCode::KeyY,
            KeyCode::KeyU,
            KeyCode::KeyI,
            KeyCode::KeyO,
            KeyCode::KeyP,
            KeyCode::KeyA,
            KeyCode::KeyS,
            KeyCode::KeyD,
            KeyCode::KeyF,
            KeyCode::KeyG,
            KeyCode::KeyH,
            KeyCode::KeyJ,
            KeyCode::KeyK,
            KeyCode::KeyL,
            KeyCode::KeyZ,
            KeyCode::KeyX,
            KeyCode::KeyC,
            KeyCode::KeyV,
            KeyCode::KeyB,
            KeyCode::KeyN,
            KeyCode::KeyM,
            KeyCode::Digit1,
            KeyCode::Digit0,
            KeyCode::Escape,
            KeyCode::Space,
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
        ];
        let mut seen = std::collections::HashSet::new();
        for code in all {
            let (scan, _) = scan_and_vk(code).expect("in the table");
            assert!(seen.insert(scan), "{code:?} repeats {scan:#x}");
        }
        assert_eq!(scan_and_vk(KeyCode::F13), None);
    }
}
