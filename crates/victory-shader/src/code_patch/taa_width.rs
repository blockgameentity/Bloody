//! `VICTORY_OUTPUT` of another aspect than 16:9: `TAA2:CS_TAA2_Resolve` (ours 225f7456a170b50e)
//! measures motion against a reference frame of the output's own aspect.
//!
//! The program turns four motions (in uv, or pixels over the scene's size) into a length by
//! `x * 2560.0` and `y * 1440.0`: literals, though it has the scene's size at hand. They are a
//! reference frame 1440 lines high, so a motion of the same share of the picture weighs the same at
//! every resolution. The console only draws 16:9. In a wider picture the same share of the width is
//! more of the height, so horizontal motion reads low: by 2560 / 3440, 26 %, at 3440x1440, where a
//! pan then keeps more of the old frame than a tilt of the same speed.
//!
//! The rule puts `1440 * width / height` in place of each 2560.0 and leaves 1440.0, so both axes
//! have one unit again: 3440.0 at 3440x1440, 3413.3 at 5120x2160, 2560.0 (no change) at 16:9.
//!
//! On whenever `VICTORY_OUTPUT` asks for such a size; `VICTORY_TAA_WIDTH=0` keeps the title's
//! numbers. The caches are keyed by the number written ([`key_in`]), so a run without
//! `VICTORY_OUTPUT`, or at 16:9, has the key of a plain one.

use super::{code_key, word_at};

/// The switch that names the output's size, and the one that keeps the title's numbers.
pub const OUTPUT: &str = victory_core::output::VAR;
pub const SWITCH: &str = "VICTORY_TAA_WIDTH";

/// The key: the code's length in bytes and its FNV-1a (64-bit), as stored.
const LEN: usize = 7552;
const FNV: u64 = 0x259c_bf58_68b3_b5da;

/// The reference frame, 2560.0 x 1440.0.
const WIDTH: u32 = 0x4520_0000;
const HEIGHT: f32 = 1440.0;

/// The `v_mul_legacy_f32 v, 2560.0, v` of each length, by the byte offset of the instruction and
/// its first word (the literal is the second): the reprojection's error in pixels (a), the same of
/// a second motion (b), the chosen motion vector (c), and the "has it moved a pixel" test (d).
pub const SITES: &[(usize, u32)] = &[
    (0x1030, 0x0E4C_4CFF),
    (0x1090, 0x0E4C_62FF),
    (0x1194, 0x0E4C_88FF),
    (0x1288, 0x0E38_38FF),
];

/// The width to write, by `get` (an env lookup): `None` = the title's own.
fn width_in(get: impl Fn(&str) -> Option<String>) -> Option<f32> {
    if get(SWITCH).is_some_and(|v| v.trim() == "0") {
        return None;
    }
    // An unusable size is off here as everywhere (`output::asked` says so in the log).
    let (w, h) = victory_core::output::parse_switch(get(OUTPUT).as_deref()).ok()??;
    (w * 9 != h * 16).then_some(HEIGHT * w as f32 / h as f32)
}

/// Whether `VICTORY_OUTPUT` asks for a usable size that is not 16:9.
pub(super) fn wide_in(get: impl Fn(&str) -> Option<String>) -> bool {
    matches!(victory_core::output::parse_switch(get(OUTPUT).as_deref()), Ok(Some((w, h))) if w * 9 != h * 16)
}

/// What a cache key holds for `VICTORY_OUTPUT`: the width written, `None` where nothing is.
pub fn key_in(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    width_in(get).map(|w| w.to_string())
}

/// [`width_in`] of this process's environment.
pub fn reference_width() -> Option<f32> {
    width_in(|n| std::env::var(n).ok())
}

/// Whether `code` (as stored) is the program, by its length and its hash.
pub fn matches(code: &[u8]) -> bool {
    code.len() == LEN && code_key(code) == FNV
}

/// Writes `width` into the four places; leaves `code` alone and answers `false` when one of them
/// does not hold the title's words.
pub fn set(code: &mut [u8], width: f32) -> bool {
    if !SITES.iter().all(|&(at, first)| word_at(code, at) == Some(first) && word_at(code, at + 4) == Some(WIDTH)) {
        return false;
    }
    for &(at, _) in SITES {
        code[at + 4..at + 8].copy_from_slice(&width.to_bits().to_le_bytes());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn width(output: Option<&str>, switch: Option<&str>) -> Option<f32> {
        width_in(|n| if n == OUTPUT { output } else { switch }.map(str::to_owned))
    }

    #[test]
    fn only_another_aspect_changes_the_width() {
        assert_eq!(width(Some("3440x1440"), None), Some(3440.0));
        assert_eq!(width(Some("3440x1440"), Some("1")), Some(3440.0));
        assert_eq!(width(Some("2560x1080"), None), Some(1440.0 * 2560.0 / 1080.0));
        for same in [None, Some(""), Some("off"), Some("wide"), Some("2560x1440"), Some("3840x2160"), Some("1920x1080")] {
            assert_eq!(width(same, None), None, "{same:?}");
        }
        assert_eq!(width(Some("3440x1440"), Some("0")), None);
    }

    #[test]
    fn the_four_widths_are_written_and_nothing_else() {
        let mut code = vec![0u8; LEN];
        for &(at, first) in SITES {
            code[at..at + 4].copy_from_slice(&first.to_le_bytes());
            code[at + 4..at + 8].copy_from_slice(&WIDTH.to_le_bytes());
        }
        let before = code.clone();
        assert!(set(&mut code, 3440.0));
        for at in (0..LEN).step_by(4) {
            let site = SITES.iter().any(|&(s, _)| s + 4 == at);
            let want = if site { Some(3440f32.to_bits()) } else { word_at(&before, at) };
            assert_eq!(word_at(&code, at), want, "{at:#x}");
        }
        code.clone_from(&before);
        code[SITES[3].0] ^= 1;
        let other = code.clone();
        assert!(!set(&mut code, 3440.0));
        assert_eq!(code, other, "other words: nothing is written");
    }
}
