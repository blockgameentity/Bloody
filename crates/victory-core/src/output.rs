//! `VICTORY_OUTPUT=WxH`: the output size the title is asked to render at
//! (3440x1440 for a 21:9 screen). Unset, empty, `off` or `0` = the console's own.
//!
//! The one parser of a `WxH` switch: the title patches, the display mode the
//! title is told and the window all read the size from here.

use std::sync::atomic::{AtomicU64, Ordering};

/// The switch's name.
pub const VAR: &str = "VICTORY_OUTPUT";

/// `WxH` in pixels, or `None` for anything that is not a usable size: zero, an
/// odd side, outside 640..=7680 by 360..=4320, taller than wide, or wider than 4:1.
pub fn parse_size(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    let even = w % 2 == 0 && h % 2 == 0;
    let in_range = (640..=7680).contains(&w) && (360..=4320).contains(&h);
    (even && in_range && w >= h && w <= h * 4).then_some((w, h))
}

/// What a value of the switch asks for: `Ok(None)` = off, `Err` = not a usable size.
pub fn parse_switch(value: Option<&str>) -> Result<Option<(u32, u32)>, String> {
    let text = value.unwrap_or("").trim();
    if text.is_empty() || text == "0" || text.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    parse_size(text).map(Some).ok_or_else(|| text.to_owned())
}

/// Bytes of the render-target heap the title was changed to ask for (`0`: it was not changed).
static TARGET_HEAP: AtomicU64 = AtomicU64::new(0);

/// Tells [`target_heap_missing`] the size the patched title asks for.
pub fn expect_target_heap(bytes: u64) {
    TARGET_HEAP.store(bytes, Ordering::Relaxed);
}

/// Called where an allocation of the title's fails, or gets `granted` bytes of the `asked`: says so
/// when it is the render-target heap `VICTORY_OUTPUT` enlarged. The title does not stop there (its
/// own trap is patched out, `victory-game`), so without this line only missing targets would show.
pub fn target_heap_missing(asked: u64, granted: u64) -> bool {
    let ours = asked != 0 && TARGET_HEAP.load(Ordering::Relaxed) == asked;
    if ours {
        tracing::error!(
            asked_mib = asked >> 20,
            granted_mib = granted >> 20,
            output = std::env::var(VAR).unwrap_or_default(),
            "VICTORY_OUTPUT: the title did not get its enlarged render-target heap; expect missing render targets \
             (free memory, or ask for a smaller size)"
        );
    }
    ours
}

/// The size `VICTORY_OUTPUT` asks for, read once. A bad value is logged and counts as off.
pub fn asked() -> Option<(u32, u32)> {
    static ASKED: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        parse_switch(std::env::var(VAR).ok().as_deref()).unwrap_or_else(|value| {
            tracing::warn!(%value, "VICTORY_OUTPUT is not a usable WxH size: ignored");
            None
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_enlarged_heap_is_named() {
        assert!(!target_heap_missing(0, 0) && !target_heap_missing(2955 << 20, 0), "a stock run says nothing");
        expect_target_heap(2955 << 20);
        assert!(target_heap_missing(2955 << 20, 0) && target_heap_missing(2955 << 20, 1 << 30));
        assert!(!target_heap_missing(2199 << 20, 0) && !target_heap_missing(0, 0));
    }

    #[test]
    fn sizes_parse_and_unusable_ones_are_refused() {
        assert_eq!(parse_size("3440x1440"), Some((3440, 1440)));
        assert_eq!(parse_size(" 3840 X 2160 "), Some((3840, 2160)));
        assert_eq!(parse_size("1280x800"), Some((1280, 800)));
        assert_eq!(parse_size("5120x1440"), Some((5120, 1440)));
        for bad in [
            "", "x", "3440", "3440x", "0x0", "0x1440", "3440x0", "3441x1440", "3440x1441", "-3440x1440",
            "320x200", "10000x4000", "7680x4322", "1440x3440", "4000x900", "3440x1440x2", "4294967297x1440",
        ] {
            assert_eq!(parse_size(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_switch_is_off_by_default_and_reports_a_bad_value() {
        for off in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("OFF")] {
            assert_eq!(parse_switch(off), Ok(None), "{off:?}");
        }
        assert_eq!(parse_switch(Some("3440x1440")), Ok(Some((3440, 1440))));
        assert_eq!(parse_switch(Some("wide")), Err("wide".to_owned()));
    }
}
