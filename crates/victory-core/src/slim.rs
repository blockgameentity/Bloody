//! `VICTORY_HOST_SLIM` (runtime, on, `=0` = old, no warm): the cuts of our own host memory that change no answer, all at once.
//!
//! Each cut has a variable of its own that wins over this one (`=0` leaves it out, `=1` turns it on alone):
//! `VICTORY_VIEW_NUMBERS` (index of the views table), `VICTORY_SHADER_BORROW` (title containers read from the kept
//! file), `VICTORY_CRIT_RING_LAZY` (recorder rings), `VICTORY_TABLE_STORE_SMALL` (big root-table array), `VICTORY_DROP_SKIPPED`
//! (page cache of pack reads kept while there was room goes when there is none; w411: 1.66 GB).
//! Not measured yet and off: `VICTORY_SCRATCH_POOL=1` (tile upload buffers in one bounded pool), `VICTORY_TWIN_INDEX=1` (a shader twin is
//! found without reading every kept container). `VICTORY_HOST_SLIM=1` turns these on too.

/// Whether the cut named by the variable `name` is on. Reads the environment: keep the answer.
pub fn wanted(name: &str) -> bool {
    decide(std::env::var(name).ok().as_deref(), std::env::var("VICTORY_HOST_SLIM").ok().as_deref())
}

fn decide(own: Option<&str>, all: Option<&str>) -> bool {
    match own.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => v != "0",
        None => all.map(str::trim) != Some("0"),
    }
}

/// As [`wanted`] for a cut that is off until its own variable or `VICTORY_HOST_SLIM=1` asks for it.
pub fn asked(name: &str) -> bool {
    decide_asked(std::env::var(name).ok().as_deref(), std::env::var("VICTORY_HOST_SLIM").ok().as_deref())
}

/// `VICTORY_HOST_TRIM_V2` (runtime, default on, `=0|off|false` = old, no warm): W2-10 host/VRAM trim bundle:
/// caps deferred read-once page-cache retention at 256 MiB, purges thread-local mimalloc heaps on
/// heavy-churn background workers (`tex-make`, `tex-prep`, `heap-fresh`, `heap-publish`,
/// `retire-free`), and places driver `prefers_dedicated`-only images (<= 64 MiB) in shared
/// `image_block` pools instead of dedicated `VkDeviceMemory` allocations.
#[inline]
pub fn host_trim_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_on(std::env::var("VICTORY_HOST_TRIM_V2").ok().as_deref()))
}

fn parse_on(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")),
    }
}

fn decide_asked(own: Option<&str>, all: Option<&str>) -> bool {
    decide(own, Some(all.filter(|v| !v.trim().is_empty()).unwrap_or("0")))
}

#[cfg(test)]
mod tests {
    use super::{decide, decide_asked};

    #[test]
    fn a_cut_follows_the_common_switch_unless_its_own_says_otherwise() {
        assert!(decide(None, None), "on by default");
        assert!(decide(None, Some("1")) && !decide(None, Some("0")));
        assert!(decide(Some("1"), None) && !decide(Some("0"), Some("1")));
        assert!(decide(Some(" "), Some("1")), "an empty variable says nothing");
    }

    #[test]
    fn a_cut_that_is_off_waits_for_a_variable_that_says_something() {
        assert!(!decide_asked(None, None), "off by default");
        assert!(decide_asked(None, Some("1")) && decide_asked(Some("1"), None));
        assert!(!decide_asked(Some("0"), Some("1")) && !decide_asked(None, Some("0")));
        for empty in ["", " "] {
            assert!(!decide_asked(None, Some(empty)), "an empty VICTORY_HOST_SLIM says nothing");
        }
    }

    #[test]
    fn host_trim_v2_parses_default_on() {
        assert!(super::parse_on(None));
        assert!(super::parse_on(Some("")));
        assert!(!super::parse_on(Some("0")));
        assert!(!super::parse_on(Some("false")));
        assert!(!super::parse_on(Some("off")));
        assert!(super::parse_on(Some("1")));
        assert!(super::parse_on(Some(" 1 ")));
        assert!(super::parse_on(Some("true")));
        assert!(super::parse_on(Some("on")));
    }
}
