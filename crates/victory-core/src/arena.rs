//! glibc's malloc arenas: how many of them a run may make (`VICTORY_ARENA_MAX`).
//!
//! [`PLAN` §16 P10](../../../PLAN.md) measured the process at **25 glibc
//! arenas** after a soak, and §3's memory half of the same finding is the
//! **1.5 GiB** that comes with them: every arena is a fresh 64 MiB heap of its
//! own, and a title that has fanned out over 25 of them holds the address space
//! and the untouched pages that the RSS ceiling then budgets for. Capping them
//! is a measurement, not a default: unset, this does nothing and a run is what
//! it was yesterday.
//!
//! The cap has to reach the process **before the driver spawns its threads**:
//! glibc hands an arena to a thread the first time that thread allocates, so a
//! `mallopt` after the title's pools exist changes nothing already made.

/// The most arenas `M_ARENA_MAX` may be set to, and the least.
///
/// 1024 is glibc's own ceiling in effect (the arenas are bounded by
/// `8 * cores` unless this is lowered, so a larger number is the same request
/// as this one); 1 is the only useful floor -- `0` is not a count but the
/// "let glibc decide" answer, which is why [`parse`] refuses it.
const RANGE: std::ops::RangeInclusive<i32> = 1..=1024;

/// `M_ARENA_MAX` from libc: mallopt's parameter name, not exported by every
/// target's `libc`, so it is spelled here (Linux/UAPI `-8`).
#[cfg(target_env = "gnu")]
const M_ARENA_MAX: std::ffi::c_int = -8;

/// What `VICTORY_ARENA_MAX` asks for, if it asks for anything.
///
/// - unset or empty: `None`, and the process keeps glibc's default.
/// - `0` or anything unparsable: logged and ignored (`None`) -- `0` reads as
///   "unlimited" to some callers, and passing it to `mallopt` would silently
///   mean exactly the measured 25-arena behaviour this exists to cap.
/// - any other integer: clamped into `1..=1024`, so `"100000"` is `Some(1024)`
///   and a negative value is `Some(1)` rather than an error.
///
/// Reading the variable is separate from applying it so a test can assert the
/// parsing without touching the environment.
pub fn parse(value: Option<&str>) -> Option<i32> {
    let value = value?;
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let Ok(wanted) = value.parse::<i64>() else {
        tracing::warn!(
            value,
            "VICTORY_ARENA_MAX: not a number; glibc's arena count is left alone"
        );
        return None;
    };
    if wanted == 0 {
        tracing::warn!(
            value,
            "VICTORY_ARENA_MAX: 0 is not a count (glibc reads it as 'decide for me'); the arena count is left alone"
        );
        return None;
    }
    let clamped = wanted.clamp(i64::from(*RANGE.start()), i64::from(*RANGE.end())) as i32;
    if i64::from(clamped) != wanted {
        tracing::warn!(
            value,
            clamped,
            "VICTORY_ARENA_MAX: out of range; clamped into 1..=1024"
        );
    }
    Some(clamped)
}

/// Caps glibc's malloc arenas for this process from `VICTORY_ARENA_MAX`.
///
/// Call it from a binary's `main`, before anything spawns the title's threads;
/// `victory` and `victory-soak` both do. Returns the value that was applied, so
/// a caller can report it. On a target without glibc (or without libc at all)
/// there is nothing to cap: the variable is read and reported but not acted on.
pub fn limit_arenas() -> Option<i32> {
    let requested = std::env::var("VICTORY_ARENA_MAX").ok();
    let arenas = parse(requested.as_deref())?;
    #[cfg(target_env = "gnu")]
    {
        // SAFETY: `mallopt` takes two integers; M_ARENA_MAX only reads the
        // second, and it is already clamped to a count glibc accepts.
        let applied = unsafe { libc::mallopt(M_ARENA_MAX, arenas) };
        if applied == 0 {
            tracing::warn!(
                arenas,
                "VICTORY_ARENA_MAX: this host's malloc refused it; the arena count is unchanged"
            );
            return None;
        }
        tracing::info!(
            arenas,
            "VICTORY_ARENA_MAX: glibc malloc capped at {arenas} arenas (PLAN §16/§3: 25 were measured, 1.5 GiB)"
        );
        return Some(arenas);
    }
    #[cfg(not(target_env = "gnu"))]
    {
        tracing::info!(
            arenas,
            "VICTORY_ARENA_MAX: this target has no glibc arenas; nothing to cap"
        );
        Some(arenas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_asks_for_nothing() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("   ")), None);
    }

    #[test]
    fn zero_is_not_a_count() {
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some(" 0 ")), None);
    }

    #[test]
    fn garbage_is_ignored() {
        assert_eq!(parse(Some("garbage")), None);
        assert_eq!(parse(Some("4 arenas")), None);
        assert_eq!(parse(Some("-")), None);
    }

    #[test]
    fn a_count_is_taken() {
        assert_eq!(parse(Some("4")), Some(4));
        assert_eq!(parse(Some(" 4 ")), Some(4));
        assert_eq!(parse(Some("1")), Some(1));
        assert_eq!(parse(Some("1024")), Some(1024));
    }

    #[test]
    fn out_of_range_is_clamped() {
        assert_eq!(parse(Some("100000")), Some(1024));
        assert_eq!(parse(Some("1025")), Some(1024));
        assert_eq!(parse(Some("-2")), Some(1));
        assert_eq!(parse(Some("999999999999999999999")), None);
    }
}
