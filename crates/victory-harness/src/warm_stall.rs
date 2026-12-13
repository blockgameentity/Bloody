//! A stall bound for the offline warm (`victory translate --warm`): the child
//! prints a line whenever its shader or pipeline counts move, so no stdout line
//! for `limit` means it is hung (b25: a translator panic killed a worker and the
//! warm sat for 5 h at ~1.6 CPUs until the wall-clock limit).

use std::time::Duration;

/// Default silence, minutes (`VICTORY_WARM_STALL_MIN`, `0` = no bound).
pub const DEFAULT_MIN: u64 = 20;

/// The bound: `VICTORY_WARM_STALL_MIN` minutes, `None` when switched off.
pub fn limit() -> Option<Duration> {
    let min = std::env::var("VICTORY_WARM_STALL_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_MIN);
    (min > 0).then(|| Duration::from_secs(min * 60))
}

/// True when the last stdout line was `silent_for` ago and that is past `limit`.
pub fn stalled(silent_for: Duration, limit: Option<Duration>) -> bool {
    limit.is_some_and(|l| silent_for >= l)
}

/// The message of a stopped warm.
pub fn message(limit: Duration, last: &str) -> String {
    format!(
        "translate --warm printed nothing for {} min (VICTORY_WARM_STALL_MIN) and was stopped; last line: {last}",
        limit.as_secs() / 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_past_the_limit_is_a_stall_and_off_is_never() {
        let l = Some(Duration::from_secs(1200));
        assert!(!stalled(Duration::from_secs(1199), l));
        assert!(stalled(Duration::from_secs(1200), l));
        assert!(!stalled(Duration::from_secs(99999), None));
    }

    #[test]
    fn the_message_names_the_minutes_and_the_last_line() {
        let m = message(Duration::from_secs(1200), "warm-up      5 shaders so far");
        assert!(m.contains("20 min") && m.contains("5 shaders so far"), "{m}");
    }
}
