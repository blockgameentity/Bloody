//! Failed captures: which are tried again, and how often.

use super::*;

#[inline]
fn contains_ascii_icase(haystack: &str, needle: &[u8]) -> bool {
    let hay = haystack.as_bytes();
    hay.len() >= needle.len()
        && hay.windows(needle.len()).any(|w| {
            w.iter()
                .zip(needle)
                .all(|(h, n)| h.to_ascii_lowercase() == *n)
        })
}

/// Whether a driver answer is about the driver's state at that moment, not about
/// the data it was given: `VK_ERROR_UNKNOWN` (the refusal storms of b11..b14) or an
/// allocation failure. A stored binary refused this way is still good.
pub(crate) fn transient(why: &str) -> bool {
    contains_ascii_icase(why, b"unknown error")
        || contains_ascii_icase(why, b"error_unknown")
        || contains_ascii_icase(why, b"allocation has failed")
        || contains_ascii_icase(why, b"out_of_host_memory")
        || contains_ascii_icase(why, b"out_of_device_memory")
}

/// `VICTORY_BINARY_KEEP_ON_TRANSIENT=0` = the old behaviour: any refused import
/// drops the stored entry (b14: 29 entries the warm had just built were dropped
/// and recompiled cold, 4-12 s each, during a storm of `VK_ERROR_UNKNOWN`).
pub(super) fn keep_on_transient() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BINARY_KEEP_ON_TRANSIENT").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_CAPTURE_RETRIES=<n>` (default 2, 0 = old): how many times a capture
/// create refused for a transient driver state is asked again.
pub(super) fn capture_retries() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CAPTURE_RETRIES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Wait before capture retry `attempt` (1-based): `VICTORY_CAPTURE_RETRY_MS` (250) times it.
pub(super) fn capture_backoff(attempt: u32) -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("VICTORY_CAPTURE_RETRY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250));
    std::time::Duration::from_millis(ms * u64::from(attempt))
}

/// Logs the reason of a store failure (it was a `debug!` nobody saw): the first
/// eight, then powers of two (`n` is the counter just incremented).
pub(super) fn note_failure(what: &str, why: &str, n: &AtomicU64, is_transient: bool) {
    let n = n.load(Relaxed);
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(n, transient = is_transient, %why, "pipeline binary store: {what}");
    }
}
