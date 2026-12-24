//! When the child's `smaps_rollup` is walked for its proportional set size.
//!
//! The walk visits every page of the child (100-400 ms of a 17 GiB title) and holds *its* `mmap_lock` for reading,
//! so the title's `mmap` calls wait behind it: once a second was a stall the harness put into its own measurement.
//! Between walks `VmRSS`, which the soak reads anyway, bounds how far PSS can have grown.

use std::time::Duration;

/// The least time between two walks.
const LEAST: Duration = Duration::from_secs(1);
/// The most: `VmRSS` misses growth that an unmapped alias hides.
const MOST: Duration = Duration::from_secs(5);
/// Resident growth or fall since the last walk that asks for another.
const RSS_STEP: u64 = 512 << 20;
/// Closer to the ceiling than this, every [`LEAST`] is checked.
const NEAR_CEILING: u64 = 2 << 30;

/// Whether a walk is due `since` the last one, which found `pss` at a resident size of `rss_then`; `ceiling` 0 = none.
pub(crate) fn due(since: Duration, pss: u64, rss_then: u64, rss_now: u64, ceiling: u64) -> bool {
    let at_most = pss.saturating_add(rss_now.saturating_sub(rss_then));
    since >= LEAST
        && (since >= MOST
            || rss_now.abs_diff(rss_then) >= RSS_STEP
            || (ceiling > 0 && at_most.saturating_add(NEAR_CEILING) >= ceiling))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_steady_child_is_walked_every_five_seconds() {
        let ask = |ms| due(Duration::from_millis(ms), 11 * GIB, 17 * GIB, 17 * GIB, 20 * GIB);
        assert!(!ask(1_000));
        assert!(!ask(4_999));
        assert!(ask(5_000));
    }

    #[test]
    fn growth_and_a_near_ceiling_are_checked_every_second() {
        let second = Duration::from_secs(1);
        assert!(due(second, 11 * GIB, 17 * GIB, 18 * GIB, 20 * GIB), "grew");
        assert!(due(second, 18 * GIB, 24 * GIB, 24 * GIB, 20 * GIB), "near the ceiling");
        assert!(!due(second, 18 * GIB, 24 * GIB, 24 * GIB, 0), "no ceiling");
        assert!(!due(Duration::from_millis(900), 19 * GIB, 24 * GIB, 30 * GIB, 20 * GIB), "never more often");
    }
}
