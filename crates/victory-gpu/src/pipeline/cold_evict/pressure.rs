//! Whether the process is over the cold eviction's memory threshold, asked without walking its pages each time.
//!
//! `/proc/self/smaps_rollup` walks every page (100-400 ms of a 17 GiB title) with `mmap_lock` held for reading, so
//! every `mmap`/`mprotect` of the title waits behind it. `VmRSS` costs one small read: the walk is made only when
//! it cannot answer, and again only once it has moved by [`RSS_STEP_MIB`] and [`WALK_GAP`] has passed.

use std::time::{Duration, Instant};

/// Margin (MiB) for the `VmRSS` answer: per-task `rss_stat` counts lag behind.
const RSS_MARGIN_MIB: u64 = 64;
/// How far `VmRSS` must move (MiB) before a walk's answer is asked again.
const RSS_STEP_MIB: u64 = 512;
/// The least time between two walks.
const WALK_GAP: Duration = Duration::from_secs(10);

/// What the last walk said, and the `VmRSS` it was made at.
#[derive(Default)]
pub(super) struct Gate {
    walked: Option<(Instant, u64, bool)>,
}

impl Gate {
    /// Whether PSS is at least `threshold_mib` (`0` = never). `rss` and `pss` answer in MiB.
    pub(super) fn over(
        &mut self,
        threshold_mib: u64,
        now: Instant,
        rss: impl FnOnce() -> Option<u64>,
        pss: impl FnOnce() -> Option<u64>,
    ) -> bool {
        if threshold_mib == 0 {
            return false;
        }
        let rss = rss();
        // PSS is never above RSS.
        if rss.is_some_and(|r| r.saturating_add(RSS_MARGIN_MIB) < threshold_mib) {
            return false;
        }
        let rss = rss.unwrap_or(0);
        if let Some((at, at_rss, over)) = self.walked
            && (now.saturating_duration_since(at) < WALK_GAP || rss.abs_diff(at_rss) < RSS_STEP_MIB)
        {
            return over;
        }
        let over = pss().is_some_and(|p| p >= threshold_mib);
        self.walked = Some((now, rss, over));
        over
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn a_low_rss_or_no_threshold_never_walks() {
        let mut gate = Gate::default();
        let walk = || -> Option<u64> { panic!("walked") };
        assert!(!gate.over(0, Instant::now(), || Some(20_000), walk));
        assert!(!gate.over(10_240, Instant::now(), || Some(7_000), walk));
    }

    #[test]
    fn a_walk_is_repeated_only_after_the_gap_and_a_moved_rss() {
        let (mut gate, walks, start) = (Gate::default(), Cell::new(0), Instant::now());
        let mut ask = |secs: u64, rss: u64, pss: u64| {
            gate.over(
                10_240,
                start + Duration::from_secs(secs),
                || Some(rss),
                || {
                    walks.set(walks.get() + 1);
                    Some(pss)
                },
            )
        };
        assert!(ask(0, 17_000, 12_000));
        assert_eq!(walks.get(), 1);
        assert!(ask(5, 25_000, 9_000), "inside the gap the last answer stands");
        assert!(ask(60, 17_400, 9_000), "an RSS that did not move is the same answer");
        assert_eq!(walks.get(), 1);
        assert!(!ask(61, 16_000, 9_000));
        assert_eq!(walks.get(), 2);
        assert!(!ask(200, 7_000, 12_000), "a low RSS answers without a walk");
        assert_eq!(walks.get(), 2);
    }
}
