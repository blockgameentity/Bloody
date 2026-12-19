//! How many submissions the GPU still held when the next one began to record
//! (`ring.*` in `counters-*.json`).
//!
//! The ring depth says how many submissions *may* be in flight; the clock join of `perf queue
//! anatomy` infers the depth a run had (w116: asked 6 and 8, "found 4"). This is the direct
//! reading, taken at the one place that matters: after the slot wait, before recording submission
//! `k`, `issued - completed` is what the card has queued while this thread records. `0` is a GPU
//! that ran dry on *our* path (the record + submit that follows is idle time); a histogram that
//! sits at the depth is a ring that is the limit, one that sits at 1-2 is a title or a hold that
//! hands work over late (deeper rings then buy nothing).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Buckets: `0..=BUCKETS-2` submissions in flight, the last is "that many or more".
const BUCKETS: usize = 10;

static SUBMITS: AtomicU64 = AtomicU64::new(0);
static SUM: AtomicU64 = AtomicU64::new(0);
static HIST: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static EFF: AtomicU64 = AtomicU64::new(0);
static GROWN: AtomicU64 = AtomicU64::new(0);

/// The banks in rotation now (`VICTORY_QUEUE_OVERLAP=auto` raises it, `grown` = true).
pub(super) fn set_eff(banks: usize, grown: bool) {
    EFF.store(banks as u64, Relaxed);
    GROWN.fetch_add(u64::from(grown), Relaxed);
}

/// One graphics submission about to record, `issued` the last value handed to the queue and
/// `completed` the one the GPU reached.
pub(super) fn note(issued: u64, completed: u64) {
    let in_flight = issued.saturating_sub(completed);
    SUBMITS.fetch_add(1, Relaxed);
    SUM.fetch_add(in_flight, Relaxed);
    HIST[(in_flight as usize).min(BUCKETS - 1)].fetch_add(1, Relaxed);
}

/// `(name, value)` rows: `submits`, `in_flight_sum`, `dry` (nothing queued) and `in_flight_<n>`.
pub fn counts() -> Vec<(String, u64)> {
    let mut out = vec![
        ("ring.submits".to_owned(), SUBMITS.load(Relaxed)),
        ("ring.in_flight_sum".to_owned(), SUM.load(Relaxed)),
        ("ring.dry".to_owned(), HIST[0].load(Relaxed)),
        ("ring.eff_depth".to_owned(), EFF.load(Relaxed)),
        ("ring.grown".to_owned(), GROWN.load(Relaxed)),
    ];
    out.extend(
        HIST.iter()
            .enumerate()
            .map(|(n, c)| (format!("ring.in_flight_{n}"), c.load(Relaxed))),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queue_with_nothing_unfinished_is_dry_and_deep_ones_land_in_the_last_bucket() {
        let before = counts();
        note(10, 10);
        note(10, 8);
        note(100, 1);
        note(3, 9); // a reading that raced ahead of the issue count: never negative
        let after = counts();
        let d = |name: &str| {
            let v =
                |c: &[(String, u64)]| c.iter().find(|(n, _)| n == name).map(|(_, v)| *v).unwrap();
            v(&after) - v(&before)
        };
        assert_eq!(d("ring.submits"), 4);
        assert_eq!(d("ring.dry"), 2);
        assert_eq!(d("ring.in_flight_2"), 1);
        assert_eq!(d("ring.in_flight_9"), 1);
        assert_eq!(d("ring.in_flight_sum"), 2 + 99);
    }
}
