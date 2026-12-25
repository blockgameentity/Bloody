//! `VICTORY_FENCE_SERIALIZE=1` (off by default): what the title reads as "the GPU is done"
//! is told only once the GPU *is* done.
//!
//! Without a host D3D12 (Linux) two title-visible completions are told early:
//! - a queue's `Signal` sets the fence when the title calls it (`queue::signal`);
//! - a list's bottom-of-pipe value writes and query results (`list::defer_write`) are written
//!   when the title *records* them, before the list is even submitted.
//!
//! The title reuses transient memory (vertex/constant rings, indirect arguments) once a fence
//! says the GPU passed it, so an early value lets it overwrite data the GPU has not read yet.
//! With the switch, a `Signal` first waits until both lanes have completed everything issued so
//! far, and a list's writes are held and done once its submission has completed. Slow by design:
//! an A/B for whether early completion is what the picture shows, not the fix.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::object::This;
use crate::queue::Written;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_FENCE_SERIALIZE").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::warn!("VICTORY_FENCE_SERIALIZE=1: fences and bottom-of-pipe writes are told after the GPU completes (slow)");
        }
        on
    })
}

/// Writes held per list (the title's list pointer), done after its submission completes, with
/// their recording order ([`next_seq`]).
static HELD: Mutex<Option<HashMap<usize, Vec<(u64, Written, usize, u64)>>>> = Mutex::new(None);
/// Number of lists currently in `HELD`, allowing lock-free fast paths when empty.
static HELD_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The next number in the recording order of held writes and value waits.
pub(crate) fn next_seq() -> u64 {
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Reserves `n` consecutive numbers in the recording order, returning the first.
pub(crate) fn next_seq_range(n: u64) -> u64 {
    SEQ.fetch_add(n, std::sync::atomic::Ordering::Relaxed)
}

/// Holds list `list`'s bottom-of-pipe write.
pub(crate) fn hold(list: This, at: u64, what: Written, bytes: usize) {
    hold_with_seq(list, at, what, bytes, next_seq());
}

/// Holds list `list`'s bottom-of-pipe write using a sequence number captured at the call.
pub(crate) fn hold_with_seq(list: This, at: u64, what: Written, bytes: usize, seq: u64) {
    let mut guard = HELD.lock();
    let m = guard.get_or_insert_with(HashMap::new);
    m.entry(list as usize).or_default().push((at, what, bytes, seq));
    HELD_COUNT.store(m.len(), std::sync::atomic::Ordering::Release);
}

/// The writes held for `list` with their recording order (they leave the hold).
pub(crate) fn take_ordered(list: This) -> Vec<(u64, Written, usize, u64)> {
    if HELD_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut guard = HELD.lock();
    let Some(m) = guard.as_mut() else {
        return Vec::new();
    };
    let taken = m.remove(&(list as usize)).unwrap_or_default();
    HELD_COUNT.store(m.len(), std::sync::atomic::Ordering::Release);
    taken
}

/// A list reset: what it held goes with the recording.
pub(crate) fn forget(list: This) {
    if HELD_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = HELD.lock();
    if let Some(m) = guard.as_mut() {
        if m.remove(&(list as usize)).is_some() {
            HELD_COUNT.store(m.len(), std::sync::atomic::Ordering::Release);
        }
    }
}

/// Waits (bounded) until every lane has completed what it issued so far.
pub(crate) fn drain() {
    let Some(shared) = crate::record::shared_if_open() else { return };
    let mut lanes = smallvec::SmallVec::<[_; 2]>::new();
    {
        let r = shared.lock();
        lanes.push((r.timeline_arc(), r.last_issued()));
    }
    if let Some(c) = shared.lock_compute() {
        lanes.push((c.timeline_arc(), c.last_issued()));
    }
    let limit = Duration::from_secs(10);
    let began = Instant::now();
    for (timeline, value) in lanes {
        let remaining = limit.saturating_sub(began.elapsed());
        match timeline.wait_up_to(value, remaining) {
            Ok(true) => {}
            Ok(false) => {
                let now = timeline.value().unwrap_or(0);
                tracing::warn!(value, now, "fence serialize: a lane did not complete in 10 s; telling the value anyway");
            }
            Err(e) => {
                tracing::warn!(%e, "fence serialize: the timeline could not be read");
            }
        }
    }
    static WAITED_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let us = WAITED_US.fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        tracing::info!(drains = n, waited_ms = us / 1000, "fence serialize: drains so far");
    }
}

/// The writes held for `lists`, in list order (they leave the hold).
pub(crate) fn take(lists: &[This]) -> Vec<(u64, Written, usize)> {
    if HELD_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 || lists.is_empty() {
        return Vec::new();
    }
    let mut writes = Vec::new();
    let mut guard = HELD.lock();
    if let Some(m) = guard.as_mut() {
        for l in lists {
            if let Some(items) = m.remove(&(*l as usize)) {
                writes.extend(items.into_iter().map(|(a, w, b, _)| (a, w, b)));
            }
        }
        HELD_COUNT.store(m.len(), std::sync::atomic::Ordering::Release);
    }
    writes
}

/// After `lists` were submitted: waits for the GPU, then does their held writes in order.
pub(crate) fn submitted(lists: &[This]) {
    let writes = take(lists);
    if writes.is_empty() {
        return;
    }
    drain();
    for (at, what, bytes) in writes {
        if let Written::Value(v) = what {
            crate::list::value_wait_diag::wrote(at, v);
        }
        what.write(at as *mut u8, bytes);
    }
}

/// The held 64-bit values for `at` (`Written::Value` only), with the list that holds each
/// (diagnostics: `list::value_wait_diag`).
pub(crate) fn held_values_at(at: u64) -> Vec<(usize, u64)> {
    if HELD_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(m) = HELD.lock().as_ref() {
        for (list, writes) in m {
            for &(a, what, _, _) in writes {
                if a == at {
                    if let Written::Value(v) = what {
                        out.push((*list, v));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_count_tracks_hold_forget_take_and_queries() {
        let _serial = crate::test_serial::lock();
        let l1 = 0x1001 as This;
        let l2 = 0x1002 as This;
        assert!(take_ordered(l1).is_empty());
        assert!(take(&[l1, l2]).is_empty());
        assert!(held_values_at(0x5000).is_empty());
        assert_eq!(HELD_COUNT.load(std::sync::atomic::Ordering::Acquire), 0);

        hold(l1, 0x5000, Written::Value(7), 8);
        hold(l2, 0x5000, Written::Value(9), 8);
        assert_eq!(HELD_COUNT.load(std::sync::atomic::Ordering::Acquire), 2);
        let vals = held_values_at(0x5000);
        assert_eq!(vals.len(), 2);

        let taken = take_ordered(l1);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].0, 0x5000);
        assert_eq!(HELD_COUNT.load(std::sync::atomic::Ordering::Acquire), 1);

        forget(l2);
        assert_eq!(HELD_COUNT.load(std::sync::atomic::Ordering::Acquire), 0);
        assert!(held_values_at(0x5000).is_empty());

        hold(l1, 0x6000, Written::Value(3), 4);
        assert_eq!(take(&[l1]).len(), 1);
        assert_eq!(HELD_COUNT.load(std::sync::atomic::Ordering::Acquire), 0);
    }
}
