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

static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The next number in the recording order of held writes and value waits.
pub(crate) fn next_seq() -> u64 {
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Holds list `list`'s bottom-of-pipe write.
pub(crate) fn hold(list: This, at: u64, what: Written, bytes: usize) {
    let seq = next_seq();
    HELD.lock().get_or_insert_with(HashMap::new).entry(list as usize).or_default().push((at, what, bytes, seq));
}

/// The writes held for `list` with their recording order (they leave the hold).
pub(crate) fn take_ordered(list: This) -> Vec<(u64, Written, usize, u64)> {
    HELD.lock().as_mut().and_then(|m| m.remove(&(list as usize))).unwrap_or_default()
}

/// A list reset: what it held goes with the recording.
pub(crate) fn forget(list: This) {
    if let Some(m) = HELD.lock().as_mut() {
        m.remove(&(list as usize));
    }
}

/// Waits (bounded) until every lane has completed what it issued so far.
pub(crate) fn drain() {
    let Some(shared) = crate::record::shared_if_open() else { return };
    let mut lanes = Vec::with_capacity(2);
    {
        let r = shared.lock();
        lanes.push((r.timeline_arc(), r.last_issued()));
    }
    if let Some(c) = shared.lock_compute() {
        lanes.push((c.timeline_arc(), c.last_issued()));
    }
    let began = Instant::now();
    for (timeline, value) in lanes {
        loop {
            match timeline.value() {
                Ok(now) if now >= value => break,
                Ok(_) if began.elapsed() < Duration::from_secs(10) => std::thread::sleep(Duration::from_micros(200)),
                Ok(now) => {
                    tracing::warn!(value, now, "fence serialize: a lane did not complete in 10 s; telling the value anyway");
                    break;
                }
                Err(e) => {
                    tracing::warn!(%e, "fence serialize: the timeline could not be read");
                    break;
                }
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
    let mut writes = Vec::new();
    if let Some(m) = HELD.lock().as_mut() {
        for l in lists {
            writes.extend(m.remove(&(*l as usize)).unwrap_or_default().into_iter().map(|(a, w, b, _)| (a, w, b)));
        }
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
