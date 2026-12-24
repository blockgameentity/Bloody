//! Which `execute_indirect` calls have their argument words read for the telemetry.
//!
//! The read is the whole cost of `indirect_stats::note` (w239-vis: 5.3 s of the job threads for 1.2M calls, 4.4 us each: the
//! words were last written by the card, so each is a line fetched from memory, after the promoted-granule and readable-span
//! checks), and nothing but the 10 s log and the `indirect.*` counters uses it. So about one call in
//! `VICTORY_INDIRECT_STATS_EVERY` (default 8, `=1` or `=0` = every call, as before) is read and stands for the calls since
//! the last one read, itself included: `calls` stays exact, `nonzero` and `unread` become estimates and never pass it.
//! The gap is random, since a frame's calls come in the same order every frame. The first [`WHOLE`] calls of a kind on
//! a thread are all read, so a kind that is rare is counted as before. A frame dump's audit reads every call.

use std::cell::Cell;

use super::KINDS;

/// Calls of each kind on each thread that are all read.
pub(super) const WHOLE: u32 = 64;

struct Gap {
    seen: Cell<u32>,
    /// Calls since the last one read.
    since: Cell<u32>,
    /// ... and how many of them until the next read.
    next: Cell<u32>,
}

thread_local! {
    static GAPS: [Gap; KINDS] = const { [const { Gap { seen: Cell::new(0), since: Cell::new(0), next: Cell::new(1) } }; KINDS] };
    static RNG: Cell<u32> = const { Cell::new(0x9e37_79b9) };
    #[cfg(test)]
    pub(super) static TEST_EVERY: Cell<Option<u32>> = const { Cell::new(None) };
}

#[inline]
pub(super) fn every() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_EVERY.with(Cell::get) {
        return n;
    }
    static EVERY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let v = EVERY.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    init_every(&EVERY)
}

#[cold]
fn init_every(slot: &std::sync::atomic::AtomicU32) -> u32 {
    let v = std::env::var("VICTORY_INDIRECT_STATS_EVERY")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .map_or(8, |n: u32| n.clamp(1, 1024));
    slot.store(v, std::sync::atomic::Ordering::Relaxed);
    v
}

/// How many calls this one stands for when its words are to be read, `None` when they are not.
#[inline]
pub(super) fn due(bucket: usize) -> Option<u32> {
    let every = every();
    if every == 1 || crate::frame_dump::enabled() {
        return Some(1);
    }
    GAPS.with(|gaps| {
        let g = &gaps[bucket];
        if g.seen.get() < WHOLE {
            g.seen.set(g.seen.get() + 1);
            return Some(1);
        }
        let since = g.since.get() + 1;
        if since < g.next.get() {
            g.since.set(since);
            return None;
        }
        g.since.set(0);
        g.next.set(gap(every));
        Some(since)
    })
}

/// A gap of 1 to `2 * every - 1` calls, `every` on average.
#[inline]
fn gap(every: u32) -> u32 {
    RNG.with(|r| {
        let mut x = r.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        r.set(x);
        1 + ((u64::from(x) * u64::from(2 * every - 1)) >> 32) as u32
    })
}

/// This thread starts over (tests).
#[cfg(test)]
pub(super) fn reset_here() {
    GAPS.with(|gaps| gaps.iter().for_each(|g| (g.seen.set(0), g.since.set(0), g.next.set(1)).0));
}
