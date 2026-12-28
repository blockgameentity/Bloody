//! Which submission carries a root-parameter slice, on which lane, and when a
//! writer coming round the ring may reuse it.
//!
//! A slice used to be stamped, when written, with "the graphics queue's next
//! value". That is the carrier only if the list is submitted next on the
//! graphics queue. A list recorded early and submitted later, a list on the
//! async compute lane, or one held behind a title `Wait` (`victory-gpu`'s
//! `record::xqueue`) is carried by another value, possibly of another
//! timeline, so the ring's wait could come back while the GPU still read it.
//!
//! Now a write stamps the slice *pending* (with its ring lap), and the
//! submission that carries it stamps it when it is issued, with its own lane
//! and value ([`carried`]; per lane, the highest). A writer that laps onto a
//! slice ([`claim`]):
//! - pending from the previous lap: skips it (its submission is not issued, so
//!   nothing could be waited for; the writer may be the very thread that
//!   would issue it), and takes the next slice;
//! - pending from an older lap: abandoned (a list recorded and never
//!   submitted, or one held for a whole lap), reused and counted;
//! - carried: waits until both lanes have reached their stamps.
//!
//! [`claim`] is pure: `record::xqueue`'s simulator runs the same rule.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The bit of a graphics stamp that marks a slice written and not carried yet.
pub const PENDING: u64 = 1 << 63;

/// The graphics stamp of a slice written in ring lap `lap`, not carried yet.
pub const fn pending(lap: u64) -> u64 {
    PENDING | (lap & !PENDING)
}

/// What a writer in ring lap `lap` does with a slice stamped `stamps`
/// (`[graphics, compute]`), the lanes having completed `done`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    /// Never used, or every carrier is complete.
    Free,
    /// Written by an older lap and never carried: reused.
    Abandoned,
    /// Written by the previous lap and not carried yet: take another slice.
    Skip,
    /// Carried by work the GPU has not finished: wait for these values (0 =
    /// nothing on that lane), then reuse.
    Wait([u64; 2]),
}

/// See [`Claim`].
pub fn claim(stamps: [u64; 2], lap: u64, done: [u64; 2]) -> Claim {
    let [g, c] = stamps;
    if g & PENDING != 0 {
        let then = g & !PENDING;
        return if then + 1 >= lap { Claim::Skip } else { Claim::Abandoned };
    }
    let need = [if g > done[0] { g } else { 0 }, if c > done[1] { c } else { 0 }];
    if need == [0, 0] { Claim::Free } else { Claim::Wait(need) }
}

/// The stamps a slice gets when carried by `value` on `lane` (0 graphics, 1
/// compute): per lane the highest; a pending graphics stamp is replaced.
pub fn carry(stamps: [u64; 2], lane: usize, value: u64) -> [u64; 2] {
    let [g, c] = stamps;
    let g = if g & PENDING != 0 { 0 } else { g };
    if lane == 0 { [g.max(value), c] } else { [g, c.max(value)] }
}

const SLICES: usize = crate::pipeline::PARAMETERS_SLICES as usize;

/// Per-slice carry metadata packed into one 32-byte aligned slot so a claim, write, or carry
/// touches one cache line instead of three separate 512 KiB arrays.
#[repr(C, align(32))]
struct SliceSlot {
    graphics: AtomicU64,
    compute: AtomicU64,
    lap: AtomicU64,
    _pad: u64,
}

impl SliceSlot {
    const fn new() -> Self {
        Self {
            graphics: AtomicU64::new(0),
            compute: AtomicU64::new(0),
            lap: AtomicU64::new(0),
            _pad: 0,
        }
    }
}

static SLOTS: [SliceSlot; SLICES] = [const { SliceSlot::new() }; SLICES];

pub(crate) static SKIPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ABANDONED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CARRIED_STALE: AtomicU64 = AtomicU64::new(0);
/// Writers that skipped 64 pending slices in a row and took the last anyway.
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);

/// The stamps of slice `idx`.
#[inline]
pub(crate) fn stamps(idx: usize) -> [u64; 2] {
    let s = &SLOTS[idx];
    [s.graphics.load(Relaxed), s.compute.load(Relaxed)]
}

/// Slice `idx` was written in lap `lap`: pending until a submission carries it.
#[inline]
pub(crate) fn written(idx: usize, lap: u64) {
    let s = &SLOTS[idx];
    s.lap.store(lap, Relaxed);
    s.compute.store(0, Relaxed);
    s.graphics.store(pending(lap), Relaxed);
}

/// The lap slice `idx` was last written in: what a list notes beside the index.
#[inline]
pub fn lap_of(idx: usize) -> u64 {
    SLOTS.get(idx).map_or(0, |s| s.lap.load(Relaxed))
}

/// The slices `(idx, lap)` were carried by `value` on `lane` (0 graphics, 1
/// compute). A slice rewritten since (another lap) is left alone.
pub fn carried(slices: &[(u32, u64)], lane: usize, value: u64) {
    for &(idx, lap) in slices {
        let idx = idx as usize;
        if idx >= SLICES || value == 0 {
            continue;
        }
        let s = &SLOTS[idx];
        if s.lap.load(Relaxed) != lap {
            CARRIED_STALE.fetch_add(1, Relaxed);
            continue;
        }
        let [g, c] = carry([s.graphics.load(Relaxed), s.compute.load(Relaxed)], lane, value);
        s.compute.store(c, Relaxed);
        s.graphics.store(g, Relaxed);
    }
}

/// Stamps `(idx, lap)` with both lanes of `point = [graphics, compute]`.
/// Writes `compute` before clearing `PENDING` in `graphics` so concurrent
/// claims either skip on `PENDING` or observe both lane stamps.
pub fn carried_point(slices: &[(u32, u64)], point: [u64; 2]) {
    let [pg, pc] = point;
    if pg == 0 && pc == 0 {
        return;
    }
    for &(idx, lap) in slices {
        let idx = idx as usize;
        if idx >= SLICES {
            continue;
        }
        let s = &SLOTS[idx];
        if s.lap.load(Relaxed) != lap {
            CARRIED_STALE.fetch_add(1, Relaxed);
            continue;
        }
        let cur = [s.graphics.load(Relaxed), s.compute.load(Relaxed)];
        let next = if pc != 0 { carry(cur, 1, pc) } else { cur };
        let [g, c] = if pg != 0 { carry(next, 0, pg) } else { next };
        s.compute.store(c, Relaxed);
        s.graphics.store(g, Relaxed);
    }
}

/// `(skips, abandoned, carried after a rewrite)` so far.
pub fn counts() -> (u64, u64, u64, u64) {
    (SKIPS.load(Relaxed), ABANDONED.load(Relaxed), CARRIED_STALE.load(Relaxed), FORCED.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pending_slice_is_skipped_for_one_lap_then_abandoned() {
        assert_eq!(claim([pending(3), 0], 4, [0, 0]), Claim::Skip);
        assert_eq!(claim([pending(3), 0], 5, [0, 0]), Claim::Abandoned);
        assert_eq!(claim([0, 0], 1, [0, 0]), Claim::Free);
    }

    #[test]
    fn a_carried_slice_waits_for_both_lanes() {
        let s = carry(carry([pending(1), 0], 1, 7), 0, 9);
        assert_eq!(s, [9, 7]);
        assert_eq!(claim(s, 2, [9, 6]), Claim::Wait([0, 7]));
        assert_eq!(claim(s, 2, [8, 7]), Claim::Wait([9, 0]));
        assert_eq!(claim(s, 2, [9, 7]), Claim::Free);
        // Carried on compute only: graphics owes nothing.
        assert_eq!(carry([pending(1), 0], 1, 4), [0, 4]);
    }

    #[test]
    fn carried_point_stamps_both_lanes_and_ignores_stale_laps() {
        let idx = 17usize;
        written(idx, 10);
        assert_eq!(claim(stamps(idx), 11, [0, 0]), Claim::Skip);
        // Stale lap is ignored.
        carried_point(&[(idx as u32, 9)], [5, 8]);
        assert_eq!(claim(stamps(idx), 11, [0, 0]), Claim::Skip);
        // Matching lap stamps both lanes atomically with PENDING cleared.
        carried_point(&[(idx as u32, 10)], [5, 8]);
        assert_eq!(stamps(idx), [5, 8]);
        assert_eq!(claim(stamps(idx), 11, [5, 7]), Claim::Wait([0, 8]));
        assert_eq!(claim(stamps(idx), 11, [4, 8]), Claim::Wait([5, 0]));
        assert_eq!(claim(stamps(idx), 11, [5, 8]), Claim::Free);
    }

    /// The ring under `VICTORY_QUEUE_OVERLAP`: the title records submissions of `per` slices ahead of
    /// their issue (`ahead` of them recorded before the oldest is issued), a submission is issued
    /// with the next value, and the GPU is an adversary that completes only what a writer waits for
    /// or what keeps at most `depth` submissions unfinished. Whatever the depth, a slice is never
    /// rewritten while the value that carried it is above `done`, and a pending (recorded, not issued)
    /// slice is never taken by the lap right behind it.
    fn ring(size: usize, per: usize, depth: u64, ahead: usize, subs: usize) {
        let (mut g, mut c, mut lap) = (vec![0u64; size], vec![0u64; size], vec![0u64; size]);
        let (mut turn, mut issued, mut done) = (0usize, 0u64, 0u64);
        let mut recorded: std::collections::VecDeque<Vec<(usize, u64)>> = Default::default();
        for _ in 0..subs {
            let mut mine = Vec::new();
            for _ in 0..per {
                let mut tries = 0;
                let idx = loop {
                    let t = turn;
                    turn += 1;
                    tries += 1;
                    let (idx, l) = (t % size, (t / size) as u64);
                    if l == 0 {
                        break (idx, l);
                    }
                    match claim([g[idx], c[idx]], l, [done, done]) {
                        Claim::Free | Claim::Abandoned => break (idx, l),
                        Claim::Wait(need) => {
                            done = done.max(need[0]).max(need[1]);
                            break (idx, l);
                        }
                        Claim::Skip => assert!(tries < 64 * 8, "ring starved by pending slices"),
                    }
                };
                let (i, l) = idx;
                if g[i] & PENDING == 0 {
                    assert!(g[i] <= done, "slice {i} rewritten while carrier {} runs (done {done})", g[i]);
                }
                (g[i], c[i], lap[i]) = (pending(l), 0, l);
                mine.push((i, l));
            }
            recorded.push_back(mine);
            if recorded.len() > ahead {
                let slices = recorded.pop_front().unwrap();
                issued += 1;
                for (i, l) in slices {
                    if lap[i] == l {
                        [g[i], c[i]] = carry([g[i], c[i]], 0, issued);
                    }
                }
                // The slot wait: at most `depth` unfinished.
                done = done.max(issued.saturating_sub(depth));
            }
        }
    }

    #[test]
    fn no_slice_is_rewritten_under_its_carrier_at_any_depth() {
        for depth in 1..=4 {
            for ahead in 0..=3 {
                for (size, per) in [(64, 5), (64, 31), (97, 40), (256, 3)] {
                    ring(size, per, depth, ahead, 600);
                }
            }
        }
    }
}
