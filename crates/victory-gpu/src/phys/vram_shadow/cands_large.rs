//! `VICTORY_SHADOW_CANDS_LARGE` (default on, `=0` = old): large ranges have room of their own among the candidates.
//!
//! **The evidence (w400, w401: one binary, minutes apart).** The table of candidates fills up with small ranges written in one frame only and
//! stays full for the run (`cands.rs`); from then on a range gets a shadow only if it wins a place another one just left. In w401 it was full 8 s
//! after the first world frame. The two ped skinning rings (`0x7096000000` 25 MiB, `0x7092e00000` 50 MiB) were first written 22 s after
//! it, were turned away to the end (`ring_host.shadows` 0, `unshadowed` 1,029,690) and skinning took 380 to 730 us a dispatch over PCIe; in w400 the
//! first dispatch came before the table was full: both shadowed in 0.5 s, 15 us. `0x7355d18580` and `0x7355e1c580` (2.8 MB, a
//! blend shape graph's output) were made in one tick in w400; in w401 the first of them won a place and the second did not.
//!
//! **The rule.** A large range (nothing is armed for it before its move is due, `large_move.rs`) is counted apart: up to [`MAX_LARGE`], whatever
//! the small ones do. One sighted while the old rule had no room is `late`: it needs [`LATE_HITS`] distinct frames, not two. A move leaves one
//! frame's hole (a list recorded before it and issued after it writes the title's memory, `vram_tiles_ring.rs`), which a range written every frame
//! heals in the next one; a range written twice in a run would not. One short of its hits that nothing wrote for
//! `VICTORY_VRAM_SHADOW_UNRIPE_MS` leaves the table. A range a shadow serves is not proposed again (it was, every 1.5 s, to be refused
//! as `overlap`). Bans, screen, standing views and budget decide as before.
//!
//! Counters `vram_shadow.cands.large.{held,taken,turned_away,expired,moved_late}` (`taken` = sightings the old rule would have lost, `moved_late` =
//! late ranges handed to a creation; `shadow-verdict|` says what became of them).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::cands::MAX;
use super::{Cand, Cands};

/// Large candidates kept at once; a run writes some hundreds of large ranges.
const MAX_LARGE: usize = 1024;
/// Distinct frames that must have written a late range.
const LATE_HITS: u32 = 8;

static HELD: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);
static LARGE_AWAY: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);
static MOVED_LATE: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests: `=0`, on this thread only.
    pub(super) static TEST_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn on() -> bool {
    #[cfg(test)]
    if TEST_OFF.with(std::cell::Cell::get) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADOW_CANDS_LARGE").map_or(true, |v| v.trim() != "0"))
}

fn is_large(len: u64) -> bool {
    len >= super::min_bytes() && len >= super::counters::LONGEST
}

/// Whether `range` goes by the rule here.
pub(super) fn is(range: (u64, u64)) -> bool {
    is_large(range.1) && on()
}

/// Whether a sighting of `[start, start + len)` says nothing new: a shadow serves it.
pub(super) fn skips(start: u64, len: u64) -> bool {
    is((start, len)) && super::serves(start, len)
}

/// A candidate was handed to a creation.
pub(super) fn moved(late: bool) {
    MOVED_LATE.fetch_add(u64::from(late), Relaxed);
}

impl Cand {
    /// The hits it needs where others need `hits`.
    pub(super) fn need(&self, hits: u32) -> u32 {
        if self.late {
            let watched = super::large_move::watches(super::min_bytes());
            hits.max(super::knobs::promote_v4::late_hits(LATE_HITS, watched))
        } else {
            hits
        }
    }
}

impl Cands {
    /// The large ranges the small ones' limit does not count (all are counted with the switch off).
    pub(super) fn large_counted(&self) -> usize {
        if on() { self.large } else { 0 }
    }

    /// The candidate `range`, made by `fresh` when it is not there.
    pub(super) fn enter(&mut self, range: (u64, u64), fresh: impl FnOnce() -> Cand) -> &mut Cand {
        // What the old rule says to a range it does not know.
        let room = self.seen.len() <= MAX;
        let large = &mut self.large;
        let e = self.seen.entry(range).or_insert_with(|| {
            super::C_CANDIDATES.fetch_add(1, Relaxed);
            *large += usize::from(is_large(range.1));
            fresh()
        });
        if !room && is(range) && !crate::phys::pool_promote::skip_late_penalty(range.0, range.1, super::max_bytes()) {
            TAKEN.fetch_add(1, Relaxed);
            // One that is ripe already waits for the worker only.
            e.late |= e.hits < super::min_hits();
        }
        e
    }

    pub(super) fn takes_large(&self, range: (u64, u64)) -> bool {
        let cap = super::knobs::promote_v4::max_large(MAX_LARGE);
        let takes = self.large < cap || self.seen.contains_key(&range);
        if takes && self.large >= MAX_LARGE {
            super::knobs::promote_v4::note_large_headroom_taken();
        }
        LARGE_AWAY.fetch_add(u64::from(!takes), Relaxed);
        takes
    }

    /// The worker's tick, after it took the ripe ones: drops the large ranges nothing writes any more and counts the rest.
    pub(super) fn settle_large(&mut self, hits: u32, idle: Duration) {
        let before = self.seen.len();
        let effective_idle = if super::knobs::promote_v4::enabled() {
            idle.min(super::knobs::promote_v4::UNRIPE_IDLE)
        } else {
            idle
        };
        if on() {
            self.seen.retain(|k, e| !is_large(k.1) || e.due || e.hits >= e.need(hits) || e.last.elapsed() < effective_idle);
        }
        EXPIRED.fetch_add((before - self.seen.len()) as u64, Relaxed);
        self.large = self.seen.keys().filter(|k| is_large(k.1)).count();
        HELD.store(self.large as u64, Relaxed);
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("held", &HELD), ("taken", &TAKEN), ("turned_away", &LARGE_AWAY), ("expired", &EXPIRED), ("moved_late", &MOVED_LATE)] {
        out.push((format!("vram_shadow.cands.large.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "tests_cands_large.rs"]
mod tests;
