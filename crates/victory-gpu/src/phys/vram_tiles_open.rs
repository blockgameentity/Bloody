//! The pages of a demoted tile are opened (`mprotect` back to read/write) with `REG` free (`VICTORY_DEMOTE_OPEN_OUTSIDE`, default
//! on, `=0` = under `REG`, the behaviour before 2026-12-23).
//!
//! **Why (w237).** With the promoter's protects out of `REG`, the demotions were its longest holders: `reg.fault.held_us` 5.29 s
//! (max 66 ms) and `reg.demote.held_us` 3.82 s (max 44 ms), nearly all of it one `mprotect` a tile waiting for the kernel's `mmap_lock`,
//! while `on_backing_written` waited 17.4 s for the lock.
//!
//! **The rule.** A demotion is three steps, with the tile's gate held throughout:
//! 1. Under `REG`: the tile is still live, needs no (further) readback, and no remap of its views is in flight ([`try_open`] books the views,
//!    or the demotion lets `REG` go, waits, and validates again). Then `tile.dead` is set.
//! 2. `REG` free: the pages are opened ([`Opening::run`]).
//! 3. Under `REG`: the tile leaves the registry, its window pages go back to the host import, the map is published.
//!
//! **What nobody can see.** The host bytes are the newest before step 1 ends (the readback is behind us), so a page that opens early shows
//! nothing stale. Until step 3 the tile stays registered and published, so the map never calls a closed page open, a second demoter or
//! a fault finds the owner and waits on the gate (it returns only after step 3: "gone" still means "open"), and no promoter can make
//! the page a tile again under the `mprotect` (it skips a page that has an owner). Who edits a tile's protection without its gate
//! looks at `dead` under `REG`: `snapshots::rearm`, `snapshot_batch`, `on_remapped`'s alias adds. A remap would replace the mapping
//! and drop the view under step 2: it waits for the booking (`phase::remapping`), as it does for the promoter's protects.
//!
//! **Lock order.** Gates -> `REG` -> `ACTIVE`. [`try_open`] never waits, so it may run under `REG`; [`wait_remaps`] waits with gates held
//! but never `REG`: a remap takes no gate while it is booked, so it always ends.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use smallvec::SmallVec;

use super::super::reglock::RegGuard;
use super::{ACTIVE, CHANGE};

static OPENS: AtomicU64 = AtomicU64::new(0);
static OPEN_US: AtomicU64 = AtomicU64::new(0);
static OPEN_MAX_US: AtomicU64 = AtomicU64::new(0);
static REMAP_WAITS: AtomicU64 = AtomicU64::new(0);
static REMAP_WAIT_US: AtomicU64 = AtomicU64::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(in crate::phys) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => super::init_switch(&ON, "VICTORY_DEMOTE_OPEN_OUTSIDE"),
    }
}

/// The views one demotion is opening, as `(start, end)`.
pub(super) struct Booked {
    id: u64,
    ranges: SmallVec<[(u64, u64); 8]>,
}

impl Booked {
    pub(super) fn overlaps(&self, lo: u64, hi: u64) -> bool {
        self.ranges.iter().any(|&(a, b)| a < hi && lo < b)
    }
}

/// A booking of views being opened; ends when dropped.
pub(in crate::phys) struct Opening(u64);

fn remap_over(remaps: &[(u64, u64)], ranges: &[(u64, u64)]) -> bool {
    !remaps.is_empty() && ranges.iter().any(|&(a, l)| remaps.iter().any(|&(lo, hi)| a < hi && lo < a + l))
}

/// Books `ranges` (`(start, len)`), all or none. `None`: a remap of one of them is in flight. Never waits: callable under `REG`.
pub(in crate::phys) fn try_open(ranges: &[(u64, u64)]) -> Option<Opening> {
    let mut state = ACTIVE.lock();
    if remap_over(&state.remaps, ranges) {
        return None;
    }
    let id = NEXT_ID.fetch_add(1, Relaxed);
    state.opens.push(Booked { id, ranges: ranges.iter().map(|&(a, l)| (a, a + l)).collect() });
    Some(Opening(id))
}

/// Waits until no remap of `ranges` is in flight. Never with `REG` held.
pub(in crate::phys) fn wait_remaps(ranges: &[(u64, u64)]) {
    let began = Instant::now();
    let mut state = ACTIVE.lock();
    while remap_over(&state.remaps, ranges) {
        CHANGE.wait(&mut state);
    }
    drop(state);
    REMAP_WAITS.fetch_add(1, Relaxed);
    REMAP_WAIT_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

impl Opening {
    /// Lets `reg` go (its hold ends here, before the syscall), opens the pages, and takes `REG` again for step 3.
    pub(in crate::phys) fn run<'a>(
        &self, reg: RegGuard<'_>, open: impl FnOnce(), relock: impl FnOnce() -> RegGuard<'a>,
    ) -> RegGuard<'a> {
        drop(reg);
        let began = Instant::now();
        open();
        let us = began.elapsed().as_micros() as u64;
        OPENS.fetch_add(1, Relaxed);
        OPEN_US.fetch_add(us, Relaxed);
        OPEN_MAX_US.fetch_max(us, Relaxed);
        relock()
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        let mut state = ACTIVE.lock();
        if let Some(i) = state.opens.iter().position(|b| b.id == self.0) {
            state.opens.swap_remove(i);
        }
        CHANGE.notify_all();
    }
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("calls", OPENS.load(Relaxed)),
        ("us", OPEN_US.load(Relaxed)),
        ("max_us", OPEN_MAX_US.load(Relaxed)),
        ("remap_waits", REMAP_WAITS.load(Relaxed)),
        ("remap_wait_us", REMAP_WAIT_US.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.demote_open.{name}"), v));
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "vram_tiles_open_tests.rs"]
mod tests;
