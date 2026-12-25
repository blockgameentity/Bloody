//! Where `batch::ensure_span`'s walk resumes after a page that is no promotable run.
//!
//! The walk used to step one 64 KiB granule at a time through anything the XMem books do not show
//! as a memfd run (unmapped reservations, VirtualAlloc memory, runs shorter than a granule), asking
//! the books about every granule. A view of a few hundred MiB over a sparse arena is thousands of
//! asks that all answer "nothing" -- and w92 re-asked every such view every 2 s (`vram-promote`,
//! 83 % of a core). The books know where the next run starts, so a hole is crossed in one ask
//! (`VICTORY_VRAM_HOLE_SKIP=0` = the old granule steps).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use victory_devmem::GRANULE;

use crate::phys_run::NextRun;

/// Holes (and runs too short to serve) crossed in one jump.
static JUMPS: AtomicU64 = AtomicU64::new(0);
/// Granules those jumps went over (each used to be one books lookup).
static JUMPED_GRANULES: AtomicU64 = AtomicU64::new(0);
/// Granule steps taken one by one: no hook, or the switch is off.
static STEPS: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_VRAM_HOLE_SKIP").map_or(true, |v| v.trim() != "0");
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether holes are crossed in one jump (default on; `VICTORY_VRAM_HOLE_SKIP=0` = old).
#[inline]
fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// The granule the walk resumes at when `at` is not a promotable run.
///
/// `run_end`: the end of the run that shows `at` but cannot be served (not a memfd, or shorter
/// than a granule from `at`), or `None` when no run shows it (a hole), in which case `next` says
/// where the next run starts. Never less than one granule on, never past `end_page` for a hole
/// with no run after it.
pub(super) fn resume(at: u64, run_end: Option<u64>, next: impl FnOnce() -> NextRun, end_page: u64) -> u64 {
    let step = at.saturating_add(GRANULE);
    if !enabled() {
        STEPS.fetch_add(1, Relaxed);
        return step;
    }
    let target = match run_end {
        Some(end) => end.saturating_add(GRANULE - 1) & !(GRANULE - 1),
        None => match next() {
            NextRun::Unknown => {
                STEPS.fetch_add(1, Relaxed);
                return step;
            }
            NextRun::At(start) => start & !(GRANULE - 1),
            NextRun::Never => end_page,
        },
    };
    let target = target.max(step);
    JUMPS.fetch_add(1, Relaxed);
    JUMPED_GRANULES.fetch_add(target.min(end_page).saturating_sub(at) / GRANULE, Relaxed);
    target
}

/// [`resume`] for a lookup answering from the title memory books.
pub(super) fn resume_in_books(at: u64, run_end: Option<u64>, end_page: u64) -> u64 {
    resume(at, run_end, || crate::phys_run::next_run_start(at), end_page)
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.walk.hole_jumps".into(), JUMPS.load(Relaxed)));
    out.push(("vram_tiles.walk.hole_granules_jumped".into(), JUMPED_GRANULES.load(Relaxed)));
    out.push(("vram_tiles.walk.granule_steps".into(), STEPS.load(Relaxed)));
}

/// Which of the `n` pages of `backing` from page `first` live in a tile now (`phys::census_use`).
pub(crate) fn tiles_among(backing: u64, first: u64, n: usize) -> Vec<bool> {
    let reg = super::REG.lock();
    (0..n as u64).map(|i| reg.get((backing, first + i)).is_some()).collect()
}

#[cfg(test)]
#[path = "vram_tiles_walk_tests.rs"]
mod tests;
