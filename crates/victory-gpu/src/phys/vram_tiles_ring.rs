//! The pre-skinning output ring gets no sparse tiles (`VICTORY_SKIN_RING_HOST`; unset/`1` = VRAM shadow, `host`/`2` = host memory, `0` = old).
//!
//! **The defect (RW tiles, `VICTORY_VRAM_TILES_GPU_WRITTEN=1`)**, the same one `vram_tiles_args.rs` fixes for indirect arguments: a command
//! names the host import or the VRAM tile of a page at the moment it is *recorded*, and the promoter publishes whenever it likes. A skinning
//! dispatch recorded while its ring page is host writes the host import; the page is promoted (the tile is a copy of the bytes from before
//! the dispatch ran); the mesh draw recorded after reads the tile and gets the ring's previous content: vertices of another frame or another
//! character. The promoter copies without waiting for any GPU work, and a recorded, unsubmitted list cannot be waited for at all. It also
//! promotes 64 KiB at a time, which cuts the 50 MiB view at its first gap.
//!
//! **The rule.** The buffers a ped skinning kernel writes (`skin_alloc::keep_ring_host`) are kept off tiles from the first dispatch on: a
//! tile already there is read back and demoted, the promoter skips the pages. By default the whole buffer may still become one VRAM shadow
//! (`vram_shadow.rs`): one window over the whole range, published after a GPU wait. w244 kept it off shadows too and paid +12.5 ms/frame
//! (`CS_PedStandardSkinning_*` 0.026 -> 2.0 ms a bind over PCIe). `host` is that behaviour.
//!
//! **Not covered.** The first dispatch per buffer: a draw of an earlier list recorded against a tile. One frame. The one switch to the
//! shadow: the GPU wait covers what was submitted, so a list recorded before the window was published and submitted after the copy writes
//! the stale host bytes. One frame, once per shadow (`ring_host.unshadowed` counts the dispatches recorded before a shadow served them).
//! A range is never released: title memory reused after the ring is freed stays off tiles. Hooked from `vram_shadow::note_dispatch`, so
//! with shadows off (`VICTORY_VRAM_SHADOW=0`) the ring is not noted at all.
//!
//! Counters `vram_tiles.ring_host.{mode,ranges,notes,memo_hits,demoted,skips,overflow,unshadowed,fast_tracked,shadows}`.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::{Mutex, RwLock};
use victory_devmem::GRANULE;

/// Ring buffers are a handful of large allocations.
const MOST: usize = 64;
/// The most bytes one view keeps: a view of a whole heap is no ring.
const RANGE_MOST: u64 = 256 << 20;

/// Page-rounded `[lo, hi)`, disjoint and never touching.
static RANGES: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);
/// Moves with every change of [`RANGES`] (under its lock).
static VERSION: AtomicU64 = AtomicU64::new(0);
static NOTES: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static SKIPS: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
static MEMO_HITS: AtomicU64 = AtomicU64::new(0);
static UNSHADOWED: AtomicU64 = AtomicU64::new(0);
static SHADOWS: AtomicU64 = AtomicU64::new(0);
/// Ranges that had their one early shadow attempt.
static FAST_TRACKED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// What `VICTORY_SKIN_RING_HOST` asks for the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Not noted: tiles and shadows treat it as any buffer.
    Off = 1,
    /// No tiles; a VRAM shadow may take it (default).
    Shadow = 2,
    /// No tiles and no shadow: host memory.
    Host = 3,
}

static MODE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Off,
        2 => Mode::Shadow,
        3 => Mode::Host,
        _ => {
            let mode = parse(std::env::var_os("VICTORY_SKIN_RING_HOST").as_deref());
            MODE.store(mode as u8, Relaxed);
            mode
        }
    }
}

fn parse(value: Option<&std::ffi::OsStr>) -> Mode {
    match value {
        Some(v) if v == "0" => Mode::Off,
        Some(v) if v == "host" || v == "2" => Mode::Host,
        _ => Mode::Shadow,
    }
}

/// Whether skinning output is noted at all.
pub(crate) fn switch() -> bool {
    mode() != Mode::Off
}

/// The tile map generation: a note that found nothing to do stays right until it moves.
pub(crate) fn generation() -> u64 {
    super::super::generation()
}

/// A repeat the caller answered from its own memo.
pub(crate) fn memo_hits(n: u64) {
    MEMO_HITS.fetch_add(n, Relaxed);
}

/// Whether `[start, start + len)` may not be shadowed (`host` mode).
pub(crate) fn kept_from_shadows(start: u64, len: u64) -> bool {
    mode() == Mode::Host && overlaps(start, len)
}

/// A dispatch writes a kept range that no shadow serves yet: its output goes to host memory.
pub(crate) fn note_unshadowed() {
    UNSHADOWED.fetch_add(1, Relaxed);
}

/// Tests: [`note_unshadowed`] calls so far.
#[cfg(test)]
pub(crate) fn test_unshadowed() -> u64 {
    UNSHADOWED.load(Relaxed)
}

/// Tests: no range kept (the list is bounded, and touching ranges merge).
#[cfg(test)]
pub(crate) fn test_reset() {
    let mut ranges = RANGES.write();
    ranges.clear();
    ANY.store(false, Release);
    VERSION.fetch_add(1, Release);
}

/// Whether the shadow worker may skip its age delay for `[start, start + len)`: a range wholly inside the ring, once. The delay only
/// filters short-lived buffers; creation waits for the GPU either way.
pub(crate) fn fast_track(start: u64, len: u64) -> bool {
    if mode() != Mode::Shadow || empty() || !within(start, len) {
        return false;
    }
    let mut tried = FAST_TRACKED.lock();
    if tried.len() >= MOST || tried.contains(&(start, len)) {
        return false;
    }
    tried.push((start, len));
    true
}

/// A shadow was made over `[start, start + len)`.
pub(crate) fn note_shadow(start: u64, len: u64) {
    if overlaps(start, len) {
        SHADOWS.fetch_add(1, Relaxed);
    }
}

fn within(start: u64, len: u64) -> bool {
    RANGES.read().iter().any(|&(a, b)| a <= start && start.saturating_add(len) <= b)
}

/// Whether ring pages have to be kept: tiles on, GPU-written pages allowed to be tiles, switch on.
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if super::TEST_TRACKING.load(Relaxed) {
        return true;
    }
    switch() && super::super::enabled() && super::allowed()
}

/// A skinning dispatch writes `[start, start + len)`. Returns the live tiles sent home.
pub(crate) fn note(start: u64, len: u64) -> u64 {
    if len == 0 || start < 0x10000 || !active() {
        return 0;
    }
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len.min(RANGE_MOST)).div_ceil(GRANULE).saturating_mul(GRANULE);
    NOTES.fetch_add(1, Relaxed);
    let known = RANGES.read().iter().any(|&(a, b)| a <= lo && hi <= b);
    if !known && !add(lo, hi) {
        OVERFLOW.fetch_add(1, Relaxed);
        return 0;
    }
    // A repeat is free unless a promotion that was in flight at the first note landed since.
    if known && !super::super::owns(lo, hi - lo) {
        return 0;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    // The range is published before the demotion: `batch`'s `any_on_host` check under `REG` then refuses an in-flight promotion.
    let demoted = super::super::sync::demote_written_range(lo, hi - lo);
    DEMOTED.fetch_add(demoted, Relaxed);
    if !known {
        tracing::info!(start = format_args!("{lo:#x}"), len = hi - lo, demoted, mode = ?mode(), "vram_tiles: skinning output kept off tiles");
    }
    demoted
}

/// Enters `[lo, hi)`, merged with what it overlaps or touches; `false` when the list is full.
fn add(mut lo: u64, mut hi: u64) -> bool {
    let mut ranges = RANGES.write();
    let touches = |&(a, b): &(u64, u64), lo: u64, hi: u64| a <= hi && lo <= b;
    if ranges.len() >= MOST && !ranges.iter().any(|r| touches(r, lo, hi)) {
        return false;
    }
    while let Some(i) = ranges.iter().position(|r| touches(r, lo, hi)) {
        let (a, b) = ranges.swap_remove(i);
        (lo, hi) = (lo.min(a), hi.max(b));
    }
    ranges.push((lo, hi));
    ANY.store(true, Release);
    VERSION.fetch_add(1, Release);
    true
}

/// The version of the kept ranges: what [`overlaps`] said holds until it moves (read it before asking).
#[inline]
pub(crate) fn version() -> u64 {
    VERSION.load(Acquire)
}

/// Whether nothing was ever kept (the callers' cheap exit).
#[inline]
pub(crate) fn empty() -> bool {
    !ANY.load(Acquire)
}

/// Whether `[start, start + len)` meets a kept page.
pub(crate) fn overlaps(start: u64, len: u64) -> bool {
    !empty() && RANGES.read().iter().any(|&(a, b)| start < b && a < start.saturating_add(len))
}

/// Whether the page at `va` is kept on the host.
#[inline]
pub(super) fn contains(va: u64) -> bool {
    !empty() && overlaps(va, 1)
}

/// [`contains`] for any alias of a page.
#[inline]
pub(super) fn any(vas: &[u64]) -> bool {
    !empty() && vas.iter().any(|&va| overlaps(va, 1))
}

/// A skip the promoter counted.
pub(super) fn skipped() {
    SKIPS.fetch_add(1, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        // 2 = shadow (default), 3 = host.
        ("mode", mode() as u64),
        ("ranges", RANGES.read().len() as u64),
        ("memo_hits", MEMO_HITS.load(Relaxed)),
        ("unshadowed", UNSHADOWED.load(Relaxed)),
        ("fast_tracked", FAST_TRACKED.lock().len() as u64),
        ("shadows", SHADOWS.load(Relaxed)),
        ("notes", NOTES.load(Relaxed)),
        ("demoted", DEMOTED.load(Relaxed)),
        ("skips", SKIPS.load(Relaxed)),
        ("overflow", OVERFLOW.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.ring_host.{n}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_ring_tests.rs"]
mod tests;
