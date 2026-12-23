//! Where one `promote_batch` of the `vram-promote` worker spends its time, and the one change that
//! was clear without a profile: the batch's `mprotect`s.
//!
//! w103 (side 4: `vram-promote` 81 % of a core, 198 ms/frame): 568 drains, 467 of them fruitless
//! and paced (`pace_slept_us` 114 ms in all, i.e. the fruitless walks cost ~0.1 ms each, so the
//! pacing is applied and is not where the time went). The other 101 drains promoted 25,977 tiles
//! (1.65 GB) and took 57.7 s of thread CPU = 2.2 ms of CPU per 64 KiB tile. Those drains are never
//! paced (a drain that promoted something is not delayed: placement in VRAM is what makes the
//! kernels fast). The suspects inside one `promote_batch`, per tile: one `protect_read` (an
//! `mprotect` per alias range, each a write of the process' mmap lock and a TLB shootdown to the
//! 30+ title threads) and, per batch, up to three full `publish` rebuilds of the span map
//! (65k alias pages in a `BTreeMap`) taken under the registry lock.
//!
//! * Phase timers (`vram_tiles.async.phase.*_{wall,cpu}_us`): wall and thread CPU of the scan, the
//!   tile creation (with its protects), the protects alone, the upload (copy, submit, fence), the
//!   bind/ready stretch, the punch, and the time spent waiting for `REG`/`MAKE`. CPU far above wall
//!   share = work; wall far above CPU = a wait. Read them from `counters-*.json`.
//! * `VICTORY_VRAM_PROMOTE_BATCH_PROTECT` (default on; `=0` = one protect per tile, the old way):
//!   the tiles of a batch are protected in one go, the alias pages of the whole batch merged into
//!   contiguous ranges (tiles of a run have contiguous aliases: 128 tiles x 2.5 aliases = ~300
//!   mprotects become a handful). Any failure undoes the batch's protection and falls back to the
//!   per-tile path, so a refused range demotes exactly the tile it did before.
//! * `VICTORY_VRAM_PROMOTE_PUBLISH_ONCE` (default on; `=0` old): the publish after binding
//!   aliases is skipped when the tile-creation publish follows in the same batch.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

use super::super::vram_host;

macro_rules! cells {
    ($($name:ident),* $(,)?) => { $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)* };
}

cells!(
    SCAN_WALL, SCAN_CPU, MAKE_WALL, MAKE_CPU, PROTECT_WALL, PROTECT_CPU, UPLOAD_WALL, UPLOAD_CPU,
    BIND_WALL, BIND_CPU, BUDGET_WALL, BUDGET_CPU, HELD_SUM, HELD_MAX, HELD_COUNT, PUNCH_WALL, PUNCH_CPU, REG_WAIT_WALL, MAKE_WAIT_WALL, BATCHES,
    TILES_MADE, PROTECT_CALLS, PROTECT_FALLBACKS, PUBLISH_SKIPPED, UPLOAD_SEEK_US, UPLOAD_MAP_US, UPLOAD_SUBMIT_US,
    PROTECT_BATCHES, PROTECT_PAGES, PROTECT_ADJACENT, PROTECT_MAX_US, PROTECT_OVER_5MS,
);

/// The ranges of the previous batch's protect (the promote worker is one thread), to count how many ranges of
/// a batch touch one of them: those calls one protect over the whole walk would merge into the previous one.
static LAST_RANGES: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

#[derive(Default)]
struct ProtectScratch {
    none_vas: Vec<u64>,
    read_vas: Vec<u64>,
    none: Vec<(u64, u64)>,
    read: Vec<(u64, u64)>,
    merged: Vec<(u64, u64)>,
}

thread_local! {
    static PROTECT_SCRATCH: std::cell::RefCell<ProtectScratch> = const {
        std::cell::RefCell::new(ProtectScratch {
            none_vas: Vec::new(),
            read_vas: Vec::new(),
            none: Vec::new(),
            read: Vec::new(),
            merged: Vec::new(),
        })
    };
}

fn merge_sorted_pair(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut Vec<(u64, u64)>) {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].0 <= b[j].0 {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

fn count_touching_sorted(cur: &[(u64, u64)], prev: &[(u64, u64)]) -> u64 {
    let mut touching = 0u64;
    let mut j = 0usize;
    for &(a, l) in cur {
        let a_end = a.saturating_add(l);
        while j < prev.len() && prev[j].0.saturating_add(prev[j].1) < a {
            j += 1;
        }
        let mut k = j;
        while k < prev.len() && prev[k].0 <= a_end {
            let (b, m) = prev[k];
            if a == b.saturating_add(m) || a_end == b {
                touching += 1;
                break;
            }
            k += 1;
        }
    }
    touching
}

/// Counts a batch protect of sorted disjoint `ranges` (`none` and `read`): batches, 4 KiB pages, and
/// `protect_adjacent`, the ranges that start where a range of the previous batch ended or end where one began.
fn note_protect_sorted(ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    PROTECT_BATCHES.fetch_add(1, Relaxed);
    PROTECT_PAGES.fetch_add(ranges.iter().map(|r| r.1 / 4096).sum::<u64>(), Relaxed);
    let mut last = LAST_RANGES.lock();
    let touching = count_touching_sorted(ranges, &last);
    PROTECT_ADJACENT.fetch_add(touching, Relaxed);
    last.clear();
    last.extend_from_slice(ranges);
}

#[cfg(test)]
fn note_protect(ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    note_protect_sorted(&sorted);
}

/// A timed stretch: wall and thread CPU added to two counters on [`Self::end`].
pub(super) struct Span {
    wall: Instant,
    cpu: u64,
}

impl Span {
    pub(super) fn begin() -> Self {
        Self { wall: Instant::now(), cpu: crate::host_os::thread_cpu_us() }
    }

    pub(super) fn end(self, wall: &AtomicU64, cpu: &AtomicU64) {
        wall.fetch_add(self.wall.elapsed().as_micros() as u64, Relaxed);
        cpu.fetch_add(crate::host_os::thread_cpu_us().saturating_sub(self.cpu), Relaxed);
    }
}

/// How long the worker holds `REG` in one scope (title threads that fault on a protected tile page
/// wait for it: `vram_tiles_sync`).
pub(super) struct Held(Instant);

impl Held {
    pub(super) fn now() -> Self {
        Self(Instant::now())
    }

    pub(super) fn end(self) {
        let us = self.0.elapsed().as_micros() as u64;
        HELD_SUM.fetch_add(us, Relaxed);
        HELD_COUNT.fetch_add(1, Relaxed);
        HELD_MAX.fetch_max(us, Relaxed);
    }
}

/// Locks `m`, adding the time the lock took to `wait` (microseconds).
pub(super) fn timed_lock<'a, T>(m: &'a parking_lot::Mutex<T>, wait: &AtomicU64) -> parking_lot::MutexGuard<'a, T> {
    if let Some(g) = m.try_lock() {
        return g;
    }
    let t = Instant::now();
    let g = m.lock();
    wait.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    g
}

fn on(var: &str) -> bool {
    std::env::var(var).map_or(true, |v| v.trim() != "0")
}

/// Whether a batch's tiles are protected in one go (default on).
#[inline]
pub(super) fn batch_protect() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = on("VICTORY_VRAM_PROMOTE_BATCH_PROTECT");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
    }
}

/// Whether the worker waits for its copy fences by polling with sleeps instead of blocking in the
/// driver (`VICTORY_VRAM_PROMOTE_FENCE_POLL=1`; default off: not shown to cost CPU yet, read
/// `phase.upload_cpu_us` against `upload_wall_us` first).
#[inline]
pub(super) fn fence_poll() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_VRAM_PROMOTE_FENCE_POLL").is_ok_and(|v| v.trim() == "1");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
    }
}

/// Whether the alias publish is folded into the tile-creation publish (default on).
#[inline]
pub(super) fn publish_once() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = on("VICTORY_VRAM_PROMOTE_PUBLISH_ONCE");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
    }
}

/// Whether `promote_batch` takes its tile slots and the books' views before `REG` instead of under it (default on,
/// `VICTORY_VRAM_REG_OUT=0` = under it, the old way; see the comment at the make phase).
#[inline]
pub(super) fn reg_out() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = on("VICTORY_VRAM_REG_OUT");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
    }
}

fn plan_protect_into(tiles: &[(&[u64], bool)], s: &mut ProtectScratch) {
    s.none_vas.clear();
    s.read_vas.clear();
    for &(aliases, prot_none) in tiles {
        if prot_none {
            s.none_vas.extend_from_slice(aliases);
        } else {
            s.read_vas.extend_from_slice(aliases);
        }
    }
    super::fast::coalesce_page_ranges_into(&mut s.none_vas, &mut s.none);
    super::fast::coalesce_page_ranges_into(&mut s.read_vas, &mut s.read);
}

/// The alias pages of a batch's tiles as the fewest contiguous ranges: `(PROT_NONE ranges, PROT_READ
/// ranges)`, each sorted, disjoint and merged. `tiles`: `(alias pages, protect none)` per tile.
#[cfg(test)]
pub(super) fn plan_protect(tiles: &[(&[u64], bool)]) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let mut s = ProtectScratch::default();
    plan_protect_into(tiles, &mut s);
    (s.none, s.read)
}

/// The protection of one tile as it was: `PROT_NONE` (a GPU-written tile) or `PROT_READ` over its alias
/// pages (`fast`: merged, else one range per page).
pub(super) fn protect_one(prot_none: bool, added: &[u64], fast: bool) -> Result<(), String> {
    let run = |ranges: &[(u64, u64)]| {
        let t = Span::begin();
        PROTECT_CALLS.fetch_add(ranges.len() as u64, Relaxed);
        let r = if prot_none { vram_host::protect(ranges) } else { vram_host::protect_read(ranges) };
        t.end(&PROTECT_WALL, &PROTECT_CPU);
        r
    };
    if fast {
        PROTECT_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            let ProtectScratch { none_vas, none, .. } = &mut *s;
            none_vas.clear();
            none_vas.extend_from_slice(added);
            super::fast::coalesce_page_ranges_into(none_vas, none);
            run(none)
        })
    } else {
        let mut ranges = smallvec::SmallVec::<[(u64, u64); 8]>::with_capacity(added.len());
        ranges.extend(added.iter().map(|&a| (a, GRANULE)));
        run(&ranges)
    }
}

/// All tiles of a batch protected with the merged ranges of [`plan_protect_into`]. `false`: something was
/// refused and every range protected here is undone; the caller protects tile by tile.
pub(super) fn protect_batch(tiles: &[(&[u64], bool)], fast: bool) -> bool {
    let _ = fast;
    PROTECT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        plan_protect_into(tiles, &mut s);
        if s.none.is_empty() {
            note_protect_sorted(&s.read);
        } else if s.read.is_empty() {
            note_protect_sorted(&s.none);
        } else {
            let ProtectScratch { none, read, merged, .. } = &mut *s;
            merge_sorted_pair(none, read, merged);
            note_protect_sorted(merged);
        }
        let t = Span::begin();
        let clock = Instant::now();
        PROTECT_CALLS.fetch_add((s.none.len() + s.read.len()) as u64, Relaxed);
        let ok = (s.none.is_empty() || vram_host::protect(&s.none).is_ok()) && {
            let ok = s.read.is_empty() || vram_host::protect_read(&s.read).is_ok();
            if !ok && !s.none.is_empty() {
                vram_host::unprotect(&s.none);
            }
            ok
        };
        t.end(&PROTECT_WALL, &PROTECT_CPU);
        let us = clock.elapsed().as_micros() as u64;
        PROTECT_MAX_US.fetch_max(us, Relaxed);
        if us > 5_000 {
            PROTECT_OVER_5MS.fetch_add(1, Relaxed);
        }
        if !ok {
            PROTECT_FALLBACKS.fetch_add(1, Relaxed);
        }
        ok
    })
}

/// A tile whose protection was refused leaves the registry as it did before batching.
pub(super) fn fail_tile(
    reg: &mut TileRegistry<Arc<super::TileState>>,
    key: PageKey,
    tile: &Arc<super::TileState>,
    now: u64,
    fast: bool,
) {
    if fast {
        reg.demote_page_cooldown(key, now, 30, 3, false);
    } else {
        reg.demote_page(key, true, false);
    }
    tile.ready.set(false);
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("scan_wall_us", &SCAN_WALL), ("scan_cpu_us", &SCAN_CPU),
        ("make_wall_us", &MAKE_WALL), ("make_cpu_us", &MAKE_CPU),
        ("protect_wall_us", &PROTECT_WALL), ("protect_cpu_us", &PROTECT_CPU),
        ("upload_wall_us", &UPLOAD_WALL), ("upload_cpu_us", &UPLOAD_CPU),
        ("upload_seek_us", &UPLOAD_SEEK_US), ("upload_map_us", &UPLOAD_MAP_US), ("upload_submit_us", &UPLOAD_SUBMIT_US),
        ("bind_wall_us", &BIND_WALL), ("bind_cpu_us", &BIND_CPU),
        ("punch_wall_us", &PUNCH_WALL), ("punch_cpu_us", &PUNCH_CPU),
        ("budget_wall_us", &BUDGET_WALL), ("budget_cpu_us", &BUDGET_CPU),
        ("reg_held_us", &HELD_SUM), ("reg_held_scopes", &HELD_COUNT), ("reg_held_max_us", &HELD_MAX),
        ("reg_wait_us", &REG_WAIT_WALL), ("make_lock_wait_us", &MAKE_WAIT_WALL),
        ("batches", &BATCHES), ("tiles_made", &TILES_MADE),
        ("protect_calls", &PROTECT_CALLS), ("protect_fallbacks", &PROTECT_FALLBACKS),
        ("publish_skipped", &PUBLISH_SKIPPED),
        ("protect_batches", &PROTECT_BATCHES), ("protect_pages", &PROTECT_PAGES), ("protect_adjacent", &PROTECT_ADJACENT),
        ("protect_max_us", &PROTECT_MAX_US), ("protect_over_5ms", &PROTECT_OVER_5MS),
    ] {
        out.push((format!("vram_tiles.async.phase.{name}"), cell.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_phase_tests.rs"]
mod tests;
