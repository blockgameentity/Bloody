//! `placement.*` counters: how much GPU traffic of a plain run crosses PCIe, without a frame dump.
//!
//! Title GPU buffers are host RAM imported into Vulkan (read and written over PCIe) unless they were
//! promoted to VRAM tiles (`phys::vram_tiles`). A dispatch or draw names its buffers through its root
//! tables; this census sums the bytes of those views by **access** (a UAV is written, a SRV or CBV only
//! read), by **placement** (VRAM tile, VRAM pool chunk, host import) and, for host views, by **why it is not
//! in VRAM** (`Why`: mixed/seam, cooling, banned, pinned, excluded, gpu-written, not promoted yet,
//! tiles off ...). The census frame's dispatches are the traffic of one frame; the soak report divides
//! the sums by `placement.frames` (`placement_runtime`).
//!
//! * Bytes are **view bytes**, an upper bound of what a shader touches (a 40 MB heap view of a kernel
//!   that reads one cache line counts 40 MB); `frame-dump` + `placement` (harness) says which of them
//!   a kernel really names.
//! * Cost: one census frame in [`DEFAULT_EVERY`] (`VICTORY_PLACEMENT_EVERY=N`, `1` = every frame, `0` or
//!   `VICTORY_PLACEMENT_STATS=0` = off). The classification of a range is cached per thread for the
//!   frame (one `REG` lock per distinct range, not per dispatch); the totals are flushed to the atomics
//!   once per dispatch. Draws are sampled 1 in [`DRAW_SAMPLE`] and weighted.
//! * `placement.stamp.*`: descriptor stamps by answer (tile / host import) with their view bytes,
//!   batched per thread; not a traffic measure (a stamp is a publish, not an access) but it says how
//!   many views the title hands the GPU at all and where they land.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Once;

use rustc_hash::FxHashMap;

use crate::counters::memory;
use crate::placement_defer as defer;

/// Census frames: one in this many (`VICTORY_PLACEMENT_EVERY`).
pub(crate) const DEFAULT_EVERY: u64 = 16;
/// Draws resolved: one in this many, each counted with this weight.
pub(crate) const DRAW_SAMPLE: u64 = 8;

/// Why a host view is not in VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Why {
    /// Tiles are not active on this device (`VICTORY_VRAM_TILES` off, UMA, no sparse window).
    TilesOff,
    /// Part of the view is a tile and part is not (a view over a shared boundary page): kept whole on host.
    Mixed,
    /// The GPU writes these pages and `VICTORY_VRAM_TILES_GPU_WRITTEN` is off.
    GpuWritten,
    /// A page is cooling after a CPU write.
    Cooling,
    /// A page is host-banned for good.
    Banned,
    /// A host import of the range is in flight.
    Pinned,
    /// Excluded from tiles (texture source, VA exclusion, rejected view).
    Excluded,
    /// No memfd run backs the range (a plain heap allocation).
    NoRun,
    /// Nothing prevents promotion: not requested or not done yet.
    NotPromoted,
    /// In the title's pool with neither shadow nor tile (tiles are on, so no chunk was made for it). Why is not asked: the question has effects.
    Pool,
}

pub(crate) const WHYS: [Why; 10] = [
    Why::TilesOff,
    Why::Mixed,
    Why::GpuWritten,
    Why::Cooling,
    Why::Banned,
    Why::Pinned,
    Why::Excluded,
    Why::NoRun,
    Why::NotPromoted,
    Why::Pool,
];

impl Why {
    pub(crate) fn slug(self) -> &'static str {
        match self {
            Why::TilesOff => "tiles_off",
            Why::Mixed => "mixed",
            Why::GpuWritten => "gpu_written",
            Why::Cooling => "cooling",
            Why::Banned => "banned",
            Why::Pinned => "pinned",
            Why::Excluded => "excluded",
            Why::NoRun => "no_run",
            Why::NotPromoted => "not_promoted",
            Why::Pool => "pool",
        }
    }

    fn index(self) -> usize {
        WHYS.iter().position(|w| *w == self).unwrap_or(0)
    }

    /// The reason `phys::vram_tiles::uncovered_reason` names.
    pub(crate) fn from_reason(reason: &str) -> Why {
        match reason {
            "gpu_written" | "gpu_writable" => Why::GpuWritten,
            "va_excluded" | "view_rejected" => Why::Excluded,
            "import_pinned" => Why::Pinned,
            "no_memfd_run" => Why::NoRun,
            "host_banned" => Why::Banned,
            "cooling" => Why::Cooling,
            // Every page is owned yet the view is not whole: the seam of a mixed view.
            "none" => Why::Mixed,
            _ => Why::NotPromoted,
        }
    }
}

/// Where a view's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Class {
    /// VRAM tiles of the sparse window.
    Tile,
    /// A VRAM pool chunk.
    Pool,
    /// A host import, read and written over PCIe.
    Host(Why),
}

/// Read or written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Read = 0,
    Write = 1,
}

const ACCESS: [&str; ROWS] = ["read", "write", "skipped.read", "skipped.write"];
const ROWS: usize = 4;
/// Cells of one access: tile, pool, then one per [`Why`].
const CELLS: usize = 2 + WHYS.len();

fn cell(c: Class) -> usize {
    match c {
        Class::Tile => 0,
        Class::Pool => 1,
        Class::Host(w) => 2 + w.index(),
    }
}

fn cell_name(i: usize) -> String {
    match i {
        0 => "tile".to_owned(),
        1 => "pool".to_owned(),
        n => format!("host.{}", WHYS[n - 2].slug()),
    }
}

/// Bytes and view counts of one census, by access and cell. Plain data so a test can drive it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    /// Rows: read, write, then the same two for dispatches that never run (see [`Tally::add_skipped`]).
    pub bytes: [[u64; CELLS]; ROWS],
    pub views: [[u64; CELLS]; ROWS],
    /// Bytes of dispatches that run, by access (read, write), the title's memory class of the address (`counters::memory`,
    /// `wc`|`uc`|`cached`|`other`) and where they are (`[0]` = VRAM, `[1]` = a host import). `wc` outside the pool is
    /// the title's write-combined heaps.
    pub mem: [[[u64; 2]; memory::CLASSES]; 2],
    /// Host bytes of dispatches that run, by access, that are only the length given to a raw pointer of unknown size
    /// ([`crate::taint::RAW_SPAN`]): an upper bound no shader need come near, not PCIe traffic (w250: 83 % of the sampled `cooling` view bytes).
    pub unsized_host: [u64; 2],
}

impl Tally {
    pub(crate) fn add(&mut self, access: Access, class: Class, bytes: u64, weight: u64) {
        self.add_row(access as usize, class, bytes, weight);
    }

    /// A view of a dispatch that a policy drops (ray tracing off): it is stamped but the GPU never reads it, so it is kept out of
    /// [`Tally::host_bytes`] and `vram_bytes` and counted as `placement.skipped.*`.
    pub(crate) fn add_skipped(&mut self, access: Access, class: Class, bytes: u64, weight: u64) {
        self.add_row(2 + access as usize, class, bytes, weight);
    }

    fn add_row(&mut self, a: usize, class: Class, bytes: u64, weight: u64) {
        let c = cell(class);
        self.bytes[a][c] = self.bytes[a][c].saturating_add(bytes.saturating_mul(weight));
        self.views[a][c] += weight;
    }

    /// [`Tally::add`] plus the memory class of the reservation that holds `address`.
    pub(crate) fn add_at(&mut self, address: u64, access: Access, class: Class, bytes: u64, weight: u64) {
        self.add(access, class, bytes, weight);
        if class == Class::Host(Why::Pool) {
            crate::placement_pool::note(address, bytes, access, weight);
        }
        let m = &mut self.mem[access as usize][memory::classify(address).index()][usize::from(matches!(class, Class::Host(_)))];
        *m = m.saturating_add(bytes.saturating_mul(weight));
        if bytes == crate::taint::RAW_SPAN && matches!(class, Class::Host(_)) {
            let u = &mut self.unsized_host[access as usize];
            *u = u.saturating_add(bytes.saturating_mul(weight));
        }
    }

    /// Bytes of `access` over PCIe (every host cell).
    pub(crate) fn host_bytes(&self, access: Access) -> u64 {
        self.bytes[access as usize][2..].iter().sum()
    }

    pub(crate) fn vram_bytes(&self, access: Access) -> u64 {
        self.bytes[access as usize][..2].iter().sum()
    }
}

static BYTES: [[AtomicU64; CELLS]; ROWS] = [const { [const { AtomicU64::new(0) }; CELLS] }; ROWS];
static VIEWS: [[AtomicU64; CELLS]; ROWS] = [const { [const { AtomicU64::new(0) }; CELLS] }; ROWS];
static MEM: [[[AtomicU64; 2]; memory::CLASSES]; 2] = [const { [const { [const { AtomicU64::new(0) }; 2] }; memory::CLASSES] }; 2];
static UNSIZED_HOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static FRAMES: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
static STAMP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn flush(t: &Tally) {
    for a in 0..ROWS {
        for c in 0..CELLS {
            if t.views[a][c] != 0 {
                BYTES[a][c].fetch_add(t.bytes[a][c], Relaxed);
                VIEWS[a][c].fetch_add(t.views[a][c], Relaxed);
            }
        }
    }
    for (cell, &n) in UNSIZED_HOST.iter().zip(&t.unsized_host) {
        if n != 0 {
            cell.fetch_add(n, Relaxed);
        }
    }
    for (a, classes) in t.mem.iter().enumerate() {
        for (m, host) in classes.iter().enumerate() {
            for (w, &n) in host.iter().enumerate() {
                if n != 0 {
                    MEM[a][m][w].fetch_add(n, Relaxed);
                }
            }
        }
    }
}

/// `(every, mask)` from `VICTORY_PLACEMENT_STATS` / `VICTORY_PLACEMENT_EVERY`.
/// `mask` is `every - 1` when `every` is a power of two, else `u64::MAX` (fall back to `%`).
fn every_cfg() -> (u64, u64) {
    static E: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *E.get_or_init(|| {
        let e = every_from(std::env::var("VICTORY_PLACEMENT_STATS").ok().as_deref(), std::env::var("VICTORY_PLACEMENT_EVERY").ok().as_deref());
        let mask = if e.is_power_of_two() { e - 1 } else { u64::MAX };
        (e, mask)
    })
}

fn every() -> u64 {
    every_cfg().0
}

fn every_from(stats: Option<&str>, every: Option<&str>) -> u64 {
    if stats == Some("0") {
        return 0;
    }
    every.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_EVERY)
}

/// Whether `frame` is a census frame for a census one in `every`.
pub(crate) fn due(frame: u64, every: u64) -> bool {
    every != 0 && frame % every == 0
}

/// Whether any frame is a census frame (`VICTORY_PLACEMENT_STATS=0` turns the census, and the BVH-skinning audit on it, off).
pub(crate) fn census_enabled() -> bool {
    every() != 0
}

#[inline]
fn census_frame() -> Option<u64> {
    let (e, mask) = every_cfg();
    if e == 0 {
        return None;
    }
    let f = crate::frame::current();
    let hit = if mask != u64::MAX { f & mask == 0 } else { f % e == 0 };
    hit.then_some(f)
}

thread_local! {
    /// `(frame, ranges classified this frame)`.
    static MEMO: RefCell<(u64, FxHashMap<(u64, u64), Class>)> = RefCell::new((u64::MAX, FxHashMap::default()));
    static DRAW_N: Cell<u64> = const { Cell::new(0) };
    static STAMP_BATCH: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
    static LAST_SEEN_FRAME: Cell<u64> = const { Cell::new(u64::MAX) };
    static DISPATCH_BATCH: Cell<u64> = const { Cell::new(0) };
    static UNRESOLVED_BATCH: Cell<u64> = const { Cell::new(0) };
    /// Reusable `(writes, reads)` scratch buffers for `on_dispatch`.
    static DISPATCH_SCRATCH: RefCell<(Vec<(u64, u64)>, Vec<(u64, u64)>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

fn flush_local_counts() {
    let d = DISPATCH_BATCH.replace(0);
    if d != 0 {
        DISPATCHES.fetch_add(d, Relaxed);
    }
    let u = UNRESOLVED_BATCH.replace(0);
    if u != 0 {
        UNRESOLVED.fetch_add(u, Relaxed);
    }
}

/// A view of the title's pool that no shadow serves. The pool is an address reservation and says nothing about VRAM: chunks are made in it only
/// while tiles are off. Until 2026-12-27 every such view was counted as VRAM (w411: 14.6 GB a frame of view bytes).
fn of_pool(tiles_on: bool, tiled: impl FnOnce() -> bool) -> Class {
    match tiles_on {
        false => Class::Pool,
        true if tiled() => Class::Tile,
        true => Class::Host(Why::Pool),
    }
}

/// Where `[address, address + len)` lives now.
pub(crate) fn classify(address: u64, len: u64) -> Class {
    // A live shadow (`VICTORY_VRAM_SHADOW`) serves the view from VRAM whatever its page seams are.
    if crate::phys::vram_shadow::serves(address, len) {
        return Class::Tile;
    }
    if crate::devmem::pool::contains_range(address, len) {
        let tiled = || crate::phys::vram_tiles::device_room(address).is_some_and(|room| room >= len);
        return of_pool(crate::phys::vram_tiles::enabled(), tiled);
    }
    if !crate::phys::vram_tiles::enabled() {
        return Class::Host(Why::TilesOff);
    }
    if crate::phys::vram_tiles::device_room(address).is_some_and(|room| room >= len) {
        return Class::Tile;
    }
    if crate::phys::vram_tiles::owns(address, len) {
        return Class::Host(Why::Mixed);
    }
    let (reason, page) = crate::phys::vram_tiles::uncovered_reason_at(address, len);
    let why = Why::from_reason(reason);
    if reason == "indirect_args" {
        crate::phys::pcie_slim_v3::note_args_view(address, len);
    }
    if why == Why::NotPromoted {
        // Which queue state keeps it on the host, and a sighting for hot-first promotion.
        crate::placement_np::record(address, len, page);
        crate::phys::vram_tiles::hot::note_host_view(address, len);
    }
    Class::Host(why)
}

fn memo_classify(frame: u64, address: u64, len: u64) -> Class {
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != frame || m.1.len() > 1 << 16 {
            *m = (frame, FxHashMap::default());
            crate::placement_np::reset();
        }
        *m.1.entry((address, len)).or_insert_with(|| classify(address, len))
    })
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[inline]
fn note_frame(frame: u64) {
    if LAST_SEEN_FRAME.get() == frame {
        return;
    }
    LAST_SEEN_FRAME.set(frame);
    register();
    flush_local_counts();
    // A load first: every census-frame dispatch of every thread comes here, and the swap writes a shared line.
    if LAST_FRAME.load(Relaxed) != frame && LAST_FRAME.swap(frame, Relaxed) != frame {
        FRAMES.fetch_add(1, Relaxed);
    }
}

/// Counts `writes` and `reads` (host address, view bytes) of one dispatch or draw, `weight` times.
pub(crate) fn census(writes: &[(u64, u64)], reads: &[(u64, u64)], weight: u64, classify: &mut dyn FnMut(u64, u64) -> Class) -> Tally {
    let mut t = Tally::default();
    for (list, access) in [(writes, Access::Write), (reads, Access::Read)] {
        for &(a, n) in list {
            if n != 0 && a >= 0x10000 {
                t.add_at(a, access, classify(a, n), n, weight);
            }
        }
    }
    t
}

/// `VICTORY_PLACEMENT_SKIPPED` (default on, `=0` = old): views of policy-dropped dispatches are counted apart, not as PCIe traffic.
fn skipped_apart() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACEMENT_SKIPPED").is_none_or(|v| v != "0"))
}

/// A compute dispatch of `list` is being recorded.
pub(crate) fn on_dispatch(list: usize) {
    let Some(frame) = census_frame() else { return };
    note_frame(frame);
    let d = DISPATCH_BATCH.get() + 1;
    if d >= 64 {
        DISPATCH_BATCH.set(0);
        DISPATCHES.fetch_add(d, Relaxed);
        let u = UNRESOLVED_BATCH.replace(0);
        if u != 0 {
            UNRESOLVED.fetch_add(u, Relaxed);
        }
    } else {
        DISPATCH_BATCH.set(d);
    }
    // `taint::on_dispatch` ran first: its walk of this dispatch's tables answers (`VICTORY_CENSUS_HANDOFF`).
    DISPATCH_SCRATCH.with(|scratch| {
        let mut s = scratch.borrow_mut();
        let (writes, reads) = &mut *s;
        crate::taint::with_written_and_read_after_hook(list, writes, reads, |writes, reads| {
            crate::phys::census_use::note_views([writes, reads]);
            crate::bvh_audit::on_dispatch(list, writes, reads);
            if writes.is_empty() && reads.is_empty() {
                UNRESOLVED_BATCH.set(UNRESOLVED_BATCH.get() + 1);
                return;
            }
            let skipped = skipped_apart() && crate::taint::policy_skipped(list);
            crate::placement_kernels::on_dispatch(list, writes, reads, skipped, |a, n| memo_classify(frame, a, n));
            if defer::enabled() {
                if skipped {
                    defer::note_skipped(frame, writes, reads);
                } else {
                    defer::note(frame, writes, reads, 1);
                }
                return;
            }
            if skipped {
                let mut t = Tally::default();
                for (list, access) in [(writes, Access::Write), (reads, Access::Read)] {
                    for &(a, n) in list.iter().filter(|v| v.1 != 0 && v.0 >= 0x10000) {
                        t.add_skipped(access, memo_classify(frame, a, n), n, 1);
                    }
                }
                flush(&t);
                return;
            }
            flush(&census(writes, reads, 1, &mut |a, n| memo_classify(frame, a, n)));
            crate::placement_np::count(writes, reads, 1);
        });
    });
}

/// A draw of `list` is being recorded: one in [`DRAW_SAMPLE`] is resolved (reads only: a draw's
/// writes are render targets, which are images).
pub(crate) fn on_draw(list: usize) {
    let Some(frame) = census_frame() else { return };
    let n = DRAW_N.get();
    DRAW_N.set(n.wrapping_add(1));
    if n % DRAW_SAMPLE != 0 {
        return;
    }
    note_frame(frame);
    let (_, reads) = crate::taint::written_and_read(list, false);
    crate::phys::census_use::note_views([&[], &reads]);
    crate::bvh_audit::on_draw(list, &reads);
    DRAWS.fetch_add(DRAW_SAMPLE, Relaxed);
    if defer::enabled() {
        defer::note(frame, &[], &reads, DRAW_SAMPLE);
        return;
    }
    flush(&census(&[], &reads, DRAW_SAMPLE, &mut |a, n| memo_classify(frame, a, n)));
    crate::placement_np::count(&[], &reads, DRAW_SAMPLE);
}

/// A descriptor stamp answered `tile` (a VRAM tile address) or a host import for a view of `bytes`.
#[inline]
pub(crate) fn note_stamp(tile: bool, bytes: u64) {
    add_stamps(if tile { 0 } else { 2 }, 1, bytes);
}

/// `n` stamps of `bytes` in all, on the host.
#[inline]
pub(crate) fn note_stamps(n: u64, bytes: u64) {
    add_stamps(2, n, bytes);
}

#[inline]
fn add_stamps(k: usize, n: u64, bytes: u64) {
    let mut b = STAMP_BATCH.get();
    b[k] += n;
    b[k + 1] += bytes;
    if b[0] + b[2] >= 256 {
        for (s, v) in STAMP.iter().zip(b) {
            s.fetch_add(v, Relaxed);
        }
        b = [0; 4];
        register();
    }
    STAMP_BATCH.set(b);
}

fn fields(out: &mut Vec<(String, u64)>) {
    flush_local_counts();
    out.push(("placement.frames".into(), FRAMES.load(Relaxed)));
    out.push(("placement.every".into(), every()));
    out.push(("placement.dispatches".into(), DISPATCHES.load(Relaxed)));
    out.push(("placement.dispatches_unresolved".into(), UNRESOLVED.load(Relaxed)));
    out.push(("placement.draws_sampled".into(), DRAWS.load(Relaxed)));
    for (a, name) in ACCESS.iter().enumerate() {
        for c in 0..CELLS {
            let (b, v) = (BYTES[a][c].load(Relaxed), VIEWS[a][c].load(Relaxed));
            if v != 0 {
                let cn = cell_name(c);
                out.push((format!("placement.{name}.{cn}_bytes"), b));
                out.push((format!("placement.{name}.{cn}_views"), v));
            }
        }
    }
    // Only the dispatches that run: the first two rows.
    for (a, name) in ACCESS.iter().take(MEM.len()).enumerate() {
        for (m, mn) in memory::CLASS_NAMES.iter().enumerate() {
            for (w, place) in ["vram", "host"].iter().enumerate() {
                let n = MEM[a][m][w].load(Relaxed);
                if n != 0 {
                    out.push((format!("placement.mem.{mn}.{name}.{place}_bytes"), n));
                }
            }
        }
    }
    for (name, cell) in ACCESS.iter().zip(&UNSIZED_HOST) {
        out.push((format!("placement.unsized.{name}.host_bytes"), cell.load(Relaxed)));
    }
    crate::placement_np::fields(out);
    defer::fields(out);
    // After the drain above: what it classified is in the book.
    crate::placement_pool::fields(out);
    for (name, i) in [("tile_stamps", 0), ("tile_stamp_bytes", 1), ("host_stamps", 2), ("host_stamp_bytes", 3)] {
        out.push((format!("placement.stamp.{name}"), STAMP[i].load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;
