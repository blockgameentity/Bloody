//! P3: the title's physical pages imported in chunks, not one mapping at a time.
//!
//! `resource::import_at` imports the host mapping a view's address sits in
//! (`VK_EXT_external_memory_host` over a 64 MiB window of the title's virtual
//! range), and every `XMemMapPhysicalPages` over that range retires the import
//! (the pages behind the addresses changed): ~8.4k imports of ~1.7 ms in a game
//! load. The *pages* do not change, only where the title shows them. So here
//! an import is made of the pages themselves:
//!
//! 1. the XMem books say which backing (memfd) and which byte offset a title
//!    address shows, and how many bytes from there are one run of consecutive
//!    pages ([`PhysRun`], registered by `victory-hle` with
//!    [`set_title_memory_runs`]);
//! 2. the backing is mapped once more, privately, in chunks of [`CHUNK`]
//!    (256 MiB, or what the adapter allows) and each chunk imported once;
//! 3. the VA window of the run that falls inside one chunk is entered into
//!    `resource::IMPORTS` as `(chunk buffer, device address, offset in the
//!    chunk)`: from there a title address is `device + (address - window
//!    start)`, exactly the shape the per-mapping imports have.
//!
//! A remap only removes the window's VA entry (`retire_imports`); the chunk
//! stays, and the next view of the same pages costs a table lookup.
//!
//! **What it needs, and what it falls back to** (every `None` below is the old
//! per-mapping import, so nothing is lost on a card that lacks a piece):
//! `VK_EXT_external_memory_host` (`host_import_limits`; without it there is no
//! import of any kind); a chunk no larger than `maxMemoryAllocationSize` and a
//! view aligned to `minImportedHostPointerAlignment` (both read from the
//! device: a GTX 1060 reports its own); a run covering the address (anything
//! the XMem books do not show as physical pages -- heaps, thread stacks, memory
//! never mapped -- keeps the old path); a refused import marks the chunk bad
//! for the run; a cap on pinned bytes (`VICTORY_PHYS_IMPORT_MAX_MIB`, default
//! 6144) keeps a small-RAM machine from pinning the whole pool.
//!
//! `VICTORY_PHYS_TRIM=1` (off, `phys/trim.rs`) imports only the mapped part around the window instead of
//! the whole 256 MiB chunk: pages no title address shows are never pinned.
//!
//! **On by default** (`VICTORY_PHYS_IMPORT=0` disables it for an A/B; `=check`
//! only verifies, on the CPU, that the translation reads the same bytes as the
//! title's address: no import is made and nothing changes for the GPU).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::RwLock;

/// The chunk an import covers at most.
pub(crate) const CHUNK: u64 = 256 << 20;

pub use crate::phys_run::{
    NextRunLookup, PhysRun, RangeAloneLookup, RunLookup, set_title_memory_next_run,
    set_title_memory_range_alone, set_title_memory_runs,
};
pub(crate) use crate::phys_run::{LOOKUP, run_at};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PHYS_IMPORT").as_deref() {
        // On by default: importing the title's physical pages in chunks is
        // what makes the culling shaders' UAV descriptors land inside an
        // imported range, which is both why the pointer guard stops refusing
        // accesses (94,402 refused with it off, **0** with it on) and why the
        // frame is a real picture instead of black. `0`/`off` keeps the old
        // per-mapping import for an A/B; `check` only verifies on the CPU.
        Ok("0" | "off") => Mode::Off,
        Ok("check") => Mode::Check,
        _ => Mode::On,
    })
}

/// The part of a run one chunk can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Chunk number in the backing.
    pub chunk: u64,
    /// The chunk's first byte in the backing, and its length.
    pub start: u64,
    pub len: u64,
    /// The title addresses `[va_lo, va_hi)` the chunk serves, and where
    /// `va_lo` is in the chunk.
    pub va_lo: u64,
    pub va_hi: u64,
    pub into: u64,
}

/// Which chunk serves `address` of `run` and which title addresses it covers.
/// Pure: `chunk` is the size asked for, cut to `max_size` and to a multiple of
/// `align`; the last chunk of a backing is cut to a multiple of `align` too (a
/// tail smaller than that is not served).
pub(crate) fn plan(run: &PhysRun, address: u64, chunk: u64, align: u64, max_size: u64) -> Option<Plan> {
    if address < run.va || address >= run.va.checked_add(run.len)? || align == 0 || !align.is_power_of_two() {
        return None;
    }
    let size = chunk.min(max_size) & !(align - 1);
    if size == 0 {
        return None;
    }
    let at = run.offset + (address - run.va);
    let index = at / size;
    let start = index * size;
    let end = (start + size).min(run.size & !(align - 1));
    if end <= start || at >= end {
        return None;
    }
    let lo = run.offset.max(start);
    let hi = (run.offset + run.len).min(end);
    Some(Plan {
        chunk: index,
        start,
        len: end - start,
        va_lo: run.va + (lo - run.offset),
        va_hi: run.va + (hi - run.offset),
        into: lo - start,
    })
}

/// What `place` answers: where title addresses `[va_lo, va_hi)` are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub va_lo: u64,
    pub va_hi: u64,
    pub buffer: u64,
    /// The device address of `va_lo`, and its offset in `buffer`.
    pub device: u64,
    pub into: u64,
}

/// A chunk of a backing, imported.
pub(crate) struct Chunk {
    // Dropped first: the buffer and memory go before the view they cover.
    _held: victory_vulkan::mirror::Held,
    _view: View,
    /// The backing and the byte offset in it the chunk starts at (the census asks the books what is mapped there).
    backing: u64,
    start: u64,
    keep: Weak<dyn Any + Send + Sync>,
    len: u64,
    host_ptr: usize,
    buffer: u64,
    device: u64,
    memory: victory_vulkan::sparse_window::Memory,
}

impl crate::remap::Unlist for Arc<Chunk> {
    fn unlist(&self) -> bool {
        self.unlist_among(1)
    }

    fn owners(&self) -> (usize, usize) {
        (Arc::as_ptr(self) as usize, Arc::strong_count(self))
    }

    fn unlist_among(&self, retired: usize) -> bool {
        if Arc::strong_count(self) != retired {
            return false;
        }
        self._held.unlist();
        true
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        PINNED.fetch_sub(self.len, Relaxed);
    }
}

pub(crate) enum Slot {
    Ready(Arc<Chunk>),
    Bad,
}

static CHUNKS: RwLock<Option<HashMap<(u64, u64), Slot>>> = RwLock::new(None);
static IN_FLIGHT_CHUNKS: std::sync::LazyLock<crate::import_dedup::SingleFlight<(u64, u64), Arc<Chunk>>> =
    std::sync::LazyLock::new(crate::import_dedup::SingleFlight::new);
/// Bytes of chunks alive.
static PINNED: AtomicU64 = AtomicU64::new(0);

/// Counters, in the order of [`NAMES`].
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const NAMES: [&str; 12] = [
    "chunks_made",
    "places",
    "fallback_no_run",
    "fallback_no_plan",
    "fallback_no_device",
    "fallback_cap",
    "fallback_bad_chunk",
    "fallback_map_failed",
    "fallback_import_refused",
    "check_ok",
    "check_bad",
    "pinned_bytes",
];

fn count(i: usize) {
    COUNTS[i].fetch_add(1, Relaxed);
}

/// `(name, value)` for the counters dump.
pub(crate) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| (*n, if i == 11 { PINNED.load(Relaxed) } else { COUNTS[i].load(Relaxed) }))
        .chain({
            let (now, peak, waiting) = crate::remap::deferred();
            [("deferred_bytes", now), ("deferred_peak_bytes", peak), ("deferred_waiting", waiting)]
        })
        .chain(crate::remap::free_fields())
        .chain(clip::fields())
        .chain(os::fields())
        .chain(backing_io::fields())
        .chain(backing_io::scratch_fields())
        .chain(trim::fields())
}

fn default_cap_mib() -> u64 {
    // Half the machine's RAM within [6 GiB, 16 GiB] (Linux MemTotal, Windows ullTotalPhys).
    crate::host_os::memory_mib().map_or(6144, |(_, total_mib)| (total_mib / 2).clamp(6144, 16384))
}

fn cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_PHYS_IMPORT_MAX_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or_else(default_cap_mib)
            << 20
    })
}

/// The chunk size and import alignment in force (adapter limits), for retiring chunks.
pub(crate) fn chunk_geometry() -> Option<(u64, u64)> {
    let l = limits(crate::record::shared()?.device())?;
    Some((CHUNK.min(l.max_size) & !(l.alignment.max(1) - 1), l.alignment))
}

/// Whether a live host import of chunk `chunk` of `backing` exists (its pages are pinned on the
/// host already: a VRAM copy would hold them twice).
pub(crate) fn host_chunk(backing: u64, chunk: u64) -> bool {
    let ready = |key: u64| CHUNKS.read().as_ref().is_some_and(|m| matches!(m.get(&(backing, key)), Some(Slot::Ready(c)) if c.keep.strong_count() > 0));
    ready(chunk) || (trim::enabled() && chunk_geometry().is_some_and(|(size, align)| trim::host_part_in(backing, chunk, size, align, &ready)))
}

/// The chunk and window serving `address`, importing the chunk on first use.
/// `None` is the old per-mapping import (see the module's list of reasons).
pub(crate) fn place(address: u64) -> Option<Place> {
    let (run, plan, align) = match mode() {
        Mode::Off => return None,
        Mode::Check => {
            check(address);
            return None;
        }
        Mode::On => {
            let run = LOOKUP.get()?(address).or_else(|| {
                count(2);
                None
            })?;
            let queue = crate::record::shared().or_else(|| {
                count(4);
                None
            })?;
            let limits = limits(queue.device()).or_else(|| {
                count(4);
                None
            })?;
            let plan = plan(&run, address, CHUNK, limits.alignment, limits.max_size).or_else(|| {
                count(3);
                None
            })?;
            let plan = clip::clip(&plan, &run, address, limits.alignment)?;
            // The buffer offset must not exceed the title address (the
            // import table derives a base from it).
            if plan.va_lo < plan.into {
                count(3);
                return None;
            }
            (run, plan, limits.alignment)
        }
    };
    // `VICTORY_VRAM_POOL`: the title's GPU-only pool is a VRAM chunk, keyed the same way.
    match vram::place(&run, &plan, address) {
        vram::Served::Vram(place) => return Some(place),
        vram::Served::Refused => return None,
        vram::Served::Host => {}
    }
    // `VICTORY_PHYS_TRIM`: the host import covers the mapped part around the window only; the window is the same.
    let hplan = trim::apply(&run, &plan, align).unwrap_or(plan);
    let key = (run.backing, hplan.chunk);
    let chunk = {
        let known = CHUNKS.read().as_ref().and_then(|m| match m.get(&key) {
            Some(Slot::Ready(c)) if c.keep.strong_count() > 0 => Some(Some(c.clone())),
            Some(Slot::Bad) => Some(None),
            _ => None,
        });
        match known {
            Some(Some(chunk)) => chunk,
            Some(None) => {
                count(6);
                return None;
            }
            None => make(&run, &hplan)?,
        }
    };
    count(1);
    // A worker may have promoted this address while the host chunk was made.
    let (va_lo, va_hi) = vram_tiles::host_gap_for(address, plan.va_lo, plan.va_hi)?;
    let into = hplan.into + (va_lo - plan.va_lo);
    let windowed = crate::record::shared().and_then(|queue| {
        victory_vulkan::sparse_window::bind_host(
            queue.device(),
            va_lo,
            va_hi - va_lo,
            chunk.memory,
            Some(chunk.host_ptr + into as usize),
            into,
        )
    });
    Some(Place {
        va_lo,
        va_hi,
        buffer: chunk.buffer,
        device: windowed.unwrap_or(chunk.device + into),
        into,
    })
}

mod backing;
mod os;
pub(crate) mod backing_io;
pub(crate) mod trim;
pub(crate) use os::{View, map_view};
pub(crate) mod census;
pub(crate) mod census_use;
mod census_unmapped;
pub(crate) mod clip;
pub(crate) mod vram;
mod vram_fault;
mod vram_host;
mod vram_hole_scan;
mod vram_seek_lock;
mod vram_lock;
mod vram_place;
pub(crate) mod vram_punch;
mod vram_ready;
pub(crate) mod vram_sparse;
pub(crate) mod vram_tiles;
pub(crate) mod vram_tiles_wait;
pub(crate) mod vram_seam;
pub(crate) mod vram_shadow;
pub(crate) mod note_repeat;
pub(crate) mod pool_promote;
pub(crate) mod pcie_slim_v3;
pub(crate) mod vram_grow;
mod prewarm;
pub(crate) mod ahead;
pub(crate) use backing::{PhysBacking, backing_of, pages_in_range};
pub use prewarm::prewarm_physical_backing;

/// The adapter's limits, asked once.
fn limits(device: &victory_vulkan::device::Device) -> Option<victory_vulkan::mirror::HostImportLimits> {
    static LIMITS: OnceLock<Option<victory_vulkan::mirror::HostImportLimits>> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let found = victory_vulkan::mirror::host_import_limits(device);
        tracing::info!(?found, "host-pointer import limits (chunked physical imports need them)");
        found
    })
}

fn make(run: &PhysRun, plan: &Plan) -> Option<Arc<Chunk>> {
    let queue = crate::record::shared()?;
    let align = limits(queue.device())?.alignment;
    prewarm::ensure_chunk(
        run.backing,
        run.fd,
        plan.start,
        plan.len,
        plan.chunk,
        align,
        &run.keep,
        cap(),
        true,
    )
}

/// `VICTORY_PHYS_IMPORT=check`: maps three samples of the window's backing
/// bytes on the CPU and compares them with the title's own address. A
/// mismatch is a wrong translation, which on the GPU is a read of other pages.
fn check(address: u64) {
    let Some(run) = LOOKUP.get().and_then(|l| l(address)) else {
        count(2);
        return;
    };
    // The real limits when a device exists, else the common ones.
    let (align, max) = crate::record::shared()
        .and_then(|q| limits(q.device()))
        .map_or((4096, 1 << 30), |l| (l.alignment, l.max_size));
    let Some(plan) = plan(&run, address, CHUNK, align, max) else {
        count(3);
        return;
    };
    if compare(&run, &plan) {
        count(9);
    } else {
        count(10);
        tracing::error!(
            address = format_args!("{address:#x}"),
            backing = run.backing,
            offset = run.offset,
            va_lo = format_args!("{:#x}", plan.va_lo),
            va_hi = format_args!("{:#x}", plan.va_hi),
            "the chunk translation of a title address reads other bytes than the address does"
        );
    }
}

/// The window's first, middle and last page through the chunk's view against
/// the title's address.
fn compare(run: &PhysRun, plan: &Plan) -> bool {
    const PAGE: u64 = 4096;
    let len = plan.va_hi - plan.va_lo;
    if len < PAGE {
        return true;
    }
    let Some(view) = map_view(run.fd, plan.start, plan.len, 4096) else { return true };
    let same = |at: u64| {
        let (a, b) = (plan.va_lo + at, plan.into + at);
        // Twice: the title may write between the two reads.
        (0..2).any(|_| {
            // SAFETY: `a` is inside the run (mapped read-write by the books), `b` inside the view.
            let (x, y) = unsafe {
                (
                    std::slice::from_raw_parts(a as *const u8, PAGE as usize),
                    std::slice::from_raw_parts(view.ptr.add(b as usize), PAGE as usize),
                )
            };
            x == y
        })
    };
    same(0) && same((len / 2) & !(PAGE - 1)) && same((len - PAGE) & !(PAGE - 1))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_os;
