//! `VICTORY_VRAM_SHADOW=1` (default off): a GPU-written byte range of title memory served from its own
//! device-local buffer, whatever 64 KiB page seams it has.
//!
//! **The case.** `CS_Primary_GatherCopy`'s 6 MiB UAV, `fa264909`'s LightClusters UAV and every other
//! GPU-written view start unaligned inside a title arena. The 64 KiB page holding the start (and the one
//! holding the end) is shared with an allocation the CPU writes, so a tile of it cools and the whole view
//! stays a host import read and written over PCIe (`eed314ce` 27.4 ms against 0.007 ms in VRAM; `g14_real`
//! `fa264909` 3.9 ms against 0.046 ms). Binding host memory into the sparse window does not work on this
//! driver (G15), and the CPU-bound-page route (`VICTORY_VRAM_TILES_HOSTBIND`) keeps the seam page on PCIe.
//!
//! **The rule.** A shadow is a byte range `[start, end)`, not a set of pages. Its buffer holds every byte of
//! the range; the title's own pages behind it are stale while it lives. Every device-address resolution of a
//! title address inside the range answers the shadow (`resource::devmem_publish` puts the window into the
//! import table over the host import, byte-exact: descriptor stamps, root pointers, vertex/index/indirect
//! binds, the pointer guard's table all see it). The neighbour bytes on the seam page stay in host memory.
//!
//! **Coherence** (`coherence.rs`, `model.rs`): the whole 4 KiB pages inside the range are `PROT_NONE`, so a
//! CPU touch faults and the shadow goes home (retract the window, wait for the GPU, read the bytes back into
//! the backing, unprotect). The under-4 KiB edges of the range share a page with CPU-written neighbours and
//! cannot be trapped: their host copy is overwritten with a poison at creation and compared once a tick, so a
//! CPU store of any value is seen (lag: one tick) and sends the shadow home keeping the CPU's bytes. A CPU
//! *read* of an edge byte returns the poison and is not seen: the one hole, counted by nothing. Creation
//! needs the GPU idle (`Mover::wait_gpu`), the range physical pages, no tile and no texture on it.
//!
//! Counters `vram_shadow.*`. Knobs: `VICTORY_VRAM_SHADOW_MIN_KIB` (256), `_MAX_MIB` (256), `_BUDGET_MIB` (1024),
//! `_MIN_HITS` (2), `_DELAY_MS` (1500).

mod coherence;
mod device;
mod life;
mod plan;
mod table;
#[cfg(test)]
mod model;
#[cfg(test)]
mod tests_model;
#[cfg(test)]
mod tests_window;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, OnceLock};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;

use coherence::Cause;
use life::Shadow;
use plan::Cover;
use table::Snapshot;


/// Whether the switch is on and a discrete GPU can serve shadows.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_SHADOW").is_some_and(|v| v == "1")) {
        return false;
    }
    static READY: OnceLock<bool> = OnceLock::new();
    if let Some(&r) = READY.get() {
        return r;
    }
    // Decided once a device exists (`unified_memory` answers false before that).
    if crate::record::shared().is_none() {
        return false;
    }
    *READY.get_or_init(|| {
        let ok = !crate::devmem::unified_memory();
        tracing::info!(on = ok, "VICTORY_VRAM_SHADOW: GPU-written byte ranges are served from device-local shadows");
        ok
    })
}

fn knob(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn min_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MIN_KIB", 256) << 10)
}

fn max_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MAX_MIB", 256) << 20)
}

fn budget() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_BUDGET_MIB", 1024) << 20)
}

fn min_hits() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MIN_HITS", 2) as u32)
}

fn delay_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_DELAY_MS", 1500))
}

/// Whole pages a range needs to be worth trapping.
const MIN_PAGES: u64 = 4;

/// The live shadows by id, the ranges that may not be shadowed again, and the bytes held.
#[derive(Default)]
struct Reg {
    by_id: HashMap<u64, Arc<Shadow>>,
    banned: Vec<(u64, u64)>,
    bytes: u64,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(Default::default);
/// The ranges of `REG`, for lock-free lookups. Written under `REG`.
static PUBLISHED: LazyLock<ArcSwap<Snapshot>> = LazyLock::new(|| ArcSwap::from_pointee(Snapshot::default()));
static LIVE: AtomicU64 = AtomicU64::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Replaces the published snapshot (the caller holds `REG`).
fn publish(snap: Snapshot) {
    LIVE.store(snap.len() as u64, Relaxed);
    PUBLISHED.store(Arc::new(snap));
}

// ---- counters ----
static C_CANDIDATES: AtomicU64 = AtomicU64::new(0);
static C_CREATED: AtomicU64 = AtomicU64::new(0);
static C_REFUSED: AtomicU64 = AtomicU64::new(0);
static C_FAILED: AtomicU64 = AtomicU64::new(0);
static C_BYTES_UP: AtomicU64 = AtomicU64::new(0);
static C_BYTES_BACK: AtomicU64 = AtomicU64::new(0);
static C_DEMOTED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static C_FAULTS_TITLE: AtomicU64 = AtomicU64::new(0);
static C_FAULTS_OURS: AtomicU64 = AtomicU64::new(0);
static C_EDGE_CHECKS: AtomicU64 = AtomicU64::new(0);
static C_BACKING_UPLOADS: AtomicU64 = AtomicU64::new(0);
static C_LOST: AtomicU64 = AtomicU64::new(0);

fn counts(out: &mut Vec<(String, u64)>) {
    let reg = REG.lock();
    out.push(("vram_shadow.live".into(), reg.by_id.len() as u64));
    out.push(("vram_shadow.live_bytes".into(), reg.bytes));
    out.push(("vram_shadow.banned".into(), reg.banned.len() as u64));
    drop(reg);
    for (n, v) in [
        ("candidates", &C_CANDIDATES),
        ("created", &C_CREATED),
        ("refused", &C_REFUSED),
        ("failed", &C_FAILED),
        ("upload_bytes", &C_BYTES_UP),
        ("readback_bytes", &C_BYTES_BACK),
        ("faults_by_title", &C_FAULTS_TITLE),
        ("faults_by_us", &C_FAULTS_OURS),
        ("edge_checks", &C_EDGE_CHECKS),
        ("backing_uploads", &C_BACKING_UPLOADS),
        ("lost", &C_LOST),
    ] {
        out.push((format!("vram_shadow.{n}"), v.load(Relaxed)));
    }
    for (n, v) in ["cpu_read", "cpu_write", "edge_write", "straddle", "remap"].iter().zip(&C_DEMOTED) {
        out.push((format!("vram_shadow.demoted.{n}"), v.load(Relaxed)));
    }
}

// ---- candidates: the exact buffer extents a dispatch writes ----

#[derive(Default)]
struct Cands {
    seen: HashMap<(u64, u64), (u32, std::time::Instant)>,
}

static CANDS: LazyLock<Mutex<Cands>> = LazyLock::new(Default::default);

thread_local! {
    static SEEN: std::cell::RefCell<FxHashSet<(u64, u64)>> = std::cell::RefCell::new(FxHashSet::default());
}

/// A dispatch's UAV buffer extents `(address, bytes)` (`taint::on_dispatch`).
pub(crate) fn note_ranges(ranges: &[(u64, u64)]) {
    if !enabled() {
        return;
    }
    for &(start, len) in ranges {
        if len < min_bytes() || len > max_bytes() || start < 0x10000 {
            continue;
        }
        let fresh = SEEN.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() > 1 << 14 {
                s.clear();
            }
            s.insert((start, len))
        });
        if !fresh {
            continue;
        }
        life::start_worker();
        let mut c = CANDS.lock();
        if c.seen.len() > 4096 {
            continue;
        }
        let e = c.seen.entry((start, len)).or_insert_with(|| {
            C_CANDIDATES.fetch_add(1, Relaxed);
            (0, std::time::Instant::now())
        });
        e.0 += 1;
    }
}

/// The candidates ripe for a shadow now, removed from the list.
fn ripe() -> Vec<(u64, u64)> {
    let mut c = CANDS.lock();
    let (hits, delay) = (min_hits(), std::time::Duration::from_millis(delay_ms()));
    let out: Vec<(u64, u64)> = c.seen.iter().filter(|(_, (h, t))| *h >= hits && t.elapsed() >= delay).map(|(k, _)| *k).collect();
    for k in &out {
        c.seen.remove(k);
    }
    out
}

// ---- hooks ----

/// Whether the 64 KiB page at `va` must stay off the tile promoter: a shadow's bytes touch its granule (a tile
/// of an edge granule would answer the view's edge bytes before the shadow's window does).
pub(crate) fn keep_off_tiles(va: u64) -> bool {
    LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_granule(va / GRANULE, GRANULE)
}

/// A view or root `[start, start + len)` is about to be resolved (`keep_whole`): one that has bytes both
/// inside and outside a shadow has no single address, the shadow goes home first.
pub(crate) fn check_view(start: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let (cover, hit) = PUBLISHED.load().cover(start, len);
    if cover != Cover::Straddles || hit.is_none() {
        return;
    }
    for (_, id) in PUBLISHED.load().overlapping(start, len) {
        if let Some(sh) = REG.lock().by_id.get(&id).cloned() {
            life::demote(&sh, Cause::Straddle, false);
        }
    }
}

/// Whether a writer of ours must write `[start, start + len)` through its backing (a trapped page).
pub(crate) fn owns(start: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && PUBLISHED.load().traps_any(start, len)
}

/// `maps::readable_end` for a span: cut before the first trapped page (a host import over one fails).
pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
    let end = end?;
    if LIVE.load(Relaxed) == 0 {
        return Some(end);
    }
    Some(PUBLISHED.load().readable_end(address, end))
}

/// A fault on a trapped page of a shadow: the CPU touched GPU-owned bytes, the shadow goes home.
pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> {
    if LIVE.load(Relaxed) == 0 {
        return None;
    }
    let (_, id) = PUBLISHED.load().trapping(addr)?;
    let Some(sh) = REG.lock().by_id.get(&id).cloned() else { return Some(true) };
    let ours = f.rip != 0 && super::vram_fault::place_of(f.rip).0;
    (if ours { &C_FAULTS_OURS } else { &C_FAULTS_TITLE }).fetch_add(1, Relaxed);
    life::log_fault(&sh, addr, f, ours);
    life::demote(&sh, Cause::Cpu { write: f.write, ours }, !held);
    Some(true)
}

/// The title mapped other pages at `[start, start + len)`: the bytes are gone, nothing is copied back.
pub(crate) fn on_remapped(start: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    for (_, id) in PUBLISHED.load().overlapping(start, len) {
        if let Some(sh) = REG.lock().by_id.get(&id).cloned() {
            life::demote(&sh, Cause::Remap, false);
        }
    }
}

/// Bytes `offset..offset+len` of `backing` were written through the backing (DirectStorage): the shadows
/// over them get them.
pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let all: Vec<Arc<Shadow>> = REG.lock().by_id.values().cloned().collect();
    for sh in all {
        life::backing_written(&sh, backing, offset, len);
    }
}

fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
}
