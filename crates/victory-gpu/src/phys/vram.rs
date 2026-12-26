//! `VICTORY_VRAM_POOL` (on by default on a discrete GPU, off on unified memory): the title's
//! GPU-only alias pool is served from device-local memory in place of the host import.
//!
//! The decision and the books are `victory_devmem::vram` (pure, unit-tested); this file wires them
//! to [`super::place`] (a chunk of a backing is either a host import or a VRAM chunk, keyed the same
//! way, so every alias of a page names the one copy and a remap costs a lookup), to the title's
//! remaps and DirectStorage writes (`crate::remap`: new views are protected, written bytes are
//! uploaded), to the shared fault trap (`crate::devmem::trap`: a CPU touch demotes the chunk), and
//! to `maps::readable_end` (a protected view's readable span ends with its VRAM window).
//!
//! What it changes for the frame: the pool's buffers (pass-lifetime UAVs, culling and lighting
//! scratch) are read at VRAM speed instead of over PCIe, and their host pages are never imported,
//! so never committed (host PSS falls by what the import used to fault in). Counters: `phys.vram.*`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, OnceLock};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram::{Book, Cause, Config, Off, Outcome, configure, demote, under_pressure};

use super::vram_host::{Chunk, Mover, protect};
use super::vram_lock::{Published, Site, lock, split};
use super::vram_place::REMAP_GEN;
pub(crate) use super::vram_place::{Served, place};
#[cfg(test)]
pub(super) use super::vram_place::window;

pub(super) type Views = Vec<(u64, u64, u64)>;
pub(super) static BACKING_VIEWS: OnceLock<fn(u64, u64, u64) -> Views> = OnceLock::new();
static CFG: OnceLock<Result<Config, Off>> = OnceLock::new();
pub(super) static BOOK: LazyLock<Mutex<Book<Arc<Chunk>>>> = LazyLock::new(|| Mutex::new(Book::default()));
/// Live chunks: the lock-free "nothing to do" test of every hook.
pub(super) static LIVE: AtomicU64 = AtomicU64::new(0);
/// The lock-free copies readers use (`vram_lock`); written under `BOOK` by [`publish`].
pub(super) static PUB: LazyLock<Published<Arc<Chunk>>> = LazyLock::new(Published::new);

/// Publishes the book's views and chunks (call with its lock held, after a change).
pub(super) fn publish(book: &Book<Arc<Chunk>>) {
    PUB.publish(book);
}

pub(crate) use super::vram_fault::{on_fault, set_title_image_lookup};

const NAMES: [&str; 32] = [
    "places",
    "chunks_made",
    "bytes_live",
    "bytes_peak",
    "initial_data_bytes",
    "refused.shared_view",
    "refused.budget",
    "refused.driver_budget",
    "refused.breaker",
    "refused.host_first",
    "refused.demoted",
    "alloc_failed",
    "protect_failed",
    "dstorage_upload_bytes",
    "demoted.cpu",
    "demoted.pressure",
    "demoted.dead",
    "faults_served",
    "faults_held",
    "faults_retried",
    "lost",
    "readback_bytes",
    "views_protected",
    "readable_capped",
    "refused_no_views_lookup",
    "snapshots",
    "snapshot_bytes",
    "snapshots_rearmed",
    "snapshot_failed",
    "faults_by_title",
    "faults_by_us",
    "fast_hits",
];
pub(super) static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];

pub(super) fn bump(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// Registers the title books' "every view of these backing bytes" (`victory-hle`).
pub(crate) fn set_backing_views(f: fn(u64, u64, u64) -> Views) {
    let _ = BACKING_VIEWS.set(f);
}

/// The run's configuration, decided once a device exists.
pub(crate) fn config() -> Result<Config, Off> {
    if let Some(c) = CFG.get() {
        return *c;
    }
    let Some(q) = crate::record::shared() else { return Err(Off::NoDevice) };
    let (_, heaps) = q.device().memory_summary();
    let device_local = heaps.iter().filter(|h| h.1).map(|h| h.0).max().unwrap_or(0);
    let c = configure(&|k| std::env::var(k).ok(), Some(crate::devmem::unified_memory()), device_local);
    *CFG.get_or_init(|| {
        match c {
            Ok(cfg) => tracing::info!(budget_mib = cfg.budget >> 20, "VICTORY_VRAM_POOL: the title's GPU-only pool is served from VRAM (=0 keeps the host import)"),
            Err(why) => tracing::info!(?why, "VICTORY_VRAM_POOL: the title's pool stays a host import"),
        }
        c
    })
}

/// Whether title address `address` is pool memory this run serves from VRAM.
pub(crate) fn claims(address: u64) -> bool {
    crate::devmem::pool::contains(address) && config().is_ok()
}

/// The title mapped other pages (or nothing) at `start..start+len`.
pub(crate) fn on_remapped(start: u64, len: u64) {
    super::vram_shadow::on_remapped(start, len);
    if super::vram_tiles::enabled() {
        super::vram_tiles::on_remapped(start, len);
        return;
    }
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let end = start.saturating_add(len);
    REMAP_GEN.fetch_add(1, Relaxed);
    let mut book = lock(Site::Remap);
    let gone = book.drop_views_in(start, end);
    super::vram_host::forget(&victory_devmem::vram::ranges_of(gone));
    let mut added = Vec::new();
    let mut at = start / GRANULE * GRANULE;
    while at < end {
        let Some(run) = super::run_at(at) else {
            at += GRANULE;
            continue;
        };
        let piece_end = (run.va + run.len).min(end);
        let mut va = at;
        while va < piece_end {
            let off = run.offset + (va - run.va);
            let Some(key) = book.chunk_for(run.backing, off) else {
                va += GRANULE;
                continue;
            };
            let len = book.get(key).map_or(0, |e| e.len);
            let stop = piece_end.min(run.va + (key.1 + len - run.offset));
            let fresh = book.add_views_at(key, &[(va, stop - va, off)]);
            if !fresh.is_empty() {
                added.push((key, fresh));
            }
            va = stop.max(va + GRANULE);
        }
        at = piece_end.max(at + GRANULE);
    }
    // Published before the protections: a reader never misses a view that can fault.
    publish(&book);
    for (key, fresh) in added {
        if book.get(key).is_none() {
            continue; // went home meanwhile: its views must stay as the demotion left them
        }
        if protect(&fresh).is_err() {
            // An unprotectable view of VRAM pages: the chunk goes home rather than show two memories.
            bump(12, 1);
            // A chunk still being made has no GPU work and no data to read back yet.
            let cause = if book.get(key).is_some_and(|e| !e.chunk.ready.is_ready()) { Cause::Abort } else { Cause::Cpu };
            let _ = demote(&mut book, key, cause, false, &Mover);
            LIVE.store(book.len() as u64, Relaxed);
            publish(&book);
        }
    }
}

/// Bytes `offset..offset+len` of `backing` were written through the backing (DirectStorage: a
/// page-list read, or a plain read redirected away from protected pool views): the VRAM copy of
/// every chunk they overlap gets them, once per chunk whatever the number of aliases.
pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    super::vram_shadow::on_backing_written(backing, offset, len);
    if super::vram_tiles::enabled() {
        super::vram_tiles::on_backing_written(backing, offset, len);
        return;
    }
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    if split() {
        // A pending chunk takes the bytes after its own copy; the uploads run outside the book's lock,
        // under each chunk's gate (a demotion waits for it, so it reads back the new bytes).
        loop {
            let hits: Vec<_> = {
                let book = lock(Site::Written);
                book.overlapping(backing, offset, len).into_iter().filter_map(|(key, off, n)| book.get(key).map(|e| (key, off, n, e.chunk.clone()))).collect()
            };
            if let Some((.., c)) = hits.iter().find(|h| h.3.ready.is_pending()) {
                c.ready.wait();
                continue;
            }
            for (key, off, n, c) in hits {
                if c.ready.is_ready() && c.upload_range_gated(key.1, off, n) {
                    bump(13, n);
                }
            }
            return;
        }
    }
    let book = lock(Site::Written);
    for (key, off, n) in book.overlapping(backing, offset, len) {
        if let Some(e) = book.get(key)
            && e.chunk.upload_range(key.1, off, n).is_ok()
        {
            bump(13, n);
        }
    }
}

/// Whether a writer of ours must not write title range `start..start+len` by address (a granule
/// of it is a protected VRAM pool view: write through the backing instead).
pub(crate) fn owns(start: u64, len: u64) -> bool {
    if super::vram_shadow::owns(start, len) {
        return true;
    }
    if super::vram_tiles::enabled() {
        return super::vram_tiles::owns(start, len);
    }
    LIVE.load(Relaxed) != 0 && if split() { PUB.owns_any(start, len) } else { lock(Site::Owns).owns_any(start, len) }
}

/// `maps::readable_end` for `address`: a span never crosses an edge of a protected pool view (the
/// readable probe answers from the XMem books, which do not know our `PROT_NONE`; a host import over
/// it would fail or pin pages whose bytes are in VRAM). `Book::readable_end` is the rule.
pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
    let end = super::vram_shadow::readable_cap(address, end);
    if super::vram_tiles::enabled() {
        let capped = super::vram_tiles::readable_cap(address, end)?;
        if end.is_some_and(|e| capped < e) {
            bump(23, 1);
        }
        return Some(capped);
    }
    let end = end?;
    if LIVE.load(Relaxed) == 0 {
        return Some(end);
    }
    let Some(trap) = crate::devmem::host::TRAP.get() else { return Some(end) };
    // Lock-free first: no watched 2 MiB bucket in the span, nothing to cap (a GiB of span per
    // load; `VICTORY_READABLE_SCAN=1`: every bucket, as before).
    if !span_watched(trap, address, end) {
        return Some(end);
    }
    let capped = if split() { PUB.readable_end(address, end) } else { lock(Site::Readable).readable_end(address, end) };
    if capped < end {
        bump(23, 1);
    }
    Some(capped)
}

/// Whether [`readable_cap`] is answered by the shadows and the tiles alone, which both have a generation (not by the pool's trap).
#[inline]
pub(crate) fn capped_by_tables() -> bool {
    super::vram_tiles::enabled() || LIVE.load(Relaxed) == 0
}

/// Whether any 2 MiB bucket of `start..end` holds a protected granule.
pub(crate) fn span_watched(trap: &victory_devmem::park::Trap, start: u64, end: u64) -> bool {
    static SCAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SCAN.get_or_init(|| std::env::var_os("VICTORY_READABLE_SCAN").is_some_and(|v| v == "1")) {
        const BUCKET: u64 = 2 << 20;
        return (start / BUCKET..end.div_ceil(BUCKET)).any(|b| trap.is_watched((b * BUCKET).max(start)));
    }
    trap.any_watched(start, end)
}

pub(super) fn start_tick() {
    let _ = std::thread::Builder::new().name("vram-tick".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            tick();
        }
    });
}

/// Once a second: chunks of freed backings go; under driver pressure the coldest chunk goes home.
fn tick() {
    super::vram_sparse::drain();
    let Ok(cfg) = config() else { return };
    let mut punch_chunks = Vec::new();
    let mut book = lock(Site::Tick);
    book.tick = crate::frame::current();
    // Placements that never took this lock (`vram_place::fast`) report their frame here.
    for (key, _, c) in book.chunk_list() {
        book.set_last_use(key, c.used.load(Relaxed));
    }
    for key in book.dead(&|c| c.keep.strong_count() == 0 && !c.ready.is_pending()) {
        let _ = demote(&mut book, key, Cause::Dead, false, &Mover);
        bump(16, 1);
    }
    // Snapshots served to readers go back to `PROT_NONE`: the next read takes a fresh copy.
    let snaps = book.take_snaps();
    if !snaps.is_empty() {
        bump(27, snaps.len() as u64);
        if super::vram_host::rearm(&snaps).is_err() {
            // Left readable: a later read sees the old copy, a write still faults (read-only).
            bump(28, 1);
        } else if super::vram_punch::enabled() {
            // Under the book's lock, as `note_snapshot` is: every noted snapshot is in `snaps`.
            for (key, _, c) in book.chunk_list() {
                c.punch.lock().rearmed();
                punch_chunks.push((key.1, c));
            }
        }
    }
    victory_vulkan::budget::refresh();
    let pressed = victory_vulkan::budget::current().is_some_and(|s| s.exact && under_pressure(s.budget, s.usage, cfg.pressure_margin_pct));
    if pressed
        && let Some(key) = book.coldest()
        && book.get(key).is_some_and(|e| e.chunk.ready.is_ready())
    {
        if let Outcome::Moved { written } = demote(&mut book, key, Cause::Pressure, false, &Mover) {
            bump(15, 1);
            bump(21, written);
            tracing::info!(backing = key.0, start = key.1, "VICTORY_VRAM_POOL: VRAM pressure; the coldest pool chunk is back on the host");
        }
    }
    publish(&book);
    LIVE.store(book.len() as u64, Relaxed);
    drop(book);
    // Outside the book's lock: the punch only tries the chunk's gate and the writers' lock.
    for (start, c) in punch_chunks {
        c.punch_rearmed(start);
    }
}

/// `(name, value)` for `phys.vram.*`.
pub(crate) fn counts() -> Vec<(String, u64)> {
    let book = BOOK.try_lock();
    let (live, protected, demotions) = book.as_ref().map_or((0, 0, 0), |b| (b.placed_bytes, b.protected_granules() as u64, b.cpu_demotions));
    let mut out: Vec<(String, u64)> = NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let v = match i {
                2 => live,
                22 => protected,
                _ => COUNTS[i].load(Relaxed),
            };
            (format!("vram.{n}"), v)
        })
        .collect();
    let cfg = CFG.get().copied();
    super::vram_lock::counts(&mut out);
    super::vram_punch::counts(&mut out);
    out.push(("vram.enabled".into(), u64::from(matches!(cfg, Some(Ok(_))))));
    out.push(("vram.off_reason".into(), cfg.and_then(|c| c.err()).map_or(0, Off::code)));
    out.push(("vram.budget_bytes".into(), cfg.and_then(|c| c.ok()).map_or(0, |c| c.budget)));
    out.push(("vram.chunks_live".into(), LIVE.load(Relaxed)));
    out.push(("vram.cpu_demotions".into(), u64::from(demotions)));
    out
}
