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
use victory_devmem::vram::{Ask, Book, Cause, Config, Off, Outcome, Refuse, configure, decide, demote, under_pressure};

use super::vram_host::{Chunk, Mover, protect};
use super::{Place, Plan, PhysRun};

type Views = Vec<(u64, u64, u64)>;
static BACKING_VIEWS: OnceLock<fn(u64, u64, u64) -> Views> = OnceLock::new();
static CFG: OnceLock<Result<Config, Off>> = OnceLock::new();
pub(super) static BOOK: LazyLock<Mutex<Book<Arc<Chunk>>>> = LazyLock::new(|| Mutex::new(Book::default()));
/// Live chunks: the lock-free "nothing to do" test of every hook.
pub(super) static LIVE: AtomicU64 = AtomicU64::new(0);

pub(crate) use super::vram_fault::{on_fault, set_title_image_lookup};

const NAMES: [&str; 31] = [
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
];
static COUNTS: [AtomicU64; 31] = [const { AtomicU64::new(0) }; 31];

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

/// What [`super::place`] does with a chunk.
pub(crate) enum Served {
    Vram(Place),
    /// VRAM owns these pages but cannot name this window: no import at all (a host import would
    /// show other bytes than the GPU's copy).
    Refused,
    /// Not ours: the host import as before.
    Host,
}

/// The part of `run` inside chunk bytes `start..start+len` of a chunk at buffer `buffer`, device
/// address `device`, as an import-table window.
pub(super) fn window(run: &PhysRun, start: u64, len: u64, buffer: u64, device: u64) -> Option<Place> {
    let lo = run.offset.max(start);
    let hi = (run.offset + run.len).min(start + len);
    let into = lo.checked_sub(start)?;
    let va_lo = run.va + (lo - run.offset);
    (hi > lo && va_lo >= into).then(|| Place { va_lo, va_hi: run.va + (hi - run.offset), buffer, device: device + into, into })
}

/// [`super::place`]'s question for `address` of `run` (the host plan would import `plan`).
pub(crate) fn place(run: &PhysRun, plan: &Plan, address: u64) -> Served {
    let Ok(cfg) = config() else { return Served::Host };
    let in_pool = crate::devmem::pool::contains(address);
    if !in_pool && LIVE.load(Relaxed) == 0 {
        return Served::Host;
    }
    let mut book = BOOK.lock();
    let at = run.offset + (address - run.va);
    if let Some(key) = book.chunk_for(run.backing, at) {
        book.touch(key);
        let e = book.get(key).expect("chunk_for answers live keys");
        let Some(p) = window(run, key.1, e.len, e.chunk.buffer, e.chunk.device) else { return Served::Refused };
        e.chunk.note_window(p.va_lo, p.va_hi);
        bump(0, 1);
        return Served::Vram(p);
    }
    if !in_pool {
        return Served::Host;
    }
    let Some(views_of) = BACKING_VIEWS.get().copied() else {
        bump(24, 1);
        return Served::Host;
    };
    book.tick = crate::frame::current();
    let ask = Ask {
        len: plan.len,
        host_chunk: super::host_chunk(run.backing, plan.chunk),
        driver_fits: victory_vulkan::budget::admits(victory_vulkan::budget::current(), plan.len),
    };
    // The views with their backing offsets (a snapshot of a read needs them); `decide` sees ranges.
    let at = std::cell::RefCell::new(Views::new());
    let views_plain = || {
        let v = views_of(run.backing, plan.start, plan.len);
        let plain = v.iter().map(|&(va, len, _)| (va, len)).collect();
        *at.borrow_mut() = v;
        plain
    };
    match decide(&cfg, &book, run.backing, plan.start, &ask, &views_plain, &|va, len| crate::devmem::pool::contains_range(va, len)) {
        Ok(_) => {}
        Err(why) => {
            let i = match why {
                Refuse::SharedView => 5,
                Refuse::Budget => 6,
                Refuse::DriverBudget => 7,
                Refuse::Breaker => 8,
                Refuse::HostFirst => 9,
                Refuse::Demoted => 10,
            };
            if why != Refuse::Demoted {
                bump(i, 1);
            }
            if why.lasting() {
                book.mark_host(run.backing, plan.start, plan.len);
            }
            return Served::Host;
        }
    }
    let views = at.into_inner();
    make(&mut book, run, plan, &views)
}

/// A new VRAM chunk for `plan` (the book's lock held: a fault on its views waits for the end).
/// Order: zeroed VRAM, views protected, *then* the backing's data pages copied in, so no CPU
/// write can land behind the copy.
fn make(book: &mut Book<Arc<Chunk>>, run: &PhysRun, plan: &Plan, views: &[(u64, u64, u64)]) -> Served {
    let key = (run.backing, plan.start);
    let chunk = match Chunk::make(run, plan.len) {
        Ok(c) => c,
        Err(why) => {
            bump(11, 1);
            tracing::warn!(why, bytes = plan.len, "VICTORY_VRAM_POOL: no VRAM chunk; this part of the pool stays a host import");
            book.mark_host(run.backing, plan.start, plan.len);
            return Served::Host;
        }
    };
    book.insert(key, Arc::new(chunk), plan.len);
    let fresh = book.add_views_at(key, views);
    let copied = match protect(&fresh) {
        Ok(()) => book.get(key).expect("inserted above").chunk.upload_data(plan.start),
        Err(why) => Err(why),
    };
    let copied = match copied {
        Ok(n) => n,
        Err(why) => {
            bump(12, 1);
            tracing::warn!(why, "VICTORY_VRAM_POOL: a chunk could not be protected or filled; it stays a host import");
            // Nothing ran on the GPU through it yet: no readback, just the views back to normal.
            let _ = demote(book, key, Cause::Abort, false, &Mover);
            return Served::Host;
        }
    };
    bump(1, 1);
    bump(4, copied);
    let live = LIVE.fetch_add(1, Relaxed) + 1;
    COUNTS[3].fetch_max(book.placed_bytes, Relaxed);
    if live == 1 {
        start_tick();
    }
    tracing::info!(
        backing = run.backing,
        start = plan.start,
        bytes = plan.len,
        views = views.len(),
        copied,
        "VICTORY_VRAM_POOL: a chunk of the pool lives in VRAM"
    );
    let e = book.get(key).expect("inserted above");
    match window(run, plan.start, plan.len, e.chunk.buffer, e.chunk.device) {
        Some(p) => {
            e.chunk.note_window(p.va_lo, p.va_hi);
            bump(0, 1);
            Served::Vram(p)
        }
        None => Served::Refused,
    }
}

/// The title mapped other pages (or nothing) at `start..start+len`.
pub(crate) fn on_remapped(start: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let mut book = BOOK.lock();
    let gone = book.drop_views_in(start, end);
    super::vram_host::forget(&victory_devmem::vram::ranges_of(gone));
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
            if protect(&fresh).is_err() {
                // An unprotectable view of VRAM pages: the chunk goes home rather than show two memories.
                bump(12, 1);
                let _ = demote(&mut book, key, Cause::Cpu, false, &Mover);
                LIVE.store(book.len() as u64, Relaxed);
            }
            va = stop.max(va + GRANULE);
        }
        at = piece_end.max(at + GRANULE);
    }
}

/// Bytes `offset..offset+len` of `backing` were written through the backing (DirectStorage: a
/// page-list read, or a plain read redirected away from protected pool views): the VRAM copy of
/// every chunk they overlap gets them, once per chunk whatever the number of aliases.
pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let book = BOOK.lock();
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
    LIVE.load(Relaxed) != 0 && BOOK.lock().owns_any(start, len)
}

/// `maps::readable_end` for `address`: a span never crosses an edge of a protected pool view (the
/// readable probe answers from the XMem books, which do not know our `PROT_NONE`; a host import over
/// it would fail or pin pages whose bytes are in VRAM). `Book::readable_end` is the rule.
pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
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
    let capped = BOOK.lock().readable_end(address, end);
    if capped < end {
        bump(23, 1);
    }
    Some(capped)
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

fn start_tick() {
    let _ = std::thread::Builder::new().name("vram-tick".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            tick();
        }
    });
}

/// Once a second: chunks of freed backings go; under driver pressure the coldest chunk goes home.
fn tick() {
    let Ok(cfg) = config() else { return };
    let mut book = BOOK.lock();
    book.tick = crate::frame::current();
    for key in book.dead(&|c| c.keep.strong_count() == 0) {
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
        }
    }
    victory_vulkan::budget::refresh();
    let pressed = victory_vulkan::budget::current().is_some_and(|s| s.exact && under_pressure(s.budget, s.usage, cfg.pressure_margin_pct));
    if pressed && let Some(key) = book.coldest() {
        if let Outcome::Moved { written } = demote(&mut book, key, Cause::Pressure, false, &Mover) {
            bump(15, 1);
            bump(21, written);
            tracing::info!(backing = key.0, start = key.1, "VICTORY_VRAM_POOL: VRAM pressure; the coldest pool chunk is back on the host");
        }
    }
    LIVE.store(book.len() as u64, Relaxed);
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
    out.push(("vram.enabled".into(), u64::from(matches!(cfg, Some(Ok(_))))));
    out.push(("vram.off_reason".into(), cfg.and_then(|c| c.err()).map_or(0, Off::code)));
    out.push(("vram.budget_bytes".into(), cfg.and_then(|c| c.ok()).map_or(0, |c| c.budget)));
    out.push(("vram.chunks_live".into(), LIVE.load(Relaxed)));
    out.push(("vram.cpu_demotions".into(), u64::from(demotions)));
    out
}
