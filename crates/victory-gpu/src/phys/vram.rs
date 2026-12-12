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

static BACKING_VIEWS: OnceLock<fn(u64, u64, u64) -> Vec<(u64, u64)>> = OnceLock::new();
static CFG: OnceLock<Result<Config, Off>> = OnceLock::new();
static BOOK: LazyLock<Mutex<Book<Arc<Chunk>>>> = LazyLock::new(|| Mutex::new(Book::default()));
/// Live chunks: the lock-free "nothing to do" test of every hook.
static LIVE: AtomicU64 = AtomicU64::new(0);

const NAMES: [&str; 25] = [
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
];
static COUNTS: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];

fn bump(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// Registers the title books' "every view of these backing bytes" (`victory-hle`).
pub(crate) fn set_backing_views(f: fn(u64, u64, u64) -> Vec<(u64, u64)>) {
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
    let views = match decide(&cfg, &book, run.backing, plan.start, &ask, &|| views_of(run.backing, plan.start, plan.len), &|va, len| {
        crate::devmem::pool::contains_range(va, len)
    }) {
        Ok(v) => v,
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
    };
    make(&mut book, run, plan, &views)
}

/// A new VRAM chunk for `plan` (the book's lock held: a fault on its views waits for the end).
/// Order: zeroed VRAM, views protected, *then* the backing's data pages copied in, so no CPU
/// write can land behind the copy.
fn make(book: &mut Book<Arc<Chunk>>, run: &PhysRun, plan: &Plan, views: &[(u64, u64)]) -> Served {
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
    let fresh = book.add_views(key, views);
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

/// The parked fault at `addr` (`devmem::trap`). `None`: not pool memory, ask the executor.
pub(crate) fn on_fault(addr: u64, held: bool) -> Option<bool> {
    let mut book = BOOK.lock();
    if let Some(key) = book.owner(addr) {
        if held {
            bump(18, 1);
        }
        let out = demote(&mut book, key, Cause::Cpu, held, &Mover);
        LIVE.store(book.len() as u64, Relaxed);
        return Some(match out {
            Outcome::Moved { written } => {
                bump(14, 1);
                bump(17, 1);
                bump(21, written);
                if COUNTS[14].load(Relaxed) <= 16 {
                    tracing::warn!(
                        address = format_args!("{addr:#x}"),
                        backing = key.0,
                        start = key.1,
                        "VICTORY_VRAM_POOL: the CPU touched pool memory; that chunk is back on the host for the run"
                    );
                }
                true
            }
            Outcome::Lost => {
                bump(20, 1);
                tracing::error!(address = format_args!("{addr:#x}"), "VICTORY_VRAM_POOL: a VRAM chunk could not be read back; its views stay unreadable");
                false
            }
            Outcome::Missing => true,
        });
    }
    if book.was_freed(addr) {
        bump(19, 1);
        return Some(true);
    }
    book.is_lost(addr).then_some(false)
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
            let fresh = book.add_views(key, &[(va, stop - va)]);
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

/// DirectStorage wrote `start..start+len` (a title address showing the written pages).
pub(crate) fn on_written(start: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let Some(run) = super::run_at(start) else { return };
    let end = start.saturating_add(len).min(run.va + run.len);
    let book = BOOK.lock();
    let mut va = start;
    while va < end {
        let off = run.offset + (va - run.va);
        let Some(key) = book.chunk_for(run.backing, off) else {
            va = (va / GRANULE + 1) * GRANULE;
            continue;
        };
        let Some(e) = book.get(key) else { break };
        let n = (end - va).min(key.1 + e.len - off);
        if e.chunk.upload_range(key.1, off - key.1, n).is_ok() {
            bump(13, n);
        }
        va += n;
    }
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
    // Lock-free first: no watched 2 MiB bucket in the span, nothing to cap.
    const BUCKET: u64 = 2 << 20;
    if !(address / BUCKET..end.div_ceil(BUCKET)).any(|b| trap.is_watched((b * BUCKET).max(address))) {
        return Some(end);
    }
    let capped = BOOK.lock().readable_end(address, end);
    if capped < end {
        bump(23, 1);
    }
    Some(capped)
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
