//! [`super::place`]'s VRAM half: serving a chunk of the title's pool from device-local memory, and
//! making one.
//!
//! Split mode (`VICTORY_VRAM_BOOK_SPLIT`, default): a placement of an existing, made chunk is a
//! lock-free lookup of the published list; making a chunk runs allocation and zero fill *before*
//! the book's lock, takes the lock only to enter the chunk and protect its views, and copies the
//! data pages *after* releasing it (a fault on a view, or a placement of the chunk, waits on the
//! chunk's marker). One maker at a time (`MAKE`), readers never wait for it. `=0`: the old path,
//! every step under the book's lock.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use victory_devmem::vram::{Ask, Book, Cause, Config, Refuse, decide, demote};

use super::vram::{BACKING_VIEWS, COUNTS, LIVE, Views, bump, config, publish, start_tick};
use super::vram_host::{Chunk, Mover, protect};
use super::vram_lock::{Held, Site, lock, split};
use super::{Place, PhysRun, Plan};

/// What [`super::place`] does with a chunk.
pub(crate) enum Served {
    Vram(Place),
    /// VRAM owns these pages but cannot name this window: no import at all (a host import would
    /// show other bytes than the GPU's copy).
    Refused,
    /// Not ours: the host import as before.
    Host,
}

/// One maker at a time (the budget and the "already made" answer need it); readers never take it.
static MAKE: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
/// Bumped by every remap: a maker's view list older than this is refetched under the book's lock.
pub(super) static REMAP_GEN: AtomicU64 = AtomicU64::new(0);
static TICKING: AtomicBool = AtomicBool::new(false);

/// The part of `run` inside chunk bytes `start..start+len` of a chunk at buffer `buffer`, device
/// address `device`, as an import-table window.
pub(super) fn window(run: &PhysRun, start: u64, len: u64, buffer: u64, device: u64) -> Option<Place> {
    let lo = run.offset.max(start);
    let hi = (run.offset + run.len).min(start + len);
    let into = lo.checked_sub(start)?;
    let va_lo = run.va + (lo - run.offset);
    (hi > lo && va_lo >= into).then(|| Place { va_lo, va_hi: run.va + (hi - run.offset), buffer, device: device + into, into })
}

enum Hit {
    None,
    Refused,
    Found(Place, Arc<Chunk>),
}

/// The existing chunk holding `address`'s page, with the window of `run` in it.
fn hit(book: &mut Book<Arc<Chunk>>, run: &PhysRun, address: u64) -> Hit {
    let at = run.offset + (address - run.va);
    let Some(key) = book.chunk_for(run.backing, at) else { return Hit::None };
    book.touch(key);
    let e = book.get(key).expect("chunk_for answers live keys");
    match window(run, key.1, e.len, e.chunk.buffer, e.chunk.device) {
        Some(p) => Hit::Found(p, e.chunk.clone()),
        None => Hit::Refused,
    }
}

/// A found chunk's window is published to the import table: remember it for retraction. A chunk
/// that went home meanwhile is not served (its retraction has run; the host import answers).
fn serve(p: Place, chunk: &Chunk) -> Served {
    let p = super::vram_sparse::windowed(p, chunk);
    chunk.note_window(p.va_lo, p.va_hi);
    if chunk.dead.load(SeqCst) {
        return Served::Host;
    }
    bump(0, 1);
    Served::Vram(p)
}

/// Whether a new chunk may be made for `plan`; the views with their backing offsets if so.
fn want(book: &mut Book<Arc<Chunk>>, cfg: &Config, run: &PhysRun, plan: &Plan) -> Result<Views, Served> {
    let Some(views_of) = BACKING_VIEWS.get().copied() else {
        bump(24, 1);
        return Err(Served::Host);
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
    match decide(cfg, book, run.backing, plan.start, &ask, &views_plain, &|va, len| crate::devmem::pool::contains_range(va, len)) {
        Ok(_) => Ok(at.into_inner()),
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
            Err(Served::Host)
        }
    }
}

/// [`super::place`]'s question for `address` of `run` (the host plan would import `plan`).
pub(crate) fn place(run: &PhysRun, plan: &Plan, address: u64) -> Served {
    if super::vram_tiles::enabled() {
        return super::vram_tiles::place_address(address).map_or(Served::Host, Served::Vram);
    }
    let Ok(cfg) = config() else { return Served::Host };
    let in_pool = crate::devmem::pool::contains(address);
    if !in_pool && LIVE.load(Relaxed) == 0 {
        return Served::Host;
    }
    if split() { place_split(&cfg, run, plan, address, in_pool) } else { place_old(&cfg, run, plan, address, in_pool) }
}

fn place_old(cfg: &Config, run: &PhysRun, plan: &Plan, address: u64, in_pool: bool) -> Served {
    let mut book = lock(Site::Place);
    match hit(&mut book, run, address) {
        Hit::Found(p, chunk) => return serve(p, &chunk),
        Hit::Refused => return Served::Refused,
        Hit::None => {}
    }
    if !in_pool {
        return Served::Host;
    }
    match want(&mut book, cfg, run, plan) {
        Ok(views) => {
            book.as_site(Site::Make);
            make_old(&mut book, run, plan, &views)
        }
        Err(s) => s,
    }
}

/// The lock-free answer for a made chunk: `None` = take the slow path.
fn fast(run: &PhysRun, address: u64) -> Option<Served> {
    let at = run.offset + (address - run.va);
    let (key, len, chunk) = super::vram::PUB.chunk_for(run.backing, at)?;
    if !chunk.ready.is_ready() {
        return None;
    }
    chunk.used.store(crate::frame::current(), Relaxed);
    let Some(p) = window(run, key.1, len, chunk.buffer, chunk.device) else { return Some(Served::Refused) };
    let p = super::vram_sparse::windowed(p, &chunk);
    chunk.note_window(p.va_lo, p.va_hi);
    if chunk.dead.load(SeqCst) {
        return None;
    }
    bump(0, 1);
    bump(31, 1);
    Some(Served::Vram(p))
}

fn place_split(cfg: &Config, run: &PhysRun, plan: &Plan, address: u64, in_pool: bool) -> Served {
    loop {
        if let Some(s) = fast(run, address) {
            return s;
        }
        let gen0 = REMAP_GEN.load(SeqCst);
        let mut book = lock(Site::Place);
        match hit(&mut book, run, address) {
            Hit::Found(p, chunk) => {
                drop(book);
                if !chunk.ready.wait() {
                    continue;
                }
                return serve(p, &chunk);
            }
            Hit::Refused => return Served::Refused,
            Hit::None => {}
        }
        if !in_pool {
            return Served::Host;
        }
        let views = match want(&mut book, cfg, run, plan) {
            Ok(v) => v,
            Err(s) => return s,
        };
        drop(book);
        // Only a maker queues here: the lookups above never wait for a make.
        let _making = MAKE.lock();
        {
            let book = lock(Site::Place);
            if book.chunk_for(run.backing, plan.start).is_some() {
                continue; // another maker was first: answer from its chunk
            }
            if book.is_host(run.backing, plan.start, plan.len) {
                return Served::Host;
            }
        }
        return make_split(run, plan, views, gen0);
    }
}

fn first_live(book: &Book<Arc<Chunk>>) {
    LIVE.store(book.len() as u64, Relaxed);
    if !TICKING.swap(true, SeqCst) {
        start_tick();
    }
}

/// A new VRAM chunk for `plan`, the old way (the book's lock held throughout: a fault on its views
/// waits for the end). Order: zeroed VRAM, views protected, *then* the backing's data pages copied
/// in, so no CPU write can land behind the copy.
fn make_old(book: &mut Held, run: &PhysRun, plan: &Plan, views: &[(u64, u64, u64)]) -> Served {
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
    chunk.ready.set(true);
    book.insert(key, Arc::new(chunk), plan.len);
    let fresh = book.add_views_at(key, views);
    publish(book);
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
            publish(book);
            return Served::Host;
        }
    };
    made(book.placed_bytes, run, plan, views.len(), copied);
    first_live(book);
    let e = book.get(key).expect("inserted above");
    match window(run, plan.start, plan.len, e.chunk.buffer, e.chunk.device) {
        Some(p) => {
            let p = super::vram_sparse::windowed(p, &e.chunk);
            e.chunk.note_window(p.va_lo, p.va_hi);
            bump(0, 1);
            Served::Vram(p)
        }
        None => Served::Refused,
    }
}

fn made(placed: u64, run: &PhysRun, plan: &Plan, views: usize, copied: u64) {
    bump(1, 1);
    bump(4, copied);
    COUNTS[3].fetch_max(placed, Relaxed);
    tracing::info!(backing = run.backing, start = plan.start, bytes = plan.len, views, copied, "VICTORY_VRAM_POOL: a chunk of the pool lives in VRAM");
}

/// A new VRAM chunk for `plan` with the book's lock held only for bookkeeping and protection.
fn make_split(run: &PhysRun, plan: &Plan, views: Views, gen0: u64) -> Served {
    let key = (run.backing, plan.start);
    // Slow, and nobody waits for it: device memory and its zero fill.
    let chunk = match Chunk::make(run, plan.len) {
        Ok(c) => Arc::new(c),
        Err(why) => {
            bump(11, 1);
            tracing::warn!(why, bytes = plan.len, "VICTORY_VRAM_POOL: no VRAM chunk; this part of the pool stays a host import");
            lock(Site::Make).mark_host(run.backing, plan.start, plan.len);
            return Served::Host;
        }
    };
    let mut book = lock(Site::Make);
    // A remap since the decision (it bumps the counter before it takes this lock) left the view
    // list stale: ask again under the lock, so no remap slips between the list and the entry.
    let views = if REMAP_GEN.load(SeqCst) == gen0 {
        views
    } else {
        BACKING_VIEWS.get().map_or(views, |f| f(run.backing, plan.start, plan.len))
    };
    // Enter, then protect, under the lock (a remap must not move a view between the two); the
    // chunk is `pending`, so a fault on a protected view waits for the data copy below.
    book.insert(key, chunk.clone(), plan.len);
    let fresh = book.add_views_at(key, &views);
    publish(&book);
    first_live(&book);
    let protected = protect(&fresh);
    let placed = book.placed_bytes;
    drop(book);
    let copied = protected.and_then(|()| {
        let _gate = chunk.gate.lock();
        if chunk.dead.load(SeqCst) { Err("demoted while being made".to_string()) } else { chunk.upload_data(plan.start) }
    });
    let copied = match copied {
        Ok(n) => n,
        Err(why) => {
            bump(12, 1);
            tracing::warn!(why, "VICTORY_VRAM_POOL: a chunk could not be protected or filled; it stays a host import");
            let mut book = lock(Site::Make);
            let _ = demote(&mut book, key, Cause::Abort, false, &Mover);
            publish(&book);
            first_live(&book);
            drop(book);
            chunk.ready.set(false);
            return Served::Host;
        }
    };
    made(placed, run, plan, views.len(), copied);
    chunk.ready.set(true);
    match window(run, plan.start, plan.len, chunk.buffer, chunk.device) {
        Some(p) => serve(p, &chunk),
        None => Served::Refused,
    }
}
