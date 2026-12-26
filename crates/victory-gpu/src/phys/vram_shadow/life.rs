//! A shadow's life: made by the worker thread from the candidates dispatches report, checked once a
//! tick, sent home by a CPU fault, a straddling view, a remap or an edge write.
//!
//! Locks: a shadow's `gate` is held while its bytes move (creation: protect, copy in, open while it waits for the GPU (`gpu_wait.rs`);
//! demotion: retract, wait, copy back, unprotect). It is never held while waiting for the import table
//! (`devmem_publish` runs after creation released it), so a faulting thread that holds the table (`held`)
//! can be answered. `REG` is taken only for short bookkeeping, never across a GPU wait.
//!
//! A fault never waits for a *creation* (`home.rs`): [`Life`] says lock-free that the shadow is still being
//! made, the touch aborts it and opens the pages (the host bytes are intact: a creation only copies them
//! out). The readback of a live shadow is bounded the same way.

use std::any::Any;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_devmem::park::Fault;

use super::coherence::{Cause, State, may_create, poison_bytes, readback_bytes};
use super::edge::{self, Outcome};
use super::device::{Buf, Seg, put_bytes, read_seg, segments, with_bytes};
use super::home::{Life, finish_aborted};
use super::plan::Plan;
use super::watch::{self, Phase};
use super::{gpu_wait, standing};
use super::{
    C_BACKING_UPLOADS, C_BYTES_UP, C_CREATED, C_EDGE_CHECKS, C_FAILED, C_REFUSED, C_REFUSED_CPU, C_SMALL_CREATED, MIN_PAGES, NEXT_ID, PUBLISHED, REG,
    budget, max_bytes, min_bytes, publish, register_counters, ripe,
};
use crate::phys::vram_host::protect;

pub(super) use super::home::demote;

/// A piece of a copy: bounded so a 256 MiB range never needs a 256 MiB staging vector.
pub(super) const PIECE: u64 = 16 << 20;

pub(super) struct Shadow {
    pub(super) id: u64,
    pub(super) plan: Plan,
    /// Held while the shadow's bytes move; the state is what the others may rely on.
    pub(super) gate: Mutex<State>,
    /// The same state without the gate (a fault learns that a creation is running without waiting for it).
    pub(super) life: Life,
    pub(super) buf: Arc<Buf>,
    pub(super) segs: Vec<Seg>,
    keep: Vec<Weak<dyn Any + Send + Sync>>,
    /// `(offset in the range, host bytes expected there)` per edge: the poison, or the loader's bytes.
    pub(super) edges: Mutex<Vec<(u64, Vec<u8>)>>,
    /// When the shadow was made (the edge report says how old a shadow was when its edge changed).
    pub(super) born: Instant,
    /// A range a scratch-writer kernel writes (`scratch.rs`): its edge adoptions are not capped like a CPU range's.
    pub(super) scratch: bool,
    /// How many changed edges were adopted into the shadow (`edge.rs`).
    pub(super) adopted: std::sync::atomic::AtomicU64,
    /// Whether the pages hold trap counts: released once (`hold.rs`).
    pub(super) hold: super::hold::Hold,
    /// How many times the tick entered a displaced window again (`window.rs` caps it).
    pub(super) republished: std::sync::atomic::AtomicU32,
    /// Whole-edge rewrites adopted (`edge::rewrites_allowed`).
    pub(super) rewrites: std::sync::atomic::AtomicU32,
}

/// Why a candidate got no shadow.
#[derive(Debug)]
#[allow(dead_code)] // the payloads are read by `Debug` (the log)
pub(super) enum Why {
    Plan(super::plan::Refuse),
    Banned,
    /// VRAM tiles serve it already (`tiled.rs`).
    Tiled,
    /// A view in use straddles it (`standing.rs`): it would go home at that view's next resolution.
    Standing,
    Overlap,
    Budget,
    Excluded,
    NotPhysical,
    /// The tile books say the CPU writes this range (root tables, command chunks, cooling or banned pages).
    CpuWritten { granules: u64, excluded: u64, hostile: u64, collateral: u64 },
    /// A CPU touch overtook the creation (the pages are open, nothing was read back).
    Aborted,
    /// The copy into VRAM ran past `VICTORY_VRAM_SHADOW_FILL_MS`.
    Slow,
    Device(String),
}

// ---- host bytes of the range, by offset ----

/// `f(segment, offset in segment, bytes, offset in the piece)` over the part of each segment in
/// `[off, off + len)` of the range.
fn each_part(segs: &[Seg], off: u64, len: u64, mut f: impl FnMut(&Seg, u64, u64, u64) -> Option<()>) -> Option<()> {
    for s in segs {
        let (lo, hi) = (s.off.max(off), (s.off + s.len).min(off + len));
        if lo < hi {
            f(s, lo - s.off, hi - lo, lo - off)?;
        }
    }
    Some(())
}

pub(super) fn read_host(segs: &[Seg], off: u64, len: u64) -> Option<Vec<u8>> {
    let mut out = vec![0u8; len as usize];
    each_part(segs, off, len, |s, so, n, at| {
        with_bytes(&s.held, s.at + so, n, |b| out[at as usize..(at + n) as usize].copy_from_slice(b))
    })?;
    Some(out)
}

pub(super) fn write_host(segs: &[Seg], off: u64, bytes: &[u8]) -> Option<()> {
    each_part(segs, off, bytes.len() as u64, |s, so, n, at| {
        put_bytes(&s.held, s.at + so, &bytes[at as usize..(at + n) as usize])
    })
}

// ---- creation ----

fn refuse(why: Why) -> Result<(), Why> {
    C_REFUSED.fetch_add(1, Relaxed);
    Err(why)
}

/// How long the copy into VRAM may take (`VICTORY_VRAM_SHADOW_FILL_MS`, default 4000): the gate is held, and
/// a touch no longer waits for it, but a creation that cannot finish is not worth the GPU idle waits it costs.
fn fill_limit() -> Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_FILL_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4000)))
}

/// The creation was overtaken (or failed) with the pages trapped: opens them, leaves the books, returns `why`.
fn bail(sh: &Arc<Shadow>, gate: &mut State, why: Why) -> Result<(), Why> {
    *gate = State::Gone;
    finish_aborted(sh);
    if matches!(why, Why::Slow | Why::Device(_)) {
        C_FAILED.fetch_add(1, Relaxed);
    }
    if matches!(why, Why::Slow) {
        // A copy that cannot finish in time will not next time either; a GPU that was busy may be idle then.
        REG.lock().banned.add(sh.plan.start, sh.plan.end, super::bans::Kind::Hard, super::bans::now_ms());
    }
    Err(why)
}

/// Which rule asks for the shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum By {
    /// The lists of programs, or the length alone.
    Lists,
    Wide,
    Steady,
}

/// The shadow `by` would make of the range.
fn plan_for(start: u64, len: u64, by: By) -> Result<Plan, super::plan::Refuse> {
    if by == By::Steady {
        super::steady::plan(start, len).ok_or(super::plan::Refuse::NoWholePage)
    } else if by == By::Wide {
        Plan::small(start, len, super::small_min(), super::steady::SMALL_MAX)
    } else if let Some(plan) = super::named::short_plan(start, len) {
        plan
    } else if super::is_small_len(len) {
        Plan::small(start, len, super::small_min(), super::small_max())
    } else if super::is_medium_len(len) {
        // Between the small maximum and the large minimum (`VICTORY_VRAM_SHADOW_MEDIUM`): trapped pages, edge checks, as a large one.
        Plan::of(start, len, len, max_bytes(), MIN_PAGES)
    } else {
        Plan::of(start, len, min_bytes(), max_bytes(), MIN_PAGES)
    }
}

fn over_budget(reg: &super::Reg, len: u64, small: bool) -> bool {
    reg.bytes + len > budget() || (small && reg.by_id.values().filter(|s| s.plan.is_small()).count() >= super::small_cap())
}

/// Whether the range stays on the VRAM tiles that serve it (`tiled.rs`).
pub(super) fn on_tiles(start: u64, len: u64, wide: bool) -> bool {
    plan_for(start, len, if wide { By::Wide } else { By::Lists }).is_ok_and(|p| super::tiled::stays(&p))
}

/// Whether [`create`] would refuse the range at once, for what is known without touching it (no counter, no log).
pub(super) fn obstructed(start: u64, len: u64, wide: bool) -> bool {
    let Ok(plan) = plan_for(start, len, if wide { By::Wide } else { By::Lists }) else { return true };
    let (banned, full) = {
        let reg = REG.lock();
        (reg.banned.blocks(plan.start, plan.end, super::bans::now_ms()), over_budget(&reg, len, plan.is_small()))
    };
    banned || full || !PUBLISHED.load().overlapping(start, len).is_empty() || standing::would_block(&plan) || super::screen::would_ban(start, len, plan.is_small()) || super::tiled::stays(&plan)
}

pub(super) fn create(start: u64, len: u64, by: By) -> Result<(), Why> {
    register_counters();
    let plan = plan_for(start, len, by).map_err(Why::Plan)?;
    {
        let reg = REG.lock();
        let now = super::bans::now_ms();
        let banned = reg.banned.blocks(plan.start, plan.end, now);
        let overlaps = !PUBLISHED.load().overlapping(start, len).is_empty();
        // The GPU is idled after the pages are trapped (`Mover::wait_gpu`): idle is true by construction.
        if !may_create(true, banned, overlaps) {
            return refuse(if banned { Why::Banned } else { Why::Overlap });
        }
        if over_budget(&reg, len, plan.is_small()) {
            return refuse(Why::Budget);
        }
    }
    if standing::blocks(&plan) {
        return refuse(Why::Standing);
    }
    if super::tiled::leaves(&plan) {
        return refuse(Why::Tiled);
    }
    if super::screen::banned(start, len, plan.is_small()) {
        return refuse(Why::Excluded);
    }
    if !plan.is_small() && super::screen::enabled() {
        let (granules, excluded, hostile, collateral) = crate::phys::vram_tiles::cpu_census(plan.start, plan.len());
        if super::screen::cpu_written(granules, excluded, hostile) {
            C_REFUSED_CPU.fetch_add(1, Relaxed);
            return refuse(Why::CpuWritten { granules, excluded, hostile, collateral });
        }
    }
    let Some(parts) = segments(start, len, &|a| crate::phys::run_at(a)) else { return refuse(Why::NotPhysical) };
    let mut segs = Vec::with_capacity(parts.len());
    let mut keep = Vec::with_capacity(parts.len());
    for (run, off, n) in &parts {
        let held = crate::devmem::backing::Held::of(run).map_err(Why::Device)?;
        segs.push(Seg { off: *off, len: *n, backing: run.backing, at: run.offset + (start + off - run.va), held });
        keep.push(Arc::downgrade(&run.keep));
    }
    let buf = Arc::new(Buf::make(start, len).map_err(Why::Device)?);
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let sh = Arc::new(Shadow { id, plan, gate: Mutex::new(State::Creating), life: Life::new(), buf, segs, keep, edges: Mutex::new(Vec::new()), born: Instant::now(), scratch: super::scratch::claim(start, len), adopted: Default::default(), hold: Default::default(), republished: Default::default(), rewrites: Default::default() });
    let mark = watch::enter("create", Phase::Protect, start, len);
    let mut gate = sh.gate.lock();
    {
        let mut reg = REG.lock();
        let Ok(snap) = PUBLISHED.load().with(plan, id) else { return refuse(Why::Overlap) };
        if reg.banned.note_creation(plan.start, plan.end, super::bans::now_ms()) {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 24 {
                tracing::info!(start = format_args!("{start:#x}"), len, strikes = reg.banned.strikes(plan.start, plan.end), "VICTORY_VRAM_SHADOW: a ban ended; the range is shadowed again");
            }
        }
        reg.by_id.insert(id, sh.clone());
        reg.bytes += len;
        publish(snap);
    }
    // Tiles off the range, so a tile never answers a stamp before the shadow's window does.
    mark.phase(Phase::TileDemote);
    crate::phys::vram_tiles::demote_overlapping(plan.start, plan.len());
    mark.phase(Phase::Protect);
    let (lo, n) = plan.interior();
    if n > 0 && let Err(e) = sh.hold.arm(|| protect(&[(lo, n)])) {
        return bail(&sh, &mut gate, Why::Device(e));
    }
    // From here a CPU touch of a trapped page aborts the creation (`home.rs`): every step looks.
    if sh.life.is_aborted() {
        return bail(&sh, &mut gate, Why::Aborted);
    }
    mark.phase(Phase::GpuWait);
    // Until this is dropped no list that names the range is issued (`seal.rs`).
    let mut seal = None;
    let watched = plan.is_small() || super::counters::watches_medium(len);
    let sealed = watched && super::counters::enabled() && super::wide::sealed(by == By::Wide || super::args::inside(start, len) && !super::wide::gave_up(start));
    let idle = gpu_wait::idle_ungated(&mut gate, || {
        if !sealed {
            return true;
        }
        seal = Some(super::seal::close(plan.start, plan.end));
        super::seal::drained()
    });
    if seal.is_some() && !idle {
        super::wide::broke(start);
        return bail(&sh, &mut gate, Why::Aborted);
    }
    if !idle {
        // The GPU did not finish what was issued: its bytes are not the range's truth to copy. Give the range back.
        tracing::warn!(start = format_args!("{start:#x}"), len, "VICTORY_VRAM_SHADOW: the GPU did not idle in time; no shadow for this range");
        return bail(&sh, &mut gate, Why::Device("the GPU did not idle in time".into()));
    }
    if sh.life.is_aborted() {
        return bail(&sh, &mut gate, Why::Aborted);
    }
    mark.phase(Phase::Fill);
    if let Err(why) = fill_copy(&sh) {
        return bail(&sh, &mut gate, why);
    }
    if seal.as_ref().is_some_and(|s| !s.commit()) {
        super::wide::broke(start);
        return bail(&sh, &mut gate, Why::Aborted);
    }
    // The poison goes over the edges' host copy before the shadow is live and is taken back if a touch wins
    // the race for the state (the host bytes must be exactly the title's when a creation is overtaken).
    let edges = match fill_edges(&sh) {
        Ok(e) => e,
        Err(e) => return bail(&sh, &mut gate, Why::Device(e)),
    };
    if !sh.life.go_live() {
        restore_edges(&sh, &edges);
        return bail(&sh, &mut gate, Why::Aborted);
    }
    *sh.edges.lock() = edges.iter().map(|e| (e.off, e.expect.clone())).collect();
    *gate = State::Live;
    drop(gate);
    drop(mark);
    // The window goes in without the gate held: the import table may be busy with a parked thread.
    let publishing = watch::enter("create", Phase::ImportsWait, start, len);
    crate::resource::devmem_publish(start, len, sh.buf.buffer, sh.buf.first(), sh.buf.lead);
    drop(publishing);
    drop(seal);
    // Gone meanwhile (a fault right after the pages were trapped, a demotion that retracted before the window
    // was in): the window must not outlive it. The state is read without the gate (it may be held for a readback).
    if !sh.life.is_live() {
        crate::resource::devmem_retract_for(start, len, retract_limit());
    }
    C_CREATED.fetch_add(1, Relaxed);
    super::named::made(start, len);
    crate::phys::vram_tiles::written::ring::note_shadow(start, len);
    if plan.is_small() {
        C_SMALL_CREATED.fetch_add(1, Relaxed);
    }
    let n_created = C_CREATED.load(Relaxed);
    if n_created <= 32 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            lead = sh.buf.lead,
            device = format_args!("{:#x}", sh.buf.first()),
            segs = sh.segs.len(),
            edges = ?plan.edges(),
            "VICTORY_VRAM_SHADOW: a GPU-written range is served from VRAM"
        );
    }
    Ok(())
}

/// The range's bytes into VRAM, piece by piece; stops at a touch (`Aborted`) or past [`fill_limit`] (`Slow`).
fn fill_copy(sh: &Shadow) -> Result<(), Why> {
    let began = Instant::now();
    for s in &sh.segs {
        let mut done = 0;
        while done < s.len {
            if sh.life.is_aborted() {
                return Err(Why::Aborted);
            }
            if began.elapsed() > fill_limit() {
                tracing::warn!(start = format_args!("{:#x}", sh.plan.start), len = sh.plan.len(), "VICTORY_VRAM_SHADOW: the copy into VRAM is too slow; no shadow for this range");
                return Err(Why::Slow);
            }
            let n = PIECE.min(s.len - done);
            with_bytes(&s.held, s.at + done, n, |b| sh.buf.upload(s.off + done, b)).ok_or_else(|| Why::Device("map_view".into()))?.map_err(Why::Device)?;
            C_BYTES_UP.fetch_add(n, Relaxed);
            done += n;
        }
    }
    Ok(())
}

/// One edge: where it is in the range, the bytes the host holds after the poison, and the bytes it held before.
pub(super) struct Edge {
    pub(super) off: u64,
    /// What the host holds now (poison; a small shadow keeps the host's own bytes).
    pub(super) expect: Vec<u8>,
    orig: Vec<u8>,
    poisoned: bool,
}

/// The poison over the host copy of the range's edges (a small shadow: its host bytes are the baseline).
fn fill_edges(sh: &Shadow) -> Result<Vec<Edge>, String> {
    if sh.plan.is_small() {
        // Nothing is poisoned: the host bytes stay readable and are the baseline of the tick's compare.
        let b = read_host(&sh.segs, 0, sh.plan.len()).ok_or("host bytes")?;
        return Ok(vec![Edge { off: 0, expect: b.clone(), orig: b, poisoned: false }]);
    }
    // A named buffer keeps its own bytes there (`named.rs`).
    let kept = super::named::holds(sh.plan.start, sh.plan.len());
    let mut out = Vec::new();
    for (at, n) in sh.plan.edges() {
        let off = at - sh.plan.start;
        let orig = read_host(&sh.segs, off, n).ok_or("edge bytes")?;
        if kept {
            out.push(Edge { off, expect: orig.clone(), orig, poisoned: false });
            continue;
        }
        let poison = poison_bytes(n as usize);
        write_host(&sh.segs, off, &poison).ok_or("poison")?;
        out.push(Edge { off, expect: poison, orig, poisoned: true });
    }
    Ok(out)
}

/// A creation lost the race for the state after its poison went in: the title's edge bytes back, except the
/// ones the CPU wrote since (they differ from the poison).
fn restore_edges(sh: &Shadow, edges: &[Edge]) {
    for e in edges.iter().filter(|e| e.poisoned) {
        let Some(now) = read_host(&sh.segs, e.off, e.expect.len() as u64) else { continue };
        let bytes = readback_bytes(&e.orig, true, &[(0, e.expect.as_slice(), now.as_slice())]);
        let _ = write_host(&sh.segs, e.off, &bytes);
    }
}

/// Drops a shadow that never went live from the books.
pub(super) fn forget(sh: &Arc<Shadow>) {
    let mut reg = REG.lock();
    if reg.by_id.remove(&sh.id).is_some() {
        reg.bytes -= sh.plan.len();
        let snap = PUBLISHED.load().without(sh.id);
        publish(snap);
    }
}

// ---- bounded waits ----

/// How long a fault service thread waits for a shadow's gate (`VICTORY_VRAM_SHADOW_GATE_MS`, default 3000) before it
/// answers "retry": the gate is held while bytes move and the GPU is waited for, and one service thread parked on it
/// is one title thread that stays parked.
pub(super) fn gate_limit() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_GATE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)))
}

/// How long a demotion waits for the import table before it defers the retract (`VICTORY_VRAM_SHADOW_RETRACT_MS`, 50).
pub(super) fn retract_limit() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_RETRACT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(50)))
}

/// The shadow's gate. A fault service thread gives up after [`gate_limit`] (`None`: the access is retried).
pub(super) fn lock_gate(sh: &Shadow) -> Option<parking_lot::MutexGuard<'_, State>> {
    let g = watch::bounded_lock(&sh.gate, crate::devmem::svc::in_service(), gate_limit());
    if g.is_none() && watch::GATE_TIMEOUTS.fetch_add(1, Relaxed) < 8 {
        tracing::warn!(start = format_args!("{:#x}", sh.plan.start), len = sh.plan.len(), "VICTORY_VRAM_SHADOW: a fault answer gave up waiting for the shadow's gate; the access is retried");
    }
    g
}

// ---- the tick: edges and dead backings ----

/// The steady ranges (`steady.rs`) that are due.
fn make_steady() {
    for (start, len) in super::steady::ripe(crate::frame::current()) {
        // Only while every list on its way can be repaired; asked again next tick (`steady::ripe` keeps it).
        let watched = super::steady::watched(start, len);
        let held = if watched { super::counters::begin(start, len) } else { None };
        if watched && held.is_none() {
            super::counters::still_waiting(start, len);
            continue;
        }
        let result = create(start, len, By::Steady);
        drop(held);
        super::steady::tried(start, len, result.is_ok());
        super::verdict::attempt(start, len, &result);
        if result.is_ok() {
            super::counters::moving();
        }
    }
}

fn tick() {
    static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n_tick = TICKS.fetch_add(1, Relaxed);
    let all: Vec<Arc<Shadow>> = REG.lock().by_id.values().cloned().collect();
    let mut due = Vec::new();
    for sh in all {
        if sh.keep.iter().any(|k| k.strong_count() == 0) {
            demote(&sh, Cause::Remap, true);
            continue;
        }
        let Some(gate) = sh.gate.try_lock() else { continue };
        if *gate != State::Live {
            continue;
        }
        let outcome = edge::reconcile(&sh);
        if outcome == Outcome::Clean && sh.plan.is_small() && n_tick % super::small_refresh_ticks() == 0 {
            due.push(sh.clone());
        }
        drop(gate);
        C_EDGE_CHECKS.fetch_add(1, Relaxed);
        if outcome == Outcome::Home {
            super::window::note_displaced_on_home(&sh);
            demote(&sh, Cause::EdgeWrite, true);
        } else {
            super::window::check(&sh);
        }
    }
    super::refresh::all(&due);
    for (start, len, wide) in ripe() {
        let mut held = None;
        if wide && super::wide::refused(start, len) {
            continue;
        }
        if (wide || super::is_small_len(len)) && super::counters::enabled() || super::is_medium_len(len) && super::counters::watches_medium(len) {
            // Lists recorded while nobody looked (or a range the full table does not hold) could not be repaired: the next
            // sighting starts the watch again.
            held = super::counters::begin(start, len);
            if held.is_none() {
                continue;
            }
        }
        let result = create(start, len, if wide { By::Wide } else { By::Lists });
        drop(held);
        super::verdict::attempt(start, len, &result);
        match result {
            Ok(()) => super::counters::moving(),
            Err(why) => {
                static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 24 {
                    tracing::info!(start = format_args!("{start:#x}"), len, ?why, "VICTORY_VRAM_SHADOW: no shadow for this range");
                }
            }
        }
    }
    make_steady();
}

/// A test that compares books step by step: the worker's ticks take ripe candidates by the wall clock.
#[cfg(test)]
pub(super) static TEST_NO_TICKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn start_worker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        register_counters();
        super::watch::start_watcher();
        let _ = std::thread::Builder::new().name("vram-shadow".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            #[cfg(test)]
            if TEST_NO_TICKS.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            tick();
        });
    });
}

// ---- the loader writes bytes of the range through the backing ----

pub(super) fn backing_written(sh: &Arc<Shadow>, backing: u64, offset: u64, len: u64) {
    let hits: Vec<&Seg> = sh.segs.iter().filter(|s| s.backing == backing && s.at < offset + len && offset < s.at + s.len).collect();
    if hits.is_empty() {
        return;
    }
    // A CPU store on an edge is seen before the loader's bytes make the edge's baseline.
    let gate = sh.gate.lock();
    if *gate != State::Live {
        return;
    }
    if edge::reconcile(sh) == Outcome::Home {
        drop(gate);
        demote(sh, Cause::EdgeWrite, true);
        return;
    }
    for s in hits {
        let (lo, hi) = (s.at.max(offset), (s.at + s.len).min(offset + len));
        let Some(bytes) = read_seg_part(s, lo, hi - lo) else { continue };
        if sh.buf.upload(s.off + (lo - s.at), &bytes).is_ok() {
            C_BACKING_UPLOADS.fetch_add(1, Relaxed);
            C_BYTES_UP.fetch_add(hi - lo, Relaxed);
        }
    }
    // What the loader put on an edge is the truth in both copies: the baseline follows the host.
    let mut edges = sh.edges.lock();
    for (off, base) in edges.iter_mut() {
        if let Some(now) = read_host(&sh.segs, *off, base.len() as u64) {
            *base = now;
        }
    }
}

fn read_seg_part(s: &Seg, at: u64, n: u64) -> Option<Vec<u8>> {
    let part = Seg { off: s.off, len: n, backing: s.backing, at, held: s.held.clone() };
    read_seg(&part)
}

// ---- diagnostics ----

pub(super) fn log_fault(sh: &Shadow, addr: u64, f: Fault, ours: bool) {
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if LOGGED.fetch_add(1, Relaxed) >= 32 {
        return;
    }
    let at = (f.rip != 0).then(|| crate::phys::vram_fault::place_of(f.rip).1).flatten();
    tracing::warn!(
        address = format_args!("{addr:#x}"),
        start = format_args!("{:#x}", sh.plan.start),
        len = sh.plan.len(),
        thread = crate::phys::vram_fault::thread_name(f.tid),
        write = f.write,
        ours,
        at = at.as_deref().unwrap_or("unknown code"),
        stack = crate::phys::vram_fault::stack_frames(f.rsp),
        "VICTORY_VRAM_SHADOW: the CPU touched a shadowed range"
    );
}

// ---- small shadows ----

/// A small shadow starting at `start` went home because a view straddled it: the second time, the range is
/// banned (a 64 KiB view over a constants page would otherwise recreate it, with a GPU idle wait, forever).
pub(super) fn straddled_twice(start: u64) -> bool {
    static SEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, u32>>> = std::sync::LazyLock::new(Default::default);
    let mut m = SEEN.lock();
    let n = m.entry(start).or_insert(0);
    *n += 1;
    *n >= 2
}
