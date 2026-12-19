//! A shadow's life: made by the worker thread from the candidates dispatches report, checked once a
//! tick, sent home by a CPU fault, a straddling view, a remap or an edge write.
//!
//! Locks: a shadow's `gate` is held while its bytes move (creation: protect, wait for the GPU, copy in;
//! demotion: retract, wait, copy back, unprotect). It is never held while waiting for the import table
//! (`devmem_publish` runs after creation released it), so a faulting thread that holds the table (`held`)
//! can be answered. `REG` is taken only for short bookkeeping, never across a GPU wait.

use std::any::Any;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use victory_devmem::park::Fault;

use super::coherence::{Cause, State, demotion, edges_changed, may_create, poison_bytes, readback_bytes};
use super::device::{Buf, Seg, read_seg, segments, with_bytes};
use super::plan::Plan;
use super::{
    C_BACKING_UPLOADS, C_BYTES_BACK, C_SMALL_CREATED, C_SMALL_REFRESHES, C_BYTES_UP, C_CREATED, C_DEMOTED, C_EDGE_CHECKS, C_FAILED, C_LOST, C_REFUSED, MIN_PAGES, NEXT_ID, PUBLISHED,
    REG, budget, max_bytes, min_bytes, publish, register_counters, ripe,
};
use crate::phys::vram_host::{Mover, protect, unprotect};
use victory_devmem::vram::Mover as _;

/// A piece of a copy: bounded so a 256 MiB range never needs a 256 MiB staging vector.
const PIECE: u64 = 16 << 20;

pub(super) struct Shadow {
    pub(super) id: u64,
    pub(super) plan: Plan,
    /// Held while the shadow's bytes move; the state is what the others may rely on.
    pub(super) gate: Mutex<State>,
    pub(super) buf: Arc<Buf>,
    pub(super) segs: Vec<Seg>,
    keep: Vec<Weak<dyn Any + Send + Sync>>,
    /// `(offset in the range, host bytes expected there)` per edge: the poison, or the loader's bytes.
    edges: Mutex<Vec<(u64, Vec<u8>)>>,
}

/// Why a candidate got no shadow.
#[derive(Debug)]
#[allow(dead_code)] // the payloads are read by `Debug` (the log)
pub(super) enum Why {
    Plan(super::plan::Refuse),
    Banned,
    Overlap,
    Budget,
    Excluded,
    NotPhysical,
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

fn read_host(segs: &[Seg], off: u64, len: u64) -> Option<Vec<u8>> {
    let mut out = vec![0u8; len as usize];
    each_part(segs, off, len, |s, so, n, at| {
        with_bytes(&s.held, s.at + so, n, |b| out[at as usize..(at + n) as usize].copy_from_slice(b))
    })?;
    Some(out)
}

fn write_host(segs: &[Seg], off: u64, bytes: &[u8]) -> Option<()> {
    each_part(segs, off, bytes.len() as u64, |s, so, n, at| {
        with_bytes(&s.held, s.at + so, n, |b| b.copy_from_slice(&bytes[at as usize..(at + n) as usize]))
    })
}

// ---- creation ----

fn refuse(why: Why) -> Result<(), Why> {
    C_REFUSED.fetch_add(1, Relaxed);
    Err(why)
}

pub(super) fn create(start: u64, len: u64) -> Result<(), Why> {
    register_counters();
    let plan = if super::is_small_len(len) {
        Plan::small(start, len, super::small_min(), super::small_max())
    } else {
        Plan::of(start, len, min_bytes(), max_bytes(), MIN_PAGES)
    }
    .map_err(Why::Plan)?;
    {
        let reg = REG.lock();
        let banned = reg.banned.iter().any(|&(s, e)| s < plan.end && plan.start < e);
        let overlaps = !PUBLISHED.load().overlapping(start, len).is_empty();
        // The GPU is idled after the pages are trapped (`Mover::wait_gpu`): idle is true by construction.
        if !may_create(true, banned, overlaps) {
            return refuse(if banned { Why::Banned } else { Why::Overlap });
        }
        if reg.bytes + len > budget() || (plan.is_small() && reg.by_id.values().filter(|s| s.plan.is_small()).count() >= super::small_cap()) {
            return refuse(Why::Budget);
        }
    }
    if crate::phys::vram_tiles::range_excluded(start, len) {
        return refuse(Why::Excluded);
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
    let sh = Arc::new(Shadow { id, plan, gate: Mutex::new(State::Creating), buf, segs, keep, edges: Mutex::new(Vec::new()) });
    let mut gate = sh.gate.lock();
    {
        let mut reg = REG.lock();
        let Ok(snap) = PUBLISHED.load().with(plan, id) else { return refuse(Why::Overlap) };
        reg.by_id.insert(id, sh.clone());
        reg.bytes += len;
        publish(snap);
    }
    // Tiles off the range, so a tile never answers a stamp before the shadow's window does.
    crate::phys::vram_tiles::demote_overlapping(plan.start, plan.len());
    let (lo, n) = plan.interior();
    if n > 0 && let Err(e) = protect(&[(lo, n)]) {
        *gate = State::Gone;
        forget(&sh);
        return Err(Why::Device(e));
    }
    Mover.wait_gpu();
    if let Err(e) = fill(&sh) {
        if n > 0 {
            unprotect(&[(lo, n)]);
        }
        *gate = State::Gone;
        forget(&sh);
        C_FAILED.fetch_add(1, Relaxed);
        return Err(Why::Device(e));
    }
    *gate = State::Live;
    drop(gate);
    // The window goes in without the gate held: the import table may be busy with a parked thread.
    crate::resource::devmem_publish(start, len, sh.buf.buffer, sh.buf.first(), sh.buf.lead);
    // Gone meanwhile (a fault right after the pages were trapped): the window must not outlive it.
    if *sh.gate.lock() != State::Live {
        crate::resource::devmem_retract(start, len, true);
    }
    C_CREATED.fetch_add(1, Relaxed);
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

/// The range's bytes into VRAM, then the poison over the host copy of its edges.
fn fill(sh: &Shadow) -> Result<(), String> {
    for s in &sh.segs {
        let mut done = 0;
        while done < s.len {
            let n = PIECE.min(s.len - done);
            with_bytes(&s.held, s.at + done, n, |b| sh.buf.upload(s.off + done, b)).ok_or("map_view")??;
            C_BYTES_UP.fetch_add(n, Relaxed);
            done += n;
        }
    }
    let mut edges = Vec::new();
    if sh.plan.is_small() {
        // Nothing is poisoned: the host bytes stay readable and are the baseline of the tick's compare.
        edges.push((0, read_host(&sh.segs, 0, sh.plan.len()).ok_or("host bytes")?));
    } else {
        for (at, n) in sh.plan.edges() {
            let off = at - sh.plan.start;
            let poison = poison_bytes(n as usize);
            write_host(&sh.segs, off, &poison).ok_or("poison")?;
            edges.push((off, poison));
        }
    }
    *sh.edges.lock() = edges;
    Ok(())
}

/// Drops a shadow that never went live from the books.
fn forget(sh: &Arc<Shadow>) {
    let mut reg = REG.lock();
    if reg.by_id.remove(&sh.id).is_some() {
        reg.bytes -= sh.plan.len();
        let snap = PUBLISHED.load().without(sh.id);
        publish(snap);
    }
}

// ---- demotion ----

/// Brings the shadow home. `may_wait`: the caller may block on the import table (not a faulting thread
/// that holds it, not a recorder that may).
pub(super) fn demote(sh: &Arc<Shadow>, cause: Cause, may_wait: bool) {
    let mut gate = sh.gate.lock();
    if *gate != State::Live {
        return;
    }
    *gate = State::Demoting;
    let d = demotion(cause);
    let plan = sh.plan;
    // New stamps resolve to the host again; recordings that already named the shadow keep its buffer
    // alive until the retirement margin.
    crate::resource::devmem_retract(plan.start, plan.len(), may_wait);
    if d.readback {
        Mover.wait_gpu();
        if let Err(why) = read_back(sh, d.keep_cpu_edges) {
            C_LOST.fetch_add(1, Relaxed);
            tracing::error!(why, start = format_args!("{:#x}", plan.start), "VICTORY_VRAM_SHADOW: a shadow could not be read back; its bytes are lost");
        }
    }
    let (lo, n) = plan.interior();
    if n > 0 {
        unprotect(&[(lo, n)]);
    }
    let ban = d.ban || (plan.is_small() && cause == Cause::Straddle && straddled_twice(plan.start));
    {
        let mut reg = REG.lock();
        if reg.by_id.remove(&sh.id).is_some() {
            reg.bytes -= plan.len();
            publish(PUBLISHED.load().without(sh.id));
        }
        if ban {
            reg.banned.push((plan.start, plan.end));
        }
    }
    *gate = State::Gone;
    drop(gate);
    let slot = match cause {
        Cause::Cpu { write: false, .. } => 0,
        Cause::Cpu { write: true, .. } => 1,
        Cause::EdgeWrite => 2,
        Cause::Straddle => 3,
        Cause::Remap => 4,
    };
    C_DEMOTED[slot].fetch_add(1, Relaxed);
    let total: u64 = C_DEMOTED.iter().map(|c| c.load(Relaxed)).sum();
    if total <= 32 {
        tracing::info!(start = format_args!("{:#x}", plan.start), len = plan.len(), ?cause, readback = d.readback, ban = d.ban, "VICTORY_VRAM_SHADOW: a shadow went home");
    }
    crate::remap::retire_unlisted(sh.buf.clone(), plan.len());
}

/// The shadow's bytes into the backing; edge bytes the CPU changed since creation keep the CPU's value.
fn read_back(sh: &Shadow, keep_cpu_edges: bool) -> Result<(), String> {
    let plan = sh.plan;
    let edges = sh.edges.lock().clone();
    let total = plan.len();
    let mut off = 0;
    while off < total {
        // Pieces end at the edges so an edge is merged whole.
        let cut = edges.iter().map(|(o, b)| [*o, *o + b.len() as u64]).flatten().filter(|&c| c > off).min().unwrap_or(total);
        let n = PIECE.min(cut - off);
        let mut bytes = vec![0u8; n as usize];
        sh.buf.read(off, &mut bytes)?;
        let edge = edges.iter().find(|(o, b)| *o == off && b.len() as u64 == n);
        if let Some((o, base)) = edge {
            let now = read_host(&sh.segs, *o, n).ok_or("host edge")?;
            bytes = readback_bytes(&bytes, keep_cpu_edges, &[(0, base.as_slice(), now.as_slice())]);
        }
        write_host(&sh.segs, off, &bytes).ok_or("backing write")?;
        C_BYTES_BACK.fetch_add(n, Relaxed);
        off += n;
    }
    Ok(())
}

// ---- the tick: edges and dead backings ----

fn tick() {
    static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n_tick = TICKS.fetch_add(1, Relaxed);
    let all: Vec<Arc<Shadow>> = REG.lock().by_id.values().cloned().collect();
    for sh in all {
        if sh.keep.iter().any(|k| k.strong_count() == 0) {
            demote(&sh, Cause::Remap, true);
            continue;
        }
        let Some(gate) = sh.gate.try_lock() else { continue };
        if *gate != State::Live {
            continue;
        }
        let changed = edges_differ(&sh);
        if !changed && sh.plan.is_small() && n_tick % super::small_refresh_ticks() == 0 {
            refresh_small(&sh);
        }
        drop(gate);
        C_EDGE_CHECKS.fetch_add(1, Relaxed);
        if changed {
            demote(&sh, Cause::EdgeWrite, true);
        }
    }
    for (start, len) in ripe() {
        match create(start, len) {
            Ok(()) => {}
            Err(why) => {
                static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 24 {
                    tracing::info!(start = format_args!("{start:#x}"), len, ?why, "VICTORY_VRAM_SHADOW: no shadow for this range");
                }
            }
        }
    }
}

/// Whether the CPU wrote a byte of an edge since creation (or since the loader last did).
fn edges_differ(sh: &Shadow) -> bool {
    sh.edges.lock().iter().any(|(off, base)| match read_host(&sh.segs, *off, base.len() as u64) {
        Some(now) => edges_changed(base, &now),
        None => true,
    })
}

pub(super) fn start_worker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        register_counters();
        let _ = std::thread::Builder::new().name("vram-shadow".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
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
    let changed = edges_differ(sh);
    if changed {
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

/// The shadow's bytes into the host copy, which becomes the new baseline (the gate is held, the CPU has not
/// stored into the range since the last compare). A CPU read of the range sees these bytes: stale by at most
/// `VICTORY_VRAM_SHADOW_SMALL_REFRESH` ticks, never poison. The GPU may be writing the shadow meanwhile: the
/// copy is then a mix of two dispatches, which a CPU read of GPU scratch cannot tell from a race of its own.
fn refresh_small(sh: &Shadow) {
    let mut bytes = vec![0u8; sh.plan.len() as usize];
    if sh.buf.read(0, &mut bytes).is_err() || write_host(&sh.segs, 0, &bytes).is_none() {
        return;
    }
    C_SMALL_REFRESHES.fetch_add(1, Relaxed);
    *sh.edges.lock() = vec![(0, bytes)];
}

/// A small shadow starting at `start` went home because a view straddled it: the second time, the range is
/// banned (a 64 KiB view over a constants page would otherwise recreate it, with a GPU idle wait, forever).
fn straddled_twice(start: u64) -> bool {
    static SEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, u32>>> = std::sync::LazyLock::new(Default::default);
    let mut m = SEEN.lock();
    let n = m.entry(start).or_insert(0);
    *n += 1;
    *n >= 2
}
