//! The second half of a creation: the GPU wait, the copy, and the moment the new address is known; for one range or for several at once.
//!
//! `life::prepare` has trapped the pages of each member. [`settle`] waits for the GPU **once**, copies every member and publishes them. The order is
//! what a single creation always had, step by step over all members:
//!
//! 1. the backlog is issued, the seal closes over every member, submissions already past it are waited for, then the GPU (`gpu_wait.rs`, `seal.rs`);
//! 2. every gate is taken, then every member is copied. A loader's bytes are in the backing before it asks for the gate: they are in the copy, or it waits and
//!    finds the member live. So no gate is given back between a member's copy and its state;
//! 3. the seal is committed once, for all: before it nothing is published and no host byte is changed, and all may still give up;
//! 4. edges and state of each; the gates open; the windows go in; the seal opens.
//!
//! With `VICTORY_SHADOW_COPY=1` the bytes of all members go in one submission (`together.rs`); without it, or where that has no staging buffer, one after another.
//!
//! A member that a CPU touch overtook, or whose copy failed, leaves alone; the others go on. So does one whose turn to be copied comes after `copy_most`: submissions
//! are held and the GPU has nothing to do while bytes are copied.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};
use victory_vulkan::device_heap::upload_spent;

use super::coherence::{State, poison_bytes, readback_bytes};
use super::device::with_bytes;
use super::home::finish_aborted;
use super::life::{PIECE, Shadow, Why, read_host, retract_limit, write_host};
use super::watch::{self, Phase};
use super::{C_BYTES_UP, C_CREATED, C_FAILED, C_SMALL_CREATED, REG, seal};

/// One range on its way.
pub(super) trait Member {
    fn gate(&self) -> &Mutex<State>;
    fn range(&self) -> (u64, u64);
    fn aborted(&self) -> bool;
    /// The bytes into the new place.
    fn fill(&self) -> Result<(), Why>;
    /// Before a gate is taken: what [`Member::fill_all`] needs for `bytes` in all.
    fn ready(_bytes: u64) {}
    /// The bytes of all into their new places at once; a member whose copy would begin after `most` is left for later, and nothing goes on once `stop`. `None`: each by itself.
    fn fill_all(_members: &[Self], _most: Duration, _stop: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Result<(), Why>>>
    where
        Self: Sized,
    {
        None
    }
    /// The new place is the truth from here; the gate is held.
    fn go_live(&self) -> Result<(), Why>;
    /// Back to where it was; the gate is held.
    fn give_up(&self, gate: &mut State, why: Why) -> Why;
    /// The new address is known from here; no gate is held.
    fn publish(&self);
    /// Whether it is still the truth; no gate is held.
    fn is_live(&self) -> bool;
    /// The new address is not to be used after all.
    fn retract(&self);
    /// After the seal opened.
    fn made(&self);
}

pub(super) struct Settled {
    /// Per member, in order.
    pub(super) results: Vec<Result<(), Why>>,
    /// The seal broke (or the GPU did not idle behind it): nothing moved.
    pub(super) broke: bool,
    /// A submission could wait no longer (and not: one ahead of the seal was not issued in time).
    pub(super) held_out: bool,
}

static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static COPY_US: AtomicU64 = AtomicU64::new(0);
static COPY_MAX_US: AtomicU64 = AtomicU64::new(0);

/// `(bytes, us)` of all copies so far.
pub(super) fn copied() -> (u64, u64) {
    (COPY_BYTES.load(Relaxed), COPY_US.load(Relaxed))
}

pub(super) fn counts() -> Vec<(&'static str, u64)> {
    let (bytes, us) = copied();
    let mut all = vec![("copy_bytes", bytes), ("copy_us", us), ("copy_max_us", COPY_MAX_US.load(Relaxed))];
    all.extend(super::together::counts());
    all
}

/// Moves the bytes of `members`, sealed (a submission is held `hold` at most) or not. `idle(gates, seal)`: `gpu_wait::idle_ungated`.
pub(super) fn settle<M: Member>(members: &[M], sealed: bool, hold: Duration, copy_most: Duration, idle: impl FnOnce(&mut [MutexGuard<'_, State>], &mut dyn FnMut() -> bool) -> bool) -> Settled {
    let ranges: Vec<(u64, u64)> = members.iter().map(Member::range).collect();
    let allowed = super::knobs::promote_v4::pace_batch(crate::frame::current(), &ranges);
    let mut results: Vec<Result<(), Why>> = members.iter().map(|_| Ok(())).collect();
    if let Some(flags) = allowed.as_deref() && flags.iter().all(|&ok| !ok) {
        super::knobs::promote_v4::note_paced_batch_skipped();
        for (i, m) in members.iter().enumerate() {
            let mut gate = m.gate().lock();
            results[i] = Err(m.give_up(&mut gate, Why::Later));
        }
        return Settled { results, broke: false, held_out: false };
    }
    let partial = allowed.as_deref().is_some_and(|flags| flags.iter().any(|&ok| !ok));
    let active_ranges: Vec<(u64, u64)> = match allowed.as_deref() {
        Some(flags) => ranges.iter().zip(flags).filter(|&(_, &ok)| ok).map(|(&r, _)| r).collect(),
        None => ranges.clone(),
    };
    let (first, all) = (active_ranges.first().map_or(0, |r| r.0), active_ranges.iter().map(|r| r.1 - r.0).sum());
    M::ready(all);
    let mark = watch::enter("create", Phase::GpuWait, first, all);
    let mut gates: Vec<MutexGuard<'_, State>> = Vec::with_capacity(active_ranges.len());
    let mut gate_of: Vec<Option<usize>> = vec![None; members.len()];
    for (i, m) in members.iter().enumerate() {
        let mut gate = m.gate().lock();
        if allowed.as_deref().is_some_and(|flags| !flags[i]) {
            results[i] = Err(m.give_up(&mut gate, Why::Later));
            continue;
        }
        gate_of[i] = Some(gates.len());
        gates.push(gate);
    }
    let mut closed = None;
    let ok = idle(&mut gates, &mut || {
        if !sealed {
            return true;
        }
        closed = Some(seal::close(&active_ranges, hold));
        seal::drained()
    });
    let mut broke = closed.is_some() && !ok;
    if !ok && !broke {
        // The GPU did not finish what was issued: its bytes are not the ranges' truth to copy. Give them back.
        tracing::warn!(start = format_args!("{first:#x}"), len = all, members = members.len(), "VICTORY_VRAM_SHADOW: the GPU did not idle in time; no shadow for this range");
    }
    mark.phase(Phase::Fill);
    let (copying, mut copied) = (Instant::now(), 0);
    let stop = || closed.as_ref().is_some_and(|s| !s.holds());
    let mut together = if ok && !broke && !partial { M::fill_all(members, copy_most, &stop).map(Vec::into_iter) } else { None };
    for (i, m) in members.iter().enumerate() {
        let Some(gi) = gate_of[i] else { continue };
        broke |= stop();
        let r = match () {
            () if broke => break,
            () if !ok => Err(Why::Device("the GPU did not idle in time".into())),
            () if let Some(all) = together.as_mut() => all.next().unwrap_or(Err(Why::Aborted)),
            () if m.aborted() => Err(Why::Aborted),
            () if copied > 0 && copying.elapsed() > copy_most => Err(Why::Later),
            () => m.fill(),
        };
        if r.is_ok() {
            copied += ranges[i].1 - ranges[i].0;
        }
        results[i] = r.map_err(|why| m.give_up(&mut gates[gi], why));
    }
    if copied > 0 {
        let us = copying.elapsed().as_micros() as u64;
        COPY_BYTES.fetch_add(copied, Relaxed);
        COPY_US.fetch_add(us, Relaxed);
        COPY_MAX_US.fetch_max(us, Relaxed);
    }
    broke = broke || closed.as_ref().is_some_and(|s| !s.commit());
    let held_out = broke && closed.as_ref().is_some_and(|s| !s.holds());
    for (i, m) in members.iter().enumerate() {
        if let Some(gi) = gate_of[i] && results[i].is_ok() {
            let r = if broke { Err(Why::Aborted) } else { m.go_live() };
            results[i] = match r {
                Ok(()) => {
                    *gates[gi] = State::Live;
                    Ok(())
                }
                Err(why) => Err(m.give_up(&mut gates[gi], why)),
            };
        }
    }
    drop(gates);
    // The windows go in without a gate held: the import table may be busy with a parked thread.
    mark.phase(Phase::ImportsWait);
    let mut published = vec![false; members.len()];
    for (i, (m, r)) in members.iter().zip(&results).enumerate() {
        if r.is_err() {
            continue;
        }
        // Gone before publishing (demoted right after `drop(gates)`): never insert a dead shadow's GPU VA into IMPORTS.
        if !m.is_live() {
            super::knobs::promote_v4::note_publish_skipped_dead();
            continue;
        }
        m.publish();
        // Gone meanwhile (a touch or a remap as soon as the gates opened: its demotion retracted before the window was in). The window must not outlive
        // the range, nor wait for the other members: a list recorded meanwhile would write a buffer nobody reads. A demotion from here on retracts it itself.
        if !m.is_live() {
            m.retract();
            continue;
        }
        published[i] = true;
    }
    drop(mark);
    drop(closed);
    for (m, &ok) in members.iter().zip(&published) {
        if ok && m.is_live() {
            m.made();
        }
    }
    Settled { results, broke, held_out }
}

impl Member for Arc<Shadow> {
    fn gate(&self) -> &Mutex<State> {
        &self.gate
    }

    fn range(&self) -> (u64, u64) {
        (self.plan.start, self.plan.end)
    }

    fn aborted(&self) -> bool {
        self.life.is_aborted()
    }

    fn fill(&self) -> Result<(), Why> {
        fill_copy(self)
    }

    fn ready(bytes: u64) {
        super::together::ready(bytes);
    }

    fn fill_all(members: &[Self], most: Duration, stop: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Result<(), Why>>> {
        super::together::fill_all(members, most, stop)
    }

    fn go_live(&self) -> Result<(), Why> {
        // The poison goes over the edges' host copy before the shadow is live and is taken back if a touch wins
        // the race for the state (the host bytes must be exactly the title's when a creation is overtaken).
        let edges = fill_edges(self).map_err(Why::Device)?;
        if !self.life.go_live() {
            restore_edges(self, &edges);
            return Err(Why::Aborted);
        }
        *self.edges.lock() = edges.iter().map(|e| (e.off, e.expect.clone())).collect();
        Ok(())
    }

    fn give_up(&self, gate: &mut State, why: Why) -> Why {
        bail(self, gate, why)
    }

    fn publish(&self) {
        crate::resource::devmem_publish(self.plan.start, self.plan.len(), self.buf.buffer, self.buf.first(), self.buf.lead);
    }

    fn is_live(&self) -> bool {
        self.life.is_live()
    }

    fn retract(&self) {
        crate::resource::devmem_retract_for(self.plan.start, self.plan.len(), retract_limit());
    }

    fn made(&self) {
        let (start, len) = (self.plan.start, self.plan.len());
        let n_created = C_CREATED.fetch_add(1, Relaxed) + 1;
        super::named::made(start, len);
        crate::phys::pool_promote::finish_priority(start, len, true);
        crate::phys::vram_tiles::written::ring::note_shadow(start, len);
        if self.plan.is_small() {
            C_SMALL_CREATED.fetch_add(1, Relaxed);
        }
        if n_created <= 32 {
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                lead = self.buf.lead,
                device = format_args!("{:#x}", self.buf.first()),
                segs = self.segs.len(),
                edges = ?self.plan.edges(),
                "VICTORY_VRAM_SHADOW: a GPU-written range is served from VRAM"
            );
        }
    }
}

/// How long the copy into VRAM may take (`VICTORY_VRAM_SHADOW_FILL_MS`, default 4000): the gate is held, and
/// a touch no longer waits for it, but a creation that cannot finish is not worth the GPU idle waits it costs.
pub(super) fn fill_limit() -> Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_FILL_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4000)))
}

/// The creation was overtaken (or failed) with the pages trapped: opens them, leaves the books, returns `why`.
pub(super) fn bail(sh: &Arc<Shadow>, gate: &mut State, why: Why) -> Why {
    *gate = State::Gone;
    finish_aborted(sh);
    if matches!(why, Why::Slow | Why::Device(_)) {
        C_FAILED.fetch_add(1, Relaxed);
    }
    if matches!(why, Why::Slow) {
        // A copy that cannot finish in time will not next time either; a GPU that was busy may be idle then.
        REG.lock().banned.add(sh.plan.start, sh.plan.end, super::bans::Kind::Hard, super::bans::now_ms());
    }
    why
}

/// The range's bytes into VRAM, piece by piece; stops at a touch (`Aborted`) or past [`fill_limit`] (`Slow`).
fn fill_copy(sh: &Shadow) -> Result<(), Why> {
    let (began, before) = (Instant::now(), upload_spent());
    let r = fill_pieces(sh, began);
    let after = upload_spent();
    super::together::note_alone(began.elapsed().as_micros() as u64, after.0 - before.0, after.1 - before.1);
    r
}

fn fill_pieces(sh: &Shadow, began: Instant) -> Result<(), Why> {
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

#[cfg(test)]
#[path = "tests_making.rs"]
mod tests;
