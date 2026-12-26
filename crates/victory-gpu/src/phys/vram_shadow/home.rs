//! Bringing a shadow home (or abandoning its creation) without parking a title thread behind the GPU.
//!
//! **w131 side 3 (`VICTORY_VRAM_SHADOW=1`), the stall this file answers.** The title's job thread `guest-26`
//! wrote into `0xf5200000` (the 174 MiB span of its GPU command chunks and root tables) 0.1 s after the
//! shadow over it had its pages trapped. The shadow was still `Creating`: its creator held the gate through the
//! GPU-idle wait and the 174 MiB upload, the fault service thread waited on that gate, and when it got it the
//! shadow was `Live` and the answer was a *full* readback of 174 MiB nobody had changed. That readback sat in
//! `Phase::Readback` for 29 s on `devmem-svc-2` (the log names no call: the phase covered the whole copy), the
//! resource-heap publisher queued behind the gate, the title's hang watchdog fired at 30 s.
//!
//! What changed:
//! 1. **A touch while `Creating` aborts the creation** ([`Life::abort_creating`]): no gate wait, no readback
//!    (nothing was moved out of the host bytes, the window is not published yet). The creator sees the abort at
//!    its next step and cleans up; the range is banned.
//! 2. **A readback runs on its own thread and is waited for at most `VICTORY_VRAM_SHADOW_HOME_MS`** (default 4000,
//!    [`bounded`]). Past it the readback is *abandoned*: it writes nothing more, the pages are opened with the
//!    bytes the host has (the GPU's results since the creation are lost, counted `vram_shadow.abandoned`), the
//!    range is banned, the title thread goes on. Losing GPU scratch is not a fault; a 30 s park is the end of the run.
//! 3. Every step of a readback is a named phase (`ReadbackCopy`: the Vulkan copy; `ReadbackWrite`: the host
//!    write), so a stuck piece names its call in the next log.
//!
//! [`Life`] is a lock-free mirror of the gate's state: a fault never needs the gate to learn that a shadow
//! is still being made.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, SeqCst}};
use std::sync::{Arc, Mutex as StdMutex, mpsc};
use std::time::Duration;

use super::coherence::{Cause, State, demotion};
use super::life::{PIECE, Shadow, forget, lock_gate, read_host, retract_limit, write_host};
use super::watch::{self, MarkRef, Phase};
use super::{C_ABANDONED, C_ABORTED, C_BYTES_BACK, C_DEMOTED, C_LOST, PUBLISHED, REG, gpu_wait, recent};
use crate::phys::vram_host::unprotect;

const CREATING: u8 = 0;
const LIVE: u8 = 1;
const DEMOTING: u8 = 2;
const GONE: u8 = 3;
const ABORTED: u8 = 4;

/// The shadow's state without the gate (the gate is held while bytes move: a fault must not wait for it to
/// learn that the shadow is still being made).
pub(super) struct Life(AtomicU8);

impl Life {
    pub(super) const fn new() -> Life {
        Life(AtomicU8::new(CREATING))
    }

    fn swap_if(&self, from: u8, to: u8) -> bool {
        self.0.compare_exchange(from, to, SeqCst, SeqCst).is_ok()
    }

    /// The creation finished its copy: the shadow is the truth from here. `false`: a touch aborted it first.
    pub(super) fn go_live(&self) -> bool {
        self.swap_if(CREATING, LIVE)
    }

    /// A CPU touch (or a view that straddles) overtakes a creation. `true`: this caller won and must clean up
    /// the pages; `false`: not creating (or already aborted).
    pub(super) fn abort_creating(&self) -> bool {
        self.swap_if(CREATING, ABORTED)
    }

    /// A demotion starts (the gate is held).
    pub(super) fn begin_demote(&self) -> bool {
        self.swap_if(LIVE, DEMOTING)
    }

    pub(super) fn gone(&self) {
        self.0.store(GONE, SeqCst);
    }

    pub(super) fn is_live(&self) -> bool {
        self.0.load(Acquire) == LIVE
    }

    pub(super) fn is_aborted(&self) -> bool {
        self.0.load(Acquire) == ABORTED
    }
}

// ---- progress of one readback ----

/// What one readback is doing, for the abandon decision and the log.
#[derive(Default)]
pub(super) struct Home {
    /// Set by the waiter when it gives up: no further byte is written into the backing.
    pub(super) abandon: AtomicBool,
    pub(super) piece: AtomicU64,
    pub(super) pieces: AtomicU64,
    /// 0 idle, 1 the Vulkan copy, 2 the host write.
    pub(super) step: AtomicU8,
}

impl Home {
    fn step_name(&self) -> &'static str {
        match self.step.load(Relaxed) {
            1 => "vulkan copy",
            2 => "host write",
            _ => "between pieces",
        }
    }
}

/// How long a fault answer or a demotion waits for a readback (`VICTORY_VRAM_SHADOW_HOME_MS`, default 4000;
/// `0` = no limit, the old behaviour). The title's hang watchdog is 30 s.
pub(super) fn home_limit() -> Option<Duration> {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_HOME_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4000));
    (ms != 0).then(|| Duration::from_millis(ms))
}

// ---- a bounded wait for a closure on its own thread ----

/// How a [`bounded`] run ended.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Bounded<T> {
    Done(T),
    /// Still running at the limit: the thread goes on, its result is dropped.
    TimedOut,
}

/// Runs `f` on a thread of its own and waits for it at most `limit` (`None`: for good, on this thread).
/// A thread that cannot be made runs `f` here.
pub(super) fn bounded<T: Send + 'static, F: FnOnce() -> T + Send + 'static>(name: &str, limit: Option<Duration>, f: F) -> Bounded<T> {
    let Some(limit) = limit else { return Bounded::Done(f()) };
    let slot = Arc::new(StdMutex::new(Some(f)));
    let (tx, rx) = mpsc::channel();
    let inner = slot.clone();
    let spawned = std::thread::Builder::new().name(name.to_owned()).spawn(move || {
        let job = inner.lock().ok().and_then(|mut g| g.take());
        if let Some(job) = job {
            let _ = tx.send(job());
        }
    });
    if spawned.is_err() {
        // No thread: run it here (the job is still in the slot).
        return match slot.lock().ok().and_then(|mut g| g.take()) {
            Some(job) => Bounded::Done(job()),
            None => Bounded::TimedOut,
        };
    }
    match rx.recv_timeout(limit) {
        Ok(v) => Bounded::Done(v),
        Err(_) => Bounded::TimedOut,
    }
}

// ---- the pieces of a readback ----

/// The pieces a readback of `total` bytes copies, `(offset, bytes)`: at most `piece` long and ending at every
/// edge boundary (`(offset, len)` of each edge), so an edge is merged whole.
pub(super) fn pieces(total: u64, edges: &[(u64, u64)], piece: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut off = 0;
    while off < total {
        let cut = edges.iter().flat_map(|&(o, n)| [o, o + n]).filter(|&c| c > off && c <= total).min().unwrap_or(total);
        let n = piece.max(1).min(cut - off);
        out.push((off, n));
        off += n;
    }
    out
}

/// Copies `list` (see [`pieces`]) one piece at a time: `read(off, n)` gets a piece out of the shadow, `write(off, bytes)`
/// puts it into the backing. `home.abandon` is looked at before every piece and between its read and its write, so an
/// abandoned readback writes at most the piece already in flight. `step(phase)` names each stage for the watcher.
pub(super) fn copy_pieces(
    list: &[(u64, u64)],
    home: &Home,
    step: &dyn Fn(Phase),
    mut read: impl FnMut(u64, u64) -> Result<Vec<u8>, String>,
    mut write: impl FnMut(u64, Vec<u8>) -> Result<(), String>,
) -> Result<(), String> {
    home.pieces.store(list.len() as u64, Relaxed);
    for (i, &(off, n)) in list.iter().enumerate() {
        home.piece.store(i as u64, Relaxed);
        if home.abandon.load(Acquire) {
            return Err("abandoned".into());
        }
        home.step.store(1, Relaxed);
        step(Phase::ReadbackCopy);
        let bytes = read(off, n)?;
        if home.abandon.load(Acquire) {
            return Err("abandoned".into());
        }
        home.step.store(2, Relaxed);
        step(Phase::ReadbackWrite);
        write(off, bytes)?;
    }
    home.step.store(0, Relaxed);
    Ok(())
}

/// The shadow's bytes into the backing; edge bytes the CPU changed since creation keep the CPU's value.
fn read_back(sh: &Shadow, keep_cpu_edges: bool, home: &Home, mark: MarkRef) -> Result<(), String> {
    let edges = sh.edges.lock().clone();
    let cuts: Vec<(u64, u64)> = edges.iter().map(|(o, b)| (*o, b.len() as u64)).collect();
    let list = pieces(sh.plan.len(), &cuts, PIECE);
    copy_pieces(
        &list,
        home,
        &|p| mark.phase(p),
        |off, n| {
            let mut bytes = vec![0u8; n as usize];
            sh.buf.read(off, &mut bytes)?;
            Ok(bytes)
        },
        |off, mut bytes| {
            let n = bytes.len() as u64;
            if let Some((o, base)) = edges.iter().find(|(o, b)| *o == off && b.len() as u64 == n) {
                let now = read_host(&sh.segs, *o, n).ok_or("host edge")?;
                bytes = super::coherence::readback_bytes(&bytes, keep_cpu_edges, &[(0, base.as_slice(), now.as_slice())]);
            }
            write_host(&sh.segs, off, &bytes).ok_or("backing write")?;
            C_BYTES_BACK.fetch_add(n, Relaxed);
            Ok(())
        },
    )
}

/// [`read_back`] on its own thread, waited for at most [`home_limit`]. Answers `(result, abandoned)`.
fn read_back_bounded(sh: &Arc<Shadow>, keep_cpu_edges: bool, mark: MarkRef) -> (Result<(), String>, bool) {
    let home = Arc::new(Home::default());
    let (s, h) = (sh.clone(), home.clone());
    match bounded("vram-shadow-home", home_limit(), move || read_back(&s, keep_cpu_edges, &h, mark)) {
        Bounded::Done(r) => (r, false),
        Bounded::TimedOut => {
            home.abandon.store(true, SeqCst);
            C_ABANDONED.fetch_add(1, Relaxed);
            let why = format!(
                "the readback was still running after {} ms (piece {} of {}, in the {})",
                home_limit().map_or(0, |d| d.as_millis()),
                home.piece.load(Relaxed) + 1,
                home.pieces.load(Relaxed),
                home.step_name()
            );
            (Err(why), true)
        }
    }
}

// ---- an aborted creation ----

/// A CPU touch (or a straddling view, a remap) overtook a creation: the pages open at once with the bytes the
/// host has (a creation only copies them out), the creator finds the abort at its next step. `first`: this call
/// won the abort (counts, bans the range when `ban`).
pub(super) fn abort_creation(sh: &Shadow, first: bool, ban: Option<super::bans::Kind>) {
    let plan = sh.plan;
    recent::note(plan.start, plan.end);
    let (lo, n) = plan.interior();
    if n > 0 {
        sh.hold.release(|| unprotect(&[(lo, n)]));
    }
    if first {
        C_ABORTED.fetch_add(1, Relaxed);
        if let Some(kind) = ban {
            REG.lock().banned.add(plan.start, plan.end, kind, super::bans::now_ms());
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::info!(start = format_args!("{:#x}", plan.start), len = plan.len(), ban = ban.is_some(), "VICTORY_VRAM_SHADOW: a touch overtook the creation; the pages are open, nothing to read back");
        }
    }
}

// ---- demotion ----

/// How long the ban of a range that went home for `cause` lasts (`bans.rs`): a store is the title using the memory.
fn ban_kind(cause: Cause) -> super::bans::Kind {
    match cause {
        Cause::Cpu { write: true, .. } => super::bans::Kind::Store,
        _ => super::bans::Kind::Soft,
    }
}

/// What a demotion starts with, decided without the gate.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Entry {
    /// The shadow is still being made (or was aborted): open the pages, no gate, no readback. `first`: this call won.
    Abort { first: bool },
    /// A live shadow: the gate, the retract, the bounded readback.
    Demote,
}

pub(super) fn entry(life: &Life) -> Entry {
    let won = life.abort_creating();
    if won || life.is_aborted() { Entry::Abort { first: won } } else { Entry::Demote }
}

/// Brings the shadow home. `may_wait`: the caller may block on the import table (not a faulting thread
/// that holds it, not a recorder that may).
pub(super) fn demote(sh: &Arc<Shadow>, cause: Cause, may_wait: bool) {
    let plan = sh.plan;
    let d = demotion(cause);
    // Still being made: nothing was moved out of the host bytes, nothing is published. Open the pages now and
    // let the creator clean up; never wait for its GPU idle and its copy.
    if let Entry::Abort { first } = entry(&sh.life) {
        abort_creation(sh, first, d.ban.then(|| ban_kind(cause)));
        return;
    }
    let mark = watch::enter("demote", Phase::GateWait, plan.start, plan.len());
    let Some(mut gate) = lock_gate(sh) else { return };
    if *gate != State::Live {
        return;
    }
    *gate = State::Demoting;
    sh.life.begin_demote();
    // New stamps resolve to the host again; recordings that already named the shadow keep its buffer
    // alive until the retirement margin.
    mark.phase(Phase::ImportsWait);
    if may_wait {
        // Bounded: a thread that holds the table may be parked on this very gate (or a writer queued here holds every
        // new reader back); past the limit the change is deferred to the table's next release, as a faulting thread's is.
        crate::resource::devmem_retract_for(plan.start, plan.len(), retract_limit());
    } else {
        crate::resource::devmem_retract(plan.start, plan.len(), false);
    }
    let mut abandoned = false;
    if d.readback {
        mark.phase(Phase::GpuWait);
        if !gpu_wait::idle_for_demotion() {
            tracing::error!(start = format_args!("{:#x}", plan.start), len = plan.len(), "VICTORY_VRAM_SHADOW: the GPU did not idle in time; the shadow is read back as it is");
        }
        mark.phase(Phase::Readback);
        let (result, gave_up) = read_back_bounded(sh, d.keep_cpu_edges, mark.handle());
        abandoned = gave_up;
        if let Err(why) = result {
            C_LOST.fetch_add(1, Relaxed);
            tracing::error!(why, start = format_args!("{:#x}", plan.start), len = plan.len(), "VICTORY_VRAM_SHADOW: a shadow could not be read back; its bytes are lost");
        }
    }
    mark.phase(Phase::Unprotect);
    let (lo, n) = plan.interior();
    // Before the pages open: a thread parked on one is answered after this and must be told to retry.
    recent::note(plan.start, plan.end);
    if n > 0 {
        sh.hold.release(|| unprotect(&[(lo, n)]));
    }
    mark.phase(Phase::Unlist);
    let hard = abandoned || (plan.is_small() && cause == Cause::Straddle && super::life::straddled_twice(plan.start));
    let ban = d.ban || hard;
    {
        let mut reg = REG.lock();
        if reg.by_id.remove(&sh.id).is_some() {
            reg.bytes -= plan.len();
            super::publish(PUBLISHED.load().without(sh.id));
        }
        if ban {
            let kind = if hard { super::bans::Kind::Hard } else { ban_kind(cause) };
            reg.banned.add(plan.start, plan.end, kind, super::bans::now_ms());
        }
    }
    *gate = State::Gone;
    sh.life.gone();
    drop(gate);
    super::cands::went_home(plan.start, plan.len(), cause);
    // The pages are open and the host bytes current: a window cut out of a big host import is put back, not pinned again.
    crate::resource::restore_window(plan.start, plan.len(), may_wait.then(retract_limit));
    let slot = match cause {
        Cause::Cpu { write: false, .. } => 0,
        Cause::Cpu { write: true, .. } => 1,
        Cause::EdgeWrite => 2,
        Cause::Straddle => 3,
        Cause::Remap => 4,
    };
    C_DEMOTED[slot].fetch_add(1, Relaxed);
    mark.phase(Phase::Retire);
    // Per cause: w137 side 2 spent the old shared cap of 32 on its first 8 + 4 + 20 demotions and lost the rest.
    if C_DEMOTED[slot].load(Relaxed) <= 24 {
        tracing::info!(start = format_args!("{:#x}", plan.start), len = plan.len(), ?cause, readback = d.readback, ban, abandoned, "VICTORY_VRAM_SHADOW: a shadow went home");
    }
    crate::remap::retire_unlisted(sh.buf.clone(), plan.len());
}

/// A creation that was aborted: the creator's own cleanup (pages open again, off the books).
pub(super) fn finish_aborted(sh: &Arc<Shadow>) {
    let (lo, n) = sh.plan.interior();
    if n > 0 {
        sh.hold.release(|| unprotect(&[(lo, n)]));
    }
    recent::note(sh.plan.start, sh.plan.end);
    forget(sh);
    sh.life.gone();
}

// ---- diagnostics ----

pub(super) fn log_fault(sh: &Shadow, addr: u64, f: victory_devmem::park::Fault, ours: bool) {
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

#[cfg(test)]
#[path = "tests_home.rs"]
mod tests;
