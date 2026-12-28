//! A cold 256 MiB chunk is imported beside the texture that needs it, not under it (`VICTORY_TEX_PREP_SMOOTH=1`,
//! off, runtime, no warm).
//!
//! The first texture of a chunk paid for the whole of it: `fallocate`, populate and pin of 256 MiB, 200 to 450 ms in
//! r200-base, with the texture claimed and every thread that wanted it waiting. A chunk nobody has imported can hold
//! no write of the GPU through a host import, so what the CPU reads there is what the GPU would: the texture is
//! detiled on the CPU this once ([`defer`]) while the thread `phys-ahead` makes the chunk. A `tex-prep` worker, whose
//! time nobody waits for, makes the chunk itself before it claims the texture ([`warm`]).
//!
//! A chunk whose import failed is not asked for again: its textures go the old way. So do chunks under
//! [`SMALL`], memory the CPU cannot read, memory a VRAM tile owns, and everything past the cap of pinned bytes.
//!
//! Counters `phys.ahead.*`: `deferred` textures detiled on the CPU for it, `made` and `failed` chunks of the thread,
//! `make_max_us`, `warmed` chunks a `tex-prep` worker made, `warm_us`.

use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::{LazyLock, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;

use super::{CHUNK, CHUNKS, LOOKUP, Mode, PINNED, PhysRun, Plan, Slot, cap, limits, mode};
use crate::pipeline::hook_switch::TEX_PREP_SMOOTH;

/// A chunk below this is imported at once: a few milliseconds.
const SMALL: u64 = 16 << 20;
const STEP: u64 = 64 << 10;

static DEFERRED: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static MAKE_MAX_US: AtomicU64 = AtomicU64::new(0);
static WARMED: AtomicU64 = AtomicU64::new(0);
static WARM_US: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("deferred", &DEFERRED),
        ("made", &MADE),
        ("failed", &FAILED),
        ("make_max_us", &MAKE_MAX_US),
        ("warmed", &WARMED),
        ("warm_us", &WARM_US),
    ] {
        out.push((format!("phys.ahead.{name}"), v.load(Relaxed)));
    }
}

/// Jobs wanted once: a key is waiting, being made, or failed for good; a key that was made is forgotten.
struct Once<K, J> {
    state: Mutex<State<K, J>>,
    wake: Condvar,
}

struct State<K, J> {
    jobs: VecDeque<(K, J)>,
    /// `true` = failed.
    known: FxHashMap<K, bool>,
}

impl<K: Copy + Eq + Hash, J> Once<K, J> {
    fn new() -> Self {
        Once { state: Mutex::new(State { jobs: VecDeque::new(), known: FxHashMap::default() }), wake: Condvar::new() }
    }

    /// Whether somebody makes `key`; queues it when nobody was asked yet. `false`: it failed.
    fn ask(&self, key: K, job: impl FnOnce() -> J) -> bool {
        let mut state = self.state.lock();
        if let Some(&failed) = state.known.get(&key) {
            return !failed;
        }
        state.known.insert(key, false);
        state.jobs.push_back((key, job()));
        drop(state);
        self.wake.notify_one();
        true
    }

    fn take(&self) -> (K, J) {
        let mut state = self.state.lock();
        loop {
            if let Some(job) = state.jobs.pop_front() {
                return job;
            }
            self.wake.wait(&mut state);
        }
    }

    fn done(&self, key: K, made: bool) {
        let mut state = self.state.lock();
        if made {
            state.known.remove(&key);
        } else {
            state.known.insert(key, true);
        }
    }
}

type Jobs = Once<(u64, u64), (PhysRun, Plan)>;

/// The queue; its thread starts with it. `None`: no thread, so nothing may be deferred.
fn jobs() -> Option<&'static Jobs> {
    static JOBS: LazyLock<Jobs> = LazyLock::new(Once::new);
    static RUNS: OnceLock<bool> = OnceLock::new();
    let runs = *RUNS.get_or_init(|| {
        std::thread::Builder::new().name("phys-ahead".into()).spawn(|| {
            victory_core::topology::pin_background_worker();
            loop {
                let (key, (run, plan)) = JOBS.take();
                let began = Instant::now();
                let made = super::make(&run, &plan).is_some();
                MAKE_MAX_US.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
                if made { &MADE } else { &FAILED }.fetch_add(1, Relaxed);
                JOBS.done(key, made);
            }
        }).is_ok()
    });
    runs.then_some(&*JOBS)
}

/// What serves `address`: the end of its window, and the chunk when it is cold.
fn window(address: u64) -> Option<(u64, Option<(PhysRun, Plan)>)> {
    let run = LOOKUP.get()?(address)?;
    let limits = limits(crate::record::shared()?.device())?;
    let plan = super::plan(&run, address, CHUNK, limits.alignment, limits.max_size)?;
    let plan = super::clip::clip(&plan, &run, address, limits.alignment)?;
    let known = CHUNKS.read().as_ref().is_some_and(|m| match m.get(&(run.backing, plan.chunk)) {
        Some(Slot::Ready(c)) => c.keep.strong_count() > 0,
        Some(Slot::Bad) => true,
        None => false,
    });
    let cold = !known && plan.len >= SMALL && plan.va_lo >= plan.into && PINNED.load(Relaxed) + plan.len <= cap();
    Some((plan.va_hi, cold.then_some((run, plan))))
}

/// The host chunks are the plain ones: no pool chunk, no trimmed part.
fn applies() -> bool {
    mode() == Mode::On && !super::trim::enabled() && (super::vram_tiles::enabled() || super::vram::config().is_err())
}

/// Calls `f` with each cold chunk under `[addr, addr + len)`, once each, until it answers `false`.
fn each_cold(
    addr: u64,
    len: u64,
    window: impl Fn(u64) -> Option<(u64, Option<(PhysRun, Plan)>)>,
    mut f: impl FnMut(PhysRun, Plan) -> bool,
) {
    let Some(end) = addr.checked_add(len) else { return };
    let mut at = addr;
    let mut seen = smallvec::SmallVec::<[(u64, u64); 4]>::new();
    while at < end {
        let next = (at & !(STEP - 1)) + STEP;
        match window(at) {
            Some((hi, cold)) => {
                if let Some((run, plan)) = cold
                    && !seen.contains(&(run.backing, plan.chunk))
                {
                    seen.push((run.backing, plan.chunk));
                    if !f(run, plan) {
                        return;
                    }
                }
                at = hi.max(at + 1);
            }
            None => at = next,
        }
    }
}

/// Whether the texture at `[addr, addr + len)` should be detiled on the CPU because a chunk under it is only now
/// being imported.
pub(crate) fn defer(addr: u64, len: u64) -> bool {
    if !TEX_PREP_SMOOTH.on() || !applies() {
        return false;
    }
    let mut waits = false;
    let mut refused = false;
    each_cold(addr, len, window, |run, plan| {
        // The CPU has to be able to read all of it, from memory no VRAM tile stands in for.
        if !waits
            && (super::vram_tiles::owns(addr, len) || crate::resource::readable_end(addr).is_none_or(|end| end < addr + len))
        {
            refused = true;
            return false;
        }
        let Some(jobs) = jobs() else {
            refused = true;
            return false;
        };
        waits = true;
        let asked = jobs.ask((run.backing, plan.chunk), || (run, plan));
        refused |= !asked;
        asked
    });
    let deferred = waits && !refused;
    if deferred {
        DEFERRED.fetch_add(1, Relaxed);
    }
    deferred
}

/// Imports the cold chunks under `[addr, addr + len)` on this thread. `busy` is called before the first.
pub(crate) fn warm(addr: u64, len: u64, mut busy: impl FnMut()) {
    if !applies() {
        return;
    }
    let mut first = true;
    each_cold(addr, len, window, |run, plan| {
        if std::mem::take(&mut first) {
            busy();
        }
        let began = Instant::now();
        if super::make(&run, &plan).is_some() {
            WARMED.fetch_add(1, Relaxed);
        }
        WARM_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        true
    });
}

#[cfg(test)]
#[path = "ahead_tests.rs"]
mod tests;
