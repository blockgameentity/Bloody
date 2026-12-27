//! The GPU wait of a shadow's creation and demotion, bounded.
//!
//! `Mover::wait_gpu` waits for every submission issued so far with no limit, on the vram-shadow worker (holding
//! the shadow's gate), on a fault service thread, on a recording thread (`check_view`) or on the title's own
//! thread (`on_remapped`). A submission that cannot finish (it waits on a sparse bind or another lane's
//! point that a thread parked behind this very gate has to make) then holds all of them for good: the title's
//! 30 s hang watchdog is the first thing to say so. Past the limit the wait gives up and the caller decides.
//!
//! **The gate during a creation's wait** (`VICTORY_VRAM_SHADOW_UNGATED_WAIT`, default on, `=0` = held, the old way). A creation waits for the
//! backlog (up to 2 s) and both lanes before it copies the range. It has moved no byte yet and its window is not published, so the gate
//! protects nothing then, but the title's loader threads queued on it (`life::backing_written`). [`idle_ungated`] opens it for the wait: a
//! loader finds `Creating` and goes on, and its bytes, in the backing before it asks, are in the copy that starts after the wait. A CPU touch or
//! a straddling view never needed the gate to abort a creation (`home::entry`). A *demotion* keeps the gate: whoever waits on it then
//! needs the bytes that are coming home, so opening it would only move the wait.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::MutexGuard;

use super::coherence::State;
use crate::record::QueueLane;

static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VRAM_SHADOW_GPU_WAIT_MS` (default 5000).
fn limit() -> Duration {
    static V: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_GPU_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(5000)))
}

/// Waits for the GPU to finish what was issued before now, at most [`limit`]. `true`: idle (or no device).
pub(super) fn idle() -> bool {
    idle_after(|| true)
}

/// [`idle`]; `seal` runs once the backlog is issued and before the lanes' values are read, and says whether to go on.
fn idle_after(seal: impl FnOnce() -> bool) -> bool {
    let mut lanes = crate::devmem::issued_after_backlog();
    if !seal() {
        return false;
    }
    // What was issued meanwhile counts too.
    for (l, now) in lanes.iter_mut().zip(crate::devmem::issued()) {
        *l = now.max(*l);
    }
    let Some(q) = crate::record::shared() else { return true };
    let limit = limit();
    let began = Instant::now();
    let graphics = q.wait_lane_value_for(QueueLane::Graphics, lanes[0], limit);
    let compute = q.wait_lane_value_for(QueueLane::Compute, lanes[1], limit.saturating_sub(began.elapsed()).max(Duration::from_millis(1)));
    let ok = graphics && compute;
    if !ok {
        TIMEOUTS.fetch_add(1, Relaxed);
    }
    ok
}

/// Waits until the backlog is issued and the GPU has finished it, `limit` at most; how long the GPU took.
pub(super) fn issued_done(limit: Duration) -> Duration {
    let lanes = crate::devmem::issued_after_backlog();
    let began = Instant::now();
    if let Some(q) = crate::record::shared() {
        q.wait_lane_value_for(QueueLane::Graphics, lanes[0], limit);
        q.wait_lane_value_for(QueueLane::Compute, lanes[1], limit.saturating_sub(began.elapsed()));
    }
    began.elapsed()
}

/// Waits by what waited: how often, how long in all, the longest (us). `[creation (worker), demotion (whoever needs the bytes)]`.
static SPENT: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

fn timed(who: usize, wait: impl FnOnce() -> bool) -> bool {
    let began = Instant::now();
    let ok = wait();
    let us = began.elapsed().as_micros() as u64;
    let [n, sum, max] = &SPENT[who];
    n.fetch_add(1, Relaxed);
    sum.fetch_add(us, Relaxed);
    max.fetch_max(us, Relaxed);
    ok
}

/// [`idle`] for a demotion (the gate stays held).
pub(super) fn idle_for_demotion() -> bool {
    timed(1, idle)
}

fn ungated() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_UNGATED_WAIT").map_or(true, |v| v.trim() != "0"))
}

/// [`idle`] for one move, with the gates of its members open meanwhile. `false`: not idle in time. The caller looks at each `Life` again after it.
pub(super) fn idle_ungated(gates: &mut [MutexGuard<'_, State>], seal: &mut dyn FnMut() -> bool) -> bool {
    timed(0, || wait_all_open(gates, ungated(), &mut || idle_after(&mut *seal)))
}

/// [`wait_open`] over several gates. Nobody else holds two of them, so the order they are taken in again does not matter.
fn wait_all_open(gates: &mut [MutexGuard<'_, State>], open: bool, wait: &mut dyn FnMut() -> bool) -> bool {
    match gates.split_first_mut() {
        Some((gate, rest)) => wait_open(gate, open, || wait_all_open(rest, open, wait)),
        None => wait(),
    }
}

/// `wait` with `gate` open (`open`) or held. The state is the creator's own: nobody else moves a shadow out of `Creating`.
fn wait_open(gate: &mut MutexGuard<'_, State>, open: bool, wait: impl FnOnce() -> bool) -> bool {
    let ok = if open { MutexGuard::unlocked(gate, wait) } else { wait() };
    debug_assert_eq!(**gate, State::Creating);
    ok
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.gpu_wait_timeouts".into(), TIMEOUTS.load(Relaxed)));
    for (who, cells) in ["create", "demote"].iter().zip(&SPENT) {
        for (n, v) in ["calls", "us", "max_us"].iter().zip(cells) {
            out.push((format!("vram_shadow.gpu_wait.{who}.{n}"), v.load(Relaxed)));
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use parking_lot::Mutex;

    /// `wait` with every gate open.
    pub(in super::super) fn with_open(gates: &mut [MutexGuard<'_, State>], wait: &mut dyn FnMut() -> bool) -> bool {
        wait_all_open(gates, true, wait)
    }

    /// What a loader thread that asks during the wait finds, and whether it had to wait for the creation.
    fn loader_during_wait(open: bool) -> Option<State> {
        let gate = Mutex::new(State::Creating);
        let mut held = gate.lock();
        let mut seen = None;
        assert!(wait_open(&mut held, open, || {
            std::thread::scope(|s| seen = s.spawn(|| gate.try_lock().map(|g| *g)).join().unwrap());
            true
        }));
        assert!(gate.try_lock().is_none(), "the creator holds the gate again after the wait");
        *held = State::Live;
        drop(held);
        assert_eq!(*gate.lock(), State::Live);
        seen
    }

    #[test]
    fn a_loader_passes_a_creation_that_waits_and_queues_without_the_switch() {
        assert_eq!(loader_during_wait(true), Some(State::Creating), "it sees the shadow is not live and goes on");
        assert_eq!(loader_during_wait(false), None, "the old way: parked for the whole GPU wait");
    }

    /// The loader's protocol (bytes first, then the gate) against the creator's (wait, gate, copy): whatever the interleaving, the bytes are in
    /// the copy, or the loader finds the shadow live and uploads them.
    #[test]
    fn a_loaders_bytes_are_never_lost_between_the_wait_and_the_copy() {
        for round in 0..70u64 {
            let (gate, host, shadow) = (Mutex::new(State::Creating), AtomicU64::new(0), AtomicU64::new(0));
            let started = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    let mut g = gate.lock();
                    started.wait();
                    wait_open(&mut g, true, || {
                        (0..round % 7).for_each(|_| std::thread::yield_now());
                        true
                    });
                    shadow.store(host.load(Relaxed), Relaxed);
                    *g = State::Live;
                });
                s.spawn(|| {
                    started.wait();
                    (0..round % 5).for_each(|_| std::thread::yield_now());
                    host.store(7, std::sync::atomic::Ordering::SeqCst);
                    if *gate.lock() == State::Live {
                        shadow.store(7, Relaxed);
                    }
                });
            });
            assert_eq!(shadow.load(Relaxed), 7, "round {round}");
        }
    }
}
