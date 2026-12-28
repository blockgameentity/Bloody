//! The detile pipelines are made on a thread of their own (`VICTORY_TEX_PREP_SMOOTH=1`, off, runtime, no warm).
//!
//! They were compiled at the first texture under the runner's lock: every other thread with a texture slept on it once
//! (`lock.detile_runner.max_us`, 178 ms in r200-base). Now nobody does: until they are made a texture is detiled on the
//! CPU, as one the card cannot detile is. Counter `phys.ahead.cpu_until_ready`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use crate::pipeline::hook_switch::TEX_PREP_SMOOTH;

const MAKING: u8 = 1;
const OVER: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(0);
static MEANWHILE: AtomicU64 = AtomicU64::new(0);

/// Whether a texture may take the GPU path without waiting for a compiler.
pub(super) fn ready() -> bool {
    if !TEX_PREP_SMOOTH.on() || STATE.load(Acquire) == OVER || start_with(&STATE, spawn) {
        return true;
    }
    if MEANWHILE.fetch_add(1, Relaxed) == 0 {
        crate::counters::register_provider(|out| {
            out.push(("phys.ahead.cpu_until_ready".to_owned(), MEANWHILE.load(Relaxed)));
        });
    }
    false
}

/// Starts making them, before the first texture asks.
pub(crate) fn start() {
    if TEX_PREP_SMOOTH.on() && super::enabled() {
        start_with(&STATE, spawn);
    }
}

/// Runs `spawn` for the first caller; whether they are over (made, or not to be had: then the old way).
fn start_with(state: &'static AtomicU8, spawn: impl FnOnce(Over) -> bool) -> bool {
    if state.compare_exchange(0, MAKING, AcqRel, Acquire).is_ok() {
        // Not started: its `Over` was dropped with the closure.
        spawn(Over(state));
    }
    state.load(Acquire) == OVER
}

/// Says so when dropped, whatever happened to the thread.
struct Over(&'static AtomicU8);

impl Drop for Over {
    fn drop(&mut self) {
        self.0.store(OVER, Release);
    }
}

fn spawn(over: Over) -> bool {
    std::thread::Builder::new()
        .name("detile-warm".into())
        .spawn(move || {
            let _over = over;
            let Some(shared) = crate::record::shared() else { return };
            if let Err(why) = victory_vulkan::detile::warm_runner(shared.device(), super::shaders()) {
                tracing::warn!(%why, "the detile pipelines could not be made ahead");
            }
        })
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn nobody_waits_for_the_compiler_and_it_runs_once() {
        static S: AtomicU8 = AtomicU8::new(0);
        static RUNS: AtomicU64 = AtomicU64::new(0);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let began = Instant::now();
        assert!(!start_with(&S, |over| {
            RUNS.fetch_add(1, Relaxed);
            std::thread::spawn(move || {
                let _over = over;
                wait.recv().unwrap();
            });
            true
        }));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| (0..1000).for_each(|_| assert!(!start_with(&S, |_| unreachable!("a second thread")))));
            }
        });
        // The compiler is still at work: it only ends below.
        assert!(began.elapsed() < Duration::from_secs(20));
        go.send(()).unwrap();
        while !start_with(&S, |_| unreachable!()) {
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(RUNS.load(Relaxed), 1);
    }

    #[test]
    fn a_thread_that_does_not_start_or_panics_leaves_the_old_way() {
        static A: AtomicU8 = AtomicU8::new(0);
        assert!(start_with(&A, |_| false));
        static B: AtomicU8 = AtomicU8::new(0);
        start_with(&B, |over| {
            let t = std::thread::spawn(move || {
                let _over = over;
                panic!("on purpose");
            });
            t.join().is_err()
        });
        assert_eq!(B.load(Acquire), OVER);
    }
}
