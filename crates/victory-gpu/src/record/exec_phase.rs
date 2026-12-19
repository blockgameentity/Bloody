//! Where one submission's `execute` time goes (`exec_phase.*` in `counters-*.json`).
//!
//! `perf frame` has one `execute` stage: bank wait + recording + the flushes before the submit + `vkQueueSubmit`.
//! In w132 side 3 and w134 side 2 it read 262 / 462 ms/frame on the submit thread while its p50 (98 us) and p99
//! (7-8 ms) matched a plain run: a handful of submissions took 0.1-4.7 s (15 of them = 10.1 of the 17.8 s), and
//! nothing said which step stood still. Each phase here has a count, a sum and a maximum, and a step that takes
//! more than [`SLOW_MS`] says so once in the log (first 16), with the phase and the submission's value.
//!
//! `VICTORY_EXEC_PHASE=0` turns the timers off (four `Instant::now()` per submission otherwise).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// A step longer than this is logged.
const SLOW_MS: u64 = 500;

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    /// Waiting for the bank's previous use to finish (`Recorder::wait(max_used)`).
    BankWait,
    /// Slots, layouts, recording the command buffers.
    Record,
    /// Seam flush, urgent heap stamps, the sparse window's flush (it takes the sparse queue lock).
    PreSubmit,
    /// `vkQueueSubmit` and the bookkeeping after it.
    Submit,
}

const NAMES: [&str; 4] = ["bank_wait", "record", "pre_submit", "submit"];

static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SUM_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MAX_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SLOW: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_EXEC_PHASE").map_or(true, |v| v != "0"))
}

/// Laps of one `execute`.
pub(crate) struct Laps {
    last: Option<Instant>,
    value: u64,
}

impl Laps {
    pub(crate) fn start(value: u64) -> Laps {
        static REGISTERED: std::sync::Once = std::sync::Once::new();
        let on = on();
        if on {
            REGISTERED.call_once(|| crate::counters::register_provider(counts));
        }
        Laps { last: on.then(Instant::now), value }
    }

    /// The time since the previous lap (or the start) belongs to `phase`.
    pub(crate) fn lap(&mut self, phase: Phase) {
        let Some(last) = self.last else { return };
        let now = Instant::now();
        let us = now.duration_since(last).as_micros() as u64;
        self.last = Some(now);
        note(phase, us, self.value);
    }
}

pub(crate) fn note(phase: Phase, us: u64, value: u64) {
    let i = phase as usize;
    COUNT[i].fetch_add(1, Relaxed);
    SUM_US[i].fetch_add(us, Relaxed);
    MAX_US[i].fetch_max(us, Relaxed);
    if us >= SLOW_MS * 1000 && SLOW.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(phase = NAMES[i], ms = us / 1000, value, "a submission's execute stood in one step (exec_phase)");
    }
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (i, name) in NAMES.iter().enumerate() {
        out.push((format!("exec_phase.{name}.count"), COUNT[i].load(Relaxed)));
        out.push((format!("exec_phase.{name}.sum_us"), SUM_US[i].load(Relaxed)));
        out.push((format!("exec_phase.{name}.max_us"), MAX_US[i].load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laps_charge_each_step_to_its_own_phase() {
        let before = COUNT[Phase::Record as usize].load(Relaxed);
        let mut laps = Laps { last: Some(Instant::now()), value: 1 };
        std::thread::sleep(std::time::Duration::from_millis(3));
        laps.lap(Phase::Record);
        assert_eq!(COUNT[Phase::Record as usize].load(Relaxed), before + 1);
        assert!(MAX_US[Phase::Record as usize].load(Relaxed) >= 3000);
        let mut off = Laps { last: None, value: 2 };
        off.lap(Phase::Record);
        assert_eq!(COUNT[Phase::Record as usize].load(Relaxed), before + 1);
        let mut out = Vec::new();
        counts(&mut out);
        assert!(out.iter().any(|(k, _)| k == "exec_phase.submit.max_us"));
    }
}
