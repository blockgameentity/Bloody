//! Where one submission's `execute` time goes (`exec_phase.*` in `counters-*.json`).
//!
//! `perf frame` has one `execute` stage: bank wait + recording + the flushes before the submit + `vkQueueSubmit`.
//! In w132 side 3 and w134 side 2 it read 262 / 462 ms/frame on the submit thread while its p50 (98 us) and p99
//! (7-8 ms) matched a plain run: a handful of submissions took 0.1-4.7 s (15 of them = 10.1 of the 17.8 s), and
//! nothing said which step stood still. Each phase here has a count, a sum and a maximum, and a step that takes
//! more than [`SLOW_MS`] says so once in the log (first 16), with the phase and the submission's value.
//!
//! w148-ab: whole-run `pre_submit` max 1.25 s (0-plain) / 145 ms (2-plain) while `record` and `submit` stayed under 47 ms, 26
//! submissions in 40 s stood 10-538 ms in `execute` and the GPU idled 5.5 ms/frame behind them, but `pre_submit` has three
//! steps (seam flush, urgent heap restamp, sparse flush) and nothing said which. [`Laps::sub`] times each of them
//! (`exec_phase.pre_seam|pre_urgent|pre_sparse`; `pre_submit` stays the sum) and [`watch`] registers the step with the
//! stall watch (`list::stamp_stall`), which names the thread's wait channel and the cgroup's headroom while it is stuck.
//!
//! `VICTORY_EXEC_PHASE=0` turns the timers off (four `Instant::now()` per submission otherwise; the sub-steps add three).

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
    /// Of `PreSubmit`: the seam write-through flush.
    Seam,
    /// Of `PreSubmit`: the urgent heap restamp.
    Urgent,
    /// Of `PreSubmit`: the sparse window's flush.
    Sparse,
}

const N: usize = 7;
const NAMES: [&str; N] = ["bank_wait", "record", "pre_submit", "submit", "pre_seam", "pre_urgent", "pre_sparse"];

static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static SUM_US: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static MAX_US: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static SLOW: AtomicU64 = AtomicU64::new(0);

#[inline]
fn on() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_on(&ON),
    }
}

#[cold]
fn init_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = std::env::var("VICTORY_EXEC_PHASE").map_or(true, |v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Laps of one `execute`.
pub(crate) struct Laps {
    last: Option<Instant>,
    /// Start of the current sub-step ([`Laps::sub`]); reset by every [`Laps::lap`].
    sub: Option<Instant>,
    value: u64,
}

impl Laps {
    pub(crate) fn start(value: u64) -> Laps {
        static REGISTERED: std::sync::Once = std::sync::Once::new();
        let on = on();
        if on {
            REGISTERED.call_once(|| crate::counters::register_provider(counts));
        }
        let now = on.then(Instant::now);
        Laps { last: now, sub: now, value }
    }

    /// The time since the previous sub-step (or lap) belongs to `phase`, a part of the lap that follows; the lap's own
    /// clock is not touched.
    pub(crate) fn sub(&mut self, phase: Phase) {
        let Some(from) = self.sub else { return };
        let now = Instant::now();
        self.sub = Some(now);
        note(phase, now.duration_since(from).as_micros() as u64, self.value);
    }

    /// The time since the previous lap (or the start) belongs to `phase`.
    pub(crate) fn lap(&mut self, phase: Phase) {
        let Some(last) = self.last else { return };
        let now = Instant::now();
        let us = now.duration_since(last).as_micros() as u64;
        self.last = Some(now);
        self.sub = Some(now);
        note(phase, us, self.value);
    }
}

/// Registers the running step of this thread with the stall watch until the guard drops (`value` names the submission).
#[inline]
pub(crate) fn watch(step: crate::list::stamp_stall::Kind, value: u64) -> crate::list::stamp_stall::Guard {
    crate::list::stamp_stall::enter(step, value)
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
    out.extend(victory_vulkan::command::inplace::counts().map(|(k, v)| (k.to_owned(), v)));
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
        let now = Some(Instant::now());
        let mut laps = Laps { last: now, sub: now, value: 1 };
        std::thread::sleep(std::time::Duration::from_millis(3));
        laps.lap(Phase::Record);
        assert_eq!(COUNT[Phase::Record as usize].load(Relaxed), before + 1);
        assert!(MAX_US[Phase::Record as usize].load(Relaxed) >= 3000);
        let mut off = Laps { last: None, sub: None, value: 2 };
        off.lap(Phase::Record);
        off.sub(Phase::Seam);
        assert_eq!(COUNT[Phase::Record as usize].load(Relaxed), before + 1);
        let mut out = Vec::new();
        counts(&mut out);
        assert!(out.iter().any(|(k, _)| k == "exec_phase.submit.max_us"));
        assert!(out.iter().any(|(k, _)| k == "exec_phase.pre_urgent.sum_us"));
    }

    #[test]
    fn sub_steps_are_parts_of_the_lap_that_follows_them() {
        let now = Some(Instant::now());
        let mut laps = Laps { last: now, sub: now, value: 3 };
        let (c0, c1, pre) = (COUNT[Phase::Urgent as usize].load(Relaxed), COUNT[Phase::Sparse as usize].load(Relaxed), COUNT[Phase::PreSubmit as usize].load(Relaxed));
        let (s0, p0) = (SUM_US[Phase::Urgent as usize].load(Relaxed), SUM_US[Phase::PreSubmit as usize].load(Relaxed));
        let x0 = SUM_US[Phase::Sparse as usize].load(Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(4));
        laps.sub(Phase::Urgent);
        std::thread::sleep(std::time::Duration::from_millis(4));
        laps.sub(Phase::Sparse);
        laps.lap(Phase::PreSubmit);
        assert_eq!(COUNT[Phase::Urgent as usize].load(Relaxed), c0 + 1);
        assert_eq!(COUNT[Phase::Sparse as usize].load(Relaxed), c1 + 1);
        assert_eq!(COUNT[Phase::PreSubmit as usize].load(Relaxed), pre + 1);
        // The lap saw both sleeps: the sub-steps did not eat the lap's clock.
        assert!(SUM_US[Phase::PreSubmit as usize].load(Relaxed) - p0 >= 8000);
        // Each sub-step saw only its own sleep: together they fit in the lap (a sub-step that kept the earlier one's
        // clock would count it twice). No upper bound in time: a loaded machine oversleeps by any amount.
        let urgent = SUM_US[Phase::Urgent as usize].load(Relaxed) - s0;
        let sparse = SUM_US[Phase::Sparse as usize].load(Relaxed) - x0;
        let lap = SUM_US[Phase::PreSubmit as usize].load(Relaxed) - p0;
        assert!(urgent >= 4000 && sparse >= 4000 && urgent + sparse <= lap, "{urgent} + {sparse} of {lap}");
    }
}
