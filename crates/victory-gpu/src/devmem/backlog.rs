//! The wait for the title-queue backlog that a fault answer, a retract or a shadow's GPU wait does
//! before it reads the issued timeline values (`devmem::issued_after_backlog`).
//!
//! A submission a title queue holds behind a `Wait` (or the release worker has not issued yet) is in no
//! lane's value, so the answer waits for the backlog to be *issued* first. That wait had one bound, 2 s,
//! and a cycle sat inside it: the held submission waits for a label a *later* submission of the title
//! writes, and the thread that makes that submission is the one parked in the very fault being answered.
//! w132 side 3 and w134 side 2 (both with VRAM tiles; plain runs have none of this) show it: a
//! `devmem-svc` answer running 1.5-2.8 s, `xqueue: a hold outlived its limit ... held_ms=2057`, then
//! every stage timer of every thread (`stamp`, `publish`, `execute`, `import`, `texture`) peaking at the
//! same 1-11 s while their p50 and p99 stayed those of a plain run.
//!
//! `VICTORY_DEVMEM_BACKLOG_STALL_MS` (default 250, `0` = the old plain 2 s bound): the wait ends early,
//! counted (`devmem.backlog.cut`), when a hold is open and the backlog's oldest epoch has not moved for
//! that long. A backlog that drains (its oldest epoch moves) is waited for up to the 2 s bound, as before.
//! What an early end gives up is only the readback seeing writes of a submission that has not run: slots
//! are still freed by `Host::reached`, which polls the same gate without any bound.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// The hard bound, as before.
pub(crate) const BOUND: Duration = Duration::from_secs(2);
/// The sleep between looks at the gate.
const STEP: Duration = Duration::from_micros(200);

/// One look at the backlog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Probe {
    /// Every backlog submission up to the gate has been issued.
    pub passed: bool,
    /// The oldest epoch not yet issued: moves up as the backlog drains.
    pub oldest: u64,
    /// A title queue is held now.
    pub holding: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Passed,
    /// A hold is open and the backlog stood still for the stall time.
    Stalled,
    /// The hard bound.
    Bound,
}

/// `VICTORY_DEVMEM_BACKLOG_STALL_MS` (default 250; `0`/`off` = none).
pub(crate) fn stall() -> Option<Duration> {
    static MS: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| stall_for(std::env::var("VICTORY_DEVMEM_BACKLOG_STALL_MS").ok().as_deref()))
}

fn stall_for(v: Option<&str>) -> Option<Duration> {
    match v.map(str::trim) {
        Some("0" | "off") => None,
        Some(s) => s.parse().ok().map(Duration::from_millis).or(Some(Duration::from_millis(250))),
        None => Some(Duration::from_millis(250)),
    }
}

/// Looks at the backlog until it has passed, stood still behind a hold for `stall`, or `bound` ran out.
/// `elapsed` is the time since the first look, `sleep` waits one step.
pub(crate) fn wait_with(
    mut probe: impl FnMut() -> Probe,
    mut elapsed: impl FnMut() -> Duration,
    mut sleep: impl FnMut(),
    bound: Duration,
    stall: Option<Duration>,
) -> Outcome {
    let mut seen = probe();
    if seen.passed {
        return Outcome::Passed;
    }
    let mut moved_at = elapsed();
    loop {
        let now = elapsed();
        if now >= bound {
            return Outcome::Bound;
        }
        sleep();
        let p = probe();
        if p.passed {
            return Outcome::Passed;
        }
        let now = elapsed();
        if p.oldest != seen.oldest {
            moved_at = now;
        }
        seen = p;
        if p.holding && stall.is_some_and(|s| now.saturating_sub(moved_at) >= s) {
            return Outcome::Stalled;
        }
    }
}

static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static MAX_US: AtomicU64 = AtomicU64::new(0);
static CUT: AtomicU64 = AtomicU64::new(0);
static BOUNDED: AtomicU64 = AtomicU64::new(0);

/// The live wait on the xqueue's gate: `gate` taken now.
pub(crate) fn wait_live() {
    let gate = crate::record::xqueue::gate();
    if crate::record::xqueue::passed(gate) {
        return;
    }
    let began = std::time::Instant::now();
    let outcome = wait_with(
        || Probe {
            passed: crate::record::xqueue::passed(gate),
            oldest: crate::record::xqueue::oldest(),
            holding: crate::record::xqueue::holding() > 0,
        },
        || began.elapsed(),
        || std::thread::sleep(STEP),
        BOUND,
        stall(),
    );
    let us = began.elapsed().as_micros() as u64;
    WAITS.fetch_add(1, Relaxed);
    WAIT_US.fetch_add(us, Relaxed);
    MAX_US.fetch_max(us, Relaxed);
    match outcome {
        Outcome::Passed => {}
        Outcome::Stalled => {
            if CUT.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(waited_ms = us / 1000, "devmem: the backlog stood still behind a hold; the answer goes on without it (VICTORY_DEVMEM_BACKLOG_STALL_MS)");
            }
        }
        Outcome::Bound => {
            BOUNDED.fetch_add(1, Relaxed);
        }
    }
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("devmem.backlog.waits".into(), WAITS.load(Relaxed)));
    out.push(("devmem.backlog.wait_us".into(), WAIT_US.load(Relaxed)));
    out.push(("devmem.backlog.max_us".into(), MAX_US.load(Relaxed)));
    out.push(("devmem.backlog.cut".into(), CUT.load(Relaxed)));
    out.push(("devmem.backlog.bound".into(), BOUNDED.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A backlog whose `oldest` epoch moves every `every` steps until it has passed after `total`
    /// steps; one step is 1 ms on the fake clock.
    fn run(total: u64, every: u64, holding: bool, bound_ms: u64, stall_ms: Option<u64>) -> (Outcome, u64) {
        let t = Cell::new(0u64);
        let probe = || Probe { passed: t.get() >= total, oldest: if every == 0 { 7 } else { t.get() / every }, holding };
        let out = wait_with(
            probe,
            || Duration::from_millis(t.get()),
            || t.set(t.get() + 1),
            Duration::from_millis(bound_ms),
            stall_ms.map(Duration::from_millis),
        );
        (out, t.get())
    }

    #[test]
    fn a_backlog_that_never_moves_behind_a_hold_is_cut_at_the_stall_time_not_the_bound() {
        let (out, at) = run(u64::MAX, 0, true, 2000, Some(250));
        assert_eq!(out, Outcome::Stalled);
        assert!((250..=252).contains(&at), "cut at {at} ms");
    }

    #[test]
    fn without_the_switch_it_is_the_old_bound() {
        let (out, at) = run(u64::MAX, 0, true, 2000, None);
        assert_eq!((out, at), (Outcome::Bound, 2000));
    }

    #[test]
    fn a_backlog_that_drains_is_waited_for_past_the_stall_time() {
        // The oldest epoch moves every 100 ms for 1.5 s: never 250 ms without progress.
        let (out, at) = run(1500, 100, true, 2000, Some(250));
        assert_eq!((out, at), (Outcome::Passed, 1500));
    }

    #[test]
    fn a_slow_backlog_without_a_hold_is_not_cut() {
        // No hold open: a long issue (a slot wait) is not the cycle.
        let (out, at) = run(u64::MAX, 0, false, 2000, Some(250));
        assert_eq!((out, at), (Outcome::Bound, 2000));
        let (out, at) = run(900, 0, false, 2000, Some(250));
        assert_eq!((out, at), (Outcome::Passed, 900));
    }

    #[test]
    fn a_backlog_already_passed_costs_no_step() {
        assert_eq!(run(0, 0, true, 2000, Some(250)), (Outcome::Passed, 0));
    }

    #[test]
    fn the_switch_spellings() {
        assert_eq!(stall_for(None), Some(Duration::from_millis(250)));
        assert_eq!(stall_for(Some("0")), None);
        assert_eq!(stall_for(Some("off")), None);
        assert_eq!(stall_for(Some("40")), Some(Duration::from_millis(40)));
        assert_eq!(stall_for(Some("junk")), Some(Duration::from_millis(250)));
    }
}
