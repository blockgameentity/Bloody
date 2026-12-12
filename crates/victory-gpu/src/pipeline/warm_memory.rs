//! How many pipeline compiles an offline warm ([`super::warm_build::build`]) runs at once,
//! from the memory it may use rather than from `--jobs` alone.
//!
//! 2026-12-12: `scripts/warmd --jobs 20` under `HEAVY_JOB_MAX=12G` was OOM-killed 5 min into its
//! compile phase, 5 s after its first cache checkpoint was due (`warm exited 137`; the checkpoint as
//! the trigger is inferred, not measured); the same book at
//! `--jobs 10` finished (3166 built). The two caches the warm opens are 2.1 GB (graphics) + 2.8 GB
//! (compute) on disk: the process holds them once loaded, and a checkpoint's
//! `vkGetPipelineCacheData` holds one more copy of a cache while it writes it. So the compile
//! workers get what is left under the tightest cgroup `memory.max` (or `MemAvailable`) once both
//! caches are open, less one copy of the larger cache, less [`SLACK_MIB`], at [`job_mib`] each
//! (`VICTORY_WARM_JOB_MIB`, default [`JOB_MIB`]); and a worker starts its next compile only while
//! that much is still free (running compiles grow, a save runs, another job in the slice grows).
//! A worker with nothing else running always starts, so a tight cap is slow, never stuck.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Kept free beside the compiles and a cache save (allocator slack, page cache of the write).
pub(crate) const SLACK_MIB: u64 = 1024;

/// What one graphics part or normal compute compile is charged. Giants (> 1 MiB SPIR-V) also take
/// [`super::giant_permit`], which charges them 1.5-6 GiB on its own.
pub(crate) const JOB_MIB: u64 = 512;

/// How long a worker that may not start yet sleeps before it looks again.
const RECHECK: Duration = Duration::from_millis(250);

/// `VICTORY_WARM_JOB_MIB` or [`JOB_MIB`] (at least 64).
pub(crate) fn job_mib() -> u64 {
    std::env::var("VICTORY_WARM_JOB_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(JOB_MIB).max(64)
}

/// Compile workers for `threads` asked: as many as fit in `headroom_mib` (`None`: no limit known)
/// after `save_mib` (one copy of the larger cache) and [`SLACK_MIB`], at least 1.
pub(crate) fn workers_for(threads: usize, headroom_mib: Option<u64>, save_mib: u64, job_mib: u64) -> usize {
    let threads = threads.max(1);
    let Some(headroom) = headroom_mib else { return threads };
    let room = headroom.saturating_sub(save_mib + SLACK_MIB);
    usize::try_from(room / job_mib.max(1)).unwrap_or(usize::MAX).clamp(1, threads)
}

/// Whether one more compile may start with `running` already going: always the first, else while
/// the headroom still holds a save, the slack and this compile. With every compile at `job_mib`
/// this admits exactly [`workers_for`]'s count.
pub(crate) fn may_start(running: usize, headroom_mib: Option<u64>, save_mib: u64, job_mib: u64) -> bool {
    running == 0 || headroom_mib.is_none_or(|h| h >= save_mib + SLACK_MIB + job_mib)
}

/// The tightest of `MemAvailable` and every limited cgroup level's `max - current`, in MiB.
pub(crate) fn headroom_mib() -> Option<u64> {
    super::giant_permit::host_available_mib()
}

/// Compiles of one warm in flight; [`Gate::enter`] admits by memory.
pub(crate) struct Gate {
    running: AtomicUsize,
    save_mib: u64,
    job_mib: u64,
}

/// One admitted compile; dropping it lets the next one in.
pub(crate) struct Ticket<'a>(&'a AtomicUsize);

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Gate {
    pub(crate) fn new(save_mib: u64, job_mib: u64) -> Self {
        Self { running: AtomicUsize::new(0), save_mib, job_mib }
    }

    /// Waits until a compile may start ([`may_start`] with `headroom` asked each time).
    pub(crate) fn enter_with(&self, headroom: impl Fn() -> Option<u64>) -> Ticket<'_> {
        loop {
            // Counted before the check, so two workers never both see "nothing running".
            let before = self.running.fetch_add(1, Ordering::AcqRel);
            if may_start(before, headroom(), self.save_mib, self.job_mib) {
                return Ticket(&self.running);
            }
            self.running.fetch_sub(1, Ordering::AcqRel);
            std::thread::sleep(RECHECK);
        }
    }

    pub(crate) fn enter(&self) -> Ticket<'_> {
        self.enter_with(headroom_mib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_failed_warm_gets_fewer_workers_than_it_asked_for() {
        // 12 GiB scope, ~6 GiB held once both caches are open, 2.8 GB compute cache: 20 asked.
        let headroom = Some(12_288 - 6_144);
        assert_eq!(workers_for(20, headroom, 2_640, JOB_MIB), 4);
        // The same with the whole machine free: what was asked.
        assert_eq!(workers_for(20, Some(24_000), 2_640, JOB_MIB), 20);
        // No limit known (no cgroup, no meminfo): what was asked.
        assert_eq!(workers_for(20, None, 2_640, JOB_MIB), 20);
    }

    #[test]
    fn a_cap_below_the_caches_still_runs_one_compile() {
        assert_eq!(workers_for(10, Some(1_000), 2_640, JOB_MIB), 1);
        assert_eq!(workers_for(0, Some(50_000), 0, JOB_MIB), 1);
        assert!(may_start(0, Some(0), 2_640, JOB_MIB));
        assert!(!may_start(1, Some(1_000), 2_640, JOB_MIB));
    }

    #[test]
    fn the_gate_admits_what_the_static_count_admits() {
        let (save, job, base) = (2_640, JOB_MIB, 6_144u64);
        for cap in [8_192u64, 12_288, 16_384, 24_576] {
            let workers = workers_for(64, Some(cap - base), save, job);
            // Each running compile takes `job` out of the headroom.
            let admitted = (0..64).take_while(|&n| may_start(n, Some((cap - base).saturating_sub(job * n as u64)), save, job)).count();
            assert_eq!(admitted, workers, "cap {cap}");
        }
    }

    #[test]
    fn two_workers_never_both_start_on_an_empty_gate_with_no_room() {
        let gate = Gate::new(2_640, JOB_MIB);
        let first = gate.enter_with(|| Some(0));
        let started = AtomicUsize::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _t = gate.enter_with(|| Some(0));
                started.fetch_add(1, Ordering::SeqCst);
            });
            std::thread::sleep(Duration::from_millis(600));
            assert_eq!(started.load(Ordering::SeqCst), 0, "a second compile started with no room");
            drop(first);
        });
        assert_eq!(started.load(Ordering::SeqCst), 1, "the waiter starts once the first is done");
    }
}
