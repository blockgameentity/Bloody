//! What the `vram-promote` worker costs, measured by the worker itself: counters
//! `vram_tiles.async.*` in `counters-*.json`.
//!
//! w92 (`perf cpu`: `vram-promote` 174 ms/frame = 83 % of a core) had no timer of its own: 7,030
//! requests were queued, 69 drains promoted anything, and nothing said where the other ~97 % of the
//! drains went. Each drain and each `ensure_span` walk now adds its wall time and its *thread CPU*
//! time (`CLOCK_THREAD_CPUTIME_ID`): CPU close to wall = a walk or a spin, CPU far below wall = a
//! wait (a fence, a lock).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(super) static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(super) static FRUITLESS_DRAINS: AtomicU64 = AtomicU64::new(0);
pub(super) static RANGES: AtomicU64 = AtomicU64::new(0);
pub(super) static PROMOTING_RANGES: AtomicU64 = AtomicU64::new(0);
/// Requests that found their bytes queued, in flight or cooling (no wake-up, no walk).
pub(super) static COVERED: crate::sharded::Sharded = crate::sharded::Sharded::new();
/// Requests answered by the calling thread's own ring (no queue lock).
pub(super) static RING_HITS: crate::sharded::Sharded = crate::sharded::Sharded::new();
pub(super) static DRAIN_WALL_US: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAIN_CPU_US: AtomicU64 = AtomicU64::new(0);
pub(super) static ENSURE_WALL_US: AtomicU64 = AtomicU64::new(0);
pub(super) static ENSURE_CPU_US: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRE_WALL_US: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRE_CPU_US: AtomicU64 = AtomicU64::new(0);
/// Ranges whose backoff a cooldown that ended cut short (`Queue::lift_backoff`).
pub(super) static LIFTED: AtomicU64 = AtomicU64::new(0);

/// One timed stretch of the worker.
pub(super) struct Drain {
    wall: Instant,
    cpu: u64,
}

impl Drain {
    pub(super) fn begin() -> Self {
        Self { wall: Instant::now(), cpu: crate::host_os::thread_cpu_us() }
    }

    /// Adds the stretch to its two counters.
    pub(super) fn end(self, wall: &AtomicU64, cpu: &AtomicU64) {
        wall.fetch_add(self.wall.elapsed().as_micros() as u64, Relaxed);
        cpu.fetch_add(crate::host_os::thread_cpu_us().saturating_sub(self.cpu), Relaxed);
    }
}

/// A drained batch of `ranges` ranges, `promoting` of which promoted something.
pub(super) fn note_drain(ranges: usize, promoting: usize) {
    DRAINS.fetch_add(1, Relaxed);
    RANGES.fetch_add(ranges as u64, Relaxed);
    PROMOTING_RANGES.fetch_add(promoting as u64, Relaxed);
    if promoting == 0 {
        FRUITLESS_DRAINS.fetch_add(1, Relaxed);
    }
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("drains", &DRAINS),
        ("drains_fruitless", &FRUITLESS_DRAINS),
        ("ranges", &RANGES),
        ("ranges_promoting", &PROMOTING_RANGES),
        ("drain_wall_us", &DRAIN_WALL_US),
        ("drain_cpu_us", &DRAIN_CPU_US),
        ("ensure_wall_us", &ENSURE_WALL_US),
        ("ensure_cpu_us", &ENSURE_CPU_US),
        ("retire_wall_us", &RETIRE_WALL_US),
        ("retire_cpu_us", &RETIRE_CPU_US),
        ("backoff_lifted", &LIFTED),
    ] {
        out.push((format!("vram_tiles.async.{name}"), cell.load(Relaxed)));
    }
    out.push(("vram_tiles.async.requests_covered".into(), COVERED.get()));
    out.push(("vram_tiles.async.requests_ring_hit".into(), RING_HITS.get()));
    super::super::hot::push(out);
    super::super::walk::push(out);
    super::super::pace::push(out);
    super::super::phase::push(out);
    super::super::pipe::push(out);
    super::slab_cap::push(out);
}
