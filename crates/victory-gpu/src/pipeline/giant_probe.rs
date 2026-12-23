//! The cache-only fast path of giant compute compiles.
//!
//! A world load (`target/loop/wcap-3`) held `giantcompute=211-215` queued
//! behind the three compile permits (`giant_permit`) for over a minute, with
//! `pending_binds` rising 5.7k -> 6.6k: cold giant compiles take 28-60 s, so
//! the queue would have taken ~40 min to drain. Most of those jobs were not
//! cold: over past runs `CS_RaytracingResolve` `59b962889ac5b4bf` finished 39
//! times, 28 of them under 1 s (a driver-cache hit), and `955c376f7870e2c6`
//! was always under 1 s; they waited for a permit behind cold compiles, and
//! the draw-argument producers among them kept the world's indirect draws
//! skipped.
//!
//! So a compute pipeline that would wait for giant capacity first asks the
//! driver for it from its caches only (`Pipeline::compute_cached`:
//! `FAIL_ON_PIPELINE_COMPILE_REQUIRED` against the same `VkPipelineCache`,
//! which NVIDIA also answers from its own disk cache, gate G9). The probe runs
//! on the worker that translated the module, before the job would be handed to
//! `Lane::GiantCompute`; a hit is bound at once, only a miss
//! (`VK_PIPELINE_COMPILE_REQUIRED`) goes on to the giant queue and its permit.
//! With `VICTORY_PIPELINE_STORE=binary` the probe asks the binary store
//! instead (a stored binary is a create without a compile). A device with
//! neither answers `Unsupported` and takes the old path;
//! `VICTORY_GIANT_PROBE=0` turns the probe off.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::pipeline::{Pipeline, Probe};

use super::async_make::Lane;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static UNSUPPORTED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static PROBE_US: AtomicU64 = AtomicU64::new(0);
static HIT_US_MAX: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_GIANT_PROBE").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether a compile on `lane` (`None`: the binding or warming thread itself)
/// whose module is `spirv_bytes` long, about to be handed to `next`, should
/// first ask the driver's caches. Yes when it would otherwise wait for giant
/// capacity: handed to `Lane::GiantCompute`, or about to take a permit
/// (`> serialized`) on a thread that did not probe it already. A job already
/// on `Lane::GiantCompute` got there by a miss (or with no probe possible).
pub(crate) fn wanted_at(lane: Option<Lane>, next: Option<Lane>, spirv_bytes: usize, serialized: usize) -> bool {
    match next {
        Some(next) => next == Lane::GiantCompute,
        None => lane != Some(Lane::GiantCompute) && spirv_bytes > serialized,
    }
}

/// [`wanted_at`] for this run (`VICTORY_GIANT_PROBE=0`: never).
pub(crate) fn wanted(lane: Option<Lane>, next: Option<Lane>, spirv_bytes: usize) -> bool {
    enabled() && wanted_at(lane, next, spirv_bytes, super::compute::SERIALIZED_SPIRV)
}

/// The pipeline `probe` (`Pipeline::compute_cached`) got from the driver's caches, or `None` when it must be compiled
/// (a miss, a device that cannot ask, or a driver error: the cold path then
/// tries the ordinary create and reports whatever it says).
pub(crate) fn try_cached(
    probe: impl FnOnce() -> Result<Probe, String>,
    hash: &str,
    spirv_bytes: usize,
) -> Option<Pipeline> {
    let began = std::time::Instant::now();
    let answer = probe();
    let us = began.elapsed().as_micros() as u64;
    PROBE_US.fetch_add(us, Ordering::Relaxed);
    let ms = us as f64 / 1e3;
    match answer {
        Ok(Probe::Hit(pipeline)) => {
            HITS.fetch_add(1, Ordering::Relaxed);
            HIT_US_MAX.fetch_max(us, Ordering::Relaxed);
            tracing::info!(hash, spirv_bytes, ms, "giant compute: driver cache hit, made without a permit");
            Some(pipeline)
        }
        Ok(Probe::Miss) => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::info!(hash, spirv_bytes, ms, "giant compute: cache miss, queued for a cold compile");
            None
        }
        Ok(Probe::Unsupported) => {
            if UNSUPPORTED.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::info!("giant compute: no cache-only create on this device, every giant compiles cold");
            }
            None
        }
        Err(why) => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(hash, %why, "giant compute: the cache-only create failed; compiling as before");
            None
        }
    }
}

/// `(hits, misses, unsupported, errors, total probe µs, slowest hit µs)`.
pub(crate) fn counts() -> [u64; 6] {
    [&HITS, &MISSES, &UNSUPPORTED, &ERRORS, &PROBE_US, &HIT_US_MAX].map(|c| c.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SER: usize = 1024 * 1024;

    #[test]
    fn a_job_bound_for_the_giant_queue_probes_first() {
        let _serial = crate::test_serial::lock();
        // Translated on Compute/BigCompute, would be handed to GiantCompute.
        assert!(wanted_at(Some(Lane::Compute), Some(Lane::GiantCompute), 600 * 1024, SER));
        assert!(wanted_at(Some(Lane::BigCompute), Some(Lane::GiantCompute), 3 << 20, SER));
    }

    #[test]
    fn a_lighter_requeue_does_not_probe() {
        let _serial = crate::test_serial::lock();
        assert!(!wanted_at(Some(Lane::Compute), Some(Lane::BigCompute), 200 * 1024, SER));
    }

    #[test]
    fn the_giant_lane_already_missed_and_goes_straight_to_its_permit() {
        let _serial = crate::test_serial::lock();
        assert!(!wanted_at(Some(Lane::GiantCompute), None, 3 << 20, SER));
        assert!(!wanted_at(Some(Lane::GiantCompute), None, 700 * 1024, SER));
    }

    #[test]
    fn a_warm_or_blocking_build_probes_only_before_a_permit() {
        let _serial = crate::test_serial::lock();
        assert!(wanted_at(None, None, SER + 1, SER));
        assert!(!wanted_at(None, None, SER, SER));
        assert!(!wanted_at(None, None, 600 * 1024, SER));
        // A big-lane compile that stays there (< 512 KiB) needs no permit.
        assert!(!wanted_at(Some(Lane::BigCompute), None, 400 * 1024, SER));
    }

    #[test]
    fn a_miss_an_unsupported_device_and_an_error_all_fall_back_to_a_compile() {
        let _serial = crate::test_serial::lock();
        let before = counts();
        assert!(try_cached(|| Ok(Probe::Miss), "a", 3 << 20).is_none());
        assert!(try_cached(|| Ok(Probe::Unsupported), "b", 3 << 20).is_none());
        assert!(try_cached(|| Err("VK_ERROR_OUT_OF_HOST_MEMORY".into()), "c", 3 << 20).is_none());
        let after = counts();
        assert_eq!(after[0] - before[0], 0, "no hit");
        assert_eq!(after[1] - before[1], 1, "one miss");
        assert_eq!(after[2] - before[2], 1, "one unsupported");
        assert_eq!(after[3] - before[3], 1, "one error");
    }
}
