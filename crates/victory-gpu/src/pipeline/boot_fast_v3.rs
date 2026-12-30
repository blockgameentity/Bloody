//! Fast boot helpers behind default-OFF `VICTORY_BOOT_FAST_V3=1`
//! (`1|on|true`, trimmed ASCII case-insensitive; cached `AtomicU8`,
//! no shader cache key change).
//!
//! Root causes addressed (measured on `r200-w10-vis-fixed` vs `r200-w9-shaders-19-safe`):
//! 1. `first presented frame` regressed `0.7 s -> 1.7 s` (`+1.0 s`): `boot_warm`
//!    scanned all ~25,889 `shaders.rpf` entries single-threaded with `String`
//!    hex allocations (`824-931 ms` CPU) and immediately queued `1,024` hot
//!    compute pipelines before frame 1 presented (`1,777` `pipeline::compute`
//!    and `678` `hot_pipelines` log lines before `frame=1`).
//! 2. `warm_book` took `9.7 s` in w9 (`translated=2`) and `17.3 s` in w10
//!    (`translated=9`, `done=4381/4407`): it slept `25 ms` on `graphics_busy()`
//!    even when checking already-cached / skipped entries, and translated
//!    uncached shaders sequentially on one `Lane::Warm` thread.
//! 3. `VICTORY_BOOT_FAST_V3=1` implies `boot_fast_v2`'s store-hit trim skip and
//!    `warm_index`, defers `prime_hot_compute` until after frame 1 presents
//!    (bounded `1.5 s` timeout), scans `shaders.rpf` in parallel with zero-alloc
//!    `u64` hash sets, caps the default early-boot prime burst at `256`
//!    (overridable via `VICTORY_BOOT_FAST_V3_PRIME_MAX`), runs a zero-sleep
//!    cache-hit pre-pass in `warm_book`, and translates only uncached shaders
//!    in parallel on `1..=4` low-priority workers with `5 ms` busy backoff.
//! 4. Includes pure boot-phase `tex-make` worker/batch sizing policy helpers
//!    for follow-up wiring into `list/tex_lazy.rs` (currently outside scope).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Default early-boot compute prime cap under `VICTORY_BOOT_FAST_V3=1`.
pub(crate) const DEFAULT_PRIME_MAX: usize = 256;
/// Maximum wait before starting `prime_hot_compute` if frame 1 has not presented yet.
pub(crate) const FIRST_PRESENT_WAIT_MAX: Duration = Duration::from_millis(1500);
/// Poll interval while waiting for frame 1 to present.
pub(crate) const FIRST_PRESENT_POLL: Duration = Duration::from_millis(15);
/// Backoff while `async_make::graphics_busy()` is true during V3 warm translation.
pub(crate) const WARM_BUSY_BACKOFF: Duration = Duration::from_millis(5);
/// Legacy backoff in `warm_book` when `VICTORY_BOOT_FAST_V3` is off.
pub(crate) const LEGACY_WARM_BUSY_BACKOFF: Duration = Duration::from_millis(25);
/// Queue depth above which boot-phase `tex-make` scaling engages.
pub(crate) const TEX_MAKE_BOOT_QUEUE_THRESHOLD: usize = 256;
/// Maximum boot-phase `tex-make` batch size for batched image/view prep.
pub(crate) const TEX_MAKE_BOOT_BATCH_MAX: usize = 32;
/// Steady-state `tex-make` batch size (matches current `tex_lazy.rs`).
pub(crate) const TEX_MAKE_STEADY_BATCH_MAX: usize = 16;

/// Parses a default-OFF boolean env var (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn enabled_from(raw: Option<&str>) -> bool {
    let Some(v) = raw.map(str::trim) else {
        return false;
    };
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// Whether `VICTORY_BOOT_FAST_V3` is active (default OFF; cached `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    super::cached_bool(&ON, enabled_from, "VICTORY_BOOT_FAST_V3")
}

/// Effective `boot_fast_v2` fast-path enable: true when either V2 or V3 is active.
#[inline]
pub(crate) fn effective_v2(v2: bool, v3: bool) -> bool {
    v2 || v3
}

/// Parses `VICTORY_BOOT_FAST_V3_PRIME_MAX` (default `256`; `0` = uncapped).
pub(crate) fn prime_max_from(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_PRIME_MAX,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_PRIME_MAX),
    }
}

/// Early-boot compute prime cap when V3 is active and `VICTORY_PRIME_COMPUTE_MAX`
/// is unset.
pub(crate) fn prime_max() -> usize {
    prime_max_from(
        std::env::var("VICTORY_BOOT_FAST_V3_PRIME_MAX")
            .ok()
            .as_deref(),
    )
}

/// Bounded worker count (`1..=4`) for parallel `shaders.rpf` scanning in `boot_warm`.
#[inline]
pub(crate) fn prime_workers_for(cpus: usize, job_count: usize) -> usize {
    if job_count < 64 {
        return 1;
    }
    (cpus / 2).clamp(2, 4).min(job_count)
}

/// Bounded worker count (`1..=4`) for parallel uncached translations in `warm_book`.
#[inline]
pub(crate) fn warm_workers_for(cpus: usize, uncached_count: usize) -> usize {
    if uncached_count <= 1 {
        return uncached_count;
    }
    (cpus / 2).clamp(2, 4).min(uncached_count)
}

/// Poll backoff while `graphics_busy()` is true.
#[inline]
pub(crate) fn warm_busy_backoff(v3_on: bool) -> Duration {
    if v3_on {
        WARM_BUSY_BACKOFF
    } else {
        LEGACY_WARM_BUSY_BACKOFF
    }
}

/// Whether `boot_warm` should keep waiting for frame 1 to present before
/// queuing hot compute pipelines.
#[inline]
pub(crate) fn should_wait_for_first_present(presented: u64, elapsed: Duration) -> bool {
    presented == 0 && elapsed < FIRST_PRESENT_WAIT_MAX
}

/// Pure boot-phase `tex-make` worker count policy: scales up during boot backlog
/// (before steady-state world frames) without increasing steady-state CPU overhead.
#[inline]
pub(crate) fn tex_make_workers_for(
    cpus: usize,
    nvidia: bool,
    boot_phase: bool,
    queue_depth: usize,
) -> usize {
    let steady = if nvidia { 2 } else { (cpus / 3).clamp(3, 8) };
    if boot_phase && queue_depth >= TEX_MAKE_BOOT_QUEUE_THRESHOLD {
        (cpus / 2).clamp(4, 6).max(steady)
    } else {
        steady
    }
}

/// Pure boot-phase `tex-make` batch sizing policy for batched `vkCreateImage`/view prep.
#[inline]
pub(crate) fn tex_make_batch_for(boot_phase: bool, queue_depth: usize) -> usize {
    if boot_phase && queue_depth >= TEX_MAKE_BOOT_QUEUE_THRESHOLD {
        TEX_MAKE_BOOT_BATCH_MAX
    } else {
        TEX_MAKE_STEADY_BATCH_MAX
    }
}

/// Zero-allocation big-endian `u64` prefix of a container's XXH3-128 hash,
/// matching the first 16 lowercase hex characters without allocating a `String`.
#[inline]
pub(crate) fn hash16_u64_of(bytes: &[u8]) -> u64 {
    let h = victory_core::hash::hash(bytes);
    let b = h.as_bytes();
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Parses a 16-hex-character shader hash into its `u64` representation.
#[inline]
pub(crate) fn parse_hash16_u64(hex: &str) -> Option<u64> {
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

/// Zero-allocation lowercase 16-hex formatting of a `u64` hash prefix.
#[inline]
pub(crate) fn format_hash16_u64(v: u64) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = v.to_be_bytes();
    let mut out = [0u8; 16];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

// Diagnostic counters exported under `boot_fast_v3.*`.
static PRIME_SCAN_MS: AtomicU64 = AtomicU64::new(0);
static PRIME_DEFERRED_MS: AtomicU64 = AtomicU64::new(0);
static PRIME_WORKERS: AtomicU64 = AtomicU64::new(0);
static WARM_FAST_PASS_MS: AtomicU64 = AtomicU64::new(0);
static WARM_UNCACHED_QUEUED: AtomicU64 = AtomicU64::new(0);
static WARM_PARALLEL_WORKERS: AtomicU64 = AtomicU64::new(0);
static WARM_BUSY_YIELD_MS: AtomicU64 = AtomicU64::new(0);

/// Records `boot_warm::prime_hot_compute` scan metrics.
pub(crate) fn note_prime_scan(ms: u64, deferred_ms: u64, workers: usize) {
    PRIME_SCAN_MS.store(ms, Relaxed);
    PRIME_DEFERRED_MS.store(deferred_ms, Relaxed);
    PRIME_WORKERS.store(workers as u64, Relaxed);
}

/// Records `warm_book` V3 fast-pass metrics.
pub(crate) fn note_warm_pass(fast_pass_ms: u64, uncached: usize, workers: usize) {
    WARM_FAST_PASS_MS.store(fast_pass_ms, Relaxed);
    WARM_UNCACHED_QUEUED.store(uncached as u64, Relaxed);
    WARM_PARALLEL_WORKERS.store(workers as u64, Relaxed);
}

/// Adds `ms` spent yielding while `graphics_busy()` during `warm_book`.
pub(crate) fn add_warm_busy_yield_ms(ms: u64) {
    if ms > 0 {
        WARM_BUSY_YIELD_MS.fetch_add(ms, Relaxed);
    }
}

/// Appends `boot_fast_v3.*` counters to the counter snapshot.
pub(crate) fn append_counters(out: &mut Vec<(String, u64)>) {
    out.push(("boot_fast_v3.enabled".to_owned(), u64::from(enabled())));
    for (name, cell) in [
        ("prime_scan_ms", &PRIME_SCAN_MS),
        ("prime_deferred_ms", &PRIME_DEFERRED_MS),
        ("prime_workers", &PRIME_WORKERS),
        ("warm_fast_pass_ms", &WARM_FAST_PASS_MS),
        ("warm_uncached_queued", &WARM_UNCACHED_QUEUED),
        ("warm_parallel_workers", &WARM_PARALLEL_WORKERS),
        ("warm_busy_yield_ms", &WARM_BUSY_YIELD_MS),
    ] {
        out.push((format!("boot_fast_v3.{name}"), cell.load(Relaxed)));
    }
}

/// Parallel zero-alloc `u64` hash scan over `shaders.rpf` for `boot_warm::prime_hot_compute`.
pub(crate) fn prime_candidates_v3(
    jobs: &[victory_shaders::sources::Source<'_>],
    wanted: &rustc_hash::FxHashSet<String>,
    waited: &std::collections::HashMap<String, usize>,
    hot_order: &rustc_hash::FxHashMap<String, usize>,
    rt_enabled: bool,
    rank_of: impl Fn(
        &str,
        &std::collections::HashMap<String, usize>,
        &rustc_hash::FxHashMap<String, usize>,
    ) -> (bool, usize, usize),
) -> (Vec<((bool, usize, usize), usize)>, usize) {
    use parking_lot::Mutex;
    use rustc_hash::FxHashSet;
    use std::sync::atomic::AtomicUsize;

    let mut wanted_u64 = FxHashSet::with_capacity_and_hasher(wanted.len(), Default::default());
    for h in wanted {
        if let Some(k) = parse_hash16_u64(h) {
            wanted_u64.insert(k);
        }
    }
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = prime_workers_for(cpus, jobs.len());
    let next = AtomicUsize::new(0);
    let found = Mutex::new(Vec::<(u64, usize)>::new());
    std::thread::scope(|s| {
        for n in 0..workers {
            let (jobs, wanted_u64, next, found) = (jobs, &wanted_u64, &next, &found);
            let _ = std::thread::Builder::new()
                .name(format!("boot-prime-{n}"))
                .spawn_scoped(s, move || {
                    victory_core::topology::pin_background_worker();
                    crate::pipeline::async_make::set_idle_priority();
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Relaxed);
                        let Some(job) = jobs.get(idx) else { break };
                        let Some(bytes) = job.bytes() else { continue };
                        let key = hash16_u64_of(&bytes);
                        if wanted_u64.contains(&key)
                            && crate::pipeline::compute::is_compute_container(&bytes)
                        {
                            local.push((key, idx));
                        }
                    }
                    if !local.is_empty() {
                        found.lock().extend(local);
                    }
                    crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::purge_worker_exit();
                });
        }
    });
    drop(wanted_u64);
    let mut hits = found.into_inner();
    hits.sort_unstable_by_key(|&(_, idx)| idx);
    let mut seen = FxHashSet::default();
    let mut out = Vec::with_capacity(hits.len());
    for (key, idx) in hits {
        if !seen.insert(key) {
            continue;
        }
        let buf = format_hash16_u64(key);
        let hex = std::str::from_utf8(&buf).unwrap_or("");
        if !rt_enabled
            && victory_shaders::names::name_of(hex)
                .is_some_and(|name| crate::pipeline::pc_graphics::is_skipped_when_rt_off(&name))
        {
            continue;
        }
        out.push((rank_of(hex, waited, hot_order), idx));
    }
    (out, workers)
}

#[cfg(test)]
#[path = "boot_fast_v3_tests.rs"]
mod tests;
