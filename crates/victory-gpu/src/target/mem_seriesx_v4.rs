//! `VICTORY_MEM_SERIESX_V4=1` — non-blocking background host PSS reclamation & Series X budget telemetry.
//!
//! Default-OFF runtime switch (`1|on|true`, trimmed ASCII case-insensitive; shares the cached
//! `AtomicU8` in [`victory_vulkan::pipeline_binary::mem_seriesx_v4`]; no shader cache key change).
//!
//! Design contract (strict):
//! - **Never** shrink, evict, or degrade live title XMem streaming/asset pools.
//! - Reclaims only dead/idle/freed host overhead strictly off the hot draw/render path:
//!   1. Read-once `pipeline_binary` blob pages advised `MADV_DONTNEED` immediately before `drop`
//!      (tracked via `victory_vulkan::pipeline_binary::seriesx_v4_counts()`).
//!   2. Orphaned/idle/oversized `target::mapped` shadow buffers and hash tables
//!      (`target::mapped::reclaim_shadows`), preserving active CPU-mapped texture tracking.
//!   3. Periodic, rate-limited background `victory_core::arena::trim()` (`malloc_trim(0)` +
//!      `mi_collect(true)` for abandoned mimalloc segments and free glibc arena/heap pages).
//!
//! Honest accounting note from `r200-w10-all-warm` & `r200-w10-vis-fixed` (`smaps.t40`):
//! - Total host PSS is `16,522 MiB` (`all-warm`) / `16,138 MiB` (`vis-fixed`).
//! - Title live XMem (`memfd_xmem`) is `~11,802 MiB` (`cgroup.shmem = 11,810 MiB`), and title
//!   `cached.anon` is `852–877 MiB`.
//! - `read.mapped_compare` (`2,340 MiB`) is cumulative bytes READ across `1,324` checks (~1.77 MiB
//!   avg per call), NOT 2.3 GiB resident shadow memory.
//! - `vk_host.mirror` is only `2.2 MiB` (`n=15`); `vk_import.mirror` (`13.3 GiB`) is zero-copy.
//! - Largest reclaimable host bucket owned here is `other.mimalloc` (`1,568–1,805 MiB` PSS,
//!   `3,532–3,763 MiB` committed) plus read-once `pipeline_binary` blobs (`224.7 MiB` read) and
//!   glibc free arena/heap pages (`fordblks = 1.2–3.0 MiB`).

use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_vulkan::pipeline_binary;

use super::SERIES_X_BUDGET_BYTES;

/// Default minimum gap between background `mem_seriesx_v4` maintenance sweeps.
pub const MIN_SWEEP_INTERVAL_MS: u64 = 4_000;
/// Idle age after which a live mapped texture's cached byte snapshot may be dropped (metadata kept).
pub const IDLE_SHADOW_AGE: Duration = Duration::from_secs(15);
/// Cap on idle live shadow snapshots released per maintenance tick.
const MAX_IDLE_SHADOWS_PER_SWEEP: usize = 32;
/// Sleep interval for the standalone background thread when `mem_slim_v3` is disabled.
const STANDALONE_TICK: Duration = Duration::from_secs(5);

static SWEEP_ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);
static PROVIDER_REGISTERED: AtomicBool = AtomicBool::new(false);

static SWEEPS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BUSY: AtomicU64 = AtomicU64::new(0);
static ALLOCATOR_PURGES: AtomicU64 = AtomicU64::new(0);
static GLIBC_TRIM_CALLS: AtomicU64 = AtomicU64::new(0);
static GLIBC_TRIM_FREED: AtomicU64 = AtomicU64::new(0);
static TARGET_MAP_SHRINKS: AtomicU64 = AtomicU64::new(0);
static PURGE_EPOCH: AtomicU64 = AtomicU64::new(0);
static WORKER_PURGES: AtomicU64 = AtomicU64::new(0);
static BOOT_PHASE_PURGES: AtomicU64 = AtomicU64::new(0);
static MIMALLOC_TUNED: AtomicU64 = AtomicU64::new(0);
static DEAD_CACHES_DROPPED: AtomicU64 = AtomicU64::new(0);
static MAPPED_ORPHANS_FREED: AtomicU64 = AtomicU64::new(0);
static MAPPED_ORPHANS_BYTES: AtomicU64 = AtomicU64::new(0);
static MAPPED_IDLE_FREED: AtomicU64 = AtomicU64::new(0);
static MAPPED_IDLE_BYTES: AtomicU64 = AtomicU64::new(0);
static MAPPED_SLACK_BYTES: AtomicU64 = AtomicU64::new(0);
static MAPPED_MAPS_SHRUNK: AtomicU64 = AtomicU64::new(0);
static MAPPED_SKIPPED_BUSY: AtomicU64 = AtomicU64::new(0);
static LAST_PSS_BEFORE_KB: AtomicU64 = AtomicU64::new(0);
static LAST_PSS_AFTER_KB: AtomicU64 = AtomicU64::new(0);
static LAST_PSS_RECLAIMED_KB: AtomicU64 = AtomicU64::new(0);
static TOTAL_PSS_RECLAIMED_KB: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_MEM_SERIESX_V4` (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn parse_switch(value: Option<&str>) -> bool {
    pipeline_binary::parse_mem_seriesx_v4(value)
}

/// Whether `VICTORY_MEM_SERIESX_V4=1` is enabled (cached single relaxed atomic load).
#[inline]
pub(crate) fn enabled() -> bool {
    pipeline_binary::mem_seriesx_v4()
}

/// Current cross-thread purge epoch; bumped on every `sweep()` so long-lived
/// worker threads (`tex-make-*`) collect their own per-thread mimalloc heaps.
#[inline]
pub(crate) fn current_purge_epoch() -> u64 {
    PURGE_EPOCH.load(Relaxed)
}

/// If `VICTORY_MEM_SERIESX_V4=1` and a new purge epoch has been published since
/// `last_epoch`, purges the calling worker thread's own mimalloc heap once and
/// returns `true`. Safe and cheap (single relaxed load) on worker loops.
#[inline]
pub(crate) fn maybe_purge_thread(last_epoch: &mut u64) -> bool {
    if !enabled() {
        return false;
    }
    maybe_purge_thread_at(last_epoch, current_purge_epoch(), || {
        victory_core::arena::trim_thread_soon();
    })
}

fn maybe_purge_thread_at(last_epoch: &mut u64, epoch: u64, purge: impl FnOnce()) -> bool {
    if epoch == *last_epoch {
        return false;
    }
    *last_epoch = epoch;
    purge();
    WORKER_PURGES.fetch_add(1, Relaxed);
    true
}

/// Purges the calling short-lived worker thread's mimalloc heap right before exit
/// (no `malloc_trim(0)` lock contention across exiting worker pools).
#[inline]
pub(crate) fn purge_worker_exit() {
    if !enabled() {
        return;
    }
    victory_core::arena::trim_thread_soon();
    WORKER_PURGES.fetch_add(1, Relaxed);
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn glibc_trim_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_MALLOC_TRIM").is_some_and(|v| v == "0"))
}

/// Calls glibc `malloc_trim(0)` directly on Linux/GNU to return freed arena and
/// driver heap pages to the OS, recording call and release telemetry.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_glibc_pages() -> bool {
    if !glibc_trim_allowed() {
        return false;
    }
    // SAFETY: glibc `malloc_trim(0)` is thread-safe (takes arena locks internally)
    // and returns non-zero when it released free pages back to the OS.
    let released = unsafe { libc::malloc_trim(0) };
    GLIBC_TRIM_CALLS.fetch_add(1, Relaxed);
    if released != 0 {
        GLIBC_TRIM_FREED.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_glibc_pages() -> bool {
    false
}

/// Purges both glibc arenas (`malloc_trim(0)` with telemetry) and the calling
/// thread's mimalloc heap without running `malloc_trim(0)` twice on Linux/GNU.
fn purge_allocators() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let glibc_freed = {
        let freed = trim_glibc_pages();
        victory_core::arena::trim_thread_soon();
        freed
    };
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let glibc_freed = {
        victory_core::arena::trim();
        false
    };
    ALLOCATOR_PURGES.fetch_add(1, Relaxed);
    glibc_freed
}

/// Runs one coordinator heap trim after a boot phase drops its dead staging buffers
/// (`warm_book`, `store_prefetch`, `boot_fast_v3::prime_candidates_v3`).
pub(crate) fn purge_after_boot_phase(phase: &'static str) {
    if !enabled() {
        return;
    }
    apply_mimalloc_tuning_once();
    PURGE_EPOCH.fetch_add(1, Relaxed);
    let glibc_freed = purge_allocators();
    BOOT_PHASE_PURGES.fetch_add(1, Relaxed);
    tracing::debug!(
        phase,
        glibc_freed,
        "VICTORY_MEM_SERIESX_V4: purged coordinator heap after boot phase"
    );
}

/// Records a dead boot-time Rust cache that was cleared/dropped (`REFUSED_KEYS`, etc.).
#[inline]
pub(crate) fn note_dead_cache_dropped(count: u64) {
    if count > 0 {
        DEAD_CACHES_DROPPED.fetch_add(count, Relaxed);
    }
}

/// Mimalloc `mi_option_t` indices for dynamic `dlsym` fallback (shared + v2/v3).
#[cfg(target_os = "linux")]
const MI_OPT_PURGE_DECOMMITS: std::ffi::c_int = 5;
#[cfg(target_os = "linux")]
const MI_OPT_PURGE_DELAY: std::ffi::c_int = 15;
#[cfg(target_os = "linux")]
const MI_OPT_ARENA_PURGE_MULT: std::ffi::c_int = 24;
#[cfg(target_os = "linux")]
const MI_OPT_V2_ABANDONED_PAGE_PURGE: std::ffi::c_int = 12;
#[cfg(target_os = "linux")]
const MI_OPT_V2_MAX_SEGMENT_RECLAIM: std::ffi::c_int = 21;
#[cfg(target_os = "linux")]
const MI_OPT_V2_PURGE_EXTEND_DELAY: std::ffi::c_int = 25;
#[cfg(target_os = "linux")]
const MI_OPT_V2_ABANDONED_RECLAIM_ON_FREE: std::ffi::c_int = 26;
#[cfg(target_os = "linux")]
const MI_OPT_V2_ALLOW_THP: std::ffi::c_int = 37;
#[cfg(target_os = "linux")]
const MI_OPT_V3_PAGE_RECLAIM_ON_FREE: std::ffi::c_int = 35;
#[cfg(target_os = "linux")]
const MI_OPT_V3_PAGE_CROSS_THREAD_MAX_RECLAIM: std::ffi::c_int = 42;
#[cfg(target_os = "linux")]
const MI_OPT_V3_ALLOW_THP: std::ffi::c_int = 43;

/// Marks mimalloc as tuned if `victory_core::heap_sample` already applied
/// static options (`start_from_env()`), otherwise falls back to
/// `dlsym(RTLD_DEFAULT, ...)` for dynamically exported builds.
pub(crate) fn apply_mimalloc_tuning_once() {
    if victory_core::heap_sample::seriesx_v4_mimalloc_tuned() {
        MIMALLOC_TUNED.store(1, Relaxed);
        return;
    }
    static DONE: Once = Once::new();
    DONE.call_once(|| {
        #[cfg(target_os = "linux")]
        unsafe {
            type SetFn = unsafe extern "C" fn(std::ffi::c_int, std::ffi::c_long);
            type SetEnFn = unsafe extern "C" fn(std::ffi::c_int, bool);
            type VerFn = unsafe extern "C" fn() -> std::ffi::c_int;
            let p_set = libc::dlsym(libc::RTLD_DEFAULT, c"mi_option_set".as_ptr());
            let p_en = libc::dlsym(libc::RTLD_DEFAULT, c"mi_option_set_enabled".as_ptr());
            let p_ver = libc::dlsym(libc::RTLD_DEFAULT, c"mi_version".as_ptr());
            if !p_set.is_null() && !p_en.is_null() {
                let set: SetFn = std::mem::transmute(p_set);
                let set_en: SetEnFn = std::mem::transmute(p_en);
                let is_v3 = if !p_ver.is_null() {
                    let ver: VerFn = std::mem::transmute(p_ver);
                    ver() >= 300
                } else {
                    true
                };
                set_en(MI_OPT_PURGE_DECOMMITS, true);
                set(MI_OPT_PURGE_DELAY, 0);
                set(MI_OPT_ARENA_PURGE_MULT, 1);
                if is_v3 {
                    set(MI_OPT_V3_PAGE_RECLAIM_ON_FREE, 1);
                    set(MI_OPT_V3_PAGE_CROSS_THREAD_MAX_RECLAIM, 100);
                    set_en(MI_OPT_V3_ALLOW_THP, false);
                } else {
                    set_en(MI_OPT_V2_ABANDONED_PAGE_PURGE, true);
                    set_en(MI_OPT_V2_ABANDONED_RECLAIM_ON_FREE, true);
                    set(MI_OPT_V2_MAX_SEGMENT_RECLAIM, 100);
                    set(MI_OPT_V2_PURGE_EXTEND_DELAY, 0);
                    set_en(MI_OPT_V2_ALLOW_THP, false);
                }
                MIMALLOC_TUNED.store(1, Relaxed);
                tracing::info!(
                    is_v3,
                    purge_delay_ms = 0,
                    allow_thp = false,
                    "VICTORY_MEM_SERIESX_V4: applied mimalloc aggressive purge options"
                );
            }
        }
    });
}

/// Whether a maintenance sweep is due given `last_ms`, `now_ms`, and `interval_ms`.
#[inline]
pub fn sweep_due(last_ms: u64, now_ms: u64, interval_ms: u64) -> bool {
    last_ms == 0 || now_ms.saturating_sub(last_ms) >= interval_ms
}

/// Budget headroom summary relative to the 13.5 GiB Series X target.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeriesXGap {
    pub pss_bytes: u64,
    pub target_bytes: u64,
    pub over_target_bytes: u64,
    pub under_target_bytes: u64,
}

/// Computes exact bytes over/under the 13.5 GiB Series X host budget.
#[cfg_attr(not(test), allow(dead_code))]
pub fn evaluate_seriesx_gap(pss_bytes: u64) -> SeriesXGap {
    SeriesXGap {
        pss_bytes,
        target_bytes: SERIES_X_BUDGET_BYTES,
        over_target_bytes: pss_bytes.saturating_sub(SERIES_X_BUDGET_BYTES),
        under_target_bytes: SERIES_X_BUDGET_BYTES.saturating_sub(pss_bytes),
    }
}

/// Monotonic millisecond clock starting at `>= 1` so `0` unambiguously means "never swept".
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Tries to reserve the sweep slot non-blockingly when `interval_ms` has elapsed.
fn try_claim_sweep(last_ms: &AtomicU64, active: &AtomicBool, now: u64, interval_ms: u64) -> bool {
    if !sweep_due(last_ms.load(Relaxed), now, interval_ms) {
        return false;
    }
    if active
        .compare_exchange(false, true, std::sync::atomic::Ordering::Acquire, Relaxed)
        .is_err()
    {
        return false;
    }
    // Re-check under the claim so concurrent callers cannot double-sweep.
    if !sweep_due(last_ms.load(Relaxed), now, interval_ms) {
        active.store(false, std::sync::atomic::Ordering::Release);
        return false;
    }
    last_ms.store(now, Relaxed);
    true
}

/// Runs a non-blocking, rate-limited background reclamation sweep:
/// - Reclaims orphaned/idle/oversized `target::mapped` shadow buffers and maps.
/// - Runs `victory_core::arena::trim()` (`malloc_trim(0)` + `mi_collect(true)`) to return dead
///   glibc arena pages and abandoned mimalloc segments to the OS.
/// - Measures `smaps_rollup` PSS before/after when available.
pub(super) fn sweep() {
    if !enabled() {
        return;
    }
    if !try_claim_sweep(&LAST_SWEEP_MS, &SWEEP_ACTIVE, now_ms(), MIN_SWEEP_INTERVAL_MS) {
        SKIPPED_BUSY.fetch_add(1, Relaxed);
        return;
    }
    let _guard = SweepGuard;
    apply_mimalloc_tuning_once();
    PURGE_EPOCH.fetch_add(1, Relaxed);

    let before_kb = crate::host_os::own_pss_mib().map(|m| m << 10);
    let mapped = crate::target::mapped::reclaim_shadows(IDLE_SHADOW_AGE, MAX_IDLE_SHADOWS_PER_SWEEP);
    if mapped.orphans_freed > 0 {
        MAPPED_ORPHANS_FREED.fetch_add(mapped.orphans_freed, Relaxed);
        MAPPED_ORPHANS_BYTES.fetch_add(mapped.orphan_bytes, Relaxed);
    }
    if mapped.idle_freed > 0 {
        MAPPED_IDLE_FREED.fetch_add(mapped.idle_freed, Relaxed);
        MAPPED_IDLE_BYTES.fetch_add(mapped.idle_bytes, Relaxed);
    }
    if mapped.slack_bytes > 0 {
        MAPPED_SLACK_BYTES.fetch_add(mapped.slack_bytes, Relaxed);
    }
    if mapped.maps_shrunk > 0 {
        MAPPED_MAPS_SHRUNK.fetch_add(mapped.maps_shrunk, Relaxed);
    }
    if mapped.skipped_busy > 0 {
        MAPPED_SKIPPED_BUSY.fetch_add(mapped.skipped_busy, Relaxed);
    }

    crate::target::residency::shrink_maps();
    TARGET_MAP_SHRINKS.fetch_add(1, Relaxed);

    let glibc_freed = purge_allocators();
    SWEEPS.fetch_add(1, Relaxed);

    let after_kb = crate::host_os::own_pss_mib().map(|m| m << 10);
    let reclaimed_kb = match (before_kb, after_kb) {
        (Some(b), Some(a)) => {
            LAST_PSS_BEFORE_KB.store(b, Relaxed);
            LAST_PSS_AFTER_KB.store(a, Relaxed);
            let r = b.saturating_sub(a);
            LAST_PSS_RECLAIMED_KB.store(r, Relaxed);
            TOTAL_PSS_RECLAIMED_KB.fetch_add(r, Relaxed);
            r
        }
        _ => 0,
    };

    if mapped.orphans_freed > 0
        || mapped.idle_freed > 0
        || mapped.slack_bytes > 0
        || mapped.maps_shrunk > 0
        || glibc_freed
        || reclaimed_kb > 0
    {
        tracing::info!(
            orphans_freed = mapped.orphans_freed,
            orphan_kib = mapped.orphan_bytes >> 10,
            idle_freed = mapped.idle_freed,
            idle_kib = mapped.idle_bytes >> 10,
            slack_kib = mapped.slack_bytes >> 10,
            maps_shrunk = mapped.maps_shrunk,
            glibc_freed,
            pss_reclaimed_mib = reclaimed_kb >> 10,
            "VICTORY_MEM_SERIESX_V4: background host reclaim sweep completed"
        );
    }
}

struct SweepGuard;

impl Drop for SweepGuard {
    fn drop(&mut self) {
        SWEEP_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Ensures `mem_seriesx_v4.*` counters and the background maintenance thread run when
/// `VICTORY_MEM_SERIESX_V4=1` is used standalone (without `VICTORY_MEM_SLIM_V3=1`).
/// Skips thread creation during unit tests (no active recorder device).
pub(crate) fn ensure_standalone_started() {
    if !enabled() || super::enabled() || crate::record::shared().is_none() {
        return;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        apply_mimalloc_tuning_once();
        register_once();
        let _ = std::thread::Builder::new()
            .name("mem-seriesx-v4".to_owned())
            .spawn(|| {
                crate::host_os::lowest_priority();
                loop {
                    std::thread::sleep(STANDALONE_TICK);
                    if crate::record::shared().is_none() {
                        break;
                    }
                    sweep();
                }
            });
    });
}

/// Marks `mem_seriesx_v4.*` fields as already emitted by `mem_slim_v3::fields` so they are
/// never registered twice.
pub(super) fn mark_provider_attached() {
    PROVIDER_REGISTERED.store(true, Relaxed);
}

fn register_once() {
    if !PROVIDER_REGISTERED.swap(true, Relaxed) {
        crate::counters::register_provider(fields);
    }
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let pb = pipeline_binary::seriesx_v4_counts();
    let pss_after_bytes = LAST_PSS_AFTER_KB.load(Relaxed).saturating_mul(1024);
    let over_series_x = pss_after_bytes.saturating_sub(SERIES_X_BUDGET_BYTES);
    for (name, val) in [
        ("enabled", u64::from(enabled())),
        ("sweeps", SWEEPS.load(Relaxed)),
        ("skipped_busy", SKIPPED_BUSY.load(Relaxed)),
        ("allocator_purges", ALLOCATOR_PURGES.load(Relaxed)),
        ("glibc_trim_calls", GLIBC_TRIM_CALLS.load(Relaxed)),
        ("glibc_trim_freed", GLIBC_TRIM_FREED.load(Relaxed)),
        ("target_map_shrinks", TARGET_MAP_SHRINKS.load(Relaxed)),
        ("purge_epoch", PURGE_EPOCH.load(Relaxed)),
        ("worker_purges", WORKER_PURGES.load(Relaxed)),
        ("boot_phase_purges", BOOT_PHASE_PURGES.load(Relaxed)),
        ("mimalloc_tuned", MIMALLOC_TUNED.load(Relaxed)),
        ("dead_caches_dropped", DEAD_CACHES_DROPPED.load(Relaxed)),
        ("mapped_orphans_freed", MAPPED_ORPHANS_FREED.load(Relaxed)),
        ("mapped_orphans_bytes", MAPPED_ORPHANS_BYTES.load(Relaxed)),
        ("mapped_idle_freed", MAPPED_IDLE_FREED.load(Relaxed)),
        ("mapped_idle_bytes", MAPPED_IDLE_BYTES.load(Relaxed)),
        ("mapped_slack_bytes", MAPPED_SLACK_BYTES.load(Relaxed)),
        ("mapped_maps_shrunk", MAPPED_MAPS_SHRUNK.load(Relaxed)),
        ("mapped_skipped_busy", MAPPED_SKIPPED_BUSY.load(Relaxed)),
        ("pipeline_blobs_released", pb.blobs_released),
        ("pipeline_blob_bytes_released", pb.blob_bytes_released),
        ("pipeline_blob_advised_bytes", pb.blob_advised_bytes),
        ("pipeline_blob_madvise_calls", pb.blob_madvise_calls),
        ("pipeline_blob_madvise_failed", pb.blob_madvise_failed),
        ("last_pss_before_kb", LAST_PSS_BEFORE_KB.load(Relaxed)),
        ("last_pss_after_kb", LAST_PSS_AFTER_KB.load(Relaxed)),
        ("last_pss_reclaimed_kb", LAST_PSS_RECLAIMED_KB.load(Relaxed)),
        ("total_pss_reclaimed_kb", TOTAL_PSS_RECLAIMED_KB.load(Relaxed)),
        ("pss_over_series_x_bytes", over_series_x),
        ("budget_target_13_5gib_bytes", SERIES_X_BUDGET_BYTES),
    ] {
        out.push((format!("mem_seriesx_v4.{name}"), val));
    }
}

#[cfg(test)]
#[path = "mem_seriesx_v4_tests.rs"]
mod tests;
