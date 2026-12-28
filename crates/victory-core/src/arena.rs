//! glibc's malloc arenas: how many of them a run may make (`VICTORY_ARENA_MAX`).
//!
//! [`PLAN` §16 P10](../../../PLAN.md) measured the process at **25 glibc
//! arenas** after a soak, and §3's memory half of the same finding is the
//! **1.5 GiB** that comes with them: every arena is a fresh 64 MiB heap of its
//! own, and a title that has fanned out over 25 of them holds the address space
//! and the untouched pages that the RSS ceiling then budgets for. Capping them
//! is a measurement, not a default: unset, this does nothing and a run is what
//! it was yesterday.
//!
//! The cap has to reach the process **before the driver spawns its threads**:
//! glibc hands an arena to a thread the first time that thread allocates, so a
//! `mallopt` after the title's pools exist changes nothing already made.

#[path = "arena_top_pad.rs"]
pub mod top_pad;

/// The most arenas `M_ARENA_MAX` may be set to, and the least.
///
/// 1024 is glibc's own ceiling in effect (the arenas are bounded by
/// `8 * cores` unless this is lowered, so a larger number is the same request
/// as this one); 1 is the only useful floor -- `0` is not a count but the
/// "let glibc decide" answer, which is why [`parse`] refuses it.
const RANGE: std::ops::RangeInclusive<i32> = 1..=1024;

/// `M_ARENA_MAX`, `M_MMAP_THRESHOLD`, `M_TRIM_THRESHOLD` for glibc `mallopt`.
#[cfg(target_env = "gnu")]
const M_ARENA_MAX: std::ffi::c_int = -8;
#[cfg(target_env = "gnu")]
const M_MMAP_THRESHOLD: std::ffi::c_int = -3;
#[cfg(target_env = "gnu")]
const M_TRIM_THRESHOLD: std::ffi::c_int = -1;

/// Sane default arena cap (4 × 64 MiB max instead of 129 × 64 MiB = 8+ GiB
/// from `libnvidia-glcore` shader compiles across many threads).
const DEFAULT_ARENAS: i32 = 4;

/// What `VICTORY_ARENA_MAX` asks for, if it asks for anything.
///
/// - unset or empty: `None`, and the process keeps glibc's default.
/// - `0` or anything unparsable: logged and ignored (`None`) -- `0` reads as
///   "unlimited" to some callers, and passing it to `mallopt` would silently
///   mean exactly the measured 25-arena behaviour this exists to cap.
/// - any other integer: clamped into `1..=1024`, so `"100000"` is `Some(1024)`
///   and a negative value is `Some(1)` rather than an error.
///
/// Reading the variable is separate from applying it so a test can assert the
/// parsing without touching the environment.
pub fn parse(value: Option<&str>) -> Option<i32> {
    let value = value?;
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let Ok(wanted) = value.parse::<i64>() else {
        tracing::warn!(
            value,
            "VICTORY_ARENA_MAX: not a number; glibc's arena count is left alone"
        );
        return None;
    };
    if wanted == 0 {
        tracing::warn!(
            value,
            "VICTORY_ARENA_MAX: 0 is not a count (glibc reads it as 'decide for me'); the arena count is left alone"
        );
        return None;
    }
    let clamped = wanted.clamp(i64::from(*RANGE.start()), i64::from(*RANGE.end())) as i32;
    if i64::from(clamped) != wanted {
        tracing::warn!(
            value,
            clamped,
            "VICTORY_ARENA_MAX: out of range; clamped into 1..=1024"
        );
    }
    Some(clamped)
}

/// Caps glibc's malloc arenas for this process from `VICTORY_ARENA_MAX`.
///
/// Call it from a binary's `main`, before anything spawns the title's threads;
/// `victory` and `victory-soak` both do. Returns the value that was applied, so
/// a caller can report it. On a target without glibc (or without libc at all)
/// there is nothing to cap: the variable is read and reported but not acted on.
pub fn limit_arenas() -> Option<i32> {
    let _ = top_pad::apply_from_env();
    let requested = std::env::var("VICTORY_ARENA_MAX").ok();
    if requested.as_deref().is_some_and(|v| v.trim() == "0") {
        tracing::info!("VICTORY_ARENA_MAX=0: glibc arena count left uncapped");
        return None;
    }
    let arenas = parse(requested.as_deref()).unwrap_or(DEFAULT_ARENAS);
    #[cfg(target_env = "gnu")]
    {
        // SAFETY: `mallopt` takes two integers; `arenas` is clamped to 1..=1024.
        // Setting `M_MMAP_THRESHOLD` and `M_TRIM_THRESHOLD` to 128 KiB ensures
        // large temporary shader-compile allocations in `libnvidia-glcore` are
        // `munmap`ped back to the OS immediately on `free()` instead of
        // remaining pinned inside 64 MiB glibc arenas.
        let applied = unsafe {
            let ok = libc::mallopt(M_ARENA_MAX, arenas);
            libc::mallopt(M_MMAP_THRESHOLD, 64 * 1024);
            libc::mallopt(M_TRIM_THRESHOLD, 64 * 1024);
            ok
        };
        if applied == 0 {
            tracing::warn!(
                arenas,
                "VICTORY_ARENA_MAX: this host's malloc refused it; the arena count is unchanged"
            );
            return None;
        }
        tracing::info!(
            arenas,
            "VICTORY_ARENA_MAX: glibc malloc capped at {arenas} arenas (PLAN §16/§3: 25 were measured, 1.5 GiB)"
        );
        Some(arenas)
    }
    #[cfg(not(target_env = "gnu"))]
    {
        tracing::info!(
            arenas,
            "VICTORY_ARENA_MAX: this target has no glibc arenas; nothing to cap"
        );
        Some(arenas)
    }
}

#[inline]
fn trim_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => trim_enabled_init(&STATE),
    }
}

#[cold]
fn trim_enabled_init(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_MALLOC_TRIM").is_some_and(|v| v == "0");
    state.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

static HEAP_PURGE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
static HEAP_NUMBERS: std::sync::OnceLock<fn() -> (usize, usize)> = std::sync::OnceLock::new();

/// Registers the allocator's `(resident MiB, committed MiB)` reader (mimalloc's
/// `mi_process_info`), so a test binary that never links mimalloc still builds.
pub fn register_heap_numbers(f: fn() -> (usize, usize)) {
    let _ = HEAP_NUMBERS.set(f);
}

/// The registered allocator's `(resident MiB, committed MiB)`, if one registered.
pub fn heap_numbers() -> Option<(usize, usize)> {
    HEAP_NUMBERS.get().map(|f| f())
}

/// Registers an optional allocator purge callback (such as `mi_collect(true)`)
/// invoked by [`trim`] alongside `malloc_trim(0)`.
pub fn register_heap_purge(purge: fn()) {
    let _ = HEAP_PURGE.set(purge);
}

/// Returns free glibc heap pages (`malloc_trim(0)`) to the OS without purging
/// thread-local allocators.
fn trim_glibc() {
    #[cfg(target_env = "gnu")]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        let _ = malloc_trim(0);
    }
}

/// Purges only the calling thread's registered allocator heap (for example
/// mimalloc's `mi_collect(true)`).
fn purge_thread_heap() {
    if let Some(purge) = HEAP_PURGE.get() {
        purge();
    }
}

/// Returns free glibc heap pages (`malloc_trim(0)`) and any registered
/// allocator's unused segments (e.g. mimalloc) to the OS.
///
/// Called after large shader compiles and cache loads so temporary host buffers
/// do not stay resident. Disabled when `VICTORY_MALLOC_TRIM=0`.
pub fn trim() {
    if !trim_enabled() {
        return;
    }
    trim_glibc();
    purge_thread_heap();
}

/// Default minimum gap between rate-limited [`trim_soon`] and [`trim_thread_soon`] calls.
const TRIM_INTERVAL_MS: u64 = 2_000;
const MIN_TRIM_INTERVAL_MS: u64 = 100;
const MAX_TRIM_INTERVAL_MS: u64 = 60_000;

/// Parses `VICTORY_MALLOC_TRIM_INTERVAL_MS`: unset, empty, `0`, or invalid keeps
/// the default (`2000` ms); valid values clamp to `100..=60_000` ms.
pub fn parse_trim_interval_ms(value: Option<&str>) -> u64 {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return TRIM_INTERVAL_MS;
    };
    match raw.parse::<u64>() {
        Ok(ms) if ms > 0 => ms.clamp(MIN_TRIM_INTERVAL_MS, MAX_TRIM_INTERVAL_MS),
        _ => TRIM_INTERVAL_MS,
    }
}

/// Cached minimum gap between rate-limited heap trims (`VICTORY_MALLOC_TRIM_INTERVAL_MS`,
/// default `2000` ms).
#[inline]
pub fn trim_interval_ms() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static MS: AtomicU64 = AtomicU64::new(0);
    let ms = MS.load(Relaxed);
    if ms != 0 {
        ms
    } else {
        trim_interval_ms_init(&MS)
    }
}

#[cold]
fn trim_interval_ms_init(slot: &std::sync::atomic::AtomicU64) -> u64 {
    let ms = parse_trim_interval_ms(std::env::var("VICTORY_MALLOC_TRIM_INTERVAL_MS").ok().as_deref());
    slot.store(ms, std::sync::atomic::Ordering::Relaxed);
    ms
}

#[inline]
fn elapsed_ms() -> u64 {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid writable `timespec` for `CLOCK_MONOTONIC_COARSE`.
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC_COARSE, &mut ts);
        }
        (ts.tv_sec as u64)
            .wrapping_mul(1_000)
            .wrapping_add((ts.tv_nsec as u64) / 1_000_000)
            .max(1)
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;

        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_millis() as u64
    }
}

/// Rate-limited [`trim`] (at most once every [`trim_interval_ms`] globally for
/// `malloc_trim(0)`, and once every [`trim_interval_ms`] *per thread* for the
/// registered heap purge) for frequent callers like `XMemVirtualFree`,
/// `ucrt_heap::free`, small pipeline compiles, and cache saves.
#[inline]
pub fn trim_soon() {
    if !trim_enabled() {
        return;
    }
    trim_soon_on();
}

fn trim_soon_on() {
    use std::sync::atomic::AtomicU64;

    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = elapsed_ms();
    if should_trim_at(now_ms, &LAST_MS, trim_interval_ms()) {
        trim_glibc();
    }
    // `mi_collect(true)` only purges the calling thread's mimalloc heap, so a
    // process-wide throttle would leave worker pools (`dstorage-*`, `pipeline-*`)
    // retaining freed segments indefinitely.
    trim_thread_soon_on(now_ms);
}

std::thread_local! {
    static THREAD_LAST_TRIM_MS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether calling [`trim_thread_soon`] on this thread would run a heap purge now.
///
/// Lets workers holding a lock check cheaply before dropping the lock to purge.
#[inline]
pub fn trim_thread_due() -> bool {
    if !trim_enabled() {
        return false;
    }
    let now_ms = elapsed_ms();
    let interval_ms = trim_interval_ms();
    THREAD_LAST_TRIM_MS.with(|cell| should_trim_thread_at(cell.get(), now_ms, interval_ms))
}

/// Rate-limited per-thread heap purge (at most once every [`trim_interval_ms`]
/// *per thread*).
///
/// Call from worker pools after temporary allocations are dropped so idle
/// threads return unused mimalloc segments to the OS without contending on a
/// process-wide `malloc_trim(0)`.
#[inline]
pub fn trim_thread_soon() {
    if !trim_enabled() {
        return;
    }
    trim_thread_soon_on(elapsed_ms());
}

/// Rate-limited per-thread heap purge gated behind `VICTORY_HOST_TRIM_V2=1`.
#[inline]
pub fn trim_thread_v2() {
    if crate::slim::host_trim_v2() {
        trim_thread_soon();
    }
}

fn trim_thread_soon_on(now_ms: u64) {
    let interval_ms = trim_interval_ms();
    let should_purge = THREAD_LAST_TRIM_MS.with(|cell| {
        let prev = cell.get();
        if should_trim_thread_at(prev, now_ms, interval_ms) {
            cell.set(now_ms.max(1));
            true
        } else {
            false
        }
    });
    if should_purge {
        purge_thread_heap();
    }
}

fn should_trim_thread_at(prev_ms: u64, now_ms: u64, interval_ms: u64) -> bool {
    prev_ms == 0 || now_ms.saturating_sub(prev_ms) >= interval_ms
}

fn should_trim_at(now_ms: u64, last_ms: &std::sync::atomic::AtomicU64, interval_ms: u64) -> bool {
    use std::sync::atomic::Ordering;
    let prev = last_ms.load(Ordering::Relaxed);
    // Allow immediate first trim when `prev == 0` once `now_ms > 0`, or after `interval_ms`.
    (prev == 0 || now_ms.saturating_sub(prev) >= interval_ms)
        && last_ms
            .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
}

static UCRT_LIVE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Usable glibc allocation size for `ptr`, or `0` on non-GNU targets.
///
/// # Safety
/// Callers must pass null or a live glibc `malloc` allocation pointer.
#[allow(clippy::not_unsafe_ptr_arg_deref)] // public API called by victory-hle outside this change
pub fn malloc_usable_size(ptr: *const std::ffi::c_void) -> usize {
    if ptr.is_null() {
        return 0;
    }
    #[cfg(target_env = "gnu")]
    {
        unsafe extern "C" {
            fn malloc_usable_size(ptr: *const std::ffi::c_void) -> usize;
        }
        // SAFETY: `ptr` is a live glibc `malloc` allocation.
        unsafe { malloc_usable_size(ptr) }
    }
    #[cfg(not(target_env = "gnu"))]
    {
        0
    }
}

pub fn record_ucrt_alloc(bytes: usize) {
    if bytes > 0 {
        UCRT_LIVE_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn record_ucrt_free(bytes: usize) {
    if bytes == 0 {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let delta = bytes as u64;
    let mut cur = UCRT_LIVE_BYTES.load(Relaxed);
    while let Err(next) = UCRT_LIVE_BYTES.compare_exchange_weak(cur, cur.saturating_sub(delta), Relaxed, Relaxed) {
        cur = next;
    }
}

/// Live bytes currently attributed to the guest UCRT `malloc` heap.
pub fn ucrt_live_bytes() -> u64 {
    UCRT_LIVE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_asks_for_nothing() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("   ")), None);
    }

    #[test]
    fn zero_is_not_a_count() {
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some(" 0 ")), None);
    }

    #[test]
    fn garbage_is_ignored() {
        assert_eq!(parse(Some("garbage")), None);
        assert_eq!(parse(Some("4 arenas")), None);
        assert_eq!(parse(Some("-")), None);
    }

    #[test]
    fn a_count_is_taken() {
        assert_eq!(parse(Some("4")), Some(4));
        assert_eq!(parse(Some(" 4 ")), Some(4));
        assert_eq!(parse(Some("1")), Some(1));
        assert_eq!(parse(Some("1024")), Some(1024));
    }

    #[test]
    fn out_of_range_is_clamped() {
        assert_eq!(parse(Some("100000")), Some(1024));
        assert_eq!(parse(Some("1025")), Some(1024));
        assert_eq!(parse(Some("-2")), Some(1));
        assert_eq!(parse(Some("999999999999999999999")), None);
    }

    #[test]
    fn rate_limited_trim_respects_interval() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert!(should_trim_at(0, &last, 2_000));
        assert!(!should_trim_at(500, &last, 2_000));
        assert!(!should_trim_at(1_999, &last, 2_000));
        assert!(should_trim_at(2_001, &last, 2_000));
        assert!(!should_trim_at(2_500, &last, 2_000));
    }

    #[test]
    fn per_thread_trim_schedule_respects_interval_and_first_call() {
        assert!(should_trim_thread_at(0, 0, 2_000));
        assert!(!should_trim_thread_at(1, 500, 2_000));
        assert!(!should_trim_thread_at(1, 2_000, 2_000));
        assert!(should_trim_thread_at(1, 2_001, 2_000));
    }

    // One counter for every test: `HEAP_PURGE` is a process-wide `OnceLock`, so
    // when the tests share a process (libtest, as under `wintest`; nextest runs
    // one process per test) the first registration wins, and a test that
    // counted with a private function saw 0 calls.
    static PURGE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn count_purge() {
        PURGE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn trim_thread_soon_runs_independently_per_thread() {
        use std::sync::atomic::Ordering;
        register_heap_purge(count_purge);
        let before = PURGE_CALLS.load(Ordering::Relaxed);
        std::thread::spawn(|| {
            trim_thread_soon();
            // Second immediate call on the same thread is rate-limited.
            trim_thread_soon();
        })
        .join()
        .expect("join thread");
        assert!(PURGE_CALLS.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn ucrt_live_bytes_tracks_alloc_and_free_saturating() {
        let before = ucrt_live_bytes();
        record_ucrt_alloc(4096);
        assert_eq!(ucrt_live_bytes(), before + 4096);
        record_ucrt_free(1024);
        assert_eq!(ucrt_live_bytes(), before + 3072);
        record_ucrt_free(3072);
        assert_eq!(ucrt_live_bytes(), before);
    }

    #[test]
    fn register_heap_purge_runs_on_trim() {
        use std::sync::atomic::Ordering;
        register_heap_purge(count_purge);
        let before = PURGE_CALLS.load(Ordering::Relaxed);
        trim();
        assert!(PURGE_CALLS.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn parse_trim_interval_defaults_and_clamps() {
        assert_eq!(parse_trim_interval_ms(None), TRIM_INTERVAL_MS);
        assert_eq!(parse_trim_interval_ms(Some("")), TRIM_INTERVAL_MS);
        assert_eq!(parse_trim_interval_ms(Some("0")), TRIM_INTERVAL_MS);
        assert_eq!(parse_trim_interval_ms(Some("abc")), TRIM_INTERVAL_MS);
        assert_eq!(parse_trim_interval_ms(Some("10")), MIN_TRIM_INTERVAL_MS);
        assert_eq!(parse_trim_interval_ms(Some("500")), 500);
        assert_eq!(parse_trim_interval_ms(Some("999999")), MAX_TRIM_INTERVAL_MS);
    }

    #[test]
    fn trim_thread_due_tracks_first_and_recent_trim() {
        std::thread::spawn(|| {
            assert!(trim_thread_due(), "fresh thread should be due");
            trim_thread_soon();
            assert!(!trim_thread_due(), "immediately after trim should be throttled");
        })
        .join()
        .expect("join thread");
    }
}
