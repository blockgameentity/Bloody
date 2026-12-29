//! `VICTORY_RECLAIM_ZERO` (runtime, default OFF; accepts `1|on|true`):
//! proactive dead-allocation and clean-file-cache reclamation to eliminate
//! kernel direct-reclaim stalls without ever shrinking or swapping title pools
//! (`memfd_xmem` / `cached.anon`).
//!
//! All `memory.reclaim` writes use `swappiness=0` and are strictly clamped to
//! `cgroup.file - cgroup.shmem - RESERVE_BYTES`, so anonymous and shared title
//! memory are never touched.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Memcg;

/// Minimum clean non-shmem file cache left untouched after proactive reclaim.
pub const FILE_CACHE_RESERVE_BYTES: u64 = 64 << 20;
/// Minimum reclaimable file cache worth asking the kernel to drop proactively.
pub const MIN_PROACTIVE_RECLAIM_BYTES: u64 = 64 << 20;
/// Maximum bytes requested per proactive `memory.reclaim` step (keeps pauses tiny).
pub const MAX_PROACTIVE_RECLAIM_STEP_BYTES: u64 = 256 << 20;
/// Default cgroup headroom threshold under `VICTORY_RECLAIM_ZERO` (8 GiB vs 6 GiB).
pub const DEFAULT_HEADROOM_MIB: u64 = 8192;
/// Default host `MemAvailable` threshold under `VICTORY_RECLAIM_ZERO` (12 GiB).
pub const DEFAULT_HOST_AVAIL_MIB: u64 = 12288;
/// Minimum interval between proactive background `memory.reclaim` calls.
pub const PROACTIVE_RECLAIM_INTERVAL: Duration = Duration::from_millis(1000);

static PROACTIVE_RECLAIMS: AtomicU64 = AtomicU64::new(0);
static PROACTIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static PROACTIVE_SKIPS: AtomicU64 = AtomicU64::new(0);
static FILE_CACHE_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_RECLAIM_ZERO`: default OFF; accepts `1`, `on`, `true` (case-insensitive, trimmed).
pub fn parse_reclaim_zero(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"),
        None => false,
    }
}

/// Whether `VICTORY_RECLAIM_ZERO` is enabled for this process.
#[inline]
pub fn reclaim_zero() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_reclaim_zero(std::env::var("VICTORY_RECLAIM_ZERO").ok().as_deref()))
}

/// Returns the non-shmem file cache estimate from `memory.stat` (`file - shmem`).
///
/// Shared memory (`memfd_xmem` title allocations) is excluded so only clean/dirty
/// regular file cache is counted.
#[inline]
pub fn non_shmem_file_cache_bytes(m: &Memcg) -> u64 {
    m.file.saturating_sub(m.shmem)
}

/// Computes how many clean file-cache bytes to ask `memory.reclaim` (`swappiness=0`)
/// to shed proactively. Returns `None` if memory is not short, if `memory.stat`
/// was unread, or if reclaimable file cache above `reserve` is below `min_WORTH`.
pub fn fit_proactive_reclaim(
    m: &Memcg,
    pressed: bool,
    reserve: u64,
    min_worth: u64,
    max_step: u64,
) -> Option<u64> {
    if !pressed || max_step == 0 {
        return None;
    }
    if (m.anon, m.file, m.shmem) == (0, 0, 0) {
        return None;
    }
    let excess = non_shmem_file_cache_bytes(m).saturating_sub(reserve);
    (excess >= min_worth).then_some(excess.min(max_step))
}

/// Background-only proactive clean file-cache reclaim under `VICTORY_RECLAIM_ZERO`.
///
/// Strictly rate-limited to [`PROACTIVE_RECLAIM_INTERVAL`], clamped to
/// `file - shmem - FILE_CACHE_RESERVE_BYTES`, and always uses `swappiness=0`
/// via [`super::reclaim`] so title anonymous/shmem pages are never swapped or evicted.
/// Returns the bytes requested if a reclaim call succeeded.
pub fn maybe_reclaim_clean_cache() -> Option<u64> {
    if !reclaim_zero() || !super::enabled() {
        return None;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock();
        if last.is_some_and(|t| t.elapsed() < PROACTIVE_RECLAIM_INTERVAL) {
            return None;
        }
        *last = Some(Instant::now());
    }
    let m = super::memcg()?;
    let file_cache = non_shmem_file_cache_bytes(&m);
    FILE_CACHE_PEAK_BYTES.fetch_max(file_cache, Relaxed);
    let pressed = super::pressed_now();
    let Some(bytes) = fit_proactive_reclaim(
        &m,
        pressed,
        FILE_CACHE_RESERVE_BYTES,
        MIN_PROACTIVE_RECLAIM_BYTES,
        MAX_PROACTIVE_RECLAIM_STEP_BYTES,
    ) else {
        PROACTIVE_SKIPS.fetch_add(1, Relaxed);
        return None;
    };
    if super::reclaim(bytes) {
        PROACTIVE_RECLAIMS.fetch_add(1, Relaxed);
        PROACTIVE_BYTES.fetch_add(bytes, Relaxed);
        Some(bytes)
    } else {
        None
    }
}

/// `pagecache.reclaim_zero.*` counters (emitted only when `VICTORY_RECLAIM_ZERO` is on).
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !reclaim_zero() {
        return;
    }
    out.push(("pagecache.reclaim_zero.on".to_owned(), 1));
    out.push(("pagecache.reclaim_zero.proactive_reclaims".to_owned(), PROACTIVE_RECLAIMS.load(Relaxed)));
    out.push(("pagecache.reclaim_zero.proactive_bytes".to_owned(), PROACTIVE_BYTES.load(Relaxed)));
    out.push(("pagecache.reclaim_zero.proactive_skips".to_owned(), PROACTIVE_SKIPS.load(Relaxed)));
    out.push(("pagecache.reclaim_zero.file_cache_peak_bytes".to_owned(), FILE_CACHE_PEAK_BYTES.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_zero_is_default_off_and_accepts_1_on_true() {
        assert!(!parse_reclaim_zero(None));
        assert!(!parse_reclaim_zero(Some("")));
        assert!(!parse_reclaim_zero(Some("0")));
        assert!(!parse_reclaim_zero(Some("false")));
        assert!(!parse_reclaim_zero(Some("off")));
        assert!(!parse_reclaim_zero(Some("yes")));
        assert!(parse_reclaim_zero(Some("1")));
        assert!(parse_reclaim_zero(Some(" 1 ")));
        assert!(parse_reclaim_zero(Some("on")));
        assert!(parse_reclaim_zero(Some("ON")));
        assert!(parse_reclaim_zero(Some("true")));
        assert!(parse_reclaim_zero(Some(" True ")));
    }

    #[test]
    fn proactive_reclaim_never_touches_shmem_or_anon_and_respects_bounds() {
        // r200-native4k-3200 t=40 shape: 13.1 GiB file, 11.5 GiB shmem -> ~1.6 GiB file cache.
        let native4k = Memcg {
            anon: 5 << 30,
            file: 13_767_588 << 10,
            shmem: 12_081_896 << 10,
            ..Memcg::default()
        };
        assert_eq!(non_shmem_file_cache_bytes(&native4k), 1_685_692 << 10);
        // When unpressed: never reclaims.
        assert_eq!(
            fit_proactive_reclaim(&native4k, false, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            None
        );
        // When pressed: capped at MAX_PROACTIVE_RECLAIM_STEP_BYTES (256 MiB).
        assert_eq!(
            fit_proactive_reclaim(&native4k, true, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            Some(MAX_PROACTIVE_RECLAIM_STEP_BYTES)
        );
        // Small excess above reserve (< 64 MiB) is skipped to avoid futile kernel scans.
        let small = Memcg {
            anon: 6 << 30,
            file: (10 << 30) + (100 << 20),
            shmem: 10 << 30,
            ..Memcg::default()
        };
        assert_eq!(
            fit_proactive_reclaim(&small, true, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            None
        );
        // Medium excess (180 MiB - 64 MiB = 116 MiB) is clamped accurately.
        let medium = Memcg {
            anon: 6 << 30,
            file: (10 << 30) + (180 << 20),
            shmem: 10 << 30,
            ..Memcg::default()
        };
        assert_eq!(
            fit_proactive_reclaim(&medium, true, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            Some(116 << 20)
        );
        // Pure shmem/anon (file <= shmem): returns None, never touches title memory.
        let title_only = Memcg {
            anon: 7 << 30,
            file: 9 << 30,
            shmem: 10 << 30,
            ..Memcg::default()
        };
        assert_eq!(non_shmem_file_cache_bytes(&title_only), 0);
        assert_eq!(
            fit_proactive_reclaim(&title_only, true, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            None
        );
        // Unread memory.stat returns None (safe skip).
        assert_eq!(
            fit_proactive_reclaim(&Memcg::default(), true, FILE_CACHE_RESERVE_BYTES, MIN_PROACTIVE_RECLAIM_BYTES, MAX_PROACTIVE_RECLAIM_STEP_BYTES),
            None
        );
    }
}
