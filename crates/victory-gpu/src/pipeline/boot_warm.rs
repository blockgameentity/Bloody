//! Opportunistic loading-screen shader pre-warmer and `<cache>/hot-shaders.txt`
//! tracker.
//!
//! During splash/loading screens (before 3D rendering ramps up and whenever
//! [`super::async_make`] has no foreground pipeline work), a bounded low-priority
//! pool translates known hot shaders from `shaders.rpf` into the CPU SPIR-V
//! cache (`spirv-*-w32`) via [`victory_shaders::fast_cache::precompile_container`]
//! — producing zero `VkPipeline` / `libnvidia-glcore` IR bloat in `other.anon`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

/// Stop background warming this long after it started (`VICTORY_BOOT_WARM_MAX_S`).
///
/// It used to stop at presented frame 30 -- but the loading screens present
/// thousands of frames in the first second (4,154 in the first 10 s of
/// `target/loop/wb-warm2`), so every run logged `translated=0 cached=0
/// stopped_early=true` after 16-783 ms and nothing was ever pre-translated.
/// The pass already yields while a foreground compile is queued or running
/// (`async_make::foreground_busy`); a clock is all it needs besides.
///
/// Off by default (0): with 90 s it made a cold game load ~27 s slower to every
/// milestone -- lit world 90.8 s vs 63.2 s with `VICTORY_BOOT_WARM_MAX_S=0`
/// (`target/loop/all-cold1` vs `all-cold2-nowarm`, same build, fresh caches),
/// so its translations still compete with the urgent compiles despite the
/// yield. Set `VICTORY_BOOT_WARM_MAX_S=<s>` to measure it again.
const DEFAULT_MAX_S: u64 = 0;
/// Cap retained entries in `<cache>/hot-shaders.txt`.
const MAX_HOT_HASHES: usize = 16_384;
/// How often bound shader hashes are flushed to disk while running.
const FLUSH_INTERVAL: Duration = Duration::from_secs(10);
/// Pause duration while foreground pipeline compilation is busy.
const YIELD_SLEEP: Duration = Duration::from_millis(25);

/// Whether opportunistic boot warming is enabled (`VICTORY_BOOT_WARM=0` disables).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_BOOT_WARM").is_some_and(|v| v == "0"))
}

fn max_duration() -> Duration {
    static MAX: OnceLock<Duration> = OnceLock::new();
    *MAX.get_or_init(|| {
        let s = std::env::var("VICTORY_BOOT_WARM_MAX_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_MAX_S);
        Duration::from_secs(s)
    })
}

fn should_stop(elapsed: Duration, max: Duration) -> bool {
    elapsed >= max
}

pub(super) fn hot_shaders_path() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("VICTORY_HOT_SHADERS")
        && !custom.is_empty()
    {
        return Some(PathBuf::from(custom));
    }
    let cfg = victory_core::Config::load().ok()?;
    let path = cfg.cache_dir.join("hot-shaders.txt");
    victory_core::ensure_outside_repo(&path).ok()?;
    Some(path)
}

/// Extracts unique 16-hex shader hashes in first-seen lowercase order.
fn parse_hot_hashes(text: &str) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    for word in text.split(|c: char| !c.is_ascii_hexdigit()) {
        if word.len() == 16 {
            let lower = word.to_ascii_lowercase();
            if seen.insert(lower.clone()) {
                out.push(lower);
            }
        }
    }
    out
}

/// Merges the current run's bound hashes ahead of previously saved hashes,
/// deduplicating and bounding at `cap`.
fn merge_hot_hashes(current: &[String], existing_text: &str, cap: usize) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::with_capacity(current.len().min(cap));
    for h in current {
        if out.len() >= cap {
            break;
        }
        let lower = h.to_ascii_lowercase();
        if seen.insert(lower.clone()) {
            out.push(lower);
        }
    }
    for h in parse_hot_hashes(existing_text) {
        if out.len() >= cap {
            break;
        }
        if seen.insert(h.clone()) {
            out.push(h);
        }
    }
    out
}

#[derive(Default)]
struct BoundTracker {
    seen: FxHashSet<String>,
    order: Vec<String>,
    dirty: bool,
}

static BOUND: Mutex<Option<BoundTracker>> = Mutex::new(None);
static FLUSH_LOCK: Mutex<()> = Mutex::new(());

fn start_flush_thread() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("hot-shaders-flush".into())
            .spawn(|| loop {
                std::thread::sleep(FLUSH_INTERVAL);
                flush();
            });
    });
}

/// Records a bound 16-hex shader hash for persistence in `<cache>/hot-shaders.txt`.
pub(crate) fn note_bound_hash(hash: &str) {
    if !enabled() || hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return;
    }
    let lower = hash.to_ascii_lowercase();
    {
        let mut guard = BOUND.lock();
        let tracker = guard.get_or_insert_with(BoundTracker::default);
        if tracker.seen.insert(lower.clone()) {
            tracker.order.push(lower);
            tracker.dirty = true;
        }
    }
    start_flush_thread();
}

/// Atomically flushes bound shader hashes accumulated so far to `<cache>/hot-shaders.txt`.
pub fn flush() {
    let Some(path) = hot_shaders_path() else {
        return;
    };
    let snapshot = {
        let mut guard = BOUND.lock();
        let Some(tracker) = guard.as_mut() else {
            return;
        };
        if !tracker.dirty || tracker.order.is_empty() {
            return;
        }
        tracker.dirty = false;
        tracker.order.clone()
    };
    flush_to_path(&path, &snapshot);
}

fn flush_to_path(path: &Path, current: &[String]) {
    if current.is_empty() {
        return;
    }
    let _serial = FLUSH_LOCK.lock();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let existing = std::fs::read_to_string(path).unwrap_or_default();
    let merged = merge_hot_hashes(current, &existing, MAX_HOT_HASHES);
    let mut body = String::with_capacity(merged.len() * 17);
    for h in &merged {
        body.push_str(h);
        body.push('\n');
    }
    let tmp = path.with_extension(format!("txt.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Starts opportunistic CPU pre-warming of `<cache>/hot-shaders.txt` from
/// `archive` (`shaders.rpf`) on a low-priority background pool.
pub(crate) fn start(archive: PathBuf) {
    if !enabled() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("boot-warm".into())
            .spawn(move || run_warm(archive));
    });
}

/// Whether the warmer also queues compute pipelines (`VICTORY_PRIME_COMPUTE=0`
/// keeps it to translations, the old behaviour).
fn prime_compute() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PRIME_COMPUTE").is_some_and(|v| v == "0"))
}

/// Default cap on compute pipelines eagerly primed at boot (`VICTORY_PRIME_COMPUTE_MAX`;
/// `0` = uncapped; `256` restores Wave 20-D; `VICTORY_PRIME_COMPUTE=0` disables priming).
///
/// `w242` showed that capping at `256` against `706` hot candidates caused compute waits to
/// jump from `40` (`w241`, uncapped) to `407` (`325` during boot before cold eviction even
/// ran) while saving only 6 live compute pipelines (`650 -> 644`). Unused primed computes
/// are evicted automatically by `cold_evict`'s never-bound policy (`150` frames / `10 s`).
const DEFAULT_PRIME_COMPUTE_MAX: usize = 1024;

fn prime_compute_max_from(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_PRIME_COMPUTE_MAX,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_PRIME_COMPUTE_MAX),
    }
}

#[inline]
fn prime_compute_limit(candidates: usize, max_prime: usize) -> usize {
    if max_prime == 0 {
        candidates
    } else {
        max_prime.min(candidates)
    }
}

fn prime_compute_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = std::env::var("VICTORY_PRIME_COMPUTE_MAX").ok();
        prime_compute_max_from(raw.as_deref())
    })
}

/// Rank for selecting which hot compute pipelines to prime first:
/// `(waited_book_missing, waited_rank, hot_order)`.
fn prime_rank(
    hash: &str,
    waited: &std::collections::HashMap<String, usize>,
    hot_order: &rustc_hash::FxHashMap<String, usize>,
) -> (bool, usize, usize) {
    match waited.get(hash) {
        Some(&w) => (false, w, hot_order.get(hash).copied().unwrap_or(usize::MAX)),
        None => (true, usize::MAX, hot_order.get(hash).copied().unwrap_or(usize::MAX)),
    }
}

/// Queues the Vulkan pipeline of the hottest compute programs among `jobs`
/// (`compute::prime`), ranked by `waited-pipelines.txt` then `hot-shaders.txt`
/// order and bounded by `VICTORY_PRIME_COMPUTE_MAX` (default 1024; `0` = uncapped)
/// so unused compute pipelines do not fill driver host memory at boot.
fn prime_hot_compute(
    jobs: &[victory_shaders::sources::Source<'_>],
    wanted: &FxHashSet<String>,
    hot_order: &rustc_hash::FxHashMap<String, usize>,
) {
    if !prime_compute() {
        return;
    }
    let v3_on = super::store_prefetch::boot_fast_v2::v3::enabled();
    let mut deferred_ms = 0u64;
    if v3_on {
        let wait_began = Instant::now();
        while super::store_prefetch::boot_fast_v2::v3::should_wait_for_first_present(
            crate::queue::frame_count(),
            wait_began.elapsed(),
        ) {
            if super::bg_world::world_now() {
                return;
            }
            std::thread::sleep(super::store_prefetch::boot_fast_v2::v3::FIRST_PRESENT_POLL);
        }
        deferred_ms = wait_began.elapsed().as_millis() as u64;
    }
    let waited = victory_core::Config::load()
        .ok()
        .and_then(|cfg| std::fs::read_to_string(cfg.cache_dir.join(super::waited_book::FILE)).ok())
        .map(|text| super::waited_book::parse_compute(&text))
        .unwrap_or_default();
    let explicit_max = std::env::var("VICTORY_PRIME_COMPUTE_MAX")
        .ok()
        .is_some_and(|v| !v.trim().is_empty());
    let max_prime = if v3_on && !explicit_max {
        super::store_prefetch::boot_fast_v2::v3::prime_max()
    } else {
        prime_compute_max()
    };
    let began = Instant::now();
    let rt_enabled = super::pc_graphics::raytracing_enabled();
    let (mut candidates, scan_workers): (Vec<((bool, usize, usize), usize)>, usize) = if v3_on {
        super::store_prefetch::boot_fast_v2::v3::prime_candidates_v3(
            jobs, wanted, &waited, hot_order, rt_enabled, prime_rank,
        )
    } else {
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for (idx, job) in jobs.iter().enumerate() {
            let Some(bytes) = job.bytes() else { continue };
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            if wanted.contains(&hash)
                && seen.insert(hash.clone())
                && (rt_enabled
                    || !victory_shaders::names::name_of(&hash)
                        .is_some_and(|name| super::pc_graphics::is_skipped_when_rt_off(&name)))
                && super::compute::is_compute_container(&bytes)
            {
                out.push((prime_rank(&hash, &waited, hot_order), idx));
            }
        }
        (out, 1)
    };
    let scan_ms = began.elapsed().as_millis() as u64;
    if v3_on {
        super::store_prefetch::boot_fast_v2::v3::note_prime_scan(scan_ms, deferred_ms, scan_workers);
    }
    candidates.sort_unstable_by_key(|&(rank, idx)| (rank, idx));
    let total_candidates = candidates.len();
    let limit = prime_compute_limit(total_candidates, max_prime);
    // Complete the queues before any worker pops, so priority decides the order.
    let _hold = super::async_make::hold_compute();
    let mut primed = 0usize;
    for &(_, idx) in candidates.iter().take(limit) {
        if let Some(bytes) = jobs[idx].bytes()
            && super::compute::prime(&bytes)
        {
            primed += 1;
        }
    }
    tracing::info!(
        primed,
        candidates = total_candidates,
        max_prime,
        v3 = v3_on,
        scan_workers,
        deferred_ms,
        ms = began.elapsed().as_millis() as u64,
        "boot warmer queued the hot compute pipelines"
    );
}

/// The device publishes its wave width after the float controls and SPIR-V
/// features. Starting earlier translates into the unqualified cache directory.
pub(super) fn wait_for_device_settings() -> bool {
    let deadline = Instant::now() + Duration::from_secs(10);
    while victory_shader::emit::host_max_wave() == 0 || !victory_shader::float_mode::float_controls_stated() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    true
}

fn run_warm(archive: PathBuf) {
    let started = Instant::now();
    let Some(hot_path) = hot_shaders_path() else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(&hot_path) else {
        return;
    };
    let hot_list = parse_hot_hashes(&text);
    let hot_order: rustc_hash::FxHashMap<String, usize> = hot_list
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), i))
        .collect();
    let wanted: FxHashSet<String> = hot_list.into_iter().collect();
    if wanted.is_empty() || !wait_for_device_settings() {
        return;
    }
    // Ensure `spirv-*-w32` (matching `host_max_wave`) is initialized and writable.
    if victory_shaders::fast_cache::spirv_cache_dir().is_none() {
        return;
    }
    let Ok(file) = std::fs::File::open(&archive) else {
        return;
    };
    // SAFETY: `archive` is the title's static `shaders.rpf` asset file.
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else {
        return;
    };
    let jobs = victory_shaders::sources::sources(&map);
    if jobs.is_empty() {
        return;
    }
    prime_hot_compute(&jobs, &wanted, &hot_order);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(4, 8)
        .min(jobs.len());
    let began = Instant::now();
    let next = AtomicUsize::new(0);
    let done = Mutex::new(FxHashSet::default());
    // [translated, already_cached, stopped_early]
    let counts = [const { AtomicUsize::new(0) }; 3];

    std::thread::scope(|s| {
        for worker_idx in 0..threads {
            let _ = std::thread::Builder::new()
                .name(format!("boot-warm-{worker_idx}"))
                .spawn_scoped(s, || {
                    victory_core::topology::pin_background_worker();
                    super::async_make::set_idle_priority();
                    loop {
                        if should_stop(started.elapsed(), max_duration()) {
                            counts[2].fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                        while super::async_make::graphics_busy() {
                            if should_stop(started.elapsed(), max_duration()) {
                                counts[2].fetch_add(1, Ordering::Relaxed);
                                return;
                            }
                            std::thread::sleep(YIELD_SLEEP);
                        }
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(idx) else {
                            break;
                        };
                        let Some(bytes) = job.bytes() else {
                            continue;
                        };
                        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
                        if !wanted.contains(&hash) || !done.lock().insert(hash.clone()) {
                            continue;
                        }
                        if !super::pc_graphics::raytracing_enabled()
                            && victory_shaders::names::name_of(&hash)
                                .is_some_and(|name| super::pc_graphics::is_skipped_when_rt_off(&name))
                        {
                            continue;
                        }
                        if victory_shaders::fast_cache::is_cached(&hash) {
                            counts[1].fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        match victory_shaders::fast_cache::precompile_container(&bytes) {
                            Ok(true) => counts[1].fetch_add(1, Ordering::Relaxed),
                            Ok(false) => counts[0].fetch_add(1, Ordering::Relaxed),
                            Err(_) => 0,
                        };
                        victory_core::arena::trim_thread_soon();
                    }
                });
        }
    });

    crate::host_os::release_mapped_pages(&map);
    drop(map);
    victory_core::arena::trim();
    tracing::info!(
        wanted = wanted.len(),
        translated = counts[0].load(Ordering::Relaxed),
        cached = counts[1].load(Ordering::Relaxed),
        stopped_early = counts[2].load(Ordering::Relaxed) > 0,
        threads,
        ms = began.elapsed().as_millis() as u64,
        "boot shader pre-warmer finished"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_merge_hot_hashes_deduplicates_prioritizes_current_and_caps() {
        let _serial = crate::test_serial::lock();
        let parsed = parse_hot_hashes("ABCD1234abcd1234 bad\n# comment\n1111222233334444 abcd1234abcd1234\n");
        assert_eq!(parsed, vec!["abcd1234abcd1234", "1111222233334444"]);

        let merged = merge_hot_hashes(
            &["FFFFFFFF00000000".into(), "1111222233334444".into()],
            "aaaa1111bbbb2222\n1111222233334444\ncccc3333dddd4444\n",
            3,
        );
        assert_eq!(
            merged,
            vec!["ffffffff00000000", "1111222233334444", "aaaa1111bbbb2222"]
        );
    }

    #[test]
    fn flush_to_path_merges_and_persists_atomically() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!("victory-boot-warm-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("hot-shaders.txt");
        std::fs::write(&path, "aaaa000000000001\n").expect("seed existing");

        flush_to_path(&path, &["bbbb000000000002".into()]);
        let saved = std::fs::read_to_string(&path).expect("read back");
        assert_eq!(parse_hot_hashes(&saved), vec!["bbbb000000000002", "aaaa000000000001"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_gate_is_a_clock_not_a_frame_count() {
        let _serial = crate::test_serial::lock();
        let max = Duration::from_secs(90);
        assert!(!should_stop(Duration::ZERO, max));
        assert!(!should_stop(Duration::from_secs(89), max));
        assert!(should_stop(max, max));
    }

    #[test]
    fn prime_compute_cap_and_rank_order() {
        assert_eq!(DEFAULT_PRIME_COMPUTE_MAX, 1024);
        assert_eq!(prime_compute_max_from(None), DEFAULT_PRIME_COMPUTE_MAX);
        assert_eq!(prime_compute_max_from(Some("")), DEFAULT_PRIME_COMPUTE_MAX);
        assert_eq!(prime_compute_max_from(Some("bogus")), DEFAULT_PRIME_COMPUTE_MAX);
        assert_eq!(prime_compute_max_from(Some("0")), 0);
        assert_eq!(prime_compute_max_from(Some(" 512 ")), 512);
        assert_eq!(prime_compute_limit(706, 1024), 706);
        assert_eq!(prime_compute_limit(1500, 1024), 1024);
        assert_eq!(prime_compute_limit(1500, 0), 1500);
        assert_eq!(prime_compute_limit(706, 256), 256);

        let mut waited = std::collections::HashMap::new();
        waited.insert("w1".to_owned(), 1);
        waited.insert("w0".to_owned(), 0);
        let mut hot = rustc_hash::FxHashMap::default();
        hot.insert("h0".to_owned(), 0);
        hot.insert("h1".to_owned(), 1);
        hot.insert("w1".to_owned(), 99);

        let mut items = ["h1", "w1", "h0", "w0"];
        items.sort_by_key(|h| prime_rank(h, &waited, &hot));
        assert_eq!(items, ["w0", "w1", "h0", "h1"]);
    }
}
