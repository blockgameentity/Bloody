//! Non-blocking background shader precompilation worker for `victory run`.
//!
//! Runs on low-priority (`SCHED_IDLE` on Linux, pinned to background/E-cores)
//! worker threads. `SCHED_IDLE` alone keeps them off any CPU another thread
//! wants, so they no longer also wait for the foreground to go quiet: during a
//! game load the pipeline queues are never empty and frame p99 is far over
//! budget, and that wait held the precompiler at ~600 of 26,503 for a whole
//! load (`VICTORY_BG_PRECOMPILE_YIELD=1` brings the wait back).
//!
//! Progress is published lock-free to [`super::precompile_status::global`] so
//! the windowed overlay HUD (`apps/victory/src/hud.rs`) displays
//! `"Precompiling X of Y shaders | Z%"` in the bottom-right corner and hides
//! automatically once `done == total`.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

use super::precompile_status::{self, PrecompileStatus};

/// Sleep interval while yielding to foreground pipeline compiles or heavy frames.
const YIELD_SLEEP: Duration = Duration::from_millis(25);
/// Maximum wait for Vulkan device init to publish `host_max_wave()`.
const WAVE_WAIT_LIMIT: Duration = Duration::from_secs(30);
/// Periodic allocator trim cadence (in translated shaders) to keep RSS bounded.
const TRIM_EVERY: usize = 128;

/// Evaluates whether background precompilation should run given the
/// `VICTORY_BG_PRECOMPILE` env override and whether this run is windowed.
///
/// - Windowed (`VICTORY_HEADLESS` unset): enabled by default unless `=0`.
/// - Headless (`VICTORY_HEADLESS` set): disabled by default unless `=1`.
pub fn enabled_with(env_override: Option<&str>, windowed: bool) -> bool {
    match env_override.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => windowed,
    }
}

/// Whether background shader precompilation is enabled for this run.
pub fn enabled(windowed: bool) -> bool {
    let val = std::env::var("VICTORY_BG_PRECOMPILE").ok();
    enabled_with(val.as_deref(), windowed)
}

/// Worker thread count (conservative by default to avoid starving gameplay or
/// inflating allocator RSS; overridable via `VICTORY_BG_PRECOMPILE_THREADS`).
fn worker_count(job_count: usize) -> usize {
    if let Some(n) = std::env::var("VICTORY_BG_PRECOMPILE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n.min(job_count.max(1));
    }
    let avail = std::thread::available_parallelism().map_or(4, |n| n.get());
    super::bg_policy::default_threads(avail).min(job_count.max(1))
}

fn set_idle_priority() {
    crate::host_os::idle_priority();
}

/// Spawns the non-blocking background precompilation coordinator thread for
/// `archive` (`shaders.rpf`) if enabled. Safe to call once per process.
pub fn start(archive: PathBuf, windowed: bool) {
    if !enabled(windowed) {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("bg-precompile".into())
            .spawn(move || run_precompile(archive, precompile_status::global()));
    });
}

/// Signals background precompilation threads to exit cleanly.
pub fn stop() {
    precompile_status::request_stop();
}

fn wait_for_wave_width(status: &PrecompileStatus) -> bool {
    let deadline = Instant::now() + WAVE_WAIT_LIMIT;
    // The device's float controls key the translations too (`victory_shader::float_mode`).
    while victory_shader::emit::host_max_wave() == 0 || !victory_shader::float_mode::float_controls_stated() {
        if status.stop_requested() || Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    true
}

/// Whether workers wait for the foreground to go quiet (`VICTORY_BG_PRECOMPILE_YIELD=1`).
fn yields() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BG_PRECOMPILE_YIELD").is_some_and(|v| v == "1"))
}

/// Progress line cadence, in containers translated or refused.
const LOG_EVERY: usize = 500;

fn yield_if_busy(status: &PrecompileStatus) -> bool {
    while yields() && (super::async_make::foreground_busy() || super::async_make::p99_exceeds_budget()) {
        if status.stop_requested() {
            return false;
        }
        std::thread::sleep(YIELD_SLEEP);
    }
    !status.stop_requested()
}

/// Only book mode has a closed set of work. Auto may still need the rest
/// of the archive even when every previously bound shader is cached.
fn book_is_warm(
    policy: super::bg_policy::Policy,
    book: &FxHashSet<String>,
    cached: impl FnMut(&str) -> bool,
) -> bool {
    policy == super::bg_policy::Policy::Book && book.iter().map(String::as_str).all(cached)
}

fn run_precompile(archive: PathBuf, status: &PrecompileStatus) {
    set_idle_priority();
    victory_core::topology::pin_background_worker();

    if !wait_for_wave_width(status) {
        return;
    }
    if victory_shaders::fast_cache::spirv_cache_dir().is_none() {
        return;
    }
    let policy = super::bg_policy::policy();
    let all = policy == super::bg_policy::Policy::All;
    let book = if all { Default::default() } else { super::bg_policy::load_book() };
    // Check the device-specific cache before mapping or decompressing the
    // archive and before publishing progress to the HUD.
    if book_is_warm(policy, &book, victory_shaders::fast_cache::is_cached) {
        tracing::info!(cached = book.len(), "background shader precompilation skipped: warm book fully cached");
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

    let total = jobs.len() as u64;
    status.begin(total);
    let threads = worker_count(jobs.len());
    let began = Instant::now();
    let next = AtomicUsize::new(0);
    // Containers translated or refused (cache hits and duplicates are not counted).
    let done = AtomicUsize::new(0);
    let seen = Mutex::new(FxHashSet::default());
    // [translated, already_cached, refused, duplicate_or_corrupt, left_out_by_policy, deferred]
    let counts = [const { AtomicUsize::new(0) }; 6];
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let spec_possible = super::bg_policy::speculation_possible(policy, cores);
    // Non-book containers (job indexes) waiting for `speculation_now_live`.
    let deferred = Mutex::new(Vec::<usize>::new());

    tracing::info!(
        total,
        threads,
        policy = ?policy,
        book = book.len(),
        speculative = spec_possible,
        archive = %archive.display(),
        "background shader precompilation started"
    );

    std::thread::scope(|s| {
        let (next, done, seen, counts, jobs) = (&next, &done, &seen, &counts, &jobs);
        let (book, deferred) = (&book, &deferred);
        for worker_idx in 0..threads {
            let _ = std::thread::Builder::new()
                .name(format!("bg-precompile-{worker_idx}"))
                .spawn_scoped(s, move || {
                    set_idle_priority();
                    victory_core::topology::pin_background_worker();
                    loop {
                        if !super::bg_world::park_in_world(worker_idx, &|| status.stop_requested()) {
                            break;
                        }
                        // `VICTORY_BG_PRECOMPILE_HOT=1`: a container a bind waits for first.
                        if super::hot_translate::serve_one() {
                            continue;
                        }
                        let mut from_deferred = false;
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let idx = if idx < jobs.len() {
                            idx
                        } else if let Some(i) = deferred.lock().pop() {
                            from_deferred = true;
                            i
                        } else {
                            break;
                        };
                        if from_deferred {
                            // Only after the books: wait for a quiet, roomy machine.
                            while !super::bg_policy::speculation_now_live(policy) {
                                if status.stop_requested() {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(250));
                            }
                        }
                        let Some(job) = jobs.get(idx) else {
                            break;
                        };
                        let Some(bytes) = job.bytes() else {
                            counts[3].fetch_add(1, Ordering::Relaxed);
                            status.advance(1);
                            continue;
                        };
                        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
                        if !seen.lock().insert(hash.clone()) {
                            counts[3].fetch_add(1, Ordering::Relaxed);
                            status.advance(1);
                            continue;
                        }
                        if !all && !from_deferred && !book.contains(&hash) {
                            seen.lock().remove(&hash);
                            if spec_possible {
                                counts[5].fetch_add(1, Ordering::Relaxed);
                                deferred.lock().push(idx);
                            } else {
                                counts[4].fetch_add(1, Ordering::Relaxed);
                                status.advance(1);
                            }
                            continue;
                        }
                        // Fast path: skip already-cached entries immediately without
                        // yielding or decompressing, counting them toward `done`.
                        if victory_shaders::fast_cache::is_cached(&hash) {
                            counts[1].fetch_add(1, Ordering::Relaxed);
                            status.advance(1);
                            continue;
                        }
                        if !yield_if_busy(status) {
                            break;
                        }
                        match victory_shaders::fast_cache::precompile_container(&bytes) {
                            Ok(true) => {
                                counts[1].fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(false) => {
                                let n = counts[0].fetch_add(1, Ordering::Relaxed) + 1;
                                if n.is_multiple_of(TRIM_EVERY) {
                                    victory_core::arena::trim();
                                } else {
                                    victory_core::arena::trim_thread_soon();
                                }
                            }
                            Err(_) => {
                                counts[2].fetch_add(1, Ordering::Relaxed);
                                victory_core::arena::trim_thread_soon();
                            }
                        }
                        status.advance(1);
                        let handled = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if handled.is_multiple_of(LOG_EVERY) {
                            tracing::info!(
                                handled,
                                total,
                                translated = counts[0].load(Ordering::Relaxed),
                                refused = counts[2].load(Ordering::Relaxed),
                                s = began.elapsed().as_secs(),
                                "background shader precompilation progress"
                            );
                        }
                    }
                });
        }
    });

    status.finish();
    crate::host_os::release_mapped_pages(&map);
    drop(map);
    victory_core::arena::trim();

    tracing::info!(
        total,
        translated = counts[0].load(Ordering::Relaxed),
        cached = counts[1].load(Ordering::Relaxed),
        refused = counts[2].load(Ordering::Relaxed),
        skipped = counts[3].load(Ordering::Relaxed),
        left_out_by_policy = counts[4].load(Ordering::Relaxed),
        deferred = counts[5].load(Ordering::Relaxed),
        stopped_early = status.stop_requested(),
        threads,
        ms = began.elapsed().as_millis() as u64,
        "background shader precompilation finished"
    );
}

#[cfg(test)]
mod tests {
    use super::enabled_with;

    #[test]
    fn a_warm_book_skips_the_archive_only_for_book_policy() {
        use super::super::bg_policy::Policy;
        let book = ["cached".into(), "other".into()].into_iter().collect();
        assert!(super::book_is_warm(Policy::Book, &book, |_| true));
        assert!(!super::book_is_warm(Policy::Book, &book, |h| h == "cached"));
        assert!(super::book_is_warm(Policy::Book, &Default::default(), |_| unreachable!()));
        for policy in [Policy::All, Policy::Auto] {
            assert!(!super::book_is_warm(policy, &book, |_| unreachable!()));
        }
    }

    #[test]
    fn enabled_policy_defaults_on_for_windowed_and_off_for_headless() {
        let _serial = crate::test_serial::lock();
        assert!(enabled_with(None, true));
        assert!(!enabled_with(None, false));
        assert!(!enabled_with(Some("0"), true));
        assert!(!enabled_with(Some("0"), false));
        assert!(enabled_with(Some("1"), true));
        assert!(enabled_with(Some("1"), false));
        assert!(enabled_with(Some(" 1 "), false));
    }
}
