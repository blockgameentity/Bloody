//! The run's `VkPipelineCache`, kept on disk (`docs/vulkan-dynamic-state.md`,
//! step 7).
//!
//! `make()` used to create every pipeline against a null cache, so the driver's
//! half of a compile was lost with the process unless the driver kept its own
//! (NVIDIA does, under `~/.cache/nvidia`, which is why a warm run looks cheap
//! and a cold one does not). With this the pipelines this backend made survive
//! in a file of ours, keyed on the adapter and the driver, and a run with the
//! driver's cache cold or off still starts warm.
//!
//! The run is killed as often as it exits, so the file is written while the run
//! goes: at most once a second, by whichever thread made a pipeline.
//! `VICTORY_PIPELINE_CACHE=0` makes pipelines against no cache, the old way.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::cache::{self, Cache, Prefetch};
use victory_vulkan::device::Device;

/// The graphics pipeline cache, opened on first use against the device.
static CACHE: OnceLock<Option<Cache>> = OnceLock::new();

/// Separate `VkPipelineCache` for compute pipelines so a multi-second giant
/// compute compile (`e72257eabafce4b8`) never locks the graphics cache mutex
/// inside `libnvidia-glcore` and starves 400+ world graphics pipelines.
static COMPUTE_CACHE: OnceLock<Option<Cache>> = OnceLock::new();

static GRAPHICS_PREFETCH: Mutex<Option<Prefetch>> = Mutex::new(None);
static COMPUTE_PREFETCH: Mutex<Option<Prefetch>> = Mutex::new(None);

/// Starts reading `pipeline.cache` and `compute/pipeline.cache` on background
/// threads at startup so they finish before device/pipeline initialization.
pub fn prefetch() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        // `VICTORY_PIPELINE_STORE=binary` reads no cache file at boot; on a
        // device without the extension `cache()` still opens one, unprefetched.
        if !wanted() || victory_vulkan::pipeline_binary::binary_wanted() {
            return;
        }
        super::vk_cache_term::install();
        let Some(dir) = directory() else {
            return;
        };
        super::vk_cache_rotate::rotate_if_big(&dir);
        if CACHE.get().is_none() {
            *GRAPHICS_PREFETCH.lock() = Some(cache::prefetch_async(&dir));
        }
        if COMPUTE_CACHE.get().is_none() {
            *COMPUTE_PREFETCH.lock() = Some(cache::prefetch_async(&dir.join("compute")));
        }
    });
}

/// When it was last written, and how many times.
/// (Started, and how long that write took.)
static LAST_SAVE: Mutex<Option<(Instant, Duration)>> = Mutex::new(None);
static SAVES: AtomicU64 = AtomicU64::new(0);

/// Where the file lives: `VICTORY_PIPELINE_CACHE_DIR`, else `<cache>/vulkan-pipelines`
/// of the configuration (the folder the shader translations use too).
pub(super) fn directory() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("VICTORY_PIPELINE_CACHE_DIR") {
        return Some(PathBuf::from(custom));
    }
    victory_core::Config::load().ok()?.cache_subdir("vulkan-pipelines").ok()
}

fn wanted() -> bool {
    !std::env::var_os("VICTORY_PIPELINE_CACHE").is_some_and(|v| v == "0")
}

/// The cache pipelines are created against, `None` (no cache: pass the null
/// handle) when there is none to use.
pub fn cache(device: &Device) -> Option<&'static Cache> {
    CACHE
        .get_or_init(|| {
            if !wanted() || victory_vulkan::pipeline_binary::active(device) {
                return None;
            }
            if let Some(dir) = directory() {
                super::vk_cache_rotate::rotate_if_big(&dir);
            }
            let prefetch = GRAPHICS_PREFETCH.lock().take();
            let opened = match directory() {
                Some(directory) => Cache::open_with_prefetch(device, &directory, prefetch),
                None => Cache::none(device),
            };
            match opened {
                Ok(cache) => {
                    tracing::info!(
                        from_disk = cache.from_disk(),
                        bytes = cache.loaded(),
                        path = ?cache.path(),
                        "the pipeline cache"
                    );
                    Some(cache)
                }
                Err(e) => {
                    tracing::warn!(%e, "no pipeline cache");
                    None
                }
            }
        })
        .as_ref()
}

/// Whether a write is already scheduled for when the cooldown is up.
static SCHEDULED: AtomicBool = AtomicBool::new(false);
static COMPUTE_SCHEDULED: AtomicBool = AtomicBool::new(false);
static LAST_COMPUTE_SAVE: Mutex<Option<(Instant, Duration)>> = Mutex::new(None);
/// Serializes graphics and compute `vkGetPipelineCacheData` reads so two
/// multi-hundred-MiB cache buffers are never live in memory at once.
static SAVE_LOCK: Mutex<()> = Mutex::new(());

/// A pipeline was made since the last write began (see [`schedule_save`]).
static DIRTY: AtomicBool = AtomicBool::new(false);
static COMPUTE_DIRTY: AtomicBool = AtomicBool::new(false);

/// How long to sleep before the next write: the larger of `min_gap` and 20x
/// the last write's cost, counted from when that write ended; one second when
/// there was none or the gap is already over (so a burst coalesces).
pub(crate) fn save_wait(last: Option<(Duration, Duration)>, min_gap: Duration) -> Duration {
    last.and_then(|(since, cost)| min_gap.max(cost * 20).checked_sub(since))
        .unwrap_or(Duration::from_secs(1))
}

fn schedule_save(
    cache: &'static Cache,
    scheduled: &'static AtomicBool,
    dirty: &'static AtomicBool,
    last_save: &'static Mutex<Option<(Instant, Duration)>>,
    min_gap: Duration,
    thread_name: &'static str,
    count_saves: bool,
) {
    dirty.store(true, Ordering::Release);
    if scheduled.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name(thread_name.into())
        .spawn(move || {
            loop {
                let wait = save_wait(last_save.lock().map(|(at, cost)| (at.elapsed(), cost)), min_gap);
                std::thread::sleep(wait);
                // Cleared *before* the data is read: a pipeline made while
                // this write runs sets it again and earns another write. It
                // used to be lost when it was the run's last (the run is
                // ended with a signal, so nothing wrote it afterwards).
                dirty.store(false, Ordering::Release);
                let _save_guard = SAVE_LOCK.lock();
                let began = Instant::now();
                let result = cache.save();
                drop(_save_guard);
                victory_core::arena::trim();
                if matches!(result, Ok(true)) {
                    *last_save.lock() = Some((Instant::now(), began.elapsed()));
                    if count_saves {
                        SAVES.fetch_add(1, Ordering::Relaxed);
                    }
                } else if let Err(e) = result && count_saves {
                    tracing::warn!(%e, "the pipeline cache was not written");
                }
                scheduled.store(false, Ordering::Release);
                // A made-meanwhile pipeline: take the schedule back and go
                // round, unless a bind already started a new writer.
                if !dirty.load(Ordering::Acquire) || scheduled.swap(true, Ordering::AcqRel) {
                    break;
                }
            }
        });
}

/// Writes both caches now, on the calling thread (what a clean stop does).
pub(crate) fn flush_all() {
    for cache in [CACHE.get(), COMPUTE_CACHE.get()].into_iter().flatten().flatten() {
        let _guard = SAVE_LOCK.lock();
        if let Err(e) = cache.save() {
            tracing::warn!(%e, "the pipeline cache was not written at exit");
        }
    }
}

/// Schedules a background write of the graphics pipeline cache so compiler
/// workers never stall on `vkGetPipelineCacheData`.
pub(crate) fn save_soon() {
    let Some(Some(cache)) = CACHE.get() else {
        return;
    };
    schedule_save(
        cache,
        &SCHEDULED,
        &DIRTY,
        &LAST_SAVE,
        Duration::from_secs(10),
        "pipeline-cache-save",
        true,
    );
}

/// Separate `VkPipelineCache` for compute pipelines (stored under
/// `vulkan-pipelines-compute/` so it never contends with graphics compiles).
pub fn compute_cache(device: &Device) -> Option<&'static Cache> {
    COMPUTE_CACHE
        .get_or_init(|| {
            if !wanted() || victory_vulkan::pipeline_binary::active(device) {
                return None;
            }
            if let Some(dir) = directory() {
                super::vk_cache_rotate::rotate_if_big(&dir);
            }
            let dir = directory().map(|d| d.join("compute"));
            let prefetch = COMPUTE_PREFETCH.lock().take();
            let opened = match dir {
                Some(directory) => Cache::open_with_prefetch(device, &directory, prefetch),
                None => Cache::none(device),
            };
            match opened {
                Ok(cache) => {
                    tracing::info!(
                        from_disk = cache.from_disk(),
                        bytes = cache.loaded(),
                        path = ?cache.path(),
                        "the compute pipeline cache"
                    );
                    Some(cache)
                }
                Err(e) => {
                    tracing::warn!(%e, "no compute pipeline cache");
                    None
                }
            }
        })
        .as_ref()
}

/// Set by an offline warm that writes the compute cache on its own
/// checkpoints: the spaced writer then stays out of the way (each write is
/// ~1.1 GB of I/O with the merge).
static COMPUTE_BY_CALLER: AtomicBool = AtomicBool::new(false);

/// The caller writes the compute cache itself from now on (an offline warm).
pub fn compute_saves_by_caller() {
    COMPUTE_BY_CALLER.store(true, Ordering::Release);
}

/// Least time between two writes of the compute cache (20x the last write
/// when that is longer). The file is ~570 MB and a merge-on-save reads it
/// back first, so one write costs ~1.1 GB of I/O: every 10 s during a
/// giant-heavy load was tens of GB an hour.
pub(crate) const COMPUTE_SAVE_GAP: Duration = Duration::from_secs(120);

/// Saves the compute pipeline cache on a detached background thread so a
/// worker never blocks on `vkGetPipelineCacheData`.
pub(crate) fn save_compute_soon() {
    if COMPUTE_BY_CALLER.load(Ordering::Acquire) {
        return;
    }
    let Some(Some(cache)) = COMPUTE_CACHE.get() else {
        return;
    };
    schedule_save(
        cache,
        &COMPUTE_SCHEDULED,
        &COMPUTE_DIRTY,
        &LAST_COMPUTE_SAVE,
        COMPUTE_SAVE_GAP,
        "compute-cache-save",
        false,
    );
}


/// How many times the file has been written.
pub(crate) fn saves() -> u64 {
    SAVES.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAP: Duration = Duration::from_secs(10);

    #[test]
    fn the_first_write_and_an_overdue_one_wait_a_second() {
        let _serial = crate::test_serial::lock();
        assert_eq!(save_wait(None, GAP), Duration::from_secs(1));
        assert_eq!(save_wait(Some((Duration::from_secs(30), Duration::from_millis(50))), GAP), Duration::from_secs(1));
    }

    #[test]
    fn spacing_is_the_larger_of_the_gap_and_twenty_write_costs() {
        let _serial = crate::test_serial::lock();
        // Cheap write 4 s ago: the 10 s floor leaves 6 s.
        assert_eq!(save_wait(Some((Duration::from_secs(4), Duration::from_millis(100))), GAP), Duration::from_secs(6));
        // A 2 s write: 40 s spacing, 4 s ago leaves 36 s.
        assert_eq!(save_wait(Some((Duration::from_secs(4), Duration::from_secs(2))), GAP), Duration::from_secs(36));
    }

    /// The ~570 MB compute cache: a burst of giants finishing one after
    /// another is written at most once per 120 s (gwarm-2 wrote it once per
    /// giant, 50 GB in 14 min), longer when one write is slow.
    #[test]
    fn the_compute_cache_is_written_at_most_every_two_minutes() {
        let _serial = crate::test_serial::lock();
        let wait = |since: u64, cost_ms: u64| {
            save_wait(Some((Duration::from_secs(since), Duration::from_millis(cost_ms))), COMPUTE_SAVE_GAP)
        };
        assert_eq!(wait(1, 3000), Duration::from_secs(119));
        assert_eq!(wait(30, 3000), Duration::from_secs(90));
        assert_eq!(wait(30, 10_000), Duration::from_secs(170));
        // A whole giant compile (~20-60 s) later the gap is still not over.
        assert!(wait(60, 3000) >= Duration::from_secs(60));
    }


    /// A pipeline made while a write runs (or after the last write was
    /// scheduled) is not lost: the writer goes round again.
    #[test]
    fn a_made_during_a_write_earns_another_write() {
        let _serial = crate::test_serial::lock();
        use std::sync::atomic::AtomicUsize;
        static DIRTY_T: AtomicBool = AtomicBool::new(false);
        static SCHED_T: AtomicBool = AtomicBool::new(false);
        static WRITES: AtomicUsize = AtomicUsize::new(0);
        // The writer's loop tail, as in `schedule_save`, with the "write" in the middle.
        let round = || {
            DIRTY_T.store(false, Ordering::Release);
            let n = WRITES.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                DIRTY_T.store(true, Ordering::Release); // made during the write
            }
            SCHED_T.store(false, Ordering::Release);
            !(!DIRTY_T.load(Ordering::Acquire) || SCHED_T.swap(true, Ordering::AcqRel))
        };
        SCHED_T.store(true, Ordering::Release);
        assert!(round(), "dirty after the write: go round");
        assert!(!round(), "clean: stop");
        assert_eq!(WRITES.load(Ordering::SeqCst), 2);
    }
}
