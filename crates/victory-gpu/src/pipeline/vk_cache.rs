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
        if !wanted() {
            return;
        }
        let Some(dir) = directory() else {
            return;
        };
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
fn directory() -> Option<PathBuf> {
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
            if !wanted() {
                return None;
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

fn schedule_save(
    cache: &'static Cache,
    scheduled: &'static AtomicBool,
    last_save: &'static Mutex<Option<(Instant, Duration)>>,
    min_gap: Duration,
    thread_name: &'static str,
    count_saves: bool,
) {
    if scheduled.swap(true, Ordering::AcqRel) {
        return;
    }
    let wait = {
        let last = last_save.lock();
        let gap = |cost: Duration| min_gap.max(cost * 20);
        last.and_then(|(at, cost)| gap(cost).checked_sub(at.elapsed()))
            .unwrap_or(Duration::from_secs(1))
    };
    let _ = std::thread::Builder::new()
        .name(thread_name.into())
        .spawn(move || {
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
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
        });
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
            if !wanted() {
                return None;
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

/// Saves the compute pipeline cache on a detached background thread so a
/// worker never blocks on `vkGetPipelineCacheData`.
pub(crate) fn save_compute_soon() {
    let Some(Some(cache)) = COMPUTE_CACHE.get() else {
        return;
    };
    schedule_save(
        cache,
        &COMPUTE_SCHEDULED,
        &LAST_COMPUTE_SAVE,
        Duration::from_secs(10),
        "compute-cache-save",
        false,
    );
}

/// How many times the file has been written.
pub(crate) fn saves() -> u64 {
    SAVES.load(Ordering::Relaxed)
}
