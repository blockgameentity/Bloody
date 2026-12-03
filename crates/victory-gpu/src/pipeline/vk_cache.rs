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
use victory_vulkan::cache::Cache;
use victory_vulkan::device::Device;

/// The cache, opened on first use against the device that makes pipelines.
static CACHE: OnceLock<Option<Cache>> = OnceLock::new();

/// When it was last written, and how many times.
static LAST_SAVE: Mutex<Option<Instant>> = Mutex::new(None);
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
            let opened = match directory() {
                Some(directory) => Cache::open(device, &directory),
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

/// Whether a write is already scheduled for when the second is up.
static SCHEDULED: AtomicBool = AtomicBool::new(false);

/// Writes the cache if it has been a second since it last was, and otherwise
/// once it has been: a pipeline made inside that second used to wait for the
/// next one to be written, and a run killed before then lost it (measured: a
/// second boot found 16 of the 17 parts the first made).
pub(crate) fn save_soon() {
    let Some(Some(cache)) = CACHE.get() else {
        return;
    };
    {
        let mut last = LAST_SAVE.lock();
        if let Some(wait) = last.and_then(|at| Duration::from_secs(1).checked_sub(at.elapsed())) {
            if !SCHEDULED.swap(true, Ordering::AcqRel) {
                let _ = std::thread::Builder::new().name("pipeline-cache-save".into()).spawn(move || {
                    std::thread::sleep(wait);
                    SCHEDULED.store(false, Ordering::Release);
                    save_soon();
                });
            }
            return;
        }
        *last = Some(Instant::now());
    }
    match cache.save() {
        Ok(true) => {
            SAVES.fetch_add(1, Ordering::Relaxed);
        }
        Ok(false) => {}
        Err(e) => tracing::warn!(%e, "the pipeline cache was not written"),
    }
}

/// How many times the file has been written.
pub(crate) fn saves() -> u64 {
    SAVES.load(Ordering::Relaxed)
}
