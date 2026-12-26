//! Where a pipeline's compiled code is kept between runs:
//! `VICTORY_PIPELINE_STORE=cache|binary` (default `cache`).
//!
//! - `cache`: the two `VkPipelineCache` files (`crate::cache`), handed to the
//!   driver at boot. The driver then holds a copy of both for the whole run
//!   (2.1 + 2.8 GB measured, `docs/design/memfoot.md` section 6), and they
//!   only grow.
//! - `binary`: `VK_KHR_pipeline_binary`, one file per pipeline
//!   (`victory_pipeline::BinaryStore`), keyed by the driver's own pipeline key
//!   (`vkGetPipelineKeyKHR`: final SPIR-V, specialization, state, layout,
//!   flags) under a directory named by driver UUID + `pipelineCacheUUID` +
//!   global key. A create asks the store first and imports the binaries it
//!   finds (no compile); a miss compiles with
//!   `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR`, exports the binaries,
//!   writes them, and releases the captured data. No `VkPipelineCache` is
//!   opened (the run's cache handle is null: capture and import both require
//!   it, VUID-vkCreate*Pipelines-pNext-09616/09617), so nothing is loaded at
//!   boot and nothing is held after a create.
//!
//! `binary` on a device without the extension falls back to `cache`.
//! `VICTORY_PIPELINE_BINARIES=1` is the old name of `binary`.
//! GPL library parts and optimised links go through the store too (the
//! extension allows binaries for libraries); fast links compile nothing and
//! do not. Every failure (no key, corrupt file, refused import, refused
//! capture, refused export) ends in the ordinary create: no pipeline depends
//! on a binary.

pub mod driver_cache;
mod export;
mod import;
mod share;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod device_tests;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_pipeline::{BinaryStore, Driver, Entry, Lookup};

use crate::device::Device;

/// Whether `VICTORY_PIPELINE_STORE` / `VICTORY_PIPELINE_BINARIES` ask for the
/// binary store, from any environment (an A/B side's, the process's).
pub fn binary_wanted_in(get: impl Fn(&str) -> Option<String>) -> bool {
    match get("VICTORY_PIPELINE_STORE").as_deref().map(str::trim) {
        Some("binary") => true,
        Some("cache") => false,
        _ => get("VICTORY_PIPELINE_BINARIES").as_deref() == Some("1"),
    }
}

/// [`binary_wanted_in`] of this process: whether a run *asks* for binaries
/// (it gets them only when the device has the extension: [`active`]).
pub fn binary_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| binary_wanted_in(|name| std::env::var(name).ok()))
}

/// The store's root: `VICTORY_PIPELINE_BINARY_DIR`, else `binaries/` in the
/// pipeline cache directory (`VICTORY_PIPELINE_CACHE_DIR`, else
/// `<cache>/vulkan-pipelines`), so a private cache dir is a private store too.
pub fn directory() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("VICTORY_PIPELINE_BINARY_DIR") {
        return Some(PathBuf::from(custom));
    }
    let base = match std::env::var_os("VICTORY_PIPELINE_CACHE_DIR").filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => victory_core::Config::load().ok()?.cache_subdir("vulkan-pipelines").ok()?,
    };
    Some(store_dir(&base))
}

/// The binary store under a pipeline cache directory.
pub fn store_dir(pipeline_cache_dir: &Path) -> PathBuf {
    pipeline_cache_dir.join("binaries")
}

/// What one store did in this process (`pipeline_binary.*` counters).
#[derive(Default)]
pub(crate) struct Stats {
    hits: AtomicU64,
    misses: AtomicU64,
    published: AtomicU64,
    corrupt: AtomicU64,
    import_failed: AtomicU64,
    import_transient: AtomicU64,
    capture_failed: AtomicU64,
    capture_retried: AtomicU64,
    export_failed: AtomicU64,
    key_failed: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    import_us: AtomicU64,
    capture_us: AtomicU64,
}

/// One device's store.
pub(crate) struct Shared {
    store: BinaryStore,
    driver: Driver,
    api: ash::khr::pipeline_binary::Device,
    stats: Stats,
    /// Large binaries kept for every create (`VICTORY_BINARY_SHARE=1`, [`share`]).
    shelf: Option<share::Shelf<vk::PipelineBinaryKHR>>,
}

impl Shared {
    /// The store at `root` for `device`'s driver (requires the extension).
    pub(crate) fn open(device: &Device, root: &Path) -> Result<Shared, String> {
        if !device.extensions.pipeline_binary {
            return Err("no VK_KHR_pipeline_binary on this device".to_owned());
        }
        let store = BinaryStore::open(root).map_err(|e| format!("{e:#}"))?;
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default();
        props.p_next = std::ptr::from_mut(&mut ids).cast::<c_void>();
        // SAFETY: the physical device belongs to this live instance, and both
        // property structs outlive the query.
        unsafe { device.instance().get_physical_device_properties2(device.physical(), &mut props) };
        let p = props.properties;
        let api = ash::khr::pipeline_binary::Device::load(device.instance(), device.device());
        // What the global key stands for, from what this process knows: the
        // driver build and the device's enabled extensions/features (the
        // spec's examples of global-key state). Always part of the identity.
        let mut state = format!("{:x}:{:x}:{:x} {:?}", p.vendor_id, p.device_id, p.driver_version, identity_extensions(device))
            .into_bytes();
        if global_key_wanted(p.vendor_id) {
            state.extend_from_slice(b" global=");
            state.extend_from_slice(&import::global_key(device, &api)?);
        }
        state.extend_from_slice(driver_cache::identity_word());
        let driver = Driver::identify(&ids.driver_uuid, &p.pipeline_cache_uuid, &state);
        tracing::info!(state = %String::from_utf8_lossy(&state), "pipeline binary store identity");
        let family = Driver::identify(&ids.driver_uuid, &p.pipeline_cache_uuid, &p.driver_version.to_le_bytes());
        let dropped = store.activate_variant(&driver, &family).map_err(|e| format!("activating {}: {e}", root.display()))?;
        let (files, bytes) = store.size(&driver);
        tracing::info!(
            root = %store.root().display(), driver = %driver.to_hex(), files, mib = bytes >> 20, dropped,
            "pipeline binary store (VICTORY_PIPELINE_STORE=binary): no VkPipelineCache is loaded"
        );
        let shelf = share::wanted().then(share::Shelf::default);
        Ok(Shared { store, driver, api, stats: Stats::default(), shelf })
    }

    /// The same store with shared binaries on or off (tests; a run uses `VICTORY_BINARY_SHARE`).
    #[cfg(test)]
    pub(crate) fn sharing(mut self, on: bool) -> Shared {
        self.destroy_shelf();
        self.shelf = on.then(share::Shelf::default);
        self
    }

    /// Destroys the kept binary objects. The device that made them must still be alive.
    fn destroy_shelf(&self) {
        let Some(shelf) = &self.shelf else { return };
        for handle in shelf.take() {
            // SAFETY: made by `vkCreatePipelineBinariesKHR` on this device, held only by the shelf, and
            // every create that borrowed it has returned.
            unsafe { (self.api.fp().destroy_pipeline_binary_khr)(self.api.device(), handle, std::ptr::null()) };
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.destroy_shelf();
    }
}

/// What the process's store keeps on `device`, destroyed: called before `vkDestroyDevice`.
pub(crate) fn release_shared(device: vk::Device) {
    if let Some(Some(shared)) = SHARED.get()
        && shared.api.device() == device
    {
        shared.destroy_shelf();
    }
}

/// The enabled extensions that stand in the store identity: presentation-only ones are left out
/// (`VICTORY_STORE_ID_PRESENT=1` keeps them, the old identity). A windowed run enables
/// `VK_KHR_swapchain` and the offline warm (`victory translate --warm-pipelines`, no surface) does
/// not, so with them in the identity every windowed load opened another directory than the warm
/// filled (2026-12-19, `w99-ab`: warm into `18f2..`, loads in `94ac..`, 538 first-bind compiles).
/// Swapchain support does not change how a pipeline compiles; a binary the driver refuses is
/// dropped and recompiled anyway.
fn identity_extensions(device: &Device) -> crate::device::Extensions {
    let mut e = device.extensions;
    if std::env::var_os("VICTORY_STORE_ID_PRESENT").is_none_or(|v| v != "1") {
        e.swapchain = false;
        e.full_screen_exclusive = false;
        // On only when the run wants a sparse queue (`VICTORY_VRAM_TILES`): the warm (no tiles)
        // filled `18f2..` and a tiles load opened `8677..` (`w100-ab`, 760 first-bind compiles).
        e.sparse_strict = false;
        // Enabled only beside a surface (windowed runs), like the swapchain.
        e.extras.swapchain_maintenance1 = false;
        e.extras.present_id2 = false;
        e.extras.present_wait2 = false;
        e.extras.fifo_latest_ready = false;
    }
    e
}

/// Whether to ask the driver for the extension's global key
/// (`VICTORY_PIPELINE_BINARY_GLOBAL_KEY=0|1`; default: everywhere but NVIDIA).
///
/// NVIDIA 620.73.04 (RTX 4090, 2026-12-12) corrupts the process heap on
/// `vkGetPipelineKeyKHR(device, NULL, &key)`: the device test then dies in
/// `malloc` asserts or jumps to address 0 within a few calls, 3 of 3 runs,
/// while with the validation layer loaded (which forwards the same call) or
/// without the global-key call it passes 4 of 4. Per-pipeline keys are fine.
/// The identity then rests on driver UUID, `pipelineCacheUUID`, driver
/// version and the enabled features, and a binary the driver refuses is
/// dropped and recompiled anyway.
fn global_key_wanted(vendor: u32) -> bool {
    match std::env::var("VICTORY_PIPELINE_BINARY_GLOBAL_KEY").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => vendor != 0x10de,
    }
}

static SHARED: OnceLock<Option<Shared>> = OnceLock::new();

/// Whether this run keeps pipelines as binaries: asked for, the device has
/// `VK_KHR_pipeline_binary`, and the store opened. When false the run uses
/// its `VkPipelineCache` as before.
pub fn active(device: &Device) -> bool {
    shared(device).is_some()
}

/// Keep offline build records alongside the binaries they describe. Opening
/// the store here selects the actual device variant before consulting any index.
pub fn active_directory(device: &Device) -> Option<PathBuf> {
    let active = shared(device)?;
    Some(active.store.root().join(active.driver.to_hex()))
}

fn shared(device: &Device) -> Option<&'static Shared> {
    SHARED
        .get_or_init(|| {
            if !binary_wanted() {
                return None;
            }
            if !device.extensions.pipeline_binary {
                tracing::warn!("VICTORY_PIPELINE_STORE=binary: no VK_KHR_pipeline_binary here, the VkPipelineCache stays");
                return None;
            }
            let root = directory()?;
            Shared::open(device, &root)
                .map_err(|why| tracing::warn!(%why, ?root, "pipeline binaries off: the store did not open"))
                .ok()
        })
        .as_ref()
}

/// `pipeline_binary.*` counters for `counters-*.json` (zeros when off).
pub fn counts() -> [(&'static str, u64); 18] {
    let s = SHARED.get().and_then(Option::as_ref).map(|s| &s.stats);
    let n = |f: fn(&Stats) -> &AtomicU64| s.map_or(0, |s| f(s).load(Relaxed));
    let (held, reused, reused_bytes) =
        SHARED.get().and_then(Option::as_ref).and_then(|s| s.shelf.as_ref()).map_or((0, 0, 0), share::Shelf::counts);
    [
        ("active", u64::from(s.is_some())),
        ("hits", n(|s| &s.hits)),
        ("misses", n(|s| &s.misses)),
        ("published", n(|s| &s.published)),
        ("corrupt", n(|s| &s.corrupt)),
        ("import_failed", n(|s| &s.import_failed)),
        ("import_transient", n(|s| &s.import_transient)),
        ("capture_failed", n(|s| &s.capture_failed)),
        ("capture_retried", n(|s| &s.capture_retried)),
        ("export_failed", n(|s| &s.export_failed)),
        ("key_failed", n(|s| &s.key_failed)),
        ("bytes_read", n(|s| &s.bytes_read)),
        ("bytes_written", n(|s| &s.bytes_written)),
        ("import_us", n(|s| &s.import_us)),
        ("capture_us", n(|s| &s.capture_us)),
        ("shared_held", held),
        ("shared_reused", reused),
        ("shared_reused_bytes", reused_bytes),
    ]
}

/// Adds `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR` to `flags`. With a flags2
/// struct in the chain the create info's own `flags` are ignored, so every
/// one of them is carried over.
pub fn capture_flags(flags: vk::PipelineCreateFlags) -> vk::PipelineCreateFlags2 {
    vk::PipelineCreateFlags2::from_raw(u64::from(flags.as_raw())) | vk::PipelineCreateFlags2::CAPTURE_DATA_KHR
}

thread_local! {
    static LAST_STORE_HIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    static IMPORT_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Records the binary bytes this thread's last create imported (0 for a compile).
pub(crate) fn note_import_bytes(bytes: u64) {
    IMPORT_BYTES.set(bytes);
}

/// The bytes of stored binary the pipeline this thread just created was made from (0: compiled,
/// or from the cache), cleared by the call. `Pipeline::new` takes it, so each live pipeline
/// knows how much binary it came from (`pipelines.live.binary_bytes`).
pub(crate) fn take_import_bytes() -> u64 {
    IMPORT_BYTES.replace(0)
}

/// Whether this thread's last [`create`] was served by the store (imported, nothing
/// compiled). The driver's `APPLICATION_PIPELINE_CACHE_HIT` feedback flag is never set
/// for an import (the run's cache handle is null), so a library made from the store
/// read as a "miss" (b17: 1186 false misses, `pipeline_binary.misses` 1).
pub fn last_create_was_store_hit() -> bool {
    LAST_STORE_HIT.get()
}

thread_local! {
    static STORE_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static STORE_MISS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with every [`create`] on this thread answered from the store or refused: a pipeline
/// the store does not hold is not compiled (`Err`, and [`take_store_miss`] says why). The
/// boot prefetch (`victory-gpu` `store_prefetch`) uses it so a speculative import never turns
/// into a multi-second compile on the idle threads that do it.
pub fn store_only<R>(f: impl FnOnce() -> R) -> R {
    let before = STORE_ONLY.replace(true);
    let out = f();
    STORE_ONLY.set(before);
    out
}

/// Whether this thread's last [`store_only`] create was refused because the store did not hold
/// the pipeline (cleared by the call).
pub fn take_store_miss() -> bool {
    STORE_MISS.replace(false)
}

/// What a create through the store came to (for the counters and the tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Imported from the store: nothing compiled.
    Hit,
    /// Compiled with capture, binaries written.
    Published,
    /// Compiled with capture; the export or the write failed.
    CapturedOnly,
    /// Compiled the ordinary way (the capture create was refused).
    Plain,
}

/// Creates one pipeline through the store when it is active, else exactly as
/// `make(p_next, true)` would. `make(chain, cache_allowed)` runs the
/// `vkCreate*Pipelines` call with `chain` as the create info's `pNext` and
/// the run's cache only when `cache_allowed` (binaries forbid one).
/// `create_info.p_next` points at that create info with its original chain
/// (`p_next`), which is what the pipeline key is asked for.
pub(crate) fn create(
    device: &Device,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
    flags: vk::PipelineCreateFlags,
    p_next: *const c_void,
    make: impl FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<Vec<vk::Pipeline>, String> {
    IMPORT_BYTES.set(0);
    if STORE_ONLY.get() {
        LAST_STORE_HIT.set(false);
        STORE_MISS.set(false);
        // Neither a failed key query nor a rejected import may fall back to compilation.
        return match from_store_only(device, create_info, p_next, make) {
            Ok(Some(pipelines)) => {
                LAST_STORE_HIT.set(true);
                Ok(pipelines)
            }
            miss => {
                STORE_MISS.set(true);
                Err(miss.err().unwrap_or_else(|| "not in the pipeline binary store (store-only create)".to_owned()))
            }
        };
    }
    let mut make = make;
    match shared(device) {
        Some(shared) => {
            LAST_STORE_HIT.set(false);
            create_in(device, shared, create_info, flags, p_next, &mut make).map(|(p, outcome)| {
                LAST_STORE_HIT.set(outcome == Outcome::Hit);
                p
            })
        }
        None => make(p_next, true),
    }
}

/// The pipeline only if the store holds it (the giant-compute probe's
/// binary form): `Ok(None)` = it would have to be compiled.
pub(crate) fn from_store_only(
    device: &Device,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
    p_next: *const c_void,
    mut make: impl FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<Option<Vec<vk::Pipeline>>, String> {
    let Some(shared) = shared(device) else { return Ok(None) };
    let key = import::pipeline_key(device, &shared.api, create_info)?;
    let Lookup::Hit(entry) = shared.store.read(&shared.driver, &key) else { return Ok(None) };
    match import::create_from(device, shared, entry, p_next, &mut make) {
        Ok(pipelines) => {
            shared.stats.hits.fetch_add(1, Relaxed);
            Ok(Some(pipelines))
        }
        Err(why) => {
            shared.stats.import_failed.fetch_add(1, Relaxed);
            let is_transient = transient(&why);
            note_failure("a stored pipeline binary was refused", &why, &shared.stats.import_failed, is_transient);
            if keep_on_transient() && is_transient {
                shared.stats.import_transient.fetch_add(1, Relaxed);
            } else {
                shared.store.remove(&shared.driver, &key);
            }
            Ok(None)
        }
    }
}

pub(crate) fn create_in(
    device: &Device,
    shared: &Shared,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
    flags: vk::PipelineCreateFlags,
    p_next: *const c_void,
    make: &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<(Vec<vk::Pipeline>, Outcome), String> {
    let key = match import::pipeline_key(device, &shared.api, create_info) {
        Ok(key) => key,
        Err(why) => {
            shared.stats.key_failed.fetch_add(1, Relaxed);
            tracing::debug!(%why, "no pipeline key; compiled without the store");
            return make(p_next, true).map(|p| (p, Outcome::Plain));
        }
    };
    let lookup = shared.store.read(&shared.driver, &key);
    let flags2 =vk::PipelineCreateFlags2CreateInfo { p_next, ..Default::default() }.flags(capture_flags(flags));
    let flags2_ptr = std::ptr::from_ref(&flags2).cast::<c_void>();
    flow(
        lookup,
        &shared.stats,
        |entry, make| import::create_from(device, shared, entry, p_next, make),
        || shared.store.remove(&shared.driver, &key),
        |make_capture| {
            let began = std::time::Instant::now();
            let made = make_capture(flags2_ptr);
            shared.stats.capture_us.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            made
        },
        |pipeline| export::entry(device, shared, pipeline, &key),
        |entry| {
            driver_cache::refuse(entry)?;
            shared.store.publish(&shared.driver, entry).map_err(|e| format!("{e:#}"))
        },
        |pipeline| export::release(device, shared, pipeline),
        make,
        p_next,
    )
}

#[inline]
fn contains_ascii_icase(haystack: &str, needle: &[u8]) -> bool {
    let hay = haystack.as_bytes();
    hay.len() >= needle.len()
        && hay.windows(needle.len()).any(|w| {
            w.iter()
                .zip(needle)
                .all(|(h, n)| h.to_ascii_lowercase() == *n)
        })
}

/// Whether a driver answer is about the driver's state at that moment, not about
/// the data it was given: `VK_ERROR_UNKNOWN` (the refusal storms of b11..b14) or an
/// allocation failure. A stored binary refused this way is still good.
pub(crate) fn transient(why: &str) -> bool {
    contains_ascii_icase(why, b"unknown error")
        || contains_ascii_icase(why, b"error_unknown")
        || contains_ascii_icase(why, b"allocation has failed")
        || contains_ascii_icase(why, b"out_of_host_memory")
        || contains_ascii_icase(why, b"out_of_device_memory")
}

/// `VICTORY_BINARY_KEEP_ON_TRANSIENT=0` = the old behaviour: any refused import
/// drops the stored entry (b14: 29 entries the warm had just built were dropped
/// and recompiled cold, 4-12 s each, during a storm of `VK_ERROR_UNKNOWN`).
fn keep_on_transient() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BINARY_KEEP_ON_TRANSIENT").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_CAPTURE_RETRIES=<n>` (default 2, 0 = old): how many times a capture
/// create refused for a transient driver state is asked again.
fn capture_retries() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CAPTURE_RETRIES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Wait before capture retry `attempt` (1-based): `VICTORY_CAPTURE_RETRY_MS` (250) times it.
fn capture_backoff(attempt: u32) -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("VICTORY_CAPTURE_RETRY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250));
    std::time::Duration::from_millis(ms * u64::from(attempt))
}

/// Logs the reason of a store failure (it was a `debug!` nobody saw): the first
/// eight, then powers of two (`n` is the counter just incremented).
fn note_failure(what: &str, why: &str, n: &AtomicU64, is_transient: bool) {
    let n = n.load(Relaxed);
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(n, transient = is_transient, %why, "pipeline binary store: {what}");
    }
}

/// The store's decision, device-independent (the CPU tests drive it):
/// a hit is imported (a refused import drops the entry and compiles); a miss
/// or a corrupt entry compiles with capture, exports, publishes and always
/// releases the captured data; a refused capture compiles plainly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flow(
    lookup: Lookup,
    stats: &Stats,
    import: impl FnOnce(Entry, &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>) -> Result<Vec<vk::Pipeline>, String>,
    forget: impl FnOnce(),
    mut capture: impl FnMut(&mut dyn FnMut(*const c_void) -> Result<Vec<vk::Pipeline>, String>) -> Result<Vec<vk::Pipeline>, String>,
    export: impl FnOnce(vk::Pipeline) -> Result<Entry, String>,
    publish: impl FnOnce(&Entry) -> Result<bool, String>,
    release: impl FnOnce(vk::Pipeline),
    make: &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
    p_next: *const c_void,
) -> Result<(Vec<vk::Pipeline>, Outcome), String> {
    match lookup {
        Lookup::Hit(entry) => {
            let bytes = entry.data_bytes();
            match import(entry, make) {
                Ok(pipelines) => {
                    stats.hits.fetch_add(1, Relaxed);
                    stats.bytes_read.fetch_add(bytes, Relaxed);
                    return Ok((pipelines, Outcome::Hit));
                }
                Err(why) => {
                    stats.import_failed.fetch_add(1, Relaxed);
                    let is_transient = transient(&why);
                    note_failure("a stored pipeline binary was refused", &why, &stats.import_failed, is_transient);
                    if keep_on_transient() && is_transient {
                        // A driver in a bad moment says nothing about the entry: keep
                        // it, compile this one plainly (no capture: the store already
                        // holds it) and let the next run import it.
                        stats.import_transient.fetch_add(1, Relaxed);
                        return make(p_next, true).map(|p| (p, Outcome::Plain));
                    }
                    forget();
                }
            }
        }
        Lookup::Corrupt(_) => _ = stats.corrupt.fetch_add(1, Relaxed),
        Lookup::Miss => {}
    }
    stats.misses.fetch_add(1, Relaxed);
    let mut captured = capture(&mut |chain| make(chain, false));
    // A capture create refused for the driver's state (b14: 45 of 67 misses ended
    // `capture_failed`, every refusal `VK_ERROR_UNKNOWN`, so those pipelines were
    // built plainly and never stored: the next run compiled them cold again).
    // Ask again after a short wait before giving up on the store.
    for attempt in 1..=capture_retries() {
        match &captured {
            Err(why) if transient(why) => {
                stats.capture_retried.fetch_add(1, Relaxed);
                std::thread::sleep(capture_backoff(attempt));
                captured = capture(&mut |chain| make(chain, false));
            }
            _ => break,
        }
    }
    let pipelines = match captured {
        Ok(pipelines) => pipelines,
        Err(why) => {
            stats.capture_failed.fetch_add(1, Relaxed);
            note_failure(
                "a capture create was refused; compiling plainly",
                &why,
                &stats.capture_failed,
                transient(&why),
            );
            return make(p_next, true).map(|p| (p, Outcome::Plain));
        }
    };
    let Some(&pipeline) = pipelines.first().filter(|p| **p != vk::Pipeline::null()) else {
        return Ok((pipelines, Outcome::CapturedOnly));
    };
    let exported = export(pipeline);
    release(pipeline);
    let outcome = match exported.and_then(|entry| publish(&entry).map(|new| (new, entry.data_bytes()))) {
        Ok((true, bytes)) => {
            stats.published.fetch_add(1, Relaxed);
            stats.bytes_written.fetch_add(bytes, Relaxed);
            Outcome::Published
        }
        Ok((false, _)) => Outcome::Published,
        Err(why) => {
            stats.export_failed.fetch_add(1, Relaxed);
            tracing::debug!(%why, "a pipeline binary was not stored");
            Outcome::CapturedOnly
        }
    };
    Ok((pipelines, outcome))
}
