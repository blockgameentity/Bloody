//! Content-addressed `xxh3_128` pipeline keying and cross-build reuse index.
//!
//! When a translator build changes `VICTORY_TRANSLATOR_HASH` or moves its SPIR-V
//! cache directory, 80-95% of shaders still emit byte-identical SPIR-V. This
//! module derives a canonical 128-bit XXH3 key strictly from the emitted SPIR-V
//! stage bytes (each stage's `xxh3_128`, byte length, stage tag, entry point),
//! pipeline state, dynamic state flags, layout version, `warm-state-*` version,
//! and device/driver identity (`driver_uuid`, `pipeline_cache_uuid`,
//! `vendor:device:driver_version`) — never from `TRANSLATOR_HASH`, DXBC
//! container hashes, or cache folder paths.
//!
//! - In-process compute reuse stores `Weak<Pipeline>` so cold eviction can
//!   still reclaim driver host memory (`cold_evict`).
//! - Cross-build metadata is persisted to `<cache_dir>/content-keys.idx`
//!   (keyed to driver/state/layout identity, independent of translator build)
//!   so binary-store hits report accurate `saved_compile_ms` and `bytes_reused`.
//! - Escape hatch: `VICTORY_PIPELINE_CONTENT_KEY=0|off|false` disables lookup,
//!   in-memory reuse, and index persistence completely (default: on).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Once, OnceLock, Weak};

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::Pipeline;
use xxhash_rust::xxh3::{Xxh3, xxh3_128};

/// Domain tag separating content keys from other `xxh3_128` hashes.
const DOMAIN_TAG: &[u8] = b"victory-pipeline-content-key-v1\0";

/// Bumped whenever `victory_vulkan::pipeline::Layout::new` changes bindings or
/// push-constant ranges in a way not already captured by `dynamic_state_flags`.
pub(crate) const LAYOUT_VERSION: u32 = 1;

/// Filename of the cross-build content-key index under the pipeline cache dir.
pub(crate) const INDEX_FILE: &str = "content-keys.idx";

/// Env variable enabling content-addressed pipeline keying (default on).
pub(crate) const ENV_VAR: &str = "VICTORY_PIPELINE_CONTENT_KEY";

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static SAVED_COMPILE_MS: AtomicU64 = AtomicU64::new(0);
static BYTES_REUSED: AtomicU64 = AtomicU64::new(0);

static REGISTER_ONCE: Once = Once::new();
static DEVICE_ID: OnceLock<DeviceIdentity> = OnceLock::new();
static COMPUTE_CACHE: OnceLock<Mutex<FxHashMap<u128, ComputeEntry>>> = OnceLock::new();
static DISK_INDEX: OnceLock<Mutex<DiskIndex>> = OnceLock::new();

/// Snapshot of `pipeline.content_key.*` counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContentKeyCounts {
    pub(crate) hit: u64,
    pub(crate) miss: u64,
    pub(crate) saved_compile_ms: u64,
    pub(crate) bytes_reused: u64,
}

/// Physical device and driver identity that invalidates compiled driver binaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceIdentity {
    pub(crate) driver_uuid: [u8; 16],
    pub(crate) pipeline_cache_uuid: [u8; 16],
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) driver_version: u32,
}

impl DeviceIdentity {
    /// Reads and caches the device identity from Vulkan properties.
    pub(crate) fn of(device: &Device) -> DeviceIdentity {
        *DEVICE_ID.get_or_init(|| {
            let mut ids = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2 {
                p_next: std::ptr::from_mut(&mut ids).cast::<c_void>(),
                ..Default::default()
            };
            // SAFETY: physical device belongs to this live instance and both structs outlive the query.
            unsafe { device.instance().get_physical_device_properties2(device.physical(), &mut props) };
            let p = props.properties;
            DeviceIdentity {
                driver_uuid: ids.driver_uuid,
                pipeline_cache_uuid: p.pipeline_cache_uuid,
                vendor_id: p.vendor_id,
                device_id: p.device_id,
                driver_version: p.driver_version,
            }
        })
    }
}

/// One emitted SPIR-V stage contributing to a pipeline's content key.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageInput<'a> {
    pub(crate) stage: &'a str,
    pub(crate) entry_point: &'a str,
    pub(crate) spirv: &'a [u8],
}

/// Non-SPIR-V state that changes the compiled Vulkan pipeline binary.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PipelineStateKey<'a> {
    pub(crate) is_compute: bool,
    pub(crate) color: &'a [i32],
    pub(crate) depth: Option<i32>,
    pub(crate) topology: u32,
    pub(crate) int_inputs: u32,
    pub(crate) element_count: usize,
    pub(crate) dual: bool,
    pub(crate) heap_form: bool,
    pub(crate) dynamic_state_flags: u64,
    pub(crate) layout_version: u32,
    pub(crate) warm_state_version: &'a str,
    pub(crate) device: DeviceIdentity,
}

/// In-memory compute reuse entry (`Weak` preserves cold eviction reclamation).
struct ComputeEntry {
    pipeline: Weak<Pipeline>,
    spirv_bytes: u64,
    compile_ms: u64,
    store_backed: bool,
}

/// Persistent cross-build content-key index metadata.
#[derive(Default)]
struct DiskIndex {
    header: String,
    path: Option<PathBuf>,
    writer: Option<File>,
    entries: HashMap<u128, (u64, u64)>,
}

/// Parses `VICTORY_PIPELINE_CONTENT_KEY` (default ON; `0|off|false` disables).
pub(crate) fn enabled_from(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) => !["0", "off", "false"].iter().any(|off| v.eq_ignore_ascii_case(off)),
        None => true,
    }
}

/// Whether content-addressed `xxh3_128` pipeline keying is enabled for this process.
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled_from(std::env::var(ENV_VAR).ok().as_deref());
        ensure_counters_registered();
        on
    })
}

/// Registers `pipeline.content_key.*` with `victory_gpu::counters` once.
pub(crate) fn ensure_counters_registered() {
    REGISTER_ONCE.call_once(|| {
        crate::counters::register_provider(push_counters);
    });
}

fn push_counters(out: &mut Vec<(String, u64)>) {
    let c = counts();
    out.push(("pipeline.content_key.hit".to_owned(), c.hit));
    out.push(("pipeline.content_key.miss".to_owned(), c.miss));
    out.push(("pipeline.content_key.saved_compile_ms".to_owned(), c.saved_compile_ms));
    out.push(("pipeline.content_key.bytes_reused".to_owned(), c.bytes_reused));
}

/// Returns current counter values.
pub(crate) fn counts() -> ContentKeyCounts {
    ContentKeyCounts {
        hit: HITS.load(Relaxed),
        miss: MISSES.load(Relaxed),
        saved_compile_ms: SAVED_COMPILE_MS.load(Relaxed),
        bytes_reused: BYTES_REUSED.load(Relaxed),
    }
}

/// Resets counters (tests only).
#[cfg(test)]
pub(crate) fn reset_counts() {
    HITS.store(0, Relaxed);
    MISSES.store(0, Relaxed);
    SAVED_COMPILE_MS.store(0, Relaxed);
    BYTES_REUSED.store(0, Relaxed);
}

/// Current `warm-state-*` version shared with `victory-vulkan::cache_identity`.
#[inline]
pub(crate) fn warm_state_version() -> &'static str {
    victory_vulkan::cache_identity::STATE_VERSION
}

fn is_env_off(val: Option<&str>) -> bool {
    val.is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

fn is_env_nonzero(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        let t = v.trim();
        !t.is_empty() && !["0", "off", "false"].iter().any(|off| t.eq_ignore_ascii_case(off))
    })
}

/// Encodes dynamic-state / layout / create-flag switches that alter compiled
/// Vulkan pipeline binaries without changing emitted SPIR-V bytes.
/// Deliberately excludes `TRANSLATOR_HASH` and SPIR-V cache directory paths.
pub(crate) fn dynamic_state_flags_from(wave: u32, get: impl Fn(&str) -> Option<String>) -> u64 {
    let mut flags = 0u64;
    if !is_env_off(get("VICTORY_SAMPLER_STATE").as_deref()) {
        flags |= 1 << 0;
    }
    if victory_vulkan::command::quad_mask_dynamic_from(get("VICTORY_QUAD_MASK_DYNAMIC").as_deref()) {
        flags |= 1 << 1;
    }
    if victory_vulkan::wg_fold::target_from(get("VICTORY_WG_FOLD").as_deref()).is_some() {
        flags |= 1 << 2;
    }
    if get("VICTORY_DRAW_STATS").is_some_and(|v| v.trim().parse::<u64>().is_ok_and(|n| n > 0)) {
        flags |= 1 << 3;
    }
    if is_env_nonzero(get("VICTORY_PTR_CHECK").as_deref()) {
        flags |= 1 << 4;
    }
    if is_env_nonzero(get("VICTORY_SHADER_STATS").as_deref()) {
        flags |= 1 << 5;
    }
    if get("VICTORY_SASS_DUMP").is_some_and(|v| !v.is_empty()) {
        flags |= 1 << 6;
    }
    if !is_env_off(get("VICTORY_GPL").as_deref()) {
        flags |= 1 << 16;
    }
    if !is_env_off(get("VICTORY_MESH_SHADERS").as_deref()) {
        flags |= 1 << 17;
    }
    flags |= u64::from(wave & 0xff) << 8;
    flags
}

/// Process-wide dynamic state flags for content keying.
pub(crate) fn dynamic_state_flags() -> u64 {
    static FLAGS: OnceLock<u64> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        dynamic_state_flags_from(victory_shader::emit::host_max_wave(), |name| std::env::var(name).ok())
    })
}

#[inline]
fn put_bytes(h: &mut Xxh3, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

#[inline]
fn hash_spirv_128(bytes: &[u8]) -> u128 {
    if bytes.len() >= victory_blood::xxh3_fast::XXH3_128_MIN_BYTES && victory_blood::xxh3_fast::enabled() {
        victory_blood::xxh3_fast::xxh3_128_raw(bytes)
    } else {
        xxh3_128(bytes)
    }
}

#[inline]
fn put_stage(h: &mut Xxh3, s: &StageInput<'_>) {
    put_bytes(h, s.stage.as_bytes());
    put_bytes(h, s.entry_point.as_bytes());
    let spirv_hash = hash_spirv_128(s.spirv);
    h.update(&spirv_hash.to_le_bytes());
    h.update(&(s.spirv.len() as u64).to_le_bytes());
}

/// Computes the canonical `xxh3_128` content key for a pipeline from its actual
/// emitted SPIR-V stage bytes plus pipeline/layout/device state.
///
/// Independent of `VICTORY_TRANSLATOR_HASH`, DXBC container hashes, and SPIR-V
/// folder paths.
pub(crate) fn compute_content_key(stages: &[StageInput<'_>], state: &PipelineStateKey<'_>) -> u128 {
    let mut h = Xxh3::new();
    h.update(DOMAIN_TAG);
    h.update(&[u8::from(state.is_compute)]);
    h.update(&(stages.len() as u32).to_le_bytes());
    if stages.len() == 2 && crate::pipeline::hot_pipelines::is_reversed_pair(stages[0].stage, stages[1].stage) {
        put_stage(&mut h, &stages[1]);
        put_stage(&mut h, &stages[0]);
    } else {
        for s in stages {
            put_stage(&mut h, s);
        }
    }
    h.update(&(state.color.len() as u32).to_le_bytes());
    for &fmt in state.color {
        h.update(&fmt.to_le_bytes());
    }
    h.update(&[u8::from(state.depth.is_some())]);
    h.update(&state.depth.unwrap_or(0).to_le_bytes());
    h.update(&state.topology.to_le_bytes());
    h.update(&state.int_inputs.to_le_bytes());
    let elem_count = if state.int_inputs == 0 { 0u32 } else { state.element_count as u32 };
    h.update(&elem_count.to_le_bytes());
    h.update(&[u8::from(state.dual)]);
    h.update(&[u8::from(state.heap_form)]);
    h.update(&state.dynamic_state_flags.to_le_bytes());
    h.update(&state.layout_version.to_le_bytes());
    put_bytes(&mut h, state.warm_state_version.as_bytes());
    h.update(&state.device.driver_uuid);
    h.update(&state.device.pipeline_cache_uuid);
    h.update(&state.device.vendor_id.to_le_bytes());
    h.update(&state.device.device_id.to_le_bytes());
    h.update(&state.device.driver_version.to_le_bytes());
    h.digest128()
}

/// Formats a 128-bit content key as 32 lowercase hex digits.
#[inline]
pub(crate) fn format_key(key: u128) -> String {
    format!("{key:032x}")
}

fn hex_16(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Builds the header line for `content-keys.idx` (excludes translator hash / paths).
pub(crate) fn index_header(device: DeviceIdentity, warm_state: &str, layout_version: u32, dynamic_flags: u64) -> String {
    format!(
        "content-keys-v1 {} {} {:x}:{:x}:{:x} {} {} {:016x}",
        hex_16(&device.driver_uuid),
        hex_16(&device.pipeline_cache_uuid),
        device.vendor_id,
        device.device_id,
        device.driver_version,
        warm_state,
        layout_version,
        dynamic_flags,
    )
}

/// Parses a `content-keys.idx` file, ignoring it if the header does not match `expected_header`.
pub(crate) fn parse_index(text: &str, expected_header: &str) -> HashMap<u128, (u64, u64)> {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(expected_header) {
        return HashMap::new();
    }
    let mut map = HashMap::new();
    for line in lines {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(bytes), Some(ms)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if k.len() != 32 {
            continue;
        }
        if let (Ok(key), Ok(spirv_bytes), Ok(compile_ms)) = (u128::from_str_radix(k, 16), bytes.parse(), ms.parse()) {
            map.insert(key, (spirv_bytes, compile_ms));
        }
    }
    map
}

fn index_path() -> Option<PathBuf> {
    if victory_vulkan::pipeline_binary::binary_wanted() {
        return victory_vulkan::pipeline_binary::directory().map(|d| d.join(INDEX_FILE));
    }
    crate::pipeline::vk_cache::directory().map(|d| d.join(INDEX_FILE))
}

fn load_disk_index(path: Option<PathBuf>, header: String) -> DiskIndex {
    let mut entries = HashMap::new();
    let mut valid_header = false;
    if let Some(ref p) = path
        && let Ok(file) = File::open(p)
    {
        let mut reader = BufReader::new(file);
        let mut first = String::new();
        if reader.read_line(&mut first).is_ok() && first.trim() == header {
            valid_header = true;
            for line in reader.lines().map_while(Result::ok) {
                let mut parts = line.split_whitespace();
                let (Some(k), Some(bytes), Some(ms)) = (parts.next(), parts.next(), parts.next()) else {
                    continue;
                };
                if k.len() == 32
                    && let (Ok(key), Ok(spirv_bytes), Ok(compile_ms)) =
                        (u128::from_str_radix(k, 16), bytes.parse(), ms.parse())
                {
                    entries.insert(key, (spirv_bytes, compile_ms));
                }
            }
        }
    }
    let writer = path.as_deref().and_then(|p| open_index_writer(p, &header, valid_header));
    DiskIndex { header, path, writer, entries }
}

fn open_index_writer(path: &Path, header: &str, valid_header: bool) -> Option<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    if !valid_header {
        let tmp = path.with_extension(format!("idx.{}.new", std::process::id()));
        if fs::write(&tmp, format!("{header}\n")).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
    OpenOptions::new().create(true).append(true).open(path).ok()
}

fn disk_index(device: DeviceIdentity) -> &'static Mutex<DiskIndex> {
    DISK_INDEX.get_or_init(|| {
        let header = index_header(device, warm_state_version(), LAYOUT_VERSION, dynamic_state_flags());
        Mutex::new(load_disk_index(index_path(), header))
    })
}

fn record_disk_entry(device: DeviceIdentity, key: u128, spirv_bytes: u64, compile_ms: u64) {
    let mut idx = disk_index(device).lock();
    if idx.entries.contains_key(&key) {
        return;
    }
    idx.entries.insert(key, (spirv_bytes, compile_ms));
    if idx.writer.is_none()
        && let Some(path) = idx.path.clone()
    {
        let header = idx.header.clone();
        idx.writer = open_index_writer(&path, &header, true);
    }
    if let Some(ref mut w) = idx.writer {
        let _ = writeln!(w, "{} {spirv_bytes} {compile_ms}", format_key(key));
    }
}

fn lookup_disk_compile_ms(device: DeviceIdentity, key: u128) -> u64 {
    disk_index(device).lock().entries.get(&key).map_or(0, |&(_, ms)| ms)
}

/// Content key for a compute pipeline with final emitted SPIR-V `spirv`.
pub(crate) fn compute_pipeline_key(device: &Device, spirv: &[u8], heap_form: bool) -> u128 {
    let stages = [StageInput { stage: "compute", entry_point: "main", spirv }];
    let state = PipelineStateKey {
        is_compute: true,
        color: &[],
        depth: None,
        topology: 0,
        int_inputs: 0,
        element_count: 0,
        dual: false,
        heap_form,
        dynamic_state_flags: dynamic_state_flags(),
        layout_version: LAYOUT_VERSION,
        warm_state_version: warm_state_version(),
        device: DeviceIdentity::of(device),
    };
    compute_content_key(&stages, &state)
}

/// Content key for a graphics pipeline with final emitted stage SPIR-V bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn graphics_pipeline_key(
    device: &Device,
    stages: &[StageInput<'_>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    int_inputs: u32,
    element_count: usize,
    dual: bool,
) -> u128 {
    let state = PipelineStateKey {
        is_compute: false,
        color,
        depth,
        topology,
        int_inputs,
        element_count,
        dual,
        heap_form: false,
        dynamic_state_flags: dynamic_state_flags(),
        layout_version: LAYOUT_VERSION,
        warm_state_version: warm_state_version(),
        device: DeviceIdentity::of(device),
    };
    compute_content_key(stages, &state)
}

fn compute_cache() -> &'static Mutex<FxHashMap<u128, ComputeEntry>> {
    COMPUTE_CACHE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

/// Attempts to reuse an already-compiled live compute pipeline matching `key`.
/// Returns `Some((pipeline, store_backed))` for an immediate 0 ms hit, updating counters.
pub(crate) fn try_reuse_compute(key: u128, spirv_bytes: usize) -> Option<(Arc<Pipeline>, bool)> {
    if !enabled() {
        return None;
    }
    let mut cache = compute_cache().lock();
    let entry = cache.get(&key)?;
    if let Some(pipeline) = entry.pipeline.upgrade() {
        let saved_ms = entry.compile_ms;
        let store_backed = entry.store_backed;
        let bytes = if spirv_bytes > 0 { spirv_bytes as u64 } else { entry.spirv_bytes };
        drop(cache);
        HITS.fetch_add(1, Relaxed);
        SAVED_COMPILE_MS.fetch_add(saved_ms, Relaxed);
        BYTES_REUSED.fetch_add(bytes, Relaxed);
        return Some((pipeline, store_backed));
    }
    cache.remove(&key);
    None
}

/// Records the result of compiling or importing a compute pipeline under `key`.
pub(crate) fn record_compute_outcome(
    device: &Device,
    key: u128,
    pipeline: &Arc<Pipeline>,
    spirv_bytes: usize,
    compile_ms: u64,
    store_hit: bool,
) {
    if !enabled() {
        return;
    }
    let dev_id = DeviceIdentity::of(device);
    let saved_ms = if store_hit {
        let known = lookup_disk_compile_ms(dev_id, key);
        HITS.fetch_add(1, Relaxed);
        SAVED_COMPILE_MS.fetch_add(known, Relaxed);
        BYTES_REUSED.fetch_add(spirv_bytes as u64, Relaxed);
        known
    } else {
        MISSES.fetch_add(1, Relaxed);
        record_disk_entry(dev_id, key, spirv_bytes as u64, compile_ms);
        compile_ms
    };
    compute_cache().lock().insert(
        key,
        ComputeEntry {
            pipeline: Arc::downgrade(pipeline),
            spirv_bytes: spirv_bytes as u64,
            compile_ms: saved_ms,
            store_backed: store_hit,
        },
    );
}

/// Records a graphics pipeline outcome from its final emitted stage SPIR-V bytes
/// (no-op when shader bytes were dropped by `VICTORY_DROP_SHADER_BYTES`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_graphics_outcome(
    device: &Device,
    stages: &[(String, String, crate::spv_intern::Spv)],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
    store_hit: bool,
    compile_ms: u64,
) {
    if !enabled() || stages.is_empty() || stages.iter().any(|(_, _, spv)| spv.is_empty()) {
        return;
    }
    let inputs: Vec<StageInput<'_>> = stages
        .iter()
        .map(|(stage, _, spv)| StageInput { stage: stage.as_str(), entry_point: "main", spirv: spv })
        .collect();
    let spirv_bytes: u64 = inputs.iter().map(|s| s.spirv.len() as u64).sum();
    let int_inputs = crate::pipeline::vertex_layout::integer_inputs(elements);
    let dev_id = DeviceIdentity::of(device);
    let key = graphics_pipeline_key(device, &inputs, color, depth, topology, int_inputs, elements.len(), dual);
    if store_hit {
        let known = lookup_disk_compile_ms(dev_id, key);
        HITS.fetch_add(1, Relaxed);
        SAVED_COMPILE_MS.fetch_add(known, Relaxed);
        BYTES_REUSED.fetch_add(spirv_bytes, Relaxed);
    } else {
        MISSES.fetch_add(1, Relaxed);
        record_disk_entry(dev_id, key, spirv_bytes, compile_ms);
    }
}

#[cfg(test)]
#[path = "content_key_tests.rs"]
mod tests;
