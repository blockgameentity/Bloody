//! Opt-in `VK_KHR_pipeline_binary` reuse and export for pipelines.
//!
//! When `VICTORY_PIPELINE_BINARIES=1` is set and the device enables
//! `VK_KHR_pipeline_binary`, `victory precompile` exports driver binaries into
//! `BinaryStore` (`export.rs`) and runtime creates look up stored entries
//! before compiling. Every miss or refusal repeats the ordinary create: no
//! pipeline depends on a binary being present. Keys contain final SPIR-V and
//! fixed state, never process-local handles.

mod export;
#[cfg(test)]
mod tests;

pub use export::{capture_flags, publish, publish_compute};

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use ash::vk;
use victory_pipeline::{BinaryStore, Driver};

use crate::device::Device;
use crate::pipeline::{Layout, Stage};

/// Only `VICTORY_PIPELINE_BINARIES=1` opts in. The store is read-only here.
pub(crate) fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled(std::env::var("VICTORY_PIPELINE_BINARIES").ok().as_deref()))
}

fn directory() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("VICTORY_PIPELINE_BINARY_DIR") {
        return Some(PathBuf::from(custom));
    }
    victory_core::Config::load()
        .ok()?
        .cache_subdir("pipeline-binaries")
        .ok()
}

struct Shared {
    store: BinaryStore,
    driver: Driver,
    api: ash::khr::pipeline_binary::Device,
}

static SHARED: OnceLock<Option<Arc<Shared>>> = OnceLock::new();

/// Whether `VICTORY_PIPELINE_BINARIES=1` is set, the device enabled
/// `VK_KHR_pipeline_binary`, and the `BinaryStore` opened cleanly.
pub fn active(device: &Device) -> bool {
    shared(device).is_some()
}

/// Whether `description` already has a stored binary for this driver.
pub fn contains(device: &Device, description: &Description) -> bool {
    let Some(shared) = shared(device) else {
        return false;
    };
    let translation = description.translation();
    let desc_bytes = description.bytes();
    let name = key_for(&translation, &desc_bytes);
    shared.store.contains(&shared.driver, &name, &desc_bytes)
}

fn shared(device: &Device) -> Option<&'static Arc<Shared>> {
    SHARED
        .get_or_init(|| {
            if !requested() || !device.extensions.pipeline_binary {
                return None;
            }
            let root = directory()?;
            let store = match BinaryStore::open(&root) {
                Ok(store) => store,
                Err(why) => {
                    tracing::warn!(%why, ?root, "pipeline binaries disabled: store unavailable");
                    return None;
                }
            };
            let mut ids = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default();
            props.p_next = std::ptr::from_mut(&mut ids).cast::<c_void>();
            // SAFETY: the physical device belongs to this live instance, and
            // both property structs outlive the query.
            unsafe {
                device
                    .instance()
                    .get_physical_device_properties2(device.physical(), &mut props)
            };
            let driver = Driver::from_bytes(ids.driver_uuid);
            let api = ash::khr::pipeline_binary::Device::load(device.instance(), device.device());
            tracing::info!(root = ?store.root(), driver = %driver.to_hex(), "pipeline binaries enabled");
            Some(Arc::new(Shared { store, driver, api }))
        })
        .as_ref()
}

/// The inputs of a whole pipeline or one library part. `kind` distinguishes
/// otherwise identical inputs used for different Vulkan pipeline shapes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartDescription {
    pub kind: &'static str,
    pub stages: Vec<StageDescription>,
    pub color: Vec<i32>,
    pub depth: Option<i32>,
    pub topology: Option<i32>,
    pub integer_inputs: Vec<(u32, u8)>,
    pub rectangles: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageDescription {
    pub stage: u32,
    pub spirv: Vec<u8>,
    /// `(constant id, value)` pairs of the module's specialization (literal
    /// S# dense indices differ per process): same SPIR-V, other values, other
    /// pipeline.
    pub spec: Vec<u32>,
}

pub fn format_topology(topology: vk::PrimitiveTopology) -> i32 {
    topology.as_raw()
}

impl StageDescription {
    pub fn new(stage: &Stage<'_>) -> Self {
        Self {
            stage: stage.stage.as_raw(),
            spirv: bytemuck::cast_slice(stage.module.code()).to_vec(),
            spec: stage.module.spec_values(),
        }
    }
}

/// A stable pipeline identity, including each library's creation inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Description {
    layout: Vec<u8>,
    parts: Vec<PartDescription>,
    optimized: Option<bool>,
}

impl Description {
    pub fn graphics(
        layout: &Layout,
        stages: &[Stage<'_>],
        color: &[vk::Format],
        depth: Option<vk::Format>,
        state: &crate::pipeline::Graphics,
    ) -> Self {
        Self {
            layout: layout.binary_key().to_vec(),
            parts: vec![PartDescription {
                kind: "graphics",
                stages: stages.iter().map(StageDescription::new).collect(),
                color: color.iter().map(|f| f.as_raw()).collect(),
                depth: depth.map(|f| f.as_raw()),
                topology: Some(state.topology().as_raw()),
                ..PartDescription::default()
            }],
            optimized: None,
        }
    }

    pub fn compute(layout: &Layout, module: &crate::device::ShaderModule) -> Self {
        Self {
            layout: layout.binary_key().to_vec(),
            parts: vec![PartDescription {
                kind: "compute",
                stages: vec![StageDescription {
                    stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                    spirv: bytemuck::cast_slice(module.code()).to_vec(),
                    spec: module.spec_values(),
                }],
                ..PartDescription::default()
            }],
            optimized: None,
        }
    }

    pub fn linked(
        layout: &Layout,
        part_count: usize,
        parts: Vec<PartDescription>,
        optimized: bool,
    ) -> Self {
        debug_assert_eq!(part_count, parts.len());
        Self {
            layout: layout.binary_key().to_vec(),
            parts,
            optimized: Some(optimized),
        }
    }

    pub fn part(layout: &Layout, part: PartDescription) -> Self {
        Self {
            layout: layout.binary_key().to_vec(),
            parts: vec![part],
            optimized: None,
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_bytes(&mut out, b"victory-pipeline-binary-v1\0");
        put_bytes(&mut out, &self.layout);
        put_u32(&mut out, self.parts.len() as u32);
        for part in &self.parts {
            put_bytes(&mut out, part.kind.as_bytes());
            put_u32(&mut out, part.stages.len() as u32);
            for stage in &part.stages {
                put_u32(&mut out, stage.stage);
                put_bytes(&mut out, &stage.spirv);
                // Only a specialized stage adds to the key, so every other key stays.
                if !stage.spec.is_empty() {
                    put_bytes(&mut out, b"spec");
                    put_u32(&mut out, stage.spec.len() as u32);
                    for v in &stage.spec {
                        put_u32(&mut out, *v);
                    }
                }
            }
            put_u32(&mut out, part.color.len() as u32);
            for format in &part.color {
                put_u32(&mut out, *format as u32);
            }
            put_option_u32(&mut out, part.depth);
            put_option_u32(&mut out, part.topology);
            put_u32(&mut out, part.integer_inputs.len() as u32);
            for &(location, components) in &part.integer_inputs {
                put_u32(&mut out, location);
                put_u32(&mut out, u32::from(components));
            }
            put_u32(&mut out, u32::from(part.rectangles));
        }
        put_u32(&mut out, u32::from(self.optimized.is_some()));
        if let Some(optimized) = self.optimized {
            put_u32(&mut out, u32::from(optimized));
        }
        out
    }

    /// One stage is named by its final SPIR-V (16 hex); a group by the digest
    /// of its ordered stage/SPIR-V hashes (32 hex). Both are valid store keys.
    pub fn translation(&self) -> String {
        let mut stages = self.parts.iter().flat_map(|part| &part.stages);
        let Some(first) = stages.next() else {
            return victory_core::hash::hash(b"no-shader").to_hex();
        };
        if stages.next().is_none() {
            return victory_core::hash::hash(&first.spirv).to_hex()[..16].to_owned();
        }
        let mut hash = victory_core::hash::Hasher::new();
        for part in &self.parts {
            for stage in &part.stages {
                hash.update(&stage.stage.to_le_bytes());
                hash.update(victory_core::hash::hash(&stage.spirv).as_bytes());
            }
        }
        hash.finalize().to_hex()
    }
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_option_u32(out: &mut Vec<u8>, value: Option<i32>) {
    put_u32(out, u32::from(value.is_some()));
    if let Some(value) = value {
        put_u32(out, value as u32);
    }
}

fn key_for(translation: &str, description: &[u8]) -> String {
    let mut hash = victory_core::hash::Hasher::new();
    hash.update(b"victory-pipeline-binary-translation-v1\0");
    hash.update(&(translation.len() as u64).to_le_bytes());
    hash.update(translation.as_bytes());
    hash.update(&(description.len() as u64).to_le_bytes());
    hash.update(description);
    hash.finalize().to_hex()
}

/// A miss calls `create` exactly once with the original chain. An imported
/// entry gets one attempt; any failure retries the original chain.
pub(crate) fn create<T>(
    device: &Device,
    description: &Description,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
    p_next: *const c_void,
    mut create: impl FnMut(*const c_void) -> Result<T, String>,
) -> Result<T, String> {
    let Some(shared) = shared(device) else {
        return create(p_next);
    };
    let translation = description.translation();
    let description = description.bytes();
    let name = key_for(&translation, &description);
    let bytes = shared.store.read(&shared.driver, &name, &description);
    let result = create_with_bytes(bytes.as_deref(), p_next, &mut create, |bytes, create| {
        import_with(device, shared, create_info, bytes, p_next, create)
    });
    if let Err(why) = &result {
        tracing::debug!(translation, %why, "pipeline binary not used; compiled normally");
    }
    result
}

/// Device-independent portion of the fallback: a miss and an empty entry go
/// straight to the ordinary create. `import` is supplied by the Vulkan path
/// and by the CPU test, which must not need a real driver.
fn create_with_bytes<T>(
    bytes: Option<&[u8]>,
    p_next: *const c_void,
    create: &mut impl FnMut(*const c_void) -> Result<T, String>,
    import: impl FnOnce(&[u8], &mut dyn FnMut(*const c_void) -> Result<T, String>) -> Result<T, String>,
) -> Result<T, String> {
    match bytes {
        Some(bytes) if !bytes.is_empty() => match import(bytes, create) {
            Ok(pipeline) => Ok(pipeline),
            Err(_) => create(p_next),
        },
        _ => create(p_next),
    }
}

fn import_with<T>(
    device: &Device,
    shared: &Shared,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
    bytes: &[u8],
    p_next: *const c_void,
    create: &mut (impl FnMut(*const c_void) -> Result<T, String> + ?Sized),
) -> Result<T, String> {
    let mut pipeline_key = vk::PipelineBinaryKeyKHR::default();
    // SAFETY: this is the same chain as the ordinary create, and the key
    // outlives the query.
    let result = unsafe {
        (shared.api.fp().get_pipeline_key_khr)(
            device.device().handle(),
            create_info,
            &mut pipeline_key,
        )
    };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineKeyKHR: {result}"));
    }
    if pipeline_key.key_size == 0
        || pipeline_key.key_size as usize > vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR
    {
        return Err(format!(
            "vkGetPipelineKeyKHR returned invalid key size {}",
            pipeline_key.key_size
        ));
    }
    // Import takes a mutable pointer in the extension: give the driver its own
    // copy, not the store's shared byte vector.
    let mut owned = bytes.to_vec();
    let data = [vk::PipelineBinaryDataKHR::default().data(&mut owned)];
    let keys = [pipeline_key];
    let keys_and_data = vk::PipelineBinaryKeysAndDataKHR::default()
        .pipeline_binary_keys(&keys)
        .pipeline_binary_data(&data);
    let making = vk::PipelineBinaryCreateInfoKHR::default().keys_and_data_info(&keys_and_data);
    let mut handles = [vk::PipelineBinaryKHR::null()];
    let mut output = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
    // SAFETY: all arrays and create structs live across the call, and the key
    // was returned by this driver for this exact chain.
    let result = unsafe {
        (shared.api.fp().create_pipeline_binaries_khr)(
            device.device().handle(),
            &making,
            std::ptr::null(),
            &mut output,
        )
    };
    if result != vk::Result::SUCCESS {
        // Vulkan specifies output handles only on success; do not inspect a
        // possibly unwritten driver output array on an error return.
        return Err(format!("vkCreatePipelineBinariesKHR: {result}"));
    }
    let binary = unsafe { *output.p_pipeline_binaries };
    if output.pipeline_binary_count != 1 || binary == vk::PipelineBinaryKHR::null() {
        destroy_partial(device, shared, binary, output.pipeline_binary_count);
        return Err(format!(
            "vkCreatePipelineBinariesKHR returned {} binaries",
            output.pipeline_binary_count
        ));
    }
    let binaries = [binary];
    let mut info = vk::PipelineBinaryInfoKHR::default().pipeline_binaries(&binaries);
    info.p_next = p_next;
    let created = create(std::ptr::from_ref(&info).cast::<c_void>());
    // SAFETY: this call owns the imported binary, and the create no longer
    // borrows it. It is destroyed on success and every failure path.
    unsafe {
        (shared.api.fp().destroy_pipeline_binary_khr)(
            device.device().handle(),
            binary,
            std::ptr::null(),
        )
    };
    created
}

fn destroy_partial(device: &Device, shared: &Shared, handle: vk::PipelineBinaryKHR, count: u32) {
    if count == 0 || handle == vk::PipelineBinaryKHR::null() {
        return;
    }
    // SAFETY: the driver reported success, but an invalid/null result is
    // cleaned up defensively before the caller compiles normally.
    unsafe {
        (shared.api.fp().destroy_pipeline_binary_khr)(
            device.device().handle(),
            handle,
            std::ptr::null(),
        )
    };
}
