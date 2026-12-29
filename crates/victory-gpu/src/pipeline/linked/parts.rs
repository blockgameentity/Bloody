//! The shader parts of a linked pipeline, made from translations.
//!
//! Shared by a run (`super::make`) and `victory precompile`
//! (`super::precompile`): a part precompile made is a pipeline-cache hit for a
//! run only when both create it identically, so there is one way to create it.

use super::super::spirv_override;
pub(crate) use crate::spv_intern::Spv;
use victory_shaders::fast_cache::CachedSpirv;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline, Stage};
use victory_vulkan::pipeline_library as library;

/// One part, with the SPIR-V of its stages for the frame dump.
pub(crate) struct Part {
    pub(crate) pipeline: Pipeline,
    pub(crate) stages: Vec<(String, String, Spv)>,
    /// A pre-rasterization part's vertex attributes. A shader that is another
    /// `Arc` with the same hash gets them from here when its part exists.
    pub(crate) inputs: Vec<(u32, u8)>,
    pub(crate) big: bool,
    /// `true` when created as a binary-store hit (fast reloadable on eviction).
    pub(crate) store_backed: bool,
}

impl Part {
    /// A part with no shader of its own (vertex input, fragment output).
    pub(crate) fn bare(pipeline: Pipeline) -> Part {
        Part { pipeline, stages: Vec::new(), inputs: Vec::new(), big: false, store_backed: false }
    }
}

/// The run's pipeline cache, or the null handle.
macro_rules! cache {
    ($device:expr) => {
        crate::pipeline::vk_cache::cache($device)
            .map_or_else(Default::default, victory_vulkan::cache::Cache::handle)
    };
}
pub(crate) use cache;

/// Whether to retain SPIR-V bytes on cached GPL `Part`s and `Linked` pipelines
/// (O6): only needed when `VICTORY_FRAME_DUMP` is active or opted out via
/// `VICTORY_DROP_SHADER_BYTES=0`.
#[inline]
fn keep_spirv_bytes() -> bool {
    static KEEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match KEEP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_keep_spirv_bytes(&KEEP),
    }
}

#[cold]
fn init_keep_spirv_bytes(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_FRAME_DUMP").is_some_and(|v| !v.is_empty())
        || std::env::var_os("VICTORY_CAPTURE").is_some_and(|v| !v.is_empty() && v != "0")
        || std::env::var_os("VICTORY_DROP_SHADER_BYTES").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

pub(crate) fn kept_bytes(spirv: &[u8]) -> Spv {
    if keep_spirv_bytes() {
        crate::spv_intern::intern(spirv)
    } else {
        crate::spv_intern::empty()
    }
}

fn trim_after_compile(spirv_bytes: usize, store_backed: bool) {
    super::super::store_prefetch::boot_fast_v2::trim_after_pipeline(spirv_bytes, store_backed);
}

/// The pre-rasterization part of vertex shader `hash`: `translation` as it
/// stands (a run has already retyped its integer attributes), and the stage
/// that completes a rectangle list's fourth corner when `rects`.
pub(crate) fn pre_raster(
    device: &Device,
    layout: &Layout,
    hash: &str,
    translation: &CachedSpirv,
    rects: bool,
) -> Result<Part, String> {
    let vertex = spirv_override::apply("vertex", hash, &translation.spirv);
    let spirv_bytes = vertex.len();
    let module = device.shader_module(&vertex)?;
    super::super::sampler_state::learn_module(&module);
    let flags = victory_vulkan::warm::stage_of(0)?;
    let mut stages = vec![("vertex".to_owned(), hash.to_owned(), kept_bytes(&vertex))];
    let rect = if rects {
        let spirv = victory_spirv_emit::rect_gs::rect_list_gs(&translation.vertex_outputs);
        let made = device.shader_module(&spirv)?;
        stages.push(("rect".to_owned(), String::new(), kept_bytes(&spirv)));
        Some((victory_vulkan::warm::stage_of(4)?, made))
    } else {
        None
    };
    let mut infos = vec![Stage {
        stage: flags,
        module: &module,
    }];
    infos.extend(rect.iter().map(|(stage, module)| Stage {
        stage: *stage,
        module,
    }));
    let class = super::super::async_make::graphics_class_for_hash(hash);
    let big = spirv_bytes > super::super::async_make::BIG_GRAPHICS_LOCK_SPIRV;
    let _big_guard = super::super::async_make::graphics_compile_lock(class, spirv_bytes);
    let pipeline = library::pre_raster(device, layout, &infos, cache!(device));
    let store_backed = pipeline.is_ok()
        && victory_vulkan::pipeline_binary::active(device)
        && victory_vulkan::pipeline_binary::last_create_was_store_hit();
    drop(_big_guard);
    trim_after_compile(spirv_bytes, store_backed);
    let pipeline = pipeline?;
    Ok(Part {
        pipeline,
        stages,
        inputs: translation.vertex_inputs.clone(),
        big,
        store_backed,
    })
}

/// The pre-rasterization part of mesh shader `hash` (`VK_EXT_mesh_shader`).
pub(crate) fn pre_raster_mesh(
    device: &Device,
    layout: &Layout,
    hash: &str,
    translation: &CachedSpirv,
) -> Result<Part, String> {
    let mesh = spirv_override::apply("mesh", hash, &translation.spirv);
    let spirv_bytes = mesh.len();
    let module = device.shader_module(&mesh)?;
    super::super::sampler_state::learn_module(&module);
    let stage = Stage {
        stage: victory_vulkan::warm::stage_of(6)?,
        module: &module,
    };
    let class = super::super::async_make::graphics_class_for_hash(hash);
    let big = spirv_bytes > super::super::async_make::BIG_GRAPHICS_LOCK_SPIRV;
    let _big_guard = super::super::async_make::graphics_compile_lock(class, spirv_bytes);
    let pipeline = library::pre_raster(device, layout, std::slice::from_ref(&stage), cache!(device));
    let store_backed = pipeline.is_ok()
        && victory_vulkan::pipeline_binary::active(device)
        && victory_vulkan::pipeline_binary::last_create_was_store_hit();
    drop(_big_guard);
    trim_after_compile(spirv_bytes, store_backed);
    let pipeline = pipeline?;
    Ok(Part {
        pipeline,
        stages: vec![(
            "mesh".to_owned(),
            hash.to_owned(),
            kept_bytes(&mesh),
        )],
        inputs: Vec::new(),
        big,
        store_backed,
    })
}

/// The fragment-shader part of pixel shader `hash`.
pub(crate) fn fragment(
    device: &Device,
    layout: &Layout,
    hash: &str,
    translation: &CachedSpirv,
) -> Result<Part, String> {
    let pixel = spirv_override::apply("pixel", hash, &translation.spirv);
    let spirv_bytes = pixel.len();
    let module = device.shader_module(&pixel)?;
    super::super::sampler_state::learn_module(&module);
    let stage = Stage {
        stage: victory_vulkan::warm::stage_of(1)?,
        module: &module,
    };
    let class = super::super::async_make::graphics_class_for_hash(hash);
    let big = spirv_bytes > super::super::async_make::BIG_GRAPHICS_LOCK_SPIRV;
    let _big_guard = super::super::async_make::graphics_compile_lock(class, spirv_bytes);
    let pipeline = library::fragment_shader(device, layout, &stage, cache!(device));
    let store_backed = pipeline.is_ok()
        && victory_vulkan::pipeline_binary::active(device)
        && victory_vulkan::pipeline_binary::last_create_was_store_hit();
    drop(_big_guard);
    trim_after_compile(spirv_bytes, store_backed);
    let pipeline = pipeline?;
    Ok(Part {
        pipeline,
        stages: vec![(
            "pixel".to_owned(),
            hash.to_owned(),
            kept_bytes(&pixel),
        )],
        inputs: Vec::new(),
        big,
        store_backed,
    })
}
