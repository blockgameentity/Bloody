//! The shader parts of a linked pipeline, made from translations.
//!
//! Shared by a run (`super::make`) and `victory precompile`
//! (`super::precompile`): a part precompile made is a pipeline-cache hit for a
//! run only when both create it identically, so there is one way to create it.

use super::super::spirv_override;
use victory_shaders::fast_cache::CachedSpirv;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline, Stage};
use victory_vulkan::pipeline_library as library;

/// One part, with the SPIR-V of its stages for the frame dump.
pub(crate) struct Part {
    pub(crate) pipeline: Pipeline,
    pub(crate) stages: Vec<(String, String, Vec<u8>)>,
    /// A pre-rasterization part's vertex attributes. A shader that is another
    /// `Arc` with the same hash gets them from here when its part exists.
    pub(crate) inputs: Vec<(u32, u8)>,
    pub(crate) description: Option<victory_vulkan::pipeline_binary::PartDescription>,
    pub(crate) big: bool,
}

impl Part {
    /// A part with no shader of its own (vertex input, fragment output).
    pub(crate) fn bare(
        device: &Device,
        pipeline: Pipeline,
        kind: &'static str,
        configure: impl FnOnce(&mut victory_vulkan::pipeline_binary::PartDescription),
    ) -> Part {
        let description = victory_vulkan::pipeline_binary::active(device).then(|| {
            let mut desc = victory_vulkan::pipeline_binary::PartDescription {
                kind,
                ..Default::default()
            };
            configure(&mut desc);
            desc
        });
        Part {
            pipeline,
            stages: Vec::new(),
            inputs: Vec::new(),
            description,
            big: false,
        }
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
fn keep_spirv_bytes() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        std::env::var_os("VICTORY_FRAME_DUMP").is_some_and(|v| !v.is_empty())
            || std::env::var_os("VICTORY_CAPTURE").is_some_and(|v| !v.is_empty() && v != "0")
            || std::env::var_os("VICTORY_DROP_SHADER_BYTES").is_some_and(|v| v == "0")
    })
}

pub(crate) fn kept_bytes(spirv: &[u8]) -> Vec<u8> {
    if keep_spirv_bytes() {
        spirv.to_vec()
    } else {
        Vec::new()
    }
}

fn trim_after_compile(spirv_bytes: usize) {
    if spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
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
    drop(_big_guard);
    trim_after_compile(spirv_bytes);
    let pipeline = pipeline?;
    let description = victory_vulkan::pipeline_binary::active(device).then(|| {
        victory_vulkan::pipeline_binary::PartDescription {
            kind: "pre-rasterization",
            stages: infos
                .iter()
                .map(victory_vulkan::pipeline_binary::StageDescription::new)
                .collect(),
            rectangles: rects,
            ..Default::default()
        }
    });
    Ok(Part {
        pipeline,
        stages,
        inputs: translation.vertex_inputs.clone(),
        description,
        big,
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
    let stage = Stage {
        stage: victory_vulkan::warm::stage_of(6)?,
        module: &module,
    };
    let class = super::super::async_make::graphics_class_for_hash(hash);
    let big = spirv_bytes > super::super::async_make::BIG_GRAPHICS_LOCK_SPIRV;
    let _big_guard = super::super::async_make::graphics_compile_lock(class, spirv_bytes);
    let pipeline = library::pre_raster(device, layout, std::slice::from_ref(&stage), cache!(device));
    drop(_big_guard);
    trim_after_compile(spirv_bytes);
    let pipeline = pipeline?;
    let description = victory_vulkan::pipeline_binary::active(device).then(|| {
        victory_vulkan::pipeline_binary::PartDescription {
            kind: "pre-rasterization",
            stages: vec![victory_vulkan::pipeline_binary::StageDescription::new(
                &stage,
            )],
            ..Default::default()
        }
    });
    Ok(Part {
        pipeline,
        stages: vec![(
            "mesh".to_owned(),
            hash.to_owned(),
            kept_bytes(&mesh),
        )],
        inputs: Vec::new(),
        description,
        big,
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
    let stage = Stage {
        stage: victory_vulkan::warm::stage_of(1)?,
        module: &module,
    };
    let class = super::super::async_make::graphics_class_for_hash(hash);
    let big = spirv_bytes > super::super::async_make::BIG_GRAPHICS_LOCK_SPIRV;
    let _big_guard = super::super::async_make::graphics_compile_lock(class, spirv_bytes);
    let pipeline = library::fragment_shader(device, layout, &stage, cache!(device));
    drop(_big_guard);
    trim_after_compile(spirv_bytes);
    let pipeline = pipeline?;
    let description = victory_vulkan::pipeline_binary::active(device).then(|| {
        victory_vulkan::pipeline_binary::PartDescription {
            kind: "fragment-shader",
            stages: vec![victory_vulkan::pipeline_binary::StageDescription::new(
                &stage,
            )],
            ..Default::default()
        }
    });
    Ok(Part {
        pipeline,
        stages: vec![(
            "pixel".to_owned(),
            hash.to_owned(),
            kept_bytes(&pixel),
        )],
        inputs: Vec::new(),
        description,
        big,
    })
}
