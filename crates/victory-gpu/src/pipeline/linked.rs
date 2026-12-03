//! Pipelines made as linked libraries (`VICTORY_GPL=1`,
//! `docs/vulkan-dynamic-state.md`, step 8).
//!
//! The monolithic pipeline of `vulkan::make` compiles a vertex shader and a
//! pixel shader together, once per key. With every per-draw state dynamic the
//! key is {VS, PS, rectangle stage, pass formats}, and the same VS appears in
//! many keys. Here the four parts are separate objects, each made once for what
//! it depends on, and a pipeline is their link:
//!
//! | part | depends on |
//! |---|---|
//! | vertex-input interface | nothing (one for the run) |
//! | pre-rasterization shaders | the vertex shader, and whether a rectangle stage completes it |
//! | fragment shader | the pixel shader |
//! | fragment-output interface | the pass's colour and depth formats |

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHasher;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline, Stage};
use victory_vulkan::pipeline_library as library;

use super::Shader;

/// One part, with the SPIR-V of its stages for the frame dump.
struct Part {
    pipeline: Pipeline,
    stages: Vec<(String, String, Vec<u8>)>,
    /// A pre-rasterization part's vertex attributes. A shader that is another
    /// `Arc` with the same hash gets them from here when its part exists.
    inputs: Vec<(u32, u8)>,
}

type Slot = Arc<OnceLock<Option<Arc<Part>>>>;
type Parts = Mutex<HashMap<String, Slot, BuildHasherDefault<FxHasher>>>;

static PRE: OnceLock<Parts> = OnceLock::new();
static FRAGMENT: OnceLock<Parts> = OnceLock::new();
static OUTPUT: OnceLock<Parts> = OnceLock::new();
/// By the topology's class.
static VERTEX_INPUT: OnceLock<Parts> = OnceLock::new();

/// Parts made, by kind: pre-rasterization, fragment, output, vertex input.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `VICTORY_GPL=1`.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPL").is_some_and(|v| v == "1"))
}

/// How many parts of each kind exist: pre-rasterization, fragment, output, vertex input.
pub(crate) fn made() -> [u64; 4] {
    std::array::from_fn(|at| MADE[at].load(Ordering::Relaxed))
}

fn slot(parts: &'static OnceLock<Parts>, key: String) -> Slot {
    parts.get_or_init(Default::default).lock().entry(key).or_default().clone()
}

/// A shader as a module: its translation (a vertex shader's retyped for the
/// integer attributes of `elements`, `super::integer_inputs`), and the module
/// stage flags.
fn staged(
    device: &Device,
    shader: &Shader,
    elements: &[(u32, u32, u32)],
) -> Option<(victory_vulkan::device::ShaderModule, u8, victory_shaders::fast_cache::CachedSpirv)> {
    let stage = match shader.stage {
        "vertex" => 0u8,
        "pixel" => 1,
        _ => return None,
    };
    let (mut translation, _) =
        victory_shaders::fast_cache::translate_or_cached(shader.hash(), shader.container()).ok()?;
    if stage == 0 {
        shader.set_inputs(&translation.vertex_inputs);
        if let Some((_, spirv)) =
            super::integer_inputs::retyped(elements, &translation.vertex_inputs, &translation.spirv)
        {
            translation.spirv = spirv;
        }
    }
    let module = device.shader_module(&translation.spirv).ok()?;
    Some((module, stage, translation))
}

fn pre_raster(
    device: &Device,
    layout: &Layout,
    vs: &Shader,
    rects: bool,
    elements: &[(u32, u32, u32)],
) -> Option<Arc<Part>> {
    let (module, stage, translation) = staged(device, vs, elements)?;
    let flags = victory_vulkan::warm::stage_of(stage).ok()?;
    let mut stages = vec![(vs.stage.to_owned(), vs.hash().to_owned(), translation.spirv.clone())];
    let rect_module = rects.then(|| {
        let spirv = victory_spirv_emit::rect_gs::rect_list_gs(&translation.vertex_outputs);
        let made = device.shader_module(&spirv).ok()?;
        let flags = victory_vulkan::warm::stage_of(4).ok()?;
        Some((flags, made, spirv))
    });
    let mut infos = vec![Stage { stage: flags, module: &module }];
    let rect = match &rect_module {
        Some(Some((flags, made, spirv))) => {
            stages.push(("rect".to_owned(), String::new(), spirv.clone()));
            Some(Stage { stage: *flags, module: made })
        }
        Some(None) => return None,
        None => None,
    };
    infos.extend(rect);
    let cache = super::vk_cache::cache(device).map_or_else(Default::default, victory_vulkan::cache::Cache::handle);
    match library::pre_raster(device, layout, &infos, cache) {
        Ok(pipeline) => Some(Arc::new(Part { pipeline, stages, inputs: translation.vertex_inputs.clone() })),
        Err(e) => {
            tracing::warn!(%e, shader = vs.hash(), "a pre-rasterization library was refused");
            None
        }
    }
}

fn fragment(device: &Device, layout: &Layout, ps: &Shader) -> Option<Arc<Part>> {
    let (module, stage, translation) = staged(device, ps, &[])?;
    let flags = victory_vulkan::warm::stage_of(stage).ok()?;
    let cache = super::vk_cache::cache(device).map_or_else(Default::default, victory_vulkan::cache::Cache::handle);
    match library::fragment_shader(device, layout, &Stage { stage: flags, module: &module }, cache) {
        Ok(pipeline) => Some(Arc::new(Part {
            pipeline,
            stages: vec![(ps.stage.to_owned(), ps.hash().to_owned(), translation.spirv)],
            inputs: Vec::new(),
        })),
        Err(e) => {
            tracing::warn!(%e, shader = ps.hash(), "a fragment-shader library was refused");
            None
        }
    }
}

/// The pipeline for `shaders` (one vertex and one pixel shader) in a pass with
/// these formats, linked from its parts; `None` where a part cannot be made or
/// the shaders are not that shape (the caller then makes it whole).
pub(super) fn make(
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    shape: &super::topology::Topology,
    elements: &[(u32, u32, u32)],
) -> Option<(Pipeline, Vec<(String, String, Vec<u8>)>)> {
    if !library::missing(device).is_empty() {
        return None;
    }
    let vs = shaders.iter().find(|s| s.stage == "vertex")?;
    let ps = shaders.iter().find(|s| s.stage == "pixel")?;
    if shaders.len() != 2 {
        return None;
    }
    let rects = shape.rects;
    let cache = super::vk_cache::cache(device).map_or_else(Default::default, victory_vulkan::cache::Cache::handle);
    // The topology's class, as the whole pipeline names it (`vulkan::make`):
    // a rectangle list is a triangle list into the stage that completes it.
    let class = victory_vulkan::translate::topology(shape.vulkan).ok();
    let vertex_input = slot(&VERTEX_INPUT, format!("{class:?}"))
        .get_or_init(|| {
            MADE[3].fetch_add(1, Ordering::Relaxed);
            library::vertex_input(device, class, cache)
                .map_err(|e| tracing::warn!(%e, "a vertex-input library was refused"))
                .ok()
                .map(|pipeline| Arc::new(Part { pipeline, stages: Vec::new(), inputs: Vec::new() }))
        })
        .clone()?;
    // Keyed like the whole pipeline on the integer attributes
    // (`vulkan::key_with_vertex`): a retyped module is another part.
    let ints = super::vertex_layout::integer_inputs(elements);
    let count = if ints == 0 { 0 } else { elements.len() };
    let pre = slot(&PRE, format!("{}|{rects}|{ints:x}|{count}", vs.hash()))
        .get_or_init(|| {
            MADE[0].fetch_add(1, Ordering::Relaxed);
            pre_raster(device, layout, vs, rects, elements)
        })
        .clone()?;
    // The vertex input a list states is read off the shader (`dynamic`).
    vs.set_inputs(&pre.inputs);
    let fragment = slot(&FRAGMENT, ps.hash().to_owned())
        .get_or_init(|| {
            MADE[1].fetch_add(1, Ordering::Relaxed);
            fragment(device, layout, ps)
        })
        .clone()?;
    let formats: Vec<_> = color.iter().map(|&bits| victory_vulkan::stream::handles::format(bits)).collect();
    let depth_format = depth.map(victory_vulkan::stream::handles::format);
    let output = slot(&OUTPUT, format!("{color:?}|{depth:?}"))
        .get_or_init(|| {
            MADE[2].fetch_add(1, Ordering::Relaxed);
            library::fragment_output(device, &formats, depth_format, cache).ok().map(|pipeline| Arc::new(Part { pipeline, stages: Vec::new(), inputs: Vec::new() }))
        })
        .clone()?;
    let linked = library::link(
        device,
        layout,
        &[&vertex_input.pipeline, &pre.pipeline, &fragment.pipeline, &output.pipeline],
        cache,
    )
    .map_err(|e| tracing::warn!(%e, "linking a pipeline's libraries failed"))
    .ok()?;
    let stages = pre.stages.iter().chain(&fragment.stages).cloned().collect();
    Some((linked, stages))
}
