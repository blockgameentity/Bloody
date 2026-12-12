//! Pipelines made as linked libraries (the default; `VICTORY_GPL=0` off,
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
//! | vertex-input interface | the topology's class |
//! | pre-rasterization shaders | the vertex shader, its integer attributes, and whether a rectangle stage completes it |
//! | fragment shader | the pixel shader |
//! | fragment-output interface | the pass's colour and depth formats |
//!
//! The shader parts depend on nothing a draw states, so `victory precompile`
//! makes them ahead of a run ([`precompile`]) into the pipeline cache a run
//! reads; the report's `gpl_*_cached` counters say how many a run found there.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHasher;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline};
use victory_vulkan::pipeline_library as library;

use super::Shader;

pub(super) mod parts;
pub mod precompile;

use parts::{Part, cache};

type Slot = Arc<OnceLock<Option<Arc<Part>>>>;
type Parts = Mutex<HashMap<String, Slot, BuildHasherDefault<FxHasher>>>;

static PRE: OnceLock<Parts> = OnceLock::new();
static FRAGMENT: OnceLock<Parts> = OnceLock::new();
static OUTPUT: OnceLock<Parts> = OnceLock::new();
/// By the topology's class.
static VERTEX_INPUT: OnceLock<Parts> = OnceLock::new();

/// On by default: `VICTORY_GPL=0` makes every pipeline whole, the old way. A
/// device without the extension makes them whole anyway (`make`).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_GPL").is_some_and(|v| v == "0"))
}

fn slot(parts: &'static OnceLock<Parts>, key: String) -> Slot {
    parts
        .get_or_init(Default::default)
        .lock()
        .entry(key)
        .or_default()
        .clone()
}

/// The part under `key`, made by `init` when nobody has made it yet. A part
/// the driver refused with `VK_ERROR_UNKNOWN` is forgotten, so the next link
/// that needs it asks the driver again (`super::driver_retry`); any other
/// refusal stays for the run.
fn part(
    parts: &'static OnceLock<Parts>,
    key: String,
    init: impl FnOnce() -> Option<Arc<Part>>,
) -> Option<Arc<Part>> {
    let held = slot(parts, key.clone());
    let mut transient = false;
    let got = held
        .get_or_init(|| {
            let (made, noted) = super::driver_retry::scoped(init);
            transient = noted;
            made
        })
        .clone();
    if got.is_none() && transient && super::driver_retry::enabled() {
        let mut map = parts.get_or_init(Default::default).lock();
        if map.get(&key).is_some_and(|now| Arc::ptr_eq(now, &held)) {
            map.remove(&key);
            super::driver_retry::part_forgotten();
        }
    }
    got
}

/// What a linked pipeline was made from: its parts, kept for an optimised
/// relink of the same parts, and their stages for the frame dump.
pub(super) struct Linked {
    pub(super) stages: Vec<(String, String, Vec<u8>)>,
    parts: Vec<Arc<Part>>,
    description: Option<victory_vulkan::pipeline_binary::Description>,
    big: bool,
}

impl Linked {
    /// The same parts linked again with link-time optimisation: the
    /// pipeline the driver would have compiled whole.
    pub(super) fn optimized(&self, device: &Device, layout: &Layout) -> Result<Pipeline, String> {
        let parts: Vec<&Pipeline> = self.parts.iter().map(|part| &part.pipeline).collect();
        // Background LTO relinks run off `Lane::Background` with zero waiting
        // draws; share `big_compile_lock()` so they never stack 300 MiB driver
        // IR graphs on top of an active `GiantCompute` compile.
        let _big_guard = self.big.then(super::async_make::big_compile_lock);
        let result = library::link(
            device,
            layout,
            &parts,
            true,
            self.description.clone(),
            cache!(device),
        );
        drop(_big_guard);
        if self.big {
            victory_core::arena::trim();
        } else {
            victory_core::arena::trim_soon();
        }
        result
    }
}

/// The translation of `shader`, a vertex shader's with the integer attributes
/// of `elements` retyped (`super::integer_inputs`).
fn translation(
    shader: &Shader,
    elements: &[(u32, u32, u32)],
) -> Option<victory_shaders::fast_cache::CachedSpirv> {
    let (mut translation, _) =
        victory_shaders::fast_cache::translate_or_cached(shader.hash(), shader.container()).ok()?;
    crate::shader_traits::note(shader.hash(), &translation.spirv);
    if shader.stage == "pixel" {
        super::output_kinds::note(shader.hash(), &translation.spirv);
    }
    if shader.stage == "vertex" {
        shader.set_inputs(&translation.vertex_inputs);
        if let Some((_, spirv)) =
            super::integer_inputs::retyped(elements, &translation.vertex_inputs, &translation.spirv)
        {
            translation.spirv = spirv;
        }
    }
    Some(translation)
}

/// A part made by `make`, or `None` with the refusal logged. A shader part the
/// pipeline cache did not hold is named: it is what `victory precompile` did
/// not make (or made differently), compiled on the draw path instead.
fn made(what: &str, shader: &str, part: Result<Part, String>) -> Option<Arc<Part>> {
    if part.is_ok() && !shader.is_empty() && !library::last_was_cached() {
        tracing::info!(
            shader,
            what,
            "a {what} part was compiled: it was not in the pipeline cache"
        );
    }
    part.map_err(|e| {
        super::driver_retry::note(&e);
        tracing::warn!(%e, shader, "a {what} library was refused")
    })
    .ok()
    .map(Arc::new)
}

/// The pipeline for `shaders` (one vertex and one pixel shader) in a pass with
/// these formats, linked from its parts; `None` where a part cannot be made or
/// the shaders are not that shape (the caller then makes it whole).
/// `dual`: the dual-source variant, its own fragment-shader part (`<hash>|dual`).
#[allow(clippy::too_many_arguments)]
pub(super) fn make(
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    shape: &super::topology::Topology,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> Option<(Pipeline, Linked)> {
    if !library::missing(device).is_empty() {
        return None;
    }
    if shaders.len() != 2 {
        return None;
    }
    // The compute mesh fallback draws through a pull vertex shader, which needs the vertex-input
    // library a mesh part does not have: made whole (`vulkan::make`).
    if victory_shader::emit::mesh_fallback() && shaders.iter().any(|s| s.stage == "mesh") {
        return None;
    }
    let ps = shaders.iter().find(|s| s.stage == "pixel")?;
    let (vertex_input, pre) = if let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") {
        // Mesh graphics pipelines have no vertex-input library (3-part GPL:
        // pre-rasterization mesh + fragment shader + fragment output).
        let pre = part(&PRE, format!("mesh|{}", ms.hash()), || {
            let translation = translation(ms, &[])?;
            made(
                "pre-rasterization",
                ms.hash(),
                parts::pre_raster_mesh(device, layout, ms.hash(), &translation),
            )
        })?;
        (None, pre)
    } else {
        let vs = shaders.iter().find(|s| s.stage == "vertex")?;
        let rects = shape.rects;
        // The topology's class, as the whole pipeline names it (`vulkan::make`):
        // a rectangle list is a triangle list into the stage that completes it.
        let class = victory_vulkan::translate::topology(shape.vulkan).ok();
        let vertex_input = part(&VERTEX_INPUT, format!("{class:?}"), || {
            made(
                "vertex-input",
                "",
                library::vertex_input(device, class, cache!(device)).map(|pipeline| {
                    Part::bare(device, pipeline, "vertex-input", |desc| {
                        desc.topology = class.map(victory_vulkan::pipeline_binary::format_topology);
                    })
                }),
            )
        })?;
        // Keyed like the whole pipeline on the integer attributes
        // (`vulkan::key_with_vertex`): a retyped module is another part.
        let ints = super::vertex_layout::integer_inputs(elements);
        let count = if ints == 0 { 0 } else { elements.len() };
        let mut pre = part(
            &PRE,
            format!("{}|{rects}|{ints:x}|{count}", vs.hash()),
            || {
                let translation = translation(vs, elements)?;
                let named = format!("{} rects={rects} integer_inputs={ints:x}", vs.hash());
                made(
                    "pre-rasterization",
                    &named,
                    parts::pre_raster(device, layout, vs.hash(), &translation, rects),
                )
            },
        )?;
        // The vertex input a list states is read off the shader (`dynamic`).
        vs.set_inputs(&pre.inputs);
        // All attributes that differ in integer class participate in the part's
        // key. Their final SPIR-V is already included; this also records the
        // requested input shape that produced that retype.
        if let Some(pre) = Arc::get_mut(&mut pre)
            && let Some(desc) = pre.description.as_mut()
        {
            desc.integer_inputs = vs
                .inputs()
                .iter()
                .enumerate()
                .filter(|(index, _)| ints & (1 << index) != 0)
                .map(|(_, input)| *input)
                .collect();
        }
        (Some(vertex_input), pre)
    };
    // The dual-source variant is another module (`super::dual_source`), so another part;
    // every other pixel shader keeps the plain hash as its key.
    let fragment_key = if dual {
        format!("{}|dual", ps.hash())
    } else {
        ps.hash().to_owned()
    };
    let fragment = part(&FRAGMENT, fragment_key, || {
        let mut translation = translation(ps, &[])?;
        if let Some(spirv) = dual
            .then(|| super::dual_source::pixel(ps.hash(), &translation.spirv))
            .flatten()
        {
            translation.spirv = spirv;
        }
        made(
            "fragment-shader",
            ps.hash(),
            parts::fragment(device, layout, ps.hash(), &translation),
        )
    })?;
    // Its outputs against this pipeline's attachment formats (`super::output_kinds`); the
    // dual-source variant's `mrt1` blends into target 0, not target 1.
    if !dual {
        super::output_kinds::check(ps.hash(), color);
    }
    let formats: Vec<_> = color
        .iter()
        .map(|&bits| victory_vulkan::stream::handles::format(bits))
        .collect();
    let depth_format = depth.map(victory_vulkan::stream::handles::format);
    let output = part(&OUTPUT, format!("{color:?}|{depth:?}"), || {
        let part = library::fragment_output(device, &formats, depth_format, cache!(device));
        made(
            "fragment-output",
            "",
            part.map(|pipeline| {
                Part::bare(device, pipeline, "fragment-output", |desc| {
                    desc.color = color.to_vec();
                    desc.depth = depth;
                })
            }),
        )
    })?;
    let mut parts = Vec::with_capacity(4);
    if let Some(vi) = vertex_input {
        parts.push(vi);
    }
    let pre_idx = parts.len();
    parts.push(pre);
    let frag_idx = parts.len();
    parts.push(fragment);
    parts.push(output);
    let part_refs: Vec<&Pipeline> = parts.iter().map(|p| &p.pipeline).collect();
    let big = parts.iter().any(|p| p.big);
    let optimized = library::optimized();
    let binary_active = victory_vulkan::pipeline_binary::active(device);
    let part_descriptions = || {
        parts
            .iter()
            .filter_map(|p| p.description.clone())
            .collect::<Vec<_>>()
    };
    let initial_desc = binary_active.then(|| {
        victory_vulkan::pipeline_binary::Description::linked(
            layout,
            parts.len(),
            part_descriptions(),
            optimized,
        )
    });
    let is_lighting = super::vulkan::graphics_class_for_shaders(shaders).is_lighting();
    let _big_guard = (optimized && big).then(|| {
        if is_lighting {
            super::async_make::big_lighting_compile_lock()
        } else {
            super::async_make::big_graphics_compile_lock()
        }
    });
    let pipeline = library::link(
        device,
        layout,
        &part_refs,
        optimized,
        initial_desc,
        cache!(device),
    );
    drop(_big_guard);
    if optimized {
        if big {
            victory_core::arena::trim();
        } else {
            victory_core::arena::trim_soon();
        }
    }
    let pipeline = pipeline
        .map_err(|e| {
            super::driver_retry::note(&e);
            tracing::warn!(%e, "linking a pipeline's libraries failed")
        })
        .ok()?;
    let stages = parts[pre_idx]
        .stages
        .iter()
        .chain(&parts[frag_idx].stages)
        .cloned()
        .collect();
    let description = (binary_active && relinks()).then(|| {
        victory_vulkan::pipeline_binary::Description::linked(
            layout,
            parts.len(),
            part_descriptions(),
            true,
        )
    });
    Some((
        pipeline,
        Linked {
            stages,
            parts,
            description,
            big,
        },
    ))
}

/// Whether a fast-linked pipeline is linked again with link-time optimisation
/// on a worker, and bound in its place once it is (`VICTORY_GPL_RELINK=0`
/// keeps the fast link; `VICTORY_GPL_LTO=1` optimises up front instead).
pub(super) fn relinks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !library::optimized() && library::relink_enabled())
}
