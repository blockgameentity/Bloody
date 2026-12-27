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
pub(super) mod store_part;
mod evict;
pub(crate) use evict::counts as evict_counts;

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
#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_GPL").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Deferred destructor wrapper sent to [`crate::remap::retire`].
/// Measures glibc host memory released when the driver finally executes
/// `vkDestroyPipeline` after the timeline-safe retire margin.
struct RetiredPart {
    kind: usize,
    slot: Option<Slot>,
}

impl Drop for RetiredPart {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let around = crate::counters::driver_mem::Around::begin();
            drop(slot);
            let (freed, grew) = around.end();
            evict::note_part_drop_mem(self.kind, freed, grew);
        }
    }
}

/// Removes a finished, unreferenced part from `map` and queues it for
/// timeline-safe deferred destruction via `retire`.
fn drop_part_from_with(
    kind: usize,
    map: &Parts,
    key: &str,
    retire: impl FnOnce(RetiredPart),
) -> bool {
    let removed = {
        let mut map = map.lock();
        let can_drop = map.get(key).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && matches!(slot.get(), Some(Some(part)) if Arc::strong_count(part) == 1)
        });
        if can_drop { map.remove(key) } else { None }
    };
    let Some(slot) = removed else {
        return false;
    };
    retire(RetiredPart { kind, slot: Some(slot) });
    true
}

/// Removes a finished, unreferenced part from `map`, retiring it through
/// [`crate::remap::retire`] after releasing the map lock so `vkDestroyPipeline`
/// never runs synchronously under an active link or in-flight command buffer.
#[cfg(test)]
fn drop_part_from(map: &Parts, key: &str) -> bool {
    drop_part_from_with(0, map, key, |retired| {
        crate::remap::retire(Box::new(retired));
    })
}

/// Removes a finished, unreferenced part from its map (`evict`): `kind` 0
/// pre-rasterization, 1 fragment. Parts still being made or referenced by a
/// live `Linked` / `prelink::Ready` / concurrent `gather` stay.
fn drop_part(kind: usize, key: &str) -> bool {
    let Some(map) = [&PRE, &FRAGMENT][kind].get() else { return false };
    drop_part_from_with(kind, map, key, |retired| {
        crate::remap::retire(Box::new(retired));
    })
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

/// Who is asking for the parts of a pipeline.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// A build for a bind: the part is made if nobody has (a compile on a miss).
    Make,
    /// The boot prefetch: a part is made only from the binary store, on the calling thread. A
    /// store miss leaves the slot untouched (not a refusal for the run: the bind that needs
    /// the part makes it), and a made part is entered into the slot only if it is still empty.
    Prefetch,
}

/// [`part`] for `mode`.
fn part_for(
    mode: Mode,
    parts: &'static OnceLock<Parts>,
    key: String,
    init: impl FnOnce() -> Option<Arc<Part>>,
) -> Option<Arc<Part>> {
    if mode == Mode::Make {
        return part(parts, key, init);
    }
    let held = slot(parts, key);
    if let Some(got) = held.get() {
        return got.clone();
    }
    let made = victory_vulkan::pipeline_binary::store_only(init);
    if made.is_some() {
        let _ = held.set(made.clone());
    }
    made
}

/// What a linked pipeline was made from: its parts, kept for an optimised
/// relink of the same parts, and their stages for the frame dump.
pub(super) struct Linked {
    pub(super) stages: Vec<(String, String, crate::spv_intern::Spv)>,
    parts: Vec<Arc<Part>>,
    big: bool,
    pub(super) store_backed: bool,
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
        shader.translated().ok()?;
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

/// The module of `ps`'s fragment part: its translation, masked for a quad twin and rewritten for the dual-source variant.
fn fragment_translation(ps: &Shader, dual: bool) -> Option<victory_shaders::fast_cache::CachedSpirv> {
    let mut translation = translation(ps, &[])?;
    if let Some(spirv) = super::quad_mask::pixel(ps, &translation.spirv) {
        translation.spirv = spirv;
    }
    if let Some(spirv) = dual.then(|| super::dual_source::pixel(ps.hash(), &translation.spirv)).flatten() {
        translation.spirv = spirv;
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
    // A store-only create (the prefetch) that missed is not a refusal: nothing is logged or noted.
    let missed = part.is_err() && victory_vulkan::pipeline_binary::take_store_miss();
    part.map_err(|e| {
        if !missed {
            super::driver_retry::note(&e);
            tracing::warn!(%e, shader, "a {what} library was refused");
        }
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
    let Gathered { parts, pre_idx, frag_idx, keys } = gather(Mode::Make, device, layout, shaders, color, depth, shape, elements, dual)?;
    let made = link_parts(device, layout, shaders, parts, pre_idx, frag_idx)?;
    evict::linked(&keys.0, &keys.1);
    Some(made)
}

/// [`make`] without the link: every part a pipeline of this shape is linked from, made now on
/// the calling thread (an import from the binary store with `VICTORY_PIPELINE_STORE=binary`)
/// and kept in the run's part maps, so the bind that needs them only links
/// (`super::store_prefetch`). `true` when every part exists.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefetch(
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    shape: &super::topology::Topology,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> bool {
    gather(Mode::Prefetch, device, layout, shaders, color, depth, shape, elements, dual).is_some()
}

/// The keys of the pre-rasterization and fragment parts of a VS+PS (or MS+PS) pipeline, as
/// [`gather`] looks them up; `None` for a shape that is not linked.
pub(super) fn shader_part_keys(shaders: &[Arc<Shader>], shape: &super::topology::Topology, elements: &[(u32, u32, u32)], dual: bool) -> Option<(String, String)> {
    if shaders.len() != 2 {
        return None;
    }
    let ps = shaders.iter().find(|s| s.stage == "pixel")?;
    let pre = if let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") {
        format!("mesh|{}", ms.hash())
    } else {
        let vs = shaders.iter().find(|s| s.stage == "vertex")?;
        // Keyed like the whole pipeline on the integer attributes (`vulkan::key_with_vertex`).
        let ints = super::vertex_layout::integer_inputs(elements);
        let count = if ints == 0 { 0 } else { elements.len() };
        format!("{}|{}|{ints:x}|{count}", vs.hash(), shape.rects)
    };
    let fragment = if dual { format!("{}|dual", ps.hash()) } else { ps.hash().to_owned() };
    Some((pre, fragment))
}

/// Whether the pre-rasterization and fragment parts of this pipeline already exist, so building
/// the pipeline is a link and not a compile or an import (`VICTORY_STORE_FASTPATH`).
pub(super) fn parts_ready(shaders: &[Arc<Shader>], shape: &super::topology::Topology, elements: &[(u32, u32, u32)], dual: bool) -> bool {
    if shaders.len() != 2 {
        return false;
    }
    let (Some(pre_map), Some(frag_map)) = (PRE.get(), FRAGMENT.get()) else {
        return false;
    };
    let Some(ps) = shaders.iter().find(|s| s.stage == "pixel") else { return false };
    let mut pre_buf = StackBuf::new();
    let pre_key = if let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") {
        use std::fmt::Write;
        if write!(pre_buf, "mesh|{}", ms.hash()).is_err() {
            return false;
        }
        pre_buf.as_str()
    } else {
        let Some(vs) = shaders.iter().find(|s| s.stage == "vertex") else { return false };
        let ints = super::vertex_layout::integer_inputs(elements);
        let count = if ints == 0 { 0 } else { elements.len() };
        use std::fmt::Write;
        if write!(pre_buf, "{}|{}|{ints:x}|{count}", vs.hash(), shape.rects).is_err() {
            return false;
        }
        pre_buf.as_str()
    };
    let done = |map: &Parts, key: &str| {
        map.lock()
            .get(key)
            .is_some_and(|slot| matches!(slot.get(), Some(Some(_))))
    };
    if !done(pre_map, pre_key) {
        return false;
    }
    let mut frag_buf = StackBuf::new();
    let frag_key = if dual {
        use std::fmt::Write;
        if write!(frag_buf, "{}|dual", ps.hash()).is_err() {
            return false;
        }
        frag_buf.as_str()
    } else {
        ps.hash()
    };
    done(frag_map, frag_key)
}

struct StackBuf {
    buf: [u8; 64],
    len: usize,
}

impl StackBuf {
    #[inline]
    const fn new() -> Self {
        Self { buf: [0; 64], len: 0 }
    }

    #[inline]
    fn as_str(&self) -> &str {
        // SAFETY: only written via `fmt::Write::write_str` from valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(&self.buf[..self.len]) }
    }
}

impl std::fmt::Write for StackBuf {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.len.checked_add(s.len()).ok_or(std::fmt::Error)?;
        if end > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

struct Gathered {
    parts: Vec<Arc<Part>>,
    pre_idx: usize,
    frag_idx: usize,
    /// The map keys of the pre-rasterization and fragment parts (`evict`).
    keys: (String, String),
}

#[allow(clippy::too_many_arguments)]
fn gather(
    mode: Mode,
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    shape: &super::topology::Topology,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> Option<Gathered> {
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
    let (pre_key, fragment_key) = shader_part_keys(shaders, shape, elements, dual)?;
    let keys = (pre_key.clone(), fragment_key.clone());
    // The vertex-input and pre-rasterization parts, and apart from them the fragment part
    // (`par_parts`: the two are made at the same time for a store hit).
    let make_pre = || -> Option<(Option<Arc<Part>>, Arc<Part>)> {
        Some(if let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") {
            // Mesh graphics pipelines have no vertex-input library (3-part GPL:
            // pre-rasterization mesh + fragment shader + fragment output).
            let pre = part_for(mode, &PRE, pre_key, || {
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
            let vertex_input = part_for(mode, &VERTEX_INPUT, format!("{class:?}"), || {
                made(
                    "vertex-input",
                    "",
                    library::vertex_input(device, class, cache!(device)).map(Part::bare),
                )
            })?;
            let ints = super::vertex_layout::integer_inputs(elements);
            let pre = part_for(mode,
                &PRE,
                pre_key,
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
            (Some(vertex_input), pre)
        })
    };
    // The dual-source variant is another module (`super::dual_source`), so another part;
    // every other pixel shader keeps the plain hash as its key.
    let make_fragment = || part_for(mode, &FRAGMENT, fragment_key, || {
        let translation = fragment_translation(ps, dual)?;
        made(
            "fragment-shader",
            ps.hash(),
            parts::fragment(device, layout, ps.hash(), &translation),
        )
    });
    let (made_pre, made_fragment) = if mode == Mode::Make && super::par_parts::allowed() {
        super::par_parts::both(make_pre, make_fragment)
    } else {
        let pre = make_pre();
        let fragment = pre.as_ref().and_then(|_| make_fragment());
        (pre, fragment)
    };
    let (vertex_input, pre) = made_pre?;
    let fragment = made_fragment?;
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
    let output = part_for(mode, &OUTPUT, format!("{color:?}|{depth:?}"), || {
        let part = library::fragment_output(device, &formats, depth_format, cache!(device));
        made(
            "fragment-output",
            "",
            part.map(Part::bare),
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
    Some(Gathered { parts, pre_idx, frag_idx, keys })
}

/// The pipeline linked from the parts [`gather`] found.
fn link_parts(
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    parts: Vec<Arc<Part>>,
    pre_idx: usize,
    frag_idx: usize,
) -> Option<(Pipeline, Linked)> {
    let part_refs: Vec<&Pipeline> = parts.iter().map(|p| &p.pipeline).collect();
    let big = parts.iter().any(|p| p.big);
    let optimized = library::optimized();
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
    let store_backed = linked_store_backed(
        parts[pre_idx].store_backed,
        parts[frag_idx].store_backed,
        evict::keep(),
        super::cold_evict::binary_store_active(),
    );
    Some((
        pipeline,
        Linked {
            stages,
            parts,
            big,
            store_backed,
        },
    ))
}

#[inline]
fn linked_store_backed(pre: bool, frag: bool, keep: usize, binary_active: bool) -> bool {
    (pre && frag) || (keep == 0 && binary_active)
}

/// Whether a fast-linked pipeline is linked again with link-time optimisation
/// on a worker, and bound in its place once it is (`VICTORY_GPL_RELINK=0`
/// keeps the fast link; `VICTORY_GPL_LTO=1` optimises up front instead).
pub(super) fn relinks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !library::optimized() && library::relink_enabled())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shaders(vs_stage: &'static str) -> Vec<Arc<Shader>> {
        vec![
            super::super::test_shader_with_hash(vs_stage, "aaaaaaaaaaaaaaaa"),
            super::super::test_shader_with_hash("pixel", "bbbbbbbbbbbbbbbb"),
        ]
    }

    #[test]
    fn part_keys_name_the_shader_rects_and_the_dual_variant() {
        let _serial = crate::test_serial::lock();
        let plain = super::super::topology::of(4);
        let (pre, frag) = shader_part_keys(&shaders("vertex"), &plain, &[], false).unwrap();
        assert_eq!((pre.as_str(), frag.as_str()), ("aaaaaaaaaaaaaaaa|false|0|0", "bbbbbbbbbbbbbbbb"));
        let (_, dual) = shader_part_keys(&shaders("vertex"), &plain, &[], true).unwrap();
        assert_eq!(dual, "bbbbbbbbbbbbbbbb|dual");
        let (mesh, _) = shader_part_keys(&shaders("mesh"), &plain, &[], false).unwrap();
        assert_eq!(mesh, "mesh|aaaaaaaaaaaaaaaa");
    }

    #[test]
    fn a_shape_that_is_not_linked_has_no_part_keys_and_is_never_ready() {
        let _serial = crate::test_serial::lock();
        let plain = super::super::topology::of(4);
        let one = vec![super::super::test_shader_with_hash("pixel", "bbbbbbbbbbbbbbbb")];
        assert!(shader_part_keys(&one, &plain, &[], false).is_none());
        assert!(!parts_ready(&one, &plain, &[], false));
        assert!(!parts_ready(&shaders("vertex"), &plain, &[], false), "nothing made yet");
    }

    #[test]
    fn a_refused_or_untouched_slot_is_not_a_ready_part() {
        let _serial = crate::test_serial::lock();
        let plain = super::super::topology::of(4);
        let pair = vec![
            super::super::test_shader_with_hash("vertex", "cccccccccccccccc"),
            super::super::test_shader_with_hash("pixel", "dddddddddddddddd"),
        ];
        let (pre, frag) = shader_part_keys(&pair, &plain, &[], false).unwrap();
        // A refused part (`None`) is an initialised slot and not a ready part.
        let _ = slot(&PRE, pre).set(None);
        let _ = slot(&FRAGMENT, frag).set(None);
        assert!(!parts_ready(&pair, &plain, &[], false));
        // A slot a prefetch left alone (a store miss) is empty, not ready either.
        let other = vec![
            super::super::test_shader_with_hash("vertex", "eeeeeeeeeeeeeeee"),
            super::super::test_shader_with_hash("pixel", "ffffffffffffffff"),
        ];
        let (pre, frag) = shader_part_keys(&other, &plain, &[], false).unwrap();
        slot(&PRE, pre);
        slot(&FRAGMENT, frag);
        assert!(!parts_ready(&other, &plain, &[], false));
    }

    #[test]
    fn drop_part_from_leaves_missing_empty_and_refused_slots_alone() {
        let map: Parts = Default::default();
        assert!(!drop_part_from(&map, "missing"));

        let empty_slot: Slot = Arc::default();
        map.lock().insert("empty".to_owned(), empty_slot);
        assert!(!drop_part_from(&map, "empty"));
        assert!(map.lock().contains_key("empty"));

        let refused_slot: Slot = Arc::default();
        let _ = refused_slot.set(None);
        map.lock().insert("refused".to_owned(), refused_slot);
        assert!(!drop_part_from(&map, "refused"));
        assert!(map.lock().contains_key("refused"));
    }

    #[test]
    fn drop_part_from_with_checks_retire_callback_contract() {
        let map: Parts = Default::default();
        let mut retired = Vec::new();
        assert!(!drop_part_from_with(1, &map, "missing", |r| retired.push(r)));
        assert!(retired.is_empty());

        let refused_slot: Slot = Arc::default();
        let _ = refused_slot.set(None);
        map.lock().insert("refused".to_owned(), refused_slot);
        assert!(!drop_part_from_with(1, &map, "refused", |r| retired.push(r)));
        assert!(retired.is_empty());
        assert!(map.lock().contains_key("refused"));
    }

    #[test]
    fn linked_store_backed_requires_parts_or_pinned_binary_store() {
        assert!(linked_store_backed(true, true, 128, false));
        assert!(linked_store_backed(true, true, 0, false));
        assert!(!linked_store_backed(true, false, 128, true));
        assert!(!linked_store_backed(false, true, 128, true));
        assert!(!linked_store_backed(false, false, 0, false));
        // When GPL parts are kept (default keep == 0) and binary store is active,
        // the linked pipeline is fast-relinkable from live parts / store.
        assert!(linked_store_backed(true, false, 0, true));
        assert!(linked_store_backed(false, true, 0, true));
        assert!(linked_store_backed(false, false, 0, true));
    }
}
