//! A title compute pipeline on this target's Vulkan device.
//!
//! A console `SetPipelineState` names graphics and compute pipelines alike,
//! and the graphics path ([`super::vulkan`]) refused a compute one ("no vertex
//! or pixel stage") -- so every dispatch the title recorded ran with no compute
//! pipeline bound and was dropped (`dispatched=0` in every frame line).
//!
//! A compute pipeline needs none of what makes a graphics one awkward: no
//! pass, no attachment formats, no topology. It is keyed by its shader alone,
//! bound at the compute point, and made against the same layout and sets as
//! every graphics pipeline, so its root arguments come out of the same ring.

use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::Shader;
#[path = "compute_inline.rs"]
mod compute_inline;

/// Every compute pipeline made so far, by shader hash; `None` is one refused.
static MADE: OnceLock<Mutex<FxHashMap<String, Made>>> = OnceLock::new();

#[inline]
fn made_map() -> &'static Mutex<FxHashMap<String, Made>> {
    MADE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

#[inline]
fn slot_for_hash(hash: &str) -> Arc<Slot> {
    let mut map = made_map().lock();
    if let Some(slot) = map.get(hash) {
        return Arc::clone(slot);
    }
    let slot = Arc::new(Slot::default());
    map.insert(hash.to_owned(), Arc::clone(&slot));
    slot
}

/// One pipeline's slot: the map is locked to find or add it and not while it
/// is built, so a compile blocks only the lookups of that same pipeline (with
/// async compiling off; on, it blocks nothing).
type Made = Arc<Slot>;

#[path = "compute_slot.rs"]
mod compute_slot;
use compute_slot::Slot;
pub(crate) use compute_slot::{SlotHandle, slot_handle, variant_pipeline};

/// Whether `shaders` is a compute pipeline.
pub(crate) fn is_compute(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.stage == "compute")
}

/// The command that binds the compute pipeline standing for `shaders`, making
/// it on first use, or `None` where it cannot be made.
pub(crate) fn bind_command(shaders: &[Arc<Shader>]) -> Option<Command> {
    bind_or_prime(shaders, true)
}

/// [`bind_command`] for the mesh shader among `shaders` (its compute form, `crate::mesh_fallback`).
pub(crate) fn bind_mesh_command(shaders: &[Arc<Shader>]) -> Option<Command> {
    bind_or_prime(shaders, true)
}

/// [`bind_command`]; `bound` = a title bind (counted on the slot's `binds`,
/// which orders the queue), not the warmer priming it.
fn bind_or_prime(shaders: &[Arc<Shader>], bound: bool) -> Option<Command> {
    // The compute form of a mesh program (`VICTORY_MESH_FALLBACK=compute`) is a compute pipeline of its own.
    let shader = shaders
        .iter()
        .find(|s| s.stage == "compute" || (s.stage == "mesh" && victory_shader::emit::mesh_fallback()))?;
    if super::skipped_among(shaders).is_some() {
        return None;
    }
    let slot = slot_for_hash(shader.hash());
    if super::async_make::enabled() {
        // A compute compile stopped the thread that bound it in the driver for
        // seconds (up to 17 s measured), and every other thread binding the
        // same pipeline waited on the same `OnceLock`: the Subrender job
        // threads, then the render thread waiting for them, then the title's
        // main thread, until its 30 s hang watchdog (`+0x23cf683`) fired. As
        // for graphics, the first bind starts the compile on a worker and every
        // bind until it is done is a bind of no pipeline: its dispatches wait.
        if slot.is_empty() {
            let producer = *slot.producer.get_or_init(|| args_producer(shader_name(shader).as_deref()));
            if bound {
                super::async_queue::note_blocked(&slot.binds, producer);
                let hash = shader.hash();
                let first = super::waits::blocked(super::waits::id_of(&slot), || {
                    (super::hot_pipelines::Entry::Compute { hash: hash.to_owned() }.format(), vec![hash.to_owned()])
                });
                if first {
                    let priority = queue_priority(shader, shader.container().len());
                    super::hot_translate::note(shader, priority, &slot.binds);
                }
            }
            if !slot.started.swap(true, Ordering::AcqRel) {
                super::hot_pipelines::note_compute(shader);
                let container_bytes = shader.container().len();
                let priority = queue_priority(shader, container_bytes);
                // Primed (no bind yet): an earlier run's waited-on pipeline goes first.
                let priority = if bound { priority } else { super::waited_book::primed_priority(shader.hash(), priority) };
                let shaders = shaders.to_vec();
                let lane = lane_for_container(container_bytes);
                let binds = Arc::clone(&slot.binds);
                super::async_make::submit_with_binds(
                    lane,
                    priority,
                    binds,
                    Box::new(move || build(slot, shaders, Some(lane))),
                );
            } else if bound {
                let limit = super::producer_wait::limit();
                let running = slot.running.load(Ordering::Acquire);
                if super::producer_wait::should_wait(limit, producer, running, &slot.waited) {
                    let began = std::time::Instant::now();
                    let ready = super::producer_wait::wait_until(limit, || slot.is_finished());
                    super::producer_wait::note(shader.hash(), ready, began.elapsed());
                    if ready {
                        return slot.command();
                    }
                }
            }
            return None;
        }
        return if bound { slot.command() } else { None };
    }
    slot.get_or_init_command(|| match make(shaders, shader, None) {
        Built::Done(made, store_backed) => (made, store_backed),
        Built::Requeue(..) => (None, false),
    })
}

/// Starts the Vulkan compute pipeline of a compute `container` ahead of any
/// bind (the loading-screen warmer, `boot_warm`): a compute pipeline is its
/// shader and the layout that shader implies, nothing else, so the one the
/// title binds later is the slot this fills. A compute pipeline that is not
/// ready when the title dispatches is a dropped dispatch, and its consumers
/// read what the dispatch would have written (`ps_light_proxy_conservative`
/// read a light buffer no light-preparation pass had written: up to 2 s per
/// draw, Xid 109 in `target/loop/world-rel-166-long`, `-167-ts`).
/// Answers whether a compile was started or the pipeline already existed.
pub(crate) fn prime(container: &[u8]) -> bool {
    let shader = super::shader("compute", container);
    // `bind_command` starts the asynchronous compile on the first call and
    // answers `None` until it is done; the slot is what a later bind reads.
    let _ = bind_or_prime(&[shader], false);
    true
}

/// Builds the compute pipeline of `shaders` now, on the calling thread, into
/// the run's compute cache (`hot_pipelines::build`, the warm boot): the same
/// `make` a bind's worker runs. `true` when the driver made it.
pub(super) fn warm(shaders: Vec<Arc<Shader>>) -> bool {
    let Some(shader) = shaders.iter().find(|s| s.stage == "compute") else {
        return false;
    };
    matches!(make(&shaders, shader, None), Built::Done(Some(_), _))
}

/// `stage:hash(name)` for logs (`VICTORY_SHADER_STATS`).
pub(crate) fn labelled(shader: &Shader) -> String {
    match shader_name(shader) {
        Some(name) => format!("{}:{}({name})", shader.stage, shader.hash()),
        None => format!("{}:{}", shader.stage, shader.hash()),
    }
}

/// Whether `container`'s program is a compute program (and only that).
pub(crate) fn is_compute_container(container: &[u8]) -> bool {
    use victory_shader::native::HwStage;
    let Ok(c) = victory_shader::Container::parse(container) else {
        return false;
    };
    let Some(dxil) = c.part(victory_shader::FourCC::DXIL) else {
        return false;
    };
    victory_shader::native::native_programs(dxil.data).is_ok_and(|programs| {
        programs.iter().any(|p| p.stage == HwStage::Cs)
            && !programs
                .iter()
                .any(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Gs))
    })
}

/// Containers up to 16 KiB start on `Lane::Compute` (3 workers) so core
/// world lighting/culling/sky passes (8–14 KiB) do not starve behind 65 KiB RT
/// shaders on `Lane::BigCompute`.
const BIG_COMPUTE_CONTAINER: usize = 16 * 1024;
/// Translated SPIR-V above this moves off `Lane::Compute` to `Lane::BigCompute`
/// so multi-second 96–512 KiB compiles never block fast 30–100 ms passes.
const BIG_SPIRV: usize = 96 * 1024;
/// Translated SPIR-V above this moves to `Lane::GiantCompute` (2 workers),
/// matching `Lane::BigCompute`'s 96..512 KiB tier and `BIG_GRAPHICS_LOCK_SPIRV`,
/// so 224–512 KiB shaders drain across `BigCompute`'s workers instead of
/// queuing hundreds deep behind >512 KiB shaders on `GiantCompute`.
const GIANT_SPIRV: usize = 512 * 1024;
/// Only compiles above this hold `big_compile_lock()`: with 2 `GiantCompute`
/// workers, a 512 KiB–1 MiB shader (e.g. `CS_GenerateMaterialMasks`) compiles
/// beside a 1 MiB+ one instead of waiting behind it, while two multi-MiB IR
/// graphs are still never resident together.
pub(crate) const SERIALIZED_SPIRV: usize = 1024 * 1024;

fn lane_for_container(bytes: usize) -> super::async_make::Lane {
    if bytes > BIG_COMPUTE_CONTAINER {
        super::async_make::Lane::BigCompute
    } else {
        super::async_make::Lane::Compute
    }
}

fn next_tier(
    current: super::async_make::Lane,
    spirv_bytes: usize,
) -> Option<super::async_make::Lane> {
    use super::async_make::Lane;
    if current != Lane::GiantCompute && spirv_bytes > GIANT_SPIRV {
        Some(Lane::GiantCompute)
    } else if current == Lane::Compute && spirv_bytes > BIG_SPIRV {
        Some(Lane::BigCompute)
    } else {
        None
    }
}

/// The worker half of an asynchronous compile: fills `slot`, or hands a large/giant
/// translation to `Lane::BigCompute`/`Lane::GiantCompute` so `Lane::Compute`
/// stays unblocked for fast shaders.
fn build(slot: Made, shaders: Vec<Arc<Shader>>, lane: Option<super::async_make::Lane>) {
    let Some(shader) = shaders.iter().find(|s| s.stage == "compute") else {
        return;
    };
    let _unwind = super::unwind::RefuseOnUnwind {
        id: super::waits::id_of(&slot),
        set_refused: { let s = Arc::clone(&slot); move || { s.running.store(false, Ordering::Release); s.set_refused_if_empty() } },
    };
    slot.running.store(true, Ordering::Release);
    let began = std::time::Instant::now();
    let built = make(&shaders, shader, lane);
    slot.running.store(false, Ordering::Release);
    super::waits::worked(super::waits::id_of(&slot), began.elapsed());
    match built {
        Built::Done(made, store_backed) => {
            let ok = made.is_some();
            if let Some(arms) = made.as_ref().and_then(|base| crate::ab::variants::base_made(&shaders, base)) {
                let _ = slot.ab.set(arms);
            }
            slot.set_result(made, store_backed);
            // After the set: a bind in between would open a wait nothing ends.
            super::waits::finished(super::waits::id_of(&slot), ok);
            super::counters::publish_queues();
        }
        Built::Requeue(next, spirv_bytes) => {
            let binds = Arc::clone(&slot.binds);
            let priority = rt_adjusted(shader_name(shader).as_deref(), spirv_bytes);
            // `make` takes a `giant_permit` for these on `GiantCompute`: its worker reserves one first.
            let permit = next == super::async_make::Lane::GiantCompute && spirv_bytes > SERIALIZED_SPIRV;
            let job = Box::new(move || build(slot, shaders, Some(next)));
            super::async_make::submit_permit_job(next, priority, binds, permit, job);
        }
    }
}

/// Added to the queue priority of normal (non-critical) compute shaders so
/// critical world-rendering passes always sort ahead of them while still
/// running shortest-job-first within each tier.
const NORMAL_TIER: usize = 1 << 24;

/// Added to the queue priority of ray-tracing compute shaders so tiled
/// lighting, culling and material-mask shaders compile ahead of them.
const RAYTRACING_PENALTY: usize = 1 << 30;

fn shader_name(shader: &Shader) -> Option<String> {
    victory_shaders::names::full_name_of(&shader.hash().to_string())
}

/// Compute queue priority for `name` / `bytes` (lower = higher priority):
/// - `bytes` (tier 0, shortest-job-first) for core world-rendering passes
///   (`tiled_lighting`, material masks, `CS_SkyRadianceCache*`,
///   `sky_scattering`, `CS_Gather_Classified_*`, `CS_ApplyCombinedDeferred`,
///   `CS_ClearScatteringTransmittanceVolumes`, `CS_ClassifyRayTiles`,
///   `indirect_light_probes:CS_IrradianceCache*`, `CS_Primary_Shade*`,
///   `cascadeshadows_rendering`, `subsurfacescatter`, `instanceculling`,
///   `meshlet_culling`, `distantobjects`) so small essential shaders like
///   9 KB `CS_SkyRadianceCache_Camera_Gather` compile immediately ahead of
///   large classified raymarching shaders.
/// - `NORMAL_TIER + bytes` otherwise (shortest-job-first).
/// - `RAYTRACING_PENALTY + bytes` for ray-tracing, screen-probe, BVH skinning,
///   and GPU-particle shaders so they compile after core passes.
fn rt_adjusted(name: Option<&str>, bytes: usize) -> usize {
    let Some(name) = name else {
        return NORMAL_TIER.saturating_add(bytes);
    };
    let n = name.to_ascii_lowercase();
    if is_deferred_lower(&n) {
        return bytes.saturating_add(RAYTRACING_PENALTY);
    }
    let critical = n.contains("tiled_lighting")
        || n.contains("cs_generatematerialmasks")
        || n.contains("cs_materialtiles")
        || n.contains("cs_resetmaterialtilesindirectargs")
        || n.contains("cs_setmaterialtileindirectargs")
        || n.contains("deferred_tiled:cs_depthprocessinghbo")
        || n.contains("deferred_tiled:cs_compute")
        || n.contains("deferred_tiled:cs_reset")
        || n.contains("deferred_lighting:lightmixoutputcs_")
        || n.contains("cs_shadowmask")
        || n.contains("cs_skyradiancecache")
        || n.contains("sky_scattering")
        || n.contains("cs_clearscatteringtransmittancevolumes")
        || n.contains("cs_classifyraytiles")
        || n.contains("cs_applycombineddeferred")
        || n.contains("cs_reconstructraymarchclassified")
        || n.contains("cs_generateprecisionvolume")
        || n.contains("indirect_diffuse_lighting:cs_finalgather_")
        || n.contains("indirect_light_probes:cs_irradiancecache")
        || n.contains("indirect_light_probes:cs_primary_shade")
        || n.contains("indirect_light_probes:cs_primary_prefilterandintegrateirradiancesh")
        || n.contains("indirect_light_probes:cs_primary_gathervbuffer")
        || n.contains("cascadeshadows_rendering")
        || n.contains("subsurfacescatter")
        || n.contains("instanceculling")
        || n.contains("meshlet_culling")
        || n.contains("distantobjects");
    if critical {
        bytes
    } else {
        NORMAL_TIER.saturating_add(bytes)
    }
}

/// Ray tracing, screen probes, GPU particles, BVH skinning: the deferred tier
/// (`RAYTRACING_PENALTY` here, last in the offline warm, `compute_warm`).
/// ~200 of ~245 cold giants are `CS_RaytracingResolve_*`.
fn is_deferred_lower(n: &str) -> bool {
    n.contains("raytracing")
        || n.contains("cs_raytrace")
        || n.contains("rtshadow")
        || n.contains("sr_tracing")
        || n.contains("sr_denoising")
        || n.contains("cs_raymiss")
        || n.contains("cs_screenprobes_")
        || n.contains("gpuparticle")
        || n.contains("bvh_skinning")
        || n.contains("hair_bvh_resolve")
}

/// Whether the compute shader `hash` is in the deferred tier (by its title name).
pub(crate) fn is_deferred_hash(hash: &str) -> bool {
    victory_shaders::names::full_name_of(hash).is_some_and(|n| is_deferred_lower(&n.to_ascii_lowercase()))
}

/// Whether a compute shader named `name` writes indirect arguments or counts:
/// the culling kernels that feed `ExecuteIndirect`.
pub(crate) fn args_producer(name: Option<&str>) -> bool {
    let Some(name) = name else { return false };
    let n = name.to_ascii_lowercase();
    n.contains("meshlet_culling") || n.contains("instanceculling") || n.contains("indirectargs")
}

fn queue_priority(shader: &Shader, bytes: usize) -> usize {
    rt_adjusted(shader_name(shader).as_deref(), bytes)
}

/// The descriptor sets a dispatch reads, at the compute point, with the
/// parameters slice at `offset`.
pub(crate) fn sets_command(offset: u32) -> Option<Command> {
    super::vulkan::sets_command_for(offset, victory_vulkan::stream::handles::compute())
}

/// What [`make`] did: built (or refused) the pipeline, or deferred a heavy
/// translation to a dedicated lane.
enum Built {
    Done(Option<Arc<Pipeline>>, bool),
    Requeue(super::async_make::Lane, usize),
}

/// What a compute pipeline's driver-cache key is made of: the layout every
/// pipeline shares and the translated SPIR-V of its container. The run's
/// binds ([`make`]) and the offline warm (`compute_warm`, `victory precompile`)
/// both get them here and nowhere else, so a pipeline built ahead of a run is
/// byte-identical to the one the run would build and its `Pipeline::compute`
/// hits the cache. (The create flags live in `Pipeline::compute`, the cache in
/// `vk_cache::compute_cache`; `make` is the only caller of either.)
pub(super) struct Inputs {
    pub layout: &'static victory_vulkan::pipeline::Layout,
    pub translation: victory_shaders::fast_cache::CachedSpirv,
}

/// The layout and translation of `shader`, or `None` after logging why the
/// pipeline is refused.
pub(super) fn build_inputs(
    device: &victory_vulkan::device::Device,
    shaders: &[Arc<Shader>],
    shader: &Shader,
) -> Option<Inputs> {
    let layout = super::vulkan::layout_with_sets(device, shaders)?;
    let hash = shader.hash();
    match victory_shaders::fast_cache::translate_or_cached(hash, shader.container()) {
        Ok((translation, _cached)) => Some(Inputs { layout, translation }),
        Err(e) => {
            super::vulkan::compute_refused(shaders, &format!("compute {hash} does not translate: {e}"));
            None
        }
    }
}

/// Makes the pipeline; when `lane` is `Some`, heavy SPIR-V translations are
/// moved off fast lanes before calling `vkCreateComputePipelines`.
fn make(
    shaders: &[Arc<Shader>],
    shader: &Shader,
    lane: Option<super::async_make::Lane>,
) -> Built {
    let Some(queue) = crate::record::shared() else {
        return Built::Done(None, false);
    };
    let device = queue.device();
    let hash = shader.hash();
    let Some(Inputs { layout, translation }) = build_inputs(device, shaders, shader) else {
        return Built::Done(None, false);
    };
    // A heap-form module (`VICTORY_DESC_HEAP=1`) can only run as a heap pipeline.
    let heap_form = victory_vulkan::desc_heap::asked()
        && victory_spirv_emit::emitter::heap_image::module_uses_descriptor_heap(&translation.spirv);
    if !victory_spirv_emit::emitter::heap_image::device_can_run_heap_form(
        device.extensions.descriptor_heap,
        heap_form,
    ) {
        // Pascal, or `VICTORY_CAPS_MASK=descriptor_heap`: no layout-less pipeline can be made.
        super::vulkan::compute_refused(
            shaders,
            &format!("compute {hash} is heap form but the device lacks VK_EXT_descriptor_heap; run without VICTORY_DESC_HEAP=1"),
        );
        return Built::Done(None, false);
    }
    let spirv_bytes = translation.spirv.len();
    let next = lane.and_then(|cur| next_tier(cur, spirv_bytes));
    // A job that would wait for giant capacity first asks the driver's caches
    // (`giant_probe`): most giants a world load queues are cache hits.
    let probe = !heap_form && super::giant_probe::wanted(lane, next, spirv_bytes);
    if let Some(next) = next
        && !probe
    {
        return Built::Requeue(next, spirv_bytes);
    }
    if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(format!("compute-{hash}.spv")), &translation.spirv);
    }
    if super::compute_poison::poisoned(&hash.to_string()) {
        // The driver needed tens of GB for it (`compute_poison`): its dispatches
        // are dropped rather than the machine swapped out.
        super::vulkan::compute_refused(
            shaders,
            &format!("compute {hash} is listed in compute/too-big.txt (the driver ran out of memory on it)"),
        );
        return Built::Done(None, false);
    }
    let key = hash.to_string();
    let spirv = super::spirv_override::apply("compute", &key, &translation.spirv);
    let spirv = compute_inline::tune(device, spirv);
    let module = match device.shader_module(&spirv) {
        Ok(module) => module,
        Err(e) => {
            super::vulkan::compute_refused(shaders, &format!("compute {hash} is not a module: {e}"));
            return Built::Done(None, false);
        }
    };
    crate::pipeline::sampler_state::learn_module(&module);
    let cache = super::vk_cache::compute_cache(device).map_or(Default::default(), |c| c.handle());
    let began = std::time::Instant::now();
    if probe {
        let ask = || Pipeline::compute_cached(device, layout, &module, cache);
        let hit = super::giant_probe::try_cached(ask, &hash.to_string(), spirv_bytes);
        if let Some(pipeline) = hit {
            let store_backed = compute_store_backed(false, true, victory_vulkan::pipeline_binary::active(device), true);
            super::compute_fold::attach(device, layout, cache, &hash.to_string(), &spirv, &pipeline);
            victory_core::arena::trim_soon();
            return made(device, shader, &spirv, pipeline, began, true, store_backed);
        }
        if let Some(next) = next {
            return Built::Requeue(next, spirv_bytes);
        }
    }
    // A compile that never logs its end below is one the driver is still in
    // (or hung in): this line names it.
    crate::shader_traits::note(&hash.to_string(), &spirv);
    tracing::info!(hash = %hash, spirv_bytes, "a title compute pipeline is being compiled");
    // Serialize giant compute compiles (>512 KiB SPIR-V) so
    // `libnvidia-glcore` never holds multiple multi-hundred-MiB compiler IR graphs
    // in RAM at once, without stalling medium/big shaders on `Lane::Compute`/`BigCompute`.
    // Up to 3 at once while RAM allows (`giant_permit`); the old single lock
    // queued 200+ of these 20-70 s compiles behind each other.
    let _big_guard = (spirv_bytes > SERIALIZED_SPIRV).then(|| super::giant_permit::acquire_for(spirv_bytes));
    // The "now a Vulkan pipeline" line counts from `began`: the probe and the wait for a giant
    // permit are in it, and in a warm with 20 jobs that wait is most of it (warmd-b677: 1509 s
    // logged for a ~20-40 s compile). This is the driver's own time, logged apart below.
    let compiling = std::time::Instant::now();
    let _flight = (spirv_bytes > SERIALIZED_SPIRV).then(|| super::compute_poison::fly(&hash.to_string()));
    let result = if heap_form {
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if victory_vulkan::desc_heap::pipeline::needs_legacy(&words) {
            Err(format!("compute {hash} uses the heap but declares a binding the heap mapping lacks"))
        } else {
            Pipeline::compute_heap(device, &module)
        }
    } else {
        Pipeline::compute(device, layout, &module, cache)
    };
    let store_backed = compute_store_backed(
        heap_form,
        result.is_ok(),
        victory_vulkan::pipeline_binary::active(device),
        victory_vulkan::pipeline_binary::last_create_was_store_hit(),
    );
    let compile_ms = compiling.elapsed().as_secs_f64() * 1e3;
    drop(_flight);
    drop(_big_guard);
    tracing::info!(
        hash = %hash, spirv_bytes,
        queued_ms = compiling.duration_since(began).as_secs_f64() * 1e3,
        compile_ms, ok = result.is_ok(),
        "{}compute: driver compile time", if spirv_bytes > SERIALIZED_SPIRV { "giant " } else { "" }
    );
    if spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
    match result {
        Ok(pipeline) => {
            if !heap_form {
                super::compute_fold::attach(device, layout, cache, &hash.to_string(), &spirv, &pipeline);
            }
            made(device, shader, &spirv, pipeline, began, false, store_backed)
        }
        Err(e) => {
            super::vulkan::compute_refused(shaders, &e);
            Built::Done(None, false)
        }
    }
}

/// A made pipeline's bookkeeping: statistics, cache save, labels, capture.
fn made(
    device: &victory_vulkan::device::Device,
    shader: &Shader,
    spirv: &[u8],
    pipeline: Pipeline,
    began: std::time::Instant,
    cached: bool,
    store_backed: bool,
) -> Built {
    let hash = shader.hash();
    victory_vulkan::shader_stats::log(device, pipeline.handle(), &labelled(shader));
    // A giant used to be written at once (`save_compute_now`): one ~570 MB
    // merge-and-write per cold giant came to 50 GB in 14 min of `precompile
    // --giants` (gwarm-2). The spaced writer keeps it within
    // `COMPUTE_SAVE_GAP` and the exit and signal saves cover the rest.
    super::vk_cache::save_compute_soon();
    crate::frame_dump::label_pipeline(
        victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
        format!("compute:{}", victory_shaders::names::label(&hash.to_string())),
    );
    if crate::framecap::armed() {
        crate::framecap::pipes::note_compute(
            victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
            &hash.to_string(),
            spirv,
        );
    }
    tracing::info!(
        hash = %hash,
        ms = began.elapsed().as_secs_f64() * 1e3,
        cached,
        "a title compute pipeline is now a Vulkan pipeline"
    );
    Built::Done(Some(Arc::new(pipeline)), store_backed)
}

/// Cold-evicts binary-store-backed compute pipelines that meet `policy`,
/// retiring their handles through [`crate::remap::retire`].
pub(super) fn evict_cold(policy: super::cold_evict::Policy) -> u64 {
    let Some(map) = MADE.get() else {
        return 0;
    };
    let slots: Vec<Arc<Slot>> = map.lock().values().cloned().collect();
    let mut evicted = 0u64;
    let mut never_bound = 0u64;
    for slot in slots {
        if let Some((old, was_never_bound)) = slot.evict_if_cold(policy) {
            super::cold_evict::retire_pipeline(old);
            evicted += 1;
            if was_never_bound {
                never_bound += 1;
            }
        }
    }
    super::cold_evict::note_evicted_compute(evicted);
    super::cold_evict::note_evicted_never_bound(never_bound);
    evicted
}

/// `VICTORY_REFUSED_DUMP=dir`: the containers of a pipeline that did not
/// translate, as `<stage>-<hash>.dxbc`, so `victory shader-info --disasm`
/// can show the code the emitter stopped at.
pub(super) fn dump_refused(shaders: &[Arc<Shader>]) {
    let Some(dir) = std::env::var_os("VICTORY_REFUSED_DUMP") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    for shader in shaders {
        let path = dir.join(format!("{}-{}.dxbc", shader.stage, shader.hash()));
        let _ = std::fs::write(path, shader.container());
    }
}

#[inline]
fn compute_store_backed(heap_form: bool, ok: bool, binary_active: bool, store_hit: bool) -> bool {
    !heap_form && ok && binary_active && store_hit
}

#[cfg(test)]
#[path = "compute_tests.rs"]
mod tests;
