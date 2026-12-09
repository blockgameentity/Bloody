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

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::Shader;

/// Every compute pipeline made so far, by shader hash; `None` is one refused.
static MADE: OnceLock<Mutex<HashMap<String, Made>>> = OnceLock::new();

/// One pipeline's slot: the map is locked to find or add it and not while it
/// is built, so a compile blocks only the lookups of that same pipeline (with
/// async compiling off; on, it blocks nothing).
type Made = Arc<Slot>;

#[derive(Default)]
struct Slot {
    cell: OnceLock<Option<Arc<Pipeline>>>,
    /// A worker has been started for it (`super::async_make`).
    started: AtomicBool,
    /// How many times a draw/dispatch asked for this pipeline while uncompiled.
    binds: Arc<AtomicU64>,
    /// Whether it makes indirect arguments (a dropped dispatch of it taints
    /// the buffers a later indirect call reads, `crate::taint`), so each
    /// blocked bind weighs like a presented one.
    producer: OnceLock<bool>,
}

/// Whether `shaders` is a compute pipeline.
pub(crate) fn is_compute(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.stage == "compute")
}

/// The command that binds the compute pipeline standing for `shaders`, making
/// it on first use, or `None` where it cannot be made.
pub(crate) fn bind_command(shaders: &[Arc<Shader>]) -> Option<Command> {
    let shader = shaders.iter().find(|s| s.stage == "compute")?;
    if super::skipped_among(shaders).is_some() {
        return None;
    }
    let slot = MADE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .entry(shader.hash().to_string())
        .or_default()
        .clone();
    if super::async_make::enabled() {
        // A compute compile stopped the thread that bound it in the driver for
        // seconds (up to 17 s measured), and every other thread binding the
        // same pipeline waited on the same `OnceLock`: the Subrender job
        // threads, then the render thread waiting for them, then the title's
        // main thread, until its 30 s hang watchdog (`+0x23cf683`) fired. As
        // for graphics, the first bind starts the compile on a worker and every
        // bind until it is done is a bind of no pipeline: its dispatches wait.
        if slot.cell.get().is_none() {
            let producer = *slot.producer.get_or_init(|| args_producer(shader_name(shader).as_deref()));
            super::async_queue::note_blocked(&slot.binds, producer);
            if !slot.started.swap(true, Ordering::AcqRel) {
                super::hot_pipelines::note_compute(shader);
                let container_bytes = shader.container().len();
                let priority = queue_priority(shader, container_bytes);
                let shaders = shaders.to_vec();
                let lane = lane_for_container(container_bytes);
                let binds = Arc::clone(&slot.binds);
                super::async_make::submit_with_binds(
                    lane,
                    priority,
                    binds,
                    Box::new(move || build(slot, shaders, Some(lane))),
                );
            }
            return None;
        }
        return slot.cell.get()?.as_ref().map(|pipeline| pipeline.bind_command());
    }
    let made = slot.cell.get_or_init(|| match make(shaders, shader, None) {
        Built::Done(made) => made,
        Built::Requeue(..) => None,
    });
    made.as_ref().map(|pipeline| pipeline.bind_command())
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
    let _ = bind_command(&[shader]);
    true
}

/// Builds the compute pipeline of `shaders` now, on the calling thread, into
/// the run's compute cache (`hot_pipelines::build`, the warm boot): the same
/// `make` a bind's worker runs. `true` when the driver made it.
pub(super) fn warm(shaders: Vec<Arc<Shader>>) -> bool {
    let Some(shader) = shaders.iter().find(|s| s.stage == "compute") else {
        return false;
    };
    matches!(make(&shaders, shader, None), Built::Done(Some(_)))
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
    match make(&shaders, shader, lane) {
        Built::Done(made) => {
            let _ = slot.cell.set(made);
            super::counters::publish_queues();
        }
        Built::Requeue(next, spirv_bytes) => {
            let binds = Arc::clone(&slot.binds);
            let priority = rt_adjusted(shader_name(shader).as_deref(), spirv_bytes);
            super::async_make::submit_with_binds(
                next,
                priority,
                binds,
                Box::new(move || build(slot, shaders, Some(next))),
            );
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
    let deferred = n.contains("raytracing")
        || n.contains("cs_raytrace")
        || n.contains("rtshadow")
        || n.contains("sr_tracing")
        || n.contains("sr_denoising")
        || n.contains("cs_raymiss")
        || n.contains("cs_screenprobes_")
        || n.contains("gpuparticle")
        || n.contains("bvh_skinning")
        || n.contains("hair_bvh_resolve");
    if deferred {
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
    Done(Option<Arc<Pipeline>>),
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
        return Built::Done(None);
    };
    let device = queue.device();
    let hash = shader.hash();
    let Some(Inputs { layout, translation }) = build_inputs(device, shaders, shader) else {
        return Built::Done(None);
    };
    if let Some(next) = lane.and_then(|cur| next_tier(cur, translation.spirv.len())) {
        return Built::Requeue(next, translation.spirv.len());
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
        return Built::Done(None);
    }
    let spirv = super::spirv_override::apply("compute", &hash.to_string(), &translation.spirv);
    let module = match device.shader_module(&spirv) {
        Ok(module) => module,
        Err(e) => {
            super::vulkan::compute_refused(shaders, &format!("compute {hash} is not a module: {e}"));
            return Built::Done(None);
        }
    };
    let began = std::time::Instant::now();
    // A compile that never logs its end below is one the driver is still in
    // (or hung in): this line names it.
    let spirv_bytes = translation.spirv.len();
    crate::shader_traits::note(&hash.to_string(), &translation.spirv);
    tracing::info!(hash = %hash, spirv_bytes, "a title compute pipeline is being compiled");
    // Serialize giant compute compiles (>512 KiB SPIR-V) so
    // `libnvidia-glcore` never holds multiple multi-hundred-MiB compiler IR graphs
    // in RAM at once, without stalling medium/big shaders on `Lane::Compute`/`BigCompute`.
    // Up to 3 at once while RAM allows (`giant_permit`); the old single lock
    // queued 200+ of these 20-70 s compiles behind each other.
    let _big_guard = (spirv_bytes > SERIALIZED_SPIRV).then(super::giant_permit::acquire);
    let _flight = (spirv_bytes > SERIALIZED_SPIRV).then(|| super::compute_poison::fly(&hash.to_string()));
    let cache = super::vk_cache::compute_cache(device).map_or(Default::default(), |c| c.handle());
    let result = Pipeline::compute(device, layout, &module, cache);
    drop(_flight);
    drop(_big_guard);
    if spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
    match result {
        Ok(pipeline) => {
            victory_vulkan::shader_stats::log(device, pipeline.handle(), &labelled(shader));
            super::vk_cache::save_compute_soon();
            crate::frame_dump::label_pipeline(
                victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
                format!("compute:{}", victory_shaders::names::label(&hash.to_string())),
            );
            if crate::framecap::armed() {
                crate::framecap::pipes::note_compute(
                    victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
                    &hash.to_string(),
                    &translation.spirv,
                );
            }
            tracing::info!(
                hash = %hash,
                ms = began.elapsed().as_secs_f64() * 1e3,
                "a title compute pipeline is now a Vulkan pipeline"
            );
            Built::Done(Some(Arc::new(pipeline)))
        }
        Err(e) => {
            super::vulkan::compute_refused(shaders, &e);
            Built::Done(None)
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::async_make::Lane;

    #[test]
    fn mid_sized_core_compute_shaders_avoid_big_compute_starvation() {
        assert_eq!(lane_for_container(8_540), Lane::Compute);
        assert_eq!(lane_for_container(13_180), Lane::Compute);
        assert_eq!(lane_for_container(BIG_COMPUTE_CONTAINER), Lane::Compute);
        assert_eq!(lane_for_container(BIG_COMPUTE_CONTAINER + 1), Lane::BigCompute);
        assert_eq!(lane_for_container(65_000), Lane::BigCompute);

        assert_eq!(next_tier(Lane::Compute, 64 * 1024), None);
        assert_eq!(next_tier(Lane::Compute, BIG_SPIRV + 1), Some(Lane::BigCompute));
        assert_eq!(next_tier(Lane::Compute, 192 * 1024), Some(Lane::BigCompute));
        assert_eq!(next_tier(Lane::Compute, GIANT_SPIRV + 1), Some(Lane::GiantCompute));
        assert_eq!(next_tier(Lane::BigCompute, BIG_SPIRV + 1), None);
        assert_eq!(next_tier(Lane::BigCompute, 192 * 1024), None);
        assert_eq!(next_tier(Lane::BigCompute, 295 * 1024), None);
        assert_eq!(next_tier(Lane::BigCompute, GIANT_SPIRV), None);
        assert_eq!(next_tier(Lane::BigCompute, GIANT_SPIRV + 1), Some(Lane::GiantCompute));
        assert_eq!(next_tier(Lane::GiantCompute, GIANT_SPIRV + 1), None);
    }

    #[test]
    fn raytracing_compute_queues_behind_lighting_and_culling() {
        let big = 545 * 1024;
        for critical in [
            "tiled_lighting:CS_ClusterLightsWorldSpace",
            "tiled_lighting:CS_GenerateMaterialMasks",
            "CS_GenerateMaterialMasks",
            "CS_MaterialTiles",
            "CS_MaterialTilesInitial",
            "CS_ResetMaterialTilesIndirectArgs",
            "CS_SetMaterialTileIndirectArgs",
            "subsurfacescatter:CS_SubsurfaceScatter",
            "InstanceCulling:CS_Tree_BatchCull",
            "meshlet_culling:CS_MeshletCull",
            "scattering_transmittance_system:CS_SkyRadianceCache_Camera_Gather",
            "scattering_transmittance_system:CS_ReconstructRaymarchClassifiedNoAlpha",
            "deferred_tiled:CS_DepthProcessingHBO",
            "deferred_lighting:LightMixOutputCS_Scene_Lights",
            "indirect_diffuse_lighting:CS_FinalGather_0_1_1_0",
            "indirect_light_probes:CS_IrradianceCache_Shade",
        ] {
            let p = rt_adjusted(Some(critical), big);
            assert_eq!(
                p, big,
                "{critical} should get tier-0 bytes priority ahead of secondary compute shaders"
            );
        }
        let gather = rt_adjusted(
            Some("scattering_transmittance_system:CS_Gather_Classified_0"),
            64 * 1024,
        );
        assert_eq!(gather, NORMAL_TIER + 64 * 1024);
        let secondary = rt_adjusted(Some("ambient:CS_SecondaryPass"), 64 * 1024);
        assert_eq!(secondary, NORMAL_TIER + 64 * 1024);
        assert!(rt_adjusted(Some("scattering_transmittance_system:CS_SkyRadianceCache_Camera_Gather"), 9 * 1024) < secondary);
        assert_eq!(rt_adjusted(None, big), NORMAL_TIER + big);
        // Even a much smaller RT/particle/screenprobe shader sorts after a bigger normal one.
        for deferred in [
            "raytracing:CS_RaytracingResolve_Reflections",
            "rtdirectionalshadows:CS_RTShadowTrace",
            "sr_tracing:CS_Trace",
            "sr_denoising:CS_Denoise",
            "CS_RayMiss_Primary",
            "indirect_diffuse_lighting:CS_ScreenProbes_ActivateRays",
            "GpuParticleUpdate_Main",
            "GpuParticleEmit_Sparks",
        ] {
            let p = rt_adjusted(Some(deferred), 16 * 1024);
            assert!(p > secondary && p > big, "{deferred} should queue behind lighting/culling");
        }
    }

    #[test]
    fn only_multi_mib_compiles_hold_the_serializing_lock() {
        assert!(SERIALIZED_SPIRV > 512 * 1024);
        assert!(SERIALIZED_SPIRV > GIANT_SPIRV);
    }
}

#[cfg(test)]
mod producer_tests {
    use super::args_producer;

    #[test]
    fn culling_kernels_are_args_producers() {
        assert!(args_producer(Some("meshlet_culling:CS_BatchCullInitArgs")));
        assert!(args_producer(Some("InstanceCulling:CS_Tree_BatchCull")));
        assert!(!args_producer(Some("sky_scattering:CS_Foo")));
        assert!(!args_producer(None));
    }
}

#[cfg(test)]
mod single_source_tests {
    /// The run and the offline warm must not grow a second way to translate
    /// or to create a compute pipeline: each appears once in this file.
    #[test]
    fn translation_and_creation_have_one_call_site() {
        let src = include_str!("compute.rs");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert_eq!(code.matches("translate_or_cached(").count(), 1);
        assert_eq!(code.matches("Pipeline::compute(").count(), 1);
        assert_eq!(code.matches("build_inputs(").count(), 2, "definition and `make`");
    }
}
