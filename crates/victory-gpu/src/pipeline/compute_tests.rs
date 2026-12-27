//! Tests of `compute.rs` (lanes, queue priority, producers, one create path).

use super::*;
use crate::pipeline::async_make::Lane;

#[test]
fn mid_sized_core_compute_shaders_avoid_big_compute_starvation() {
    let _serial = crate::test_serial::lock();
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
    let _serial = crate::test_serial::lock();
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
    let _serial = crate::test_serial::lock();
    assert!(SERIALIZED_SPIRV > 512 * 1024);
    assert!(SERIALIZED_SPIRV > GIANT_SPIRV);
}

#[test]
fn culling_kernels_are_args_producers() {
    let _serial = crate::test_serial::lock();
    assert!(args_producer(Some("meshlet_culling:CS_BatchCullInitArgs")));
    assert!(args_producer(Some("InstanceCulling:CS_Tree_BatchCull")));
    assert!(!args_producer(Some("sky_scattering:CS_Foo")));
    assert!(!args_producer(None));
}

/// The run and the offline warm must not grow a second way to translate
/// or to create a compute pipeline: each appears once in this file.
#[test]
fn translation_and_creation_have_one_call_site() {
    let _serial = crate::test_serial::lock();
    let src = include_str!("compute.rs");
    let code = &src[..src.find("#[cfg(test)]").unwrap()];
    assert_eq!(code.matches("translate_or_cached(").count(), 1);
    assert_eq!(code.matches("Pipeline::compute(").count(), 1);
    assert_eq!(code.matches("build_inputs(").count(), 2, "definition and `make`");
}

#[test]
fn compute_store_backed_tracks_store_hits_and_excludes_heap_form() {
    assert!(compute_store_backed(false, true, true, true));
    assert!(!compute_store_backed(true, true, true, true));
    assert!(!compute_store_backed(false, false, true, true));
    assert!(!compute_store_backed(false, true, false, true));
    assert!(!compute_store_backed(false, true, true, false));
}

/// w288: `CS_ComputeBlendshapeMappings` ran for one head, was evicted while idle and lost the next head's only dispatch.
#[test]
fn a_program_a_dispatch_used_is_never_evicted() {
    let _serial = crate::test_serial::lock();
    let policy = crate::pipeline::cold_evict::Policy::build(1_000_000, 600, 10_000_000, true, 0, 0, 1, 1);
    // No pipeline object in either slot: an eviction shows as "empty again".
    let slot = |bound: bool| {
        let s = Slot::default();
        s.test_ready(bound);
        assert!(s.is_finished());
        assert!(s.evict_if_cold(policy).is_none());
        s
    };
    assert!(slot(true).is_finished(), "used once: kept");
    assert!(slot(false).is_empty(), "primed and never used: goes");
}

#[test]
fn a_primed_kernel_the_last_loads_dispatched_is_not_evicted_before_its_scene() {
    let _serial = crate::test_serial::lock();
    let made: FxHashMap<String, Made> = [("listed", false), ("unlisted", false), ("used", true)]
        .into_iter()
        .map(|(name, bound)| {
            let slot = Made::default();
            slot.test_ready(bound);
            (name.to_owned(), slot)
        })
        .collect();
    let (slots, kept) = evictable(&made, |h| h != "unlisted");
    assert_eq!((slots.len(), kept), (2, 1));
    assert!(!slots.iter().any(|s| Arc::ptr_eq(s, &made["listed"])));
}
