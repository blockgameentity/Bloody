//! Which compute pipelines are made first.

use super::*;

pub(super) fn shader_name(shader: &Shader) -> Option<String> {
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
pub(super) fn rt_adjusted(name: Option<&str>, bytes: usize) -> usize {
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

pub(super) fn queue_priority(shader: &Shader, bytes: usize) -> usize {
    rt_adjusted(shader_name(shader).as_deref(), bytes)
}
