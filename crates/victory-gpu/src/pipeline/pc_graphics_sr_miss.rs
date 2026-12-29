//! Runtime gate for the untabled `sr_tracing` BVH reflection chain.
//!
//! When host ray tracing (`VK_KHR_ray_query`) is active without a console BVH
//! builder (`victory_shader::bvh_miss::miss() == true`), the six BVH
//! `sr_tracing:CS_RaytraceVBuffer*` programs have no `rt_sites` ray-query cut
//! table (`docs/status/rt-tables-2026-12-22.md`). They compile with
//! `emitter/bvh.rs::image_bvh()` (`bvh::miss()`), returning miss for 100% of
//! specular reflection rays:
//!
//! - `0f82c70098f4c4df` (`sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`)
//!   emits `OpSelect %int ... %int_2139095040 %int_n1` (`+inf` / `-1`).
//! - `a2bc115d5a91cf8e` (`sr_tracing:CS_RayMiss`) then shades 100% of missed
//!   rays as the bright exterior sky dome straight through indoor walls.
//! - `*:CS_RaytracingResolve` (including `ped_standard_eye:CS_RaytracingResolve`
//!   `cfe0868692a12b59` / `5a24546b0d1cfdfe`) composites those unoccluded
//!   white/cyan/lavender sky reflections onto glossy indoor surfaces (Lucia's
//!   eyes in `w0040.050.png`, male eyes and sunglasses/watches in `w0030.001.png`).
//!
//! Skipping the entire producer -> miss -> resolve chain together falls back to
//! the title's clean SSR (`CS_ResolveScreenSpace`) and local reflection probes
//! (as in `VICTORY_RAYTRACING=off`), while keeping `Shadows`, `Gi`, and
//! `Particles` ray queries enabled.
//!
//! - Default: **ON**. Escape hatch: `VICTORY_SKIP_MISS_SR_TRACING=0`.
//! - Automatically disarms if a BVH builder / `VICTORY_BVH_MISS=0` is active,
//!   or once any `CS_RaytraceVBuffer*` variant gains a ray-query table in
//!   `rt_sites`.
//! - Runtime only: no translator key or pipeline warm required.

use std::sync::{Once, OnceLock};

/// The six BVH-traced `sr_tracing:CS_RaytraceVBuffer*` shader hashes from
/// `shaders.rpf` (excluding the non-BVH `_Voxels` variants).
pub const BVH_RAYTRACE_VBUFFER_HASHES: [&str; 6] = [
    "0f82c70098f4c4df", // RayBinning_ShaderBinning_Mixed_WithFar
    "3af674742c912c95", // RayBinning_ShaderBinning_Mixed
    "3bcd4237acc7f032", // RayBinning_ShaderBinning_Shared_WithFar
    "dfead47ca98a2025", // RayBinning_ShaderBinning_Shared
    "e68ea90fe4be3c5b", // ShaderBinning_WithFar
    "fb9cb39dee4f4d33", // ShaderBinning
];

/// Parses `VICTORY_SKIP_MISS_SR_TRACING` (default ON; `0`/`off`/`false` disables).
pub fn parse_skip_miss_sr_tracing(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `VICTORY_SKIP_MISS_SR_TRACING` is enabled (default ON).
pub fn skip_miss_sr_tracing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_skip_miss_sr_tracing(std::env::var("VICTORY_SKIP_MISS_SR_TRACING").ok().as_deref()))
}

/// Whether `name` is a BVH-traced `sr_tracing:CS_RaytraceVBuffer*` shader
/// (excludes the non-BVH `_Voxels` fallback variants).
pub fn is_bvh_raytrace_vbuffer_name(name: &str) -> bool {
    name.contains("CS_RaytraceVBuffer") && !name.contains("_Voxels")
}

/// Whether `name` is `sr_tracing:CS_RayMiss` (excludes `CS_RayMiss_Volumetrics`
/// and GI's `CS_ScreenProbe_RayMiss`).
pub fn is_sr_ray_miss_name(name: &str) -> bool {
    name.contains("CS_RayMiss") && !name.contains("Volumetrics")
}

/// Whether `name` belongs to the specular RT producer/miss/resolve chain.
pub(super) fn is_miss_reflection_chain(name: &str) -> bool {
    is_bvh_raytrace_vbuffer_name(name)
        || is_sr_ray_miss_name(name)
        || name.contains("CS_RaytracingResolve")
}

/// Whether any BVH `CS_RaytraceVBuffer*` shader has a ray-query substitution
/// table in `rt_sites`.
pub(super) fn has_tabled_raytrace_vbuffer() -> bool {
    static TABLED: OnceLock<bool> = OnceLock::new();
    *TABLED.get_or_init(|| BVH_RAYTRACE_VBUFFER_HASHES.iter().any(|h| super::is_tabled_rt_shader(h)))
}

/// Pure decision function for skipping an untabled miss-only `sr_tracing`
/// reflection shader when host ray query is active.
pub(super) fn should_skip(
    hash: &str,
    name: &str,
    host_rt_query: bool,
    enabled: bool,
    bvh_miss: bool,
    has_tabled_vbuffer: bool,
) -> bool {
    host_rt_query
        && enabled
        && bvh_miss
        && !has_tabled_vbuffer
        && is_miss_reflection_chain(name)
        && !super::is_tabled_rt_shader(hash)
}

/// Evaluates [`should_skip`] against the process environment and logs once
/// when active.
pub(super) fn should_skip_active(hash: &str, name: &str, host_rt_query: bool) -> bool {
    let skip = should_skip(
        hash,
        name,
        host_rt_query,
        skip_miss_sr_tracing(),
        victory_shader::bvh_miss::miss(),
        has_tabled_raytrace_vbuffer(),
    );
    if skip {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                first_shader = name,
                hash,
                "VICTORY_SKIP_MISS_SR_TRACING: skipping untabled sr_tracing CS_RaytraceVBuffer / CS_RayMiss / CS_RaytracingResolve (bvh::miss() would leak exterior sky reflections indoors); set VICTORY_SKIP_MISS_SR_TRACING=0 to restore"
            );
        });
    }
    skip
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults_on_and_honors_zero() {
        assert!(parse_skip_miss_sr_tracing(None));
        assert!(parse_skip_miss_sr_tracing(Some("")));
        assert!(parse_skip_miss_sr_tracing(Some("1")));
        assert!(parse_skip_miss_sr_tracing(Some("on")));
        assert!(!parse_skip_miss_sr_tracing(Some("0")));
        assert!(!parse_skip_miss_sr_tracing(Some("off")));
        assert!(!parse_skip_miss_sr_tracing(Some("FALSE")));
    }

    #[test]
    fn matches_only_bvh_reflection_chain() {
        assert!(is_bvh_raytrace_vbuffer_name(
            "sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_ca043b62_Wrapped"
        ));
        assert!(is_bvh_raytrace_vbuffer_name("sr_tracing:CS_RaytraceVBuffer_ShaderBinning"));
        assert!(!is_bvh_raytrace_vbuffer_name(
            "sr_tracing:CS_RaytraceVBuffer_Voxels_RayBinning_87e28ae0_Wrapped"
        ));
        assert!(!is_bvh_raytrace_vbuffer_name("sr_tracing:CS_RaytraceVBuffer_Voxels"));

        assert!(is_sr_ray_miss_name("sr_tracing:CS_RayMiss"));
        assert!(is_sr_ray_miss_name("sr_tracing:CS_RayMiss_de6b91a6_Wrapped"));
        assert!(!is_sr_ray_miss_name("sr_tracing:CS_RayMiss_Volumetrics_3c5d8c00_Wrapped"));
        assert!(!is_sr_ray_miss_name("indirect_diffuse_lighting:CS_ScreenProbe_RayMiss_80a88544_Wrapped"));

        assert!(is_miss_reflection_chain("ped_standard_eye:CS_RaytracingResolve"));
        assert!(is_miss_reflection_chain("sr_tracing:CS_RayMiss"));
        assert!(is_miss_reflection_chain("sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar"));
        assert!(!is_miss_reflection_chain("sr_tracing:CS_ResolveScreenSpace"));
        assert!(!is_miss_reflection_chain("sr_tracing:CS_RayPrePass_Opaque_SSR"));
        assert!(!is_miss_reflection_chain("sr_tracing:CS_DeferredFallbacksAlpha_SkyProbe"));
        assert!(!is_miss_reflection_chain("indirect_diffuse_lighting:CS_PPR_Raytrace"));
        assert!(!is_miss_reflection_chain("indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar"));
        assert!(!is_miss_reflection_chain("sr_tracing:CS_RaytraceShadows_Mixed"));
    }

    #[test]
    fn skips_miss_only_sr_tracing_and_disarms_when_tabled_or_disabled() {
        let vbuf = "0f82c70098f4c4df";
        let vbuf_name = "sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar";
        let miss = "a2bc115d5a91cf8e";
        let miss_name = "sr_tracing:CS_RayMiss";
        let eye = "cfe0868692a12b59";
        let eye_name = "ped_standard_eye:CS_RaytracingResolve";

        // Active host RT + bvh::miss() + no tabled VBuffer -> skip whole chain.
        assert!(should_skip(vbuf, vbuf_name, true, true, true, false));
        assert!(should_skip(miss, miss_name, true, true, true, false));
        assert!(should_skip(eye, eye_name, true, true, true, false));

        // Escape hatch, BVH builder active, tabled VBuffer, or host RT off -> keep.
        assert!(!should_skip(eye, eye_name, true, false, true, false));
        assert!(!should_skip(eye, eye_name, true, true, false, false));
        assert!(!should_skip(eye, eye_name, true, true, true, true));
        assert!(!should_skip(eye, eye_name, false, true, true, false));

        // Unrelated shaders (SSR, non-BVH voxels, volumetrics, shadows, GI) never skipped.
        assert!(!should_skip("1a8798b1533e2c7f", "sr_tracing:CS_RaytraceVBuffer_Voxels_RayBinning", true, true, true, false));
        assert!(!should_skip("bcd542028bb4befd", "sr_tracing:CS_RayMiss_Volumetrics", true, true, true, false));
        assert!(!should_skip("2fd1ff6586d78bc2", "sr_tracing:CS_ResolveScreenSpace", true, true, true, false));
        assert!(!should_skip("b999ee057cd4a480", "sr_tracing:CS_RaytraceShadows_Mixed", true, true, true, false));
        assert!(!should_skip("7de70a3e90f83bf1", "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar", true, true, true, false));
        // Currently none of the six BVH CS_RaytraceVBuffer shaders have a ray-query table.
        assert!(!has_tabled_raytrace_vbuffer());
    }
}
