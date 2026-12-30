//! Live PC graphics shader toggles (Vignette twin substitution & RT compute gate).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::Shader;

#[path = "pc_graphics_sr_miss.rs"]
mod sr_miss;
pub use sr_miss::{
    is_bvh_raytrace_vbuffer_name, is_sr_ray_miss_name, parse_skip_miss_sr_tracing,
    skip_miss_sr_tracing,
};

static VIGNETTE_ENABLED: AtomicBool = AtomicBool::new(true);
static RAYTRACING_ENABLED: AtomicBool = AtomicBool::new(true);

/// The 6 stock `*WithVignette` pixel shaders and their exact non-vignette
/// twins shipped in `shaders.rpf` (`#260`).
pub const VIGNETTE_TWINS: [(&str, &str); 6] = [
    // PS_GaussianAberrativePrePassWithVignette -> PS_GaussianAberrativePrePass
    ("f3ac2a75307788f5", "ac651a91843f839d"),
    // PS_GaussianPyramidSynthesisWithVignette -> PS_GaussianPyramidSynthesis
    ("570d9e402cd6dd8b", "842b4ecc8cab10fe"),
    // PS_GaussianPyramidFastSynthesisWithVignette -> PS_GaussianPyramidFastSynthesis
    ("20369f0b3794d5a1", "85c25a1ca72edeee"),
    // PS_UpsampleCopyVignette -> PS_UpsampleCopy
    ("49d2533e81b95fb7", "1b07e6f985ebcd76"),
    // PS_GaussianSeparableHorizontalWithVignette -> PS_GaussianSeparableHorizontal
    ("31613a677ff4692d", "352ef42bdd03cb04"),
    // PS_GaussianSeparableVerticalWithVignette -> PS_GaussianSeparableVertical
    ("b9c5d11e41e3d11b", "69e4a36f22cd1dd8"),
];

static TWINS: Mutex<Option<FxHashMap<String, Arc<Shader>>>> = Mutex::new(None);

/// Enables or disables live `*WithVignette` pixel shader substitution.
pub fn set_vignette_enabled(enabled: bool) {
    let prev = VIGNETTE_ENABLED.swap(enabled, Ordering::Relaxed);
    if prev != enabled {
        tracing::info!(enabled, "live Vignette setting updated");
    }
}

/// Whether vignette post-process shaders are currently enabled.
pub fn vignette_enabled() -> bool {
    VIGNETTE_ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables ray-tracing compute shader dispatch gating.
pub fn set_raytracing_enabled(enabled: bool) {
    let prev = RAYTRACING_ENABLED.swap(enabled, Ordering::Relaxed);
    if prev != enabled {
        tracing::info!(enabled, "Ray Tracing shader gate updated");
    }
}

/// Whether ray-tracing compute shaders are currently enabled.
pub fn raytracing_enabled() -> bool {
    RAYTRACING_ENABLED.load(Ordering::Relaxed)
}

/// Returns the non-vignette twin hash for any of the 6 `*WithVignette` shaders.
pub fn vignette_twin_hash(hash: &str) -> Option<&'static str> {
    VIGNETTE_TWINS
        .iter()
        .find_map(|&(vig, clean)| (vig == hash).then_some(clean))
}

/// Whether the RT switch controls this resolve or shadow-trace shader.
/// Local lights march a volume without BVH instructions. Their reconstruction
/// still runs with RT off and needs these producers on every adapter.
pub fn is_raytracing_shader_name(name: &str) -> bool {
    // `names::name_of` gives the short form (`standard_vehicle:CS_RaytracingResolve`, suffix
    // `_<hex>_Wrapped` dropped): match the stem, not `CS_RaytracingResolve_`.
    name.contains("CS_RaytracingResolve")
        || name.contains("CS_RTShadowTrace")
}

/// Whether `name` is a screen-probe BVH trace (`CS_ScreenProbes_TraceRays*BVH*`: the GI probe rays walk
/// the title's ray-tracing BVH). With `VICTORY_RAYTRACING=off` the BVH is never built here
/// (`XboxBvhBuilder.dll` programs are off, `binary_shaders_enabled`), so the traversal reads empty or
/// garbage nodes: b20 measured 66 ms/bind for `..._WithFar` (b19: 29 ms). The `_Voxels`/`_Fallback`
/// variants are the title's own non-BVH trace and are never matched.
pub fn is_bvh_probe_trace_name(name: &str) -> bool {
    name.contains("CS_ScreenProbes_TraceRays") && name.contains("_BVH_")
}

/// `VICTORY_SKIP_BVH_TRACE=1` (off by default): with ray tracing off, drop the screen-probe BVH traces.
pub fn skip_bvh_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SKIP_BVH_TRACE").is_ok_and(|v| v == "1"))
}

/// Whether `name` is a BVH-building skinning/unpack kernel (family `bvh_skinning:` or `bvh_skinning_smh:`:
/// `CSComputeSkinning{Rigid,Ped,Default,...}[Velocity]`, `CSUnpackVB/IB`, `CSComputeRope/Cable/TreeAnim`,
/// `CSGenerateHairVB/IB`). They write the skinned vertex (and previous-frame velocity) buffers the title
/// hands to `BuildRaytracingAccelerationStructure`; the raster path skins in `ped_skinning_cs:*` and the
/// vertex shaders, never in this family. With ray tracing off the BVH is never built here, so these write
/// buffers only ray-tracing consumers read (w88 plain: 22 ms/frame over six of them).
pub fn is_bvh_skinning_name(name: &str) -> bool {
    name.split(':').next().is_some_and(|family| family.starts_with("bvh_skinning"))
}

/// `VICTORY_SKIP_BVH_SKINNING`: with ray tracing off, drop the BVH skinning kernels (`is_bvh_skinning_name`).
/// Unset or `auto` (default): dropped until the run's own audit (`bvh_audit`) sees a dispatch or draw reading
/// what they wrote, then they run again; `1` = always dropped, `0` = never (the old behaviour).
/// A policy skip taints nothing; the offline audit is `scripts/range_consumers.py`.
pub fn skip_bvh_skinning() -> bool {
    crate::bvh_audit::skipping()
}

/// A compute shader `name` that a run with ray tracing off never dispatches.
pub fn is_skipped_when_rt_off(name: &str) -> bool {
    is_raytracing_shader_name(name)
        || (skip_bvh_trace() && is_bvh_probe_trace_name(name))
        || (skip_bvh_skinning() && is_bvh_skinning_name(name))
}

/// Caches `shader` if its 16-hex hash matches one of the 6 non-vignette twin targets.
pub(crate) fn note_shader(shader: &Arc<Shader>) {
    let h = shader.hash();
    if VIGNETTE_TWINS.iter().any(|&(_, clean)| clean == h) {
        TWINS
            .lock()
            .get_or_insert_with(FxHashMap::default)
            .entry(h.to_owned())
            .or_insert_with(|| Arc::clone(shader));
    }
}

/// Registers a twin shader directly by its 16-hex key (used in unit tests).
#[cfg(test)]
fn register_twin_for_test(hash: &str, shader: Arc<Shader>) {
    TWINS
        .lock()
        .get_or_insert_with(FxHashMap::default)
        .insert(hash.to_owned(), shader);
}

fn find_or_unpack_twin(twin_hash: &str) -> Option<Arc<Shader>> {
    if let Some(cached) = TWINS.lock().as_ref().and_then(|m| m.get(twin_hash)).cloned() {
        return Some(cached);
    }
    if let Some(bytes) = super::native_index::unpack_matching_hash(twin_hash) {
        let shader = super::archived_shader("pixel", bytes);
        TWINS
            .lock()
            .get_or_insert_with(FxHashMap::default)
            .insert(twin_hash.to_owned(), Arc::clone(&shader));
        return Some(shader);
    }
    None
}

/// Returns `Some(replaced)` if Vignette is Off and at least one `*WithVignette`
/// stage swapped to its clean twin.
pub(crate) fn effective_shaders_opt(shaders: &[Arc<Shader>]) -> Option<Vec<Arc<Shader>>> {
    effective_shaders_slice(shaders, vignette_enabled(), find_or_unpack_twin)
}

/// Returns the effective shader list for a graphics pipeline bind, swapping any
/// `*WithVignette` pixel shader for its stock non-vignette twin when Vignette is Off.
pub(crate) fn effective_shaders(shaders: &super::draw_state::Shaders) -> super::draw_state::Shaders {
    effective_shaders_opt(shaders)
        .map(Arc::from)
        .unwrap_or_else(|| Arc::clone(shaders))
}

/// Returns `Some(replaced)` only when at least one `*WithVignette` stage swapped cleanly.
fn effective_shaders_slice(
    shaders: &[Arc<Shader>],
    vignette_on: bool,
    mut lookup_twin: impl FnMut(&str) -> Option<Arc<Shader>>,
) -> Option<Vec<Arc<Shader>>> {
    if vignette_on {
        return None;
    }
    // Zero-allocation fast-path: skip allocating `Vec<Arc<Shader>>` on every
    // non-vignette draw bind when Vignette is disabled.
    if !shaders
        .iter()
        .any(|s| s.stage == "pixel" && vignette_twin_hash(s.hash()).is_some())
    {
        return None;
    }
    let mut swapped_any = false;
    let out: Vec<Arc<Shader>> = shaders
        .iter()
        .map(|s| {
            if s.stage == "pixel"
                && let Some(twin_hash) = vignette_twin_hash(s.hash())
                && let Some(twin) = lookup_twin(twin_hash)
            {
                swapped_any = true;
                twin
            } else {
                Arc::clone(s)
            }
        })
        .collect();
    swapped_any.then_some(out)
}

/// `VICTORY_RT_FAMILIES` family filter bits (`docs/rt-plan.md` section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtFamily {
    Shadows,
    Gi,
    Reflections,
    Particles,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtFamilies(u8);

impl RtFamilies {
    pub const NONE: Self = Self(0);
    pub const SHADOWS: Self = Self(1 << 0);
    pub const GI: Self = Self(1 << 1);
    pub const REFLECTIONS: Self = Self(1 << 2);
    pub const PARTICLES: Self = Self(1 << 3);
    pub const ALL: Self = Self(0b1111);

    pub const fn contains(self, family: RtFamily) -> bool {
        let bit = match family {
            RtFamily::Shadows => Self::SHADOWS.0,
            RtFamily::Gi => Self::GI.0,
            RtFamily::Reflections => Self::REFLECTIONS.0,
            RtFamily::Particles => Self::PARTICLES.0,
        };
        self.0 & bit != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Parses `VICTORY_RT_FAMILIES=shadows,gi,reflections,particles` (unset or
/// empty enables all families when host RT is active).
pub fn parse_rt_families(value: Option<&str>) -> RtFamilies {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return RtFamilies::ALL;
    };
    let mut bits = 0u8;
    for token in raw.split(',').map(|t| t.trim().to_ascii_lowercase()) {
        match token.as_str() {
            "" => {}
            "all" => bits |= RtFamilies::ALL.0,
            "none" | "off" | "0" => return RtFamilies::NONE,
            "shadows" => bits |= RtFamilies::SHADOWS.0,
            "gi" => bits |= RtFamilies::GI.0,
            "reflections" => bits |= RtFamilies::REFLECTIONS.0,
            "particles" => bits |= RtFamilies::PARTICLES.0,
            other => tracing::warn!(family = other, "unknown VICTORY_RT_FAMILIES entry ignored"),
        }
    }
    RtFamilies(bits)
}

/// Active `VICTORY_RT_FAMILIES` filter (default all when host RT is active).
pub fn rt_families() -> RtFamilies {
    static FAMILIES: std::sync::OnceLock<RtFamilies> = std::sync::OnceLock::new();
    *FAMILIES.get_or_init(|| parse_rt_families(std::env::var("VICTORY_RT_FAMILIES").ok().as_deref()))
}

/// Classifies an RT compute shader name into its `VICTORY_RT_FAMILIES` bucket.
pub fn rt_family_of(name: &str) -> Option<RtFamily> {
    if name.contains("CS_RTShadowTrace")
        || name.contains("CS_RTDistantShadowTrace")
        || name.contains("CS_TraceShadowRays")
        || name.contains("CS_RaytraceShadows")
        || name.contains("CS_LaserLightShadowRaytracing")
        || name.contains("IrradianceCache_ShadowTrace")
    {
        Some(RtFamily::Shadows)
    } else if name.contains("CS_ScreenProbes_TraceRays")
        || name.contains("CS_DeferredGather")
        || name.contains("CS_FinalGather")
        || name.contains("GatherVBuffer")
        || name.contains("GatherAlphaVBuffer")
    {
        Some(RtFamily::Gi)
    } else if name.contains("CS_PPR_Raytrace")
        || name.contains("CS_RaytracingResolve")
        || is_bvh_raytrace_vbuffer_name(name)
        || is_sr_ray_miss_name(name)
    {
        Some(RtFamily::Reflections)
    } else if name.contains("CS_CollisionRaytraced") {
        Some(RtFamily::Particles)
    } else {
        None
    }
}

/// Whether `hash` (16 hex digits) has a ray-query substitution table
/// (`rt_sites::SHADOW32` or `rt_sites::cut::listed::VERIFIED`).
pub fn is_tabled_rt_shader(hash: &str) -> bool {
    let Ok(ours) = u64::from_str_radix(hash, 16) else {
        return false;
    };
    victory_shader::rt_sites::of(ours).is_some()
        || victory_shader::rt_sites::cut::listed::VERIFIED
            .iter()
            .any(|&(_, _, h)| h == ours)
        || (victory_shader::rt_sites::cut::listed::reflections_v2()
            && victory_shader::rt_sites::cut::listed::position_fetch_enabled()
            && victory_shader::rt_sites::cut::listed::REFLECTIONS_V2
                .iter()
                .any(|&(_, _, h)| h == ours))
}

/// Whether host RT ray-query execution is active on this device (tier T0):
/// `VICTORY_HOST_RT=1`, `VICTORY_BVH_RAY_QUERY=1`, and the device exposes both
/// `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`.
pub fn host_rt_query_active() -> bool {
    if !crate::dxr_host::enabled() || !victory_shader::emit::bvh_ray_query() {
        return false;
    }
    crate::record::shared_if_open().is_some_and(|q| {
        let rt = q.device().extensions.ray_tracing;
        rt.acceleration_structure && rt.ray_query
    })
}

fn rt_shader_skipped_with(
    hash: &str,
    name: &str,
    rt_on: bool,
    host_rt_query: bool,
    families: RtFamilies,
) -> bool {
    if !host_rt_query {
        return !rt_on && is_skipped_when_rt_off(name);
    }
    if is_bvh_skinning_name(name) {
        return families.is_empty();
    }
    if let Some(family) = rt_family_of(name)
        && !families.contains(family)
    {
        return true;
    }
    if is_tabled_rt_shader(hash) {
        return false;
    }
    if sr_miss::should_skip_active(hash, name, host_rt_query) {
        return true;
    }
    !rt_on && is_skipped_when_rt_off(name)
}

/// Returns `true` if `shaders` contains an RT compute shader that should be
/// skipped under the active RT policy. When `VICTORY_HOST_RT` is off (or the
/// device/switch lacks ray query), preserves the exact legacy skip behavior.
pub(crate) fn is_rt_shader_skipped(shaders: &[Arc<Shader>]) -> bool {
    let rt_on = raytracing_enabled();
    let host_rt_query = host_rt_query_active();
    if rt_on && !host_rt_query {
        return false;
    }
    let families = if host_rt_query { rt_families() } else { RtFamilies::ALL };
    shaders.iter().any(|s| {
        s.stage == "compute"
            && victory_shaders::names::name_of(s.hash())
                .is_some_and(|name| rt_shader_skipped_with(s.hash(), &name, rt_on, host_rt_query, families))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vignette_twin_table_maps_all_six_shaders() {
        let _serial = crate::test_serial::lock();
        for &(vig, clean) in &VIGNETTE_TWINS {
            assert_eq!(vignette_twin_hash(vig), Some(clean));
            assert_eq!(vignette_twin_hash(clean), None);
        }
        assert_eq!(vignette_twin_hash("0000000000000000"), None);
    }

    #[test]
    fn effective_shaders_substitutes_twins_only_when_vignette_disabled() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "0123456789abcdef");

        for &(vig, clean) in &VIGNETTE_TWINS {
            let vig_ps = super::super::test_shader_with_hash("pixel", vig);
            let clean_ps = super::super::test_shader_with_hash("pixel", clean);
            register_twin_for_test(clean, Arc::clone(&clean_ps));

            let list = [Arc::clone(&vs), Arc::clone(&vig_ps)];
            assert!(
                effective_shaders_slice(&list, true, |_| None).is_none(),
                "vignette=on must keep original shader"
            );

            let swapped = effective_shaders_slice(&list, false, |h| {
                (h == clean).then(|| Arc::clone(&clean_ps))
            })
            .expect("twin substitution should fire when vignette is off");
            assert_eq!(swapped[0].hash(), vs.hash());
            assert_eq!(swapped[1].hash(), clean);
        }

        // Non-vignette pixel shader passes through untouched without calling lookup_twin.
        let regular_ps = super::super::test_shader_with_hash("pixel", "aaaaaaaaaaaaaaaa");
        assert!(
            effective_shaders_slice(&[vs, regular_ps], false, |_| panic!("must not look up twin")).is_none()
        );

        set_vignette_enabled(false);
        assert!(!vignette_enabled());
        set_vignette_enabled(true);
        assert!(vignette_enabled());
    }

    #[test]
    fn raytracing_toggle_and_shader_name_matching() {
        let _serial = crate::test_serial::lock();
        assert!(is_raytracing_shader_name("CS_RaytracingResolve_Specular"));
        assert!(is_raytracing_shader_name("rtdirectionalshadows:CS_RTShadowTrace0"));
        for name in [
            "scattering_transmittance_system:CS_GatherRaymarchedLocalLightsClassified16_0f05597d_Wrapped",
            "scattering_transmittance_system:CS_GatherRaymarchedLocalLights",
            "scattering_transmittance_system:CS_ReconstructRaymarchClassifiedNoAlpha",
        ] {
            assert!(!is_skipped_when_rt_off(name), "{name}");
        }
        // The short form `names::name_of` hands out (archive: `..._b1139868_Wrapped`).
        let full = "standard_vehicle_2lyr:CS_RaytracingResolve_f1ab080b_Wrapped";
        assert!(is_raytracing_shader_name(full));
        assert!(is_raytracing_shader_name(victory_shaders::names::short(full)));
        assert!(!is_raytracing_shader_name("CS_Lighting_Tiled"));
        for n in [
            "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92_Wrapped",
            "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702_Wrapped",
        ] {
            assert!(is_bvh_probe_trace_name(n), "{n}");
        }
        for n in [
            "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_Fallback_edd71083_Wrapped",
            "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_Voxels_edd71083_Wrapped",
            "indirect_diffuse_lighting:CS_ScreenProbe_RayMiss_80a88544_Wrapped",
        ] {
            assert!(!is_bvh_probe_trace_name(n), "{n}");
        }

        for n in [
            "bvh_skinning:CSComputeSkinningRigidVelocity",
            "bvh_skinning:CSComputeSkinningPedBlendShapesSecMotionVelocity_1c34db0a_Wrapped",
            "bvh_skinning:CSUnpackIB_dd9b6235_Wrapped",
            "bvh_skinning_smh:CSGenerateHairVB_c88a8f19_Wrapped",
        ] {
            assert!(is_bvh_skinning_name(n), "{n}");
        }
        for n in [
            "ped_skinning_cs:CS_PedStandardSkinning_0",
            "smh_sim_3:CS_SolvePerVertConstraint",
            "hair_bvh_resolve:CS_RaytracingResolve_21a3730e_Wrapped",
            "CSComputeSkinningPed",
        ] {
            assert!(!is_bvh_skinning_name(n), "{n}");
        }
        // The family follows `skip_bvh_skinning()` (default `auto`: dropped until the audit sees a consumer); the raster
        // path's skinning is never in it.
        assert_eq!(is_skipped_when_rt_off("bvh_skinning:CSComputeSkinningRigidVelocity"), skip_bvh_skinning());
        assert!(!is_skipped_when_rt_off("ped_skinning_cs:CS_PedStandardSkinning_0"));

        set_raytracing_enabled(false);
        assert!(!raytracing_enabled());
        set_raytracing_enabled(true);
        assert!(raytracing_enabled());
    }

    #[test]
    fn rt_families_and_host_rt_query_lift_tabled_shaders() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse_rt_families(None), RtFamilies::ALL);
        assert_eq!(parse_rt_families(Some("")), RtFamilies::ALL);
        assert_eq!(parse_rt_families(Some("all")), RtFamilies::ALL);
        assert_eq!(parse_rt_families(Some("none")), RtFamilies::NONE);
        assert_eq!(parse_rt_families(Some("off")), RtFamilies::NONE);
        assert_eq!(parse_rt_families(Some("0")), RtFamilies::NONE);
        let subset = parse_rt_families(Some("Shadows, gi, unknown"));
        assert!(subset.contains(RtFamily::Shadows));
        assert!(subset.contains(RtFamily::Gi));
        assert!(!subset.contains(RtFamily::Reflections));
        assert!(!subset.contains(RtFamily::Particles));

        assert_eq!(rt_family_of("rtdirectionalshadows:CS_RTShadowTrace32HQ"), Some(RtFamily::Shadows));
        assert_eq!(rt_family_of("indirect_light_probes:CS_IrradianceCache_ShadowTrace"), Some(RtFamily::Shadows));
        assert_eq!(rt_family_of("indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared"), Some(RtFamily::Gi));
        assert_eq!(rt_family_of("indirect_diffuse_lighting:CS_DeferredGather_Shared"), Some(RtFamily::Gi));
        assert_eq!(rt_family_of("indirect_diffuse_lighting:CS_PPR_Raytrace"), Some(RtFamily::Reflections));
        assert_eq!(rt_family_of("standard_vehicle:CS_RaytracingResolve"), Some(RtFamily::Reflections));
        assert_eq!(
            rt_family_of("sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar"),
            Some(RtFamily::Reflections)
        );
        assert_eq!(rt_family_of("sr_tracing:CS_RayMiss"), Some(RtFamily::Reflections));
        assert_eq!(rt_family_of("sr_tracing:CS_RayMiss_Volumetrics"), None);
        assert_eq!(rt_family_of("sr_tracing:CS_RaytraceVBuffer_Voxels"), None);
        assert_eq!(rt_family_of("GpuParticleCollision:CS_CollisionRaytraced"), Some(RtFamily::Particles));
        assert_eq!(rt_family_of("CS_Lighting_Tiled"), None);

        // One real tabled hash from `rt_sites::SHADOW32[0]` and one from `listed::VERIFIED[0]`.
        let shadow_hash = format!("{:016x}", victory_shader::rt_sites::SHADOW32[0].ours);
        let gi_hash = format!("{:016x}", victory_shader::rt_sites::cut::listed::VERIFIED[1].2);
        let untabled_hash = "000000000000dead";
        assert!(is_tabled_rt_shader(&shadow_hash));
        assert!(is_tabled_rt_shader(&gi_hash));
        assert!(!is_tabled_rt_shader(untabled_hash));
        assert!(!is_tabled_rt_shader("not-hex"));

        let shadow_name = "rtdirectionalshadows:CS_RTShadowTrace32HQ";
        let gi_name = "indirect_diffuse_lighting:CS_DeferredGather_Shared";
        let resolve_name = "standard_vehicle:CS_RaytracingResolve";
        let skin_name = "bvh_skinning:CSComputeSkinningRigidVelocity";

        // Host RT off: exact legacy behavior regardless of `families`.
        assert!(rt_shader_skipped_with(&shadow_hash, shadow_name, false, false, RtFamilies::ALL));
        assert!(!rt_shader_skipped_with(&shadow_hash, shadow_name, true, false, RtFamilies::NONE));

        // Host RT + ray query active: tabled shaders un-skipped when their family is on.
        assert!(!rt_shader_skipped_with(&shadow_hash, shadow_name, false, true, RtFamilies::ALL));
        assert!(rt_shader_skipped_with(&shadow_hash, shadow_name, false, true, parse_rt_families(Some("gi"))));
        assert!(rt_shader_skipped_with(&shadow_hash, shadow_name, true, true, parse_rt_families(Some("gi"))));
        assert!(!rt_shader_skipped_with(&gi_hash, gi_name, false, true, parse_rt_families(Some("gi"))));
        assert!(rt_shader_skipped_with(&gi_hash, gi_name, true, true, parse_rt_families(Some("shadows"))));

        // Non-tabled resolve shader respects family filter and legacy rt_on gate.
        // With `VICTORY_SKIP_MISS_SR_TRACING` default-on and no tabled VBuffer, host RT skips it.
        assert!(rt_shader_skipped_with(untabled_hash, resolve_name, false, true, RtFamilies::ALL));
        assert_eq!(
            rt_shader_skipped_with(untabled_hash, resolve_name, true, true, RtFamilies::ALL),
            skip_miss_sr_tracing() && victory_shader::bvh_miss::miss() && !sr_miss::has_tabled_raytrace_vbuffer()
        );
        assert!(rt_shader_skipped_with(untabled_hash, resolve_name, true, true, parse_rt_families(Some("shadows"))));

        // BVH skinning stays active while any RT family is enabled under host RT.
        assert!(!rt_shader_skipped_with(untabled_hash, skin_name, false, true, parse_rt_families(Some("shadows"))));
        assert!(rt_shader_skipped_with(untabled_hash, skin_name, false, true, RtFamilies::NONE));
    }
}
