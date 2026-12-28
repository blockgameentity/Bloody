//! Runtime dispatch hook for `VICTORY_AMBIENT` indirect-light fallback
//! (`docs/fork-ray-tracing.md`, `docs/rt-plan.md` step 11).
//!
//! Default OFF (`0` / `off` / unset): a single relaxed atomic check on every
//! compute dispatch. When enabled (and host ray tracing is not running),
//! queues [`victory_vulkan::ambient::AmbientOp`] right after:
//! - `CS_CacheScreenSpaceRadiance` (`Role::Radiance`): captures 64x36 cell
//!   irradiance + slow temporal mean.
//! - `CS_ScreenProbes_TemporalResolve_*` (`Role::Resolve`): raises/bounds the
//!   resolved diffuse screen-probe `R32_UINT` (packed `R9G9B9E5`) image using
//!   scene depth, directional SH points, and crease AO.
//! - `CS_AccumulateLocalLightInscatteringVolume` (`Role::Air`): caps 3D
//!   volumetric air scatter when `VICTORY_AMBIENT_AIR=<multiple>` is set.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use smallvec::SmallVec;
use victory_vulkan::ambient::math::parse_config;
use victory_vulkan::ambient::{AmbientKind, AmbientOp, Config, Mode};
use victory_vulkan::stream::{Command, handles};

use crate::descriptor::View;
use crate::descriptor::live::pinned_view_of_record;
use crate::object::This;

/// Root parameter and dword offset in GTA VI's compute root tables
/// (verified in the title's D3D12 fork, `docs/fork-ray-tracing.md`).
pub const LIGHT_SLOT: (u32, u32) = (1, 176);
pub const DEPTH_SLOT: (u32, u32) = (0, 464);
pub const RADIANCE_SLOT: (u32, u32) = (1, 16);
pub const AIR_SLOT: (u32, u32) = (1, 32);

/// Title compute program role in the ambient fallback chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Radiance,
    Resolve,
    Air,
}

/// Match a short shader name (`victory_shaders::names::short_ref`) to its role.
pub fn role_of_name(name: &str) -> Option<Role> {
    if name.contains("CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if name.contains("CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if name.contains("CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else {
        None
    }
}

/// Whether a D3D12 SRV description names a stencil plane rather than depth.
/// `DXGI_FORMAT_X32_TYPELESS_G8X24_UINT` (22), `X24_TYPELESS_G8_UINT` (47),
/// or a 2D view with `PlaneSlice` (word 5) != 0.
pub fn is_stencil_srv(desc: Option<&[u32; 10]>) -> bool {
    let Some(d) = desc else { return false };
    let fmt = d[0];
    let dim = d[1];
    if matches!(fmt, 22 | 47) {
        return true;
    }
    // D3D12_TEX2D_SRV: Format[0], ViewDimension[1], Shader4ComponentMapping[2],
    // MostDetailedMip[3], MipLevels[4], PlaneSlice[5], ResourceMinLODClamp[6].
    dim == 4 && d[5] != 0
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static ACTIVE: AtomicU8 = AtomicU8::new(0);
static KEPT: AtomicBool = AtomicBool::new(false);

fn config() -> Config {
    *CONFIG.get_or_init(|| {
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        // When `VICTORY_AMBIENT` is unset, default to `"1"` so it automatically serves
        // as the indirect-light fallback whenever hardware Vulkan RT is off or unsupported
        // (and is automatically bypassed in `after_dispatch` when hardware RT is active).
        let raw_ambient = env("VICTORY_AMBIENT");
        let effective_ambient = if raw_ambient.trim().is_empty() {
            "1"
        } else {
            raw_ambient.as_str()
        };
        let cfg = parse_config(
            effective_ambient,
            &env("VICTORY_AMBIENT_SHADE"),
            &env("VICTORY_AMBIENT_AIR"),
            &env("VICTORY_AMBIENT_CHROMA_SCRUB"),
        );
        let on = cfg.is_enabled();
        ACTIVE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        if on {
            tracing::info!(
                mode = ?cfg.mode,
                shade = ?cfg.shade,
                air = cfg.air,
                chroma_scrub = cfg.chroma_scrub,
                auto_fallback = raw_ambient.trim().is_empty(),
                "VICTORY_AMBIENT ready (active when hardware Vulkan RT is off/unsupported)"
            );
        }
        cfg
    })
}

#[inline]
fn active() -> bool {
    match ACTIVE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => config().is_enabled(),
    }
}

struct SlotHit {
    key: usize,
    dxgi: u32,
    srv_desc: Option<[u32; 10]>,
    _pin: Option<crate::resource::pin::Pin>,
}

/// Resolve `(root_param, dword_offset)` in `roots` to a live texture target.
fn lookup_slot(
    roots: &[(u32, u64)],
    (slot, offset_dwords): (u32, u32),
    require_uav: bool,
) -> Option<SlotHit> {
    let &(_, table) = roots.iter().find(|&&(s, _)| s == slot)?;
    let addr = table.checked_add(u64::from(offset_dwords) * 4)?;
    let words = crate::descriptor::record_at(addr)?;
    let (view, _, _pin) = pinned_view_of_record(words)?;
    match view {
        View::Unordered(res, _, desc) if require_uav && res != 0 => {
            let dxgi = desc.map_or(0, |d| d[0]);
            Some(SlotHit { key: res, dxgi, srv_desc: desc, _pin })
        }
        View::Shader(res, desc) if !require_uav && res != 0 => {
            let dxgi = desc.map_or(0, |d| d[0]);
            Some(SlotHit { key: res, dxgi, srv_desc: desc, _pin })
        }
        View::Placed(is_uav, res_words, view_words) if is_uav == require_uav && res_words[0] != 1 => {
            let key = (u64::from(view_words[10]) | (u64::from(view_words[11]) << 32)) as usize;
            if key == 0 {
                return None;
            }
            // Placed view descriptors store DXGI format in view_words[0].
            let dxgi = view_words[0];
            Some(SlotHit { key, dxgi, srv_desc: None, _pin })
        }
        _ => None,
    }
}

/// Queues the appropriate ambient fallback pass right after a direct compute dispatch.
///
/// Zero-cost when `VICTORY_AMBIENT` is unset/`0`/`off` (single relaxed atomic load).
pub(crate) fn after_dispatch(this: This, x: u32, y: u32, z: u32) {
    if !active() || [x, y, z].contains(&0) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::pipeline::pc_graphics::host_rt_query_active() {
        return;
    }
    let cfg = config();
    if !cfg.is_enabled() {
        return;
    }
    let Some(hash) = crate::taint::dead::bound_hash(this as usize) else {
        return;
    };
    let Some(name) = victory_shaders::names::short_ref(&hash) else {
        return;
    };
    let Some(role) = role_of_name(name) else {
        return;
    };

    match role {
        Role::Resolve if matches!(cfg.mode, Mode::Estimate(_)) && !KEPT.load(Ordering::Relaxed) => {
            return;
        }
        Role::Air if cfg.air <= 0.0 || matches!(cfg.mode, Mode::Constant(_)) => {
            return;
        }
        Role::Air if !KEPT.load(Ordering::Relaxed) => {
            return;
        }
        _ => {}
    }

    let mut roots = SmallVec::<[(u32, u64); 16]>::new();
    crate::list::roots::parameters_into(this, true, &mut roots);
    if roots.is_empty() {
        return;
    }

    let op = match role {
        Role::Radiance => {
            let Some(rad) = lookup_slot(&roots, RADIANCE_SLOT, true) else {
                return;
            };
            let Some((image, view, extent)) =
                crate::target::ambient_storage_image(rad.key, rad.dxgi, false)
            else {
                return;
            };
            AmbientOp {
                kind: AmbientKind::Keep,
                image: handles::image(image),
                image_view: handles::image_view(view),
                depth_image: handles::image(0),
                depth_view: handles::image_view(0),
                extent,
                depth_extent: [0, 0],
                params: cfg.params(extent[0], extent[1]),
            }
        }
        Role::Resolve => {
            static MISS_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let mut log_miss = |why: &str, detail: u64| {
                if MISS_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(shader = name, why, detail, "VICTORY_AMBIENT resolve skipped");
                }
            };
            let Some(light) = lookup_slot(&roots, LIGHT_SLOT, true) else {
                log_miss("light_slot_missing", roots.len() as u64);
                return;
            };
            let Some(depth) = lookup_slot(&roots, DEPTH_SLOT, false) else {
                log_miss("depth_slot_missing", roots.len() as u64);
                return;
            };
            // Note: GTA VI binds the stencil SRV (`DXGI 22`, plane 1) of its combined
            // `D32_FLOAT_S8X24_UINT` scene depth-stencil resource at `DEPTH_SLOT`;
            // `ambient_depth_image` extracts the underlying Vulkan depth-aspect view directly.
            let Some((light_img, light_view, light_ext)) =
                crate::target::ambient_storage_image(light.key, light.dxgi, true)
            else {
                log_miss("light_image_not_r32ui", u64::from(light.dxgi));
                return;
            };
            let Some((depth_img, depth_view, depth_ext)) =
                crate::target::ambient_depth_image(depth.key)
            else {
                log_miss("depth_image_missing", u64::from(depth.dxgi));
                return;
            };
            AmbientOp {
                kind: AmbientKind::Resolve,
                image: handles::image(light_img),
                image_view: handles::image_view(light_view),
                depth_image: handles::image(depth_img),
                depth_view: handles::image_view(depth_view),
                extent: light_ext,
                depth_extent: [depth_ext[0], depth_ext[1]],
                params: cfg.params(light_ext[0], light_ext[1]),
            }
        }
        Role::Air => {
            let Some(air) = lookup_slot(&roots, AIR_SLOT, true) else {
                return;
            };
            let Some((air_img, air_view, air_ext)) =
                crate::target::ambient_storage_image(air.key, air.dxgi, false)
            else {
                return;
            };
            AmbientOp {
                kind: AmbientKind::Air,
                image: handles::image(air_img),
                image_view: handles::image_view(air_view),
                depth_image: handles::image(0),
                depth_view: handles::image_view(0),
                extent: air_ext,
                depth_extent: [0, 0],
                params: cfg.params(air_ext[0], air_ext[1]),
            }
        }
    };

    if let Some(mut list) = crate::list::vulkan(this) {
        list.stream_mut().push(Command::Ambient(op));
        if role == Role::Radiance {
            KEPT.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_matching_covers_gi_chain_and_ignores_others() {
        assert_eq!(
            role_of_name("indirect_diffuse_lighting:CS_ScreenProbes_TemporalResolve_ReflectiveCaustics"),
            Some(Role::Resolve)
        );
        assert_eq!(
            role_of_name("tiled_lighting:CS_CacheScreenSpaceRadiance"),
            Some(Role::Radiance)
        );
        assert_eq!(
            role_of_name("scattering_transmittance_system:CS_AccumulateLocalLightInscatteringVolume"),
            Some(Role::Air)
        );
        assert_eq!(role_of_name("indirect_diffuse_lighting:CS_ScreenProbe_RayMiss"), None);
        assert_eq!(role_of_name("ambient_map:CS_LightMap"), None);
    }

    #[test]
    fn stencil_srv_rejection() {
        assert!(!is_stencil_srv(None));
        let mut depth = [0u32; 10];
        depth[0] = 40; // R32_FLOAT
        depth[1] = 4; // 2D
        depth[5] = 0; // depth plane
        assert!(!is_stencil_srv(Some(&depth)));

        let mut stencil_plane = depth;
        stencil_plane[5] = 1;
        assert!(is_stencil_srv(Some(&stencil_plane)));

        let mut x32_g8 = depth;
        x32_g8[0] = 22;
        assert!(is_stencil_srv(Some(&x32_g8)));

        let mut x24_g8 = depth;
        x24_g8[0] = 47;
        assert!(is_stencil_srv(Some(&x24_g8)));
    }
}
