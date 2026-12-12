//! Hash-guarded PC port graphics patches over the retail Series X binary.
//!
//! Splits Series X vs Series S graphics differences into individual PC settings
//! (`VICTORY_RAYTRACING`, `VICTORY_LOD_QUALITY`, `VICTORY_SHADOW_QUALITY`,
//! `VICTORY_REFLECTIONS`, `VICTORY_VOLUMETRICS`, `VICTORY_VIGNETTE`) while
//! keeping memory pools (`0x1e1ced0`) and frame pacing (`0x402a770`) 100% Series X.
//! Every patch checks XXH3-128 hashes of the stock bytes before writing.

use anyhow::{Context, Result};
use victory_loader::PreparedImage;
use victory_settings::{Capabilities, SettingsStore};

pub(super) const RETAIL_BUILD: &str = "4b1a9744c15d0a5c2630f542452b4f81";

/// `0x546d67d`: `jne 0x546d79c` (6 bytes: `0F 85 19 01 00 00`).
const RT_BRANCH_RVA: u32 = 0x0546_d67d;
const RT_BRANCH_LEN: usize = 6;
const STOCK_RT_BRANCH: &str = "75ae049a3ad5db1f995f159789892be1";

/// `0x19445e7..0x1944619`: Series S `1024x1024` shadow/reflection target clamp (50 bytes).
const SHADOW_BLOCK_RVA: u32 = 0x0194_45e7;
const SHADOW_BLOCK_LEN: usize = 50;
const STOCK_SHADOW_BLOCK: &str = "7aea1e3b4101f41204bd06b4a24f5e5c";

/// `0x3774649..0x377465d`: `jne`/`vmovss`/`jmp`/`vmovss` before `vmulss xmm0, xmm0, xmm6` (20 bytes).
const LOD_BLOCK_RVA: u32 = 0x0377_4649;
const LOD_BLOCK_LEN: usize = 20;
const STOCK_LOD_BLOCK: &str = "0151ca93bea06966b251360b229dd849";

/// `0x314e756`: `je short 0x314e75f` guarding optional 4K secondary target alloc (2 bytes).
const TARGET4K_JE_RVA: u32 = 0x0314_e756;
const TARGET4K_JE_LEN: usize = 2;
const STOCK_TARGET4K_JE: &str = "4332eb77570e61c8c408534b0864afd5";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityTier {
    Low,
    Medium,
    High,
    Ultra,
}

impl QualityTier {
    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("low") => Self::Low,
            Some("medium") => Self::Medium,
            Some("ultra") => Self::Ultra,
            _ => Self::High,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflectionsTier {
    Low,
    High,
    Rt,
}

impl ReflectionsTier {
    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("low") => Self::Low,
            Some("high") => Self::High,
            _ => Self::Rt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcGraphicsConfig {
    pub raytracing: bool,
    pub lod_quality: QualityTier,
    pub shadow_quality: QualityTier,
    pub reflections: ReflectionsTier,
    pub volumetrics: QualityTier,
    pub vignette: bool,
}

impl Default for PcGraphicsConfig {
    fn default() -> Self {
        Self {
            raytracing: true,
            lod_quality: QualityTier::High,
            shadow_quality: QualityTier::High,
            reflections: ReflectionsTier::Rt,
            volumetrics: QualityTier::High,
            vignette: true,
        }
    }
}

impl PcGraphicsConfig {
    /// Reads effective settings (`env > victory.toml > default`).
    pub fn load() -> Self {
        if let Ok(store) = SettingsStore::open_default(Capabilities::default()) {
            let snap = store.snapshot();
            return Self::from_lookup(|k| snap.value(k).map(str::to_owned));
        }
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let rt_raw = get("VICTORY_RAYTRACING");
        let vig_raw = get("VICTORY_VIGNETTE");
        Self {
            raytracing: rt_raw.as_deref().map(str::trim) != Some("off"),
            lod_quality: QualityTier::parse(get("VICTORY_LOD_QUALITY").as_deref()),
            shadow_quality: QualityTier::parse(get("VICTORY_SHADOW_QUALITY").as_deref()),
            reflections: ReflectionsTier::parse(get("VICTORY_REFLECTIONS").as_deref()),
            volumetrics: QualityTier::parse(get("VICTORY_VOLUMETRICS").as_deref()),
            vignette: vig_raw.as_deref().map(str::trim) != Some("off"),
        }
    }

    /// Target width/height cap for shadow/reflection clamp (`None` = uncapped Series X).
    pub fn target_resolution_cap(self) -> Option<u32> {
        let shadow = match self.shadow_quality {
            QualityTier::Low => Some(512),
            QualityTier::Medium => Some(1024),
            QualityTier::High | QualityTier::Ultra => None,
        };
        let refl = match self.reflections {
            ReflectionsTier::Low => Some(512),
            ReflectionsTier::High | ReflectionsTier::Rt => None,
        };
        match (shadow, refl) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// LOD distance/detail float multiplier (`1.0` = stock Series X, no patch needed).
    pub fn lod_multiplier(self) -> Option<f32> {
        match self.lod_quality {
            QualityTier::Low => Some(0.5),
            QualityTier::Medium => Some(0.75),
            QualityTier::High => None,
            QualityTier::Ultra => Some(1.25),
        }
    }
}

fn same(bytes: &[u8], expected_hash: &str) -> bool {
    victory_core::hash::hash(bytes).to_hex().as_str() == expected_hash
}

fn field(image: &mut PreparedImage, rva: u32, len: usize) -> Result<&mut [u8]> {
    let offset = image
        .info
        .rva_to_file_offset(rva)
        .with_context(|| format!("missing PC graphics patch RVA {rva:#x}"))? as usize;
    image
        .bytes
        .get_mut(offset..offset + len)
        .with_context(|| format!("truncated PC graphics patch site at {rva:#x}"))
}

/// Checks stock XXH3-128 hash before running `patch` so unknown builds skip safely.
pub(crate) fn patch_verified(
    slice: &mut [u8],
    expected_hash: &str,
    label: &str,
    patch: impl FnOnce(&mut [u8]),
) -> bool {
    if !same(slice, expected_hash) {
        tracing::warn!(site = label, "PC graphics patch skipped: unexpected stock bytes");
        return false;
    }
    patch(slice);
    true
}

/// Applies live toggles and hash-guarded PC graphics patches to `image`.
pub(super) fn apply(image: &mut PreparedImage) {
    let cfg = PcGraphicsConfig::load();
    apply_with_config(image, cfg);
}

/// The live shader gates (Vignette, Ray Tracing) from the PC graphics settings, without the
/// title-code patches: the one run path (`run.rs`, since d2f91151) loads a cached image and
/// never called [`apply`], so `VICTORY_RAYTRACING=off` skipped no shader in a run (b6:
/// `billboard_nobump:CS_RaytracingResolve` in the stuck submission) while the warm left them out.
pub(crate) fn apply_gates() {
    let cfg = PcGraphicsConfig::load();
    victory_gpu::pipeline::set_vignette_enabled(cfg.vignette);
    victory_gpu::pipeline::set_raytracing_enabled(cfg.raytracing);
    tracing::info!(raytracing = cfg.raytracing, vignette = cfg.vignette, "pc_graphics: shader gates set");
}

pub(crate) fn apply_with_config(image: &mut PreparedImage, cfg: PcGraphicsConfig) {
    victory_gpu::pipeline::set_vignette_enabled(cfg.vignette);
    victory_gpu::pipeline::set_raytracing_enabled(cfg.raytracing);

    if image.original_hash.to_hex().as_str() != RETAIL_BUILD {
        return;
    }

    if !cfg.raytracing
        && let Ok(site) = field(image, RT_BRANCH_RVA, RT_BRANCH_LEN)
        && patch_verified(site, STOCK_RT_BRANCH, "raytracing_branch", |b| {
            // `jne 0x546d79c` (`0F 85 19 01 00 00`) -> `jmp 0x546d79c; nop`
            b.copy_from_slice(&[0xe9, 0x1a, 0x01, 0x00, 0x00, 0x90]);
        })
    {
        tracing::info!("pc_graphics: Ray Tracing patched Off at {RT_BRANCH_RVA:#x}");
    }

    if let Some(cap) = cfg.target_resolution_cap()
        && let Ok(site) = field(image, SHADOW_BLOCK_RVA, SHADOW_BLOCK_LEN)
        && patch_verified(site, STOCK_SHADOW_BLOCK, "shadow_target_cap", |b| {
            // NOP `je short 0x1944619` so clamp applies on Series X, then set cap.
            b[0..2].copy_from_slice(&[0x90, 0x90]);
            let cmp = (cap + 1).to_le_bytes();
            let mov = cap.to_le_bytes();
            b[9..13].copy_from_slice(&cmp);
            b[22..26].copy_from_slice(&mov);
            b[33..37].copy_from_slice(&cmp);
            b[46..50].copy_from_slice(&mov);
        })
    {
        tracing::info!(cap, "pc_graphics: shadow/reflection target cap applied");
    }

    if let Some(mult) = cfg.lod_multiplier()
        && let Ok(site) = field(image, LOD_BLOCK_RVA, LOD_BLOCK_LEN)
        && patch_verified(site, STOCK_LOD_BLOCK, "lod_multiplier", |b| {
            // `mov eax, imm32; vmovd xmm0, eax; nop * 11` before `vmulss xmm0, xmm0, xmm6`
            b.fill(0x90);
            b[0] = 0xb8;
            b[1..5].copy_from_slice(&mult.to_le_bytes());
            b[5..9].copy_from_slice(&[0xc5, 0xf9, 0x6e, 0xc0]);
        })
    {
        tracing::info!(mult, "pc_graphics: LOD quality multiplier patched");
    }

    if cfg.lod_quality == QualityTier::Low
        && let Ok(site) = field(image, TARGET4K_JE_RVA, TARGET4K_JE_LEN)
        && patch_verified(site, STOCK_TARGET4K_JE, "skip_4k_target", |b| {
            b.copy_from_slice(&[0x90, 0x90]);
        })
    {
        tracing::info!("pc_graphics: secondary 4K target skipped for Low LOD");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_verified_applies_only_on_exact_stock_hash_match() {
        let mut stock = vec![0x11, 0x22, 0x33, 0x44];
        let stock_hash = victory_core::hash::hash(&stock).to_hex();
        let mut wrong = vec![0x99, 0x22, 0x33, 0x44];

        assert!(!patch_verified(&mut wrong, &stock_hash, "test_mismatch", |b| {
            b.fill(0x90);
        }));
        assert_eq!(wrong, vec![0x99, 0x22, 0x33, 0x44]);

        assert!(patch_verified(&mut stock, &stock_hash, "test_match", |b| {
            b.fill(0x90);
        }));
        assert_eq!(stock, vec![0x90; 4]);
    }

    #[test]
    fn config_resolves_caps_multipliers_and_toggles() {
        let cfg = PcGraphicsConfig::from_lookup(|k| match k {
            "VICTORY_RAYTRACING" => Some("off".to_owned()),
            "VICTORY_LOD_QUALITY" => Some("medium".to_owned()),
            "VICTORY_SHADOW_QUALITY" => Some("medium".to_owned()),
            "VICTORY_REFLECTIONS" => Some("low".to_owned()),
            "VICTORY_VIGNETTE" => Some("off".to_owned()),
            _ => None,
        });
        assert!(!cfg.raytracing);
        assert!(!cfg.vignette);
        assert_eq!(cfg.target_resolution_cap(), Some(512));
        assert_eq!(cfg.lod_multiplier(), Some(0.75));

        let defaults = PcGraphicsConfig::default();
        assert!(defaults.raytracing);
        assert!(defaults.vignette);
        assert_eq!(defaults.target_resolution_cap(), None);
        assert_eq!(defaults.lod_multiplier(), None);
    }

    #[test]
    fn retail_binary_matches_stock_hashes_and_patches_when_env_set() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut image = victory_loader::prepare(&bytes).unwrap();
        let cfg = PcGraphicsConfig {
            raytracing: false,
            lod_quality: QualityTier::Low,
            shadow_quality: QualityTier::Medium,
            reflections: ReflectionsTier::High,
            volumetrics: QualityTier::High,
            vignette: false,
        };
        apply_with_config(&mut image, cfg);
        assert!(!victory_gpu::pipeline::vignette_enabled());
        assert!(!victory_gpu::pipeline::raytracing_enabled());
        assert_eq!(
            field(&mut image, RT_BRANCH_RVA, RT_BRANCH_LEN).unwrap(),
            &[0xe9, 0x1a, 0x01, 0x00, 0x00, 0x90]
        );
        assert_eq!(
            &field(&mut image, SHADOW_BLOCK_RVA, SHADOW_BLOCK_LEN).unwrap()[22..26],
            &1024u32.to_le_bytes()
        );
        assert_eq!(
            &field(&mut image, LOD_BLOCK_RVA, LOD_BLOCK_LEN).unwrap()[1..5],
            &0.5f32.to_le_bytes()
        );
        assert_eq!(
            field(&mut image, TARGET4K_JE_RVA, TARGET4K_JE_LEN).unwrap(),
            &[0x90, 0x90]
        );
        victory_gpu::pipeline::set_vignette_enabled(true);
        victory_gpu::pipeline::set_raytracing_enabled(true);
    }
}
