//! Hash-guarded PC port graphics patches over the retail Series X binary.
//!
//! Splits Series X vs Series S graphics differences into individual PC settings
//! (`VICTORY_RAYTRACING`, `VICTORY_LOD_QUALITY`, `VICTORY_SHADOW_QUALITY`,
//! `VICTORY_REFLECTIONS`, `VICTORY_VOLUMETRICS`, `VICTORY_VIGNETTE`) while
//! keeping memory pools (`0x1e1ced0`) and frame pacing (`0x402a770`) 100% Series X.
//! Every patch checks XXH3-128 hashes of the stock bytes before writing.

use victory_settings::{Capabilities, SettingsStore};

pub(super) const RETAIL_BUILD: &str = "4b1a9744c15d0a5c2630f542452b4f81";

/// `0x546d67d`: `jne 0x546d79c` (6 bytes: `0F 85 19 01 00 00`).
pub(super) const RT_BRANCH_RVA: u32 = 0x0546_d67d;
pub(super) const RT_BRANCH_LEN: usize = 6;
const STOCK_RT_BRANCH: &str = "75ae049a3ad5db1f995f159789892be1";

/// `0x19445e7..0x1944619`: Series S `1024x1024` shadow/reflection target clamp (50 bytes).
pub(super) const SHADOW_BLOCK_RVA: u32 = 0x0194_45e7;
pub(super) const SHADOW_BLOCK_LEN: usize = 50;
const STOCK_SHADOW_BLOCK: &str = "7aea1e3b4101f41204bd06b4a24f5e5c";

/// `0x3774649..0x377465d`: `jne`/`vmovss`/`jmp`/`vmovss` before `vmulss xmm0, xmm0, xmm6` (20 bytes).
pub(super) const LOD_BLOCK_RVA: u32 = 0x0377_4649;
pub(super) const LOD_BLOCK_LEN: usize = 20;
const STOCK_LOD_BLOCK: &str = "0151ca93bea06966b251360b229dd849";

/// `0x314e756`: `je short 0x314e75f` guarding optional 4K secondary target alloc (2 bytes).
pub(super) const TARGET4K_JE_RVA: u32 = 0x0314_e756;
pub(super) const TARGET4K_JE_LEN: usize = 2;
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

/// One PC graphics title-code patch in the form both loaders take (`collect_title_patches`:
/// RVA, the stock bytes that must be there, the bytes written), with its name. Windows hands it
/// to `PreparedImage::patch` (the patch set is part of the image copy's file name, so a copy
/// made with another set is never reused); Linux to `load_with_patches`, which patches the
/// mapping it makes and caches nothing. Both refuse the whole set if the stock bytes are not there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PcPatch {
    pub rva: u32,
    pub old: Vec<u8>,
    pub new: Vec<u8>,
    pub name: &'static str,
}

/// The PC graphics patches `cfg` asks for, read from the *original* image (`original`, `info`
/// parsed from it): none for another build (`original_hash` is its XXH3-128 hex), and a site whose
/// stock bytes do not hash as expected is left out with a warning.
pub(crate) fn title_patches(
    original_hash: &str,
    original: &[u8],
    info: &victory_pe::ImageInfo,
    cfg: PcGraphicsConfig,
) -> Vec<PcPatch> {
    if original_hash != RETAIL_BUILD {
        return Vec::new();
    }
    sites(cfg, &|rva, len| {
        let at = info.rva_to_file_offset(rva)? as usize;
        original.get(at..at + len).map(<[u8]>::to_vec)
    })
}

/// The one definition of every site: `stock(rva, len)` gives the original bytes there.
fn sites(cfg: PcGraphicsConfig, stock: &dyn Fn(u32, usize) -> Option<Vec<u8>>) -> Vec<PcPatch> {
    let mut out = Vec::new();
    let mut site = |rva: u32, len: usize, hash: &str, name: &'static str, patch: &dyn Fn(&mut [u8])| {
        let Some(old) = stock(rva, len) else {
            tracing::warn!(site = name, rva = format_args!("{rva:#x}"), "PC graphics patch site is not in the image");
            return false;
        };
        let mut new = old.clone();
        if !patch_verified(&mut new, hash, name, patch) {
            return false;
        }
        out.push(PcPatch { rva, old, new, name });
        true
    };

    // `jne 0x546d79c` (`0F 85 19 01 00 00`) -> `jmp 0x546d79c; nop`
    if !cfg.raytracing
        && site(RT_BRANCH_RVA, RT_BRANCH_LEN, STOCK_RT_BRANCH, "raytracing_branch", &|b| {
            b.copy_from_slice(&[0xe9, 0x1a, 0x01, 0x00, 0x00, 0x90]);
        })
    {
        tracing::info!("pc_graphics: Ray Tracing patched Off at {RT_BRANCH_RVA:#x}");
    }

    if let Some(cap) = cfg.target_resolution_cap()
        && site(SHADOW_BLOCK_RVA, SHADOW_BLOCK_LEN, STOCK_SHADOW_BLOCK, "shadow_target_cap", &|b| {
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
        && site(LOD_BLOCK_RVA, LOD_BLOCK_LEN, STOCK_LOD_BLOCK, "lod_multiplier", &|b| {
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
        && site(TARGET4K_JE_RVA, TARGET4K_JE_LEN, STOCK_TARGET4K_JE, "skip_4k_target", &|b| {
            b.copy_from_slice(&[0x90, 0x90]);
        })
    {
        tracing::info!("pc_graphics: secondary 4K target skipped for Low LOD");
    }
    out
}

/// The live shader gates (Vignette, Ray Tracing) from the PC graphics settings. The title-code
/// half is [`title_patches`], which `run_host::load_main` adds to the image's patch list on both
/// hosts (d2f91151 merged the run paths and dropped the old in-place `apply`, so
/// `VICTORY_RAYTRACING=off` patched nothing and skipped no shader in a run).
pub(crate) fn apply_gates() {
    let cfg = PcGraphicsConfig::load();
    victory_gpu::pipeline::set_vignette_enabled(cfg.vignette);
    victory_gpu::pipeline::set_raytracing_enabled(cfg.raytracing);
    tracing::info!(raytracing = cfg.raytracing, vignette = cfg.vignette, "pc_graphics: shader gates set");
}

#[cfg(test)]
#[path = "pc_graphics_tests.rs"]
mod tests;
