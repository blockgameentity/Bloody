use super::*;

/// The stock `jne 0x546d79c` at [`RT_BRANCH_RVA`].
const STOCK_RT_BYTES: [u8; 6] = [0x0f, 0x85, 0x19, 0x01, 0x00, 0x00];

fn rt_off() -> PcGraphicsConfig {
    PcGraphicsConfig {
        raytracing: false,
        ..PcGraphicsConfig::default()
    }
}

/// A reader that holds only the stock RT branch.
fn rt_only(rva: u32, len: usize) -> Option<Vec<u8>> {
    (rva == RT_BRANCH_RVA && len == RT_BRANCH_LEN).then(|| STOCK_RT_BYTES.to_vec())
}

#[test]
fn patch_verified_applies_only_on_exact_stock_hash_match() {
    let mut stock = vec![0x11, 0x22, 0x33, 0x44];
    let stock_hash = victory_core::hash::hash(&stock).to_hex();
    let mut wrong = vec![0x99, 0x22, 0x33, 0x44];

    assert!(!patch_verified(
        &mut wrong,
        &stock_hash,
        "test_mismatch",
        |b| {
            b.fill(0x90);
        }
    ));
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
fn raytracing_off_lists_the_branch_patch_with_its_verified_stock_bytes() {
    // The stock-hash constant is the hash of the documented `jne` bytes.
    assert!(same(&STOCK_RT_BYTES, STOCK_RT_BRANCH));
    let list = sites(rt_off(), &rt_only);
    assert_eq!(
        list,
        vec![PcPatch {
            rva: RT_BRANCH_RVA,
            old: STOCK_RT_BYTES.to_vec(),
            new: vec![0xe9, 0x1a, 0x01, 0x00, 0x00, 0x90],
            name: "raytracing_branch",
        }]
    );
}

#[test]
fn raytracing_on_and_defaults_list_nothing() {
    assert!(sites(PcGraphicsConfig::default(), &rt_only).is_empty());
    // Every default (High/Rt/on) is the stock Series X: no site is even read.
    assert!(sites(PcGraphicsConfig::default(), &|_, _| panic!("read a site")).is_empty());
}

#[test]
fn a_site_with_other_bytes_or_another_build_is_left_out() {
    let other = |rva: u32, len: usize| (rva == RT_BRANCH_RVA).then(|| vec![0x90; len]);
    assert!(sites(rt_off(), &other).is_empty());
    assert!(sites(rt_off(), &|_, _| None).is_empty());
}

/// The old in-place `apply_with_config` (before the list), written out for the config below:
/// the bytes it left in a prepared image.
fn old_apply(image: &mut victory_loader::PreparedImage) {
    let mut put = |rva: u32, at: usize, bytes: &[u8]| {
        let off = image.info.rva_to_file_offset(rva).unwrap() as usize + at;
        image.bytes[off..off + bytes.len()].copy_from_slice(bytes);
    };
    put(RT_BRANCH_RVA, 0, &[0xe9, 0x1a, 0x01, 0x00, 0x00, 0x90]);
    put(SHADOW_BLOCK_RVA, 0, &[0x90, 0x90]);
    for (at, v) in [(9, 1025u32), (22, 1024), (33, 1025), (46, 1024)] {
        put(SHADOW_BLOCK_RVA, at, &v.to_le_bytes());
    }
    let mut lod = [0x90u8; LOD_BLOCK_LEN];
    lod[0] = 0xb8;
    lod[1..5].copy_from_slice(&0.5f32.to_le_bytes());
    lod[5..9].copy_from_slice(&[0xc5, 0xf9, 0x6e, 0xc0]);
    put(LOD_BLOCK_RVA, 0, &lod);
    put(TARGET4K_JE_RVA, 0, &[0x90, 0x90]);
}

/// On the retail image (`VICTORY_DISPLAY_PROFILE_TEST_IMAGE=<game_scarlett_master.exe>`): every
/// site's stock bytes verify, the Windows path (`PreparedImage::patch`) gives the same bytes the
/// old in-place patcher wrote, and each patch set gets a copy name of its own.
#[test]
fn retail_binary_matches_stock_hashes_and_patches_when_env_set() {
    let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    let hash = victory_core::hash::hash(&bytes).to_hex();
    let info = victory_pe::ImageInfo::parse(&bytes).unwrap();
    let cfg = PcGraphicsConfig {
        raytracing: false,
        lod_quality: QualityTier::Low,
        shadow_quality: QualityTier::Medium,
        reflections: ReflectionsTier::High,
        volumetrics: QualityTier::High,
        vignette: false,
    };
    let list = title_patches(hash.as_str(), &bytes, &info, cfg);
    let names: Vec<_> = list.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "raytracing_branch",
            "shadow_target_cap",
            "lod_multiplier",
            "skip_4k_target"
        ]
    );
    assert_eq!(list[0].old, STOCK_RT_BYTES);
    let as_tuples = |l: &[PcPatch]| -> Vec<(u32, Vec<u8>, Vec<u8>)> {
        l.iter()
            .map(|p| (p.rva, p.old.clone(), p.new.clone()))
            .collect()
    };

    let plain = victory_loader::prepare(&bytes).unwrap();
    let mut reference = plain.clone();
    old_apply(&mut reference);
    let mut patched = plain.clone();
    patched.patch(&as_tuples(&list)).unwrap();
    assert!(
        patched.bytes == reference.bytes,
        "the list writes what the in-place patcher wrote"
    );

    let rt = title_patches(hash.as_str(), &bytes, &info, rt_off());
    assert_eq!(rt, list[..1]);
    let mut rt_only = plain.clone();
    rt_only.patch(&as_tuples(&rt)).unwrap();
    let names = [plain.file_name(), rt_only.file_name(), patched.file_name()];
    assert!(
        names[0] != names[1] && names[1] != names[2] && names[0] != names[2],
        "{names:?}"
    );
    assert!(title_patches(hash.as_str(), &bytes, &info, PcGraphicsConfig::default()).is_empty());
    // Another build: nothing, whatever the settings.
    assert!(title_patches("0123", &bytes, &info, cfg).is_empty());
}
