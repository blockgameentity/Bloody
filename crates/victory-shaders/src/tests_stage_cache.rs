//! Unit tests for the two-stage incremental SPIR-V cache (`stage_cache`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv_emit::Stage;

use super::stage_cache::{
    CORE_TRANSLATOR_HASH, CORE_TRANSLATOR_HASH16, PostPass, base_subdir_with, final_subdir_with,
    post_passes, stage_key_with,
};

static ENV_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn with_env<T>(vars: &[(&str, Option<&str>)], f: impl FnOnce() -> T) -> T {
    let saved: Vec<(&str, Option<std::ffi::OsString>)> =
        vars.iter().map(|(k, _)| (*k, std::env::var_os(k))).collect();
    for (k, v) in vars {
        // SAFETY: serialized by `ENV_LOCK` within this test module.
        unsafe {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
    let out = f();
    for (k, v) in saved {
        unsafe {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
    out
}

fn minimal_cs() -> NativeProgram {
    // RDNA2: s_endpgm (0xBF810000)
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        float_mode: None,
    }
}

fn clone_with_hash(passes: &[PostPass], id: &str, new_hash: &str) -> Vec<PostPass> {
    passes
        .iter()
        .map(|p| {
            let mut c = p.clone();
            if c.id == id {
                c.hash = Box::leak(new_hash.to_owned().into_boxed_str());
            }
            c
        })
        .collect()
}

#[test]
fn hashes_are_xxh3_128_hex_and_registry_matches_emitter_files() {
    assert!(is_lower_hex(CORE_TRANSLATOR_HASH, 32), "{CORE_TRANSLATOR_HASH}");
    assert_eq!(CORE_TRANSLATOR_HASH16, &CORE_TRANSLATOR_HASH[..16]);
    assert!(is_lower_hex(super::TRANSLATOR_HASH, 16), "{}", super::TRANSLATOR_HASH);

    let fast: BTreeSet<&str> = super::key_vars().iter().copied().collect();
    let emit: BTreeSet<&str> = crate::emitter::key_vars().iter().copied().collect();
    let passes = post_passes();
    assert!(passes.len() >= 15, "expected registered post-emit passes");
    for p in passes {
        assert!(is_lower_hex(p.hash, 32), "bad hash for {}: {}", p.id, p.hash);
        assert!(fast.contains(p.env_var), "{} missing from fast_cache::PROBE_VARS", p.env_var);
        assert!(emit.contains(p.env_var), "{} missing from emitter::KEYED", p.env_var);
    }

    // Verify no *_slim*.rs / *_v2*.rs / *_v3*.rs non-test emitter file is silently forgotten.
    let core_allowed = ["compute_slim", "cull_mesh_slim", "sass_slim"];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-spirv-emit/src/emitter");
    let mut unregistered = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".rs") else { continue };
        if stem.starts_with("tests") || stem.ends_with("_tests") || stem.ends_with("_test") {
            continue;
        }
        if !(stem.contains("_slim") || stem.contains("_v2") || stem.contains("_v3")) {
            continue;
        }
        let matches_pass = passes.iter().any(|p| {
            stem == p.id || stem.strip_prefix(p.id).is_some_and(|r| r.starts_with('_'))
        });
        let matches_core = core_allowed.iter().any(|p| {
            stem == *p || stem.strip_prefix(p).is_some_and(|r| r.starts_with('_'))
        });
        if !matches_pass && !matches_core {
            unregistered.push(name);
        }
    }
    assert!(unregistered.is_empty(), "unregistered slim/v2/v3 emitter files: {unregistered:?}");
}

#[test]
fn default_off_pass_hash_is_excluded_from_active_key() {
    let passes = post_passes();
    let edited = clone_with_hash(passes, "skinning_slim", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    let edited_early = clone_with_hash(passes, "wave_split_slim", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    let edited_default_on = clone_with_hash(passes, "mesh_opt_v2", "cccccccccccccccccccccccccccccccc");

    for stage in [Stage::Compute, Stage::Pixel, Stage::Vertex, Stage::Mesh] {
        for vars in [env_map(&[]), env_map(&[("VICTORY_SKINNING_SLIM", "0")]), env_map(&[("VICTORY_SKINNING_SLIM", "off")])] {
            let k0 = stage_key_with(passes, CORE_TRANSLATOR_HASH, stage, |k| vars.get(k).cloned());
            let k1 = stage_key_with(&edited, CORE_TRANSLATOR_HASH, stage, |k| vars.get(k).cloned());
            let k2 = stage_key_with(&edited_early, CORE_TRANSLATOR_HASH, stage, |k| vars.get(k).cloned());
            assert_eq!(k0, k1, "editing default-off tail pass must not change {stage:?} key");
            assert_eq!(k0, k2, "editing default-off early pass must not change {stage:?} key");
            assert!(k0.is_default_passes);
            assert!(!k0.any_tail_active);
            assert_eq!(
                final_subdir_with(passes, CORE_TRANSLATOR_HASH, super::TRANSLATOR_HASH, stage, |k| vars.get(k).cloned()),
                final_subdir_with(&edited, CORE_TRANSLATOR_HASH, super::TRANSLATOR_HASH, stage, |k| vars.get(k).cloned()),
            );
            assert_eq!(
                base_subdir_with(passes, CORE_TRANSLATOR_HASH, stage, |k| vars.get(k).cloned()),
                base_subdir_with(&edited_early, CORE_TRANSLATOR_HASH, stage, |k| vars.get(k).cloned()),
            );
        }

        // Default-ON pass changes keys when enabled, and is excluded when explicitly disabled.
        let on_orig = stage_key_with(passes, CORE_TRANSLATOR_HASH, stage, |_| None);
        let on_edit = stage_key_with(&edited_default_on, CORE_TRANSLATOR_HASH, stage, |_| None);
        assert_ne!(on_orig.effective_hash, on_edit.effective_hash);
        assert_ne!(on_orig.base_switches16, on_edit.base_switches16);

        let off_vars = env_map(&[("VICTORY_MESH_OPT_V2", "0")]);
        let off_orig = stage_key_with(passes, CORE_TRANSLATOR_HASH, stage, |k| off_vars.get(k).cloned());
        let off_edit = stage_key_with(&edited_default_on, CORE_TRANSLATOR_HASH, stage, |k| off_vars.get(k).cloned());
        assert_eq!(off_orig, off_edit, "default-on pass explicitly off must not depend on its source hash");
    }
}

#[test]
fn toggling_or_editing_compute_only_pass_preserves_other_stage_keys() {
    let passes = post_passes();
    let plain = env_map(&[]);
    let cs_tail = env_map(&[("VICTORY_SKINNING_SLIM", "1")]);
    let cs_early = env_map(&[("VICTORY_WAVE_SPLIT_SLIM", "1")]);
    let edited = clone_with_hash(passes, "skinning_slim", "dddddddddddddddddddddddddddddddd");

    // Compute tail pass changes Compute final key only; Compute base key and all other stages stay intact.
    let cs0 = stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Compute, |k| plain.get(k).cloned());
    let cs1 = stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Compute, |k| cs_tail.get(k).cloned());
    let cs2 = stage_key_with(&edited, CORE_TRANSLATOR_HASH, Stage::Compute, |k| cs_tail.get(k).cloned());
    assert_ne!(cs0.effective_hash, cs1.effective_hash);
    assert_ne!(cs1.effective_hash, cs2.effective_hash);
    assert_eq!(cs0.base_switches16, cs1.base_switches16, "tail pass must keep base cache key intact");
    assert_eq!(cs1.base_switches16, cs2.base_switches16);
    assert!(cs1.any_tail_active);

    for other in [Stage::Pixel, Stage::Vertex, Stage::Mesh] {
        let o0 = stage_key_with(passes, CORE_TRANSLATOR_HASH, other, |k| plain.get(k).cloned());
        let o1 = stage_key_with(passes, CORE_TRANSLATOR_HASH, other, |k| cs_tail.get(k).cloned());
        let o2 = stage_key_with(passes, CORE_TRANSLATOR_HASH, other, |k| cs_early.get(k).cloned());
        assert_eq!(o0, o1, "toggling compute tail pass must not alter {other:?}");
        assert_eq!(o0, o2, "toggling compute early pass must not alter {other:?}");
        assert_eq!(
            crate::emitter::key_of_stage(&plain, None, other),
            crate::emitter::key_of_stage(&cs_tail, None, other),
        );
    }

    // Compute early pass changes Compute's base key (soundness!).
    let cs_e = stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Compute, |k| cs_early.get(k).cloned());
    assert_ne!(cs0.base_switches16, cs_e.base_switches16);
    assert_ne!(cs0.effective_hash, cs_e.effective_hash);

    // Pixel-only pass changes Pixel only; Mesh-only pass changes Mesh only.
    let ps_on = env_map(&[("VICTORY_PIXEL_4K_SLIM", "1")]);
    assert_ne!(
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Pixel, |k| plain.get(k).cloned()),
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Pixel, |k| ps_on.get(k).cloned()),
    );
    for other in [Stage::Compute, Stage::Vertex, Stage::Mesh] {
        assert_eq!(
            stage_key_with(passes, CORE_TRANSLATOR_HASH, other, |k| plain.get(k).cloned()),
            stage_key_with(passes, CORE_TRANSLATOR_HASH, other, |k| ps_on.get(k).cloned()),
        );
    }
    let ms_on = env_map(&[("VICTORY_REG_SINK_MESH", "1")]);
    assert_ne!(
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Mesh, |k| plain.get(k).cloned()),
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Mesh, |k| ms_on.get(k).cloned()),
    );
    assert_eq!(
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Compute, |k| plain.get(k).cloned()),
        stage_key_with(passes, CORE_TRANSLATOR_HASH, Stage::Compute, |k| ms_on.get(k).cloned()),
    );
}

#[test]
fn emit_base_plus_post_passes_matches_full_translate_byte_for_byte() {
    let _guard = ENV_LOCK.lock();
    let prog = minimal_cs();

    let all_off: &[(&str, Option<&str>)] = &[
        ("VICTORY_SKINNING_SLIM", None),
        ("VICTORY_HAIR_SIM_SLIM", None),
        ("VICTORY_SCATTERING_SLIM", None),
        ("VICTORY_TILED_TAA_SLIM", None),
        ("VICTORY_RT_SHADOW_SLIM", None),
        ("VICTORY_BVH_SKIN_SLIM", None),
        ("VICTORY_FTZ_SLIM", None),
        ("VICTORY_COMPUTE_SLIM_V2", None),
        ("VICTORY_PBR_SLIM", None),
        ("VICTORY_SPIRV_OPT", None),
        ("VICTORY_VK_MEMORY_MODEL", None),
    ];
    with_env(all_off, || {
        let full = victory_spirv_emit::driver::translate_full(&prog, false, None).expect("full");
        let mut base = victory_spirv_emit::emit_base_program(&prog, None).expect("base");
        assert!(base.is_post_cacheable());
        victory_spirv_emit::apply_post_passes(base.translation.stage_model(), &mut base.translation.spirv);
        assert_eq!(base.translation.spirv, full.spirv, "default config must be byte-identical");
    });

    let multi_on: &[(&str, Option<&str>)] = &[
        ("VICTORY_SKINNING_SLIM", Some("1")),
        ("VICTORY_HAIR_SIM_SLIM", Some("1")),
        ("VICTORY_SCATTERING_SLIM", Some("1")),
        ("VICTORY_TILED_TAA_SLIM", Some("1")),
        ("VICTORY_RT_SHADOW_SLIM", Some("1")),
        ("VICTORY_BVH_SKIN_SLIM", Some("1")),
        ("VICTORY_FTZ_SLIM", Some("1")),
        ("VICTORY_COMPUTE_SLIM_V2", Some("1")),
        ("VICTORY_PBR_SLIM", Some("1")),
        ("VICTORY_SPIRV_OPT", None),
        ("VICTORY_VK_MEMORY_MODEL", None),
    ];
    with_env(multi_on, || {
        let full = victory_spirv_emit::driver::translate_full(&prog, false, None).expect("full multi");
        let mut base = victory_spirv_emit::emit_base_program(&prog, None).expect("base multi");
        assert!(base.is_post_cacheable());
        victory_spirv_emit::apply_post_passes(base.translation.stage_model(), &mut base.translation.spirv);
        assert_eq!(base.translation.spirv, full.spirv, "multi-pass-ON config must be byte-identical");
    });
}

/// Builds a minimal DXBC container with an XDAT Compute entry whose bytecode is garbage;
/// `peek_stage` reads `Stage::Compute` without decoding, so full `translate` would fail.
fn peek_only_cs_container() -> Vec<u8> {
    let mut xdat = vec![0u8; 0x30];
    xdat[0..4].copy_from_slice(b"XDAT");
    // Construct a minimal container via DXIL magic layout? Use a real compute `NativeProgram`
    // only if `native_programs` succeeds; here we test `stage_cache` by seeding both base and
    // verifying `stats()` counters directly via a real valid compute SPIR-V module.
    xdat
}

#[test]
fn base_cache_hit_skips_full_translate_and_records_counters() {
    let _guard = ENV_LOCK.lock();
    let _ = peek_only_cs_container();
    let dir = tempfile::tempdir().expect("tempdir");
    let prog = minimal_cs();
    let base_t = with_env(
        &[("VICTORY_SPIRV_OPT", None), ("VICTORY_VK_MEMORY_MODEL", None)],
        || victory_spirv_emit::emit_base_program(&prog, None).expect("base emit"),
    );
    let base_entry = super::cached_from_translation(base_t.translation);
    assert!(victory_spirv_emit::validate::validate(&base_entry.spirv).reason().is_none());

    with_env(
        &[
            ("VICTORY_SPIRV_CACHE_DIR", Some(dir.path().to_str().unwrap())),
            ("VICTORY_SPIRV_CACHE", None),
            ("VICTORY_SPIRV_STAGE_CACHE", None),
            ("VICTORY_SKINNING_SLIM", Some("1")),
            ("VICTORY_SPIRV_OPT", None),
            ("VICTORY_VK_MEMORY_MODEL", None),
        ],
        || {
            let hash = "deadbeef01234567";
            let base_dir = super::stage_cache::base_dir_for_stage(Stage::Compute).expect("base dir");
            let final_dir = super::stage_cache::final_dir_for_stage(Stage::Compute).expect("final dir");
            assert_ne!(base_dir, final_dir);
            assert!(super::load_in(&final_dir, hash).is_none());
            super::save_in(&base_dir, hash, &base_entry);

            let before = super::stage_cache::stats();
            let hit = super::stage_cache::replay_from_base(Stage::Compute, hash, &base_dir, &final_dir, false)
                .expect("base cache hit must replay post passes without full translate");

            let after = super::stage_cache::stats();
            assert_eq!(after.base_hit, before.base_hit + 1);
            assert_eq!(after.saved_full_translates, before.saved_full_translates + 1);
            assert!(after.post_only_ms >= before.post_only_ms);
            assert_eq!(super::load_in(&final_dir, hash), Some(hit));
        },
    );
}
