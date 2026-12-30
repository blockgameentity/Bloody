//! Unit tests for the two-stage incremental SPIR-V cache (`stage_cache`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv_emit::Stage;

use super::stage_cache::{
    CORE_TRANSLATOR_HASH, CORE_TRANSLATOR_HASH16, PostPass, all_active_stage_dirs,
    apply_after_base_emit_with, base_subdir_with, final_dir_for_stage, final_subdir_with,
    has_interlock_ext, post_passes, replay_with_post_fn, stage_key_with,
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

fn minimal_interlock_ps_spirv() -> Vec<u8> {
    let ext = b"SPV_EXT_fragment_shader_interlock\0\0\0";
    let mut words = vec![
        0x0723_0203u32,
        0x0001_0300,
        0,
        1,
        0,
    ];
    let wc = 1 + (ext.len() / 4);
    words.push(((wc as u32) << 16) | 10); // OpExtension
    for chunk in ext.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(*chunk));
    }
    words.push((3 << 16) | 14); // OpMemoryModel Logical GLSL450
    words.push(0);
    words.push(1);
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[test]
fn stage_aware_is_cached_load_bytes_and_cached_hashes() {
    let _guard = ENV_LOCK.lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let cs_entry = super::CachedSpirv {
        spirv: vec![1, 2, 3, 4],
        vertex_inputs: vec![],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![0],
        root_srvs: vec![],
    };
    let ps_entry = super::CachedSpirv {
        spirv: vec![5, 6, 7, 8, 9, 10, 11, 12],
        vertex_inputs: vec![(0, 4)],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![],
        root_srvs: vec![1],
    };
    let cs_hash = "aa11223344556677";
    let ps_hash = "bb11223344556688";

    with_env(
        &[
            ("VICTORY_SPIRV_CACHE_DIR", Some(dir.path().to_str().unwrap())),
            ("VICTORY_SPIRV_CACHE", None),
            ("VICTORY_SPIRV_STAGE_CACHE", None),
            ("VICTORY_SKINNING_SLIM", Some("1")),
            ("VICTORY_PIXEL_4K_SLIM", None),
            ("VICTORY_REG_SINK_MESH", None),
            ("VICTORY_FRAGMENT_TEST", None),
            ("VICTORY_FRAGMENT_TEST_ONLY", None),
            ("VICTORY_FRAGMENT_PROBE", None),
        ],
        || {
            // Read-only directory discovery must not create directories on disk.
            let active_before = all_active_stage_dirs();
            assert_eq!(active_before.len(), 2, "expected [default, compute], got {active_before:?}");
            for d in &active_before {
                assert!(!d.exists(), "all_active_stage_dirs must not create {}", d.display());
            }

            // Compute-only override must not pollute unaffected stages' directory names.
            let vs_dir = final_dir_for_stage(Stage::Vertex).expect("vs dir");
            let ps_dir = final_dir_for_stage(Stage::Pixel).expect("ps dir");
            let ms_dir = final_dir_for_stage(Stage::Mesh).expect("ms dir");
            let cs_dir = final_dir_for_stage(Stage::Compute).expect("cs dir");
            assert_eq!(vs_dir, ps_dir);
            assert_eq!(ps_dir, ms_dir);
            assert_ne!(cs_dir, ps_dir);
            let expected_default = format!(
                "spirv-{}",
                super::TRANSLATOR_HASH
            );
            assert!(
                ps_dir.file_name().unwrap().to_string_lossy().starts_with(&expected_default),
                "unaffected stage dir should stay on default key: {}",
                ps_dir.display()
            );

            assert!(!super::is_cached(cs_hash));
            assert!(!super::is_cached(ps_hash));

            super::save_in(&cs_dir, cs_hash, &cs_entry);
            super::save_in(&ps_dir, ps_hash, &ps_entry);

            assert!(super::is_cached(cs_hash));
            assert!(super::is_cached(ps_hash));
            assert!(super::is_cached_for_stage(cs_hash, Stage::Compute));
            assert!(!super::is_cached_for_stage(cs_hash, Stage::Pixel));
            assert!(super::is_cached_for_stage(ps_hash, Stage::Pixel));
            assert!(!super::is_cached_for_stage(ps_hash, Stage::Compute));
            assert!(super::entry_bytes(cs_hash) > 0);
            assert!(super::entry_bytes(ps_hash) > 0);
            assert_eq!(super::entry_bytes("0000000000000000"), 0);
            assert_eq!(super::load_spirv(cs_hash), Some(cs_entry.clone()));
            assert_eq!(super::load_spirv(ps_hash), Some(ps_entry.clone()));
            assert_eq!(super::cached_hashes(), vec![cs_hash.to_owned(), ps_hash.to_owned()]);
        },
    );

    with_env(
        &[
            ("VICTORY_SPIRV_CACHE_DIR", Some(dir.path().to_str().unwrap())),
            ("VICTORY_SPIRV_CACHE", Some("0")),
            ("VICTORY_SKINNING_SLIM", Some("1")),
        ],
        || {
            assert!(all_active_stage_dirs().is_empty());
            assert!(!super::is_cached(cs_hash));
            assert_eq!(super::entry_bytes(cs_hash), 0);
            assert_eq!(super::load_spirv(cs_hash), None);
        },
    );
}

#[test]
fn replay_rolls_back_to_valid_base_when_post_pass_breaks_validation() {
    let _guard = ENV_LOCK.lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let base_dir = dir.path().join("base");
    let final_dir = dir.path().join("final");
    let hash = "280dbe2298c76016";
    let base_entry = super::CachedSpirv {
        spirv: vec![0x03, 0x02, 0x23, 0x07, 1, 2, 3, 4],
        vertex_inputs: vec![],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![0],
        root_srvs: vec![],
    };
    super::save_in(&base_dir, hash, &base_entry);

    let before = super::stage_cache::stats();
    let got = replay_with_post_fn(
        Stage::Compute,
        hash,
        &base_dir,
        &final_dir,
        false,
        |_s, spv| spv.push(0xff),
        |spv| (spv.last() == Some(&0xff)).then(|| "ID '31184' has not been defined".to_owned()),
    )
    .expect("must roll back to valid base instead of forcing full translate");
    let after = super::stage_cache::stats();

    assert_eq!(got, base_entry);
    assert_eq!(super::load_in(&final_dir, hash), Some(base_entry));
    assert_eq!(after.base_hit, before.base_hit + 1);
    assert_eq!(after.saved_full_translates, before.saved_full_translates + 1);
    assert_eq!(after.post_replay_rollbacks, before.post_replay_rollbacks + 1);
}

#[test]
fn replay_falls_back_on_corrupt_base_interlock_or_blocked() {
    let _guard = ENV_LOCK.lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let base_dir = dir.path().join("base");
    let final_dir = dir.path().join("final");

    // 1. Corrupt base entry must return None and leave final_dir empty.
    let bad_hash = "1111111111111111";
    let bad_entry = super::CachedSpirv {
        spirv: vec![0xde, 0xad],
        vertex_inputs: vec![],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
    };
    super::save_in(&base_dir, bad_hash, &bad_entry);
    let before = super::stage_cache::stats();
    assert!(
        replay_with_post_fn(
            Stage::Compute,
            bad_hash,
            &base_dir,
            &final_dir,
            false,
            |_s, _spv| {},
            |_spv| Some("invalid header".to_owned()),
        )
        .is_none()
    );
    let after = super::stage_cache::stats();
    assert_eq!(after.base_hit, before.base_hit + 1);
    assert_eq!(after.saved_full_translates, before.saved_full_translates);
    assert_eq!(after.post_replay_rollbacks, before.post_replay_rollbacks);
    assert!(super::load_in(&final_dir, bad_hash).is_none());

    // 2. Interlock Pixel module must not bypass interlock::wrap via rollback.
    let il_hash = "2222222222222222";
    let il_spirv = minimal_interlock_ps_spirv();
    assert!(has_interlock_ext(Stage::Pixel, &il_spirv));
    let il_entry = super::CachedSpirv {
        spirv: il_spirv,
        vertex_inputs: vec![],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
    };
    super::save_in(&base_dir, il_hash, &il_entry);
    assert!(
        replay_with_post_fn(
            Stage::Pixel,
            il_hash,
            &base_dir,
            &final_dir,
            false,
            |_s, spv| spv.push(0xaa),
            |spv| (spv.last() == Some(&0xaa)).then(|| "broken post".to_owned()),
        )
        .is_none()
    );
    assert!(super::load_in(&final_dir, il_hash).is_none());

    // 3. Blocked replay must return None without invoking apply_fn.
    let mut called = false;
    assert!(
        replay_with_post_fn(
            Stage::Pixel,
            il_hash,
            &base_dir,
            &final_dir,
            true,
            |_s, _spv| called = true,
            |_spv| None,
        )
        .is_none()
    );
    assert!(!called);
}

#[test]
fn apply_after_base_emit_keeps_validated_base_when_tail_pass_breaks() {
    let _guard = ENV_LOCK.lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let final_dir = dir.path().join("final");
    let hash = "6776381b4464461e";
    let orig = super::CachedSpirv {
        spirv: vec![0x03, 0x02, 0x23, 0x07, 9, 8, 7, 6],
        vertex_inputs: vec![],
        vertex_outputs: vec![],
        mesh_pull: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
    };
    let mut entry = orig.clone();
    let before = super::stage_cache::stats();
    apply_after_base_emit_with(
        Stage::Compute,
        hash,
        &final_dir,
        &mut entry,
        |_s, spv| spv.extend_from_slice(&[0xfe, 0xed]),
        |spv| spv.ends_with(&[0xfe, 0xed]).then(|| "ID '33989' has not been defined".to_owned()),
    );
    let after = super::stage_cache::stats();
    assert_eq!(entry, orig);
    assert_eq!(super::load_in(&final_dir, hash), Some(orig));
    assert_eq!(after.post_replay_rollbacks, before.post_replay_rollbacks + 1);
}
