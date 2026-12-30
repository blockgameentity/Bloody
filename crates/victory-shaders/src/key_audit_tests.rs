//! Every switch the translator reads keys a cache: `victory translate --key-vars`
//! (`fast_cache::key_vars` + `emitter::key_vars`) is what `victory-soak --ab-live`
//! uses to decide which A/B sides share a warm, and what `fast_cache` keys its
//! folder by. A switch read by the translator and missing from both lists is
//! served the plain module and shares the plain warm: a silent A/B of nothing.

use std::collections::BTreeSet;
use std::path::Path;

/// Read by the translator, but tooling rather than translation: dumps, traces and
/// the validator's plumbing. They change no emitted module.
const TOOLING: &[&str] = &[
    // The same decoded GFX10 instruction stream from Blood and from Rust (`victory_shader::gfx10`).
    "VICTORY_BLOOD_GFX10_DECODE",
    // The same words from Blood and from Rust (`emitter/tests_pure_dce_blood.rs`).
    "VICTORY_BLOOD_SPIRV_DCE",
    "VICTORY_BLOOD_SPIRV_OPT",
    "VICTORY_BLOOD_SPIRV_OPT_V2",
    "VICTORY_BLOOD_SPIRV_OPT_V3",
    "VICTORY_BLOOD_SPIRV_OPT_V4",
    "VICTORY_BLOOD_SPIRV_OPT_V5",
    "VICTORY_BLOOD_SPIRV_OPT_V6",
    "VICTORY_BLOOD_SPIRV_OPT_V7",
    "VICTORY_BLOOD_SPIRV_OPT_V8",
    "VICTORY_BLOOD_SPIRV_OPT_V9",
    "VICTORY_BLOOD_SPIRV_OPT_V10",
    // The same instruction list from Blood and from Rust (`victory_spirv::parse`).
    "VICTORY_BLOOD_SPIRV_SCAN",
    // Two-stage incremental SPIR-V cache toggle (tooling; changes no emitted module).
    "VICTORY_SPIRV_STAGE_CACHE",
    "VICTORY_LICM_TRACE",
    "VICTORY_EMIT_CENSUS",
    "VICTORY_PROLOGUE_STATS",
    "VICTORY_LANE_EXACT_TRACE",
    "VICTORY_LDS_BARRIER_TRACE",
    "VICTORY_TRANSLATE_PHASES",
    "VICTORY_TYPED_UNSWITCH_TRACE",
    "VICTORY_NORM_DUMP",
    "VICTORY_SPIRV_DUMP",
    "VICTORY_SPIRV_INPROCESS",
    "VICTORY_SPIRV_TOOLS_LIB",
    "VICTORY_SPIRV_TOOLS_LIBDIR",
    "VICTORY_SPIRV_VAL",
    "VICTORY_STRUCTURED_DUMP",
    "VICTORY_UDIV_WHY",
];

fn keyed() -> BTreeSet<&'static str> {
    crate::fast_cache::key_vars().iter().chain(crate::emitter::key_vars()).copied().collect()
}

/// `"VICTORY_..."` string literals of the non-test sources under `dir`.
fn literals(dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if p.is_dir() {
            literals(&p, out);
            continue;
        }
        // The translator hash skips the same test-only files (`build.rs`).
        if !name.ends_with(".rs") || name.starts_with("tests") || name.contains("_test") {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap_or_default();
        // Code after a file's `#[cfg(test)] mod tests` is test code.
        let text = text.split("#[cfg(test)]\nmod tests").next().unwrap_or("");
        for (at, _) in text.match_indices("\"VICTORY_") {
            let rest = &text[at + 1..];
            let end = rest.find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')).unwrap_or(rest.len());
            if rest[end..].starts_with('"') {
                out.insert(rest[..end].to_owned());
            }
        }
    }
}

#[test]
fn every_switch_the_translator_reads_is_keyed_or_tooling() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut read = BTreeSet::new();
    for name in ["victory-shader", "victory-spirv", "victory-spirv-emit"] {
        literals(&crates.join(name).join("src"), &mut read);
    }
    assert!(read.contains("VICTORY_GVN_ROOT"), "the scan found nothing: {read:?}");
    let keyed = keyed();
    let missing: Vec<&String> = read.iter().filter(|v| !keyed.contains(v.as_str()) && !TOOLING.contains(&v.as_str())).collect();
    assert!(missing.is_empty(), "read by the translator but in no key list (add to `fast_cache::PROBE_VARS`): {missing:?}");
}

/// The A/B switches of 2026-12-12: the translator ones key both lists (a side warms on
/// its own); `VICTORY_SRV_SWIZZLE` is a view switch (`victory-vulkan::component_mapping`),
/// so a side with it shares the plain warm.
#[test]
fn todays_ab_switches_are_classified() {
    let (fast, emit): (BTreeSet<_>, BTreeSet<_>) =
        (crate::fast_cache::key_vars().iter().copied().collect(), crate::emitter::key_vars().iter().copied().collect());
    for v in [
        "VICTORY_SPIRV_MEM2REG",
        "VICTORY_GVN_ROOT",
        "VICTORY_GVN_SMEM",
        "VICTORY_LIFT_LEGACY_WIDE",
        "VICTORY_LEGACY_MUL_OPT",
        "VICTORY_LEGACY_MUL_FINITE",
        "VICTORY_BARRIER_SCALAR_CMP",
        "VICTORY_BARRIER_UNIFORM_VALU",
        "VICTORY_BARRIER_NO_SKIP",
        "VICTORY_LDS_NO_SKIP",
        "VICTORY_LDS_READ_FIRST",
        "VICTORY_UNSET_SGPR",
        "VICTORY_SDWA_SOURCES",
        "VICTORY_LDS_LOOP_BARRIERS",
        "VICTORY_LDS_TABLES",
        "VICTORY_WAVE_REDUCE_SMALL",
        "VICTORY_WAVE_BUTTERFLY",
        "VICTORY_BARRIER_CLOSED",
        "VICTORY_GVN_LATE",
        "VICTORY_ROTATED_LOOPS",
        "VICTORY_PTR_PAGEDIR",
        "VICTORY_VIEW_BOUNDED_LOADS",
        "VICTORY_SMEM_BOUNDS",
        "VICTORY_SMEM_WHOLE",
        "VICTORY_SMEM_ROWS",
        "VICTORY_VIEW_DIRECT",
        "VICTORY_BOUNDS_ROOT",
        "VICTORY_SOFFSET_RANGE",
        "VICTORY_TABLE_REACH",
        "VICTORY_RESOLVE_SPECULATE",
        "VICTORY_LICM_DEDUP",
        "VICTORY_LICM_MIN_SITES",
        "VICTORY_LICM_VARS",
        "VICTORY_PCF_SHARED_TAIL",
        "VICTORY_HW_PCF",
        "VICTORY_POINT_SNAP_SKIP_OWN",
        "VICTORY_FOLD_CONST_BRANCHES",
        "VICTORY_CONSERVATIVE_DEPTH",
        "VICTORY_FRAG_DEPTH_EXPORT",
        "VICTORY_PACK2_PSV_ROW",
        "VICTORY_BUILT_STRIDE",
        "VICTORY_LITERAL_MASK",
        "VICTORY_TITLE_ADDR",
        "VICTORY_LICM_LITERALS",
        "VICTORY_TYPED_ALIGN_CALLEE",
        "VICTORY_PACK2_CHANNELS",
        "VICTORY_SAMPLER_HEAP",
        "VICTORY_TYPED_ONCE",
        "VICTORY_LANE_EXACT_FAR",
        "VICTORY_WATER_REJECT",
        "VICTORY_READFIRST_WIDE",
        "VICTORY_MASK_LANE_BITS",
        "VICTORY_MASK_HALVES",
        "VICTORY_UNSET_VGPR",
        "VICTORY_MASK_LANE_BITS_QUAD",
        "VICTORY_SAVEEXEC_EXEC",
        "VICTORY_SPILL_MOVREL",
        "VICTORY_BVH_RAY_QUERY",
        "VICTORY_RAYTRACING",
        "VICTORY_WRITELANE_NO_EXEC",
        "VICTORY_STALE_LANES",
        "VICTORY_SAMPLER_PICK_REUSE",
        "VICTORY_ROOT_LOAD_CSE",
        "VICTORY_PSB_LOAD_HOIST",
        "VICTORY_GUARD_ROW_SHARE",
        "VICTORY_GUARD_RANGE_COALESCE",
        "VICTORY_PTR_GUARD_HOIST",
        "VICTORY_GUARD_COALESCE_V2",
        "VICTORY_GUARD_SLIM_V3",
        "VICTORY_RESOLVE_HOIST",
        "VICTORY_LCA_HOIST",
        "VICTORY_LCA_LOAD_HOIST",
        "VICTORY_MESH_OPT",
        "VICTORY_MESH_OPT_V2",
        "VICTORY_CULL_MESH_SLIM",
        "VICTORY_COMPUTE_SLIM_V2",
        "VICTORY_PBR_SLIM",
        "VICTORY_RT_SHADOW_SLIM",
        "VICTORY_SHADOWMASK_LOOP_OPT",
        "VICTORY_RT_GI_SLIM",
        "VICTORY_RTGI_LOOP_SLIM",
        "VICTORY_SCATTERING_SLIM",
        "VICTORY_TILED_TAA_SLIM",
        "VICTORY_PIXEL_4K_SLIM",
        "VICTORY_MESH_GBUF_4K_SLIM",
        "VICTORY_BVH_SKIN_SLIM",
        "VICTORY_SKINNING_SLIM",
        "VICTORY_HAIR_SIM_SLIM",
        "VICTORY_SCREENPROBES_SLIM",
        "VICTORY_PROBES_SLIM",
        "VICTORY_VOLUMETRICS_V2",
        "VICTORY_HAIR_V2",
        "VICTORY_RT_RESOLVE_SLIM",
        "VICTORY_PIXEL_PBR_V2",
        "VICTORY_TAIL_SLIM",
        "VICTORY_TILED_DOF_SLIM",
        "VICTORY_RT_REFLECTIONS_V2",
        "VICTORY_RAY_QUERY_POSITION_FETCH",
        "VICTORY_REG_SINK_COMPUTE",
        "VICTORY_BRANCH_FUSE",
        "VICTORY_IMG_DESC_CSE",
        "VICTORY_OUTPUT",
        "VICTORY_TAA_WIDTH",
        "VICTORY_PYRAMID_4X3",
        "VICTORY_QUAD_KILL",
        "VICTORY_POS_W",
        "VICTORY_QUAD_SWIZZLE",
        "VICTORY_ATOMIC_FOLD",
        "VICTORY_WAVE_BARRIER_OPT",
        "VICTORY_WAVE_SPLIT_SLIM",
        "VICTORY_WAVE_SPLIT_V3",
        "VICTORY_FTZ_SLIM",
        "VICTORY_INTERP_F16_KEEP",
        "VICTORY_INTERP_MOV_F16",
        "VICTORY_BOUNDS_UNSWITCH_MIN_PCT",
        "VICTORY_TYPED_ZERO_ST",
        "VICTORY_LATE_DCE",
        "VICTORY_LATE_FOLD",
        "VICTORY_SASS_SLIM",
        "VICTORY_COMPUTE_SLIM",
    ] {
        assert!(fast.contains(v) && emit.contains(v), "{v} must key both lists");
    }
    // Not read by any translator crate (runtime view swizzle).
    {
        let v = "VICTORY_SRV_SWIZZLE";
        assert!(!keyed().contains(v), "{v} keys a translation it does not change");
    }
}

/// Each `VICTORY_MESH_PROBE` mode is its own translation in both caches.
#[test]
fn the_mesh_probe_modes_key_both_lists() {
    let modes: [&[(&str, &str)]; 4] =
        [&[], &[("VICTORY_MESH_PROBE", "count")], &[("VICTORY_MESH_PROBE", "naninit")], &[("VICTORY_MESH_PROBE", "empty")]];
    let emit: BTreeSet<_> = modes.iter().map(|p| crate::emitter::key_of(&env(p), None)).collect();
    let fast: BTreeSet<_> = modes
        .iter()
        .map(|p| {
            let v = env(p);
            crate::fast_cache::probe_suffix(|k| v.get(k).cloned())
        })
        .collect();
    assert_eq!((emit.len(), fast.len()), (modes.len(), modes.len()));
}

/// `VICTORY_OUTPUT` is in a key only as the width it puts into the TAA resolve: a run without it, at 16:9 or
/// with `VICTORY_TAA_WIDTH=0` has the plain key.
#[test]
fn the_output_size_keys_only_a_run_it_changes() {
    let emit = |p: &[(&str, &str)]| crate::emitter::key_of(&env(p), None);
    let fast = |p: &[(&str, &str)]| {
        let v = env(p);
        crate::fast_cache::probe_suffix(|k| v.get(k).cloned())
    };
    let same: [&[(&str, &str)]; 7] = [
        &[("VICTORY_OUTPUT", "off")],
        &[("VICTORY_OUTPUT", "2560x1440")],
        &[("VICTORY_OUTPUT", "3840x2160")],
        &[("VICTORY_OUTPUT", "junk")],
        &[("VICTORY_TAA_WIDTH", "0")],
        &[("VICTORY_OUTPUT", "3440x1440"), ("VICTORY_TAA_WIDTH", "0"), ("VICTORY_PYRAMID_4X3", "0")],
        &[("VICTORY_PYRAMID_4X3", "0")],
    ];
    for p in same {
        assert_eq!(emit(p), emit(&[]), "{p:?}");
        assert_eq!(fast(p), fast(&[]), "{p:?}");
    }
    let wide = [("VICTORY_OUTPUT", "3440x1440")];
    assert_ne!(emit(&wide), emit(&[]));
    assert_ne!(fast(&wide), fast(&[]));
    assert_ne!(emit(&wide), emit(&[("VICTORY_OUTPUT", "2560x1080")]));
    assert_ne!(fast(&wide), fast(&[("VICTORY_OUTPUT", "2560x1080")]));
    // Each of the two rules of such a size has its own part of the key.
    assert_ne!(fast(&[("VICTORY_OUTPUT", "3440x1440"), ("VICTORY_TAA_WIDTH", "0")]), fast(&[]));
    assert_ne!(fast(&[("VICTORY_OUTPUT", "3440x1440"), ("VICTORY_PYRAMID_4X3", "0")]), fast(&wide));
    // The same aspect puts in the same width.
    assert_eq!(fast(&[("VICTORY_OUTPUT", "1720x720")]), fast(&wide));
}

#[test]
fn the_key_lists_have_no_duplicates() {
    for list in [crate::fast_cache::key_vars(), crate::emitter::key_vars()] {
        let set: BTreeSet<_> = list.iter().collect();
        assert_eq!(set.len(), list.len(), "a key list names a switch twice");
    }
}

/// The settings the BVH miss rule must tell apart, as an env map.
fn env(pairs: &[(&str, &str)]) -> std::collections::HashMap<String, String> {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
}

/// `key` agrees with `victory_shader::bvh_miss` on every way to state the node test's answer.
fn bvh_rule<K: PartialEq + std::fmt::Debug>(key: impl Fn(&[(&str, &str)]) -> K) {
    let plain = key(&[]);
    assert_eq!(key(&[("VICTORY_BVH_MISS", "1")]), plain, "=1 is the plain translation");
    let real = key(&[("VICTORY_BVH_MISS", "0")]);
    assert_ne!(real, plain, "=0 is the real node test");
    assert_eq!(key(&[("VICTORY_BVH_BUILDER", "1")]), real, "the builder means the real test");
    assert_eq!(key(&[("VICTORY_BINARY_SHADERS", "1")]), real);
    assert_eq!(key(&[("VICTORY_BVH_BUILDER", "1"), ("VICTORY_BVH_MISS", "1")]), plain);
    assert_eq!(key(&[("VICTORY_BVH_BUILDER", "1"), ("VICTORY_BVH_MISS", "0")]), real);
}

/// The node test is the miss unless the BVH builder is bound (`victory_shader::bvh_miss`): both
/// keys name that answer, so a run and `victory translate --warm` with the same env agree, a
/// `VICTORY_BVH_MISS=1` side shares the plain folder, and the builder alone means the real test.
#[test]
fn the_bvh_switches_key_the_node_tests_answer() {
    bvh_rule(|p| crate::emitter::key_of(&env(p), None));
    bvh_rule(|p| {
        let v = env(p);
        crate::fast_cache::probe_suffix(|k| v.get(k).cloned())
    });
    assert_eq!(crate::fast_cache::probe_suffix(|_| None), "", "a plain run keeps its folder");
}

/// `VICTORY_LICM_VARS` is `auto` unset (`licm_vars::mode`), so `auto`, `1` and `0` are three keys in both lists, and
/// the unset default is a key of its own (the translator hash and the folder of the plain run are unchanged by it).
#[test]
fn the_licm_vars_modes_key_three_translations() {
    let emitter = |p: &[(&str, &str)]| crate::emitter::key_of(&env(p), None);
    let folder = |p: &[(&str, &str)]| {
        let v = env(p);
        crate::fast_cache::probe_suffix(|k| v.get(k).cloned())
    };
    let modes = [("VICTORY_LICM_VARS", "auto")];
    let (one, zero) = ([("VICTORY_LICM_VARS", "1")], [("VICTORY_LICM_VARS", "0")]);
    assert_ne!(emitter(&modes), emitter(&one));
    assert_ne!(emitter(&modes), emitter(&zero));
    assert_ne!(emitter(&one), emitter(&zero));
    assert_ne!(emitter(&modes), emitter(&[]), "an explicit auto is a different key from the unset default");
    assert_ne!(folder(&modes), folder(&one));
    assert_ne!(folder(&modes), folder(&zero));
    assert_ne!(folder(&one), folder(&zero));
    assert_ne!(folder(&modes), "", "a set value never shares the plain folder");
}

/// `VICTORY_BVH_LOAD4=0` (the node test reads dword by dword) is another translation in both keys.
#[test]
fn the_node_load_form_is_keyed() {
    assert_ne!(crate::emitter::key_of(&env(&[("VICTORY_BVH_LOAD4", "0")]), None), crate::emitter::key_of(&env(&[]), None));
    let v = env(&[("VICTORY_BVH_LOAD4", "0")]);
    assert_ne!(crate::fast_cache::probe_suffix(|k| v.get(k).cloned()), crate::fast_cache::probe_suffix(|_| None));
}
