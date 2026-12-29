//! Unit tests and `opt14` top-10 pixel shader sweep for `VICTORY_PIXEL_PBR_V2`
//! (`emitter/pixel_pbr_v2*.rs`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::{enabled, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> Option<String> {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return Some(p);
    }
    if std::process::Command::new("spirv-val").arg("--version").output().is_ok() {
        return Some("spirv-val".into());
    }
    let cand = "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val";
    if std::path::Path::new(cand).exists() {
        return Some(cand.into());
    }
    None
}

fn assert_valid(bytes: &[u8], label: &str) {
    let Some(tool) = spirv_val_path() else {
        panic!("spirv-val not available for {label}");
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("pixel_pbr_v2_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(tool)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{label}: spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == Op::Function as u32 {
                in_fn = true;
            }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248)
        })
        .count()
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_nc(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    insts
        .iter()
        .filter(|i| {
            i.op == Op::Decorate as u32
                && i.len >= 3
                && w[i.at + 2] == Decoration::NoContraction as u32
        })
        .count()
}

fn simple_ps_builder() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.execution_mode(func.id, ExecutionMode::OriginUpperLeft, &[]);
    (b, func)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_PIXEL_PBR_V2");
    unsafe { std::env::remove_var("VICTORY_PIXEL_PBR_V2") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_PIXEL_PBR_V2", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_PIXEL_PBR_V2", on) };
        assert!(enabled(), "{on} should enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_PIXEL_PBR_V2", v) },
        None => unsafe { std::env::remove_var("VICTORY_PIXEL_PBR_V2") },
    }
}

#[test]
fn dom_edge_range_folds_redundant_reach_check_and_bypasses_dead_arm() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c1248 = b.constant_u32(1248);
    let c160 = b.constant_u32(160);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let _ct = b.constant_bool(true);
    let _cf = b.constant_bool(false);

    let reach = b.load(u32_ty, inp);
    let ge_1248 = b.uge(bool_ty, reach, c1248);
    let t1 = b.reserve_label();
    let f1 = b.reserve_label();
    let m1 = b.reserve_label();
    b.selection_merge(m1, 0);
    b.branch_conditional(ge_1248, t1, f1);

    let _t1 = b.label(t1.label);
    let ge_160 = b.uge(bool_ty, reach, c160);
    let t2 = b.reserve_label();
    let f2 = b.reserve_label();
    let m2 = b.reserve_label();
    b.selection_merge(m2, 0);
    b.branch_conditional(ge_160, t2, f2);

    let t2 = b.label(t2.label);
    let v_t = b.iadd(u32_ty, reach, c1);
    b.branch(m2);

    let f2 = b.label(f2.label);
    let v_f = b.iadd(u32_ty, reach, c2);
    b.branch(m2);

    let m2 = b.label(m2.label);
    let inner_res = b.phi(u32_ty, &[(v_t, t2), (v_f, f2)]);
    b.branch(m1);

    let f1 = b.label(f1.label);
    b.branch(m1);

    b.label(m1.label);
    let res = b.phi(u32_ty, &[(inner_res, m2), (c3, f1)]);
    b.store(out, res);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "dom before");
    let (after, st) = run(&before).expect("expected dom fold");
    assert_valid(&after, "dom after");
    assert!(st.dom_cmps_folded >= 1, "st={st:?}");
    assert!(st.dom_arms_bypassed >= 1, "st={st:?}");
    assert!(st.after_peak <= st.initial_peak);
    assert!(body_ops(&after) < body_ops(&before));
}

#[test]
fn cross_block_fn_var_forwarding_and_dse() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c7 = b.constant_u32(7);
    let slot = b.function_variable(main_fn.entry, u32_ty, StorageClass::Function, None);
    let x = b.load(u32_ty, inp);
    let sum = b.iadd(u32_ty, x, c7);
    b.store(slot, sum);
    let cond = b.iequal(bool_ty, x, c0);
    let t = b.reserve_label();
    let f = b.reserve_label();
    let m = b.reserve_label();
    b.selection_merge(m, 0);
    b.branch_conditional(cond, t, f);

    let t = b.label(t.label);
    let lt = b.load(u32_ty, slot);
    let rt = b.iadd(u32_ty, lt, c7);
    b.branch(m);

    let f = b.label(f.label);
    let lf = b.load(u32_ty, slot);
    b.branch(m);

    b.label(m.label);
    let p = b.phi(u32_ty, &[(rt, t), (lf, f)]);
    b.store(out, p);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "mem before");
    let (after, st) = run(&before).expect("expected mem fwd");
    assert_valid(&after, "mem after");
    assert_eq!(st.mem_loads_fwd, 2, "st={st:?}");
    assert!(st.mem_stores_dead >= 1, "st={st:?}");
    assert!(st.mem_vars_dropped >= 1, "st={st:?}");
    assert_eq!(count_op(&after, Op::Variable), 2);
}

#[test]
fn fragcoord_cvt_clamp_simplifies_and_prunes_dangling_nc() {
    let (mut b, main_fn) = simple_ps_builder();
    let f32_ty = b.float(32);
    let v4f = b.vector(f32_ty, 4);
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let fc = b.variable(v4f, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(fc, Decoration::BuiltIn, &[BuiltIn::FragCoord as u32]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[fc, out]);

    let c_zero = b.constant_f32(0.0);
    let c_lim = b.constant_f32(4_294_967_296.0);
    let c_one = b.constant_f32(1.0);
    let _ct = b.constant_bool(true);
    let _cf = b.constant_bool(false);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let v = b.load(v4f, fc);
    let fx = b.composite_extract(f32_ty, v, 0);
    let ge_lim = b.ford_greater_than_equal(bool_ty, fx, c_lim);
    let ge_0 = b.ford_greater_than_equal(bool_ty, fx, c_zero);
    let s1 = b.select(f32_ty, ge_0, fx, c_zero);
    let s2 = b.select(f32_ty, ge_lim, c_zero, s1);
    let u = b.convert_f_to_u(u32_ty, s2);
    // Add a NoContraction Fma(x, 1.0, 0.0) that must NOT be altered, and a dead decorated id.
    let nc_fma = b.ext_inst(f32_ty, glsl, 50, &[fx, c_one, c_zero]);
    b.decorate(nc_fma, Decoration::NoContraction, &[]);
    let dead_ge = b.ford_greater_than_equal(bool_ty, fx, c_zero);
    b.decorate(dead_ge, Decoration::NoContraction, &[]);
    let _ = b.select(f32_ty, dead_ge, fx, c_zero);
    // Keep `nc_fma` live via bitcast to u32 added to `u` so only `dead_ge`'s NoContraction is pruned.
    let nc_bits = b.bitcast(u32_ty, nc_fma);
    let out_val = b.iadd(u32_ty, u, nc_bits);
    b.store(out, out_val);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "fp before");
    assert_eq!(count_nc(&before), 2);
    let (after, st) = run(&before).expect("expected fp simplify");
    assert_valid(&after, "fp after");
    assert!(st.fp_cvt_simplified >= 2, "st={st:?}");
    assert_eq!(count_nc(&after), 1, "live nc_fma must keep NC and dead_ge NC must be pruned");
}

fn decode_cached_spv(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let zout = std::process::Command::new("zstd")
        .args(["-dc", &path])
        .output()
        .expect("zstd decode");
    assert!(zout.status.success(), "zstd failed on {hash}");
    let raw = zout.stdout;
    let magic = [0x03u8, 0x02, 0x23, 0x07];
    let start = raw.windows(4).position(|w| w == magic).expect("SPIR-V magic");
    let mut pos = start + 20;
    let mut last_end = pos;
    while pos + 4 <= raw.len() {
        let hdr = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        let cnt = (hdr >> 16) as usize;
        let op = hdr & 0xffff;
        if cnt == 0 || pos + cnt * 4 > raw.len() {
            break;
        }
        pos += cnt * 4;
        if op == Op::FunctionEnd as u32 {
            last_end = pos;
        }
    }
    Some(raw[start..last_end].to_vec())
}

fn run_cache_sweep(cache: &str, label: &str, targets: &[(&str, &str)]) -> usize {
    let mut improved = 0usize;
    for &(hash, name) in targets {
        let Some(spv) = decode_cached_spv(cache, hash) else {
            continue;
        };
        let ops_b = body_ops(&spv);
        let ld_b = count_op(&spv, Op::Load);
        let st_b = count_op(&spv, Op::Store);
        let br_b = count_op(&spv, Op::BranchConditional);
        let sel_b = count_op(&spv, Op::Select);
        let pk_b = super::super::pbr_slim::max_peak_dwords(&spv).expect("peak before");
        let t0 = Instant::now();
        let res = run(&spv);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        match res {
            None => {
                let diag = super::diagnose(&spv);
                eprintln!("{label} {hash} ({name}): UNCHANGED | ops={ops_b} ld={ld_b} st={st_b} br={br_b} sel={sel_b} pk={pk_b} | {ms:.1} ms | {diag}");
            }
            Some((after, st)) => {
                assert_valid(&after, hash);
                assert!(
                    st.after_peak <= st.initial_peak,
                    "{label} {hash}: peak grew {} -> {}",
                    st.initial_peak,
                    st.after_peak
                );
                let ops_a = body_ops(&after);
                let ld_a = count_op(&after, Op::Load);
                let st_a = count_op(&after, Op::Store);
                let br_a = count_op(&after, Op::BranchConditional);
                let sel_a = count_op(&after, Op::Select);
                if ops_a < ops_b {
                    improved += 1;
                }
                eprintln!(
                    "{label} {hash} ({name}): ops {ops_b}->{ops_a} ({:+.1}%) | ld {ld_b}->{ld_a} | st {st_b}->{st_a} | br {br_b}->{br_a} | sel {sel_b}->{sel_a} | pk {pk_b}->{} | {ms:.1} ms | {st:?}",
                    (ops_a as f64 - ops_b as f64) * 100.0 / ops_b as f64,
                    st.after_peak
                );
            }
        }
    }
    improved
}

#[test]
fn top10_opt14_pixel_shaders_validate_and_shrink() {
    const CACHE: &str =
        "/home/desu/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1";
    if !std::path::Path::new(CACHE).exists() {
        eprintln!("skipping real-shader test: opt14 cache dir missing");
        return;
    }
    let targets = [
        ("2b01576397e1cc14", "PS_CompositeNMBNoise"),
        ("000d0757f026318b", "TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        ("3e15e6530c6fa914", "PS_LinearDepthOpaque"),
        ("570d9e402cd6dd8b", "PS_GaussianPyramidSynthesisWithVignette"),
        ("91a94a8293772cfa", "PS_PropFoliageDeferredTo_GBuffer"),
        ("ed39f2d03ec43980", "TL_PS_NoDir_PBR_MATERIAL_SKIN"),
        ("a08d5dedcc10d0b7", "PS_DeferredPedTexturedNC"),
        ("12c679537951055b", "PS_DeferredTextured"),
        ("61876387383cc08a", "PS_TexturedDeferred"),
        ("4768db2bb62abfb1", "PS_DeferredPedTexturedNC_v2"),
    ];
    let improved = run_cache_sweep(CACHE, "OPT14", &targets);
    assert!(improved >= 5, "expected at least 5 of top 10 shaders to shrink, got {improved}");
}

#[test]
fn w10_fc77475f_pixel_shaders_validate_and_shrink() {
    const CACHE: &str =
        "/home/desu/.cache/victory/cache/spirv-fc77475f3038e8b5-w32-fc788-sf7f-il-pef5839e1921dcbf1";
    if !std::path::Path::new(CACHE).exists() {
        eprintln!("skipping W10 shader sweep: fc77475f cache dir missing");
        return;
    }
    let targets = [
        ("000d0757f026318b", "TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        ("2b01576397e1cc14", "PS_CompositeNMBNoise"),
        ("7989d90bd6d04b9c", "ps_light_proxy_conservative"),
        ("3e15e6530c6fa914", "PS_LinearDepthOpaque"),
        ("8669fa10559d8d01", "PS_Textured_Eight"),
        ("2388b9311b997d4f", "PS_DeferredPedTexturedNC"),
        ("70b2acafa6820847", "70b2acaf"),
        ("bb47f54a3e74477e", "bb47f54a"),
        ("5ff099d1eb896669", "5ff099d1"),
        ("ed39f2d03ec43980", "TL_PS_NoDir_PBR_MATERIAL_SKIN"),
    ];
    let improved = run_cache_sweep(CACHE, "W10", &targets);
    assert!(improved >= 5, "expected at least 5 of W10 shaders to shrink, got {improved}");
}

#[test]
fn fp_isnan_bitcast_and_and_subsumption_fold() {
    let (mut b, main_fn) = simple_ps_builder();
    let f32_ty = b.float(32);
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let cm1 = b.constant_u32(0xff);
    let cm2 = b.constant_u32(0x0f);
    let _ct = b.constant_bool(true);
    let _cf = b.constant_bool(false);

    let x = b.load(u32_ty, inp);
    let f = b.convert_u_to_f(f32_ty, x);
    let isnan_id = b.isnan(bool_ty, f);
    let s = b.select(u32_ty, isnan_id, c1, c2);
    let bf = b.bitcast(f32_ty, s);
    let bu = b.bitcast(u32_ty, bf);
    let a1 = b.bitwise_and(u32_ty, bu, cm1);
    let a2 = b.bitwise_and(u32_ty, a1, cm2);
    b.store(out, a2);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "isnan/bc/and before");
    let (after, st) = run(&before).expect("expected folds");
    assert_valid(&after, "isnan/bc/and after");
    assert_eq!(count_op(&after, Op::IsNan), 0);
    assert_eq!(count_op(&after, Op::Bitcast), 0);
    assert_eq!(count_op(&after, Op::BitwiseAnd), 1);
    assert!(st.fp_guards_folded >= 1 && st.fp_alg_folded >= 2, "st={st:?}");
}

#[test]
fn nested_and_one_arm_same_cond_fusion_works() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let x = b.load(u32_ty, inp);
    let cond = b.iequal(bool_ty, x, c0);

    // 1st diamond: 1-arm (true jumps straight to m1).
    let f1 = b.reserve_label();
    let m1 = b.reserve_label();
    b.selection_merge(m1, 0);
    b.branch_conditional(cond, m1, f1);

    let f1 = b.label(f1.label);
    let vf1 = b.iadd(u32_ty, x, c1);
    b.branch(m1);

    b.label(m1.label);
    let p1 = b.phi(u32_ty, &[(x, main_fn.entry), (vf1, f1)]);
    // 2nd diamond: same cond, 1-arm (true jumps straight to r1).
    let f2 = b.reserve_label();
    let r1 = b.reserve_label();
    b.selection_merge(r1, 0);
    b.branch_conditional(cond, r1, f2);

    let f2 = b.label(f2.label);
    let vf2 = b.iadd(u32_ty, p1, c2);
    b.branch(r1);

    b.label(r1.label);
    let p2 = b.phi(u32_ty, &[(p1, m1), (vf2, f2)]);
    b.store(out, p2);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "one-arm fuse before");
    let (after, st) = run(&before).expect("expected fusion");
    assert_valid(&after, "one-arm fuse after");
    assert_eq!(st.branches_fused, 1, "st={st:?}");
    assert_eq!(count_op(&after, Op::BranchConditional), 1);
}

#[test]
#[ignore = "reads shaders.rpf and fc77475f cache"]
fn pixel_pbr_v2_archdiff_parity() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    const CACHE: &str =
        "/home/desu/.cache/victory/cache/spirv-fc77475f3038e8b5-w32-fc788-sf7f-il-pef5839e1921dcbf1";
    let Some(data) = archive::open() else {
        eprintln!("skipping archdiff parity: shaders.rpf not found");
        return;
    };
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "ps") };
    let entries = archive::compute(&data, "", usize::MAX);
    let noop_set = |_: bool| {};
    let targets = [
        ("000d0757f026318b", "TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        ("2b01576397e1cc14", "PS_CompositeNMBNoise"),
        ("7989d90bd6d04b9c", "ps_light_proxy_conservative"),
        ("3e15e6530c6fa914", "PS_LinearDepthOpaque"),
        ("8669fa10559d8d01", "PS_Textured_Eight"),
        ("2388b9311b997d4f", "PS_DeferredPedTexturedNC"),
        ("70b2acafa6820847", "70b2acaf"),
        ("bb47f54a3e74477e", "bb47f54a"),
        ("5ff099d1eb896669", "5ff099d1"),
        ("ed39f2d03ec43980", "TL_PS_NoDir_PBR_MATERIAL_SKIN"),
    ];
    for (hash, name) in targets {
        let Some(before) = decode_cached_spv(CACHE, hash) else { continue };
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff ps {hash} ({name}): UNCHANGED");
            continue;
        };
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff ps {hash} ({name}): not in archive");
            continue;
        };
        let prog = archive::ps_as_cs(e.program.clone());
        for seed in 1u64..=3 {
            match wg_ab::compare_sides(&prog, seed, 32, &noop_set, [Some(&before), Some(&after)]) {
                WgVerdict::Match { .. } => eprintln!("archdiff ps {hash} ({name}) seed={seed}: MATCH"),
                WgVerdict::Skip(s) => eprintln!("archdiff ps {hash} ({name}) seed={seed}: SKIP ({s})"),
                WgVerdict::Mismatch(m) => panic!("archdiff ps {hash} ({name}) seed={seed}: MISMATCH {m:?}"),
            }
        }
    }
}
