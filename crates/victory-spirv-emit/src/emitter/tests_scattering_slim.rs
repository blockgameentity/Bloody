//! Unit tests for `VICTORY_SCATTERING_SLIM` (`emitter/scattering_slim.rs`).

use super::*;
use crate::emitter::guard_spv::to_words;
use crate::validate::{Validity, validate};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_w, insts) = to_words(bytes).expect("valid spirv");
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_ext(bytes: &[u8], ext_op: u32) -> usize {
    let (w, insts) = to_words(bytes).expect("valid spirv");
    insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.len >= 5 && w[i.at + 4] == ext_op)
        .count()
}

fn assert_valid(bytes: &[u8], label: &str) {
    match validate(bytes) {
        Validity::Valid | Validity::Unavailable => {}
        Validity::Invalid(why) => panic!("{label}: spirv-val failed:\n{why}"),
    }
}

fn simple_cs_builder() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    (b, func)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_SCATTERING_SLIM");
    unsafe { std::env::remove_var("VICTORY_SCATTERING_SLIM") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_SCATTERING_SLIM", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_SCATTERING_SLIM", on) };
        assert!(enabled(), "{on} should enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_SCATTERING_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_SCATTERING_SLIM") },
    }
}

#[test]
fn apply_ignores_non_compute_stages() {
    let saved = std::env::var_os("VICTORY_SCATTERING_SLIM");
    unsafe { std::env::set_var("VICTORY_SCATTERING_SLIM", "1") };
    let mut dummy = vec![1u8, 2, 3, 4];
    apply(Stage::Pixel, &mut dummy);
    assert_eq!(dummy, vec![1, 2, 3, 4]);
    apply(Stage::Vertex, &mut dummy);
    assert_eq!(dummy, vec![1, 2, 3, 4]);
    apply(Stage::Mesh, &mut dummy);
    assert_eq!(dummy, vec![1, 2, 3, 4]);
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_SCATTERING_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_SCATTERING_SLIM") },
    }
}

#[test]
fn alg_folds_fabs_fneg_fma_select_and_bitcast() {
    let (mut b, func) = simple_cs_builder();
    let glsl = b.ext_inst_import("GLSL.std.450");
    let f32_ty = b.float(32);
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let vb = b.variable(bool_ty, StorageClass::Private, None);
    let x = b.load(f32_ty, vf);
    let y = b.load(f32_ty, vf);
    let u = b.load(u32_ty, vu);
    let c = b.load(bool_ty, vb);
    let zero_u = b.constant_u32(0);

    // FNegate(FNegate(x)) -> x, FAbs(FNegate(x)) -> FAbs(x), Fma(-x, -y, x) -> Fma(x, y, x)
    let nx = b.fnegate(f32_ty, x);
    let ny = b.fnegate(f32_ty, y);
    let nnx = b.fnegate(f32_ty, nx);
    let abs_nx = b.ext_inst(f32_ty, glsl, ir::GLSL_FABS, &[nx]);
    let fma_neg = b.ext_inst(f32_ty, glsl, ir::GLSL_FMA, &[nx, ny, x]);
    // Bitcast roundtrip + Select(LogicalNot(c), x, y) + IAdd(u, 0)
    let bc1 = b.bitcast(u32_ty, nnx);
    let bc2 = b.bitcast(f32_ty, bc1);
    let not_c = b.logical_not(bool_ty, c);
    let sel = b.select(f32_ty, not_c, bc2, abs_nx);
    let u_add0 = b.iadd(u32_ty, u, zero_u);
    let sum = b.fadd(f32_ty, sel, fma_neg);
    b.store(vf, sum);
    b.store(vu, u_add0);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "alg_in");
    let (out, st) = run_with_stats(&input).expect("should optimize");
    assert_valid(&out, "alg_out");
    assert!(st.alg_folds >= 4, "expected >=4 alg folds, got {st:?}");
    assert_eq!(count_op(&out, Op::FNegate), 0, "FNegate should fold away");
    assert_eq!(count_op(&out, Op::Bitcast), 0, "Bitcast roundtrip should fold away");
    assert_eq!(count_op(&out, Op::LogicalNot), 0, "LogicalNot in Select should fold away");
    assert_eq!(count_op(&out, Op::IAdd), 0, "IAdd(u, 0) should fold away");
    assert_eq!(count_ext(&out, ir::GLSL_FMA), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn function_local_forwarding_and_dead_store_elim() {
    let (mut b, func) = simple_cs_builder();
    let f32_ty = b.float(32);
    let vf_out = b.variable(f32_ty, StorageClass::Private, None);
    let local_live = b.function_variable(func.entry, f32_ty, StorageClass::Function, None);
    let local_dead = b.function_variable(func.entry, f32_ty, StorageClass::Function, None);
    let x = b.load(f32_ty, vf_out);
    let two = b.constant_f32(2.0);
    let y = b.fadd(f32_ty, x, two);
    b.store(local_dead, x); // never loaded -> eliminated
    b.store(local_live, x); // overwritten -> eliminated
    b.store(local_live, y);
    let loaded = b.load(f32_ty, local_live); // forwarded to y
    b.store(vf_out, loaded);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "fn_mem_in");
    let (out, st) = run_with_stats(&input).expect("should optimize fn locals");
    assert_valid(&out, "fn_mem_out");
    assert!(st.fn_mem_elim >= 3, "expected >=3 fn mem elims, got {st:?}");
    assert!(count_op(&out, Op::Store) <= 2, "expected <=2 stores left, got {}", count_op(&out, Op::Store));
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn gvn_dedups_pure_and_respects_no_contraction() {
    let (mut b, func) = simple_cs_builder();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let a = b.load(u32_ty, vu);
    let c5 = b.constant_u32(5);
    let s1 = b.iadd(u32_ty, a, c5);
    let s2 = b.iadd(u32_ty, c5, a); // commutative duplicate
    let s = b.iadd(u32_ty, s1, s2);
    b.store(vu, s);

    // Non-NoContraction fadd must NOT replace a later NoContraction fadd.
    let x = b.load(f32_ty, vf);
    let y = b.load(f32_ty, vf);
    let f1 = b.fadd(f32_ty, x, y); // we strip f1's NoContraction from `input` below
    let f2 = b.fadd(f32_ty, x, y); // keeps NoContraction
    let f3 = b.fadd(f32_ty, f1, f2);
    b.store(vf, f3);
    b.return_void();
    b.end_function(func);

    let raw = b.module.finish();
    let (w, insts) = to_words(&raw).unwrap();
    let mut kept = w[..5].to_vec();
    for i in &insts {
        if i.op == Op::Decorate as u32
            && i.len == 3
            && w[i.at + 1] == f1.0
            && w[i.at + 2] == victory_spirv::enums::Decoration::NoContraction as u32
        {
            continue;
        }
        kept.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    let input = crate::emitter::guard_spv::to_bytes(&kept);
    assert_valid(&input, "gvn_in");
    let (out, st) = run_with_stats(&input).expect("should optimize gvn");
    assert_valid(&out, "gvn_out");
    assert!(st.gvn_elim >= 1, "expected commutative IAdd GVN, got {st:?}");
    assert_eq!(count_op(&out, Op::IAdd), 2, "duplicate commutative IAdd eliminated");
    assert_eq!(count_op(&out, Op::FAdd), 3, "NoContraction FAdd must NOT be replaced by non-NC FAdd");
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn psb_load_cse_respects_intervening_stores() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let psb_ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, u32_ty);
    let v64 = b.variable(u64_ty, StorageClass::Private, None);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[v64, vu]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let addr = b.load(u64_ty, v64);
    let p1 = b.convert_u_to_ptr(psb_ptr_ty, addr);
    let p2 = b.convert_u_to_ptr(psb_ptr_ty, addr);
    let a = b.load_aligned(u32_ty, p1, 4);
    let c = b.load_aligned(u32_ty, p2, 4);
    let s1 = b.iadd(u32_ty, a, c);
    b.store_aligned(p1, s1, 4);
    let d = b.load_aligned(u32_ty, p1, 4);
    let s2 = b.iadd(u32_ty, s1, d);
    b.store(vu, s2);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "psb_in");
    let (out, st) = run_with_stats(&input).expect("expected psb load + ptr cse");
    assert_valid(&out, "psb_out");
    assert_eq!(st.psb_load_cse, 1, "only load before store should CSE: {st:?}");
    assert_eq!(count_op(&out, Op::Load), 3);
    assert_eq!(count_op(&out, Op::ConvertUToPtr), 1);
}

#[test]
fn licm_hoists_invariant_bit_ops_out_of_loop() {
    let (mut b, func) = simple_cs_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let i_var = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let acc_var = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let base = b.load(u32_ty, vu);
    let mask = b.constant_u32(0xf);
    let k1 = b.constant_u32(1);
    let k0 = b.constant_u32(0);
    let k10 = b.constant_u32(10);
    b.store(i_var, k0);
    b.store(acc_var, k0);
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(hdr);

    b.label(hdr.label);
    let i_cur = b.load(u32_ty, i_var);
    let cond = b.ult(bool_ty, i_cur, k10);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(cond, body, merge);

    b.label(body.label);
    let inv1 = b.bitwise_and(u32_ty, base, mask);
    let inv2 = b.shift_right_logical(u32_ty, inv1, k1);
    let acc_cur = b.load(u32_ty, acc_var);
    let acc_next = b.iadd(u32_ty, acc_cur, inv2);
    b.store(acc_var, acc_next);
    b.branch(cont);

    b.label(cont.label);
    let i_next = b.iadd(u32_ty, i_cur, k1);
    b.store(i_var, i_next);
    b.branch(hdr);

    b.label(merge.label);
    let acc_final = b.load(u32_ty, acc_var);
    b.store(vu, acc_final);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "licm_in");
    let (out, st) = run_with_stats(&input).expect("should hoist loop invariants");
    assert_valid(&out, "licm_out");
    assert!(st.licm_hoisted >= 2, "expected >=2 hoisted ops, got {st:?}");
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn consecutive_same_condition_diamonds_fuse() {
    let (mut b, func) = simple_cs_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let vb = b.variable(bool_ty, StorageClass::Private, None);
    let x = b.load(u32_ty, vu);
    let c = b.load(bool_ty, vb);
    let k1 = b.constant_u32(1);
    let k2 = b.constant_u32(2);
    let k3 = b.constant_u32(3);
    let k4 = b.constant_u32(4);

    let t1 = b.reserve_label();
    let e1 = b.reserve_label();
    let m1 = b.reserve_label();
    let t2 = b.reserve_label();
    let e2 = b.reserve_label();
    let m2 = b.reserve_label();

    b.selection_merge(m1, 0);
    b.branch_conditional(c, t1, e1);
    b.label(t1.label);
    let a1 = b.iadd(u32_ty, x, k1);
    b.branch(m1);
    b.label(e1.label);
    let b1 = b.iadd(u32_ty, x, k2);
    b.branch(m1);
    b.label(m1.label);
    let p1 = b.phi(u32_ty, &[(a1, t1), (b1, e1)]);
    b.selection_merge(m2, 0);
    b.branch_conditional(c, t2, e2);
    b.label(t2.label);
    let a2 = b.iadd(u32_ty, p1, k3);
    b.branch(m2);
    b.label(e2.label);
    let b2 = b.iadd(u32_ty, p1, k4);
    b.branch(m2);
    b.label(m2.label);
    let p2 = b.phi(u32_ty, &[(a2, t2), (b2, e2)]);
    b.store(vu, p2);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "fuse_in");
    let (out, st) = run_with_stats(&input).expect("expected diamond fusion");
    assert_valid(&out, "fuse_out");
    assert_eq!(st.diamonds_fused, 1, "expected 1 fused diamond: {st:?}");
    assert_eq!(count_op(&out, Op::BranchConditional), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn gvn_strips_dangling_no_contraction_decorate() {
    use victory_spirv::enums::Decoration;
    let (mut b, func) = simple_cs_builder();
    let f32_ty = b.float(32);
    let v_in = b.variable(f32_ty, StorageClass::Private, None);
    let v_out1 = b.variable(f32_ty, StorageClass::Private, None);
    let v_out2 = b.variable(f32_ty, StorageClass::Private, None);
    let c = b.constant_f32(0.618_034);
    let x = b.load(f32_ty, v_in);
    let m1 = b.module.id();
    let m2 = b.module.id();
    b.module.op(Op::FMul, Some(f32_ty), Some(m1), &[x.0, c.0]);
    b.module.op(Op::FMul, Some(f32_ty), Some(m2), &[x.0, c.0]);
    b.decorate(m1, Decoration::NoContraction, &[]);
    b.decorate(m2, Decoration::NoContraction, &[]);
    b.store(v_out1, m1);
    b.store(v_out2, m2);
    b.return_void();
    b.end_function(func);

    let input = b.module.finish();
    assert_valid(&input, "nc_gvn_in");
    let (out, st) = run_with_stats(&input).expect("expected duplicate FMul CSE");
    assert_valid(&out, "nc_gvn_out");
    assert!(st.gvn_elim >= 1, "expected gvn_elim: {st:?}");
    assert_eq!(count_op(&out, Op::FMul), 1);
    assert_eq!(count_op(&out, Op::Decorate), 1, "dangling OpDecorate must be pruned");
}

/// Measures `scattering_slim` across the cached `scattering_transmittance_system` SPIR-V
/// cluster when run explicitly with `-- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_cached_scattering_cluster() {
    let dir = "/home/desu/.cache/victory/cache/spirv-9245f62e0557bdcd-w32-fc788-sf7f-il-p98579a23ef8b7ace";
    let targets = [
        ("30c0886eacc6b1a1", "CS_Gather_Classified_2"),
        ("e93df6716fe499af", "CS_GatherRaymarchedLocalLightsClassified16"),
        ("4de1ae2668d2d882", "CS_ApplyCombinedDeferred"),
        ("8e2d50089bcc03b5", "CS_ReconstructRaymarchClassifiedNoAlpha"),
        ("3036945a8f6aeccb", "CS_SkyRadianceCache_Camera_Gather"),
        ("390928c0ae771245", "CS_Gather_Classified_18"),
        ("994d219facaf0ec0", "CS_IndirectApplyDiffusionInScattering_HeatHaze"),
        ("276aff95acea8f4e", "CS_GeneratePrecisionVolume"),
        ("70882439c6d13439", "CS_GenerateDiffusionMask"),
    ];
    for (hash, name) in targets {
        let path = format!("{dir}/{}/{hash}.zst", &hash[..2]);
        let output = std::process::Command::new("zstd")
            .args(["-dc", &path])
            .output()
            .expect("zstd decompress");
        assert!(output.status.success(), "zstd failed for {hash}");
        let mut input = output.stdout;
        // Cached `.zst` files carry a 48-byte metadata trailer after the final OpFunctionEnd.
        if to_words(&input).is_none() && input.len() > 48 {
            input.truncate(input.len() - 48);
        }
        let in_insts = to_words(&input).expect("valid cached spirv").1.len();
        let in_peak = crate::emitter::pbr_slim::max_peak_dwords(&input).unwrap_or(0);
        match run_with_stats(&input) {
            Some((out, st)) => {
                let out_insts = to_words(&out).unwrap().1.len();
                let delta = in_insts as isize - out_insts as isize;
                let pct = 100.0 * delta as f64 / in_insts.max(1) as f64;
                assert!(
                    st.after_peak <= st.initial_peak,
                    "{hash}: peak grew {} -> {}",
                    st.initial_peak,
                    st.after_peak
                );
                assert_valid(&out, hash);
                println!(
                    "{hash} ({name}): insts {in_insts} -> {out_insts} (-{delta}, {pct:.2}%) peak {in_peak} -> {} | {st:?}",
                    st.after_peak
                );
            }
            None => {
                println!("{hash} ({name}): unchanged (insts={in_insts}, peak={in_peak})");
            }
        }
    }
}
