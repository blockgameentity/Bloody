//! Unit tests for `VICTORY_RTGI_LOOP_SLIM` (`emitter/rtgi_loop_slim.rs`).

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
    let saved = std::env::var_os("VICTORY_RTGI_LOOP_SLIM");
    unsafe { std::env::remove_var("VICTORY_RTGI_LOOP_SLIM") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_RTGI_LOOP_SLIM", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_RTGI_LOOP_SLIM", on) };
        assert!(enabled(), "{on} should enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_RTGI_LOOP_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_RTGI_LOOP_SLIM") },
    }
}

#[test]
fn algebraic_folds_fabs_fneg_fma_and_bit_chains() {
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

    // FAbs(FNegate(x)) -> FAbs(x), FNegate(FNegate(x)) -> x
    let nx = b.fnegate(f32_ty, x);
    let nnx = b.fnegate(f32_ty, nx);
    let anx = b.ext_inst(f32_ty, glsl, 4, &[nx]); // FAbs
    let aanx = b.ext_inst(f32_ty, glsl, 4, &[anx]); // FAbs(FAbs)
    // Fma(-x, -y, x) -> Fma(x, y, x)
    let ny = b.fnegate(f32_ty, y);
    let fma_nn = b.ext_inst(f32_ty, glsl, 50, &[nx, ny, x]);
    // Fma(x, 1.0, y) -> FAdd(x, y)
    let one_f = b.constant_f32(1.0);
    let fma_1 = b.ext_inst(f32_ty, glsl, 50, &[x, one_f, y]);
    let fsum1 = b.fadd(f32_ty, nnx, aanx);
    let fsum2 = b.fadd(f32_ty, fma_nn, fma_1);
    let fsum = b.fadd(f32_ty, fsum1, fsum2);
    b.store(vf, fsum);

    // And(And(u, 0xff), 0x0f) -> And(u, 0x0f), IAdd(IAdd(u, 4), 8) -> IAdd(u, 12)
    let m1 = b.constant_u32(0xff);
    let m2 = b.constant_u32(0x0f);
    let a1 = b.bitwise_and(u32_ty, u, m1);
    let a2 = b.bitwise_and(u32_ty, a1, m2);
    let k4 = b.constant_u32(4);
    let k8 = b.constant_u32(8);
    let i1 = b.iadd(u32_ty, u, k4);
    let i2 = b.iadd(u32_ty, i1, k8);
    // Select(Not(c), Select(Not(c), a2, i2), u) -> Select(c, u, a2)
    let nc = b.logical_not(bool_ty, c);
    let s1 = b.select(u32_ty, nc, a2, i2);
    let s2 = b.select(u32_ty, nc, s1, u);
    b.store(vu, s2);

    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "alg before");
    let (after, st) = run_with_stats(&before).expect("expected algebraic folds");
    assert_valid(&after, "alg after");
    assert!(st.alg_folds >= 5, "stats={st:?}");
    assert!(count_ext(&after, 4) <= count_ext(&before, 4));
    assert!(count_op(&after, Op::FNegate) < count_op(&before, Op::FNegate));
    assert!(count_op(&after, Op::FAdd) > count_op(&before, Op::FAdd));
    assert!(count_op(&after, Op::BitwiseAnd) < count_op(&before, Op::BitwiseAnd));
    assert!(count_op(&after, Op::IAdd) < count_op(&before, Op::IAdd));
    assert!(count_op(&after, Op::Select) < count_op(&before, Op::Select));
}

#[test]
fn unpack_half_high_half_folds_to_extract_1() {
    let (mut b, func) = simple_cs_builder();
    let glsl = b.ext_inst_import("GLSL.std.450");
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let v2f = b.vector(f32_ty, 2);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let packed = b.load(u32_ty, vu);
    let s16 = b.constant_u32(16);
    let hi = b.shift_right_logical(u32_ty, packed, s16);
    let u2 = b.ext_inst(v2f, glsl, 62, &[hi]); // UnpackHalf2x16
    let h = b.composite_extract(f32_ty, u2, 0);
    b.store(vf, h);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "unpack before");
    let (after, st) = run_with_stats(&before).expect("expected high-half unpack fold");
    assert_valid(&after, "unpack after");
    assert!(st.alg_folds >= 1);
    assert_eq!(count_op(&after, Op::ShiftRightLogical), 0);
}

#[test]
fn loop_licm_hoists_invariant_pure_ops_into_preheader() {
    let (mut b, func) = simple_cs_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let i_var = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let acc_var = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let base = b.load(u32_ty, vu);
    let k7 = b.constant_u32(7);
    let k1 = b.constant_u32(1);
    let k0 = b.constant_u32(0);
    let k10 = b.constant_u32(10);
    b.store(i_var, k0);
    b.store(acc_var, k0);
    let header = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(header);

    b.label(header.label);
    let i_cur = b.load(u32_ty, i_var);
    let cond = b.ult(bool_ty, i_cur, k10);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(cond, body, merge);

    b.label(body.label);
    // Loop-invariant pure chain: (base + 7) * 7
    let inv1 = b.iadd(u32_ty, base, k7);
    let inv2 = b.imul(u32_ty, inv1, k7);
    let acc_cur = b.load(u32_ty, acc_var);
    let acc_next = b.iadd(u32_ty, acc_cur, inv2);
    b.store(acc_var, acc_next);
    b.branch(cont);

    b.label(cont.label);
    let i_next = b.iadd(u32_ty, i_cur, k1);
    b.store(i_var, i_next);
    b.branch(header);

    b.label(merge.label);
    let acc_final = b.load(u32_ty, acc_var);
    b.store(vu, acc_final);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "licm before");
    let (after, st) = run_with_stats(&before).expect("expected licm hoist");
    assert_valid(&after, "licm after");
    assert!(st.licm_hoisted >= 2, "stats={st:?}");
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
    // Global store invalidates subsequent load of p1.
    b.store_aligned(p1, s1, 4);
    let d = b.load_aligned(u32_ty, p1, 4);
    let s2 = b.iadd(u32_ty, s1, d);
    b.store(vu, s2);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "psb before");
    let (after, st) = run_with_stats(&before).expect("expected psb load + ptr cse");
    assert_valid(&after, "psb after");
    assert_eq!(st.psb_load_cse, 1, "only load before store should CSE: {st:?}");
    // One load of v64, one load of p1 before store, one load of p1 after store = 3.
    assert_eq!(count_op(&after, Op::Load), 3);
    assert_eq!(count_op(&after, Op::ConvertUToPtr), 1);
}

#[test]
fn uniform_phi_and_select_fold() {
    let (mut b, func) = simple_cs_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let vb = b.variable(bool_ty, StorageClass::Private, None);
    let x = b.load(u32_ty, vu);
    let c = b.load(bool_ty, vb);
    let t = b.reserve_label();
    let f = b.reserve_label();
    let m = b.reserve_label();
    b.selection_merge(m, 0);
    b.branch_conditional(c, t, f);
    b.label(t.label);
    b.branch(m);
    b.label(f.label);
    b.branch(m);
    b.label(m.label);
    let p = b.phi(u32_ty, &[(x, t), (x, f)]);
    let s = b.select(u32_ty, c, p, p);
    b.store(vu, s);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "phi before");
    let (after, st) = run_with_stats(&before).expect("expected phi/select fold");
    assert_valid(&after, "phi after");
    assert!(st.alg_folds >= 2, "stats={st:?}");
    assert_eq!(count_op(&after, Op::Phi), 0);
    assert_eq!(count_op(&after, Op::Select), 0);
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

    let before = b.module.finish();
    assert_valid(&before, "nc_gvn before");
    let (after, st) = run_with_stats(&before).expect("expected duplicate FMul CSE");
    assert_valid(&after, "nc_gvn after");
    assert!(st.gvn_elim >= 1, "expected gvn_elim: {st:?}");
    assert_eq!(count_op(&after, Op::FMul), 1);
    assert_eq!(count_op(&after, Op::Decorate), 1, "dangling OpDecorate must be pruned");
}
