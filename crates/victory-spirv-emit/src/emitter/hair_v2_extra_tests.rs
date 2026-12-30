//! Unit tests for Wave 13 `hair_v2` extensions: `math_extra`, `desc`, and `hoist`.
//! Uses `"spirv-val"` from PATH and skips validation on `ErrorKind::NotFound`.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::run;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn validate_if_present(bytes: &[u8]) {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("hair_v2_w13_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let res = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("spirv-val error: {e}"),
    }
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_ext(bytes: &[u8], ext_op: u32) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.len >= 5 && w[i.at + 4] == ext_op)
        .count()
}

fn simple_cs() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    (b, func)
}

fn ssbo_slot(b: &mut Builder, ty: victory_spirv::Id, binding: u32) -> victory_spirv::Id {
    let arr_ty = b.array(ty, binding + 1);
    b.decorate(arr_ty, Decoration::ArrayStride, &[4]);
    let st_ty = b.struct_of(&[arr_ty]);
    b.decorate(st_ty, Decoration::Block, &[]);
    b.member_decorate(st_ty, 0, Decoration::Offset, &[0]);
    let var = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[binding]);
    let ptr_el = b.pointer(StorageClass::StorageBuffer, ty);
    let zero = b.constant_u32(0);
    b.access_chain(ptr_el, var, &[zero, zero])
}

#[test]
fn unpack_half_hi_reuses_low_unpack_y() {
    let (mut b, func) = simple_cs();
    let ext = b.ext_inst_import("GLSL.std.450");
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let v2f_ty = b.vector(f32_ty, 2);
    let c16 = b.constant_u32(16);
    let inp = ssbo_slot(&mut b, u32_ty, 0);
    let out = ssbo_slot(&mut b, f32_ty, 1);
    let v_in = b.load(u32_ty, inp);
    let lo_v = b.module.id();
    b.module.op(Op::ExtInst, Some(v2f_ty), Some(lo_v), &[ext.0, 62, v_in.0]);
    let lo_x = b.module.id();
    b.module.op(Op::CompositeExtract, Some(f32_ty), Some(lo_x), &[lo_v.0, 0]);
    let lo_y = b.module.id();
    b.module.op(Op::CompositeExtract, Some(f32_ty), Some(lo_y), &[lo_v.0, 1]);
    let shr = b.module.id();
    b.module.op(Op::ShiftRightLogical, Some(u32_ty), Some(shr), &[v_in.0, c16.0]);
    let hi_v = b.module.id();
    b.module.op(Op::ExtInst, Some(v2f_ty), Some(hi_v), &[ext.0, 62, shr.0]);
    let hi_x = b.module.id();
    b.module.op(Op::CompositeExtract, Some(f32_ty), Some(hi_x), &[hi_v.0, 0]);
    let sum0 = b.module.id();
    b.module.op(Op::FAdd, Some(f32_ty), Some(sum0), &[lo_x.0, hi_x.0]);
    let sum = b.module.id();
    b.module.op(Op::FAdd, Some(f32_ty), Some(sum), &[sum0.0, lo_y.0]);
    b.store(out, sum);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate_if_present(&before);
    let (after, st) = run(&before).expect("expected unpack_half_hi optimization");
    validate_if_present(&after);
    assert_eq!(st.math_extra.unpack_half_hi, 1);
    assert_eq!(count_ext(&after, 62), 1);
}

#[test]
fn select_int_parity_folds_to_not_and_flips_branch() {
    let (mut b, func) = simple_cs();
    let bool_ty = b.bool();
    let i32_ty = b.int(32, true);
    let c0 = b.constant_i32(0);
    let c1 = b.constant_i32(1);
    let cn1 = b.constant_i32(-1);
    let cn2 = b.constant_i32(-2);
    let inp = ssbo_slot(&mut b, i32_ty, 0);
    let out = ssbo_slot(&mut b, i32_ty, 1);
    let x = b.load(i32_ty, inp);
    let c = b.module.id();
    b.module.op(Op::IEqual, Some(bool_ty), Some(c), &[x.0, c0.0]);
    let sel = b.select(i32_ty, c, cn2, cn1);
    let and = b.module.id();
    b.module.op(Op::BitwiseAnd, Some(i32_ty), Some(and), &[c1.0, sel.0]);
    let ne = b.module.id();
    b.module.op(Op::INotEqual, Some(bool_ty), Some(ne), &[and.0, c0.0]);
    let l_t = b.reserve_label();
    let l_m = b.reserve_label();
    b.selection_merge(l_m, 0);
    b.branch_conditional(ne, l_t, l_m);
    b.label(l_t.label);
    b.store(out, c1);
    b.branch(l_m);
    b.label(l_m.label);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate_if_present(&before);
    let (after, st) = run(&before).expect("expected select_int_bool/br_not_flip optimization");
    validate_if_present(&after);
    assert!(st.math_extra.sel_int_bool >= 1 || st.math_extra.br_not_flip >= 1);
    assert_eq!(count_op(&after, Op::Select), 0);
}

#[test]
fn fma_neg_zero_finite_nonneg_collapses() {
    let (mut b, func) = simple_cs();
    let ext = b.ext_inst_import("GLSL.std.450");
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let neg_zero = b.constant_f32(f32::from_bits(0x8000_0000));
    let c_one = b.constant_f32(1.0);
    let c_eps = b.constant_f32(0.002_777_777_8);
    let inp_u = ssbo_slot(&mut b, u32_ty, 0);
    let inp_x = ssbo_slot(&mut b, f32_ty, 1);
    let out = ssbo_slot(&mut b, f32_ty, 2);
    let u0 = b.load(u32_ty, inp_u);
    let x = b.load(f32_ty, inp_x);
    let uf = b.module.id();
    b.module.op(Op::ConvertUToF, Some(f32_ty), Some(uf), &[u0.0]);
    let denom = b.module.id();
    b.module.op(Op::ExtInst, Some(f32_ty), Some(denom), &[ext.0, 80, c_eps.0, uf.0]);
    let inv = b.module.id();
    b.module.op(Op::FDiv, Some(f32_ty), Some(inv), &[c_one.0, denom.0]);
    let fma = b.module.id();
    b.module.op(Op::ExtInst, Some(f32_ty), Some(fma), &[ext.0, 50, neg_zero.0, inv.0, x.0]);
    b.store(out, fma);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate_if_present(&before);
    let (after, st) = run(&before).expect("expected fma_neg_zero optimization");
    validate_if_present(&after);
    assert_eq!(st.math_extra.fma_neg_zero, 1);
    assert_eq!(count_ext(&after, 50), 0);
}

#[test]
fn range_implication_and_hoist_work() {
    let (mut b, func) = simple_cs();
    let bool_ty = b.bool();
    let i32_ty = b.int(32, true);
    let c1084 = b.constant_i32(1084);
    let c700 = b.constant_i32(700);
    let inp = ssbo_slot(&mut b, i32_ty, 0);
    let out = ssbo_slot(&mut b, i32_ty, 1);
    let x = b.load(i32_ty, inp);
    let ge_hi = b.module.id();
    b.module.op(Op::SGreaterThanEqual, Some(bool_ty), Some(ge_hi), &[x.0, c1084.0]);
    let ge_lo = b.module.id();
    b.module.op(Op::SGreaterThanEqual, Some(bool_ty), Some(ge_lo), &[x.0, c700.0]);
    let both = b.module.id();
    b.module.op(Op::LogicalAnd, Some(bool_ty), Some(both), &[ge_hi.0, ge_lo.0]);
    let l_t = b.reserve_label();
    let l_e = b.reserve_label();
    let l_m = b.reserve_label();
    b.selection_merge(l_m, 0);
    b.branch_conditional(both, l_t, l_e);

    b.label(l_t.label);
    let t1 = b.module.id();
    b.module.op(Op::IAdd, Some(i32_ty), Some(t1), &[x.0, c1084.0]);
    b.branch(l_m);

    b.label(l_e.label);
    let e1 = b.module.id();
    b.module.op(Op::IAdd, Some(i32_ty), Some(e1), &[x.0, c1084.0]);
    b.branch(l_m);

    b.label(l_m.label);
    let phi = b.module.id();
    b.module.op(Op::Phi, Some(i32_ty), Some(phi), &[t1.0, l_t.label.0, e1.0, l_e.label.0]);
    b.store(out, phi);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate_if_present(&before);
    let (after, st) = run(&before).expect("expected range_impl + hoist optimization");
    validate_if_present(&after);
    assert!(st.desc.range_impl >= 1);
    assert_eq!(count_op(&after, Op::LogicalAnd), 0);
    // Test `hoist::run` directly on a symmetric diamond.
    let mut m = super::ir::ModuleIr::parse(&after).unwrap();
    let hoisted = super::hoist::run(&mut m, usize::MAX);
    let after2 = m.rebuild();
    validate_if_present(&after2);
    assert!(hoisted >= 1 || st.hoist >= 1);
}
