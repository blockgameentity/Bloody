//! Unit, differential CPU-oracle, and SPIR-V regression tests for [`super`].

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;
use victory_spirv::{Id, Module, function_control};

use super::super::compute_opt_ssa;
use super::super::tests::validate;
use super::bits::BitInfo;
use super::{ConstPool, Facts, Fold, fold_inst, mask, sign_ext};

fn assert_valid_spv(spirv: &[u8], tag: &str) {
    assert!(parse(spirv).is_some(), "{tag}: output did not parse");
    if let Some(err) = validate(spirv) {
        panic!("{tag}: spirv-val failed: {err}");
    }
}

fn count_op(spirv: &[u8], op: Op) -> usize {
    parse(spirv)
        .expect("parses")
        .iter()
        .filter(|i| i.op == op as u32)
        .count()
}

fn c_u32(m: &mut Module, ty: Id, v: u32) -> Id {
    let id = m.id();
    m.op(Op::Constant, Some(ty), Some(id), &[v]);
    id
}

fn c_u64(m: &mut Module, ty: Id, v: u64) -> Id {
    let id = m.id();
    m.op(
        Op::Constant,
        Some(ty),
        Some(id),
        &[v as u32, (v >> 32) as u32],
    );
    id
}

fn op1(m: &mut Module, op: Op, ty: Id, a: Id) -> Id {
    let id = m.id();
    m.op(op, Some(ty), Some(id), &[a.0]);
    id
}

fn op2(m: &mut Module, op: Op, ty: Id, a: Id, b: Id) -> Id {
    let id = m.id();
    m.op(op, Some(ty), Some(id), &[a.0, b.0]);
    id
}

fn wg_var(m: &mut Module, ty: Id) -> Id {
    let (pty, v) = (m.id(), m.id());
    m.op(
        Op::TypePointer,
        None,
        Some(pty),
        &[StorageClass::Workgroup as u32, ty.0],
    );
    m.op(
        Op::Variable,
        Some(pty),
        Some(v),
        &[StorageClass::Workgroup as u32],
    );
    v
}

struct ShaderSetup {
    m: Module,
    void: Id,
    bool_ty: Id,
    u32_ty: Id,
    i32_ty: Id,
    u64_ty: Id,
    u8_ty: Id,
    fn_ty: Id,
    main: Id,
}

fn new_shader(extra_caps: &[Capability]) -> ShaderSetup {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    for &c in &[Capability::Int64, Capability::Int8] {
        if !extra_caps.contains(&c) {
            m.op(Op::Capability, None, None, &[c as u32]);
        }
    }
    for &c in extra_caps {
        m.op(Op::Capability, None, None, &[c as u32]);
    }
    m.op(
        Op::MemoryModel,
        None,
        None,
        &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32],
    );
    let main = m.id();
    m.op_string(
        Op::EntryPoint,
        &[ExecutionModel::GlCompute as u32, main.0],
        "main",
    );
    m.op(
        Op::ExecutionMode,
        None,
        None,
        &[main.0, ExecutionMode::LocalSize as u32, 64, 1, 1],
    );
    let (void, bool_ty, u32_ty, i32_ty, u64_ty, u8_ty, fn_ty) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(bool_ty), &[]);
    m.op(Op::TypeInt, None, Some(u32_ty), &[32, 0]);
    m.op(Op::TypeInt, None, Some(i32_ty), &[32, 1]);
    m.op(Op::TypeInt, None, Some(u64_ty), &[64, 0]);
    m.op(Op::TypeInt, None, Some(u8_ty), &[8, 0]);
    m.op(Op::TypeFunction, None, Some(fn_ty), &[void.0]);
    ShaderSetup {
        m,
        void,
        bool_ty,
        u32_ty,
        i32_ty,
        u64_ty,
        u8_ty,
        fn_ty,
        main,
    }
}

fn begin_fn(s: &mut ShaderSetup) {
    s.m.op(
        Op::Function,
        Some(s.void),
        Some(s.main),
        &[function_control::NONE, s.fn_ty.0],
    );
    let entry = s.m.id();
    s.m.op(Op::Label, None, Some(entry), &[]);
}

fn finish_fn(mut s: ShaderSetup) -> Vec<u8> {
    s.m.op(Op::Return, None, None, &[]);
    s.m.op(Op::FunctionEnd, None, None, &[]);
    s.m.finish()
}

#[test]
fn bitinfo_soundness_cpu_oracle() {
    let patterns = [
        (0u64, 0u64),
        (0u64, 0x3u64),
        (4u64, !0x3u64),
        (0x10u64, 0xff00u64),
        (0x8000_0000u64, 0x00ff_ffffu64),
        (0xffff_fffcu64, 0x3u64),
        (0x00ff_00ffu64, 0xff00_0000u64),
        (0x5555_5555u64, 0xaaaa_aaaau64),
    ];
    let vals_32 = [
        0u64,
        1,
        2,
        3,
        4,
        7,
        8,
        15,
        16,
        0xff,
        0x1234_5678,
        0x7fff_fffc,
        0x8000_0000,
        0xffff_fffc,
        0xffff_fffe,
        0xffff_ffff,
    ];
    let m32 = mask(32);
    for &(ones_a, zeros_a) in &patterns {
        let ba = BitInfo {
            ones: ones_a & m32 & !(zeros_a & m32),
            zeros: zeros_a & m32,
        };
        for &(ones_b, zeros_b) in &patterns {
            let bb = BitInfo {
                ones: ones_b & m32 & !(zeros_b & m32),
                zeros: zeros_b & m32,
            };
            let (sum_b, min_c_add, max_c_add) = ba.add_sub(bb, false, m32);
            let (sub_b, min_c_sub, max_c_sub) = ba.add_sub(bb, true, m32);
            let mul_b = ba.mul(bb, 32, m32);
            for &va in &vals_32 {
                let a = (va & !ba.zeros & m32) | ba.ones;
                for &vb in &vals_32 {
                    let b = (vb & !bb.zeros & m32) | bb.ones;
                    let s = a.wrapping_add(b) & m32;
                    assert_eq!(s & sum_b.ones, sum_b.ones, "add ones {a:#x}+{b:#x}");
                    assert_eq!(s & sum_b.zeros, 0, "add zeros {a:#x}+{b:#x}");
                    let c_add = (s ^ a ^ b) & m32;
                    assert_eq!(c_add & min_c_add, min_c_add);
                    assert_eq!(c_add & !max_c_add, 0);

                    let d = a.wrapping_sub(b) & m32;
                    assert_eq!(d & sub_b.ones, sub_b.ones, "sub ones {a:#x}-{b:#x}");
                    assert_eq!(d & sub_b.zeros, 0, "sub zeros {a:#x}-{b:#x}");
                    let c_sub = (d ^ a ^ (!b & m32)) & m32;
                    assert_eq!(c_sub & min_c_sub, min_c_sub);
                    assert_eq!(c_sub & !max_c_sub, 0);

                    let p = a.wrapping_mul(b) & m32;
                    assert_eq!(p & mul_b.ones, mul_b.ones, "mul ones {a:#x}*{b:#x}");
                    assert_eq!(p & mul_b.zeros, 0, "mul zeros {a:#x}*{b:#x}");
                }
            }
        }
    }
    assert_eq!(sign_ext(0x80, 8), -128);
    assert_eq!(sign_ext(0x7f, 8), 127);
    assert_eq!(sign_ext(0x8000, 16), -32768);
    assert_eq!(sign_ext(0x8000_0000, 32), -2_147_483_648);
}

#[test]
fn folds_nested_masks_add_carries_and_preserves_unsafe_cases() {
    let mut s = new_shader(&[]);
    let (v_u32, v_out1, v_out2, v_i32) = (
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.i32_ty),
    );
    let (c1, c2, c3, c16, c_align, c_ff, c_f0) = (
        c_u32(&mut s.m, s.u32_ty, 1),
        c_u32(&mut s.m, s.u32_ty, 2),
        c_u32(&mut s.m, s.u32_ty, 3),
        c_u32(&mut s.m, s.u32_ty, 16),
        c_u32(&mut s.m, s.u32_ty, 0xffff_fffc),
        c_u32(&mut s.m, s.u32_ty, 0xff),
        c_u32(&mut s.m, s.u32_ty, 0xf0),
    );
    begin_fn(&mut s);
    let (x, xi) = (
        op1(&mut s.m, Op::Load, s.u32_ty, v_u32),
        op1(&mut s.m, Op::Load, s.i32_ty, v_i32),
    );

    // Safe 1: ((x << 2) + 16) & 0xffff_fffc -> (x << 2) + 16 (no carry into low 2 bits).
    let sh = op2(&mut s.m, Op::ShiftLeftLogical, s.u32_ty, x, c2);
    let sum = op2(&mut s.m, Op::IAdd, s.u32_ty, sh, c16);
    let masked_safe = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, sum, c_align);

    // Safe 2: (x & 0xff) & 0xf0 -> x & 0xf0.
    let m1 = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, x, c_ff);
    let m2 = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, m1, c_f0);
    let comb = op2(&mut s.m, Op::IAdd, s.u32_ty, masked_safe, m2);
    s.m.op(Op::Store, None, None, &[v_out1.0, comb.0]);

    // Unsafe guards: (x + 1) & ~3 and ((x | 2) + 3) & ~3 must keep outer mask.
    let inc = op2(&mut s.m, Op::IAdd, s.u32_ty, x, c1);
    let keep_mask = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, inc, c_align);
    let or2 = op2(&mut s.m, Op::BitwiseOr, s.u32_ty, x, c2);
    let add3 = op2(&mut s.m, Op::IAdd, s.u32_ty, or2, c3);
    let keep_carry = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, add3, c_align);

    // Bitcast type mismatch guard: preserve i32 -> u32 boundary.
    let bc = op1(&mut s.m, Op::Bitcast, s.u32_ty, xi);
    let sum_k = op2(&mut s.m, Op::IAdd, s.u32_ty, keep_mask, keep_carry);
    let fin = op2(&mut s.m, Op::IAdd, s.u32_ty, sum_k, bc);
    s.m.op(Op::Store, None, None, &[v_out2.0, fin.0]);

    let spirv = finish_fn(s);
    assert_eq!(count_op(&spirv, Op::BitwiseAnd), 5);
    let out = compute_opt_ssa::run(&spirv).expect("folds applied");
    assert_valid_spv(&out, "nested_masks");
    assert_eq!(count_op(&out, Op::BitwiseAnd), 3);
    assert_eq!(count_op(&out, Op::Bitcast), 1);
}

#[test]
fn folds_uconvert_chains_pack_unpack_and_guards_signedness() {
    let mut s = new_shader(&[Capability::Int64, Capability::Int8]);
    let (v_lo, v_hi, v_u8, v_i32, v_out32, v_out64) = (
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u8_ty),
        wg_var(&mut s.m, s.i32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u64_ty),
    );
    let c32_64 = c_u64(&mut s.m, s.u64_ty, 32);
    begin_fn(&mut s);
    let (lo, hi, b8, si) = (
        op1(&mut s.m, Op::Load, s.u32_ty, v_lo),
        op1(&mut s.m, Op::Load, s.u32_ty, v_hi),
        op1(&mut s.m, Op::Load, s.u8_ty, v_u8),
        op1(&mut s.m, Op::Load, s.i32_ty, v_i32),
    );

    // 1. Pack (u64(lo) | (u64(hi) << 32)) then unpack low 32 bits -> lo directly.
    let lo64 = op1(&mut s.m, Op::UConvert, s.u64_ty, lo);
    let hi64 = op1(&mut s.m, Op::UConvert, s.u64_ty, hi);
    let hi_sh = op2(&mut s.m, Op::ShiftLeftLogical, s.u64_ty, hi64, c32_64);
    let packed = op2(&mut s.m, Op::BitwiseOr, s.u64_ty, lo64, hi_sh);
    let unpacked = op1(&mut s.m, Op::UConvert, s.u32_ty, packed);

    // 2. Truncating back to u32 aliases bitcast(si), preserving unsignedness invariant.
    let si_u = op1(&mut s.m, Op::Bitcast, s.u32_ty, si);
    let si64 = op1(&mut s.m, Op::UConvert, s.u64_ty, si_u);
    let trunc_back = op1(&mut s.m, Op::UConvert, s.u32_ty, si64);
    let sum32 = op2(&mut s.m, Op::IAdd, s.u32_ty, unpacked, trunc_back);
    s.m.op(Op::Store, None, None, &[v_out32.0, sum32.0]);

    // 3. u8 -> u32 -> u64 collapses to single u8 -> u64 UConvert.
    let w32 = op1(&mut s.m, Op::UConvert, s.u32_ty, b8);
    let w64 = op1(&mut s.m, Op::UConvert, s.u64_ty, w32);
    s.m.op(Op::Store, None, None, &[v_out64.0, w64.0]);

    let spirv = finish_fn(s);
    assert_eq!(count_op(&spirv, Op::UConvert), 7);
    let out = compute_opt_ssa::run(&spirv).expect("folds applied");
    assert_valid_spv(&out, "uconvert_chains");
    assert_eq!(count_op(&out, Op::UConvert), 1);
    assert_eq!(count_op(&out, Op::ShiftLeftLogical), 0);
}

#[test]
fn folds_shifts_add_sub_mul_div_neg_zero_and_bit_cmps() {
    let mut s = new_shader(&[]);
    let (v_in, v_y, v_out, v_neg) = (
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
        wg_var(&mut s.m, s.u32_ty),
    );
    let (c5, c8, c16, c20, c256, c_ff, cm5) = (
        c_u32(&mut s.m, s.u32_ty, 5),
        c_u32(&mut s.m, s.u32_ty, 8),
        c_u32(&mut s.m, s.u32_ty, 16),
        c_u32(&mut s.m, s.u32_ty, 20),
        c_u32(&mut s.m, s.u32_ty, 256),
        c_u32(&mut s.m, s.u32_ty, 0xff),
        c_u32(&mut s.m, s.u32_ty, (-5i32) as u32),
    );
    begin_fn(&mut s);
    let (x, y) = (
        op1(&mut s.m, Op::Load, s.u32_ty, v_in),
        op1(&mut s.m, Op::Load, s.u32_ty, v_y),
    );

    // ((x & 0xff) << 8) >> 8 == x & 0xff < 256 -> true.
    let x8 = op2(&mut s.m, Op::BitwiseAnd, s.u32_ty, x, c_ff);
    let shl8 = op2(&mut s.m, Op::ShiftLeftLogical, s.u32_ty, x8, c8);
    let back8 = op2(&mut s.m, Op::ShiftRightLogical, s.u32_ty, shl8, c8);
    let cmp_lt = op2(&mut s.m, Op::ULessThan, s.bool_ty, back8, c256);

    // (x * 8) / 16 -> (x << 3) >> 4 (keeps truncation); +16 -16 cancels.
    let mul8 = op2(&mut s.m, Op::IMul, s.u32_ty, x, c8);
    let div16 = op2(&mut s.m, Op::UDiv, s.u32_ty, mul8, c16);
    let add16 = op2(&mut s.m, Op::IAdd, s.u32_ty, div16, c16);
    let sub16 = op2(&mut s.m, Op::ISub, s.u32_ty, add16, c16);
    let sel = s.m.id();
    s.m.op(
        Op::Select,
        Some(s.u32_ty),
        Some(sel),
        &[cmp_lt.0, sub16.0, x.0],
    );
    s.m.op(Op::Store, None, None, &[v_out.0, sel.0]);

    // Regression: (5 - x) + (-5) == -x (SNegate, NOT alias x!), Shl(Shl(x, 20), 20) == 0.
    let sub5 = op2(&mut s.m, Op::ISub, s.u32_ty, c5, x);
    let neg_res = op2(&mut s.m, Op::IAdd, s.u32_ty, sub5, cm5);
    let shl20a = op2(&mut s.m, Op::ShiftLeftLogical, s.u32_ty, x, c20);
    let shl20b = op2(&mut s.m, Op::ShiftLeftLogical, s.u32_ty, shl20a, c20);
    let sum_neg = op2(&mut s.m, Op::IAdd, s.u32_ty, neg_res, y);
    let fin_neg = op2(&mut s.m, Op::IAdd, s.u32_ty, sum_neg, shl20b);
    s.m.op(Op::Store, None, None, &[v_neg.0, fin_neg.0]);

    let spirv = finish_fn(s);
    let out = compute_opt_ssa::run(&spirv).expect("folds applied");
    assert_valid_spv(&out, "shifts_add_sub_neg");
    assert_eq!(count_op(&out, Op::IMul), 0);
    assert_eq!(count_op(&out, Op::UDiv), 0);
    assert_eq!(count_op(&out, Op::ULessThan), 0);
    assert_eq!(count_op(&out, Op::Select), 0);
    assert_eq!(count_op(&out, Op::ISub), 1);
    assert_eq!(count_op(&out, Op::ShiftLeftLogical), 1);
    assert_eq!(count_op(&out, Op::ShiftRightLogical), 1);
}

#[test]
fn fold_inst_direct_unit_edges() {
    let words = [victory_spirv::MAGIC, victory_spirv::VERSION, 0, 8, 0];
    let mut rt = vec![0u32; 8];
    let mut pool = ConstPool::new(&words, &[], &mut rt);
    let mut facts = Facts::default();
    let f = fold_inst(
        Op::CopyObject as u32,
        &[1, 2, 3],
        &mut pool,
        &facts,
        &mut rt,
    );
    assert!(matches!(f, Fold::Alias(3)));
    facts.not_src.insert(5, 4);
    let f2 = fold_inst(
        Op::LogicalNot as u32,
        &[1, 6, 5],
        &mut pool,
        &facts,
        &mut rt,
    );
    assert!(matches!(f2, Fold::Alias(4)));
}
