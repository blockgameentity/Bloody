//! Unit tests for `bitcast_opt`: exact, zero-`OpPhi` 32-bit `OpBitcast` elimination.

use std::collections::BTreeMap;

use victory_spirv::builder::{Builder, Function};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;
use victory_spirv::Id;

use super::bitcast_opt::{self, Stats};
use super::sim::{self, mem::Hooks};

struct BufHooks {
    storage: Vec<u64>,
    mem: BTreeMap<u64, u8>,
}

impl BufHooks {
    fn new(storage: Vec<u64>) -> Self {
        Self { storage, mem: BTreeMap::new() }
    }
    fn read_u32(&self, addr: u64) -> u32 {
        (0..4u64).fold(0u32, |acc, b| {
            acc | (u32::from(*self.mem.get(&(addr + b)).unwrap_or(&0)) << (8 * b))
        })
    }
}

impl Hooks for BufHooks {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0u64, |acc, b| {
            acc | (u64::from(*self.mem.get(&(address + b)).unwrap_or(&0)) << (8 * b))
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        for b in 0..u64::from(bytes) {
            self.mem.insert(address + b, ((value >> (8 * b)) & 0xff) as u8);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

struct Ctx {
    bool_: Id,
    i32_: Id,
    u32_: Id,
    f32_: Id,
    u64_: Id,
    sb_var: Id,
    main_id: Id,
    func: Function,
    entry: Id,
}

fn begin_compute(b: &mut Builder) -> Ctx {
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let i32_ = b.int(32, true);
    let f32_ = b.float(32);
    let u64_ = b.int(64, false);
    let arr_u64 = b.runtime_array(u64_);
    b.decorate(arr_u64, Decoration::ArrayStride, &[8]);
    let sb_st = b.struct_of(&[arr_u64]);
    b.decorate(sb_st, Decoration::Block, &[]);
    b.decorate_offset(sb_st, 0, 0);
    let sb_var = b.variable(sb_st, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (func, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let entry = func.entry.label;
    Ctx { bool_, i32_, u32_, f32_, u64_, sb_var, main_id, func, entry }
}

fn finish_compute(mut b: Builder, ctx: Ctx) -> Vec<u8> {
    let _ = ctx.main_id;
    b.module.op(Op::Return, None, None, &[]);
    b.end_function(ctx.func);
    b.module.finish()
}

fn fn_var_i32(b: &mut Builder, ctx: &Ctx) -> Id {
    let ptr_i32 = b.pointer(StorageClass::Function, ctx.i32_);
    let id = b.id();
    b.declare_variable(ctx.entry, ptr_i32, id)
}

fn load_slot(b: &mut Builder, ctx: &Ctx, idx: u32) -> Id {
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, ctx.u64_);
    let z = b.constant_u32(0);
    let i = b.constant_u32(idx);
    let ptr = b.access_chain(ptr_u64, ctx.sb_var, &[z, i]);
    let v = b.load(ctx.u64_, ptr);
    b.uconvert(ctx.u32_, v)
}

fn store_out(b: &mut Builder, ctx: &Ctx, out_base: Id, idx: u32, val: Id) {
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, ctx.u32_);
    let a = if idx == 0 {
        out_base
    } else {
        let off = b.constant_u64((idx as u64) * 4);
        b.iadd(ctx.u64_, out_base, off)
    };
    let p = b.convert_u_to_ptr(p_out, a);
    b.store_aligned(p, val, 4);
}

fn load_out_base(b: &mut Builder, ctx: &Ctx, slot: u32) -> Id {
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, ctx.u64_);
    let z = b.constant_u32(0);
    let i = b.constant_u32(slot);
    let ptr = b.access_chain(ptr_u64, ctx.sb_var, &[z, i]);
    b.load(ctx.u64_, ptr)
}

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.module.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn validate(spv: &[u8]) {
    let res = crate::validate::validate(spv);
    let reason = res.reason();
    assert!(reason.is_none(), "spirv-val failed: {reason:?}");
}

fn count_op(spv: &[u8], op: Op) -> usize {
    parse(spv).expect("parse").iter().filter(|i| i.op == op as u32).count()
}

fn run_spv(spv: &[u8], inputs: &[u32], out_slots: usize) -> Vec<u32> {
    const OUT_BASE: u64 = 0x2000;
    let mut storage: Vec<u64> = inputs.iter().map(|&v| u64::from(v)).collect();
    storage.push(OUT_BASE);
    let mut h = BufHooks::new(storage);
    let _ = sim::run_hooked(spv, &[], &mut h);
    (0..out_slots).map(|i| h.read_u32(OUT_BASE + (i as u64) * 4)).collect()
}

fn assert_opt_equiv(orig: &[u8], inputs: &[u32], out_slots: usize) -> (Vec<u8>, Stats) {
    validate(orig);
    let before = run_spv(orig, inputs, out_slots);
    let (opt, stats) = bitcast_opt::run_with_stats(orig).expect("expected optimization");
    validate(&opt);
    let after = run_spv(&opt, inputs, out_slots);
    assert_eq!(before, after, "semantic mismatch for inputs {inputs:?}");
    assert_eq!(count_op(&opt, Op::Phi), count_op(orig, Op::Phi), "must not add OpPhi");
    (opt, stats)
}

#[test]
fn folds_identity_chained_and_constant_bitcasts_preserves_nan() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x_u = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);

    let id_bc = raw(&mut b, Op::Bitcast, ctx.u32_, &[x_u]);
    let c1 = raw(&mut b, Op::Bitcast, ctx.f32_, &[id_bc]);
    let c2 = raw(&mut b, Op::Bitcast, ctx.i32_, &[c1]);
    let c3 = raw(&mut b, Op::Bitcast, ctx.u32_, &[c2]);
    let one_bits = b.constant_i32(1.0f32.to_bits() as i32);
    let one_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[one_bits]);
    let x_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[c3]);
    let sum_f = raw(&mut b, Op::FAdd, ctx.f32_, &[x_f, one_f]);
    let sum_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[sum_f]);
    store_out(&mut b, &ctx, out_base, 0, sum_u);

    // NaN payload constant must NOT be folded into OpConstant %float.
    let nan_bits = b.constant_u32(0x7fc0_1234);
    let nan_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[nan_bits]);
    let nan_out = raw(&mut b, Op::Bitcast, ctx.u32_, &[nan_f]);
    store_out(&mut b, &ctx, out_base, 1, nan_out);

    let f32_id = ctx.f32_.0;
    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[2.5f32.to_bits()], 2);
    assert!(stats.folded_bc >= 3, "expected folds, got {stats:?}");
    let nan_float_const = parse(&opt).expect("parse").into_iter().any(|inst| {
        inst.op == Op::Constant as u32
            && inst.operands.len() == 3
            && inst.operands[0] == f32_id
            && inst.operands[2] == 0x7fc0_1234
    });
    assert!(!nan_float_const, "must never emit OpConstant %float for NaN payload");
}

#[test]
fn retypes_fn_var_with_self_copy_and_hoisted_fallback_cast() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let var = fn_var_i32(&mut b, &ctx);
    let x_u = load_slot(&mut b, &ctx, 0);
    let y_u = load_slot(&mut b, &ctx, 1);
    let out_base = load_out_base(&mut b, &ctx, 2);

    let x_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[x_u]);
    let y_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[y_u]);
    let sum_f = raw(&mut b, Op::FAdd, ctx.f32_, &[x_f, y_f]);
    let non_bc_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[y_u]);
    let zero_i = b.constant_i32(0);
    let cond = raw(&mut b, Op::INotEqual, ctx.bool_, &[non_bc_i, zero_i]);

    let st0 = raw(&mut b, Op::Bitcast, ctx.i32_, &[x_f]);
    b.store(var, st0);
    let ld0 = b.load(ctx.i32_, var);
    let f0 = raw(&mut b, Op::Bitcast, ctx.f32_, &[ld0]);
    let next_f = raw(&mut b, Op::FMul, ctx.f32_, &[f0, y_f]);
    let st2 = raw(&mut b, Op::Bitcast, ctx.i32_, &[next_f]);
    b.store(var, st2);
    // Self-copy: ld1 -> var.
    let ld1 = b.load(ctx.i32_, var);
    b.store(var, ld1);
    // Repeated non-matching i32 RHS stored twice (tests hoisted fallback cast).
    let raw_i = raw(&mut b, Op::BitwiseOr, ctx.i32_, &[non_bc_i, zero_i]);
    let then_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, merge_b);
    b.label(then_b.label);
    b.store(var, raw_i);
    b.branch(merge_b);
    b.label(merge_b.label);
    let ld2 = b.load(ctx.i32_, var);
    let f2 = raw(&mut b, Op::Bitcast, ctx.f32_, &[ld2]);
    let f2_out = raw(&mut b, Op::FAdd, ctx.f32_, &[f2, sum_f]);
    let out_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[f2_out]);
    store_out(&mut b, &ctx, out_base, 0, out_u);
    b.store(var, raw_i);
    let ld3 = b.load(ctx.i32_, var);
    let f3 = raw(&mut b, Op::Bitcast, ctx.f32_, &[ld3]);
    let out_u2 = raw(&mut b, Op::Bitcast, ctx.u32_, &[f3]);
    store_out(&mut b, &ctx, out_base, 1, out_u2);

    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[1.5f32.to_bits(), 2.0f32.to_bits()], 2);
    assert!(stats.retyped_vars >= 1, "expected var retype, got {stats:?}");
    assert!(count_op(&opt, Op::Bitcast) < count_op(&spv, Op::Bitcast));
}

#[test]
fn retypes_select_and_phi() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let a_u = load_slot(&mut b, &ctx, 0);
    let b_u = load_slot(&mut b, &ctx, 1);
    let out_base = load_out_base(&mut b, &ctx, 2);

    let a_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[a_u]);
    let b_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[b_u]);
    let one_u = b.constant_u32(1);
    let cond = raw(&mut b, Op::UGreaterThan, ctx.bool_, &[a_u, one_u]);

    let ai = raw(&mut b, Op::Bitcast, ctx.i32_, &[a_f]);
    let bi = raw(&mut b, Op::Bitcast, ctx.i32_, &[b_f]);
    let sel_i = raw(&mut b, Op::Select, ctx.i32_, &[cond, ai, bi]);
    let sel_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[sel_i]);

    let l_then = b.reserve_label();
    let l_else = b.reserve_label();
    let l_merge = b.reserve_label();
    b.selection_merge(l_merge, 0);
    b.branch_conditional(cond, l_then, l_else);

    b.label(l_then.label);
    let t_val = raw(&mut b, Op::FAdd, ctx.f32_, &[sel_f, a_f]);
    let t_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[t_val]);
    b.branch(l_merge);

    b.label(l_else.label);
    let e_val = raw(&mut b, Op::FMul, ctx.f32_, &[sel_f, b_f]);
    let e_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[e_val]);
    b.branch(l_merge);

    b.label(l_merge.label);
    let phi_i = raw(&mut b, Op::Phi, ctx.i32_, &[t_i, l_then.label, e_i, l_else.label]);
    let phi_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[phi_i]);
    let out_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[phi_f]);
    store_out(&mut b, &ctx, out_base, 0, out_u);

    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[3.0f32.to_bits(), 4.0f32.to_bits()], 1);
    assert!(stats.retyped_selects >= 1, "expected select retype, got {stats:?}");
    assert!(stats.retyped_phis >= 1, "expected phi retype, got {stats:?}");
    assert!(count_op(&opt, Op::Bitcast) < count_op(&spv, Op::Bitcast));
}

#[test]
fn strips_int_sign_bitcasts_only_for_sign_ignoring_ops() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x_u = load_slot(&mut b, &ctx, 0);
    let y_u = load_slot(&mut b, &ctx, 1);
    let out_base = load_out_base(&mut b, &ctx, 2);

    let x_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[x_u]);
    let y_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[y_u]);
    let sum_i = raw(&mut b, Op::IAdd, ctx.i32_, &[x_i, y_i]);
    let c_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[sum_i]);
    let prod_u = raw(&mut b, Op::IMul, ctx.u32_, &[c_u, y_u]);
    let cmp_u = raw(&mut b, Op::ULessThan, ctx.bool_, &[c_u, x_u]);
    let one_u = b.constant_u32(1);
    let zero_u = b.constant_u32(0);
    let flag_u = raw(&mut b, Op::Select, ctx.u32_, &[cmp_u, one_u, zero_u]);
    let out_u = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[prod_u, flag_u]);
    store_out(&mut b, &ctx, out_base, 0, out_u);

    // A bitcast feeding OpConvertSToF MUST remain (signedness matters!).
    let s_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[x_u]);
    let s_f = raw(&mut b, Op::ConvertSToF, ctx.f32_, &[s_i]);
    let s_out = raw(&mut b, Op::Bitcast, ctx.u32_, &[s_f]);
    store_out(&mut b, &ctx, out_base, 1, s_out);

    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[0xffff_fff0, 3], 2);
    let narrow = super::cast_join::run(&spv).unwrap();
    validate(&narrow);
    assert_eq!(count_op(&spv, Op::Bitcast) - count_op(&narrow, Op::Bitcast), 2);
    assert_eq!(run_spv(&narrow, &[0xffff_fff0, 3], 2), run_spv(&spv, &[0xffff_fff0, 3], 2));
    assert!(
        stats.retyped_int_ops >= 1 || stats.stripped_sign_bc >= 1,
        "expected int sign cleanup, got {stats:?}"
    );
    assert!(count_op(&opt, Op::Bitcast) < count_op(&spv, Op::Bitcast));
}

#[test]
fn skips_decorated_bitcast_and_escaped_fn_var() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let var = fn_var_i32(&mut b, &ctx);
    let x_u = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);

    let id_bc = raw(&mut b, Op::Bitcast, ctx.u32_, &[x_u]);
    b.decorate(id_bc, Decoration::RelaxedPrecision, &[]);

    let x_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[id_bc]);
    let st = raw(&mut b, Op::Bitcast, ctx.i32_, &[x_f]);
    b.store(var, st);
    let ptr_i32 = b.pointer(StorageClass::Function, ctx.i32_);
    let alias_ptr = raw(&mut b, Op::CopyObject, ptr_i32, &[var]);
    let ld = b.load(ctx.i32_, alias_ptr);
    let out_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[ld]);
    let out_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[out_f]);
    store_out(&mut b, &ctx, out_base, 0, out_u);

    let spv = finish_compute(b, ctx);
    validate(&spv);
    let before = run_spv(&spv, &[1.25f32.to_bits()], 1);
    if let Some((opt, stats)) = bitcast_opt::run_with_stats(&spv) {
        validate(&opt);
        assert_eq!(stats.retyped_vars, 0, "escaped var must not be retyped");
        let after = run_spv(&opt, &[1.25f32.to_bits()], 1);
        assert_eq!(before, after);
    }
}

#[test]
fn handles_many_vars_sharing_zero_constant_without_serializing() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let vars: Vec<Id> = (0..20).map(|_| fn_var_i32(&mut b, &ctx)).collect();
    let x_u = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);

    let x_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[x_u]);
    let zero_i = b.constant_i32(0);

    let mut acc_f = x_f;
    for v in vars {
        b.store(v, zero_i);
        let bc_in = raw(&mut b, Op::Bitcast, ctx.i32_, &[acc_f]);
        b.store(v, bc_in);
        let ld = b.load(ctx.i32_, v);
        let bc_out = raw(&mut b, Op::Bitcast, ctx.f32_, &[ld]);
        acc_f = raw(&mut b, Op::FAdd, ctx.f32_, &[acc_f, bc_out]);
    }
    let out_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[acc_f]);
    store_out(&mut b, &ctx, out_base, 0, out_u);

    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[1.0f32.to_bits()], 1);
    assert_eq!(stats.retyped_vars, 20, "all 20 vars should retype, got {stats:?}");
    assert!(
        count_op(&opt, Op::Bitcast) <= 3,
        "expected <= 3 bitcasts (down from 42), got {}",
        count_op(&opt, Op::Bitcast)
    );
}

#[test]
fn loop_back_edge_phi_retypes_and_validates() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let init_u = load_slot(&mut b, &ctx, 0);
    let step_u = load_slot(&mut b, &ctx, 1);
    let out_base = load_out_base(&mut b, &ctx, 2);

    let init_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[init_u]);
    let init_i = raw(&mut b, Op::Bitcast, ctx.i32_, &[init_f]);
    let step_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[step_u]);
    let zero_u = b.constant_u32(0);
    let one_u = b.constant_u32(1);
    let limit_u = b.constant_u32(4);

    let l_header = b.reserve_label();
    let l_body = b.reserve_label();
    let l_cont = b.reserve_label();
    let l_exit = b.reserve_label();
    let next_idx = b.id();
    let next_acc_i = b.id();
    let entry = ctx.entry;
    b.branch(l_header);

    b.label(l_header.label);
    let idx_phi = raw(&mut b, Op::Phi, ctx.u32_, &[zero_u, entry, next_idx, l_cont.label]);
    let acc_phi = raw(&mut b, Op::Phi, ctx.i32_, &[init_i, entry, next_acc_i, l_cont.label]);
    let cond = raw(&mut b, Op::ULessThan, ctx.bool_, &[idx_phi, limit_u]);
    b.loop_merge(l_exit, l_cont, 0);
    b.branch_conditional(cond, l_body, l_exit);

    b.label(l_body.label);
    let acc_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[acc_phi]);
    let next_acc_f = raw(&mut b, Op::FAdd, ctx.f32_, &[acc_f, step_f]);
    b.module.op(Op::Bitcast, Some(ctx.i32_), Some(next_acc_i), &[next_acc_f.0]);
    b.branch(l_cont);

    b.label(l_cont.label);
    b.module.op(Op::IAdd, Some(ctx.u32_), Some(next_idx), &[idx_phi.0, one_u.0]);
    b.branch(l_header);

    b.label(l_exit.label);
    let out_f = raw(&mut b, Op::Bitcast, ctx.f32_, &[acc_phi]);
    let final_f = raw(&mut b, Op::FAdd, ctx.f32_, &[out_f, step_f]);
    let out_u = raw(&mut b, Op::Bitcast, ctx.u32_, &[final_f]);
    store_out(&mut b, &ctx, out_base, 0, out_u);

    let spv = finish_compute(b, ctx);
    let (opt, stats) = assert_opt_equiv(&spv, &[1.0f32.to_bits(), 0.5f32.to_bits()], 1);
    assert!(stats.retyped_phis >= 1, "expected loop phi retype, got {stats:?}");
    assert!(count_op(&opt, Op::Bitcast) < count_op(&spv, Op::Bitcast));
}

#[test]
fn closed_cast_joins_route_raw_float_bits() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x = load_slot(&mut b, &ctx, 0);
    let y = load_slot(&mut b, &ctx, 1);
    let flag = load_slot(&mut b, &ctx, 2);
    let base = load_out_base(&mut b, &ctx, 3);
    let zero = b.constant_u32(0);
    let cond = raw(&mut b, Op::INotEqual, ctx.bool_, &[flag, zero]);
    let a = raw(&mut b, Op::Bitcast, ctx.f32_, &[x]);
    let c = raw(&mut b, Op::Bitcast, ctx.f32_, &[y]);
    let ai = raw(&mut b, Op::Bitcast, ctx.i32_, &[a]);
    let ci = raw(&mut b, Op::Bitcast, ctx.i32_, &[c]);
    let sel = raw(&mut b, Op::Select, ctx.i32_, &[cond, ai, ci]);
    let sf = raw(&mut b, Op::Bitcast, ctx.f32_, &[sel]);
    let su = raw(&mut b, Op::Bitcast, ctx.u32_, &[sf]);
    store_out(&mut b, &ctx, base, 0, su);

    let left = b.reserve_label();
    let right = b.reserve_label();
    let merge = b.reserve_label();
    b.selection_merge(merge, 0);
    b.branch_conditional(cond, left, right);
    b.label(left.label);
    let li = raw(&mut b, Op::Bitcast, ctx.i32_, &[a]);
    b.branch(merge);
    b.label(right.label);
    let ri = raw(&mut b, Op::Bitcast, ctx.i32_, &[c]);
    b.branch(merge);
    b.label(merge.label);
    let p = raw(&mut b, Op::Phi, ctx.i32_, &[li, left.label, ri, right.label]);
    let pf = raw(&mut b, Op::Bitcast, ctx.f32_, &[p]);
    let pu = raw(&mut b, Op::Bitcast, ctx.u32_, &[pf]);
    store_out(&mut b, &ctx, base, 1, pu);
    let orig = finish_compute(b, ctx);
    let out = super::cast_join::run(&orig).unwrap();
    validate(&orig);
    validate(&out);
    assert_eq!(count_op(&orig, Op::Bitcast) - count_op(&out, Op::Bitcast), 6);
    for bits in [0x8000_0000, 0x7fc0_1234, 0xff80_1234, 1, 0x7f80_0000] {
        for input in [[bits, 0, 1], [0, bits, 0]] {
            assert_eq!(run_spv(&orig, &input, 2), [bits; 2]);
            assert_eq!(run_spv(&out, &input, 2), [bits; 2]);
        }
    }
}
