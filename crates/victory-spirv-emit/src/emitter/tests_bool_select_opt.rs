//! Unit tests for `bool_select_opt`, expanded `cse_pure_dom` / `preserve_local_idx`,
//! and aligned-mask `guard_dyn_coalesce`.

use std::collections::BTreeMap;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;
use victory_spirv::Id;

use super::bool_select_opt;
use super::guard_dyn_coalesce::coalesce_dynamic_base;
use super::guard_view_opt::{cse_pure_dom, cse_pure_dom_mode};
use super::sim::{self, mem::Hooks};

struct BufHooks {
    storage: Vec<u64>,
    mem: BTreeMap<u64, u8>,
    mapped: Vec<(u64, u64)>,
}

impl BufHooks {
    fn new(storage: Vec<u64>) -> Self {
        Self { storage, mem: BTreeMap::new(), mapped: Vec::new() }
    }
    fn map_words(&mut self, base: u64, words: &[u32], reach: u64) {
        for (i, &w) in words.iter().enumerate() {
            let a = base + (i as u64) * 4;
            for b in 0..4u64 {
                self.mem.insert(a + b, ((w >> (8 * b)) & 0xff) as u8);
            }
        }
        if reach > 0 {
            self.mapped.push((base, base + reach));
        }
    }
    fn read_words(&self, base: u64, n: usize) -> Vec<u32> {
        (0..n)
            .map(|i| {
                let a = base + (i as u64) * 4;
                (0..4u64).fold(0u32, |acc, b| {
                    acc | (u32::from(*self.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b))
                })
            })
            .collect()
    }
}

impl Hooks for BufHooks {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let end = address.checked_add(u64::from(bytes)).expect("addr overflow");
        let ok = self.mapped.iter().any(|&(lo, hi)| address >= lo && end <= hi);
        assert!(ok, "OOB load [{address:#x}, {end:#x}) outside {:?}", self.mapped);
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

fn validate(module: &[u8]) {
    let result = crate::validate::validate(module);
    let reason = result.reason();
    assert!(reason.is_none(), "spirv-val failed: {reason:?}");
}

fn count_op(module: &[u8], op: Op) -> usize {
    parse(module).expect("parse").iter().filter(|i| i.op == op as u32).count()
}

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.module.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn sb_header(b: &mut Builder) -> (Id, Id, Id, Id, Id, Id, Id, Id) {
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let i32_ = b.int(32, true);
    let u64_ = b.int(64, false);
    let arr_u64 = b.runtime_array(u64_);
    b.decorate(arr_u64, Decoration::ArrayStride, &[8]);
    let sb_st = b.struct_of(&[arr_u64]);
    b.decorate(sb_st, Decoration::Block, &[]);
    b.decorate_offset(sb_st, 0, 0);
    let sb_var = b.variable(sb_st, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, b.id())
}

fn load_slot(b: &mut Builder, _u32_: Id, u64_: Id, arr_u64: Id, sb_var: Id, idx: u32) -> Id {
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let z = b.constant_u32(0);
    let i = b.constant_u32(idx);
    let ptr = b.access_chain(ptr_u64, sb_var, &[z, i]);
    let _ = arr_u64;
    b.load(u64_, ptr)
}

fn store_outputs(b: &mut Builder, u64_: Id, u32_: Id, out_base: Id, vals: &[Id]) {
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, &v) in vals.iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let p = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(p, v, 4);
    }
}

fn b2u(b: &mut Builder, u32_: Id, one: Id, zero: Id, v: Id) -> Id {
    raw(b, Op::Select, u32_, &[v, one, zero])
}

#[test]
fn bool_select_opt_exact_identities_and_float_safety() {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id) = sb_header(&mut b);
    let f32_ = b.float(32);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);

    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let y_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let x = b.uconvert(u32_, x_raw);
    let y = b.uconvert(u32_, y_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);

    let zero_u = b.null_constant(u32_); // OpConstantNull exercises null handling
    let one_u = b.constant_u32(1);
    let two_u = b.constant_u32(2);
    let all_u = b.constant_u32(u32::MAX);
    let m1 = b.constant_u32(0x00ff_00ff);
    let m2 = b.constant_u32(0x0f0f_0f0f);
    let m_sub = b.constant_u32(0x000f_000f);
    let t_b = b.constant_bool(true);
    let f_b = b.constant_bool(false);
    let z_i = b.constant_i32(0);

    let c = b.ult(bool_, x, y);
    let d = b.ugt(bool_, x, y);
    let xs = b.bitcast(i32_, x);
    let ys = b.bitcast(i32_, y);
    let xf = b.bitcast(f32_, x);
    let yf = b.bitcast(f32_, y);

    // Select-of-const fed into IEq / INe (all 4 truth table cases + both operand orders).
    let s10 = raw(&mut b, Op::Select, u32_, &[c, one_u, zero_u]);
    let s01 = raw(&mut b, Op::Select, u32_, &[c, zero_u, one_u]);
    let s11 = raw(&mut b, Op::Select, u32_, &[c, one_u, one_u]);
    let s12 = raw(&mut b, Op::Select, u32_, &[c, one_u, two_u]);
    let ieq_tf = raw(&mut b, Op::INotEqual, bool_, &[s10, zero_u]); // -> c
    let ieq_ft = raw(&mut b, Op::IEqual, bool_, &[zero_u, s10]); // -> !c (swapped)
    let ine_ft = raw(&mut b, Op::INotEqual, bool_, &[s01, zero_u]); // -> !c
    let ieq_tt = raw(&mut b, Op::IEqual, bool_, &[s11, one_u]); // -> true
    let ieq_ff = raw(&mut b, Op::IEqual, bool_, &[s12, zero_u]); // -> false

    // LogicalNot: double negation, const fold, int relop inversion, float relop untouched.
    let n_c = raw(&mut b, Op::LogicalNot, bool_, &[c]);
    let nn_c = raw(&mut b, Op::LogicalNot, bool_, &[n_c]); // -> c
    let n_true = raw(&mut b, Op::LogicalNot, bool_, &[t_b]); // -> false
    let slt_xy = b.slt(bool_, xs, ys);
    let n_slt = raw(&mut b, Op::LogicalNot, bool_, &[slt_xy]); // -> SGE
    let flt = b.ford_less_than(bool_, xf, yf);
    let n_flt = raw(&mut b, Op::LogicalNot, bool_, &[flt]); // MUST stay LogicalNot(FOrdLessThan)

    // LogicalAnd / LogicalOr identities.
    let and_t = raw(&mut b, Op::LogicalAnd, bool_, &[c, t_b]); // -> c
    let and_f = raw(&mut b, Op::LogicalAnd, bool_, &[c, f_b]); // -> false
    let and_neg = raw(&mut b, Op::LogicalAnd, bool_, &[c, n_c]); // -> false
    let or_t = raw(&mut b, Op::LogicalOr, bool_, &[c, t_b]); // -> true
    let or_f = raw(&mut b, Op::LogicalOr, bool_, &[f_b, d]); // -> d
    let or_neg = raw(&mut b, Op::LogicalOr, bool_, &[n_c, c]); // -> true

    // OpSelect simplifications (same-arg, const-cond, bool arms, not-cond swap, nested).
    let sel_same = raw(&mut b, Op::Select, u32_, &[c, x, x]); // -> x
    let sel_ct = raw(&mut b, Op::Select, u32_, &[t_b, x, y]); // -> x
    let sel_cf = raw(&mut b, Op::Select, u32_, &[f_b, x, y]); // -> y
    let sel_tf = raw(&mut b, Op::Select, bool_, &[c, t_b, f_b]); // -> c
    let sel_ft = raw(&mut b, Op::Select, bool_, &[c, f_b, t_b]); // -> !c
    let sel_tb = raw(&mut b, Op::Select, bool_, &[c, t_b, d]); // -> c || d
    let sel_af = raw(&mut b, Op::Select, bool_, &[c, d, f_b]); // -> c && d
    let sel_nc = raw(&mut b, Op::Select, u32_, &[n_c, x, y]); // -> select(c, y, x)
    let sel_in = raw(&mut b, Op::Select, u32_, &[c, x, y]);
    let sel_nest = raw(&mut b, Op::Select, u32_, &[c, sel_in, all_u]); // -> select(c, x, all_u)

    // Unsigned cmp identities.
    let eq_xx = raw(&mut b, Op::IEqual, bool_, &[x, x]); // -> true
    let ult_x0 = raw(&mut b, Op::ULessThan, bool_, &[x, zero_u]); // -> false
    let uge_x0 = raw(&mut b, Op::UGreaterThanEqual, bool_, &[x, zero_u]); // -> true

    // Bitwise / integer identities.
    let and_m1 = raw(&mut b, Op::BitwiseAnd, u32_, &[x, m1]);
    let and_m1_sub = raw(&mut b, Op::BitwiseAnd, u32_, &[and_m1, m_sub]); // -> x & m_sub
    let and_sub = raw(&mut b, Op::BitwiseAnd, u32_, &[x, m_sub]);
    let and_sub_m1 = raw(&mut b, Op::BitwiseAnd, u32_, &[and_sub, m1]); // -> x & m_sub
    let and_all = raw(&mut b, Op::BitwiseAnd, u32_, &[x, all_u]); // -> x
    let or_zero = raw(&mut b, Op::BitwiseOr, u32_, &[x, zero_u]); // -> x
    let or_all = raw(&mut b, Op::BitwiseOr, u32_, &[x, all_u]); // -> all_u
    let xor_xx = raw(&mut b, Op::BitwiseXor, u32_, &[x, x]); // -> 0
    let not_x = raw(&mut b, Op::Not, u32_, &[x]);
    let not_not_x = raw(&mut b, Op::Not, u32_, &[not_x]); // -> x
    let add_0 = raw(&mut b, Op::IAdd, u32_, &[x, zero_u]); // -> x
    let sub_0 = raw(&mut b, Op::ISub, u32_, &[x, zero_u]); // -> x
    let sub_xx = raw(&mut b, Op::ISub, u32_, &[xs, xs]); // -> 0
    let mul_1 = raw(&mut b, Op::IMul, u32_, &[x, one_u]); // -> x
    let mul_0 = raw(&mut b, Op::IMul, u32_, &[x, zero_u]); // -> 0
    let shl_0 = raw(&mut b, Op::ShiftLeftLogical, u32_, &[x, zero_u]); // -> x
    let lshr_0 = raw(&mut b, Op::ShiftRightLogical, u32_, &[x, zero_u]); // -> x
    let ashr_0 = raw(&mut b, Op::ShiftRightArithmetic, i32_, &[xs, z_i]); // -> xs
    let _ = m2;

    // Decorated op must survive untouched.
    let dec_not = raw(&mut b, Op::Not, u32_, &[not_x]);
    b.decorate(dec_not, Decoration::RelaxedPrecision, &[]);

    let bool_vals = [
        ieq_tf, ieq_ft, ine_ft, ieq_tt, ieq_ff, nn_c, n_true, n_slt, n_flt,
        and_t, and_f, and_neg, or_t, or_f, or_neg, sel_tf, sel_ft, sel_tb, sel_af,
        eq_xx, ult_x0, uge_x0,
    ];
    let mut outs: Vec<Id> = bool_vals.into_iter().map(|v| b2u(&mut b, u32_, one_u, zero_u, v)).collect();
    outs.extend([
        sel_same, sel_ct, sel_cf, sel_nc, sel_nest,
        and_m1_sub, and_sub_m1, and_all, or_zero, or_all, xor_xx, not_not_x,
        add_0, sub_0, b.bitcast(u32_, sub_xx), mul_1, mul_0, shl_0, lshr_0,
        b.bitcast(u32_, ashr_0), dec_not,
    ]);
    store_outputs(&mut b, u64_, u32_, out_base, &outs);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let after = bool_select_opt::run(&before).expect("bool_select_opt should simplify");
    validate(&after);

    assert!(count_op(&after, Op::INotEqual) < count_op(&before, Op::INotEqual));
    assert!(count_op(&after, Op::IEqual) < count_op(&before, Op::IEqual));
    assert!(count_op(&after, Op::SGreaterThanEqual) == 1, "LogicalNot(SLt) -> SGE");
    assert!(count_op(&after, Op::Not) == 2, "only not_x + decorated dec_not remain");
    assert!(count_op(&after, Op::FOrdLessThan) == 1, "float relop must not be inverted");
    assert!(count_op(&after, Op::ShiftLeftLogical) == 0);
    assert!(count_op(&after, Op::ShiftRightLogical) == 0);
    assert!(count_op(&after, Op::ShiftRightArithmetic) == 0);
    assert!(count_op(&after, Op::IMul) == 0);

    let out_addr = 0x2000_0000u64;
    let edges = [0u32, 1, 0x000f_00ff, 0x7fff_ffff, 0x8000_0000, u32::MAX, 0x7fc0_1234];
    for &xv in &edges {
        for &yv in &edges {
            let run = |m: &[u8]| {
                let mut h = BufHooks::new(vec![u64::from(xv), u64::from(yv), out_addr]);
                h.mapped.push((out_addr, out_addr + (outs.len() as u64) * 4));
                sim::run_hooked(m, &[], &mut h);
                h.read_words(out_addr, outs.len())
            };
            assert_eq!(run(&after), run(&before), "mismatch x={xv:#x} y={yv:#x}");
        }
    }
}

#[test]
fn cse_pure_dom_expands_int_input_and_preserves_local_idx() {
    let mut b = Builder::new();
    let (void, bool_, u32_, _i32_, u64_, arr_u64, sb_var, main_id) = sb_header(&mut b);
    let li_var = b.variable(u32_, StorageClass::Input, None);
    b.decorate(li_var, Decoration::BuiltIn, &[29]); // LocalInvocationIndex
    let v3u = b.vector(u32_, 3);
    let wi_var = b.variable(v3u, StorageClass::Input, None);
    b.decorate(wi_var, Decoration::BuiltIn, &[26]); // WorkgroupId (v3u32 immutable Input)
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[li_var, wi_var]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);

    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let x = b.uconvert(u32_, x_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let c32 = b.constant_u32(32);
    let c0 = b.constant_u32(0);

    let li0 = b.load(u32_, li_var);
    let wi0_v = b.load(v3u, wi_var);
    let wi0 = b.composite_extract(u32_, wi0_v, 0);
    let m0 = b.bitwise_and(u32_, li0, c32);
    let eq0 = b.iequal(bool_, m0, c0);
    let add0 = b.iadd(u32_, x, wi0);
    let sel0 = raw(&mut b, Op::Select, u32_, &[eq0, add0, x]);

    // Branch to dominated child so Builder::finish doesn't dedup same-block ops.
    let child_lbl = b.reserve_label().label;
    let child = b.at(child_lbl);
    b.branch(child);
    b.label(child_lbl);

    let li1 = b.load(u32_, li_var);
    let wi1_v = b.load(v3u, wi_var);
    let wi1 = b.composite_extract(u32_, wi1_v, 0);
    let m1 = b.bitwise_and(u32_, li1, c32);
    let eq1 = b.iequal(bool_, m1, c0);
    let add1 = b.iadd(u32_, x, wi1);
    let sel1 = raw(&mut b, Op::Select, u32_, &[eq1, add1, x]);

    store_outputs(&mut b, u64_, u32_, out_base, &[sel0, sel1, add0, add1, wi0, wi1]);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let base_loads = count_op(&before, Op::Load);
    assert_eq!(count_op(&before, Op::BitwiseAnd), 2);
    assert_eq!(count_op(&before, Op::IEqual), 2);
    assert_eq!(count_op(&before, Op::Select), 2);

    // preserve_local_idx=true keeps LocalInvocationIndex loads/masks/IEq intact,
    // while still CSE-ing non-LocalInvocationIndex Input load (wi) and IAdd.
    let kept = cse_pure_dom_mode(&before, true).expect("should CSE wi and add");
    validate(&kept);
    assert_eq!(count_op(&kept, Op::Load), base_loads - 1, "only wi1 CSE'd");
    assert_eq!(count_op(&kept, Op::BitwiseAnd), 2, "li mask kept for lane_batch");
    assert_eq!(count_op(&kept, Op::IEqual), 2, "li eq kept for lane_batch");

    // preserve_local_idx=false finishes CSE of li, mask, eq, and select.
    let full = cse_pure_dom(&kept).expect("should finish CSE without preserve_local_idx");
    validate(&full);
    assert_eq!(count_op(&full, Op::Load), base_loads - 2, "both li1 and wi1 CSE'd");
    assert_eq!(count_op(&full, Op::BitwiseAnd), 1);
    assert_eq!(count_op(&full, Op::IEqual), 1);
    assert_eq!(count_op(&full, Op::Select), 1);
}

fn build_aligned_dyn_module(coff1: u32) -> Vec<u8> {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id) = sb_header(&mut b);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let entry = f.entry.label;

    let base_u64 = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let len_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let reach_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let off_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 3);
    let view_len = b.uconvert(u32_, len_raw);
    let reach = b.uconvert(u32_, reach_raw);
    let base_off = b.uconvert(u32_, off_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 4);

    let z_u32 = b.constant_u32(0);
    let z_i32 = b.constant_i32(0);
    let cw = b.constant_u32(4);
    let mask = b.constant_u32(0xffff_fffc);
    let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);

    let mut cur_blk = b.at(entry);
    let mut phis = Vec::new();
    for coff in [0u32, coff1] {
        let off = if coff == 0 {
            base_off
        } else {
            let c = b.constant_u32(coff);
            b.iadd(u32_, base_off, c)
        };
        let lt_len = b.ult(bool_, off, view_len);
        let eff = b.select(u32_, lt_len, reach, z_u32);
        let c2 = b.ule(bool_, off, eff);
        let rem = b.isub(u32_, eff, off);
        let c3 = b.uge(bool_, rem, cw);
        let ok = b.logical_and(bool_, c2, c3);

        let t_lbl = b.reserve_label().label;
        let m_lbl = b.reserve_label().label;
        let (tb, mb) = (b.at(t_lbl), b.at(m_lbl));
        b.selection_merge(mb, 0);
        b.branch_conditional(ok, tb, mb);

        b.label(t_lbl);
        let masked = b.bitwise_and(u32_, off, mask);
        let off64 = b.uconvert(u64_, masked);
        let addr = b.iadd(u64_, base_u64, off64);
        let ptr = b.convert_u_to_ptr(ptr_ty, addr);
        let loaded = b.load_aligned(i32_, ptr, 4);
        b.branch(mb);

        b.label(mb.label);
        let phi = b.phi(i32_, &[(loaded, tb), (z_i32, cur_blk)]);
        cur_blk = mb;
        phis.push(phi);
    }
    let outs: Vec<Id> = phis.into_iter().map(|p| b.bitcast(u32_, p)).collect();
    store_outputs(&mut b, u64_, u32_, out_base, &outs);
    b.return_void();
    b.end_function(f);
    b.finish()
}

#[test]
fn guard_dyn_coalesce_aligned_mask_and_rejects_unaligned_coff() {
    // Unaligned coff=2 under mask=0xfffffffc must NOT coalesce.
    let unaligned = build_aligned_dyn_module(2);
    validate(&unaligned);
    assert!(
        coalesce_dynamic_base(&unaligned).is_none(),
        "coff=2 with align_mask=0xfffffffc must be rejected"
    );

    // Aligned coff=4 under mask=0xfffffffc coalesces with exact bit equivalence.
    let before = build_aligned_dyn_module(4);
    validate(&before);
    let after = coalesce_dynamic_base(&before).expect("should coalesce aligned-mask chain");
    validate(&after);
    assert!(count_op(&after, Op::BitwiseAnd) >= 3, "fast path + 2 slow path masks");
    assert!(count_op(&after, Op::BranchConditional) > count_op(&before, Op::BranchConditional));

    let data: Vec<u32> = (0..16).map(|i| 0xa500_0000 + i * 0x111).collect();
    let base_addr = 0x1000_0000u64;
    let out_addr = 0x2000_0000u64;
    for &(len, reach) in &[(0u32, 0u32), (8, 8), (12, 12), (16, 16), (12, 8)] {
        for &off in &[0u32, 1, 2, 3, 4, 5, 7, 8, u32::MAX] {
            let run = |m: &[u8]| {
                let mut h = BufHooks::new(vec![
                    base_addr,
                    u64::from(len),
                    u64::from(reach),
                    u64::from(off),
                    out_addr,
                ]);
                h.map_words(base_addr, &data, u64::from(reach));
                h.mapped.push((out_addr, out_addr + 8));
                sim::run_hooked(m, &[], &mut h);
                h.read_words(out_addr, 2)
            };
            assert_eq!(
                run(&after),
                run(&before),
                "mismatch len={len} reach={reach} off={off}"
            );
        }
    }
}

#[test]
fn bool_select_opt_wave10_rules_and_name_hygiene() {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id) = sb_header(&mut b);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);

    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let y_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let x = b.uconvert(u32_, x_raw);
    let y = b.uconvert(u32_, y_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);

    let z = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let c4 = b.constant_u32(4);
    let c8 = b.constant_u32(8);
    let m1 = b.constant_u32(0x00ff);
    let m2 = b.constant_u32(0xff00);
    let m_hi = b.constant_u32(0xffff_ff00);
    let m_lo = b.constant_u32(0x0000_00ff);
    let zi = b.constant_i32(0);
    let c8i = b.constant_i32(8);
    let c4i = b.constant_i32(4);
    let xs = b.bitcast(i32_, x);

    let p = b.ult(bool_, x, y);
    let q = b.ugt(bool_, x, y);
    let np = raw(&mut b, Op::LogicalNot, bool_, &[p]);

    // Attach OpName to a value that bool_select_opt will alias away.
    let drop_me = raw(&mut b, Op::IAdd, u32_, &[x, z]);
    b.name(drop_me, "dead_add_zero");

    // LogicalAnd / LogicalOr absorption & idempotence.
    let pq = raw(&mut b, Op::LogicalAnd, bool_, &[p, q]);
    let absorb_or = raw(&mut b, Op::LogicalOr, bool_, &[pq, p]); // -> p
    let p_or_q = raw(&mut b, Op::LogicalOr, bool_, &[p, q]);
    let absorb_and = raw(&mut b, Op::LogicalAnd, bool_, &[p_or_q, p]); // -> p
    let idem_and = raw(&mut b, Op::LogicalAnd, bool_, &[pq, p]); // -> pq
    let idem_or = raw(&mut b, Op::LogicalOr, bool_, &[p_or_q, p]); // -> p_or_q

    // Nested constant-arm select compared against constant.
    let ns_in1 = raw(&mut b, Op::Select, u32_, &[q, c1, z]);
    let ns_out1 = raw(&mut b, Op::Select, u32_, &[p, ns_in1, z]);
    let cmp_ns_and = raw(&mut b, Op::INotEqual, bool_, &[ns_out1, z]); // -> p && q

    let ns_in2 = raw(&mut b, Op::Select, u32_, &[q, c1, z]);
    let ns_out2 = raw(&mut b, Op::Select, u32_, &[p, c1, ns_in2]);
    let cmp_ns_or = raw(&mut b, Op::IEqual, bool_, &[ns_out2, c1]); // -> p || q

    // Single-use single-const select compared against constant.
    let s1c = raw(&mut b, Op::Select, u32_, &[p, x, z]);
    let cmp_s1c = raw(&mut b, Op::INotEqual, bool_, &[s1c, z]); // -> p && (x != 0)

    // Single-use nested select collapsing.
    let nsel_in = raw(&mut b, Op::Select, u32_, &[q, x, y]);
    let nsel_t = raw(&mut b, Op::Select, u32_, &[p, nsel_in, y]); // -> select(p && q, x, y)
    let nsel_in2 = raw(&mut b, Op::Select, u32_, &[q, x, y]);
    let nsel_f = raw(&mut b, Op::Select, u32_, &[p, x, nsel_in2]); // -> select(p || q, x, y)

    // Distribute unary/binary ops into single-use OpSelect(p, k1, k2).
    let sel_not_in = raw(&mut b, Op::Select, u32_, &[p, c1, c2]);
    let not_sel = raw(&mut b, Op::Not, u32_, &[sel_not_in]);
    let sel_add_in = raw(&mut b, Op::Select, u32_, &[p, c1, c2]);
    let add_sel = raw(&mut b, Op::IAdd, u32_, &[sel_add_in, c3]);
    let sel_and_in = raw(&mut b, Op::Select, u32_, &[p, m1, m2]);
    let and_sel = raw(&mut b, Op::BitwiseAnd, u32_, &[sel_and_in, m1]);

    // Bitwise absorption, complements, factoring, and IAdd reassociation.
    let not_x = raw(&mut b, Op::Not, u32_, &[x]);
    let and_compl = raw(&mut b, Op::BitwiseAnd, u32_, &[x, not_x]); // -> 0
    let or_compl = raw(&mut b, Op::BitwiseOr, u32_, &[x, not_x]); // -> u32::MAX
    let xor_compl = raw(&mut b, Op::BitwiseXor, u32_, &[x, not_x]); // -> u32::MAX
    let or_and_sub = {
        let t = raw(&mut b, Op::BitwiseAnd, u32_, &[x, m_lo]);
        raw(&mut b, Op::BitwiseOr, u32_, &[t, m_hi]) // -> x | m_hi
    };
    let and_or_sub = {
        let t = raw(&mut b, Op::BitwiseOr, u32_, &[x, m_hi]);
        raw(&mut b, Op::BitwiseAnd, u32_, &[t, m_lo]) // -> x & m_lo
    };
    let or_and_fact = {
        let a = raw(&mut b, Op::BitwiseAnd, u32_, &[x, m1]);
        let bb = raw(&mut b, Op::BitwiseAnd, u32_, &[x, m2]);
        raw(&mut b, Op::BitwiseOr, u32_, &[a, bb]) // -> x & (m1 | m2)
    };
    let add_add = {
        let t = raw(&mut b, Op::IAdd, u32_, &[x, c2]);
        raw(&mut b, Op::IAdd, u32_, &[t, c3]) // -> x + 5
    };

    // Single-use (x >>u off) & mask -> BitFieldUExtract, shift chains -> BitField*Extract / And.
    let bfe_u = {
        let sh = raw(&mut b, Op::ShiftRightLogical, u32_, &[x, c4]);
        raw(&mut b, Op::BitwiseAnd, u32_, &[sh, m1]) // -> BFE_U(x, 4, 8)
    };
    let shl_lshr_eq = {
        let sh = raw(&mut b, Op::ShiftLeftLogical, u32_, &[x, c8]);
        raw(&mut b, Op::ShiftRightLogical, u32_, &[sh, c8]) // -> x & 0x00ff_ffff
    };
    let shl_lshr_gt = {
        let sh = raw(&mut b, Op::ShiftLeftLogical, u32_, &[x, c4]);
        raw(&mut b, Op::ShiftRightLogical, u32_, &[sh, c8]) // -> BFE_U(x, 4, 24)
    };
    let shl_ashr = {
        let sh = raw(&mut b, Op::ShiftLeftLogical, i32_, &[xs, c4i]);
        raw(&mut b, Op::ShiftRightArithmetic, i32_, &[sh, c8i]) // -> BFE_S(xs, 4, 24)
    };
    let lshr_shl_eq = {
        let sh = raw(&mut b, Op::ShiftRightLogical, u32_, &[x, c8]);
        raw(&mut b, Op::ShiftLeftLogical, u32_, &[sh, c8]) // -> x & 0xffff_ff00
    };
    let _ = zi;

    // OpBranchConditional(OpLogicalNot(p), t_lbl, f_lbl) -> OpBranchConditional(p, f_lbl, t_lbl).
    let t_lbl = b.reserve_label().label;
    let f_lbl = b.reserve_label().label;
    let m_lbl = b.reserve_label().label;
    let (tb, fb, mb) = (b.at(t_lbl), b.at(f_lbl), b.at(m_lbl));
    b.selection_merge(mb, 0);
    b.branch_conditional(np, tb, fb);
    b.label(t_lbl);
    b.branch(mb);
    b.label(f_lbl);
    b.branch(mb);
    b.label(m_lbl);
    let br_phi = b.phi(u32_, &[(c1, tb), (c2, fb)]);

    let mut outs: Vec<Id> = [
        absorb_or, absorb_and, idem_and, idem_or, cmp_ns_and, cmp_ns_or, cmp_s1c,
    ]
    .into_iter()
    .map(|v| b2u(&mut b, u32_, c1, z, v))
    .collect();
    outs.extend([
        drop_me,
        nsel_t,
        nsel_f,
        not_sel,
        add_sel,
        and_sel,
        and_compl,
        or_compl,
        xor_compl,
        or_and_sub,
        and_or_sub,
        or_and_fact,
        add_add,
        bfe_u,
        shl_lshr_eq,
        shl_lshr_gt,
        b.bitcast(u32_, shl_ashr),
        lshr_shl_eq,
        br_phi,
    ]);
    store_outputs(&mut b, u64_, u32_, out_base, &outs);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let after = bool_select_opt::run(&before).expect("wave10 bool_select_opt should simplify");
    validate(&after);
    let cleaned = super::guard_coalesce::pure_dce(&after).unwrap_or_else(|| after.clone());
    validate(&cleaned);

    assert_eq!(count_op(&cleaned, Op::BitFieldUExtract), 2, "shr+and and shl+lshr -> BFE_U");
    assert_eq!(count_op(&cleaned, Op::BitFieldSExtract), 1, "shl+ashr -> BFE_S");
    assert_eq!(count_op(&cleaned, Op::ShiftLeftLogical), 0);
    assert_eq!(count_op(&cleaned, Op::ShiftRightLogical), 0);
    assert_eq!(count_op(&cleaned, Op::ShiftRightArithmetic), 0);
    let parsed_after = parse(&after).expect("parse");
    let br_cond = parsed_after
        .iter()
        .find(|i| i.op == Op::BranchConditional as u32)
        .expect("branch conditional")
        .operands[0];
    assert!(
        !parsed_after
            .iter()
            .any(|i| i.op == Op::LogicalNot as u32 && i.operands.get(1).copied() == Some(br_cond)),
        "OpBranchConditional(OpLogicalNot(p), t, f) must swap to p"
    );
    assert!(
        count_op(&after, Op::Name) < count_op(&before, Op::Name),
        "OpName targeting aliased drop_me must be stripped"
    );

    let out_addr = 0x2000_0000u64;
    let edges = [0u32, 1, 0x1234_5678, 0x7fff_ffff, 0x8000_0000, 0xdead_beef, u32::MAX];
    for &xv in &edges {
        for &yv in &edges {
            let run = |m: &[u8]| {
                let mut h = BufHooks::new(vec![u64::from(xv), u64::from(yv), out_addr]);
                h.mapped.push((out_addr, out_addr + (outs.len() as u64) * 4));
                sim::run_hooked(m, &[], &mut h);
                h.read_words(out_addr, outs.len())
            };
            assert_eq!(run(&after), run(&before), "mismatch x={xv:#x} y={yv:#x}");
        }
    }
}

#[test]
fn mask_select_words_combine_their_conditions() {
    let mut b = Builder::new();
    let (void, bool_, u32_, _i32, u64_, arr_u64, sb_var, main_id) = sb_header(&mut b);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let x = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let x = b.uconvert(u32_, x);
    let (zero, one, three, nine) = (b.constant_u32(0), b.constant_u32(1), b.constant_u32(3), b.constant_u32(9));
    let (p, q) = (b.ult(bool_, x, three), b.ult(bool_, nine, x));
    let mask = |b: &mut Builder, c| b.select(u32_, c, one, zero);
    let (a0, a1) = (mask(&mut b, p), mask(&mut b, q));
    let and = b.bitwise_and(u32_, a0, a1);
    let r = b.ult(bool_, x, nine);
    let s = b.ult(bool_, three, x);
    let (o0, o1) = (mask(&mut b, r), mask(&mut b, s));
    let or = b.bitwise_or(u32_, o0, o1);
    store_outputs(&mut b, u64_, u32_, out_base, &[and, or]);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let after = bool_select_opt::run(&before).expect("mask selects should combine");
    let after = super::guard_coalesce::pure_dce(&after).unwrap_or(after);
    validate(&after);
    assert_eq!(count_op(&after, Op::BitwiseAnd) + count_op(&after, Op::BitwiseOr), 0);
    for x in [0u32, 2, 3, 9, 10, u32::MAX] {
        let run = |m: &[u8]| {
            let mut h = BufHooks::new(vec![u64::from(x), 0x2000_0000]);
            h.mapped.push((0x2000_0000, 0x2000_0008));
            sim::run_hooked(m, &[], &mut h);
            h.read_words(0x2000_0000, 2)
        };
        assert_eq!(run(&after), run(&before), "x={x}");
    }
}
