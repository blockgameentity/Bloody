//! Unit tests for `scalar_opt`, expanded `cse_pure_dom`, and pure GLSL `OpExtInst` DCE.

use std::collections::BTreeMap;

use victory_spirv::builder::{Builder, Function};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;
use victory_spirv::Id;

use super::guard_coalesce::{self, pure_dce};
use super::guard_view_opt::cse_pure_dom;
use super::scalar_opt;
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
    u32_: Id,
    #[allow(dead_code)] i32_: Id,
    u64_: Id,
    v2u32: Id,
    sb_var: Id,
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
    let u64_ = b.int(64, false);
    let v2u32 = b.vector(u32_, 2);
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
    Ctx { bool_, u32_, i32_, u64_, v2u32, sb_var, func, entry }
}

fn finish_compute(mut b: Builder, ctx: Ctx) -> Vec<u8> {
    b.module.op(Op::Return, None, None, &[]);
    b.end_function(ctx.func);
    b.module.finish()
}

fn load_slot(b: &mut Builder, ctx: &Ctx, idx: u32) -> Id {
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, ctx.u64_);
    let z = b.constant_u32(0);
    let i = b.constant_u32(idx);
    let ptr = b.access_chain(ptr_u64, ctx.sb_var, &[z, i]);
    let v = b.load(ctx.u64_, ptr);
    b.uconvert(ctx.u32_, v)
}

fn load_out_base(b: &mut Builder, ctx: &Ctx, slot: u32) -> Id {
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, ctx.u64_);
    let z = b.constant_u32(0);
    let i = b.constant_u32(slot);
    let ptr = b.access_chain(ptr_u64, ctx.sb_var, &[z, i]);
    b.load(ctx.u64_, ptr)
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

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.module.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn raw_lit(b: &mut Builder, op: Op, ty: Id, args: &[u32]) -> Id {
    let id = b.module.id();
    b.module.op(op, Some(ty), Some(id), args);
    id
}

fn validate(spv: &[u8]) {
    let res = crate::validate::validate(spv);
    let reason = res.reason();
    assert!(reason.is_none(), "spirv-val failed: {reason:?}");
}

fn op_count(spv: &[u8], op: Op) -> usize {
    parse(spv).expect("parse").iter().filter(|i| i.op == op as u32).count()
}

fn run_cascade(spv: &[u8]) -> Vec<u8> {
    let mut out = spv.to_vec();
    guard_coalesce::force(Some(true));
    scalar_opt::apply(&mut out);
    guard_coalesce::force(None);
    out
}

fn run_spv(spv: &[u8], inputs: &[u32], out_slots: usize) -> Vec<u32> {
    const OUT_BASE: u64 = 0x2000;
    let mut storage: Vec<u64> = inputs.iter().map(|&v| u64::from(v)).collect();
    storage.push(OUT_BASE);
    let mut h = BufHooks::new(storage);
    let _ = sim::run_hooked(spv, &[], &mut h);
    (0..out_slots).map(|i| h.read_u32(OUT_BASE + (i as u64) * 4)).collect()
}

fn assert_equiv(orig: &[u8], opt: &[u8], inputs: &[u32], out_slots: usize) {
    validate(orig);
    validate(opt);
    assert_eq!(
        run_spv(orig, inputs, out_slots),
        run_spv(opt, inputs, out_slots),
        "semantic mismatch for inputs {inputs:?}"
    );
}

#[test]
fn composite_extract_construct_const_null_and_shuffle() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x = load_slot(&mut b, &ctx, 0);
    let y = load_slot(&mut b, &ctx, 1);
    let out_base = load_out_base(&mut b, &ctx, 2);
    let c0 = b.constant_u32(10);
    let c1 = b.constant_u32(20);
    let cc = raw(&mut b, Op::CompositeConstruct, ctx.v2u32, &[x, y]);
    let e0 = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[cc.0, 0]);
    let e1 = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[cc.0, 1]);

    // ConstantComposite extract.
    let kvec = b.constant_composite(ctx.v2u32, &[c0, c1]);
    let ek = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[kvec.0, 1]);

    // ConstantNull extract.
    let nvec = b.null_constant(ctx.v2u32);
    let en = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[nvec.0, 0]);

    // VectorShuffle extract (selects lane 2 -> kvec[0]).
    let sh = raw_lit(&mut b, Op::VectorShuffle, ctx.v2u32, &[cc.0, kvec.0, 2, 1]);
    let es = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[sh.0, 0]);

    // Identity reconstruct: construct(extract(cc, 0), extract(cc, 1)) -> cc.
    let re = raw(&mut b, Op::CompositeConstruct, ctx.v2u32, &[e0, e1]);
    let er = raw_lit(&mut b, Op::CompositeExtract, ctx.u32_, &[re.0, 1]);

    let s1 = raw(&mut b, Op::IAdd, ctx.u32_, &[e0, ek]);
    let s2 = raw(&mut b, Op::IAdd, ctx.u32_, &[en, es]);
    let s3 = raw(&mut b, Op::IAdd, ctx.u32_, &[s1, s2]);
    let out = raw(&mut b, Op::IAdd, ctx.u32_, &[s3, er]);
    store_out(&mut b, &ctx, out_base, 0, out);

    let orig = finish_compute(b, ctx);
    let opt = run_cascade(&orig);
    assert_eq!(op_count(&opt, Op::CompositeExtract), 0);
    assert_eq!(op_count(&opt, Op::CompositeConstruct), 0);
    assert_eq!(op_count(&opt, Op::VectorShuffle), 0);
    assert_equiv(&orig, &opt, &[0x1234_5678, 0xdead_beef], 1);
}

#[test]
fn const_fold_u32_u64_bitfield_and_relops() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let out_base = load_out_base(&mut b, &ctx, 0);
    let k12 = b.constant_u32(12);
    let k3 = b.constant_u32(3);
    let k0 = b.constant_u32(0);
    let k8 = b.constant_u32(8);
    let k_big = b.constant_u32(0x1234_5678);

    let add = raw(&mut b, Op::IAdd, ctx.u32_, &[k12, k3]);
    let shl = raw(&mut b, Op::ShiftLeftLogical, ctx.u32_, &[add, k3]);
    let bfu = raw(&mut b, Op::BitFieldUExtract, ctx.u32_, &[k_big, k8, k8]);
    let bfs = raw(&mut b, Op::BitFieldSExtract, ctx.u32_, &[k_big, k8, k8]);
    let bfi = raw(&mut b, Op::BitFieldInsert, ctx.u32_, &[k_big, k12, k0, k8]);
    let br = raw(&mut b, Op::BitReverse, ctx.u32_, &[k12]);
    let bc = raw(&mut b, Op::BitCount, ctx.u32_, &[k_big]);

    let u64_a = raw(&mut b, Op::UConvert, ctx.u64_, &[k12]);
    let u64_b = b.constant_u64(100);
    let u64_sum = raw(&mut b, Op::IAdd, ctx.u64_, &[u64_a, u64_b]);
    let back32 = raw(&mut b, Op::UConvert, ctx.u32_, &[u64_sum]);

    let i_neg = b.constant_i32(-5);
    let i_pos = b.constant_i32(7);
    let slt = raw(&mut b, Op::SLessThan, ctx.bool_, &[i_neg, i_pos]);
    let eq_f = raw(&mut b, Op::IEqual, ctx.bool_, &[k0, k3]);

    let s1 = raw(&mut b, Op::IAdd, ctx.u32_, &[shl, bfu]);
    let s2 = raw(&mut b, Op::IAdd, ctx.u32_, &[bfs, bfi]);
    let s3 = raw(&mut b, Op::IAdd, ctx.u32_, &[br, bc]);
    let s4 = raw(&mut b, Op::IAdd, ctx.u32_, &[s1, s2]);
    let s5 = raw(&mut b, Op::IAdd, ctx.u32_, &[s3, back32]);
    let s6 = raw(&mut b, Op::IAdd, ctx.u32_, &[s4, s5]);
    let sel = raw(&mut b, Op::Select, ctx.u32_, &[slt, s6, k0]);
    let sel2 = raw(&mut b, Op::Select, ctx.u32_, &[eq_f, k3, sel]);
    store_out(&mut b, &ctx, out_base, 0, sel2);

    let orig = finish_compute(b, ctx);
    let opt = run_cascade(&orig);
    assert_eq!(op_count(&opt, Op::IAdd), 0);
    assert_eq!(op_count(&opt, Op::ShiftLeftLogical), 0);
    assert_eq!(op_count(&opt, Op::BitFieldUExtract), 0);
    assert_eq!(op_count(&opt, Op::BitFieldSExtract), 0);
    assert_eq!(op_count(&opt, Op::BitFieldInsert), 0);
    assert_eq!(op_count(&opt, Op::BitReverse), 0);
    assert_eq!(op_count(&opt, Op::BitCount), 0);
    assert_eq!(op_count(&opt, Op::UConvert), 0);
    assert_eq!(op_count(&opt, Op::SLessThan), 0);
    assert_eq!(op_count(&opt, Op::IEqual), 0);
    assert_eq!(op_count(&opt, Op::Select), 0);
    validate(&orig);
    validate(&opt);
    let add_v = 12u32.wrapping_add(3);
    let shl_v = add_v << 3;
    let bfu_v = (0x1234_5678u32 >> 8) & 0xff;
    let bfs_v = (((0x1234_5678u32 << 16) as i32) >> 24) as u32;
    let bfi_v = (0x1234_5678u32 & !0xff) | 12;
    let br_v = 12u32.reverse_bits();
    let bc_v = 0x1234_5678u32.count_ones();
    let back32_v = (12u64 + 100u64) as u32;
    let expected = shl_v
        .wrapping_add(bfu_v)
        .wrapping_add(bfs_v)
        .wrapping_add(bfi_v)
        .wrapping_add(br_v)
        .wrapping_add(bc_v)
        .wrapping_add(back32_v);
    assert_eq!(run_spv(&opt, &[], 1), vec![expected]);
}

#[test]
fn assoc_shift_mask_and_shl_shr_single_use() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);
    let c5 = b.constant_u32(5);
    let c7 = b.constant_u32(7);
    let c8 = b.constant_u32(8);
    let c4 = b.constant_u32(4);
    let c28 = b.constant_u32(28);
    let c0xf = b.constant_u32(0xf);
    let c_or1 = b.constant_u32(0x00f0);
    let c_or2 = b.constant_u32(0x0f00);

    let a1 = raw(&mut b, Op::IAdd, ctx.u32_, &[x, c5]);
    let a2 = raw(&mut b, Op::IAdd, ctx.u32_, &[a1, c7]);

    let o1 = raw(&mut b, Op::BitwiseOr, ctx.u32_, &[x, c_or1]);
    let o2 = raw(&mut b, Op::BitwiseOr, ctx.u32_, &[o1, c_or2]);

    let r1 = raw(&mut b, Op::ShiftRightLogical, ctx.u32_, &[x, c28]);
    let rm = raw(&mut b, Op::BitwiseAnd, ctx.u32_, &[r1, c0xf]);

    let l1 = raw(&mut b, Op::ShiftLeftLogical, ctx.u32_, &[x, c4]);
    let l2 = raw(&mut b, Op::ShiftLeftLogical, ctx.u32_, &[l1, c4]);

    let s1 = raw(&mut b, Op::ShiftLeftLogical, ctx.u32_, &[x, c8]);
    let s2 = raw(&mut b, Op::ShiftRightLogical, ctx.u32_, &[s1, c8]);

    let br1 = raw(&mut b, Op::BitReverse, ctx.u32_, &[x]);
    let br2 = raw(&mut b, Op::BitReverse, ctx.u32_, &[br1]);

    let t1 = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[a2, o2]);
    let t2 = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[rm, l2]);
    let t3 = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[s2, br2]);
    let t4 = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[t1, t2]);
    let out = raw(&mut b, Op::BitwiseXor, ctx.u32_, &[t4, t3]);
    store_out(&mut b, &ctx, out_base, 0, out);

    let orig = finish_compute(b, ctx);
    let opt = run_cascade(&orig);
    assert_eq!(op_count(&opt, Op::IAdd), 1);
    assert_eq!(op_count(&opt, Op::BitwiseOr), 1);
    assert_eq!(op_count(&opt, Op::BitwiseAnd), 1);
    assert_eq!(op_count(&opt, Op::ShiftLeftLogical), 1);
    assert_eq!(op_count(&opt, Op::ShiftRightLogical), 1);
    assert_eq!(op_count(&opt, Op::BitReverse), 0);
    for &inp in &[0u32, 1, 0x1234_5678, 0xffff_ffff, 0x8000_0001] {
        assert_equiv(&orig, &opt, &[inp], 1);
    }
}

#[test]
fn const_iequal_branch_cascade_and_trivial_phi() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c99 = b.constant_u32(99);
    let cond = raw(&mut b, Op::IEqual, ctx.bool_, &[c0, c1]);

    let then_l = b.id();
    let merge_l = b.id();
    b.module.op(Op::SelectionMerge, None, None, &[merge_l.0, 0]);
    b.module.op(Op::BranchConditional, None, None, &[cond.0, then_l.0, merge_l.0]);

    b.module.op(Op::Label, None, Some(then_l), &[]);
    store_out(&mut b, &ctx, out_base, 1, c99);
    b.module.op(Op::Branch, None, None, &[merge_l.0]);

    b.module.op(Op::Label, None, Some(merge_l), &[]);
    let phi = raw(&mut b, Op::Phi, ctx.u32_, &[x, ctx.entry, x, then_l]);
    store_out(&mut b, &ctx, out_base, 0, phi);

    let orig = finish_compute(b, ctx);
    let opt = run_cascade(&orig);
    assert_eq!(op_count(&opt, Op::BranchConditional), 0);
    assert_eq!(op_count(&opt, Op::Phi), 0);
    assert_equiv(&orig, &opt, &[0x4242_1337], 2);
}

#[test]
fn cse_pure_dom_dedups_bitreverse_construct_and_access_chain() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let x = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);
    let c0 = b.constant_i32(0);

    let br1 = raw(&mut b, Op::BitReverse, ctx.u32_, &[x]);
    let br2 = raw(&mut b, Op::BitReverse, ctx.u32_, &[x]);
    let sum = raw(&mut b, Op::IAdd, ctx.u32_, &[br1, br2]);

    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, ctx.u64_);
    let ac1 = raw(&mut b, Op::AccessChain, ptr_u64, &[ctx.sb_var, c0, c0]);
    let ac2 = raw(&mut b, Op::AccessChain, ptr_u64, &[ctx.sb_var, c0, c0]);
    let v1 = raw(&mut b, Op::Load, ctx.u64_, &[ac1]);
    let v2 = raw(&mut b, Op::Load, ctx.u64_, &[ac2]);
    let vsum = raw(&mut b, Op::IAdd, ctx.u64_, &[v1, v2]);
    let vlow = raw(&mut b, Op::UConvert, ctx.u32_, &[vsum]);
    let out = raw(&mut b, Op::IAdd, ctx.u32_, &[sum, vlow]);
    store_out(&mut b, &ctx, out_base, 0, out);

    let orig = finish_compute(b, ctx);
    let opt = cse_pure_dom(&orig).expect("should CSE BitReverse and AccessChain");
    assert_eq!(op_count(&opt, Op::BitReverse), 1);
    assert_eq!(op_count(&orig, Op::AccessChain), 4);
    assert_eq!(op_count(&opt, Op::AccessChain), 3);
    assert_equiv(&orig, &opt, &[0x0123_4567], 1);
}

#[test]
fn pure_dce_drops_dead_glsl_ext_inst() {
    let mut b = Builder::new();
    let ctx = begin_compute(&mut b);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let x = load_slot(&mut b, &ctx, 0);
    let out_base = load_out_base(&mut b, &ctx, 1);
    let _dead = raw_lit(&mut b, Op::ExtInst, ctx.u32_, &[glsl.0, 73, x.0]);
    store_out(&mut b, &ctx, out_base, 0, x);

    let orig = finish_compute(b, ctx);
    let opt = pure_dce(&orig).expect("should drop dead GLSL FindILsb");
    assert_eq!(op_count(&opt, Op::ExtInst), 0);
    assert_equiv(&orig, &opt, &[0x8877_6655], 1);
}
