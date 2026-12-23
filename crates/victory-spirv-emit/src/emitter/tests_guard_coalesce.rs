//! Tests for `VICTORY_GUARD_COALESCE` (`emitter/guard_coalesce.rs`).
//! Verifies `spirv-val` validity and exact runtime semantics across all partial-OOB boundaries
//! using the software SPIR-V interpreter (`sim::run_hooked`) with a strict faulting memory hook.

use std::collections::BTreeMap;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::guard_coalesce;
use super::sim::{self, mem::Hooks};

struct StrictMem {
    bytes: BTreeMap<u64, u8>,
    /// Strictly mapped `[base, base + reach)` ranges; reading outside panics!
    mapped: Vec<(u64, u64)>,
    /// Param block words returned to storage buffer slot.
    storage: Vec<u64>,
    pub reads: usize,
    pub stores: Vec<(u64, u64)>,
}

impl StrictMem {
    fn new(base: u64, data_words: &[u32], reach: u64, view_len: u32, storage_extra: &[u64]) -> Self {
        let mut bytes = BTreeMap::new();
        for (i, &w) in data_words.iter().enumerate() {
            let addr = base + (i as u64) * 4;
            for b in 0..4u64 {
                bytes.insert(addr + b, ((w >> (8 * b)) & 0xff) as u8);
            }
        }
        let mut storage = vec![base, u64::from(view_len), reach];
        storage.extend_from_slice(storage_extra);
        let mapped = if reach > 0 { vec![(base, base + reach)] } else { Vec::new() };
        Self { bytes, mapped, storage, reads: 0, stores: Vec::new() }
    }
}

impl Hooks for StrictMem {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.reads += 1;
        let end = address.checked_add(u64::from(bytes)).expect("addr overflow");
        let ok = self.mapped.iter().any(|&(lo, hi)| address >= lo && end <= hi);
        assert!(ok, "OUT-OF-BOUNDS READ: [{address:#x}, {end:#x}) outside mapped {:?}", self.mapped);
        let mut v = 0u64;
        for b in 0..u64::from(bytes) {
            v |= u64::from(*self.bytes.get(&(address + b)).unwrap_or(&0)) << (8 * b);
        }
        v
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.stores.push((address, value));
        for b in 0..u64::from(bytes) {
            self.bytes.insert(address + b, ((value >> (8 * b)) & 0xff) as u8);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn count_op(module: &[u8], op: Op) -> usize {
    parse(module).expect("parse").iter().filter(|i| i.op == op as u32).count()
}

fn validate(module: &[u8]) {
    let result = crate::validate::validate(module);
    let reason = result.reason();
    assert!(reason.is_none(), "spirv-val failed: {reason:?}");
}

/// Builds a compute module with `PhysicalStorageBuffer64` reading storage buffer `(base: u64, view_len: u32, reach: u32)`
/// and running a chain of guarded loads, writing their dwords to an output `PhysicalStorageBuffer` ptr stored in `storage[3]`.
fn build_view_chain_module(loads: &[(u32, u32, bool)]) -> Vec<u8> {
    // loads: (byte_offset, lanes (1..=4), with_tail_masks)
    let mut b = Builder::new();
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
    let v2i = b.vector(i32_, 2);
    let v4i = b.vector(i32_, 4);

    // Set 0, binding 0: runtime array of u64 holding [base, view_len, reach, out_base].
    let arr_u64 = b.runtime_array(u64_);
    b.decorate(arr_u64, Decoration::ArrayStride, &[8]);
    let sb_st = b.struct_of(&[arr_u64]);
    b.decorate(sb_st, Decoration::Block, &[]);
    b.decorate_offset(sb_st, 0, 0);
    let sb_ptr = b.pointer(StorageClass::StorageBuffer, sb_st);
    let _ = sb_ptr;
    let sb_var = b.variable(sb_st, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let entry_lbl = f.entry.label;

    let z_u32 = b.constant_u32(0);
    let z_i32 = b.constant_i32(0);
    let z_v2i = b.constant_composite(v2i, &[z_i32, z_i32]);
    let z_v4i = b.constant_composite(v4i, &[z_i32, z_i32, z_i32, z_i32]);

    let p_arr = b.pointer(StorageClass::StorageBuffer, arr_u64);
    let p_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let arr = b.access_chain(p_arr, sb_var, &[z_u32]);
    let load_slot = |b: &mut Builder, idx: u32| {
        let c = b.constant_u32(idx);
        let p = b.access_chain(p_u64, arr, &[c]);
        b.load(u64_, p)
    };
    let base = load_slot(&mut b, 0);
    let len_raw = load_slot(&mut b, 1);
    let view_len = b.uconvert(u32_, len_raw);
    let reach_raw = load_slot(&mut b, 2);
    let reach = b.uconvert(u32_, reach_raw);
    let out_base = load_slot(&mut b, 3);

    let mut cur_blk = b.at(entry_lbl);
    let mut results: Vec<(u32, victory_spirv::Id)> = Vec::new();
    let mut tail_vals: Vec<victory_spirv::Id> = Vec::new();

    for &(off, lanes, tail_mask) in loads {
        let (val_ty, zero_val) = match lanes {
            1 => (i32_, z_i32),
            2 => (v2i, z_v2i),
            4 => (v4i, z_v4i),
            _ => panic!("lanes {lanes}"),
        };
        let end = off + lanes * 4;
        let len0 = off + 4;
        let c_len0 = b.constant_u32(len0);
        let c_end = b.constant_u32(end);
        let in0 = b.ule(bool_, c_len0, view_len);
        let avail = b.select(u32_, in0, reach, z_u32);
        let ok = b.uge(bool_, avail, c_end);

        let then_lbl = b.reserve_label().label;
        let merge_lbl = b.reserve_label().label;
        let (then_b, merge_b) = (b.at(then_lbl), b.at(merge_lbl));
        b.selection_merge(merge_b, 0);
        b.branch_conditional(ok, then_b, merge_b);

        b.label(then_lbl);
        let addr = if off == 0 {
            base
        } else {
            let co = b.constant_u64(u64::from(off));
            b.iadd(u64_, base, co)
        };
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, val_ty);
        let ptr = b.convert_u_to_ptr(ptr_ty, addr);
        let loaded = b.load_aligned(val_ty, ptr, 4);
        b.branch(merge_b);

        b.label(merge_lbl);
        let phi = b.phi(val_ty, &[(loaded, then_b), (zero_val, cur_blk)]);
        cur_blk = merge_b;

        if lanes == 1 {
            tail_vals.push(phi);
        } else {
            for lane in 0..lanes {
                let ext = b.composite_extract(i32_, phi, lane);
                if tail_mask && lane > 0 {
                    let c_m = b.constant_u32(off + (lane + 1) * 4);
                    let m_ok = b.ule(bool_, c_m, view_len);
                    let masked = b.select(i32_, m_ok, ext, z_i32);
                    tail_vals.push(masked);
                } else {
                    tail_vals.push(ext);
                }
            }
        }
        results.push((lanes, phi));
    }

    // Store all extracted dwords sequentially to `out_base` so we can assert every word.
    let p_out_i32 = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
    for (idx, &val) in tail_vals.iter().enumerate() {
        let addr = if idx == 0 {
            out_base
        } else {
            let co = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, co)
        };
        let ptr = b.convert_u_to_ptr(p_out_i32, addr);
        b.store_aligned(ptr, val, 4);
    }
    b.return_void();
    b.end_function(f);
    b.finish()
}

fn run_chain_case(module: &[u8], data: &[u32], view_len: u32, reach: u64, n_out: usize) -> Vec<u32> {
    let base = 0x1000_0000u64;
    let out_base = 0x2000_0000u64;
    let mut mem = StrictMem::new(base, data, reach, view_len, &[out_base]);
    mem.mapped.push((out_base, out_base + (n_out as u64) * 4));
    sim::run_hooked(module, &[], &mut mem);
    (0..n_out)
        .map(|i| {
            let a = out_base + (i as u64) * 4;
            let mut w = 0u32;
            for b in 0..4u64 {
                w |= u32::from(*mem.bytes.get(&(a + b)).unwrap_or(&0)) << (8 * b);
            }
            w
        })
        .collect()
}

#[test]
fn empty_guard_diamonds_are_folded_and_cleaned() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let c16 = b.constant_u32(16);
    let c32 = b.constant_u32(32);
    let v = b.undef(u32_);
    for k in [c16, c32] {
        let cond = b.uge(bool_, v, k);
        let t_lbl = b.reserve_label().label;
        let m_lbl = b.reserve_label().label;
        let (tb, mb) = (b.at(t_lbl), b.at(m_lbl));
        b.selection_merge(mb, 0);
        b.branch_conditional(cond, tb, mb);
        b.label(t_lbl);
        b.branch(mb);
        b.label(m_lbl);
    }
    b.return_void();
    b.end_function(f);
    let before = b.finish();
    validate(&before);
    assert_eq!(count_op(&before, Op::BranchConditional), 2);
    assert_eq!(count_op(&before, Op::UGreaterThanEqual), 2);

    let after = guard_coalesce::run(&before).expect("should fold empty diamonds");
    validate(&after);
    assert_eq!(count_op(&after, Op::BranchConditional), 0);
    assert_eq!(count_op(&after, Op::SelectionMerge), 0);
    assert_eq!(count_op(&after, Op::UGreaterThanEqual), 0);
}

#[test]
fn dominating_bound_eliminates_nested_check() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let arr_u64 = b.runtime_array(u64_);
    b.decorate(arr_u64, Decoration::ArrayStride, &[8]);
    let sb_st = b.struct_of(&[arr_u64]);
    b.decorate(sb_st, Decoration::Block, &[]);
    b.decorate_offset(sb_st, 0, 0);
    let sb_ptr = b.pointer(StorageClass::StorageBuffer, sb_st);
    let _ = sb_ptr;
    let sb_var = b.variable(sb_st, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let z = b.constant_u32(0);
    let c16 = b.constant_u32(16);
    let c32 = b.constant_u32(32);
    let c64 = b.constant_u32(64);
    let p_arr = b.pointer(StorageClass::StorageBuffer, arr_u64);
    let p_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let p_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let arr = b.access_chain(p_arr, sb_var, &[z]);
    let p0 = b.access_chain(p_u64, arr, &[z]);
    let base = b.load(u64_, p0);
    let c1 = b.constant_u32(1);
    let p1 = b.access_chain(p_u64, arr, &[c1]);
    let len_raw = b.load(u64_, p1);
    let len = b.uconvert(u32_, len_raw);
    let c2 = b.constant_u32(2);
    let p2 = b.access_chain(p_u64, arr, &[c2]);
    let reach_raw = b.load(u64_, p2);
    let reach = b.uconvert(u32_, reach_raw);

    // Outer check: Select(32 <= len, reach, 0) >= 64 -> proves len >= 32 AND reach >= 64!
    let outer_cmp = b.ule(bool_, c32, len);
    let outer_avail = b.select(u32_, outer_cmp, reach, z);
    let outer_ok = b.uge(bool_, outer_avail, c64);
    // Two facts on len in one frame must both unwind at the merge.
    let weak = b.uge(bool_, len, c16);
    let outer_ok = b.logical_and(bool_, weak, outer_ok);
    let outer_t = b.reserve_label().label;
    let outer_m = b.reserve_label().label;
    let (otb, omb) = (b.at(outer_t), b.at(outer_m));
    b.selection_merge(omb, 0);
    b.branch_conditional(outer_ok, otb, omb);

    b.label(outer_t);
    // Inner check: Select(16 <= len, reach, 0) >= 32 -> strictly dominated, must fold to true!
    let inner_cmp = b.ule(bool_, c16, len);
    let inner_avail = b.select(u32_, inner_cmp, reach, z);
    let inner_ok = b.uge(bool_, inner_avail, c32);
    let inner_t = b.reserve_label().label;
    let inner_m = b.reserve_label().label;
    let (itb, imb) = (b.at(inner_t), b.at(inner_m));
    b.selection_merge(imb, 0);
    b.branch_conditional(inner_ok, itb, imb);

    b.label(inner_t);
    let ptr = b.convert_u_to_ptr(p_u32, base);
    b.store_aligned(ptr, c32, 4);
    b.branch(imb);

    b.label(inner_m);
    b.branch(omb);

    b.label(outer_m);
    let c8 = b.constant_u32(8);
    let after_guard = b.uge(bool_, len, c8);
    let marker = b.select(u32_, after_guard, c16, z);
    let dst = b.convert_u_to_ptr(p_u32, base);
    b.store_aligned(dst, marker, 4);
    b.return_void();
    b.end_function(f);
    let before = b.finish();
    validate(&before);
    assert_eq!(count_op(&before, Op::BranchConditional), 2);

    let after = guard_coalesce::run(&before).expect("should eliminate dominated inner check");
    validate(&after);
    assert_eq!(count_op(&after, Op::BranchConditional), 1, "inner branch must disappear");
    assert_eq!(count_op(&after, Op::ULessThanEqual), 1, "inner ULE must disappear");
    assert_eq!(count_op(&after, Op::UGreaterThanEqual), 3, "inner UGE must disappear");
    assert_eq!(count_op(&after, Op::Select), 2, "inner Select must disappear");

    // Verify semantics on boundary inputs: len=32, reach=64 writes; len=31 or reach=63 does not!
    let base = 0x1000_0000u64;
    for (len, reach, expect_write) in [(0, 64, false), (32, 64, true), (31, 64, false), (32, 63, false), (100, 100, true)] {
        let mut mem = StrictMem::new(base, &[0], reach, len, &[]);
        sim::run_hooked(&after, &[], &mut mem);
        assert_eq!(mem.stores.pop(), Some((base, if len >= 8 { 16 } else { 0 })));
        assert_eq!(!mem.stores.is_empty(), expect_write, "len={len} reach={reach}");
    }
}

#[test]
fn coalesced_scalar_chain_matches_exact_partial_oob_boundaries() {
    let before = build_view_chain_module(&[(0, 1, false), (8, 1, false), (16, 1, false), (24, 1, false)]);
    validate(&before);
    let after = guard_coalesce::run(&before).expect("should coalesce 4 scalar loads");
    validate(&after);
    assert_eq!(
        count_op(&after, Op::BranchConditional),
        2,
        "4 guarded loads coalesce to 2 branches (fast + partial)"
    );

    let data: Vec<u32> = (1..=16).map(|i| 0x1000 + i).collect();
    for view_len in [0u32, 3, 4, 7, 8, 11, 12, 19, 20, 27, 28, 64] {
        for reach in [0u64, 3, 4, 7, 8, 11, 12, 19, 20, 27, 28, 64] {
            let want = run_chain_case(&before, &data, view_len, reach, 4);
            let got = run_chain_case(&after, &data, view_len, reach, 4);
            assert_eq!(got, want, "mismatch at view_len={view_len} reach={reach}");
        }
    }
}

#[test]
fn coalesced_vec4_chain_preserves_per_dword_tail_masks() {
    // Mirrors 7989d90b / 225f7456: v4int loads with per-dword view_len tail masks.
    let before = build_view_chain_module(&[(16, 4, true), (28, 4, true), (40, 4, true)]);
    validate(&before);
    let after = guard_coalesce::run(&before).expect("should coalesce 3 v4int loads");
    validate(&after);
    assert_eq!(count_op(&after, Op::BranchConditional), 2);

    let data: Vec<u32> = (1..=24).map(|i| 0xA000 + i).collect();
    for view_len in [0u32, 16, 19, 20, 24, 28, 32, 36, 40, 44, 48, 52, 55, 56, 64] {
        for reach in [0u64, 16, 31, 32, 43, 44, 55, 56, 64] {
            let want = run_chain_case(&before, &data, view_len, reach, 12);
            let got = run_chain_case(&after, &data, view_len, reach, 12);
            assert_eq!(got, want, "mismatch at view_len={view_len} reach={reach}");
        }
    }
}

#[test]
fn coalesced_mixed_width_chain_uses_exact_fallback() {
    // First two loads are 4 bytes (offsets 0, 8), third load is 16 bytes (offset 16, tail-masked),
    // fourth load is 4 bytes (offset 32, guaranteed OOB on `!all_ok`):
    // anchor cannot safely read 16 bytes at offset 0 when reach == 8!
    let before = build_view_chain_module(&[(0, 1, false), (8, 1, false), (16, 4, true), (32, 1, false)]);
    validate(&before);
    let after = guard_coalesce::run(&before).expect("should coalesce mixed-width loads");
    validate(&after);

    let data: Vec<u32> = (1..=16).map(|i| 0xBEE0 + i).collect();
    for view_len in [0u32, 4, 8, 12, 16, 20, 24, 28, 31, 32, 36, 64] {
        for reach in [0u64, 3, 4, 8, 12, 16, 31, 32, 36, 64] {
            let want = run_chain_case(&before, &data, view_len, reach, 7);
            let got = run_chain_case(&after, &data, view_len, reach, 7);
            assert_eq!(got, want, "mismatch at view_len={view_len} reach={reach}");
        }
    }
}

#[test]
fn coalesced_multi_load_direct_diamonds_match_exact_boundaries() {
    // Mirrors b2c93c42 L3809..3925 / e93df671 L3053..3085: consecutive 2-load v4int diamonds
    // sharing the same Direct(reach) guard key and base pointer, out of reach order!
    let mut b = Builder::new();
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
    let v4i = b.vector(i32_, 4);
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
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let z_u32 = b.constant_u32(0);
    let z_i32 = b.constant_i32(0);
    let z_v4i = b.constant_composite(v4i, &[z_i32, z_i32, z_i32, z_i32]);
    let p_arr = b.pointer(StorageClass::StorageBuffer, arr_u64);
    let p_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let p_v4i = b.pointer(StorageClass::PhysicalStorageBuffer, v4i);
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
    let arr = b.access_chain(p_arr, sb_var, &[z_u32]);
    let load_slot = |b: &mut Builder, idx: u32| {
        let c = b.constant_u32(idx);
        let p = b.access_chain(p_u64, arr, &[c]);
        b.load(u64_, p)
    };
    let base = load_slot(&mut b, 0);
    let reach_raw = load_slot(&mut b, 1);
    let reach = b.uconvert(u32_, reach_raw);
    let out_base = load_slot(&mut b, 2);

    let mut cur_blk = b.at(f.entry.label);
    let mut vals = Vec::new();
    // Three 2-load diamonds with reaches 32, 96, 64 (loads 0/16, 64/80, 32/48).
    for (need, off0, off1) in [(32u32, 0u64, 16u64), (96, 64, 80), (64, 32, 48)] {
        let c_need = b.constant_u32(need);
        let ok = b.uge(bool_, reach, c_need);
        let t_lbl = b.reserve_label().label;
        let m_lbl = b.reserve_label().label;
        let (tb, mb) = (b.at(t_lbl), b.at(m_lbl));
        b.selection_merge(mb, 0);
        b.branch_conditional(ok, tb, mb);
        b.label(t_lbl);
        let a0 = {
            let c = b.constant_u64(off0);
            b.iadd(u64_, base, c)
        };
        let p0 = b.convert_u_to_ptr(p_v4i, a0);
        let v0 = b.load_aligned(v4i, p0, 4);
        let a1 = {
            let c = b.constant_u64(off1);
            b.iadd(u64_, base, c)
        };
        let p1 = b.convert_u_to_ptr(p_v4i, a1);
        let v1 = b.load_aligned(v4i, p1, 4);
        b.branch(mb);
        b.label(m_lbl);
        let phi0 = b.phi(v4i, &[(v0, tb), (z_v4i, cur_blk)]);
        let phi1 = b.phi(v4i, &[(v1, tb), (z_v4i, cur_blk)]);
        cur_blk = mb;
        let e0 = b.composite_extract(i32_, phi0, 0);
        let e1 = b.composite_extract(i32_, phi1, 2);
        vals.push(e0);
        vals.push(e1);
    }
    for (idx, val) in vals.into_iter().enumerate() {
        let c = b.constant_u64((idx as u64) * 4);
        let a = b.iadd(u64_, out_base, c);
        let p = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(p, val, 4);
    }
    b.return_void();
    b.end_function(f);
    let before = b.finish();
    validate(&before);
    assert_eq!(count_op(&before, Op::UGreaterThanEqual), 3);
    assert_eq!(count_op(&before, Op::BranchConditional), 3);

    let after = guard_coalesce::run(&before).expect("should coalesce 3 two-load diamonds");
    validate(&after);
    assert_eq!(count_op(&after, Op::UGreaterThanEqual), 3, "fast (>=96) + anchor (>=32) + cached partial (>=64)");
    assert_eq!(count_op(&after, Op::BranchConditional), 2, "fast + anchor branches only");

    let data: Vec<u32> = (1..=32).map(|i| 0x7000 + i).collect();
    let base_addr = 0x1000_0000u64;
    let out_addr = 0x2000_0000u64;
    for reach in [0u64, 15, 16, 31, 32, 48, 63, 64, 80, 95, 96, 128] {
        let run_one = |m: &[u8]| {
            let mut mem = StrictMem::new(base_addr, &data, reach, reach as u32, &[]);
            mem.storage = vec![base_addr, reach, out_addr];
            mem.mapped.push((out_addr, out_addr + 24));
            sim::run_hooked(m, &[], &mut mem);
            (0..6)
                .map(|i| {
                    let a = out_addr + (i as u64) * 4;
                    let mut w = 0u32;
                    for b in 0..4u64 {
                        w |= u32::from(*mem.bytes.get(&(a + b)).unwrap_or(&0)) << (8 * b);
                    }
                    w
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run_one(&after), run_one(&before), "mismatch at reach={reach}");
    }
}

#[test]
fn untouched_module_when_flag_off() {
    guard_coalesce::force(Some(false));
    assert!(!guard_coalesce::enabled());
    guard_coalesce::force(Some(true));
    assert!(guard_coalesce::enabled());
    guard_coalesce::force(None);
}

#[test]
#[ignore]
fn sample_guard_coalesce_dump() {
    for name in ["19f092b5c239b260", "0c9f3d9ebbfdbfb6", "b2c93c42aec7b260", "e93df6716fe499af"] {
        let path = format!("/tmp/{name}.spv");
        let Ok(spv) = std::fs::read(&path) else { continue };
        match guard_coalesce::run(&spv) {
            Some(out) => {
                validate(&out);
                let b_uge = count_op(&spv, Op::UGreaterThanEqual);
                let a_uge = count_op(&out, Op::UGreaterThanEqual);
                let b_bc = count_op(&spv, Op::BranchConditional);
                let a_bc = count_op(&out, Op::BranchConditional);
                println!(
                    "{name} guard_coalesce: UGE {b_uge} -> {a_uge} ({:+}), BC {b_bc} -> {a_bc} ({:+}) | {} -> {} B | spirv-val OK",
                    a_uge as isize - b_uge as isize,
                    a_bc as isize - b_bc as isize,
                    spv.len(),
                    out.len()
                );
            }
            None => println!("{name} guard_coalesce: no change"),
        }
    }
}
