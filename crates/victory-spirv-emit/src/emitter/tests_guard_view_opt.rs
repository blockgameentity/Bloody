//! Unit tests for `guard_view_opt` (`simplify_view_guards`, `cse_pure_dom`) and `guard_dyn_coalesce`.

use std::collections::BTreeMap;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;

use super::guard_coalesce;
use super::guard_dyn_coalesce::coalesce_dynamic_base;
use super::guard_view_opt::{cse_pure_dom, simplify_view_guards};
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

fn count_ext(module: &[u8], ext_op: u32) -> usize {
    parse(module)
        .expect("parse")
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3).copied() == Some(ext_op))
        .count()
}

fn build_sb_header(b: &mut Builder, with_glsl: bool) -> (victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, victory_spirv::Id, Option<victory_spirv::Id>) {
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = with_glsl.then(|| b.ext_inst_import("GLSL.std.450"));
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
    (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, b.id(), glsl)
}

fn load_slot(
    b: &mut Builder,
    u32_: victory_spirv::Id,
    u64_: victory_spirv::Id,
    arr_u64: victory_spirv::Id,
    sb_var: victory_spirv::Id,
    idx: u32,
) -> victory_spirv::Id {
    let p_arr = b.pointer(StorageClass::StorageBuffer, arr_u64);
    let p_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let z = b.constant_u32(0);
    let c = b.constant_u32(idx);
    let arr = b.access_chain(p_arr, sb_var, &[z]);
    let p = b.access_chain(p_u64, arr, &[c]);
    let v = b.load(u64_, p);
    let _ = u32_;
    v
}

fn build_view_guard_module(width: u32, fused: bool, with_glsl: bool) -> Vec<u8> {
    let mut b = Builder::new();
    let (void, bool_, u32_, _i32, u64_, arr_u64, sb_var, main_id, _glsl) =
        build_sb_header(&mut b, with_glsl);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let off_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let len_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let reach_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let off = b.uconvert(u32_, off_raw);
    let len = b.uconvert(u32_, len_raw);
    let reach = b.uconvert(u32_, reach_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 3);
    let z = b.constant_u32(0);
    let one = b.constant_u32(1);
    let cw = b.constant_u32(width);

    let eff = if fused {
        let lt = b.ult(bool_, off, len);
        b.select(u32_, lt, reach, z)
    } else {
        reach
    };
    let c2 = b.ule(bool_, off, eff);
    let rem = b.isub(u32_, eff, off);
    let c3 = b.uge(bool_, rem, cw);
    let ok0 = b.logical_and(bool_, c2, c3);
    // Second guard at a distinct offset sharing `(len, reach, width)`.
    let off2 = b.iadd(u32_, off, one);
    let eff1 = if fused {
        let lt = b.ult(bool_, off2, len);
        b.select(u32_, lt, reach, z)
    } else {
        reach
    };
    let c2b = b.ule(bool_, off2, eff1);
    let remb = b.isub(u32_, eff1, off2);
    let c3b = b.uge(bool_, remb, cw);
    let ok1 = b.logical_and(bool_, c2b, c3b);
    let both = b.logical_and(bool_, ok0, ok1);
    let res = b.select(u32_, both, one, z);

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let ptr = b.convert_u_to_ptr(p_out, out_base);
    b.store_aligned(ptr, res, 4);
    b.return_void();
    b.end_function(f);
    b.finish()
}

#[test]
fn simplify_view_guards_exact_over_u32_edges() {
    let out_base = 0x2000_0000u64;
    let offs = [0u32, 1, 12, 16, u32::MAX - 16, u32::MAX - 15, u32::MAX];
    let lens = [0u32, 1, 4, 15, 16, u32::MAX];
    let reaches = [0u32, 1, 3, 4, 15, 16, 17, u32::MAX];
    for with_glsl in [true, false] {
        for fused in [false, true] {
            for width in [0u32, 1, 4, 16] {
                let before = build_view_guard_module(width, fused, with_glsl);
                validate(&before);
                let after = simplify_view_guards(&before)
                    .unwrap_or_else(|| panic!("expected rewrite width={width} fused={fused} glsl={with_glsl}"));
                validate(&after);
                for &off in &offs {
                    for &len in &lens {
                        for &reach in &reaches {
                            let check = |o: u32| {
                                let eff = if fused { if o < len { reach } else { 0 } } else { reach };
                                o <= eff && eff.wrapping_sub(o) >= width
                            };
                            let expected = u32::from(check(off) && check(off.wrapping_add(1)));
                            let mut h = BufHooks::new(vec![
                                u64::from(off),
                                u64::from(len),
                                u64::from(reach),
                                out_base,
                            ]);
                            h.mapped.push((out_base, out_base + 4));
                            sim::run_hooked(&after, &[], &mut h);
                            assert_eq!(
                                h.read_words(out_base, 1)[0],
                                expected,
                                "mismatch width={width} fused={fused} glsl={with_glsl} off={off} len={len} reach={reach}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn build_cse_module() -> Vec<u8> {
    let mut b = Builder::new();
    let (void, bool_, u32_, _i32, u64_, arr_u64, sb_var, main_id, glsl) =
        build_sb_header(&mut b, true);
    let glsl = glsl.unwrap();
    let f32_ = b.float(32);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let flag_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let x_bits = b.uconvert(u32_, x_raw);
    let branch_flag = b.uconvert(u32_, flag_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let x = b.bitcast(f32_, x_bits);
    let min_norm = b.constant_f32(f32::from_bits(0x0080_0000));
    let zero_u = b.constant_u32(0);
    let one_u = b.constant_u32(1);
    let two_u = b.constant_u32(2);

    // Dominating FAbs + FOrdLessThan
    let abs0 = b.ext_inst(f32_, glsl, 4, &[x]);
    let lt0 = b.ford_less_than(bool_, abs0, min_norm);

    let cond = b.inotequal(bool_, branch_flag, zero_u);
    let t_lbl = b.reserve_label().label;
    let e_lbl = b.reserve_label().label;
    let m_lbl = b.reserve_label().label;
    let (tb, eb, mb) = (b.at(t_lbl), b.at(e_lbl), b.at(m_lbl));
    b.selection_merge(mb, 0);
    b.branch_conditional(cond, tb, eb);

    // Then branch: duplicates dominating check AND defines sibling-only check.
    b.label(t_lbl);
    let abs_t = b.ext_inst(f32_, glsl, 4, &[x]);
    let lt_t = b.ford_less_than(bool_, abs_t, min_norm);
    let two_f = b.constant_f32(2.0);
    let sib_t = b.ford_less_than(bool_, abs_t, two_f);
    let vt = b.select(u32_, lt_t, one_u, zero_u);
    let vt2 = b.select(u32_, sib_t, two_u, vt);
    b.branch(mb);

    // Else branch: must NOT reuse sibling's `sib_t`, MUST reuse dominating `lt0`.
    b.label(e_lbl);
    let abs_e = b.ext_inst(f32_, glsl, 4, &[x]);
    let lt_e = b.ford_less_than(bool_, abs_e, min_norm);
    let sib_e = b.ford_less_than(bool_, abs_e, two_f);
    let ve = b.select(u32_, lt_e, one_u, zero_u);
    let ve2 = b.select(u32_, sib_e, two_u, ve);
    b.branch(mb);

    b.label(m_lbl);
    let phi = b.phi(u32_, &[(vt2, tb), (ve2, eb)]);
    let four_u = b.constant_u32(4);
    let top_bit = b.select(u32_, lt0, four_u, zero_u);
    let packed = b.iadd(u32_, phi, top_bit);
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let ptr = b.convert_u_to_ptr(p_out, out_base);
    b.store_aligned(ptr, packed, 4);
    b.return_void();
    b.end_function(f);
    b.finish()
}

#[test]
fn cse_pure_dom_dedups_fabs_and_respects_sibling_scope() {
    let before = build_cse_module();
    validate(&before);
    assert_eq!(count_ext(&before, 4), 3);
    assert_eq!(count_op(&before, Op::FOrdLessThan), 5);

    let after = cse_pure_dom(&before).expect("should CSE dominating FAbs and FOrdLessThan");
    validate(&after);
    assert_eq!(count_ext(&after, 4), 1, "only dominating FAbs remains");
    assert_eq!(count_op(&after, Op::FOrdLessThan), 3, "lt0 + sibling-scoped sib_t + sib_e");

    let out_base = 0x2000_0000u64;
    let vals = [
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x0040_0000u32, // denormal
        0x0080_0000u32, // smallest normal
        1.0f32.to_bits(),
        3.0f32.to_bits(),
    ];
    for &bits in &vals {
        for flag in [0u64, 1] {
            let run = |m: &[u8]| {
                let mut h = BufHooks::new(vec![u64::from(bits), flag, out_base]);
                h.mapped.push((out_base, out_base + 4));
                sim::run_hooked(m, &[], &mut h);
                h.read_words(out_base, 1)[0]
            };
            assert_eq!(run(&after), run(&before), "mismatch bits={bits:#x} flag={flag}");
        }
    }
}

fn build_dyn_base_chain_module() -> Vec<u8> {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id, _glsl) =
        build_sb_header(&mut b, true);
    let v4i = b.vector(i32_, 4);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let entry = f.entry.label;

    let base_u64 = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let len_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let reach_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let idx_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 3);
    let view_len = b.uconvert(u32_, len_raw);
    let reach = b.uconvert(u32_, reach_raw);
    let idx = b.uconvert(u32_, idx_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 4);

    let z_u32 = b.constant_u32(0);
    let z_i32 = b.constant_i32(0);
    let z_v4i = b.constant_composite(v4i, &[z_i32, z_i32, z_i32, z_i32]);
    let sh9 = b.constant_u32(9);
    let base_shifted = b.shift_left(u32_, idx, sh9);

    let mut cur_blk = b.at(entry);
    let mut out_vals = Vec::new();
    // Mix of `(base << 9) | c` and `((base << 9) + c)` with v4i tail masks and scalar load.
    let specs = [(16u32, 4u32, true, true), (0u32, 1u32, false, false), (32u32, 4u32, false, true)];
    for &(coff, lanes, use_or, tail) in &specs {
        let width = lanes * 4;
        let off = if coff == 0 {
            base_shifted
        } else if use_or {
            let c = b.constant_u32(coff);
            b.bitwise_or(u32_, base_shifted, c)
        } else {
            let c = b.constant_u32(coff);
            b.iadd(u32_, base_shifted, c)
        };
        let lt_len = b.ult(bool_, off, view_len);
        let eff = b.select(u32_, lt_len, reach, z_u32);
        let c2 = b.ule(bool_, off, eff);
        let rem = b.isub(u32_, eff, off);
        let cw = b.constant_u32(width);
        let c3 = b.uge(bool_, rem, cw);
        let ok = b.logical_and(bool_, c2, c3);

        let (val_ty, zero_val) = if lanes == 4 { (v4i, z_v4i) } else { (i32_, z_i32) };
        let t_lbl = b.reserve_label().label;
        let m_lbl = b.reserve_label().label;
        let (tb, mb) = (b.at(t_lbl), b.at(m_lbl));
        b.selection_merge(mb, 0);
        b.branch_conditional(ok, tb, mb);

        b.label(t_lbl);
        let off64 = b.uconvert(u64_, off);
        let addr = b.iadd(u64_, base_u64, off64);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, val_ty);
        let ptr = b.convert_u_to_ptr(ptr_ty, addr);
        let loaded = b.load_aligned(val_ty, ptr, 4);
        b.branch(mb);

        b.label(mb.label);
        let phi = b.phi(val_ty, &[(loaded, tb), (zero_val, cur_blk)]);
        cur_blk = mb;
        if lanes == 1 {
            out_vals.push(phi);
        } else {
            for lane in 0..lanes {
                let ex = b.composite_extract(i32_, phi, lane);
                if tail && lane > 0 {
                    let rem_l = b.isub(u32_, view_len, off);
                    let cl = b.constant_u32(lane * 4);
                    let m = b.ugt(bool_, rem_l, cl);
                    out_vals.push(b.select(i32_, m, ex, z_i32));
                } else {
                    out_vals.push(ex);
                }
            }
        }
    }

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
    for (i, val) in out_vals.into_iter().enumerate() {
        let a = if i == 0 { out_base } else { let c = b.constant_u64((i as u64) * 4); b.iadd(u64_, out_base, c) };
        let p = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(p, val, 4);
    }
    b.return_void();
    b.end_function(f);
    b.finish()
}

#[test]
fn dyn_base_coalesce_exact_partial_oob_wrap_and_idempotent() {
    let before = build_dyn_base_chain_module();
    validate(&before);
    let after = coalesce_dynamic_base(&before).expect("should coalesce 3-load dynamic base chain");
    validate(&after);
    assert!(coalesce_dynamic_base(&after).is_none(), "coalesce_dynamic_base must be idempotent");

    let base_addr = 0x1000_0000u64;
    let out_addr = 0x2000_0000u64;
    let data: Vec<u32> = (0..160).map(|i| 0x5500_0000 + i).collect();
    // Cases include full OOB, partial OOB across tail masks, full in-bounds, and u32 wraparound.
    let cases = [
        (0u32, 0u32, 0u32),
        (0, 20, 48),
        (0, 28, 48),
        (0, 47, 48),
        (0, 48, 48),
        (0, 64, 48),
        (0, 64, 64),
        (1, 560, 560),
        (0x007f_ffff, 64, 64), // (idx << 9) = u32::MAX - 511, all loads OOB
        (0x007f_ffff, u32::MAX, 64),
    ];
    for &(idx, view_len, reach) in &cases {
        let run = |m: &[u8]| {
            let mut h = BufHooks::new(vec![
                base_addr,
                u64::from(view_len),
                u64::from(reach),
                u64::from(idx),
                out_addr,
            ]);
            if reach <= 640 {
                h.map_words(base_addr, &data, u64::from(reach));
            }
            h.mapped.push((out_addr, out_addr + 36));
            sim::run_hooked(m, &[], &mut h);
            h.read_words(out_addr, 9)
        };
        assert_eq!(run(&after), run(&before), "mismatch idx={idx:#x} len={view_len} reach={reach}");
    }
}

#[test]
fn dyn_base_wraparound_stays_exact() {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id, _glsl) =
        build_sb_header(&mut b, true);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let entry = f.entry.label;

    let base_u64 = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let len_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let reach_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let base_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 3);
    let view_len = b.uconvert(u32_, len_raw);
    let reach = b.uconvert(u32_, reach_raw);
    let base_u32 = b.uconvert(u32_, base_raw);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 4);

    let z_u32 = b.constant_u32(0);
    let z_i32 = b.constant_i32(0);
    let mut cur_blk = b.at(entry);
    let mut out_vals = Vec::new();
    for coff in [16u32, 32u32] {
        let c = b.constant_u32(coff);
        let off = b.iadd(u32_, base_u32, c);
        let lt_len = b.ult(bool_, off, view_len);
        let eff = b.select(u32_, lt_len, reach, z_u32);
        let c2 = b.ule(bool_, off, eff);
        let rem = b.isub(u32_, eff, off);
        let c4 = b.constant_u32(4);
        let c3 = b.uge(bool_, rem, c4);
        let ok = b.logical_and(bool_, c2, c3);
        let t_lbl = b.reserve_label().label;
        let m_lbl = b.reserve_label().label;
        let (tb, mb) = (b.at(t_lbl), b.at(m_lbl));
        b.selection_merge(mb, 0);
        b.branch_conditional(ok, tb, mb);
        b.label(t_lbl);
        let off64 = b.uconvert(u64_, off);
        let addr = b.iadd(u64_, base_u64, off64);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
        let ptr = b.convert_u_to_ptr(ptr_ty, addr);
        let loaded = b.load_aligned(i32_, ptr, 4);
        b.branch(mb);
        b.label(mb.label);
        let phi = b.phi(i32_, &[(loaded, tb), (z_i32, cur_blk)]);
        cur_blk = mb;
        out_vals.push(phi);
    }
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, i32_);
    for (i, val) in out_vals.into_iter().enumerate() {
        let a = if i == 0 { out_base } else { let c = b.constant_u64((i as u64) * 4); b.iadd(u64_, out_base, c) };
        let p = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(p, val, 4);
    }
    b.return_void();
    b.end_function(f);
    let before = b.finish();
    validate(&before);
    let after = coalesce_dynamic_base(&before).expect("should coalesce wraparound chain");
    validate(&after);

    let base_addr = 0x1000_0000u64;
    let out_addr = 0x2000_0000u64;
    let data: Vec<u32> = (0..16).map(|i| 0x7700_0000 + i).collect();
    // base = u32::MAX - 15 wraps +16 -> 0 (in-bounds!) and +32 -> 16 (in-bounds!).
    for base_u32 in [0u32, 28, 32, u32::MAX - 15, u32::MAX - 24] {
        let run = |m: &[u8]| {
            let mut h = BufHooks::new(vec![base_addr, 64, 64, u64::from(base_u32), out_addr]);
            h.map_words(base_addr, &data, 64);
            h.mapped.push((out_addr, out_addr + 8));
            sim::run_hooked(m, &[], &mut h);
            h.read_words(out_addr, 2)
        };
        assert_eq!(run(&after), run(&before), "mismatch base_u32={base_u32:#x}");
    }
}

#[test]
fn cse_pure_dom_folds_copy_bitcast_negate_fabs_and_extract() {
    let mut b = Builder::new();
    let (void, bool_, u32_, i32_, u64_, arr_u64, sb_var, main_id, glsl) =
        build_sb_header(&mut b, true);
    let glsl = glsl.unwrap();
    let f32_ = b.float(32);
    let v2f32 = b.vector(f32_, 2);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);

    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let y_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 2);
    let x_bits = b.uconvert(u32_, x_raw);
    let y_bits = b.uconvert(u32_, y_raw);
    let x = b.bitcast(f32_, x_bits);
    let y = b.bitcast(f32_, y_bits);

    // 1. OpCopyObject %f32 %x -> %x
    let x_copy = b.copy_object(f32_, x);
    // 2. Same-type OpBitcast %f32 %x_copy -> %x
    let x_same_bc = b.bitcast(f32_, x_copy);
    // 3. 2-step OpBitcast round-trip: f32 -> u32 -> f32 -> %x
    let x_u = b.bitcast(u32_, x_same_bc);
    let x_rt2 = b.bitcast(f32_, x_u);
    // 4. 3-step OpBitcast round-trip: f32 -> u32 -> i32 -> f32 -> %x
    let x_i = b.bitcast(i32_, x_u);
    let x_rt3 = b.bitcast(f32_, x_i);
    // 5. Duplicate OpBitcast CSE
    let x_u_dup = b.bitcast(u32_, x);
    // 6. OpBitcast round-trip on an OpConstant (exercises type_of for constants!)
    let c_f = b.constant_f32(1.5);
    let c_u = b.bitcast(u32_, c_f);
    let c_rt = b.bitcast(f32_, c_u);
    // 7. Double OpFNegate: -(-x) -> x
    let neg_x = b.fnegate(f32_, x);
    let neg_neg_x = b.fnegate(f32_, neg_x);
    // 8. FAbs(FAbs(x)) and FAbs(FNegate(x)) sharing key with dominating FAbs(x)
    let abs_x = b.ext_inst(f32_, glsl, 4, &[x]);
    let abs_abs_x = b.ext_inst(f32_, glsl, 4, &[abs_x]);
    let abs_neg_x = b.ext_inst(f32_, glsl, 4, &[neg_x]);
    // 9. Single-index OpCompositeExtract CSE across a dominated child block
    //    (same-block duplicates are already CSE'd by Builder::finish).
    let vec = b.composite_construct(v2f32, &[x, y]);
    let ex0 = b.composite_extract(f32_, vec, 0);
    let child_lbl = b.reserve_label().label;
    let child = b.at(child_lbl);
    b.branch(child);
    b.label(child_lbl);
    let ex0_dup = b.composite_extract(f32_, vec, 0);

    // 10. Decorated copies/casts must NOT be dropped.
    let dec_copy = b.copy_object(f32_, y);
    b.decorate(dec_copy, Decoration::RelaxedPrecision, &[]);
    let dec_neg = b.fnegate(f32_, y);
    let dec_neg_neg = b.fnegate(f32_, dec_neg);
    b.decorate(dec_neg_neg, Decoration::RelaxedPrecision, &[]);
    let dec_abs = b.ext_inst(f32_, glsl, 4, &[dec_copy]);
    b.decorate(dec_abs, Decoration::RelaxedPrecision, &[]);

    let outputs = [
        b.bitcast(u32_, x_rt2),
        b.bitcast(u32_, x_rt3),
        x_u_dup,
        b.bitcast(u32_, c_rt),
        b.bitcast(u32_, neg_neg_x),
        b.bitcast(u32_, abs_abs_x),
        b.bitcast(u32_, abs_neg_x),
        b.bitcast(u32_, ex0),
        b.bitcast(u32_, ex0_dup),
        b.bitcast(u32_, dec_neg_neg),
        b.bitcast(u32_, dec_abs),
    ];
    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, val) in outputs.into_iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let ptr = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(ptr, val, 4);
    }
    let _ = bool_;
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let before_ext4 = count_ext(&before, 4);
    let before_neg = count_op(&before, Op::FNegate);
    let before_ex = count_op(&before, Op::CompositeExtract);
    let before_copy = count_op(&before, Op::CopyObject);

    let after = cse_pure_dom(&before).expect("should fold and CSE pure chains");
    validate(&after);

    assert_eq!(before_ext4, 4);
    assert_eq!(count_ext(&after, 4), 2, "only abs_x and decorated dec_abs survive");
    assert_eq!(before_neg, 4);
    assert_eq!(count_op(&after, Op::FNegate), 3, "undecorated neg_neg_x dropped; decorated survives");
    assert_eq!(before_ex, 2);
    assert_eq!(count_op(&after, Op::CompositeExtract), 1, "duplicate extract CSE'd");
    assert_eq!(before_copy, 1, "Builder::finish already folds undecorated OpCopyObject");
    assert_eq!(count_op(&after, Op::CopyObject), 1, "decorated dec_copy must survive");
    assert!(count_op(&after, Op::Bitcast) < count_op(&before, Op::Bitcast));

    // Bit-exact verification across IEEE-754 edge values including NaN payloads and ±0.0.
    let out_addr = 0x2000_0000u64;
    let edges = [
        0x0000_0000u32, // +0.0
        0x8000_0000u32, // -0.0
        0x0000_0001u32, // +min denormal
        0x8000_0001u32, // -min denormal
        0x0040_0000u32, // +denormal
        0x8040_0000u32, // -denormal
        0x7f80_0000u32, // +inf
        0xff80_0000u32, // -inf
        0x7fc0_1234u32, // +qNaN with payload
        0xffc0_1234u32, // -qNaN with payload
        0x7f80_5678u32, // +sNaN with payload
        0xff80_5678u32, // -sNaN with payload
        0x3f80_0000u32, // +1.0
        0xbf80_0000u32, // -1.0
        0x7f7f_ffffu32, // +MAX
        0xff7f_ffffu32, // -MAX
    ];
    for &x in &edges {
        let y = x ^ 0x8000_0000;
        let run = |m: &[u8]| {
            let mut h = BufHooks::new(vec![u64::from(x), u64::from(y), out_addr]);
            h.mapped.push((out_addr, out_addr + (outputs.len() as u64) * 4));
            sim::run_hooked(m, &[], &mut h);
            h.read_words(out_addr, outputs.len())
        };
        assert_eq!(run(&after), run(&before), "mismatch for bits {x:#010x}");
    }
}

#[test]
fn cse_pure_dom_respects_max_cse_span() {
    let mut b = Builder::new();
    let (void, _bool_, u32_, _i32_, u64_, arr_u64, sb_var, main_id, _) =
        build_sb_header(&mut b, false);
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);

    let x_raw = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 0);
    let out_base = load_slot(&mut b, u32_, u64_, arr_u64, sb_var, 1);
    let x = b.uconvert(u32_, x_raw);
    let c7 = b.constant_u32(7);
    let c1 = b.constant_u32(1);

    // Put `first`, `second`, and `third` in separate dominated blocks so
    // `Builder::finish` does not pre-CSE them before `cse_pure_dom` runs.
    let first = b.iadd(u32_, x, c7);
    let mut acc = x;
    for _ in 0..520 {
        acc = b.iadd(u32_, acc, c1);
    }
    let b2_lbl = b.reserve_label().label;
    let b2 = b.at(b2_lbl);
    b.branch(b2);
    b.label(b2_lbl);
    let second = b.iadd(u32_, x, c7);

    let b3_lbl = b.reserve_label().label;
    let b3 = b.at(b3_lbl);
    b.branch(b3);
    b.label(b3_lbl);
    let third = b.iadd(u32_, x, c7);

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, val) in [first, acc, second, third].into_iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let ptr = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(ptr, val, 4);
    }
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    validate(&before);
    let after = cse_pure_dom(&before).expect("nearby third x+7 should still CSE with second");
    validate(&after);

    // 523 u32 IAdds + 3 u64 address IAdds = 526 before.
    assert_eq!(count_op(&before, Op::IAdd), 526);
    // `first` and `second` stay separate (>512 span), `third` merges into `second` (<=512 span).
    assert_eq!(
        count_op(&after, Op::IAdd),
        525,
        "only the nearby third x+7 should CSE; distant second must stay local"
    );

    let out_addr = 0x3000_0000u64;
    let run = |m: &[u8]| {
        let mut h = BufHooks::new(vec![42u64, out_addr]);
        h.mapped.push((out_addr, out_addr + 16));
        sim::run_hooked(m, &[], &mut h);
        h.read_words(out_addr, 4)
    };
    assert_eq!(run(&after), run(&before));
}

#[test]
#[ignore]
fn sample_guard_view_opt_dump() {
    for name in [
        "19f092b5c239b260",
        "0c9f3d9ebbfdbfb6",
        "b2c93c42aec7b260",
        "e93df6716fe499af",
        "edd83d083327ed74",
    ] {
        let path = format!("/tmp/{name}.spv");
        let Ok(spv) = std::fs::read(&path) else { continue };
        let Some(out) = guard_coalesce::run(&spv) else {
            println!("{name}: no change");
            continue;
        };
        validate(&out);
        let row = |m: &[u8]| {
            (
                parse(m).unwrap().len(),
                count_op(m, Op::UGreaterThanEqual),
                count_op(m, Op::BranchConditional),
                count_op(m, Op::Phi),
                count_op(m, Op::Select),
                count_ext(m, 4),
                count_op(m, Op::FOrdLessThan),
                count_op(m, Op::Load),
            )
        };
        let b = row(&spv);
        let a = row(&out);
        println!(
            "{name} | B {}->{} | insts {}->{} | UGE {}->{} | BC {}->{} | Phi {}->{} | Sel {}->{} | FAbs {}->{} | FLt {}->{} | Load {}->{} | OK",
            spv.len(), out.len(),
            b.0, a.0, b.1, a.1, b.2, a.2, b.3, a.3, b.4, a.4, b.5, a.5, b.6, a.6, b.7, a.7
        );
    }
}
