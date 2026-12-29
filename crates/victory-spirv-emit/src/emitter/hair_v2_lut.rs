//! Read-only `StorageClass::Private` constant lookup-table lowering for
//! [`super::hair_v2`].
//!
//! Replaces large read-only `Private` constant arrays (e.g. a 1024-uint table
//! initialized with only 7 distinct values — 4 KiB of NVIDIA Local Memory `LDL`
//! per thread in `41fa1c8d` `CSGenerateHairIB`) with a tiny branchless
//! `OpIEqual` / `OpULessThan` + `OpSelect` chain, removing the `OpVariable`
//! and its `OpEntryPoint` interface entry.

#[path = "hair_v2_lut_pack.rs"]
mod pack;

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    GLSL_UMIN, ModuleIr, OP_ACCESS_CHAIN, OP_BITWISE_AND, OP_EXT_INST, OP_IEQUAL,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE, OP_VARIABLE, SC_PRIVATE, def_id, enc, inst_op, remap_func,
};
use self::pack::{is_mod6_rem, prune_dead_composite_init, try_bitpack_lut};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LutStats {
    pub(crate) lowered_vars: usize,
    pub(crate) lowered_loads: usize,
}

impl LutStats {
    pub(crate) fn any(self) -> bool {
        self.lowered_vars > 0 || self.lowered_loads > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.lowered_vars += o.lowered_vars;
        self.lowered_loads += o.lowered_loads;
    }
}

struct PrivArray {
    var_id: u32,
    init_id: u32,
    elem_ty: u32,
    is_2d: bool,
    inner_len: usize,
    values: Vec<u32>, // flat scalar u32 constant bit values
}

const MAX_SELECT_CASES: usize = 10;

pub(super) fn run(m: &mut ModuleIr) -> LutStats {
    let mut stats = LutStats::default();
    if m.bool_ty == 0 || m.uint_ty == 0 || m.glsl_ext == 0 {
        return stats;
    }
    let luts = find_readonly_priv_luts(m);
    if luts.is_empty() {
        return stats;
    }

    for lut in luts {
        // Check all references to lut.var_id across all functions.
        let mut sites: Vec<(usize, usize, usize, u32, Option<u32>)> = Vec::new();
        // (fi, bi, load_ii, load_res, inner_idx_id)
        let mut ac_def: HashMap<(usize, u32), (usize, usize, Vec<u32>)> = HashMap::default();
        let mut unsafe_use = false;

        for (fi, f) in m.funcs.iter().enumerate() {
            for (bi, b) in f.blocks.iter().enumerate() {
                for (ii, inst) in b.insts.iter().enumerate() {
                    let op = inst_op(inst);
                    if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.len() >= 5
                        && inst[3] == lut.var_id
                    {
                        ac_def.insert((fi, inst[2]), (bi, ii, inst[4..].to_vec()));
                    } else if op == OP_STORE && inst.len() >= 2 && inst[1] == lut.var_id {
                        unsafe_use = true;
                    } else if op != OP_LOAD {
                        for &w in &inst[1..] {
                            if w == lut.var_id {
                                unsafe_use = true;
                            }
                        }
                    }
                }
            }
            for (bi, b) in f.blocks.iter().enumerate() {
                for (ii, inst) in b.insts.iter().enumerate() {
                    let op = inst_op(inst);
                    if op == OP_LOAD && inst.len() == 4 {
                        if let Some((_, _, idxs)) = ac_def.get(&(fi, inst[3])) {
                            if lut.is_2d && idxs.len() == 2 {
                                sites.push((fi, bi, ii, inst[2], Some(idxs[1])));
                            } else if !lut.is_2d && idxs.len() == 1 {
                                sites.push((fi, bi, ii, inst[2], Some(idxs[0])));
                            } else {
                                unsafe_use = true;
                            }
                        }
                    } else if op != OP_ACCESS_CHAIN && op != OP_IN_BOUNDS_ACCESS_CHAIN {
                        for &w in &inst[1..] {
                            if ac_def.contains_key(&(fi, w)) {
                                unsafe_use = true;
                            }
                        }
                    }
                }
            }
        }
        if unsafe_use || sites.is_empty() {
            continue;
        }

        // Verify 2D outer index is always provably 0 and compute upper bound on inner index.
        let mut plan_sites = Vec::with_capacity(sites.len());
        let mut ok = true;
        for &(fi, bi, load_ii, load_res, inner_opt) in &sites {
            let Some(inner_id) = inner_opt else {
                ok = false;
                break;
            };
            let f = &m.funcs[fi];
            let mut defs: HashMap<u32, &[u32]> = HashMap::default();
            for blk in &f.blocks {
                for inst in &blk.insts {
                    if let Some(d) = def_id(inst) {
                        defs.insert(d, inst.as_slice());
                    }
                }
            }
            // If 2D, check outer index == 0 (const 0 or (UMin(K, x) >> S) with K < (1 << S)).
            if lut.is_2d {
                let outer_id = match f.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| {
                    matches!(inst_op(i), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && i.len() == 6
                        && i[3] == lut.var_id
                        && i[5] == inner_id
                }) {
                    Some(i) => i[4],
                    None => {
                        ok = false;
                        break;
                    }
                };
                if !is_provably_zero(outer_id, m, &defs) {
                    ok = false;
                    break;
                }
            }
            // Recover base index and upper bound if inner_id is `idx & (inner_len - 1)`
            // where `idx` is bounded by `UMin(K, x)` with `K < inner_len`, or from
            // exact `x % 6` magic-division remainder.
            let (base_idx, max_bound) = unwrap_bounded_index(inner_id, lut.inner_len, m, &defs);
            let ty_of_base = if m.type_of_const.get(&base_idx) == Some(&m.uint_ty) {
                Some(m.uint_ty)
            } else {
                defs.get(&base_idx).and_then(|i| i.get(1).copied())
            };
            let is_uint_base = ty_of_base == Some(m.uint_ty);
            let limit = max_bound.min(lut.values.len().saturating_sub(1));
            let slice = &lut.values[..=limit];
            let plan = if is_uint_base
                && let Some(bp) = try_bitpack_lut(slice)
            {
                LutPlan::BitPack(bp)
            } else if let Some((default_val, cases)) = compress_lut(slice) {
                LutPlan::Select { default_val, cases }
            } else {
                ok = false;
                break;
            };
            plan_sites.push((fi, bi, load_ii, load_res, base_idx, plan));
        }
        if !ok {
            continue;
        }

        // Apply lowering for each load site.
        let elem_ty = lut.elem_ty;
        for (fi, bi, load_ii, load_res, base_idx, plan) in plan_sites.into_iter().rev() {
            let mut new_insts = Vec::new();
            let cur = match plan {
                LutPlan::BitPack((packed, bits, mask)) => {
                    let packed_id = m.get_or_add_u32(packed);
                    let mask_id = m.get_or_add_u32(mask);
                    let shift_amt = if bits == 1 {
                        base_idx
                    } else {
                        let bsh_id = m.get_or_add_u32(bits.trailing_zeros());
                        let sh_id = m.alloc_id();
                        new_insts.push(enc(
                            OP_SHIFT_LEFT_LOGICAL,
                            &[m.uint_ty, sh_id, base_idx, bsh_id],
                        ));
                        sh_id
                    };
                    let shifted_id = m.alloc_id();
                    let res_id = m.alloc_id();
                    new_insts.push(enc(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[m.uint_ty, shifted_id, packed_id, shift_amt],
                    ));
                    new_insts.push(enc(OP_BITWISE_AND, &[elem_ty, res_id, shifted_id, mask_id]));
                    res_id
                }
                LutPlan::Select { default_val, cases } => {
                    let default_id = m.get_or_add_u32(default_val);
                    let mut c = default_id;
                    for (k, val) in cases.into_iter().rev() {
                        let k_id = m.get_or_add_u32(k as u32);
                        let val_id = m.get_or_add_u32(val);
                        let cmp_id = m.alloc_id();
                        let sel_id = m.alloc_id();
                        new_insts.push(enc(OP_IEQUAL, &[m.bool_ty, cmp_id, base_idx, k_id]));
                        new_insts.push(enc(OP_SELECT, &[elem_ty, sel_id, cmp_id, val_id, c]));
                        c = sel_id;
                    }
                    c
                }
            };
            let f = &mut m.funcs[fi];
            let pos = load_ii;
            let b = &mut f.blocks[bi];
            b.insts.remove(pos);
            for (offset, inst) in new_insts.into_iter().enumerate() {
                b.insts.insert(pos + offset, inst);
            }
            let mut remap = HashMap::default();
            remap.insert(load_res, cur);
            remap_func(f, &remap);
            stats.lowered_loads += 1;
        }

        // Drop now-dead AccessChains targeting lut.var_id.
        let mut still_used = false;
        for f in &mut m.funcs {
            let mut dead_ac: HashSet<u32> = HashSet::default();
            for b in &f.blocks {
                for inst in &b.insts {
                    if matches!(inst_op(inst), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.len() >= 4
                        && inst[3] == lut.var_id
                    {
                        dead_ac.insert(inst[2]);
                    }
                }
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    if matches!(inst_op(inst), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.len() >= 4
                        && inst[3] == lut.var_id
                    {
                        continue;
                    }
                    for &w in &inst[1..] {
                        if dead_ac.contains(&w) || w == lut.var_id {
                            still_used = true;
                        }
                    }
                }
            }
            if !still_used {
                for b in &mut f.blocks {
                    b.insts.retain(|inst| {
                        !(matches!(inst_op(inst), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                            && inst.len() >= 4
                            && inst[3] == lut.var_id)
                    });
                }
            }
        }
        if !still_used {
            m.removed_globals.insert(lut.var_id);
            prune_dead_composite_init(m, lut.init_id);
            stats.lowered_vars += 1;
        }
    }
    stats
}

fn find_readonly_priv_luts(m: &ModuleIr) -> Vec<PrivArray> {
    let mut out = Vec::new();
    for inst in &m.preamble {
        if inst_op(inst) != OP_VARIABLE || inst.len() != 5 || inst[3] != SC_PRIVATE {
            continue;
        }
        let (ptr_ty, var_id, init_id) = (inst[1], inst[2], inst[4]);
        let Some(&(sc, arr_ty)) = m.ptr_info.get(&ptr_ty) else {
            continue;
        };
        if sc != SC_PRIVATE {
            continue;
        }
        let Some(&(inner_ty, outer_len_id)) = m.arr_info.get(&arr_ty) else {
            continue;
        };
        let Some(&outer_len) = m.const_u32.get(&outer_len_id) else {
            continue;
        };
        if outer_len == 0 {
            continue;
        }
        if inner_ty == m.uint_ty {
            let Some(elems) = m.comp_elems.get(&init_id) else {
                continue;
            };
            let mut vals = Vec::with_capacity(elems.len());
            let mut all_ok = true;
            for &e in elems {
                match m.const_u32.get(&e) {
                    Some(&v) => vals.push(v),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok && !vals.is_empty() {
                out.push(PrivArray {
                    var_id,
                    init_id,
                    elem_ty: m.uint_ty,
                    is_2d: false,
                    inner_len: vals.len(),
                    values: vals,
                });
            }
        } else if outer_len == 1
            && let Some(&(elem_ty, inner_len_id)) = m.arr_info.get(&inner_ty)
            && elem_ty == m.uint_ty
            && let Some(&inner_len) = m.const_u32.get(&inner_len_id)
            && let Some(outer_elems) = m.comp_elems.get(&init_id)
            && outer_elems.len() == 1
            && let Some(elems) = m.comp_elems.get(&outer_elems[0])
            && elems.len() == inner_len as usize
        {
            let mut vals = Vec::with_capacity(elems.len());
            let mut all_ok = true;
            for &e in elems {
                match m.const_u32.get(&e) {
                    Some(&v) => vals.push(v),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok && !vals.is_empty() {
                out.push(PrivArray {
                    var_id,
                    init_id,
                    elem_ty: m.uint_ty,
                    is_2d: true,
                    inner_len: vals.len(),
                    values: vals,
                });
            }
        }
    }
    out
}

fn is_provably_zero(id: u32, m: &ModuleIr, defs: &HashMap<u32, &[u32]>) -> bool {
    if m.const_u32.get(&id) == Some(&0) {
        return true;
    }
    if let Some(&inst) = defs.get(&id)
        && inst_op(inst) == OP_SHIFT_RIGHT_LOGICAL
        && inst.len() == 5
        && let Some(&sh) = m.const_u32.get(&inst[4])
        && sh < 32
        && let Some(ub) = upper_bound_u32(inst[3], m, defs)
    {
        return ub < (1u32 << sh);
    }
    false
}

fn upper_bound_u32(id: u32, m: &ModuleIr, defs: &HashMap<u32, &[u32]>) -> Option<u32> {
    if let Some(&v) = m.const_u32.get(&id) {
        return Some(v);
    }
    if is_mod6_rem(id, m, defs) {
        return Some(5);
    }
    let inst = *defs.get(&id)?;
    if inst_op(inst) == OP_EXT_INST
        && inst.len() == 7
        && inst[3] == m.glsl_ext
        && inst[4] == GLSL_UMIN
    {
        let a = upper_bound_u32(inst[5], m, defs);
        let b = upper_bound_u32(inst[6], m, defs);
        return match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        };
    }
    None
}

fn unwrap_bounded_index(
    id: u32,
    inner_len: usize,
    m: &ModuleIr,
    defs: &HashMap<u32, &[u32]>,
) -> (u32, usize) {
    if inner_len.is_power_of_two()
        && let Some(&inst) = defs.get(&id)
        && inst_op(inst) == OP_BITWISE_AND
        && inst.len() == 5
    {
        let mask = (inner_len - 1) as u32;
        let (a, b) = (inst[3], inst[4]);
        let src = if m.const_u32.get(&b) == Some(&mask) {
            Some(a)
        } else if m.const_u32.get(&a) == Some(&mask) {
            Some(b)
        } else {
            None
        };
        if let Some(s) = src
            && let Some(ub) = upper_bound_u32(s, m, defs)
            && (ub as usize) < inner_len
        {
            return (s, ub as usize);
        }
    }
    let mut ub_opt = upper_bound_u32(id, m, defs);
    if ub_opt.is_none() && is_mod6_rem(id, m, defs) {
        ub_opt = Some(5);
    }
    if let Some(ub) = ub_opt {
        return (id, (ub as usize).min(inner_len - 1));
    }
    (id, inner_len - 1)
}

enum LutPlan {
    BitPack((u32, u32, u32)), // (packed, bits_per_elem, mask)
    Select { default_val: u32, cases: Vec<(usize, u32)> },
}

fn compress_lut(slice: &[u32]) -> Option<(u32, Vec<(usize, u32)>)> {
    if slice.is_empty() {
        return None;
    }
    let mut freq: HashMap<u32, usize> = HashMap::default();
    for &v in slice {
        *freq.entry(v).or_insert(0) += 1;
    }
    let (&default_val, _) = freq
        .iter()
        .max_by_key(|&(val, cnt)| (*cnt, std::cmp::Reverse(*val)))?;
    let mut cases = Vec::new();
    for (k, &v) in slice.iter().enumerate() {
        if v != default_val {
            cases.push((k, v));
            if cases.len() > MAX_SELECT_CASES {
                return None;
            }
        }
    }
    Some((default_val, cases))
}
