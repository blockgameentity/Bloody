//! `VICTORY_COMPUTE_SLIM_V2=1` (default off; keyed in both shader caches): general post-emit
//! slimming pass stacked after `cull_mesh_slim` targeting remaining bloat in compute fixup,
//! compute-graph, meshlet culling, and instance culling kernels:
//!
//! 1. **Late `private_promote` re-run**: promotes `Private` vars left behind once `call_free` /
//!    `zero_redirect` / `cull_mesh_slim` eliminate helper reads (e.g. `%42..%44` in `6336e4df`,
//!    `%46..%48` in `814e62c4`).
//! 2. **`OpUConvert(32 -> 64)` compare narrowing**: rewrites unsigned/equality 64-bit compares
//!    against `K <= u32::MAX` (or another `OpUConvert(32 -> 64)`) directly to 32-bit compares, and
//!    folds compares against `K > u32::MAX`.
//! 3. **`OpSelect(c, v, 0)` zero-test & conjunction-atom canonicalization**: turns
//!    `Select(Select(c, v, 0) == 0, k, s)` into `Select(d, v, k)` whenever `d` has the exact
//!    flattened `OpLogicalAnd` atom set `atoms(c) ∪ {v != 0}` (collapsing duplicated fallback
//!    strides and their downstream `IMul`/`UMulExtended`/address chains).
//! 4. **Same-block alignment-mask factoring**: rewrites `(x + k) & m` to `(x & m) + k` for
//!    contiguous high-bit masks `m` when `(k & !m) == 0` and `(x & m)` already exists in the same
//!    block (or drops `& m` when `x` is already proved aligned).
//! 5. **Same-block `OpIMul` / `OpUMulExtended` pairing**: reuses `CompositeExtract(umul, 0)` when
//!    an exact `OpUMulExtended(a, b)` already exists in the same block at or before `OpIMul`.
//! 6. **Sound FP / `legacy_mul` cleanups & live-dword-gated loop-body invariant preheader hoist**
//!    ([`compute_slim_v2_fp`]).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

#[path = "compute_slim_v2_fp.rs"]
mod fp;
#[path = "compute_slim_v2_ir.rs"]
mod ir;
#[path = "compute_slim_v2_sel.rs"]
mod sel;

use self::ir::{Blk, ModInfo, build_cfg_preds, def_id_w, rebuild_module, scan_info, split_blocks};
use self::sel::{
    collect_and_atoms, find_sel_nonzero_cond, match_sel_zero_fallback, try_narrow_u64_cmp,
};
use super::guard_spv::{
    OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_LOGICAL_AND, OP_SELECT, OP_ULE, OP_ULT, encode,
    find_functions, rewrite_values, to_words,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) priv_promoted: usize,
    pub(super) u64_cmp_narrowed: usize,
    pub(super) sel_zero_canon: usize,
    pub(super) align_masked: usize,
    pub(super) umul_lo_reused: usize,
    pub(super) fp_simplified: usize,
    pub(super) loop_hoisted: usize,
    pub(super) post_gvn_dce: usize,
}

impl Stats {
    pub(super) fn any(self) -> bool {
        self.priv_promoted
            + self.u64_cmp_narrowed
            + self.sel_zero_canon
            + self.align_masked
            + self.umul_lo_reused
            + self.fp_simplified
            + self.loop_hoisted
            + self.post_gvn_dce
            > 0
    }
    pub(super) fn add(&mut self, o: Stats) {
        self.priv_promoted += o.priv_promoted;
        self.u64_cmp_narrowed += o.u64_cmp_narrowed;
        self.sel_zero_canon += o.sel_zero_canon;
        self.align_masked += o.align_masked;
        self.umul_lo_reused += o.umul_lo_reused;
        self.fp_simplified += o.fp_simplified;
        self.loop_hoisted += o.loop_hoisted;
        self.post_gvn_dce += o.post_gvn_dce;
    }
}

/// Whether `VICTORY_COMPUTE_SLIM_V2` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_COMPUTE_SLIM_V2").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_COMPUTE_SLIM_V2=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs all `compute_slim_v2` sub-passes on `bytes`, returning `None` if unchanged.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

fn max_fn_peak(bytes: &[u8]) -> usize {
    let Some((w, insts)) = to_words(bytes) else { return 0 };
    let Some(info) = scan_info(&w, &insts) else { return 0 };
    let mut peak = 0usize;
    for (fs, fe) in find_functions(&insts) {
        if let Some((_, blocks, _)) = split_blocks(&w, &insts[fs..=fe]) {
            if blocks.len() > 512 { return 0; }
            let (_, succs, _, _) = build_cfg_preds(&blocks);
            peak = peak.max(fp::peak_live_dwords(&blocks, &succs, &info));
        }
    }
    peak
}

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();
    if let Some(promoted) = super::private_promote::run_with_min_loads(&cur, 1) {
        total.priv_promoted += 1;
        cur = promoted;
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = rewrite_module(&cur) {
            cur = next;
            total.add(st);
            changed = true;
        }
        if let Some(g) = super::late_gvn::run_extended(&cur) {
            if max_fn_peak(&g) <= max_fn_peak(&cur) {
                cur = g;
                total.post_gvn_dce += 1;
                changed = true;
            }
        }
        if let Some(d) = super::guard_coalesce::pure_dce(&cur) {
            cur = d;
            total.post_gvn_dce += 1;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    if let Some((hoisted, n)) = fp::hoist_loop_body_invariant(&cur) {
        cur = hoisted;
        total.loop_hoisted += n;
        if let Some(d) = super::guard_coalesce::pure_dce(&cur) {
            cur = d;
        }
    }
    if !total.any() || cur == bytes {
        return None;
    }
    Some((cur, total))
}

#[inline]
pub(super) fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&n) = alias.get(&id) {
        if n == id {
            break;
        }
        id = n;
    }
    id
}

fn rewrite_module(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = scan_info(&w, &insts)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let funcs = find_functions(&insts);
    let (mut bound, mut new_consts, mut deleted, mut blobs) =
        (w[3], Vec::new(), HashSet::new(), Vec::new());
    let mut total = Stats::default();
    for &(fs, fe) in &funcs {
        let Some((prefix, mut blocks, fn_end)) = split_blocks(&w, &insts[fs..=fe]) else {
            continue;
        };
        let st = optimize_fn(&mut blocks, &mut info, &mut bound, &mut new_consts, &mut deleted);
        if st.any() {
            total.add(st);
            let mut blob = Vec::new();
            for p in prefix {
                blob.extend_from_slice(&p);
            }
            for b in blocks {
                blob.extend_from_slice(&b.label_w);
                for iw in b.insts {
                    blob.extend_from_slice(&iw);
                }
            }
            blob.extend_from_slice(&fn_end);
            blobs.push((fs, fe, blob));
        }
    }
    if !total.any() {
        return None;
    }
    Some((rebuild_module(&w, &insts, first_fn, bound, &new_consts, &blobs, &deleted), total))
}

fn optimize_fn(
    blocks: &mut [Blk],
    info: &mut ModInfo,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
    deleted: &mut HashSet<u32>,
) -> Stats {
    let (_, _, _, iv) = build_cfg_preds(blocks);
    let mut st = Stats::default();
    let mut defs: HashMap<u32, (usize, Vec<u32>)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            if let Some(id) = def_id_w(iw) {
                defs.insert(id, (bi, iw.clone()));
            }
        }
    }
    let mut atoms_cache: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut and_by_atoms: HashMap<Vec<u32>, Vec<(usize, u32)>> = HashMap::new();
    let mut neq_zero_by_val: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    let mut not_by_val: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    let mut u2l_src: HashMap<u32, (u32, u32)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            let op = iw[0] & 0xffff;
            if op == OP_INOT_EQUAL && iw.len() == 5 && iw[1] == info.bool_ty {
                if info.is_int_zero(iw[4]) {
                    neq_zero_by_val.entry(iw[3]).or_default().push((bi, iw[2]));
                } else if info.is_int_zero(iw[3]) {
                    neq_zero_by_val.entry(iw[4]).or_default().push((bi, iw[2]));
                }
            } else if op == OP_LOGICAL_NOT && iw.len() == 4 && iw[1] == info.bool_ty {
                not_by_val.entry(iw[3]).or_default().push((bi, iw[2]));
            } else if op == OP_UCONVERT
                && iw.len() == 4
                && info.int_width.get(&iw[1]) == Some(&64)
                && let Some((_, sw)) = defs.get(&iw[3])
                && info.int_width.get(&sw[1]) == Some(&32)
            {
                u2l_src.insert(iw[2], (iw[3], sw[1]));
            } else if op == OP_LOGICAL_AND && iw.len() == 5 && iw[1] == info.bool_ty {
                let mut at = Vec::new();
                collect_and_atoms(iw[3], &defs, &mut atoms_cache, &mut at, 0);
                collect_and_atoms(iw[4], &defs, &mut atoms_cache, &mut at, 0);
                at.sort_unstable();
                at.dedup();
                atoms_cache.insert(iw[2], at.clone());
                and_by_atoms.entry(at).or_default().push((bi, iw[2]));
            }
        }
    }
    let find_dom = |map: &HashMap<u32, Vec<(usize, u32)>>, k: u32, bi: usize| -> Option<u32> {
        map.get(&k)?.iter().find(|&&(db, _)| iv.contains(db, bi)).map(|&(_, id)| id)
    };
    let find_and = |target: &[u32], bi: usize| -> Option<u32> {
        if target.len() == 1 {
            let x = target[0];
            return defs.get(&x).is_some_and(|&(db, _)| iv.contains(db, bi)).then_some(x);
        }
        and_by_atoms.get(target)?.iter().find(|&&(db, _)| iv.contains(db, bi)).map(|&(_, id)| id)
    };

    let mut alias: HashMap<u32, u32> = HashMap::new();
    for (bi, b) in blocks.iter_mut().enumerate() {
        // Pair `OpIMul(a, b)` with a later `OpUMulExtended(a, b)` in the same block (hoisting the
        // pure `OpUMulExtended` to `OpIMul` so hardware emits one IMAD.LO+HI instead of two LO).
        let mut mul_pos: HashMap<(u32, u32, u32), usize> = HashMap::new();
        let mut hoist_at: HashMap<usize, (Vec<u32>, Vec<u32>)> = HashMap::new();
        let mut drop_ui: HashSet<usize> = HashSet::new();
        for (ii, iw) in b.insts.iter().enumerate() {
            let op = iw[0] & 0xffff;
            if op == OP_IMUL && iw.len() == 5 && info.int_width.get(&iw[1]) == Some(&32) {
                mul_pos.entry((iw[1], iw[3].min(iw[4]), iw[3].max(iw[4]))).or_insert(ii);
            } else if op == OP_UMUL_EXT && iw.len() == 5
                && let Some(mems) = info.struct_members.get(&iw[1])
                && mems.len() == 2 && mems[0] == mems[1] && info.int_width.get(&mems[0]) == Some(&32)
                && let Some(mi) = mul_pos.remove(&(mems[0], iw[3].min(iw[4]), iw[3].max(iw[4])))
                && !info.dec_other.contains(&b.insts[mi][2])
            {
                let ext_lo = encode(OP_COMPOSITE_EXTRACT, &[mems[0], b.insts[mi][2], iw[2], 0]);
                hoist_at.insert(mi, (iw.clone(), ext_lo));
                drop_ui.insert(ii);
                st.umul_lo_reused += 1;
            }
        }
        if !hoist_at.is_empty() {
            let mut rebuilt = Vec::with_capacity(b.insts.len());
            for (ii, iw) in b.insts.drain(..).enumerate() {
                if drop_ui.contains(&ii) { continue; }
                if let Some((ext_iw, ext_lo)) = hoist_at.remove(&ii) {
                    rebuilt.push(ext_iw);
                    rebuilt.push(ext_lo);
                } else {
                    rebuilt.push(iw);
                }
            }
            b.insts = rebuilt;
        }
        let mut aligned_in_blk: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut aligned_vals: HashMap<u32, u32> = HashMap::new();
        let mut umul_in_blk: HashMap<(u32, u32, u32), u32> = HashMap::new();
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            if op == OP_BITWISE_AND && iw.len() == 5 && info.int_width.get(&iw[1]) == Some(&32) {
                if let Some(&(_, m)) = info.const_int.get(&iw[4]) {
                    let m32 = m as u32;
                    let low = !m32;
                    if low != 0 && (low & (low + 1)) == 0 {
                        if let Some((_, addw)) = defs.get(&iw[3])
                            && (addw[0] & 0xffff) == OP_IADD && addw.len() == 5 && addw[1] == iw[1]
                        {
                            let (x, k_id) = if info.const_int.contains_key(&addw[4]) {
                                (addw[3], addw[4])
                            } else if info.const_int.contains_key(&addw[3]) {
                                (addw[4], addw[3])
                            } else {
                                (0, 0)
                            };
                            if x != 0 && (info.const_int[&k_id].1 as u32 & low) == 0 {
                                if aligned_vals.get(&x).is_some_and(|&xm| (xm & low) == 0) {
                                    alias.insert(iw[2], iw[3]);
                                    deleted.insert(iw[2]);
                                    st.align_masked += 1;
                                    continue;
                                }
                                if let Some(&ax) = aligned_in_blk.get(&(iw[1], x, m32)) {
                                    *iw = encode(OP_IADD, &[iw[1], iw[2], ax, k_id]);
                                    aligned_vals.insert(iw[2], m32);
                                    st.align_masked += 1;
                                    continue;
                                }
                            }
                        }
                        aligned_in_blk.insert((iw[1], iw[3], m32), iw[2]);
                        aligned_vals.insert(iw[2], m32);
                    }
                }
            } else if op == OP_SHL && iw.len() == 5 && info.int_width.get(&iw[1]) == Some(&32)
                && let Some(&(_, sh)) = info.const_int.get(&iw[4])
                && sh < 32
            {
                aligned_vals.insert(iw[2], u32::MAX.wrapping_shl(sh as u32));
            } else if op == OP_UMUL_EXT && iw.len() == 5
                && let Some(mems) = info.struct_members.get(&iw[1])
                && mems.len() == 2 && mems[0] == mems[1] && info.int_width.get(&mems[0]) == Some(&32)
            {
                umul_in_blk.insert((mems[0], iw[3].min(iw[4]), iw[3].max(iw[4])), iw[2]);
            } else if op == OP_IMUL && iw.len() == 5 && info.int_width.get(&iw[1]) == Some(&32) {
                if let Some(&ext) = umul_in_blk.get(&(iw[1], iw[3].min(iw[4]), iw[3].max(iw[4]))) {
                    *iw = encode(OP_COMPOSITE_EXTRACT, &[iw[1], iw[2], ext, 0]);
                    st.umul_lo_reused += 1;
                    continue;
                }
            }
            if matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_IEQUAL | OP_INOT_EQUAL)
                && iw.len() == 5 && iw[1] == info.bool_ty && !info.dec_other.contains(&iw[2])
                && let Some(rep) = try_narrow_u64_cmp(iw, op, &u2l_src, info, bound, new_consts)
            {
                if let Some(single) = rep.strip_alias {
                    alias.insert(iw[2], single);
                    deleted.insert(iw[2]);
                } else if let Some(new_iw) = rep.inst {
                    *iw = new_iw;
                }
                st.u64_cmp_narrowed += 1;
                continue;
            }
            if op == OP_SELECT && iw.len() == 6 && !info.dec_other.contains(&iw[2])
                && let Some((d, v, k)) = match_sel_zero_fallback(
                    iw[3], iw[4], iw[5], bi, &defs, info, &iv, &atoms_cache,
                    &neq_zero_by_val, &find_dom, &find_and,
                )
            {
                *iw = encode(OP_SELECT, &[iw[1], iw[2], d, v, k]);
                st.sel_zero_canon += 1;
                continue;
            }
            if op == OP_IEQUAL && iw.len() == 5 && iw[1] == info.bool_ty && !info.dec_other.contains(&iw[2]) {
                let s = if info.is_int_zero(iw[4]) { iw[3] } else if info.is_int_zero(iw[3]) { iw[4] } else { 0 };
                if s != 0 && let Some((_, sw)) = defs.get(&s)
                    && (sw[0] & 0xffff) == OP_SELECT && sw.len() == 6 && info.is_int_zero(sw[5])
                    && let Some(d) = find_sel_nonzero_cond(
                        sw[3], sw[4], bi, &defs, info, &iv, &atoms_cache,
                        &neq_zero_by_val, &find_dom, &find_and,
                    )
                    && let Some(nd) = find_dom(&not_by_val, d, bi)
                {
                    alias.insert(iw[2], nd);
                    deleted.insert(iw[2]);
                    st.sel_zero_canon += 1;
                }
            }
        }
    }
    st.fp_simplified += fp::simplify_fp(blocks, info, bound, new_consts, &mut alias, deleted);
    if !alias.is_empty() {
        for b in blocks.iter_mut() {
            for iw in &mut b.insts {
                let op = iw[0] & 0xffff;
                if !matches!(op, OP_LABEL | OP_FUNCTION_END) {
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
            }
            b.insts.retain(|iw| def_id_w(iw).is_none_or(|id| !alias.contains_key(&id)));
        }
    }
    st
}

#[cfg(test)]
#[path = "tests_compute_slim_v2.rs"]
mod tests;
