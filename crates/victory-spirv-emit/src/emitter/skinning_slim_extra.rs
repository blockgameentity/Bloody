//! Additional strictly sound, `NoContraction`-safe optimizations for
//! [`super::skinning_slim`] (`VICTORY_SKINNING_SLIM=1`):
//! - [`dedup_phis`]: deduplicates identical `OpPhi` instructions within a block
//!   (same result type and identical `(value, label)` incoming edge multiset).
//! - [`promote_private_locals`]: promotes non-escaping single-function
//!   `StorageClass::Private` scalar variables written in an entry block and one
//!   branch block of a diamond header (e.g. `41fa1c8d`'s `%42` guard-table flag).
//! - [`fold_smax_cmp_and_u64`]:
//!   - `OpULessThanEqual(k, SMax(x, 0))` / `OpUGreaterThanEqual(SMax(x, 0), k)`
//!     (and `UConvert<u64>` wrappers) for `1 <= k <= 0x7FFF_FFFF` -> `OpSGreaterThanEqual(x, k)`.
//!   - `OpULessThan(k, SMax(x, 0))` / `OpUGreaterThan(SMax(x, 0), k)`
//!     for `0 <= k < 0x7FFF_FFFF` -> `OpSGreaterThan(x, k)`.
//!   - `OpUConvert<u64>(x) cmp_u k` (for `k <= u32::MAX`) -> `x cmp_u u32(k)`.
//!   - `u32(u64(x) << k) >> k` (for `1 <= k < 32`) -> `x & ((1 << (32 - k)) - 1)`.
//! - [`prune_dangling_decorations`]: removes `OpDecorate` / `OpDecorateId` /
//!   `OpDecorateString` targeting IDs no longer defined anywhere in the module.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION, OP_SELECTION_MERGE, find_functions, to_bytes,
    to_words,
};
use super::ir::{
    FnBlocks, GLSL_SMAX, ModMeta, OP_ACCESS_CHAIN, OP_BITWISE_AND, OP_EXT_INST, OP_LOAD, OP_PHI,
    OP_SELECT, OP_SHIFT_LEFT, OP_SHIFT_RIGHT, OP_STORE, OP_UCONVERT, OP_UGT, OP_UGT_EQ, OP_ULE,
    OP_ULT, enc, flatten_remap, inst_def, inst_op, inst_ref_ids, remap_inst,
};

const OP_SGTE: u32 = Op::SGreaterThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExtraStats {
    pub(crate) dup_phis: usize,
    pub(crate) priv_promoted: usize,
    pub(crate) smax_cmp: usize,
    pub(crate) uconv_cmp: usize,
    pub(crate) u64_mask: usize,
    pub(crate) dangling_dec: usize,
}

impl ExtraStats {
    pub(crate) fn any(self) -> bool {
        self.dup_phis > 0
            || self.priv_promoted > 0
            || self.smax_cmp > 0
            || self.uconv_cmp > 0
            || self.u64_mask > 0
            || self.dangling_dec > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.dup_phis += o.dup_phis;
        self.priv_promoted += o.priv_promoted;
        self.smax_cmp += o.smax_cmp;
        self.uconv_cmp += o.uconv_cmp;
        self.u64_mask += o.u64_mask;
        self.dangling_dec += o.dangling_dec;
    }
}

/// Runs `dedup_phis`, `promote_private_locals`, and `fold_smax_cmp_and_u64`.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, ExtraStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut parsed: Vec<FnBlocks> = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        parsed.push(FnBlocks::split(&w, &insts[fs..=fe])?);
    }
    let mut stats = ExtraStats {
        priv_promoted: promote_private_locals(&mut parsed, &mut meta),
        ..Default::default()
    };
    for fb in &mut parsed {
        stats.dup_phis += dedup_phis(fb);
        let (sc, uc, um) = fold_smax_cmp_and_u64(fb, &mut meta);
        stats.smax_cmp += sc;
        stats.uconv_cmp += uc;
        stats.u64_mask += um;
    }
    if !stats.any() {
        return None;
    }
    let fn_words = parsed.into_iter().map(FnBlocks::into_words).collect();
    Some((meta.finish(fn_words), stats))
}

/// Deduplicates identical `OpPhi` instructions inside each basic block.
pub(super) fn dedup_phis(fb: &mut FnBlocks) -> usize {
    let mut replace: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &mut fb.blocks {
        let mut seen: HashMap<(u32, Vec<(u32, u32)>), u32> = HashMap::default();
        let mut dead: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter().enumerate() {
            if inst_op(inst) != OP_PHI || inst.len() < 5 || (inst.len() - 3) % 2 != 0 {
                continue;
            }
            let mut pairs: Vec<(u32, u32)> =
                inst[3..].as_chunks::<2>().0.iter().map(|&[v, l]| (v, l)).collect();
            pairs.sort_unstable();
            let key = (inst[1], pairs);
            if let Some(&prev) = seen.get(&key) {
                replace.insert(inst[2], prev);
                dead.insert(ii);
            } else {
                seen.insert(key, inst[2]);
            }
        }
        if !dead.is_empty() {
            let mut keep = Vec::with_capacity(body.len() - dead.len());
            for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                if !dead.contains(&ii) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
    }
    let count = replace.len();
    if count > 0 {
        flatten_remap(&mut replace);
        for (_, body) in &mut fb.blocks {
            for inst in body {
                remap_inst(inst, &replace);
            }
        }
    }
    count
}

/// Promotes non-escaping single-function `StorageClass::Private` scalar variables
/// that follow the guard-header diamond pattern:
///   `entry`: `OpStore %v %val0`, `OpSelectionMerge %merge`, `OpBranchConditional %c %then %merge`
///   `then`:  `OpStore %v %val1`, `OpBranch %merge`
/// where `%v` is never stored anywhere else and never read outside blocks dominated by `%merge`.
fn promote_private_locals(parsed: &mut [FnBlocks], meta: &mut ModMeta) -> usize {
    // Collect Private scalar vars without initializers that are referenced in exactly 1 function.
    let mut priv_vars: HashMap<u32, u32> = HashMap::default();
    for p in &meta.preamble {
        if inst_op(p) == super::ir::OP_VARIABLE
            && p.len() == 4
            && p[3] == StorageClass::Private as u32
            && let Some(&(_, elem_ty)) = meta.ptr_sc.get(&p[1])
            && Some(elem_ty) == meta.u32_ty
        {
            priv_vars.insert(p[2], elem_ty);
        }
    }
    if priv_vars.is_empty() {
        return 0;
    }
    let mut ref_fns: HashMap<u32, HashSet<usize>> = HashMap::default();
    let mut escaped: HashSet<u32> = HashSet::default();
    for (fi, fb) in parsed.iter().enumerate() {
        for (_, body) in &fb.blocks {
            for inst in body {
                let op = inst_op(inst);
                match op {
                    OP_LOAD if inst.len() == 4 && priv_vars.contains_key(&inst[3]) => {
                        ref_fns.entry(inst[3]).or_default().insert(fi);
                    }
                    OP_STORE if inst.len() == 3 && priv_vars.contains_key(&inst[1]) => {
                        ref_fns.entry(inst[1]).or_default().insert(fi);
                        if priv_vars.contains_key(&inst[2]) {
                            escaped.insert(inst[2]);
                        }
                    }
                    OP_ACCESS_CHAIN => {
                        inst_ref_ids(inst, |id| {
                            if priv_vars.contains_key(&id) {
                                escaped.insert(id);
                            }
                        });
                    }
                    _ => {
                        inst_ref_ids(inst, |id| {
                            if priv_vars.contains_key(&id) {
                                escaped.insert(id);
                            }
                        });
                    }
                }
            }
        }
    }

    let mut promoted = 0usize;
    for (fi, fb) in parsed.iter_mut().enumerate() {
        if fb.blocks.len() < 3 {
            continue;
        }
        let l2i: HashMap<u32, usize> =
            fb.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        let entry = &fb.blocks[0].1;
        if entry.len() < 2 {
            continue;
        }
        let (sm, br) = (&entry[entry.len() - 2], &entry[entry.len() - 1]);
        if inst_op(sm) != OP_SELECTION_MERGE || inst_op(br) != OP_BRANCH_CONDITIONAL || br.len() != 4
        {
            continue;
        }
        let merge_lbl = sm[1];
        let cond = br[1];
        let (then_lbl, else_lbl) = (br[2], br[3]);
        let (then_is_true, then_lbl) = if else_lbl == merge_lbl {
            (true, then_lbl)
        } else if then_lbl == merge_lbl {
            (false, else_lbl)
        } else {
            continue;
        };
        let (Some(&then_i), Some(&merge_i)) = (l2i.get(&then_lbl), l2i.get(&merge_lbl)) else {
            continue;
        };
        if then_i == 0 || merge_i == 0 || then_i == merge_i {
            continue;
        }
        let then_body = &fb.blocks[then_i].1;
        if then_body.last().is_none_or(|t| inst_op(t) != OP_BRANCH || t[1] != merge_lbl) {
            continue;
        }
        let (idom, preds) = super::ir::compute_idom(&fb.blocks);
        if preds[then_i].len() != 1 || preds[then_i][0] != 0 || preds[merge_i].len() != 2 {
            continue;
        }
        // Find Private vars stored only in block 0 (once) and `then_i` (once), never loaded in 0/`then_i`.
        let mut entry_st: HashMap<u32, (usize, u32)> = HashMap::default();
        let mut then_st: HashMap<u32, (usize, u32)> = HashMap::default();
        let mut bad_vars: HashSet<u32> = HashSet::default();
        for (ii, inst) in fb.blocks[0].1.iter().enumerate() {
            if inst_op(inst) == OP_STORE && inst.len() == 3 && priv_vars.contains_key(&inst[1]) {
                if entry_st.insert(inst[1], (ii, inst[2])).is_some() {
                    bad_vars.insert(inst[1]);
                }
            } else if inst_op(inst) == OP_LOAD && inst.len() == 4 && priv_vars.contains_key(&inst[3])
            {
                bad_vars.insert(inst[3]);
            }
        }
        for (ii, inst) in fb.blocks[then_i].1.iter().enumerate() {
            if inst_op(inst) == OP_STORE && inst.len() == 3 && priv_vars.contains_key(&inst[1]) {
                if then_st.insert(inst[1], (ii, inst[2])).is_some() {
                    bad_vars.insert(inst[1]);
                }
            } else if inst_op(inst) == OP_LOAD && inst.len() == 4 && priv_vars.contains_key(&inst[3])
            {
                bad_vars.insert(inst[3]);
            }
        }
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            if bi == 0 || bi == then_i {
                continue;
            }
            for inst in body {
                if inst_op(inst) == OP_STORE && inst.len() == 3 && priv_vars.contains_key(&inst[1])
                {
                    bad_vars.insert(inst[1]);
                } else if inst_op(inst) == OP_LOAD
                    && inst.len() == 4
                    && priv_vars.contains_key(&inst[3])
                    && !super::ir::dominates(&idom, merge_i, bi)
                {
                    bad_vars.insert(inst[3]);
                }
            }
        }
        let mut cand_vars: Vec<u32> = entry_st.keys().copied().collect();
        cand_vars.sort_unstable();
        let mut replace: HashMap<u32, u32> = HashMap::default();
        let mut new_phis: Vec<Vec<u32>> = Vec::new();
        let mut drop_entry: HashSet<usize> = HashSet::default();
        let mut drop_then: HashSet<usize> = HashSet::default();
        let mut drop_loads: HashSet<(usize, usize)> = HashSet::default();
        for v in cand_vars {
            if escaped.contains(&v)
                || bad_vars.contains(&v)
                || ref_fns.get(&v).is_none_or(|s| s.len() != 1 || !s.contains(&fi))
            {
                continue;
            }
            let (Some(&(ei, ev)), Some(&(ti, tv))) = (entry_st.get(&v), then_st.get(&v)) else {
                continue;
            };
            let ty = priv_vars[&v];
            let res = meta.fresh_id();
            let entry_lbl = fb.blocks[0].0;
            // Use `OpSelect` when both values are constants (no extra Phi live range!);
            // otherwise emit a clean `OpPhi`.
            if meta.const_u32.contains_key(&ev) && meta.const_u32.contains_key(&tv) {
                let (t_val, f_val) = if then_is_true { (tv, ev) } else { (ev, tv) };
                new_phis.push(enc(OP_SELECT, &[ty, res, cond, t_val, f_val]));
            } else {
                new_phis.push(enc(OP_PHI, &[ty, res, ev, entry_lbl, tv, then_lbl]));
            }
            drop_entry.insert(ei);
            drop_then.insert(ti);
            for (bi, (_, body)) in fb.blocks.iter().enumerate() {
                for (ii, inst) in body.iter().enumerate() {
                    if inst_op(inst) == OP_LOAD && inst.len() == 4 && inst[3] == v {
                        replace.insert(inst[2], res);
                        drop_loads.insert((bi, ii));
                    }
                }
            }
            promoted += 1;
        }
        if new_phis.is_empty() {
            continue;
        }
        // Keep `OpPhi` before `OpSelect` in `merge_i`.
        new_phis.sort_by_key(|inst| if inst_op(inst) == OP_PHI { 0 } else { 1 });
        let mut phis_only = Vec::new();
        let mut sels_only = Vec::new();
        for inst in new_phis {
            if inst_op(&inst) == OP_PHI {
                phis_only.push(inst);
            } else {
                sels_only.push(inst);
            }
        }
        let mut keep_entry = Vec::with_capacity(fb.blocks[0].1.len() - drop_entry.len());
        for (ii, inst) in std::mem::take(&mut fb.blocks[0].1).into_iter().enumerate() {
            if !drop_entry.contains(&ii) {
                keep_entry.push(inst);
            }
        }
        fb.blocks[0].1 = keep_entry;
        let mut keep_then = Vec::with_capacity(fb.blocks[then_i].1.len() - drop_then.len());
        for (ii, inst) in std::mem::take(&mut fb.blocks[then_i].1).into_iter().enumerate() {
            if !drop_then.contains(&ii) {
                keep_then.push(inst);
            }
        }
        fb.blocks[then_i].1 = keep_then;
        for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
            let mut keep = Vec::with_capacity(body.len());
            for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                if !drop_loads.contains(&(bi, ii)) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
        // Insert Phis at index 0 of merge, Selects right after existing Phis.
        let mbody = &mut fb.blocks[merge_i].1;
        let phi_end = mbody.iter().take_while(|i| inst_op(i) == OP_PHI).count();
        mbody.splice(phi_end..phi_end, sels_only);
        mbody.splice(0..0, phis_only);
        flatten_remap(&mut replace);
        for (_, body) in &mut fb.blocks {
            for inst in body {
                remap_inst(inst, &replace);
            }
        }
    }
    promoted
}

/// Folds `k <=_u SMax(x, 0)` -> `x >=_s k`, `k <_u SMax(x, 0)` -> `x >_s k`,
/// `u64(x) cmp_u k` -> `x cmp_u u32(k)`, and `u32(u64(x) << k) >> k` -> `x & mask`.
fn fold_smax_cmp_and_u64(fb: &mut FnBlocks, meta: &mut ModMeta) -> (usize, usize, usize) {
    let (Some(u32_ty), Some(u64_ty)) = (meta.u32_ty, meta.u64_ty) else {
        return (0, 0, 0);
    };
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                defs.insert(d, inst.clone());
            }
        }
    }
    let const_u32_or_u64 = |id: u32, meta: &ModMeta| -> Option<u32> {
        if let Some(&v) = meta.const_u32.get(&id) {
            return Some(v);
        }
        meta.const_u64.get(&id).and_then(|&v| u32::try_from(v).ok())
    };
    let unwrap_uconv = |id: u32| -> Option<u32> {
        let di = defs.get(&id)?;
        (inst_op(di) == OP_UCONVERT
            && di.len() == 4
            && di[1] == u64_ty
            && meta.type_of_id.get(&di[3]) == Some(&u32_ty))
        .then(|| di[3])
    };
    let match_smax0 = |id: u32| -> Option<u32> {
        let di = defs.get(&id)?;
        if inst_op(di) != OP_EXT_INST || di.len() != 7 || di[3] != meta.glsl_id || di[4] != GLSL_SMAX
        {
            return None;
        }
        if meta.const_u32.get(&di[6]) == Some(&0) {
            Some(di[5])
        } else if meta.const_u32.get(&di[5]) == Some(&0) {
            Some(di[6])
        } else {
            None
        }
    };

    let (mut smax_cmp, mut uconv_cmp, mut u64_mask) = (0usize, 0usize, 0usize);
    // Defer `meta.get_or_add_u32_const` until after read-only analysis borrows drop.
    enum Pending {
        Mask { bi: usize, ii: usize, id: u32, x: u32, val: u32 },
        SmaxCmp { bi: usize, ii: usize, op: u32, ty: u32, id: u32, x: u32, val: u32 },
        UconvCmp { bi: usize, ii: usize, op: u32, ty: u32, id: u32, x: u32, val: u32, k_lhs: bool },
    }
    let mut pending: Vec<Pending> = Vec::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for (ii, inst) in body.iter().enumerate() {
            let op = inst_op(inst);
            // Rule 1: `u32(u64(x) << k) >> k` -> `x & ((1 << (32 - k)) - 1)`.
            if op == OP_SHIFT_RIGHT
                && inst.len() == 5
                && inst[1] == u32_ty
                && let Some(k) = const_u32_or_u64(inst[4], meta)
                && (1..32).contains(&k)
                && let Some(uc32) = defs.get(&inst[3])
                && inst_op(uc32) == OP_UCONVERT
                && uc32.len() == 4
                && let Some(shl) = defs.get(&uc32[3])
                && inst_op(shl) == OP_SHIFT_LEFT
                && shl.len() == 5
                && shl[1] == u64_ty
                && const_u32_or_u64(shl[4], meta) == Some(k)
                && let Some(x) = unwrap_uconv(shl[3])
            {
                pending.push(Pending::Mask { bi, ii, id: inst[2], x, val: (1u32 << (32 - k)) - 1 });
                u64_mask += 1;
                continue;
            }
            if !matches!(op, OP_ULE | OP_ULT | OP_UGT | OP_UGT_EQ) || inst.len() != 5 {
                continue;
            }
            let (ty, id, a, b) = (inst[1], inst[2], inst[3], inst[4]);
            // Rule 2: `k <=_u SMax(x, 0)` (or reversed) / `k <_u SMax(x, 0)` (incl. UConvert<u64>).
            let (k_id, rhs_id, is_le) = match op {
                OP_ULE => (a, b, true),
                OP_UGT_EQ => (b, a, true),
                OP_ULT => (a, b, false),
                _ => (b, a, false),
            };
            if let Some(k) = const_u32_or_u64(k_id, meta)
                && if is_le { (1..=0x7FFF_FFFF).contains(&k) } else { k < 0x7FFF_FFFF }
                && let Some(x) = match_smax0(unwrap_uconv(rhs_id).unwrap_or(rhs_id))
                && meta.type_of_id.get(&x) == Some(&u32_ty)
            {
                let nop = if is_le { OP_SGTE } else { OP_SGT };
                pending.push(Pending::SmaxCmp { bi, ii, op: nop, ty, id, x, val: k });
                smax_cmp += 1;
                continue;
            }
            // Rule 3: `UConvert<u64>(x) cmp_u k` -> `x cmp_u u32(k)`.
            if let (Some(x), Some(&kv)) = (unwrap_uconv(a), meta.const_u64.get(&b))
                && let Ok(val) = u32::try_from(kv)
            {
                pending.push(Pending::UconvCmp { bi, ii, op, ty, id, x, val, k_lhs: false });
                uconv_cmp += 1;
            } else if let (Some(&kv), Some(x)) = (meta.const_u64.get(&a), unwrap_uconv(b))
                && let Ok(val) = u32::try_from(kv)
            {
                pending.push(Pending::UconvCmp { bi, ii, op, ty, id, x, val, k_lhs: true });
                uconv_cmp += 1;
            }
        }
    }
    for p in pending {
        match p {
            Pending::Mask { bi, ii, id, x, val } => {
                if let Some(mask_id) = meta.get_or_add_u32_const(val) {
                    fb.blocks[bi].1[ii] = enc(OP_BITWISE_AND, &[u32_ty, id, x, mask_id]);
                } else {
                    u64_mask -= 1;
                }
            }
            Pending::SmaxCmp { bi, ii, op, ty, id, x, val } => {
                if let Some(k32) = meta.get_or_add_u32_const(val) {
                    fb.blocks[bi].1[ii] = enc(op, &[ty, id, x, k32]);
                } else {
                    smax_cmp -= 1;
                }
            }
            Pending::UconvCmp { bi, ii, op, ty, id, x, val, k_lhs } => {
                if let Some(k32) = meta.get_or_add_u32_const(val) {
                    let (lhs, rhs) = if k_lhs { (k32, x) } else { (x, k32) };
                    fb.blocks[bi].1[ii] = enc(op, &[ty, id, lhs, rhs]);
                } else {
                    uconv_cmp -= 1;
                }
            }
        }
    }
    (smax_cmp, uconv_cmp, u64_mask)
}

/// Drops `OpDecorate` / `OpDecorateId` / `OpDecorateString` targeting IDs no longer
/// defined anywhere in the module. Keeps all decorations whose target appears in any
/// non-annotation preamble instruction (types, constants, variables, imports) or as a
/// function/body result ID.
pub(super) fn prune_dangling_decorations(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut defined: HashSet<u32> = HashSet::default();
    for (idx, &i) in insts.iter().enumerate() {
        let iw = &w[i.at..i.at + i.len];
        if let Some(Some(slot)) = defined_id_index(i.op as u16)
            && let Some(&id) = iw.get(1 + slot)
        {
            defined.insert(id);
        } else if idx < first_fn
            && !matches!(
                i.op,
                OP_DECORATE
                    | OP_DECORATE_ID
                    | OP_DECORATE_STRING
                    | 72 /* OpMemberDecorate */
                    | 5633 /* OpMemberDecorateString */
                    | 5 /* OpName */
                    | 6 /* OpMemberName */
                    | 15 /* OpEntryPoint */
                    | 16 /* OpExecutionMode */
                    | 331 /* OpExecutionModeId */
            )
            && iw.len() >= 2
        {
            // Covers OpType*, OpExtInstImport, OpString, OpDecorationGroup, etc.
            defined.insert(iw[1]);
        }
    }
    let mut drop = 0usize;
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &i) in insts.iter().enumerate() {
        let iw = &w[i.at..i.at + i.len];
        if idx < first_fn
            && matches!(i.op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
            && iw.len() >= 2
            && !defined.contains(&iw[1])
        {
            drop += 1;
            continue;
        }
        out.extend_from_slice(iw);
    }
    (drop > 0).then(|| (to_bytes(&out), drop))
}

