//! Additional strictly sound, `NoContraction`-safe optimizations for
//! [`super::rt_shadow_slim`] (`VICTORY_RT_SHADOW_SLIM=1`):
//! - Rule F (`smax_cmp`): `k <=_u SMax(x, 0)` / `SMax(x, 0) >=_u k` (incl. `UConvert<u64>`)
//!   for `1 <= k <= 0x7FFF_FFFF` -> `x >=_s k`; strict `<` / `>` for `0 <= k < 0x7FFF_FFFF`.
//! - Rule G (`entry_ballot`): when the function contains no `Kill`/`Demote`/`Terminate`,
//!   and `E0 = extract(OpGroupNonUniformBallot(Subgroup, true), 0)` executes unconditionally
//!   on entry (block 0 or the merge of a non-returning block-0 selection), every
//!   `OpBitwiseAnd(E0, Ei)` where `Ei = extract(OpGroupNonUniformBallot(Subgroup, _), 0)`
//!   simplifies to `Ei` (33 sites + frees `E0`'s full-shader live register in `b2c93c42`).
//! - Rule H (`uconv_cmp`, `u64_mask`, `dup_phis`): narrows `u64(x) cmp_u k` (`k <= u32::MAX`),
//!   folds `u32(u64(x) << k) >> k` to `x & mask`, and deduplicates identical `OpPhi`s.
//! - [`prune_dangling_decorations`]: drops `OpDecorate` / `OpDecorateId` / `OpDecorateString`
//!   targeting IDs no longer defined in the module.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_EXT_INST,
    OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_SELECTION_MERGE, encode, find_functions, ops_of,
    rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_CONST_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONST_NULL: u32 = Op::ConstantNull as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGTE: u32 = Op::SGreaterThanEqual as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_DEMOTE: u32 = 5380;
const OP_TERMINATE: u32 = 4416;
const OP_GROUP_BALLOT: u32 = Op::GroupNonUniformBallot as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

const GLSL_SMAX: u32 = 42;
const SCOPE_SUBGROUP: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExtraStats {
    pub(crate) smax_cmp: usize,
    pub(crate) entry_ballot: usize,
    pub(crate) uconv_cmp: usize,
    pub(crate) u64_mask: usize,
    pub(crate) dup_phis: usize,
    pub(crate) dangling_dec: usize,
}

impl ExtraStats {
    pub(crate) fn any(self) -> bool {
        self.smax_cmp > 0
            || self.entry_ballot > 0
            || self.uconv_cmp > 0
            || self.u64_mask > 0
            || self.dup_phis > 0
            || self.dangling_dec > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.smax_cmp += o.smax_cmp;
        self.entry_ballot += o.entry_ballot;
        self.uconv_cmp += o.uconv_cmp;
        self.u64_mask += o.u64_mask;
        self.dup_phis += o.dup_phis;
        self.dangling_dec += o.dangling_dec;
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

/// Runs `smax_cmp`, `entry_ballot`, `uconv_cmp`, `u64_mask`, and `dup_phis`.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, ExtraStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut glsl_id = 0u32;
    let mut u32_ty = 0u32;
    let mut i32_ty = 0u32;
    let mut u64_ty = 0u32;
    let mut true_id = 0u32;
    let mut int_width: HashMap<u32, u32> = HashMap::default();
    let mut const_u32: HashMap<u32, u32> = HashMap::default();
    let mut const_u64: HashMap<u32, u64> = HashMap::default();
    let mut u32_to_const: HashMap<u32, u32> = HashMap::default();
    let mut type_of: HashMap<u32, u32> = HashMap::default();
    let mut pinned: HashSet<u32> = HashSet::default();
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();

    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_EXT_INST_IMPORT
                if o.len() >= 5
                    && o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0 =>
            {
                glsl_id = o[0];
            }
            OP_TYPE_INT if o.len() == 3 => {
                int_width.insert(o[0], o[1]);
                match (o[1], o[2]) {
                    (32, 0) => u32_ty = o[0],
                    (32, 1) => i32_ty = o[0],
                    (64, 0) => u64_ty = o[0],
                    _ => {}
                }
            }
            OP_CONST_TRUE if o.len() == 2 => true_id = o[1],
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                pinned.insert(o[0]);
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            type_of.insert(o[1], o[0]);
        }
    }
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && int_width.get(&o[0]) == Some(&32) => {
                const_u32.insert(o[1], o[2]);
                if o[0] == u32_ty {
                    u32_to_const.entry(o[2]).or_insert(o[1]);
                }
            }
            OP_CONSTANT if o.len() == 4 && int_width.get(&o[0]) == Some(&64) => {
                let v = (o[2] as u64) | ((o[3] as u64) << 32);
                const_u64.insert(o[1], v);
            }
            OP_CONST_NULL if o.len() == 2 => {
                if int_width.get(&o[0]) == Some(&32) {
                    const_u32.insert(o[1], 0);
                    if o[0] == u32_ty {
                        u32_to_const.entry(0).or_insert(o[1]);
                    }
                } else if int_width.get(&o[0]) == Some(&64) {
                    const_u64.insert(o[1], 0);
                }
            }
            _ => {}
        }
    }

    let mut get_u32_const = |val: u32| -> Option<u32> {
        if let Some(&id) = u32_to_const.get(&val) {
            return Some(id);
        }
        if u32_ty == 0 {
            return None;
        }
        let id = bound;
        bound += 1;
        new_consts.push(encode(OP_CONSTANT, &[u32_ty, id, val]));
        u32_to_const.insert(val, id);
        Some(id)
    };
    let const_32_or_64 = |id: u32, cu32: &HashMap<u32, u32>, cu64: &HashMap<u32, u64>| -> Option<u32> {
        cu32.get(&id).copied().or_else(|| cu64.get(&id).and_then(|&v| u32::try_from(v).ok()))
    };

    let mut stats = ExtraStats::default();
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();

    type BlkEntry = (u32, Vec<(usize, Vec<u32>)>);
    for (fstart, fend) in find_functions(&insts) {
        let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut has_early_exit_op = false;
        let mut blocks: Vec<BlkEntry> = Vec::new();
        for (off, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + off;
            let iw = w[i.at..i.at + i.len].to_vec();
            if matches!(i.op, OP_KILL | OP_DEMOTE | OP_TERMINATE) {
                has_early_exit_op = true;
            }
            if matches!(defined_id_index(i.op as u16), Some(Some(1))) && iw.len() >= 3 {
                type_of.insert(iw[2], iw[1]);
                defs.insert(iw[2], iw.clone());
            }
            if i.op == OP_LABEL {
                blocks.push((iw[1], Vec::new()));
            } else if let Some((_, b)) = blocks.last_mut() {
                b.push((idx, iw));
            }
        }

        // Rule H3: duplicate OpPhi deduplication per block.
        for (_, body) in &blocks {
            let mut seen_phi: HashMap<(u32, Vec<(u32, u32)>), u32> = HashMap::default();
            for (idx, iw) in body {
                let op = iw[0] & 0xffff;
                if op != OP_PHI {
                    break;
                }
                if iw.len() < 5 || (iw.len() - 3) % 2 != 0 || pinned.contains(&iw[2]) {
                    continue;
                }
                let mut pairs: Vec<(u32, u32)> =
                    iw[3..].as_chunks::<2>().0.iter().map(|&[v, l]| (v, l)).collect();
                pairs.sort_unstable();
                let key = (iw[1], pairs);
                if let Some(&prev) = seen_phi.get(&key) {
                    alias.insert(iw[2], prev);
                    replace.insert(*idx, Vec::new());
                    stats.dup_phis += 1;
                } else {
                    seen_phi.insert(key, iw[2]);
                }
            }
        }

        // Rule G: collect unconditionally executed entry-ballot `extract(Ballot(Subgroup, true), 0)`.
        let mut entry_ballot_extracts: HashSet<u32> = HashSet::default();
        if !has_early_exit_op && true_id != 0 && !blocks.is_empty() {
            let mut uncond_blks = vec![0usize];
            let b0 = &blocks[0].1;
            if b0.len() >= 2 {
                let (sm, br) = (&b0[b0.len() - 2].1, &b0[b0.len() - 1].1);
                if (sm[0] & 0xffff) == OP_SELECTION_MERGE
                    && (br[0] & 0xffff) == OP_BRANCH_CONDITIONAL
                    && br.len() == 4
                    && let Some(mi) = blocks.iter().position(|(l, _)| *l == sm[1])
                {
                    let arm_safe = |lbl: u32| -> bool {
                        if lbl == sm[1] {
                            return true;
                        }
                        blocks.iter().find(|(l, _)| *l == lbl).is_some_and(|(_, ab)| {
                            ab.last().is_some_and(|(_, t)| {
                                (t[0] & 0xffff) == OP_BRANCH && t[1] == sm[1]
                            }) && !ab
                                .iter()
                                .any(|(_, x)| matches!(x[0] & 0xffff, OP_RETURN | OP_UNREACHABLE))
                        })
                    };
                    if arm_safe(br[2]) && arm_safe(br[3]) {
                        uncond_blks.push(mi);
                    }
                }
            }
            let mut entry_bals: HashSet<u32> = HashSet::default();
            for bi in uncond_blks {
                for (_, iw) in &blocks[bi].1 {
                    let op = iw[0] & 0xffff;
                    if op == OP_GROUP_BALLOT
                        && iw.len() == 5
                        && iw[4] == true_id
                        && const_u32.get(&iw[3]) == Some(&SCOPE_SUBGROUP)
                    {
                        entry_bals.insert(iw[2]);
                    } else if op == OP_COMPOSITE_EXTRACT
                        && iw.len() == 5
                        && iw[4] == 0
                        && entry_bals.contains(&iw[3])
                    {
                        entry_ballot_extracts.insert(iw[2]);
                    }
                }
            }
        }
        let is_subgroup_ballot_ext = |id: u32| -> bool {
            let Some(ext) = defs.get(&id) else { return false };
            if (ext[0] & 0xffff) != OP_COMPOSITE_EXTRACT || ext.len() != 5 || ext[4] != 0 {
                return false;
            }
            let Some(bal) = defs.get(&ext[3]) else { return false };
            (bal[0] & 0xffff) == OP_GROUP_BALLOT
                && bal.len() == 5
                && const_u32.get(&bal[3]) == Some(&SCOPE_SUBGROUP)
        };
        let is_i32_ty = |ty: u32| (u32_ty != 0 && ty == u32_ty) || (i32_ty != 0 && ty == i32_ty);

        for (_, body) in &blocks {
            for (idx, iw) in body {
                let op = iw[0] & 0xffff;
                if iw.len() < 3 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, id) = (iw[1], iw[2]);
                if pinned.contains(&id) {
                    continue;
                }
                // Rule G: entry_ballot & later_ballot -> later_ballot.
                if op == OP_BITWISE_AND && iw.len() == 5 && is_i32_ty(ty) && !entry_ballot_extracts.is_empty() {
                    let other = if entry_ballot_extracts.contains(&iw[3])
                        && is_subgroup_ballot_ext(iw[4])
                    {
                        Some(iw[4])
                    } else if entry_ballot_extracts.contains(&iw[4])
                        && is_subgroup_ballot_ext(iw[3])
                    {
                        Some(iw[3])
                    } else {
                        None
                    };
                    if let Some(o) = other {
                        let o_ty = type_of.get(&o).copied().unwrap_or(0);
                        if o_ty == ty {
                            alias.insert(id, o);
                            replace.insert(*idx, Vec::new());
                            stats.entry_ballot += 1;
                            continue;
                        } else if is_i32_ty(o_ty) {
                            replace.insert(*idx, vec![encode(OP_BITCAST, &[ty, id, o])]);
                            stats.entry_ballot += 1;
                            continue;
                        }
                    }
                }
                // Rule H1: `u32(u64(x) << k) >> k` -> `x & ((1 << (32 - k)) - 1)`.
                if op == OP_SHR_L
                    && iw.len() == 5
                    && ty == u32_ty
                    && let Some(k) = const_32_or_64(iw[4], &const_u32, &const_u64)
                    && (1..32).contains(&k)
                    && let Some(uc32) = defs.get(&iw[3])
                    && (uc32[0] & 0xffff) == OP_UCONVERT
                    && uc32.len() == 4
                    && let Some(shl) = defs.get(&uc32[3])
                    && (shl[0] & 0xffff) == OP_SHL
                    && shl.len() == 5
                    && shl[1] == u64_ty
                    && const_32_or_64(shl[4], &const_u32, &const_u64) == Some(k)
                    && let Some(uc64) = defs.get(&shl[3])
                    && (uc64[0] & 0xffff) == OP_UCONVERT
                    && uc64.len() == 4
                    && type_of.get(&uc64[3]) == Some(&u32_ty)
                    && let Some(mask_id) = get_u32_const((1u32 << (32 - k)) - 1)
                {
                    replace.insert(*idx, vec![encode(OP_BITWISE_AND, &[u32_ty, id, uc64[3], mask_id])]);
                    stats.u64_mask += 1;
                    continue;
                }
                if !matches!(op, OP_ULE | OP_ULT | OP_UGT | OP_UGT_EQ) || iw.len() != 5 {
                    continue;
                }
                let unwrap_uconv = |v: u32| -> Option<u32> {
                    let di = defs.get(&v)?;
                    ((di[0] & 0xffff) == OP_UCONVERT
                        && di.len() == 4
                        && di[1] == u64_ty
                        && type_of.get(&di[3]) == Some(&u32_ty))
                    .then(|| di[3])
                };
                // Rule F: `k <=_u SMax(x, 0)` / `k <_u SMax(x, 0)` -> signed compare.
                let mut smax_rep = None;
                let (k_id, rhs_id, is_le) = match op {
                    OP_ULE => (iw[3], iw[4], true),
                    OP_UGT_EQ => (iw[4], iw[3], true),
                    OP_ULT => (iw[3], iw[4], false),
                    _ => (iw[4], iw[3], false),
                };
                if glsl_id != 0
                    && let Some(k) = const_32_or_64(k_id, &const_u32, &const_u64)
                    && if is_le { (1..=0x7FFF_FFFF).contains(&k) } else { k < 0x7FFF_FFFF }
                {
                    let inner = unwrap_uconv(rhs_id).unwrap_or(rhs_id);
                    if let Some(sm) = defs.get(&inner)
                        && (sm[0] & 0xffff) == OP_EXT_INST
                        && sm.len() == 7
                        && sm[3] == glsl_id
                        && sm[4] == GLSL_SMAX
                    {
                        let x = if const_u32.get(&sm[6]) == Some(&0) {
                            Some(sm[5])
                        } else if const_u32.get(&sm[5]) == Some(&0) {
                            Some(sm[6])
                        } else {
                            None
                        };
                        if let Some(x) = x
                            && type_of.get(&x) == Some(&u32_ty)
                            && let Some(k32) = get_u32_const(k)
                        {
                            smax_rep = Some((if is_le { OP_SGTE } else { OP_SGT }, x, k32));
                        }
                    }
                }
                if let Some((nop, x, k32)) = smax_rep {
                    replace.insert(*idx, vec![encode(nop, &[ty, id, x, k32])]);
                    stats.smax_cmp += 1;
                    continue;
                }
                // Rule H2: `UConvert<u64>(x) cmp_u k` -> `x cmp_u u32(k)`.
                if let (Some(x), Some(&kv)) = (unwrap_uconv(iw[3]), const_u64.get(&iw[4]))
                    && let Ok(k32v) = u32::try_from(kv)
                    && let Some(k32) = get_u32_const(k32v)
                {
                    replace.insert(*idx, vec![encode(op, &[ty, id, x, k32])]);
                    stats.uconv_cmp += 1;
                } else if let (Some(&kv), Some(x)) = (const_u64.get(&iw[3]), unwrap_uconv(iw[4]))
                    && let Ok(k32v) = u32::try_from(kv)
                    && let Some(k32) = get_u32_const(k32v)
                {
                    replace.insert(*idx, vec![encode(op, &[ty, id, k32, x])]);
                    stats.uconv_cmp += 1;
                }
            }
        }
    }

    if !stats.any() {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == first_fn {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(repl) = replace.get(&idx) {
            for rw in repl {
                let mut tmp = rw.clone();
                let rop = tmp[0] & 0xffff;
                if !alias.is_empty() {
                    rewrite_values(rop, &mut tmp[1..], |v| resolve(&alias, v));
                }
                out.extend_from_slice(&tmp);
            }
        } else {
            let mut tmp = w[i.at..i.at + i.len].to_vec();
            if idx >= first_fn && !alias.is_empty() {
                rewrite_values(i.op, &mut tmp[1..], |v| resolve(&alias, v));
            }
            out.extend_from_slice(&tmp);
        }
    }
    Some((to_bytes(&out), stats))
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
