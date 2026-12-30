//! Strictly bit-exact algebraic simplifications, `SMax` pushdown/CSE, and
//! pressure-gated dominator-tree pure value numbering (GVN) for
//! [`super::skinning_slim`].
//!
//! Respects `NoContraction` and `SignedZeroInfNanPreserve 32`:
//! - Never turns `Fma(a, b, +0.0)` into `FMul(a, b)` (differs on `-0.0`).
//! - Collapses `NMax(NMax(x, x), y) -> NMax(x, y)` and `NMin(NMin(x, x), y) -> NMin(x, y)`.
//! - Collapses `FNegate(FNegate(x)) -> x`, `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(FNegate(x)) -> FAbs(x)`.
//! - Collapses `Bitcast<T>(Bitcast<U>(x)) -> x` (and same-type `Bitcast`).
//! - Applies `SMax(Select(c, x, 0) - k, 0) -> Select(c, SMax(x - k, 0), 0)`,
//!   non-negativity `[0, 0x7FFF_FFFF]` `SMax(x, 0) -> x`, and dominating `SMax` CSE.
//! - Dominator-tree pure GVN (deduplicating descriptor bounds checks like
//!   `UGreaterThanEqual(table, 65536)`, `UConvert<u64>(len)`, `CompositeConstruct` zeros,
//!   and `SMax(desc_len - k, 0)`).

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::find_functions;
use super::ir::{
    FnBlocks, GLSL_FABS, GLSL_NMAX, GLSL_NMIN, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN,
    ModMeta, OP_BITCAST, OP_BITFIELD_UEXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_FNEGATE, OP_IADD, OP_IEQUAL,
    OP_IMUL, OP_INOT_EQ, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_NOT, OP_PHI,
    OP_SELECT, OP_SHIFT_LEFT, OP_SHIFT_RIGHT, OP_UCONVERT, OP_UGT, OP_UGT_EQ, OP_ULE, OP_ULT,
    compute_idom, dominates, enc, flatten_remap, inst_def, inst_op, remap_inst,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MathStats {
    pub(crate) bitcast: usize,
    pub(crate) fp_id: usize,
    pub(crate) alg_fold: usize,
    pub(crate) nonneg_smax: usize,
    pub(crate) smax_push: usize,
    pub(crate) smax_cse: usize,
}

impl MathStats {
    pub(crate) fn any(self) -> bool {
        self.bitcast + self.fp_id + self.alg_fold + self.nonneg_smax + self.smax_push + self.smax_cse
            > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.bitcast += o.bitcast;
        self.fp_id += o.fp_id;
        self.alg_fold += o.alg_fold;
        self.nonneg_smax += o.nonneg_smax;
        self.smax_push += o.smax_push;
        self.smax_cse += o.smax_cse;
    }
}

pub(super) fn run(
    bytes: &[u8],
    use_smax_push: bool,
    use_smax_cse: bool,
    use_gvn: bool,
) -> Option<(Vec<u8>, MathStats, usize)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = MathStats::default();
    let mut gvn_total = 0usize;
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        stats.add(opt_fn(&mut fb, &mut meta, use_smax_push, use_smax_cse));
        if use_gvn {
            gvn_total += run_dom_gvn(&mut fb, &meta);
        }
        fn_words.push(fb.into_words());
    }
    (stats.any() || gvn_total > 0).then(|| (meta.finish(fn_words), stats, gvn_total))
}

#[inline]
fn match_smax_zero(a: u32, b: u32, meta: &ModMeta) -> Option<(u32, u32)> {
    if meta.const_u32.get(&b) == Some(&0) {
        Some((a, b))
    } else if meta.const_u32.get(&a) == Some(&0) {
        Some((b, a))
    } else {
        None
    }
}

fn nonneg_ids(fb: &FnBlocks, meta: &ModMeta) -> HashSet<u32> {
    let mut nn: HashSet<u32> = HashSet::default();
    for (&id, &v) in &meta.const_u32 {
        if v <= 0x7FFF_FFFF {
            nn.insert(id);
        }
    }
    let mut comps: HashMap<u32, Vec<u32>> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_COMPOSITE_CONSTRUCT && inst.len() >= 3 {
                comps.insert(inst[2], inst[3..].to_vec());
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (_, body) in &fb.blocks {
            for inst in body {
                let Some(def) = inst_def(inst) else { continue };
                if nn.contains(&def) {
                    continue;
                }
                let ok = match inst_op(inst) {
                    OP_EXT_INST if inst.len() == 7 && inst[3] == meta.glsl_id => match inst[4] {
                        GLSL_SMAX => nn.contains(&inst[5]) || nn.contains(&inst[6]),
                        GLSL_SMIN => nn.contains(&inst[5]) && nn.contains(&inst[6]),
                        GLSL_UMIN => nn.contains(&inst[5]) || nn.contains(&inst[6]),
                        GLSL_UMAX => nn.contains(&inst[5]) && nn.contains(&inst[6]),
                        _ => false,
                    },
                    OP_SELECT if inst.len() == 6 => nn.contains(&inst[4]) && nn.contains(&inst[5]),
                    OP_PHI if inst.len() >= 5 => {
                        inst[3..].as_chunks::<2>().0.iter().all(|p| nn.contains(&p[0]))
                    }
                    OP_BITCAST if inst.len() == 4 => nn.contains(&inst[3]),
                    OP_COMPOSITE_EXTRACT if inst.len() == 5 => comps
                        .get(&inst[3])
                        .and_then(|f| f.get(inst[4] as usize))
                        .is_some_and(|f| nn.contains(f)),
                    _ => false,
                };
                if ok {
                    nn.insert(def);
                    changed = true;
                }
            }
        }
    }
    nn
}

fn opt_fn(fb: &mut FnBlocks, meta: &mut ModMeta, use_smax_push: bool, use_smax_cse: bool) -> MathStats {
    let mut st = MathStats::default();
    let (idom, _) = compute_idom(&fb.blocks);
    let nn = nonneg_ids(fb, meta);

    let mut def_map: HashMap<u32, (usize, Vec<u32>)> = HashMap::default();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_map.insert(d, (bi, inst.clone()));
            }
        }
    }

    let mut existing_smax_sub: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::default();
    if use_smax_cse {
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            for inst in body {
                if inst_op(inst) == OP_EXT_INST
                    && inst.len() == 7
                    && inst[3] == meta.glsl_id
                    && inst[4] == GLSL_SMAX
                    && let Some((sub_id, _)) = match_smax_zero(inst[5], inst[6], meta)
                    && let Some((_, sub)) = def_map.get(&sub_id)
                    && inst_op(sub) == OP_ISUB
                    && sub.len() == 5
                    && let Some(&k) = meta.const_u32.get(&sub[4])
                    && k <= 0x7FFF_FFFF
                {
                    existing_smax_sub.entry((sub[3], k)).or_default().push((bi, inst[2]));
                }
            }
        }
    }

    let mut replace: HashMap<u32, u32> = HashMap::default();
    let mut inserted: HashMap<usize, Vec<(usize, Vec<u32>)>> = HashMap::default();
    let mut nmax_rewrite: HashMap<(usize, usize), Vec<u32>> = HashMap::default();

    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for (ii, inst) in body.iter().enumerate() {
            let op = inst_op(inst);
            let Some(def) = inst_def(inst) else { continue };
            match op {
                OP_BITCAST if inst.len() == 4 => {
                    let (ty, src) = (inst[1], inst[3]);
                    if meta.type_of_id.get(&src) == Some(&ty) {
                        replace.insert(def, src);
                        st.bitcast += 1;
                    } else if let Some((_, si)) = def_map.get(&src)
                        && inst_op(si) == OP_BITCAST
                        && si.len() == 4
                    {
                        let orig = si[3];
                        if meta.type_of_id.get(&orig) == Some(&ty) {
                            replace.insert(def, orig);
                            st.bitcast += 1;
                        }
                    }
                }
                OP_FNEGATE if inst.len() == 4 => {
                    if let Some((_, si)) = def_map.get(&inst[3])
                        && inst_op(si) == OP_FNEGATE
                        && si.len() == 4
                    {
                        replace.insert(def, si[3]);
                        st.fp_id += 1;
                    }
                }
                OP_SELECT if inst.len() == 6 => {
                    let (cond, tv, fv) = (inst[3], inst[4], inst[5]);
                    if tv == fv {
                        replace.insert(def, tv);
                        st.alg_fold += 1;
                    } else if let Some(&cb) = meta.const_bool.get(&cond) {
                        replace.insert(def, if cb { tv } else { fv });
                        st.alg_fold += 1;
                    }
                }
                OP_LOGICAL_AND if inst.len() == 5 => {
                    let (a, b) = (inst[3], inst[4]);
                    if a == b || meta.const_bool.get(&b) == Some(&true) || meta.const_bool.get(&a) == Some(&false) {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&a) == Some(&true) || meta.const_bool.get(&b) == Some(&false) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    }
                }
                OP_LOGICAL_OR if inst.len() == 5 => {
                    let (a, b) = (inst[3], inst[4]);
                    if a == b || meta.const_bool.get(&b) == Some(&false) || meta.const_bool.get(&a) == Some(&true) {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&a) == Some(&false) || meta.const_bool.get(&b) == Some(&true) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    }
                }
                OP_LOGICAL_NOT if inst.len() == 4 => {
                    if let Some((_, si)) = def_map.get(&inst[3])
                        && inst_op(si) == OP_LOGICAL_NOT
                        && si.len() == 4
                    {
                        replace.insert(def, si[3]);
                        st.alg_fold += 1;
                    }
                }
                OP_EXT_INST if inst.len() == 6 && inst[3] == meta.glsl_id && inst[4] == GLSL_FABS => {
                    if let Some((_, si)) = def_map.get(&inst[5]) {
                        if inst_op(si) == OP_FNEGATE && si.len() == 4 {
                            nmax_rewrite.insert((bi, ii), enc(OP_EXT_INST, &[inst[1], def, meta.glsl_id, GLSL_FABS, si[3]]));
                            st.fp_id += 1;
                        } else if inst_op(si) == OP_EXT_INST
                            && si.len() == 6
                            && si[3] == meta.glsl_id
                            && si[4] == GLSL_FABS
                        {
                            replace.insert(def, inst[5]);
                            st.fp_id += 1;
                        }
                    }
                }
                OP_EXT_INST if inst.len() == 7 && inst[3] == meta.glsl_id => {
                    let (eop, ty, a, b) = (inst[4], inst[1], inst[5], inst[6]);
                    if (eop == GLSL_NMAX || eop == GLSL_NMIN) && a != b {
                        // `NMax(NMax(x, x), y) -> NMax(x, y)` (bit-exact including sNaN/qNaN!).
                        let unwrap = |id: u32| -> Option<u32> {
                            let (_, si) = def_map.get(&id)?;
                            if inst_op(si) == OP_EXT_INST
                                && si.len() == 7
                                && si[3] == meta.glsl_id
                                && (si[4] == GLSL_NMAX || si[4] == GLSL_NMIN)
                                && si[5] == si[6]
                            {
                                Some(si[5])
                            } else {
                                None
                            }
                        };
                        let na = unwrap(a);
                        let nb = unwrap(b);
                        if na.is_some() || nb.is_some() {
                            nmax_rewrite.insert(
                                (bi, ii),
                                enc(OP_EXT_INST, &[ty, def, meta.glsl_id, eop, na.unwrap_or(a), nb.unwrap_or(b)]),
                            );
                            st.fp_id += 1;
                        }
                    }
                    if matches!(eop, GLSL_UMIN | GLSL_SMAX | GLSL_UMAX | GLSL_SMIN) && a == b {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                        continue;
                    }
                    if !use_smax_push || eop != GLSL_SMAX {
                        continue;
                    }
                    let Some((x, c0)) = match_smax_zero(a, b, meta) else { continue };
                    if meta.type_of_id.get(&c0) != Some(&ty) {
                        continue;
                    }
                    if nn.contains(&x) {
                        replace.insert(def, x);
                        st.nonneg_smax += 1;
                        continue;
                    }
                    let Some((_, sub)) = def_map.get(&x) else { continue };
                    if inst_op(sub) != OP_ISUB || sub.len() != 5 {
                        continue;
                    }
                    let k_id = sub[4];
                    let Some(&k) = meta.const_u32.get(&k_id) else { continue };
                    if k > 0x7FFF_FFFF || meta.type_of_id.get(&k_id) != Some(&ty) {
                        continue;
                    }
                    let base = sub[3];
                    if use_smax_cse
                        && let Some(cands) = existing_smax_sub.get(&(base, k))
                        && let Some(&(_, dom_def)) =
                            cands.iter().find(|&&(cb, cd)| cd != def && cb != bi && dominates(&idom, cb, bi))
                    {
                        replace.insert(def, dom_def);
                        st.smax_cse += 1;
                        continue;
                    }
                    let Some((_, sel)) = def_map.get(&base) else { continue };
                    if inst_op(sel) != OP_SELECT || sel.len() != 6 || sel[1] != ty {
                        continue;
                    }
                    let (cond, tv, fv) = (sel[3], sel[4], sel[5]);
                    let (len_val, flip) = if meta.const_u32.get(&fv) == Some(&0) {
                        (tv, false)
                    } else if meta.const_u32.get(&tv) == Some(&0) {
                        (fv, true)
                    } else {
                        continue;
                    };
                    let dom_safe = if use_smax_cse {
                        existing_smax_sub.get(&(len_val, k)).and_then(|cands| {
                            cands
                                .iter()
                                .find(|&&(cb, _)| cb != bi && dominates(&idom, cb, bi))
                                .map(|&(_, d)| d)
                        })
                    } else {
                        None
                    };
                    let clamped = if let Some(d) = dom_safe {
                        st.smax_cse += 1;
                        d
                    } else if let Some(&lv) = meta.const_u32.get(&len_val) {
                        let cv = (lv as i32).wrapping_sub(k as i32).max(0) as u32;
                        let Some(cid) = meta.get_or_add_u32_const(cv) else { continue };
                        cid
                    } else {
                        let s_id = meta.fresh_id();
                        let m_id = meta.fresh_id();
                        inserted.entry(bi).or_default().push((ii, enc(OP_ISUB, &[ty, s_id, len_val, k_id])));
                        inserted
                            .entry(bi)
                            .or_default()
                            .push((ii, enc(OP_EXT_INST, &[ty, m_id, meta.glsl_id, GLSL_SMAX, s_id, c0])));
                        existing_smax_sub.entry((len_val, k)).or_default().push((bi, m_id));
                        m_id
                    };
                    let sel_id = meta.fresh_id();
                    let (nt, nf) = if flip { (c0, clamped) } else { (clamped, c0) };
                    inserted.entry(bi).or_default().push((ii, enc(OP_SELECT, &[ty, sel_id, cond, nt, nf])));
                    replace.insert(def, sel_id);
                    st.smax_push += 1;
                }
                _ => {}
            }
        }
    }

    for ((bi, ii), ni) in nmax_rewrite {
        fb.blocks[bi].1[ii] = ni;
    }
    if !inserted.is_empty() {
        for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
            if let Some(mut extras) = inserted.remove(&bi) {
                extras.sort_by_key(|(pos, _)| *pos);
                let mut nb = Vec::with_capacity(body.len() + extras.len());
                let mut ei = 0;
                for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                    while ei < extras.len() && extras[ei].0 == ii {
                        nb.push(extras[ei].1.clone());
                        ei += 1;
                    }
                    nb.push(inst);
                }
                *body = nb;
            }
        }
    }
    if !replace.is_empty() {
        flatten_remap(&mut replace);
        for (_, body) in &mut fb.blocks {
            body.retain(|inst| inst_def(inst).is_none_or(|d| !replace.contains_key(&d)));
            for inst in body {
                remap_inst(inst, &replace);
            }
        }
    }
    st
}

fn is_gvn_pure(inst: &[u32], meta: &ModMeta) -> bool {
    let op = inst_op(inst);
    if matches!(
        op,
        OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_NOT
            | OP_BITFIELD_UEXTRACT
            | OP_SHIFT_LEFT
            | OP_SHIFT_RIGHT
            | OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_UCONVERT
            | OP_BITCAST
            | OP_IEQUAL
            | OP_INOT_EQ
            | OP_UGT
            | OP_UGT_EQ
            | OP_ULT
            | OP_ULE
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_LOGICAL_NOT
            | OP_SELECT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_CONSTRUCT
    ) {
        return true;
    }
    op == OP_EXT_INST
        && inst.len() >= 6
        && inst[3] == meta.glsl_id
        && matches!(
            inst[4],
            GLSL_SMAX | GLSL_SMIN | GLSL_UMAX | GLSL_UMIN | GLSL_FABS | GLSL_NMAX | GLSL_NMIN
        )
}

/// Dominator-tree scoped pure value numbering (O(N), respects `NoContraction`).
fn run_dom_gvn(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    let n = fb.blocks.len();
    if n == 0 {
        return 0;
    }
    let (idom, _) = compute_idom(&fb.blocks);
    let mut children = vec![Vec::new(); n];
    for (b, &p) in idom.iter().enumerate().take(n).skip(1) {
        if p < n && p != b {
            children[p].push(b);
        }
    }
    let mut table: HashMap<Vec<u32>, u32> = HashMap::default();
    let mut replace: HashMap<u32, u32> = HashMap::default();
    let mut stack: Vec<(usize, bool, Vec<Vec<u32>>)> = vec![(0, false, Vec::new())];
    while let Some((bi, exiting, added)) = stack.pop() {
        if exiting {
            for k in added {
                table.remove(&k);
            }
            continue;
        }
        let mut my_added = Vec::new();
        for inst in &mut fb.blocks[bi].1 {
            if !replace.is_empty() {
                remap_inst(inst, &replace);
            }
            if !is_gvn_pure(inst, meta) {
                continue;
            }
            let Some(def) = inst_def(inst) else { continue };
            let mut key = Vec::with_capacity(inst.len());
            key.push(inst[0]);
            key.push(inst[1]);
            key.extend_from_slice(&inst[3..]);
            if let Some(&prev) = table.get(&key) {
                replace.insert(def, prev);
            } else {
                table.insert(key.clone(), def);
                my_added.push(key);
            }
        }
        stack.push((bi, true, my_added));
        for &c in children[bi].iter().rev() {
            stack.push((c, false, Vec::new()));
        }
    }
    let count = replace.len();
    if count > 0 {
        flatten_remap(&mut replace);
        for (_, body) in &mut fb.blocks {
            body.retain(|inst| inst_def(inst).is_none_or(|d| !replace.contains_key(&d)));
            for inst in body {
                remap_inst(inst, &replace);
            }
        }
    }
    count
}
