//! Bounds-clamp & exact algebraic simplifications for [`super::bvh_skin_slim`]:
//! 1. **Pushdown**: `SMax(Select(c, x, 0) - k, 0) -> Select(c, SMax(x - k, 0), 0)`
//!    for `0 <= k <= 0x7FFF_FFFF` (strictly bit-exact in 32-bit signed arithmetic:
//!    when `c` is false, `SMax(0 - k, 0) == SMax(-k, 0) == 0`).
//!    This exposes the loop/bone-invariant `SMax(len - 15, 0)` across all 8-20+ bone
//!    matrix loads in BVH skinning shaders.
//! 2. **Sound non-negativity `[0, 0x7FFF_FFFF]` `SMax(x, 0)` elimination** (including
//!    `UMin(0x7FFF_FFFF, _)`, `Select(c, nonneg, nonneg)`, `SMax(_, _)`,
//!    `CompositeExtract`, `OpPhi`).
//! 3. **Same-block `SMax(x - k, 0)` & dominator-safe invariant `SMax` CSE** (only reuses
//!    an already-dominating `SMax(x - k, 0)` computed earlier so live pressure stays flat).
//! 4. **Exact identities**: `Select(c, a, a) -> a`, `Bitcast` same-type/roundtrip,
//!    `LogicalAnd`/`Or`, `UMin(a, a) -> a`, `SMax(a, a) -> a`.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::find_functions;
use super::ir::{
    FnBlocks, GLSL_SMIN, GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, ModMeta, OP_BITCAST,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_ISUB, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_PHI, OP_SELECT, compute_idom, dominates, enc, inst_def, inst_op,
    remap_inst,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoundsStats {
    pub(super) smax_select_push: usize,
    pub(super) nonneg_smax: usize,
    pub(super) smax_cse: usize,
    pub(super) alg_fold: usize,
}

impl BoundsStats {
    pub(super) fn any(self) -> bool {
        self.smax_select_push + self.nonneg_smax + self.smax_cse + self.alg_fold > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.smax_select_push += o.smax_select_push;
        self.nonneg_smax += o.nonneg_smax;
        self.smax_cse += o.smax_cse;
        self.alg_fold += o.alg_fold;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, BoundsStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = BoundsStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        stats.add(opt_fn(&mut fb, &mut meta));
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

fn nonneg_ids(fb: &FnBlocks, meta: &ModMeta) -> HashSet<u32> {
    let mut nn: HashSet<u32> = HashSet::new();
    for (&id, &v) in &meta.const_u32 {
        if v <= 0x7FFF_FFFF {
            nn.insert(id);
        }
    }
    // Map struct/vector construct args for CompositeExtract propagation.
    let mut comps: HashMap<u32, Vec<u32>> = HashMap::new();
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
                    OP_EXT_INST if inst.len() == 7 && inst[3] == meta.glsl_id => {
                        match inst[4] {
                            GLSL_SMAX => nn.contains(&inst[5]) || nn.contains(&inst[6]),
                            GLSL_SMIN => nn.contains(&inst[5]) && nn.contains(&inst[6]),
                            GLSL_UMIN => nn.contains(&inst[5]) || nn.contains(&inst[6]),
                            GLSL_UMAX => nn.contains(&inst[5]) && nn.contains(&inst[6]),
                            _ => false,
                        }
                    }
                    OP_SELECT if inst.len() == 6 => {
                        nn.contains(&inst[4]) && nn.contains(&inst[5])
                    }
                    OP_PHI if inst.len() >= 5 => inst[3..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|p| nn.contains(&p[0])),
                    OP_BITCAST if inst.len() == 4 => nn.contains(&inst[3]),
                    OP_COMPOSITE_EXTRACT if inst.len() == 5 => comps
                        .get(&inst[3])
                        .and_then(|fields| fields.get(inst[4] as usize))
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

fn opt_fn(fb: &mut FnBlocks, meta: &mut ModMeta) -> BoundsStats {
    let mut st = BoundsStats::default();
    let (idom, _) = compute_idom(&fb.blocks);
    let nn = nonneg_ids(fb, meta);

    // Collect definitions for algebraic checks.
    let mut def_map: HashMap<u32, (usize, Vec<u32>)> = HashMap::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_map.insert(d, (bi, inst.clone()));
            }
        }
    }

    // Track already-computed `SMax(ISub(base, k), 0)` -> `(block_idx, def_id)`.
    let mut existing_smax_sub: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if inst_op(inst) == OP_EXT_INST
                && inst.len() == 7
                && inst[3] == meta.glsl_id
                && inst[4] == GLSL_SMAX
                && let Some((sub_id, c0)) = match_smax_zero(inst[5], inst[6], meta)
                && let Some((_, sub)) = def_map.get(&sub_id)
                && inst_op(sub) == OP_ISUB
                && sub.len() == 5
                && let Some(&k) = meta.const_u32.get(&sub[4])
                && k <= 0x7FFF_FFFF
            {
                let _ = c0;
                existing_smax_sub.entry((sub[3], k)).or_default().push((bi, inst[2]));
            }
        }
    }

    let mut replace: HashMap<u32, u32> = HashMap::new();
    let mut inserted_at: HashMap<usize, Vec<(usize, Vec<u32>)>> = HashMap::new();

    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for (ii, inst) in body.iter().enumerate() {
            let op = inst_op(inst);
            let Some(def) = inst_def(inst) else { continue };
            match op {
                OP_SELECT if inst.len() == 6 => {
                    let (cond, t_val, f_val) = (inst[3], inst[4], inst[5]);
                    if t_val == f_val {
                        replace.insert(def, t_val);
                        st.alg_fold += 1;
                    } else if let Some(&cb) = meta.const_bool.get(&cond) {
                        replace.insert(def, if cb { t_val } else { f_val });
                        st.alg_fold += 1;
                    }
                }
                OP_BITCAST if inst.len() == 4 => {
                    let (ty, src) = (inst[1], inst[3]);
                    if let Some((_, si)) = def_map.get(&src)
                        && si.len() >= 4
                    {
                        if si[1] == ty {
                            // Wait: shouldn't happen unless redundant; check chain/roundtrip.
                            replace.insert(def, src);
                            st.alg_fold += 1;
                        } else if inst_op(si) == OP_BITCAST {
                            let orig = si[3];
                            if let Some((_, oi)) = def_map.get(&orig)
                                && oi.get(1) == Some(&ty)
                            {
                                replace.insert(def, orig);
                                st.alg_fold += 1;
                            }
                        }
                    }
                }
                OP_LOGICAL_AND if inst.len() == 5 => {
                    let (a, b) = (inst[3], inst[4]);
                    if a == b {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&a) == Some(&true) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&b) == Some(&true)
                        || meta.const_bool.get(&a) == Some(&false)
                    {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&b) == Some(&false) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    }
                }
                OP_LOGICAL_OR if inst.len() == 5 => {
                    let (a, b) = (inst[3], inst[4]);
                    if a == b {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&a) == Some(&false) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&b) == Some(&false)
                        || meta.const_bool.get(&a) == Some(&true)
                    {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                    } else if meta.const_bool.get(&b) == Some(&true) {
                        replace.insert(def, b);
                        st.alg_fold += 1;
                    }
                }
                OP_EXT_INST if inst.len() == 7 && inst[3] == meta.glsl_id => {
                    let (eop, ty, a, b) = (inst[4], inst[1], inst[5], inst[6]);
                    if (eop == GLSL_UMIN || eop == GLSL_SMAX || eop == GLSL_UMAX || eop == GLSL_SMIN)
                        && a == b
                        && meta.type_of.get(&a) == Some(&ty)
                    {
                        replace.insert(def, a);
                        st.alg_fold += 1;
                        continue;
                    }
                    if eop != GLSL_SMAX {
                        continue;
                    }
                    let Some((x, c0)) = match_smax_zero(a, b, meta) else {
                        continue;
                    };
                    // Rule 1: nonneg SMax(x, 0) -> x (only when types match).
                    if nn.contains(&x) && meta.type_of.get(&x) == Some(&ty) {
                        replace.insert(def, x);
                        st.nonneg_smax += 1;
                        continue;
                    }
                    // Rule 2: SMax(ISub(Select(c, len, 0), k), 0) -> Select(c, SMax(len - k, 0), 0)
                    let Some((_, sub)) = def_map.get(&x) else { continue };
                    if inst_op(sub) != OP_ISUB || sub.len() != 5 {
                        continue;
                    }
                    let k_id = sub[4];
                    let Some(&k) = meta.const_u32.get(&k_id) else { continue };
                    if k > 0x7FFF_FFFF {
                        continue;
                    }
                    let base = sub[3];
                    // First: check if SMax(base - k, 0) already exists in a dominating block.
                    if let Some(cands) = existing_smax_sub.get(&(base, k))
                        && let Some(&(_, dom_def)) = cands.iter().find(|&&(cb, cd)| {
                            cd != def
                                && cb != bi
                                && meta.type_of.get(&cd) == Some(&ty)
                                && dominates(&idom, cb, bi)
                        })
                    {
                        replace.insert(def, dom_def);
                        st.smax_cse += 1;
                        continue;
                    }
                    // Second: push SMax(Select(c, len, 0) - k, 0) -> Select(c, SMax(len - k, 0), 0).
                    let Some((sel_bi, sel)) = def_map.get(&base) else { continue };
                    if inst_op(sel) != OP_SELECT || sel.len() != 6 {
                        continue;
                    }
                    let (cond, t_val, f_val) = (sel[3], sel[4], sel[5]);
                    let (actual_cond, len_val, flip) = if meta.const_u32.get(&f_val) == Some(&0) {
                        (cond, t_val, false)
                    } else if meta.const_u32.get(&t_val) == Some(&0) {
                        (cond, f_val, true)
                    } else {
                        continue;
                    };
                    if meta.type_of.get(&c0) != Some(&ty)
                        || meta.type_of.get(&len_val) != Some(&ty)
                    {
                        continue;
                    }
                    // Reuse dominating SMax(len_val - k, 0) if available; else materialize at sel_bi?
                    // Only materialize at `bi` (wait: if `len_val` is constant or already dominates `bi`).
                    let dom_safe = existing_smax_sub
                        .get(&(len_val, k))
                        .and_then(|cands| {
                            cands
                                .iter()
                                .find(|&&(cb, _)| cb != bi && dominates(&idom, cb, bi))
                                .map(|&(_, d)| d)
                        });
                    let clamped_len = if let Some(d) = dom_safe {
                        st.smax_cse += 1;
                        d
                    } else if let Some(&lv) = meta.const_u32.get(&len_val)
                        && meta.u32_ty == Some(ty)
                    {
                        let cv = (lv as i32).wrapping_sub(k as i32).max(0) as u32;
                        match meta.get_or_add_u32_const(cv) {
                            Some(cid) => cid,
                            None => continue,
                        }
                    } else if nn.contains(&len_val) && k == 0 {
                        len_val
                    } else {
                        // Emit SMax(len_val - k, 0) once at `bi` (or `sel_bi` if same block) so it
                        // can be reused by other pushes in dominated blocks on the next round.
                        let _ = sel_bi;
                        let s_id = meta.fresh_id();
                        let m_id = meta.fresh_id();
                        let sub_i = enc(OP_ISUB, &[ty, s_id, len_val, k_id]);
                        let max_i = enc(OP_EXT_INST, &[ty, m_id, meta.glsl_id, GLSL_SMAX, s_id, c0]);
                        inserted_at.entry(bi).or_default().push((ii, sub_i));
                        inserted_at.entry(bi).or_default().push((ii, max_i));
                        existing_smax_sub.entry((len_val, k)).or_default().push((bi, m_id));
                        meta.type_of.insert(m_id, ty);
                        m_id
                    };
                    if meta.type_of.get(&clamped_len) != Some(&ty) {
                        continue;
                    }
                    let sel_id = meta.fresh_id();
                    let (new_t, new_f) = if flip { (c0, clamped_len) } else { (clamped_len, c0) };
                    let new_sel = enc(OP_SELECT, &[ty, sel_id, actual_cond, new_t, new_f]);
                    inserted_at.entry(bi).or_default().push((ii, new_sel));
                    replace.insert(def, sel_id);
                    st.smax_select_push += 1;
                }
                _ => {}
            }
        }
    }

    if !inserted_at.is_empty() {
        for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
            if let Some(mut extras) = inserted_at.remove(&bi) {
                extras.sort_by_key(|(pos, _)| *pos);
                let mut new_body = Vec::with_capacity(body.len() + extras.len());
                let mut ei = 0;
                for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                    while ei < extras.len() && extras[ei].0 == ii {
                        new_body.push(extras[ei].1.clone());
                        ei += 1;
                    }
                    new_body.push(inst);
                }
                *body = new_body;
            }
        }
    }
    if !replace.is_empty() {
        // Resolve transitive chains (e.g. sm2 -> sm1 -> sel_id) before deleting replaced defs.
        let keys: Vec<u32> = replace.keys().copied().collect();
        for k in keys {
            let mut cur = replace[&k];
            let mut hops = 0;
            while let Some(&next) = replace.get(&cur) {
                if next == cur || hops > 32 {
                    break;
                }
                cur = next;
                hops += 1;
            }
            replace.insert(k, cur);
        }
        for (_, body) in &mut fb.blocks {
            body.retain(|inst| inst_def(inst).is_none_or(|d| !replace.contains_key(&d)));
            for inst in body {
                remap_inst(inst, &replace);
            }
        }
    }
    st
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
