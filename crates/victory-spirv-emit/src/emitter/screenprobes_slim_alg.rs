//! Exact, bit-exact, `NoContraction`-safe algebraic and control-flow folds for
//! [`super::screenprobes_slim`].
//!
//! All folds preserve IEEE 754 bit patterns (including signed zeros, infinities,
//! and NaNs) and never contract or reassociate instructions decorated with
//! `NoContraction`.
//! - `NMax(x, x)` / `NMin(x, x)` -> `x` (also enables `NMax(NMax(x, x), y)` -> `NMax(x, y)`).
//! - `FMul(FAbs(x), FAbs(x))` -> `FMul(x, x)` and `Fma(FAbs(x), FAbs(x), c)` -> `Fma(x, x, c)`.
//! - `FAbs(FNegate(x))` / `FAbs(FAbs(x))` -> `FAbs(x)`, `FNegate(FNegate(x))` -> `x`.
//! - `Fma(-a, -b, c)` -> `Fma(a, b, c)` (sign bits cancel identically).
//! - `Fma(a, 1.0, c)` -> `FAdd(a, c)` (when not `NoContraction` decorated).
//! - `BitwiseAnd`/`BitwiseOr` constant chains and exact integer identities.
//! - `Select` identities and nested same-condition `Select` simplification.
//! - `Bitcast` roundtrips and identity bitcasts.
//! - `CompositeExtract(CompositeConstruct(...), i)` -> component `i`.
//! - Uniform `OpPhi` collapsing (all incoming values equal).
//! - Same-condition guard-then-break fusion (`if (c) { store v, k; } if (c) { break; }`
//!   -> `if (c) { store v, k; break; }` inside loops).

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE};
use super::ir::{
    FnBlocks, ModInfo, OP_BAND, OP_BITCAST, OP_BOR, OP_BXOR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_EXT_FABS, OP_EXT_FMA, OP_EXT_INST, OP_EXT_NMAX, OP_EXT_NMIN,
    OP_FADD, OP_FMUL, OP_FNEGATE, OP_IADD, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_LSHR, OP_PHI, OP_SELECT, OP_SHL, OP_STORE, enc, inst_def, inst_op,
    remap_labels, remap_value_ids,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlgStats {
    pub(crate) fp_folds: usize,
    pub(crate) int_folds: usize,
    pub(crate) sel_phi_folds: usize,
    pub(crate) store_break_fused: usize,
}

impl AlgStats {
    pub(crate) fn any(self) -> bool {
        self.fp_folds + self.int_folds + self.sel_phi_folds + self.store_break_fused > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.fp_folds += o.fp_folds;
        self.int_folds += o.int_folds;
        self.sel_phi_folds += o.sel_phi_folds;
        self.store_break_fused += o.store_break_fused;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let (info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = AlgStats::default();
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        total.add(opt_fn(&mut fb, &info));
        fn_words.push(fb.into_words());
    }
    total.any().then(|| (info.finish(fn_words), total))
}

fn opt_fn(fb: &mut FnBlocks, info: &ModInfo) -> AlgStats {
    let mut st = AlgStats::default();
    let fn_vars = super::ir::collect_fn_vars(fb);

    // Index all value definitions in the function.
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::new();
    for (_, body) in &fb.blocks {
        for iw in body {
            if let Some(d) = inst_def(iw) {
                defs.insert(d, iw.clone());
            }
        }
    }

    let glsl = info.glsl_ext;
    let is_ext = |iw: &[u32], eop: u32| -> bool {
        inst_op(iw) == OP_EXT_INST && glsl.is_some() && iw.len() >= 5 && iw[3] == glsl.unwrap() && iw[4] == eop
    };
    let f32_is = |id: u32, bits: u32| info.const_f32.get(&id) == Some(&bits);
    let u32_of = |id: u32| info.const_u32.get(&id).copied();
    let u32_zero = |id: u32| info.const_u32.get(&id) == Some(&0);
    let u32_all1 = |id: u32| info.const_u32.get(&id) == Some(&u32::MAX);

    let mut alias: HashMap<u32, u32> = HashMap::new();
    let resolve = |al: &HashMap<u32, u32>, mut id: u32| -> u32 {
        for _ in 0..16 {
            match al.get(&id) {
                Some(&n) if n != id => id = n,
                _ => return id,
            }
        }
        id
    };

    for (_, body) in &mut fb.blocks {
        for iw in body.iter_mut() {
            if !alias.is_empty() {
                remap_value_ids(iw, &alias);
            }
            let op = inst_op(iw);
            let Some(def) = inst_def(iw) else { continue };
            let nc = info.no_contraction.contains(&def);

            // 1. Uniform OpPhi collapse.
            if op == OP_PHI && iw.len() >= 5 {
                let first = resolve(&alias, iw[3]);
                let mut all_same = true;
                let mut j = 5;
                while j < iw.len() {
                    if resolve(&alias, iw[j]) != first {
                        all_same = false;
                        break;
                    }
                    j += 2;
                }
                if all_same && first != def {
                    alias.insert(def, first);
                    st.sel_phi_folds += 1;
                    continue;
                }
            }

            // 2. NMax(x, x) / NMin(x, x) -> x (bit-exact for IEEE non-sNaN).
            if (is_ext(iw, OP_EXT_NMAX) || is_ext(iw, OP_EXT_NMIN))
                && iw.len() == 7
                && resolve(&alias, iw[5]) == resolve(&alias, iw[6])
            {
                let x = resolve(&alias, iw[5]);
                alias.insert(def, x);
                st.fp_folds += 1;
                continue;
            }

            // 3. FAbs(FNegate(x)) -> FAbs(x), FAbs(FAbs(x)) -> FAbs(x).
            if is_ext(iw, OP_EXT_FABS) && iw.len() == 6 {
                let x = resolve(&alias, iw[5]);
                if let Some(xd) = defs.get(&x) {
                    if is_ext(xd, OP_EXT_FABS) && xd.len() == 6 {
                        alias.insert(def, x);
                        st.fp_folds += 1;
                        continue;
                    }
                    if inst_op(xd) == OP_FNEGATE && xd.len() == 4 {
                        let inner = resolve(&alias, xd[3]);
                        iw[5] = inner;
                        defs.insert(def, iw.clone());
                        st.fp_folds += 1;
                        continue;
                    }
                }
            }

            // 4. FNegate(FNegate(x)) -> x.
            if op == OP_FNEGATE && iw.len() == 4 {
                let x = resolve(&alias, iw[3]);
                if let Some(xd) = defs.get(&x)
                    && inst_op(xd) == OP_FNEGATE
                    && xd.len() == 4
                {
                    let inner = resolve(&alias, xd[3]);
                    alias.insert(def, inner);
                    st.fp_folds += 1;
                    continue;
                }
            }

            // 5. Squaring drops FAbs: FMul(FAbs(x), FAbs(x)) -> FMul(x, x), Fma(FAbs(x), FAbs(x), c) -> Fma(x, x, c).
            if op == OP_FMUL && iw.len() == 5 {
                let (a, b) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                if a == b
                    && let Some(ad) = defs.get(&a)
                    && is_ext(ad, OP_EXT_FABS)
                    && ad.len() == 6
                {
                    let inner = resolve(&alias, ad[5]);
                    iw[3] = inner;
                    iw[4] = inner;
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
            }
            if is_ext(iw, OP_EXT_FMA) && iw.len() == 8 {
                let (a, b, c) = (
                    resolve(&alias, iw[5]),
                    resolve(&alias, iw[6]),
                    resolve(&alias, iw[7]),
                );
                if a == b
                    && let Some(ad) = defs.get(&a)
                    && is_ext(ad, OP_EXT_FABS)
                    && ad.len() == 6
                {
                    let inner = resolve(&alias, ad[5]);
                    iw[5] = inner;
                    iw[6] = inner;
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                // Fma(-a, -b, c) -> Fma(a, b, c).
                if let (Some(ad), Some(bd)) = (defs.get(&a), defs.get(&b))
                    && inst_op(ad) == OP_FNEGATE
                    && inst_op(bd) == OP_FNEGATE
                    && ad.len() == 4
                    && bd.len() == 4
                {
                    iw[5] = resolve(&alias, ad[3]);
                    iw[6] = resolve(&alias, bd[3]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                // Fma(a, 1.0, c) -> FAdd(a, c) (exact in RTNE, respects NoContraction).
                if !nc && f32_is(b, 1.0f32.to_bits()) {
                    *iw = enc(OP_FADD, &[iw[1], def, a, c]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if !nc && f32_is(a, 1.0f32.to_bits()) {
                    *iw = enc(OP_FADD, &[iw[1], def, b, c]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
            }

            // 6. Bitcast identity and roundtrip.
            if op == OP_BITCAST && iw.len() == 4 {
                let x = resolve(&alias, iw[3]);
                let dst_ty = iw[1];
                if let Some(xd) = defs.get(&x) {
                    if xd.len() >= 2 && xd[1] == dst_ty {
                        alias.insert(def, x);
                        st.int_folds += 1;
                        continue;
                    }
                    if inst_op(xd) == OP_BITCAST && xd.len() == 4 {
                        let inner = resolve(&alias, xd[3]);
                        if let Some(id) = defs.get(&inner)
                            && id.len() >= 2
                            && id[1] == dst_ty
                        {
                            alias.insert(def, inner);
                            st.int_folds += 1;
                            continue;
                        }
                    }
                }
            }

            // 7. CompositeExtract(CompositeConstruct(...), i) -> component i.
            if op == OP_COMPOSITE_EXTRACT && iw.len() == 5 {
                let agg = resolve(&alias, iw[3]);
                let idx = iw[4] as usize;
                if let Some(ad) = defs.get(&agg)
                    && inst_op(ad) == OP_COMPOSITE_CONSTRUCT
                    && 3 + idx < ad.len()
                {
                    let elem = resolve(&alias, ad[3 + idx]);
                    alias.insert(def, elem);
                    st.sel_phi_folds += 1;
                    continue;
                }
            }

            // 8. Select identities and same-condition simplifications.
            if op == OP_SELECT && iw.len() == 6 {
                let (c, t, f) = (
                    resolve(&alias, iw[3]),
                    resolve(&alias, iw[4]),
                    resolve(&alias, iw[5]),
                );
                if t == f {
                    alias.insert(def, t);
                    st.sel_phi_folds += 1;
                    continue;
                }
                if let Some(cb) = info.const_bool.get(&c) {
                    alias.insert(def, if *cb { t } else { f });
                    st.sel_phi_folds += 1;
                    continue;
                }
                if let Some(cd) = defs.get(&c)
                    && inst_op(cd) == OP_LOGICAL_NOT
                    && cd.len() == 4
                {
                    iw[3] = resolve(&alias, cd[3]);
                    iw[4] = f;
                    iw[5] = t;
                    defs.insert(def, iw.clone());
                    st.sel_phi_folds += 1;
                    continue;
                }
                if let Some(td) = defs.get(&t)
                    && inst_op(td) == OP_SELECT
                    && td.len() == 6
                    && resolve(&alias, td[3]) == c
                {
                    iw[4] = resolve(&alias, td[4]);
                    defs.insert(def, iw.clone());
                    st.sel_phi_folds += 1;
                    continue;
                }
                if let Some(fd) = defs.get(&f)
                    && inst_op(fd) == OP_SELECT
                    && fd.len() == 6
                    && resolve(&alias, fd[3]) == c
                {
                    iw[5] = resolve(&alias, fd[5]);
                    defs.insert(def, iw.clone());
                    st.sel_phi_folds += 1;
                    continue;
                }
            }

            // 9. Exact integer identities & single-step constant mask/add folding.
            if iw.len() == 5 {
                let (a, b) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                match op {
                    OP_BAND => {
                        if a == b || u32_all1(b) || u32_zero(a) {
                            alias.insert(def, a);
                            st.int_folds += 1;
                        } else if u32_all1(a) || u32_zero(b) {
                            alias.insert(def, b);
                            st.int_folds += 1;
                        } else if let (Some(c2), Some(ad)) = (u32_of(b), defs.get(&a))
                            && inst_op(ad) == OP_BAND
                            && ad.len() == 5
                            && let Some(c1) = u32_of(resolve(&alias, ad[4]))
                            && (c1 & c2) == c2
                        {
                            iw[3] = resolve(&alias, ad[3]);
                            defs.insert(def, iw.clone());
                            st.int_folds += 1;
                        }
                    }
                    OP_BOR => {
                        if a == b || u32_zero(b) || u32_all1(a) {
                            alias.insert(def, a);
                            st.int_folds += 1;
                        } else if u32_zero(a) || u32_all1(b) {
                            alias.insert(def, b);
                            st.int_folds += 1;
                        } else if let (Some(c2), Some(ad)) = (u32_of(b), defs.get(&a))
                            && inst_op(ad) == OP_BOR
                            && ad.len() == 5
                            && let Some(c1) = u32_of(resolve(&alias, ad[4]))
                            && (c1 | c2) == c2
                        {
                            iw[3] = resolve(&alias, ad[3]);
                            defs.insert(def, iw.clone());
                            st.int_folds += 1;
                        }
                    }
                    OP_BXOR | OP_IADD | OP_ISUB => {
                        if u32_zero(b) {
                            alias.insert(def, a);
                            st.int_folds += 1;
                        } else if op != OP_ISUB && u32_zero(a) {
                            alias.insert(def, b);
                            st.int_folds += 1;
                        }
                    }
                    OP_SHL | OP_LSHR => {
                        if u32_zero(b) {
                            alias.insert(def, a);
                            st.int_folds += 1;
                        }
                    }
                    OP_LOGICAL_AND => {
                        if a == b
                            || info.const_bool.get(&b) == Some(&true)
                            || info.const_bool.get(&a) == Some(&false)
                        {
                            alias.insert(def, a);
                            st.sel_phi_folds += 1;
                        } else if info.const_bool.get(&a) == Some(&true)
                            || info.const_bool.get(&b) == Some(&false)
                        {
                            alias.insert(def, b);
                            st.sel_phi_folds += 1;
                        }
                    }
                    OP_LOGICAL_OR => {
                        if a == b
                            || info.const_bool.get(&b) == Some(&false)
                            || info.const_bool.get(&a) == Some(&true)
                        {
                            alias.insert(def, a);
                            st.sel_phi_folds += 1;
                        } else if info.const_bool.get(&a) == Some(&false)
                            || info.const_bool.get(&b) == Some(&true)
                        {
                            alias.insert(def, b);
                            st.sel_phi_folds += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !alias.is_empty() {
        for (_, body) in &mut fb.blocks {
            for iw in body.iter_mut() {
                remap_value_ids(iw, &alias);
            }
        }
    }

    // 10. Fuse `if (c) { OpStore %fn_var, val; } if (c) { br %t; } else { br %f; }`
    //     into `if (c) { OpStore %fn_var, val; br %t; } else { br %f; }`
    //     (exact pattern in `151fe94a`'s raymarch loop at %2664/%2665!).
    st.store_break_fused += fuse_cond_store_before_same_branch(fb, &fn_vars);
    st
}

fn fuse_cond_store_before_same_branch(fb: &mut FnBlocks, fn_vars: &HashSet<u32>) -> usize {
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let mut fused = 0usize;
    let mut lbl_remap: HashMap<u32, u32> = HashMap::new();

    let n = fb.blocks.len();
    for bi in 0..n {
        let len = fb.blocks[bi].1.len();
        if len < 2 {
            continue;
        }
        let sm = &fb.blocks[bi].1[len - 2];
        let br = &fb.blocks[bi].1[len - 1];
        if inst_op(sm) != OP_SELECTION_MERGE || inst_op(br) != OP_BRANCH_CONDITIONAL || br.len() < 4 {
            continue;
        }
        let cond = br[1];
        let merge_lbl = sm[1];
        let (t_lbl, f_lbl) = (br[2], br[3]);
        if f_lbl != merge_lbl || t_lbl == merge_lbl {
            continue;
        }
        let (Some(&ti), Some(&mi)) = (lmap.get(&t_lbl), lmap.get(&merge_lbl)) else {
            continue;
        };
        if preds[ti].len() != 1 || preds[mi].len() != 2 {
            continue;
        }
        // `t_lbl` must contain only stores to Function vars + `OpBranch %merge_lbl`.
        let t_body = &fb.blocks[ti].1;
        if t_body.len() < 2
            || inst_op(t_body.last().unwrap()) != OP_BRANCH
            || t_body.last().unwrap()[1] != merge_lbl
            || !t_body[..t_body.len() - 1]
                .iter()
                .all(|i| inst_op(i) == OP_STORE && i.len() == 3 && fn_vars.contains(&i[1]))
        {
            continue;
        }
        // `merge_lbl` must contain only `OpSelectionMerge` + `OpBranchConditional %cond %next_t %next_f` (no phis).
        let m_body = &fb.blocks[mi].1;
        if m_body.len() != 2
            || inst_op(&m_body[0]) != OP_SELECTION_MERGE
            || inst_op(&m_body[1]) != OP_BRANCH_CONDITIONAL
            || m_body[1].len() < 4
            || m_body[1][1] != cond
        {
            continue;
        }
        let next_merge = m_body[0][1];
        let next_merge_ctl = m_body[0][2];
        let (next_t, next_f) = (m_body[1][2], m_body[1][3]);
        let (Some(&nti), Some(&nfi)) = (lmap.get(&next_t), lmap.get(&next_f)) else {
            continue;
        };
        // Require `next_t` has only `mi` as predecessor (safe to insert stores without affecting other paths).
        if preds[nti].len() != 1 || nti == nfi {
            continue;
        }
        // Guard against OpPhi in `next_f` referencing `merge_lbl` (we will redirect `mi` -> `bi`, so update phi).
        let stores: Vec<Vec<u32>> = t_body[..t_body.len() - 1].to_vec();
        let bi_lbl = fb.blocks[bi].0;
        let next_t_lbl = fb.blocks[nti].0;
        // Move stores to the front of `next_t`, redirect `bi` directly to `next_t`/`next_f` with `next_merge`.
        fb.blocks[nti].1.splice(0..0, stores);
        fb.blocks[bi].1[len - 2] = enc(OP_SELECTION_MERGE, &[next_merge, next_merge_ctl]);
        fb.blocks[bi].1[len - 1] = enc(OP_BRANCH_CONDITIONAL, &[cond, next_t_lbl, next_f]);
        lbl_remap.insert(merge_lbl, bi_lbl);
        fused += 1;
    }

    if fused > 0 {
        for (_, body) in &mut fb.blocks {
            for iw in body.iter_mut() {
                if inst_op(iw) == OP_PHI {
                    remap_labels(iw, &lbl_remap);
                }
            }
        }
        fb.prune_unreachable();
    }
    fused
}
