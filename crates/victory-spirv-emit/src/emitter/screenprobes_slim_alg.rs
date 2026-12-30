//! Exact, bit-exact, `NoContraction`-safe algebraic and control-flow folds for
//! [`super::screenprobes_slim`].
//!
//! All folds preserve IEEE 754 bit patterns (including signed zeros, infinities,
//! and NaNs) and never contract or reassociate instructions decorated with
//! `NoContraction`.

#[path = "screenprobes_slim_alg_int.rs"]
mod int_opt;

use victory_spirv::det::HashMap;

use super::ir::{
    FnBlocks, ModInfo, OP_BITCAST, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_FABS,
    OP_EXT_FMA, OP_EXT_INST, OP_EXT_NMAX, OP_EXT_NMIN, OP_EXT_SMAX, OP_EXT_SMIN, OP_EXT_UMAX,
    OP_EXT_UMIN, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FSUB, OP_IEQUAL, OP_INOTEQUAL, OP_LOGICAL_NOT,
    OP_PHI, OP_SELECT, enc, for_each_ref_id, inst_def, inst_op, remap_value_ids,
};
use self::int_opt::{fold_int_and_logical, fuse_cond_store_before_same_branch, resolve, simplify_outer_guards};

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
    let (mut info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = AlgStats::default();
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        total.add(opt_fn(&mut fb, &mut info));
        fn_words.push(fb.into_words());
    }
    total.any().then(|| (info.finish(fn_words), total))
}

fn opt_fn(fb: &mut FnBlocks, info: &mut ModInfo) -> AlgStats {
    let mut st = AlgStats::default();
    let fn_vars = super::ir::collect_fn_vars(fb);

    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut uses: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &fb.blocks {
        for iw in body {
            if let Some(d) = inst_def(iw) {
                defs.insert(d, iw.clone());
            }
            for_each_ref_id(iw, |rid| {
                *uses.entry(rid).or_insert(0) += 1;
            });
        }
    }

    let glsl = info.glsl_ext;
    let is_ext = |iw: &[u32], eop: u32| -> bool {
        inst_op(iw) == OP_EXT_INST
            && glsl.is_some()
            && iw.len() >= 5
            && iw[3] == glsl.unwrap()
            && iw[4] == eop
    };

    let mut alias: HashMap<u32, u32> = HashMap::default();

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

            // 2. NMax/NMin/SMax/SMin/UMax/UMin(x, x) -> x.
            if (is_ext(iw, OP_EXT_NMAX)
                || is_ext(iw, OP_EXT_NMIN)
                || is_ext(iw, OP_EXT_SMAX)
                || is_ext(iw, OP_EXT_SMIN)
                || is_ext(iw, OP_EXT_UMAX)
                || is_ext(iw, OP_EXT_UMIN))
                && iw.len() == 7
                && resolve(&alias, iw[5]) == resolve(&alias, iw[6])
            {
                alias.insert(def, resolve(&alias, iw[5]));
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
                        iw[5] = resolve(&alias, xd[3]);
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
                    alias.insert(def, resolve(&alias, xd[3]));
                    st.fp_folds += 1;
                    continue;
                }
            }

            // 5. Squaring drops FAbs & exact FNegate/FAdd/FSub/FMul/Fma folds (!NoContraction).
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
                if let (Some(ad), Some(bd)) = (defs.get(&a), defs.get(&b))
                    && inst_op(ad) == OP_FNEGATE
                    && inst_op(bd) == OP_FNEGATE
                    && ad.len() == 4
                    && bd.len() == 4
                {
                    iw[3] = resolve(&alias, ad[3]);
                    iw[4] = resolve(&alias, bd[3]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if let Some(ad) = defs.get(&a)
                    && inst_op(ad) == OP_FNEGATE
                    && ad.len() == 4
                    && let Some(&bits) = info.const_f32.get(&b)
                    && let Some(&neg_c) = info.const_f32_by_ty.get(&(iw[1], bits ^ 0x8000_0000))
                {
                    iw[3] = resolve(&alias, ad[3]);
                    iw[4] = neg_c;
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if let Some(bd) = defs.get(&b)
                    && inst_op(bd) == OP_FNEGATE
                    && bd.len() == 4
                    && let Some(&bits) = info.const_f32.get(&a)
                    && let Some(&neg_c) = info.const_f32_by_ty.get(&(iw[1], bits ^ 0x8000_0000))
                {
                    iw[3] = neg_c;
                    iw[4] = resolve(&alias, bd[3]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
            }
            if !nc && op == OP_FADD && iw.len() == 5 {
                let (a, b) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                if let Some(bd) = defs.get(&b)
                    && inst_op(bd) == OP_FNEGATE
                    && bd.len() == 4
                {
                    *iw = enc(OP_FSUB, &[iw[1], def, a, resolve(&alias, bd[3])]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if let Some(ad) = defs.get(&a)
                    && inst_op(ad) == OP_FNEGATE
                    && ad.len() == 4
                {
                    *iw = enc(OP_FSUB, &[iw[1], def, b, resolve(&alias, ad[3])]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
            }
            if !nc && op == OP_FSUB && iw.len() == 5 {
                let (a, b) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                if let Some(bd) = defs.get(&b)
                    && inst_op(bd) == OP_FNEGATE
                    && bd.len() == 4
                {
                    *iw = enc(OP_FADD, &[iw[1], def, a, resolve(&alias, bd[3])]);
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
                if let Some(ad) = defs.get(&a)
                    && inst_op(ad) == OP_FNEGATE
                    && ad.len() == 4
                    && let Some(&bits) = info.const_f32.get(&b)
                    && let Some(&neg_c) = info.const_f32_by_ty.get(&(iw[1], bits ^ 0x8000_0000))
                {
                    iw[5] = resolve(&alias, ad[3]);
                    iw[6] = neg_c;
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if let Some(bd) = defs.get(&b)
                    && inst_op(bd) == OP_FNEGATE
                    && bd.len() == 4
                    && let Some(&bits) = info.const_f32.get(&a)
                    && let Some(&neg_c) = info.const_f32_by_ty.get(&(iw[1], bits ^ 0x8000_0000))
                {
                    iw[5] = neg_c;
                    iw[6] = resolve(&alias, bd[3]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if !nc && info.const_f32.get(&b) == Some(&1.0f32.to_bits()) {
                    *iw = enc(OP_FADD, &[iw[1], def, a, c]);
                    defs.insert(def, iw.clone());
                    st.fp_folds += 1;
                    continue;
                }
                if !nc && info.const_f32.get(&a) == Some(&1.0f32.to_bits()) {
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
                    alias.insert(def, resolve(&alias, ad[3 + idx]));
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
                if info.const_bool.get(&t) == Some(&true) && info.const_bool.get(&f) == Some(&false) {
                    alias.insert(def, c);
                    st.sel_phi_folds += 1;
                    continue;
                }
                if info.const_bool.get(&t) == Some(&false) && info.const_bool.get(&f) == Some(&true) {
                    *iw = enc(OP_LOGICAL_NOT, &[iw[1], def, c]);
                    defs.insert(def, iw.clone());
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

            // 8b. LogicalNot(LogicalNot(x)) -> x; LogicalNot(IEqual/INotEqual) -> flip.
            if op == OP_LOGICAL_NOT && iw.len() == 4 {
                let x = resolve(&alias, iw[3]);
                if let Some(xd) = defs.get(&x) {
                    let xop = inst_op(xd);
                    if xop == OP_LOGICAL_NOT && xd.len() == 4 {
                        alias.insert(def, resolve(&alias, xd[3]));
                        st.sel_phi_folds += 1;
                        continue;
                    }
                    if (xop == OP_IEQUAL || xop == OP_INOTEQUAL) && xd.len() == 5 {
                        let flip = if xop == OP_IEQUAL { OP_INOTEQUAL } else { OP_IEQUAL };
                        *iw = enc(flip, &[iw[1], def, resolve(&alias, xd[3]), resolve(&alias, xd[4])]);
                        defs.insert(def, iw.clone());
                        st.sel_phi_folds += 1;
                        continue;
                    }
                }
            }

            // 9. Exact integer, shift-pair masking & logical/select-cmp folds.
            fold_int_and_logical(iw, def, op, info, &mut defs, &mut alias, &mut st);
        }
    }

    if !alias.is_empty() {
        for (_, body) in &mut fb.blocks {
            for iw in body.iter_mut() {
                remap_value_ids(iw, &alias);
            }
        }
    }

    // 9b. Simplify redundant outer guard in descriptor bounds checks.
    st.sel_phi_folds += simplify_outer_guards(fb, info, &defs, &uses);

    // 10. Fuse same-condition guard-store-before-branch inside loops.
    st.store_break_fused += fuse_cond_store_before_same_branch(fb, &fn_vars);
    st
}
