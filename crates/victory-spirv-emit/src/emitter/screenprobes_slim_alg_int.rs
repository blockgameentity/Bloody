//! Integer, logical, bounds-guard, and store-before-branch folds split out of
//! [`super::alg`] (`screenprobes_slim_alg.rs`) to stay under the 600-line cap.

use victory_spirv::det::{HashMap, HashSet};

use super::super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE};
use super::super::ir::{
    FnBlocks, ModInfo, OP_BAND, OP_BOR, OP_BXOR, OP_IADD, OP_IEQUAL, OP_INOTEQUAL, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LSHR, OP_PHI, OP_SELECT, OP_SHL, OP_STORE,
    OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN_EQUAL, enc, inst_op, remap_labels,
};
use super::AlgStats;

#[inline]
pub(super) fn resolve(al: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..16 {
        match al.get(&id) {
            Some(&n) if n != id => id = n,
            _ => return id,
        }
    }
    id
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_int_and_logical(
    iw: &mut Vec<u32>,
    def: u32,
    op: u32,
    info: &mut ModInfo,
    defs: &mut HashMap<u32, Vec<u32>>,
    alias: &mut HashMap<u32, u32>,
    st: &mut AlgStats,
) {
    if iw.len() != 5 {
        return;
    }
    let (a, b) = (resolve(alias, iw[3]), resolve(alias, iw[4]));
    let u32_of = |info: &ModInfo, id: u32| info.const_u32.get(&id).copied();
    let u32_zero = |info: &ModInfo, id: u32| info.const_u32.get(&id) == Some(&0);
    let u32_all1 = |info: &ModInfo, id: u32| info.const_u32.get(&id) == Some(&u32::MAX);
    match op {
        OP_BAND => {
            if a == b || u32_all1(info, b) || u32_zero(info, a) {
                alias.insert(def, a);
                st.int_folds += 1;
            } else if u32_all1(info, a) || u32_zero(info, b) {
                alias.insert(def, b);
                st.int_folds += 1;
            } else if let Some(ad) = defs.get(&a)
                && inst_op(ad) == OP_BAND
                && ad.len() == 5
            {
                let (aa, ab) = (resolve(alias, ad[3]), resolve(alias, ad[4]));
                if aa == b || ab == b {
                    alias.insert(def, a);
                    st.int_folds += 1;
                } else if let (Some(c1), Some(c2)) = (u32_of(info, ab), u32_of(info, b))
                    && ad[1] == iw[1]
                    && let Some(cid) = info.ensure_int_const(iw[1], c1 & c2)
                {
                    iw[3] = aa;
                    iw[4] = cid;
                    defs.insert(def, iw.clone());
                    st.int_folds += 1;
                }
            }
        }
        OP_BOR => {
            if a == b || u32_zero(info, b) || u32_all1(info, a) {
                alias.insert(def, a);
                st.int_folds += 1;
            } else if u32_zero(info, a) || u32_all1(info, b) {
                alias.insert(def, b);
                st.int_folds += 1;
            } else if let Some(ad) = defs.get(&a)
                && inst_op(ad) == OP_BOR
                && ad.len() == 5
            {
                let (aa, ab) = (resolve(alias, ad[3]), resolve(alias, ad[4]));
                if aa == b || ab == b {
                    alias.insert(def, a);
                    st.int_folds += 1;
                } else if let (Some(c1), Some(c2)) = (u32_of(info, ab), u32_of(info, b))
                    && ad[1] == iw[1]
                    && let Some(cid) = info.ensure_int_const(iw[1], c1 | c2)
                {
                    iw[3] = aa;
                    iw[4] = cid;
                    defs.insert(def, iw.clone());
                    st.int_folds += 1;
                }
            }
        }
        OP_BXOR | OP_IADD | OP_ISUB => {
            if u32_zero(info, b) {
                alias.insert(def, a);
                st.int_folds += 1;
            } else if op != OP_ISUB && u32_zero(info, a) {
                alias.insert(def, b);
                st.int_folds += 1;
            } else if op == OP_IADD
                && let (Some(c2), Some(ad)) = (u32_of(info, b), defs.get(&a))
                && inst_op(ad) == OP_IADD
                && ad.len() == 5
                && ad[1] == iw[1]
                && let Some(c1) = u32_of(info, resolve(alias, ad[4]))
            {
                let sum = c1.wrapping_add(c2);
                let x = resolve(alias, ad[3]);
                if sum == 0 {
                    alias.insert(def, x);
                    st.int_folds += 1;
                } else if let Some(cid) = info.ensure_int_const(iw[1], sum) {
                    iw[3] = x;
                    iw[4] = cid;
                    defs.insert(def, iw.clone());
                    st.int_folds += 1;
                }
            }
        }
        OP_SHL | OP_LSHR => {
            if u32_zero(info, b) {
                alias.insert(def, a);
                st.int_folds += 1;
            } else if let Some(k) = u32_of(info, b)
                && (1..=31).contains(&k)
                && info.int_width.get(&iw[1]) == Some(&32)
                && let Some(ad) = defs.get(&a)
                && ad.len() == 5
                && info.int_width.get(&ad[1]) == Some(&32)
                && u32_of(info, resolve(alias, ad[4])) == Some(k)
                && ((op == OP_LSHR && inst_op(ad) == OP_SHL)
                    || (op == OP_SHL && inst_op(ad) == OP_LSHR))
                && let Some(xd) = defs.get(&resolve(alias, ad[3]))
                && xd.len() >= 2
                && xd[1] == iw[1]
            {
                let mask = if op == OP_LSHR { u32::MAX >> k } else { !((1u32 << k) - 1) };
                let x = resolve(alias, ad[3]);
                if let Some(mid) = info.ensure_int_const(iw[1], mask) {
                    *iw = enc(OP_BAND, &[iw[1], def, x, mid]);
                    defs.insert(def, iw.clone());
                    st.int_folds += 1;
                }
            }
        }
        OP_IEQUAL | OP_INOTEQUAL => {
            let (sel_id, c_val) = if let Some(cv) = u32_of(info, b) {
                (a, cv)
            } else if let Some(cv) = u32_of(info, a) {
                (b, cv)
            } else {
                (0, 0)
            };
            if sel_id != 0
                && let Some(sd) = defs.get(&sel_id)
                && inst_op(sd) == OP_SELECT
                && sd.len() == 6
                && let (Some(tv), Some(fv)) = (
                    u32_of(info, resolve(alias, sd[4])),
                    u32_of(info, resolve(alias, sd[5])),
                )
            {
                let eq_t = tv == c_val;
                let eq_f = fv == c_val;
                if eq_t != eq_f {
                    let sc = resolve(alias, sd[3]);
                    if (op == OP_IEQUAL) == eq_t {
                        alias.insert(def, sc);
                    } else {
                        *iw = enc(OP_LOGICAL_NOT, &[iw[1], def, sc]);
                        defs.insert(def, iw.clone());
                    }
                    st.sel_phi_folds += 1;
                }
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
            } else if let Some(ad) = defs.get(&a)
                && inst_op(ad) == OP_LOGICAL_AND
                && ad.len() == 5
                && (resolve(alias, ad[3]) == b || resolve(alias, ad[4]) == b)
            {
                alias.insert(def, a);
                st.sel_phi_folds += 1;
            } else if let Some(bd) = defs.get(&b)
                && inst_op(bd) == OP_LOGICAL_AND
                && bd.len() == 5
                && (resolve(alias, bd[3]) == a || resolve(alias, bd[4]) == a)
            {
                alias.insert(def, b);
                st.sel_phi_folds += 1;
            } else if let Some(bd) = defs.get(&b)
                && inst_op(bd) == OP_LOGICAL_NOT
                && bd.len() == 4
                && resolve(alias, bd[3]) == a
                && let Some(fid) = info.const_bool_ids[0]
            {
                alias.insert(def, fid);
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
            } else if let Some(ad) = defs.get(&a)
                && inst_op(ad) == OP_LOGICAL_OR
                && ad.len() == 5
                && (resolve(alias, ad[3]) == b || resolve(alias, ad[4]) == b)
            {
                alias.insert(def, a);
                st.sel_phi_folds += 1;
            } else if let Some(bd) = defs.get(&b)
                && inst_op(bd) == OP_LOGICAL_OR
                && bd.len() == 5
                && (resolve(alias, bd[3]) == a || resolve(alias, bd[4]) == a)
            {
                alias.insert(def, b);
                st.sel_phi_folds += 1;
            } else if let Some(bd) = defs.get(&b)
                && inst_op(bd) == OP_LOGICAL_NOT
                && bd.len() == 4
                && resolve(alias, bd[3]) == a
                && let Some(tid) = info.const_bool_ids[1]
            {
                alias.insert(def, tid);
                st.sel_phi_folds += 1;
            }
        }
        _ => {}
    }
}

/// Drops redundant outer guard in:
/// `ULe(k1, Select(outer && inner, len, UINT_MAX)) && UGe(Select(outer, mapped, 0), k2)` (`k2 > 0`).
pub(super) fn simplify_outer_guards(
    fb: &mut FnBlocks,
    info: &ModInfo,
    defs: &HashMap<u32, Vec<u32>>,
    uses: &HashMap<u32, u32>,
) -> usize {
    let mut simplify_sel: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &fb.blocks {
        for iw in body {
            if inst_op(iw) != OP_LOGICAL_AND || iw.len() != 5 {
                continue;
            }
            for (c1, c2) in [(iw[3], iw[4]), (iw[4], iw[3])] {
                let (Some(d1), Some(d2)) = (defs.get(&c1), defs.get(&c2)) else { continue };
                if inst_op(d1) != OP_ULESS_THAN_EQUAL
                    || inst_op(d2) != OP_UGREATER_THAN_EQUAL
                    || d1.len() != 5
                    || d2.len() != 5
                {
                    continue;
                }
                let (s1_id, s2_id, k2_id) = (d1[4], d2[3], d2[4]);
                let Some(&k2) = info.const_u32.get(&k2_id) else { continue };
                if k2 == 0 || uses.get(&c1).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let (Some(s1), Some(s2)) = (defs.get(&s1_id), defs.get(&s2_id)) else { continue };
                if inst_op(s1) != OP_SELECT
                    || inst_op(s2) != OP_SELECT
                    || s1.len() != 6
                    || s2.len() != 6
                    || uses.get(&s1_id).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                if info.const_u32.get(&s1[5]) != Some(&u32::MAX)
                    || info.const_u32.get(&s2[5]) != Some(&0)
                {
                    continue;
                }
                let outer = s2[3];
                let Some(cond_in) = defs.get(&s1[3]) else { continue };
                if inst_op(cond_in) != OP_LOGICAL_AND || cond_in.len() != 5 {
                    continue;
                }
                let inner = if cond_in[3] == outer {
                    cond_in[4]
                } else if cond_in[4] == outer {
                    cond_in[3]
                } else {
                    continue;
                };
                simplify_sel.insert(s1_id, inner);
            }
        }
    }
    if simplify_sel.is_empty() {
        return 0;
    }
    let mut n = 0usize;
    for (_, body) in &mut fb.blocks {
        for iw in body.iter_mut() {
            if inst_op(iw) == OP_SELECT
                && iw.len() == 6
                && let Some(&new_cond) = simplify_sel.get(&iw[2])
            {
                iw[3] = new_cond;
                n += 1;
            }
        }
    }
    n
}

pub(super) fn fuse_cond_store_before_same_branch(fb: &mut FnBlocks, fn_vars: &HashSet<u32>) -> usize {
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let mut merge_target_count: HashMap<u32, usize> = HashMap::default();
    for (_, body) in &fb.blocks {
        for iw in body {
            let op = inst_op(iw);
            if op == OP_SELECTION_MERGE && iw.len() >= 2 {
                *merge_target_count.entry(iw[1]).or_insert(0) += 1;
            } else if op == super::super::super::guard_spv::OP_LOOP_MERGE && iw.len() >= 3 {
                *merge_target_count.entry(iw[1]).or_insert(0) += 1;
                *merge_target_count.entry(iw[2]).or_insert(0) += 1;
            }
        }
    }
    let mut fused = 0usize;
    let mut lbl_remap: HashMap<u32, u32> = HashMap::default();
    let mut dead_blocks: HashSet<usize> = HashSet::default();

    let n = fb.blocks.len();
    for bi in 0..n {
        if dead_blocks.contains(&bi) {
            continue;
        }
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
        if merge_target_count.get(&merge_lbl).copied().unwrap_or(0) > 1 {
            continue;
        }
        let (Some(&ti), Some(&mi)) = (lmap.get(&t_lbl), lmap.get(&merge_lbl)) else {
            continue;
        };
        if dead_blocks.contains(&mi) || dead_blocks.contains(&ti) {
            continue;
        }
        if preds[ti].len() != 1 || preds[mi].len() != 2 {
            continue;
        }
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
        if next_merge == merge_lbl {
            continue;
        }
        let (next_t, next_f) = (m_body[1][2], m_body[1][3]);
        let (Some(&nti), Some(&nfi)) = (lmap.get(&next_t), lmap.get(&next_f)) else {
            continue;
        };
        if preds[nti].len() != 1 || nti == nfi || nti == mi || nfi == mi || nti == bi || nfi == bi {
            continue;
        }
        let stores: Vec<Vec<u32>> = t_body[..t_body.len() - 1].to_vec();
        let bi_lbl = fb.blocks[bi].0;
        let next_t_lbl = fb.blocks[nti].0;
        fb.blocks[nti].1.splice(0..0, stores);
        fb.blocks[bi].1[len - 2] = enc(OP_SELECTION_MERGE, &[next_merge, next_merge_ctl]);
        fb.blocks[bi].1[len - 1] = enc(OP_BRANCH_CONDITIONAL, &[cond, next_t_lbl, next_f]);
        lbl_remap.insert(merge_lbl, bi_lbl);
        dead_blocks.insert(ti);
        dead_blocks.insert(mi);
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
