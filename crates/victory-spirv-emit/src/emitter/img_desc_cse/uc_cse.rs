//! `UniformConstant` descriptor both-arms hoisting, `OpImage(OpSampledImage)`
//! unwrapping, and dominator-tree `UniformConstant` + `OpImage` CSE.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    Inst, OP_BRANCH_CONDITIONAL, OP_FUNCTION, OP_LABEL, OP_SELECTION_MERGE, build_cfg, def_id,
    find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
const OP_TYPE_SAMPLER: u32 = Op::TypeSampler as u32;
const OP_TYPE_SAMPLED_IMAGE: u32 = Op::TypeSampledImage as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_RUNTIME_ARRAY: u32 = Op::TypeRuntimeArray as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_IMAGE: u32 = Op::Image as u32;
const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const SC_UNIFORM_CONSTANT: u32 = StorageClass::UniformConstant as u32;

#[derive(Default)]
struct DescMeta {
    desc_types: HashSet<u32>,
    uc_desc_vars: HashSet<u32>,
    decorated: HashSet<u32>,
    has_group_decorate: bool,
}

fn scan_desc_meta(w: &[u32], insts: &[Inst]) -> DescMeta {
    let mut m = DescMeta::default();
    let mut elem_of_array: HashMap<u32, u32> = HashMap::new();
    let mut ptr_uc_pointee: HashMap<u32, u32> = HashMap::new();
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_TYPE_SAMPLER | OP_TYPE_IMAGE | OP_TYPE_SAMPLED_IMAGE if !o.is_empty() => {
                m.desc_types.insert(o[0]);
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if o.len() >= 2 => {
                elem_of_array.insert(o[0], o[1]);
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_UNIFORM_CONSTANT => {
                ptr_uc_pointee.insert(o[0], o[2]);
            }
            OP_VARIABLE if o.len() >= 3 && o[2] == SC_UNIFORM_CONSTANT => {
                if let Some(&pointee) = ptr_uc_pointee.get(&o[0]) {
                    let elem = elem_of_array.get(&pointee).copied().unwrap_or(pointee);
                    if m.desc_types.contains(&elem) {
                        m.uc_desc_vars.insert(o[1]);
                    }
                }
            }
            op if is_id_annotation(op) && !o.is_empty() => _ = m.decorated.insert(o[0]),
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => m.has_group_decorate = true,
            _ => {}
        }
    }
    m
}

/// Unwraps `%i2 = OpImage %img_ty (OpSampledImage %si_ty %img %samp)` -> `%img`.
pub(super) fn fold_op_image_sampled(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_desc_meta(&w, &insts);
    if meta.has_group_decorate {
        return None;
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut saved = 0usize;
    for (fs, fe) in find_functions(&insts) {
        let mut sampled_src: HashMap<u32, u32> = HashMap::new();
        let mut img_ty_of: HashMap<u32, u32> = HashMap::new();
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for (idx, &i) in insts[fs + 1..fe].iter().enumerate() {
            let k = fs + 1 + idx;
            let o = ops_of(&w, i);
            if i.op == OP_SAMPLED_IMAGE && o.len() == 4 {
                sampled_src.insert(o[1], o[2]);
            } else if i.op == OP_IMAGE && o.len() == 3 {
                img_ty_of.insert(o[1], o[0]);
                if !meta.decorated.contains(&o[1])
                    && let Some(&orig_img) = sampled_src.get(&o[2])
                    && img_ty_of.get(&orig_img) == Some(&o[0])
                {
                    remap.insert(o[1], orig_img);
                    drop_inst.insert(k);
                    saved += 1;
                }
            } else if i.op == OP_LOAD && o.len() == 3 {
                img_ty_of.insert(o[1], o[0]);
            }
        }
        if !remap.is_empty() {
            for &i in &insts[fs..=fe] {
                if i.op == OP_LABEL {
                    continue;
                }
                let ops = &mut w[i.at + 1..i.at + i.len];
                let _ = rewrite_values(i.op, ops, |id| remap.get(&id).copied().unwrap_or(id));
            }
        }
    }
    if saved == 0 {
        return None;
    }
    let mut out = w[..5].to_vec();
    for (k, &i) in insts.iter().enumerate() {
        if !drop_inst.contains(&k) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some((to_bytes(&out), saved))
}

/// Non-speculative both-arms hoisting of identical `UniformConstant`
/// `OpAccessChain` / `OpLoad` / `OpImage` sequences from both arms of a 2-way
/// `OpSelectionMerge` diamond into its header block.
pub(super) fn hoist_both_arms(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_desc_meta(&w, &insts);
    if meta.has_group_decorate || meta.uc_desc_vars.is_empty() {
        return None;
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut insert_before: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut fn_remaps: Vec<(usize, usize, HashMap<u32, u32>)> = Vec::new();
    let mut total_hoisted = 0usize;

    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let n = cfg.blocks.len();
        let lbl_to_bi: HashMap<u32, usize> = cfg.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
        let mut preds = vec![Vec::new(); n];
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    preds[v].push(u);
                }
            }
        }
        let mut def_blk: HashMap<u32, usize> = HashMap::new();
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            for &i in &insts[bs..be] {
                if let Some(id) = def_id(&w, i) {
                    def_blk.insert(id, bi);
                }
            }
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if !cfg.reachable[a] || !cfg.reachable[b] {
                return false;
            }
            while b != a && b != cfg.idom[b] {
                b = cfg.idom[b];
            }
            b == a
        };
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut hoisted = 0usize;

        for h in 0..n {
            let (_, bs, be) = cfg.blocks[h];
            if !cfg.reachable[h]
                || be - bs < 2
                || insts[be - 2].op != OP_SELECTION_MERGE
                || insts[be - 1].op != OP_BRANCH_CONDITIONAL
            {
                continue;
            }
            let (m_lbl, bo) = (ops_of(&w, insts[be - 2])[0], ops_of(&w, insts[be - 1]));
            if bo[1] == bo[2] || bo[1] == m_lbl || bo[2] == m_lbl {
                continue;
            }
            let (Some(&t), Some(&f)) = (lbl_to_bi.get(&bo[1]), lbl_to_bi.get(&bo[2])) else { continue };
            if preds[t].len() != 1 || preds[f].len() != 1 {
                continue;
            }
            let hdr_pos = be - 2;
            let mut ac_t: HashMap<(u32, u32, u32), (usize, u32)> = HashMap::new();
            #[allow(clippy::needless_range_loop)] for k in cfg.blocks[t].1..cfg.blocks[t].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_ACCESS_CHAIN
                    && o.len() == 4
                    && meta.uc_desc_vars.contains(&o[2])
                    && !meta.decorated.contains(&o[1])
                    && def_blk.get(&o[3]).is_none_or(|&d| doms(d, h))
                {
                    ac_t.entry((o[0], o[2], o[3])).or_insert((k, o[1]));
                }
            }
            let mut hoisted_ac: HashMap<u32, u32> = HashMap::new();
            for k in cfg.blocks[f].1..cfg.blocks[f].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_ACCESS_CHAIN
                    && o.len() == 4
                    && let Some(&(tk, tid)) = ac_t.get(&(o[0], o[2], o[3]))
                    && !drop_inst.contains(&tk)
                    && !meta.decorated.contains(&o[1])
                {
                    insert_before.entry(hdr_pos).or_default().push(w[insts[tk].at..insts[tk].at + insts[tk].len].to_vec());
                    drop_inst.insert(tk);
                    drop_inst.insert(k);
                    remap.insert(o[1], tid);
                    hoisted_ac.insert(tid, tid);
                    hoisted_ac.insert(o[1], tid);
                    hoisted += 1;
                }
            }
            if hoisted_ac.is_empty() {
                continue;
            }
            let mut ld_t: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
            #[allow(clippy::needless_range_loop)] for k in cfg.blocks[t].1..cfg.blocks[t].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_LOAD
                    && o.len() == 3
                    && meta.desc_types.contains(&o[0])
                    && !meta.decorated.contains(&o[1])
                    && let Some(&canon_ac) = hoisted_ac.get(&o[2])
                {
                    ld_t.entry((o[0], canon_ac)).or_insert((k, o[1]));
                }
            }
            let mut hoisted_ld: HashMap<u32, u32> = HashMap::new();
            for k in cfg.blocks[f].1..cfg.blocks[f].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_LOAD
                    && o.len() == 3
                    && let Some(&canon_ac) = hoisted_ac.get(&o[2])
                    && let Some(&(tk, tid)) = ld_t.get(&(o[0], canon_ac))
                    && !drop_inst.contains(&tk)
                    && !meta.decorated.contains(&o[1])
                {
                    let mut enc = w[insts[tk].at..insts[tk].at + insts[tk].len].to_vec();
                    enc[3] = canon_ac;
                    insert_before.entry(hdr_pos).or_default().push(enc);
                    drop_inst.insert(tk);
                    drop_inst.insert(k);
                    remap.insert(o[1], tid);
                    hoisted_ld.insert(tid, tid);
                    hoisted_ld.insert(o[1], tid);
                    hoisted += 1;
                }
            }
            if hoisted_ld.is_empty() {
                continue;
            }
            let mut im_t: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
            #[allow(clippy::needless_range_loop)] for k in cfg.blocks[t].1..cfg.blocks[t].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_IMAGE
                    && o.len() == 3
                    && !meta.decorated.contains(&o[1])
                    && let Some(&canon_ld) = hoisted_ld.get(&o[2])
                {
                    im_t.entry((o[0], canon_ld)).or_insert((k, o[1]));
                }
            }
            for k in cfg.blocks[f].1..cfg.blocks[f].2 {
                let o = ops_of(&w, insts[k]);
                if insts[k].op == OP_IMAGE
                    && o.len() == 3
                    && let Some(&canon_ld) = hoisted_ld.get(&o[2])
                    && let Some(&(tk, tid)) = im_t.get(&(o[0], canon_ld))
                    && !drop_inst.contains(&tk)
                    && !meta.decorated.contains(&o[1])
                {
                    let mut enc = w[insts[tk].at..insts[tk].at + insts[tk].len].to_vec();
                    enc[3] = canon_ld;
                    insert_before.entry(hdr_pos).or_default().push(enc);
                    drop_inst.insert(tk);
                    drop_inst.insert(k);
                    remap.insert(o[1], tid);
                    hoisted += 1;
                }
            }
        }
        if hoisted > 0 {
            total_hoisted += hoisted;
            fn_remaps.push((fs, fe, remap));
        }
    }
    if total_hoisted == 0 {
        return None;
    }
    rewrite_and_emit(w, &insts, &drop_inst, &insert_before, &fn_remaps).map(|b| (b, total_hoisted))
}

/// Dominator-tree CSE for `UniformConstant` 1-index `OpAccessChain`, plain
/// descriptor `OpLoad`, and `OpImage` (catches repeats exposed by fusion).
pub(super) fn cse_dom_uc_and_image(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_desc_meta(&w, &insts);
    if meta.has_group_decorate || meta.uc_desc_vars.is_empty() {
        return None;
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut fn_remaps: Vec<(usize, usize, HashMap<u32, u32>)> = Vec::new();
    let mut saved = 0usize;

    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let (mut ac_map, mut ld_map, mut im_map) = (HashMap::new(), HashMap::new(), HashMap::new());
        let (mut uc_acs, mut uc_lds) = (HashSet::new(), HashSet::new());
        let (mut scoped, mut remap) = (HashMap::new(), HashMap::new());
        let (mut ua, mut ul, mut ui, mut ur) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut stack: Vec<(usize, bool, [usize; 4])> = vec![(0, false, [0; 4])];
        let mut fn_saved = 0usize;

        while let Some((bi, exit, [m0, m1, m2, m3])) = stack.pop() {
            if exit {
                while ua.len() > m0 {
                    ac_map.remove(&ua.pop().unwrap());
                }
                while ul.len() > m1 {
                    ld_map.remove(&ul.pop().unwrap());
                }
                while ui.len() > m2 {
                    im_map.remove(&ui.pop().unwrap());
                }
                while ur.len() > m3 {
                    scoped.remove(&ur.pop().unwrap());
                }
                continue;
            }
            let marks = [ua.len(), ul.len(), ui.len(), ur.len()];
            let (_, bs, be) = cfg.blocks[bi];
            #[allow(clippy::needless_range_loop)] for k in bs..be {
                let i = insts[k];
                let o = ops_of(&w, i);
                if i.op == OP_ACCESS_CHAIN && o.len() == 4 && meta.uc_desc_vars.contains(&o[2]) && !meta.decorated.contains(&o[1]) {
                    let ridx = scoped.get(&o[3]).copied().unwrap_or(o[3]);
                    let key = (o[0], o[2], ridx);
                    if let Some(&prev) = ac_map.get(&key) {
                        drop_inst.insert(k);
                        scoped.insert(o[1], prev);
                        ur.push(o[1]);
                        remap.insert(o[1], prev);
                        fn_saved += 1;
                    } else {
                        ac_map.insert(key, o[1]);
                        ua.push(key);
                        uc_acs.insert(o[1]);
                    }
                } else if i.op == OP_LOAD && o.len() == 3 && meta.desc_types.contains(&o[0]) && !meta.decorated.contains(&o[1]) {
                    let rptr = scoped.get(&o[2]).copied().unwrap_or(o[2]);
                    if uc_acs.contains(&rptr) {
                        let key = (o[0], rptr);
                        if let Some(&prev) = ld_map.get(&key) {
                            drop_inst.insert(k);
                            scoped.insert(o[1], prev);
                            ur.push(o[1]);
                            remap.insert(o[1], prev);
                            fn_saved += 1;
                        } else {
                            ld_map.insert(key, o[1]);
                            ul.push(key);
                            uc_lds.insert(o[1]);
                        }
                    }
                } else if i.op == OP_IMAGE && o.len() == 3 && !meta.decorated.contains(&o[1]) {
                    let rsrc = scoped.get(&o[2]).copied().unwrap_or(o[2]);
                    if uc_lds.contains(&rsrc) {
                        let key = (o[0], rsrc);
                        if let Some(&prev) = im_map.get(&key) {
                            drop_inst.insert(k);
                            scoped.insert(o[1], prev);
                            ur.push(o[1]);
                            remap.insert(o[1], prev);
                            fn_saved += 1;
                        } else {
                            im_map.insert(key, o[1]);
                            ui.push(key);
                        }
                    }
                }
            }
            stack.push((bi, true, marks));
            for &ch in cfg.children[bi].iter().rev() {
                stack.push((ch, false, [0; 4]));
            }
        }
        if fn_saved > 0 {
            saved += fn_saved;
            fn_remaps.push((fs, fe, remap));
        }
    }
    if saved == 0 {
        return None;
    }
    rewrite_and_emit(w, &insts, &drop_inst, &HashMap::new(), &fn_remaps).map(|b| (b, saved))
}

fn rewrite_and_emit(
    mut w: Vec<u32>,
    insts: &[Inst],
    drop_inst: &HashSet<usize>,
    insert_before: &HashMap<usize, Vec<Vec<u32>>>,
    fn_remaps: &[(usize, usize, HashMap<u32, u32>)],
) -> Option<Vec<u8>> {
    let resolve = |map: &HashMap<u32, u32>, mut id: u32| -> u32 {
        for _ in 0..32 {
            match map.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    };
    let mut dropped_ids: HashSet<u32> = HashSet::new();
    for &k in drop_inst {
        if let Some(id) = def_id(&w, insts[k]) {
            dropped_ids.insert(id);
        }
    }
    for (fs, fe, map) in fn_remaps {
        for &i in &insts[*fs..=*fe] {
            if i.op == OP_LABEL {
                continue;
            }
            let ops = &mut w[i.at + 1..i.at + i.len];
            let _ = rewrite_values(i.op, ops, |id| resolve(map, id));
        }
    }
    let mut out = w[..5].to_vec();
    for (k, &i) in insts.iter().enumerate() {
        if let Some(ins) = insert_before.get(&k) {
            for e in ins {
                out.extend_from_slice(e);
            }
        }
        if drop_inst.contains(&k) {
            continue;
        }
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id)) {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}
