//! Bit-propagation diamond cascade collapse and duplicate loop-exit fuel check
//! simplification for [`super::skinning_slim`].

use victory_spirv::det::HashMap;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, find_functions,
};
use super::ir::{
    FnBlocks, ModMeta, OP_BITWISE_AND, OP_BITWISE_OR, OP_IADD, OP_IEQUAL, OP_INOT_EQ,
    OP_LOGICAL_OR, OP_PHI, OP_UGT, enc, inst_def, inst_op, inst_ref_ids,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CascadeStats {
    pub(crate) stages_collapsed: usize,
    pub(crate) dup_caps_folded: usize,
}

impl CascadeStats {
    pub(crate) fn any(self) -> bool {
        self.stages_collapsed > 0 || self.dup_caps_folded > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.stages_collapsed += o.stages_collapsed;
        self.dup_caps_folded += o.dup_caps_folded;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CascadeStats)> {
    let (w, insts, meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = CascadeStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        let s1 = collapse_bit_cascades(&mut fb, &meta);
        let s2 = fold_dup_loop_caps(&mut fb, &meta);
        if s1 > 0 || s2 > 0 {
            fb.prune_unreachable();
        }
        stats.stages_collapsed += s1;
        stats.dup_caps_folded += s2;
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

struct StageMatch {
    head_idx: usize,
    merge_idx: usize,
    src_val: u32,
    src_mask: u32,
    dst_phi: u32,
    dst_mask: u32,
    inverted: bool,
}

fn single_bit(v: u32) -> bool {
    v != 0 && v.is_power_of_two()
}

fn match_bit_arm(body: &[Vec<u32>], src_val: u32, meta: &ModMeta) -> Option<(u32, u32, bool)> {
    if body.len() != 2 || inst_op(&body[1]) != OP_BRANCH || body[0].len() != 5 {
        return None;
    }
    let op = inst_op(&body[0]);
    let def = body[0][2];
    let (a, b) = (body[0][3], body[0][4]);
    let cval = if a == src_val {
        meta.const_u32.get(&b).copied()?
    } else if b == src_val {
        meta.const_u32.get(&a).copied()?
    } else {
        return None;
    };
    if op == OP_BITWISE_OR && single_bit(cval) {
        Some((def, cval, true))
    } else if op == OP_BITWISE_AND && single_bit(!cval) {
        Some((def, !cval, false))
    } else {
        None
    }
}

fn match_stage(
    fb: &FnBlocks,
    head_idx: usize,
    l2i: &HashMap<u32, usize>,
    pred_count: &[usize],
    meta: &ModMeta,
    uses: &HashMap<u32, usize>,
) -> Option<StageMatch> {
    let (_, hbody) = &fb.blocks[head_idx];
    let len = hbody.len();
    if len < 4 {
        return None;
    }
    let (and, cmp, merge, term) =
        (&hbody[len - 4], &hbody[len - 3], &hbody[len - 2], &hbody[len - 1]);
    if inst_op(term) != OP_BRANCH_CONDITIONAL
        || inst_op(merge) != OP_SELECTION_MERGE
        || inst_op(cmp) != OP_IEQUAL
        || inst_op(and) != OP_BITWISE_AND
        || term.len() != 4
        || cmp.len() != 5
        || and.len() != 5
        || cmp[2] != term[1]
    {
        return None;
    }
    let and_res = and[2];
    let c_zero = if cmp[3] == and_res {
        cmp[4]
    } else if cmp[4] == and_res {
        cmp[3]
    } else {
        return None;
    };
    if meta.const_u32.get(&c_zero) != Some(&0) {
        return None;
    }
    let (src_val, src_mask) = if let Some(&m) = meta.const_u32.get(&and[4]) {
        (and[3], m)
    } else if let Some(&m) = meta.const_u32.get(&and[3]) {
        (and[4], m)
    } else {
        return None;
    };
    if !single_bit(src_mask) {
        return None;
    }
    let merge_lbl = merge[1];
    let (merge_idx, zero_arm, one_arm) =
        (*l2i.get(&merge_lbl)?, *l2i.get(&term[2])?, *l2i.get(&term[3])?);
    if zero_arm == one_arm || zero_arm == merge_idx || one_arm == merge_idx {
        return None;
    }
    if pred_count[zero_arm] != 1 || pred_count[one_arm] != 1 || pred_count[merge_idx] != 2 {
        return None;
    }
    let (z_def, z_mask, z_sets) = match_bit_arm(&fb.blocks[zero_arm].1, src_val, meta)?;
    let (o_def, o_mask, o_sets) = match_bit_arm(&fb.blocks[one_arm].1, src_val, meta)?;
    if z_mask != o_mask || z_sets == o_sets {
        return None;
    }
    if fb.blocks[zero_arm].1[1][1] != merge_lbl || fb.blocks[one_arm].1[1][1] != merge_lbl {
        return None;
    }
    let mbody = &fb.blocks[merge_idx].1;
    let phi = mbody.first()?;
    if inst_op(phi) != OP_PHI || phi.len() != 7 || mbody.get(1).is_some_and(|i| inst_op(i) == OP_PHI)
    {
        return None;
    }
    let (z_lbl, o_lbl) = (term[2], term[3]);
    let ok = (phi[3] == z_def && phi[4] == z_lbl && phi[5] == o_def && phi[6] == o_lbl)
        || (phi[3] == o_def && phi[4] == o_lbl && phi[5] == z_def && phi[6] == z_lbl);
    if !ok {
        return None;
    }
    // Note: `dst_phi` may only be read by `and_next` (or inside `and_next`'s stage) and
    // must NOT escape outside the bit test.
    if uses.get(&phi[2]).copied().unwrap_or(0) == 0 {
        return None;
    }
    Some(StageMatch {
        head_idx,
        merge_idx,
        src_val,
        src_mask,
        dst_phi: phi[2],
        dst_mask: z_mask,
        inverted: z_sets, // bit==0 sets dst -> inverted
    })
}

fn collapse_bit_cascades(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    collapse_bit_chains_bottom_up(fb, meta)
}

fn hbody_mask(body: &[Vec<u32>], src_val: u32, meta: &ModMeta) -> Option<u32> {
    let and = &body[body.len() - 4];
    if and[3] == src_val {
        Some(and[4])
    } else if and[4] == src_val {
        Some(and[3])
    } else {
        let _ = meta;
        None
    }
}

/// Bottom-up collapse for chained bit-propagation diamonds:
/// ```text
///   if (x & (1 << k)) == 0 { p1 = x & ~(1 << m) } else { p1 = x | (1 << m) }
///   if (p1 & (1 << m)) == 0 { p2 = p1 & ~(1 << j) } else { p2 = p1 | (1 << j) }
///   ...
///   if (pn & 1) == 0 { res = -1 } else { res = idx }
/// ```
/// Collapses directly from the final test backwards in O(N).
fn collapse_bit_chains_bottom_up(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    let mut total = 0usize;
    loop {
        let n = fb.blocks.len();
        let l2i: HashMap<u32, usize> =
            fb.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        let mut pred_count = vec![0usize; n];
        for (_, body) in &fb.blocks {
            if let Some(term) = body.last() {
                for s in super::ir::term_succs(term) {
                    if let Some(&si) = l2i.get(&s) {
                        pred_count[si] += 1;
                    }
                }
            }
        }
        let mut uses: HashMap<u32, usize> = HashMap::default();
        for (_, body) in &fb.blocks {
            for inst in body {
                inst_ref_ids(inst, |id| *uses.entry(id).or_insert(0) += 1);
            }
        }
        // Build map `phi_id -> StageMatch` for every stage.
        let mut stages: HashMap<u32, StageMatch> = HashMap::default();
        for bi in 0..n {
            if let Some(st) = match_stage(fb, bi, &l2i, &pred_count, meta, &uses) {
                stages.insert(st.dst_phi, st);
            }
        }
        if stages.is_empty() {
            break;
        }
        // Find a final stage whose `dst_phi` is ONLY used by a single `(dst_phi & dst_mask) == 0` test.
        let mut fired = false;
        for (mi, (_, mbody)) in fb.blocks.iter().enumerate() {
            let mlen = mbody.len();
            if mlen < 4 {
                continue;
            }
            let (mand, mcmp) = (&mbody[mlen - 4], &mbody[mlen - 3]);
            if inst_op(mand) != OP_BITWISE_AND
                || (inst_op(mcmp) != OP_IEQUAL && inst_op(mcmp) != OP_INOT_EQ)
                || mand.len() != 5
                || mcmp.len() != 5
            {
                continue;
            }
            let (phi_id, mask) = if let Some(&m) = meta.const_u32.get(&mand[4]) {
                (mand[3], m)
            } else if let Some(&m) = meta.const_u32.get(&mand[3]) {
                (mand[4], m)
            } else {
                continue;
            };
            let Some(last_st) = stages.get(&phi_id) else { continue };
            if last_st.dst_mask != mask || last_st.merge_idx != mi {
                continue;
            }
            if uses.get(&phi_id).copied().unwrap_or(0) != 1 {
                continue;
            }
            // Walk back up the chain as long as each intermediate phi is only used by
            // the test + 2 arms of the immediately following stage.
            let mut root_val = last_st.src_val;
            let mut root_mask = last_st.src_mask;
            let mut root_head = last_st.head_idx;
            let mut inv = last_st.inverted;
            let mut chain_len = 1usize;
            while let Some(prev) = stages.get(&root_val) {
                if uses.get(&root_val).copied().unwrap_or(0) != 3 {
                    break;
                }
                if prev.dst_mask != root_mask {
                    break;
                }
                root_val = prev.src_val;
                root_mask = prev.src_mask;
                root_head = prev.head_idx;
                inv ^= prev.inverted;
                chain_len += 1;
            }
            if chain_len == 0 {
                continue;
            }
            let and_res = mand[2];
            let czero = if mcmp[3] == and_res {
                mcmp[4]
            } else if mcmp[4] == and_res {
                mcmp[3]
            } else {
                continue;
            };
            let Some(mask_id) = hbody_mask(&fb.blocks[root_head].1, root_val, meta) else {
                continue;
            };
            let new_cmp_op = if inv {
                if inst_op(mcmp) == OP_IEQUAL { OP_INOT_EQ } else { OP_IEQUAL }
            } else {
                inst_op(mcmp)
            };
            let new_and = enc(OP_BITWISE_AND, &[mand[1], and_res, root_val, mask_id]);
            let new_cmp = enc(new_cmp_op, &[mcmp[1], mcmp[2], and_res, czero]);
            let merge_lbl = fb.blocks[mi].0;
            let root_lbl = fb.blocks[root_head].0;

            let hlen = fb.blocks[root_head].1.len();
            fb.blocks[root_head].1.truncate(hlen - 4);
            let mut m_rest = fb.blocks[mi].1.split_off(1);
            let rlen = m_rest.len();
            let tail_terms = m_rest.split_off(rlen - 4);
            fb.blocks[root_head].1.extend(m_rest);
            fb.blocks[root_head].1.push(new_and);
            fb.blocks[root_head].1.push(new_cmp);
            fb.blocks[root_head].1.push(tail_terms[2].clone());
            fb.blocks[root_head].1.push(tail_terms[3].clone());

            let lbl_fix = HashMap::from_iter([(merge_lbl, root_lbl)]);
            for (_, body) in &mut fb.blocks {
                for inst in body {
                    if inst_op(inst) == OP_PHI {
                        super::ir::remap_labels(inst, &lbl_fix);
                    }
                }
            }
            fb.blocks[mi].1.clear();
            fb.blocks[mi].1.push(enc(super::ir::OP_UNREACHABLE, &[]));
            total += chain_len;
            fired = true;
            break;
        }
        if !fired {
            break;
        }
    }
    total
}

fn fold_dup_loop_caps(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    let mut folded = 0usize;
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                defs.insert(d, inst.clone());
            }
        }
    }
    let mut replace: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) != OP_LOGICAL_OR || inst.len() != 5 {
                continue;
            }
            let (a, b) = (inst[3], inst[4]);
            let (Some(ca), Some(cb)) = (defs.get(&a), defs.get(&b)) else { continue };
            if inst_op(ca) != OP_UGT || inst_op(cb) != OP_UGT || ca.len() != 5 || cb.len() != 5 {
                continue;
            }
            let (Some(&la), Some(&lb)) =
                (meta.const_u32.get(&ca[4]), meta.const_u32.get(&cb[4]))
            else {
                continue;
            };
            let (Some(ia), Some(ib)) = (defs.get(&ca[3]), defs.get(&cb[3])) else { continue };
            if inst_op(ia) != OP_IADD
                || inst_op(ib) != OP_IADD
                || ia.len() != 5
                || ib.len() != 5
                || meta.const_u32.get(&ia[4]) != Some(&1)
                || meta.const_u32.get(&ib[4]) != Some(&1)
            {
                continue;
            }
            let (Some(pa), Some(pb)) = (defs.get(&ia[3]), defs.get(&ib[3])) else { continue };
            if inst_op(pa) != OP_PHI || inst_op(pb) != OP_PHI || pa.len() != 7 || pb.len() != 7 {
                continue;
            }
            let match_phi = |p: &[u32], inc_id: u32| -> bool {
                (meta.const_u32.get(&p[3]) == Some(&0) && p[5] == inc_id)
                    || (meta.const_u32.get(&p[5]) == Some(&0) && p[3] == inc_id)
            };
            if !match_phi(pa, ia[2]) || !match_phi(pb, ib[2]) {
                continue;
            }
            let same_edges = (pa[4] == pb[4] && pa[6] == pb[6])
                || (pa[4] == pb[6] && pa[6] == pb[4]);
            if !same_edges {
                continue;
            }
            if la <= lb {
                replace.insert(inst[2], a);
                folded += 1;
            } else {
                replace.insert(inst[2], b);
                folded += 1;
            }
        }
    }
    if !replace.is_empty() {
        for (_, body) in &mut fb.blocks {
            for inst in body {
                super::ir::remap_inst(inst, &replace);
            }
        }
    }
    folded
}
