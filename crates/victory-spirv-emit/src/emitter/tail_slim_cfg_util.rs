//! CFG construction, Cooper-Harvey-Kennedy dominator tree, and pure DCE
//! for [`super::tail_slim`].

use victory_spirv::det::HashMap;

use super::{
    FnBlock, ModIr, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT,
    OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_UTOPTR, OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE,
    OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMAGE,
    OP_IMAGE_FETCH, OP_IMAGE_GATHER, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE,
    OP_IMAGE_QUERY_SIZE_LOD, OP_IMUL, OP_IN_BOUNDS_ACCESS_CHAIN, OP_INOT_EQUAL, OP_ISUB, OP_LOAD,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_NOT, OP_PHI, OP_SAMPLED_IMAGE, OP_SCONVERT,
    OP_SELECT, OP_SGREATER_EQUAL, OP_SGREATER_THAN, OP_SHL, OP_SHR_A, OP_SHR_L, OP_SLESS_EQUAL,
    OP_SLESS_THAN, OP_UCONVERT, OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN,
    OP_UNDEF, def_id_of, inst_op, term_succs, visit_operand_ids,
};

pub(in super::super) struct Cfg {
    pub(in super::super) lbl_idx: HashMap<u32, usize>,
    pub(in super::super) succs: Vec<Vec<usize>>,
    pub(in super::super) preds: Vec<Vec<usize>>,
    pub(in super::super) rpo: Vec<usize>,
    pub(in super::super) rpo_pos: Vec<usize>,
    pub(in super::super) idom: Vec<usize>,
    pub(in super::super) dom_kids: Vec<Vec<usize>>,
}

pub(in super::super) const NO_DOM: usize = usize::MAX;

pub(in super::super) fn build_cfg(blocks: &[FnBlock]) -> Cfg {
    let n = blocks.len();
    let mut lbl_idx = HashMap::default();
    for (i, b) in blocks.iter().enumerate() {
        lbl_idx.insert(b.label, i);
    }
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        if let Some(term) = b.insts.last() {
            for s in term_succs(term) {
                if let Some(&j) = lbl_idx.get(&s)
                    && !succs[i].contains(&j)
                {
                    succs[i].push(j);
                    preds[j].push(i);
                }
            }
        }
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stk = vec![(0usize, 0usize)];
        visited[0] = true;
        while let Some((u, k)) = stk.last_mut() {
            if *k < succs[*u].len() {
                let v = succs[*u][*k];
                *k += 1;
                if !visited[v] {
                    visited[v] = true;
                    stk.push((v, 0));
                }
            } else {
                let u = *u;
                stk.pop();
                post.push(u);
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_pos = vec![NO_DOM; n];
    for (pos, &u) in rpo.iter().enumerate() {
        rpo_pos[u] = pos;
    }
    let mut idom = vec![NO_DOM; n];
    if n > 0 {
        idom[0] = 0;
        let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
            while a != b {
                while rpo_pos[a] > rpo_pos[b] {
                    a = idom[a];
                }
                while rpo_pos[b] > rpo_pos[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &u in rpo.iter().skip(1) {
                let mut new_id = NO_DOM;
                for &p in &preds[u] {
                    if rpo_pos[p] != NO_DOM && idom[p] != NO_DOM {
                        new_id = if new_id == NO_DOM {
                            p
                        } else {
                            intersect(new_id, p, &idom)
                        };
                    }
                }
                if new_id != NO_DOM && new_id != idom[u] {
                    idom[u] = new_id;
                    changed = true;
                }
            }
        }
    }
    let mut dom_kids = vec![Vec::new(); n];
    for &u in rpo.iter().skip(1) {
        if idom[u] != NO_DOM && idom[u] != u {
            dom_kids[idom[u]].push(u);
        }
    }
    Cfg { lbl_idx, succs, preds, rpo, rpo_pos, idom, dom_kids }
}

pub(in super::super) fn is_pure_deletable(inst: &[u32]) -> bool {
    let op = inst_op(inst);
    if op == OP_LOAD && inst.get(4).is_some_and(|&fl| (fl & 1) != 0) {
        return false;
    }
    if matches!(
        op,
        OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_IMAGE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_FETCH
            | OP_IMAGE_GATHER
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LEVELS
            | OP_UCONVERT
            | OP_SCONVERT
            | OP_CONVERT_UTOPTR
            | OP_BITCAST
            | OP_FNEGATE
            | OP_IADD
            | OP_FADD
            | OP_ISUB
            | OP_FSUB
            | OP_IMUL
            | OP_FMUL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
            | OP_SELECT
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_UGREATER_THAN
            | OP_SGREATER_THAN
            | OP_UGREATER_EQUAL
            | OP_SGREATER_EQUAL
            | OP_ULESS_THAN
            | OP_SLESS_THAN
            | OP_ULESS_EQUAL
            | OP_SLESS_EQUAL
            | OP_FORD_EQ
            | OP_FORD_NE
            | OP_FORD_LT
            | OP_FORD_LE
            | OP_FORD_GT
            | OP_FORD_GE
            | OP_SHR_L
            | OP_SHR_A
            | OP_SHL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BITFIELD_S_EXTRACT
            | OP_BITFIELD_U_EXTRACT
            | OP_PHI
            | OP_EXT_INST
            | OP_UNDEF
    ) {
        return true;
    }
    matches!(
        op,
        79 | 82 | 109 | 110 | 111 | 112 | 122 | 126 | 134 | 135 | 136 | 137 | 138 | 139 | 140 | 142
            | 143 | 144 | 145 | 146 | 148 | 181 | 183 | 185 | 187 | 189 | 191 | 201 | 204 | 205
            | 206 | 207 | 208
    )
}

/// Iterative O(N) pure dead-code elimination (only deletes side-effect-free
/// instructions with zero uses; `ModIr::finish` strips dangling annotations).
pub(in super::super) fn pure_dce(m: &mut ModIr) -> usize {
    let mut removed = 0usize;
    for f in &mut m.funcs {
        let mut uses: HashMap<u32, usize> = HashMap::default();
        loop {
            uses.clear();
            let mut tmp: Vec<u32> = Vec::with_capacity(16);
            for b in &f.blocks {
                for ins in &b.insts {
                    tmp.clear();
                    tmp.extend_from_slice(ins);
                    visit_operand_ids(&mut tmp, |id| {
                        *uses.entry(*id).or_default() += 1;
                    });
                }
            }
            let mut round = 0usize;
            for b in &mut f.blocks {
                b.insts.retain(|ins| {
                    if let Some(d) = def_id_of(ins)
                        && is_pure_deletable(ins)
                        && !uses.contains_key(&d)
                    {
                        round += 1;
                        return false;
                    }
                    true
                });
            }
            removed += round;
            if round == 0 {
                break;
            }
        }
    }
    removed
}
