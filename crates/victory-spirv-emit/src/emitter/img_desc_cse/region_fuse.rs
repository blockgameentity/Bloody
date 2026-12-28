//! Structured SESE same-condition selection fusion for `img_desc_cse`.
//!
//! Unlike `branch_fuse` (which only accepts single-block arms and rejects
//! `OpImageSampleImplicitLod`), this pass fuses two consecutive selections on
//! the same SSA condition `c` even when an arm contains nested
//! `OpSelectionMerge` diamonds (such as `dref_shared`'s shadow-tap clusters in
//! `b2c93c42` and `0c9f3d9e`) and allows `OpImageSampleImplicitLod` when no
//! kill/demote/terminate/barrier/subgroup op is present (preserving exact quad
//! active-lane masks).

use std::collections::{HashMap, HashSet};

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION_END, OP_LABEL, OP_SELECTION_MERGE,
    OP_SWITCH, def_id, find_functions, is_id_annotation, ops_of, rewrite_values, scan_meta,
    to_bytes, to_words,
};
use super::region_fuse_flow::{
    Effect, FnState, OP_ACCESS_CHAIN, OP_CONVERT_U_TO_PTR, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PHI,
    OP_SAMPLED_IMAGE, OP_TYPE_POINTER, OP_VARIABLE, Selection, commute,
};

const MAX_BETWEEN: usize = 160;

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let (mut classes, mut pointers) = (HashMap::new(), HashMap::new());
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_POINTER if o.len() >= 2 => _ = classes.insert(o[0], o[1]),
            OP_VARIABLE if o.len() >= 2 => _ = pointers.insert(o[1], (o[0], None)),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if o.len() >= 3 => {
                _ = pointers.insert(o[1], (o[0], Some(o[2])));
            }
            OP_CONVERT_U_TO_PTR if o.len() >= 2 => _ = pointers.insert(o[1], (o[0], None)),
            _ => {}
        }
    }
    let mut out = w[..5].to_vec();
    let (mut from, mut fused) = (5, 0usize);
    let mut lost = HashSet::new();
    for (start, end) in find_functions(&insts) {
        let mut f = FnState::read(&mut w, &insts[start..end], meta.glsl_id, &classes, &pointers);
        let n = f.fuse_all();
        if n == 0 || f.failed {
            continue;
        }
        fused += n;
        let first = insts[start..end].iter().find(|i| i.op == OP_LABEL)?.at;
        out.extend_from_slice(&f.w[from..first]);
        lost.extend(f.write(&mut out)?);
        from = insts[end].at;
        debug_assert_eq!(insts[end].op, OP_FUNCTION_END);
    }
    if fused == 0 {
        return None;
    }
    out.extend_from_slice(&w[from..]);
    let (fw, finsts) = to_words(&to_bytes(&out))?;
    let mut cleaned = fw[..5].to_vec();
    for i in finsts {
        if !(is_id_annotation(i.op) && lost.contains(&ops_of(&fw, i)[0])) {
            cleaned.extend_from_slice(&fw[i.at..i.at + i.len]);
        }
    }
    Some((to_bytes(&cleaned), fused))
}

impl FnState<'_> {
    fn fuse_all(&mut self) -> usize {
        let mut fused = 0usize;
        loop {
            let mut round = 0usize;
            for h in 0..self.blocks.len() {
                while !self.blocks[h].dead && self.fuse_one(h).is_some() {
                    round += 1;
                }
            }
            if round == 0 {
                break;
            }
            fused += round;
            self.merge_trivials();
        }
        fused
    }

    fn fuse_one(&mut self, h: usize) -> Option<()> {
        let one = self.selection(h)?;
        let m = one.merge;
        let two = self.selection(m)?;
        if one.cond != two.cond || [h, m].contains(&two.merge) {
            return None;
        }
        let r = two.merge;
        let phis = self.blocks[m].insts.iter().take_while(|i| i.op == OP_PHI).count();
        if self.blocks[m].insts.len() < phis + 2 {
            return None;
        }
        let body = self.blocks[m].insts[phis..self.blocks[m].insts.len() - 2].to_vec();
        let mut arrived = [HashMap::new(), HashMap::new()];
        for &i in &self.blocks[m].insts[..phis] {
            for (side, map) in arrived.iter_mut().enumerate() {
                let p_lbl = self.blocks[one.arms[side].exit].label;
                let v = self.incoming(i, p_lbl)?;
                map.insert(self.ops(i)[1], v);
            }
        }
        let defs: HashMap<u32, usize> =
            body.iter().enumerate().filter_map(|(k, &i)| Some((def_id(self.w, i)?, k))).collect();
        let mut wanted = Vec::new();
        for side in 0..2 {
            for &b in &two.arms[side].blocks {
                for &i in &self.blocks[b].insts {
                    if matches!(i.op, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_SWITCH) {
                        if i.op == OP_BRANCH_CONDITIONAL || i.op == OP_SWITCH {
                            wanted.push(self.ops(i)[0]);
                        }
                        continue;
                    }
                    if !visit_value_uses(i.op as u16, self.ops(i), |id| wanted.push(id)) {
                        return None;
                    }
                }
            }
        }
        let tail_phis: Vec<Inst> = self.blocks[r].insts.iter().take_while(|i| i.op == OP_PHI).copied().collect();
        for &i in &tail_phis {
            for side in 0..2 {
                let p_lbl = self.blocks[two.arms[side].exit].label;
                wanted.push(self.incoming(i, p_lbl)?);
            }
        }
        let mut moves = vec![false; body.len()];
        while let Some(id) = wanted.pop() {
            let Some(&k) = defs.get(&self.resolve(id)) else { continue };
            if std::mem::replace(&mut moves[k], true) {
                continue;
            }
            let mut early = false;
            let known = visit_value_uses(body[k].op as u16, self.ops(body[k]), |u| {
                early |= arrived[0].contains_key(&u);
                wanted.push(u);
            });
            if !known || early || matches!(body[k].op, OP_SAMPLED_IMAGE | 88..=97) {
                return None;
            }
        }
        let stays = moves.iter().filter(|m| !**m).count();
        if stays > MAX_BETWEEN || !self.in_any_order(&one, &two, &body, &moves) {
            return None;
        }
        for side in 0..2 {
            for &b in &two.arms[side].blocks {
                for &i in &self.blocks[b].insts {
                    if matches!(i.op, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_SWITCH) {
                        continue;
                    }
                    let mut tmp = self.ops(i).to_vec();
                    let ok = rewrite_values(i.op, &mut tmp, |id| arrived[side].get(&id).copied().unwrap_or(id));
                    if !ok && tmp.iter().any(|id| arrived[side].contains_key(id)) {
                        return None;
                    }
                }
            }
        }

        // Commit the fusion.
        let end_h = self.blocks[h].insts.len() - 2;
        let br_h = self.blocks[h].insts.split_off(end_h);
        for (&i, &mv) in body.iter().zip(&moves) {
            if mv {
                self.blocks[h].insts.push(i);
            }
        }
        self.blocks[h].insts.extend(br_h);

        let (m_label, r_label) = (self.blocks[m].label, self.blocks[r].label);
        let (mut old_exit_lbls, mut new_exits, mut two_exit_lbls) = ([0; 2], [0; 2], [0; 2]);
        for side in 0..2 {
            old_exit_lbls[side] = self.blocks[one.arms[side].exit].label;
            two_exit_lbls[side] = self.blocks[two.arms[side].exit].label;
            for &b in &two.arms[side].blocks {
                for &i in &self.blocks[b].insts {
                    if matches!(i.op, OP_BRANCH | OP_SELECTION_MERGE) {
                        continue;
                    }
                    let ops = &mut self.w[i.at + 1..i.at + i.len];
                    if i.op == OP_BRANCH_CONDITIONAL || i.op == OP_SWITCH {
                        if let Some(&v) = arrived[side].get(&ops[0]) {
                            ops[0] = v;
                        }
                    } else if !rewrite_values(i.op, ops, |id| arrived[side].get(&id).copied().unwrap_or(id)) {
                        self.failed = true;
                    }
                }
            }
            match (one.arms[side].entry, two.arms[side].entry) {
                (Some(_), Some(b2)) => {
                    let e1 = one.arms[side].exit;
                    let e2 = two.arms[side].exit;
                    let b2_lbl = self.blocks[b2].label;
                    let e1_last = *self.blocks[e1].insts.last().unwrap();
                    self.w[e1_last.at + 1] = b2_lbl;
                    self.preds.insert(b2_lbl, vec![e1]);
                    let e2_last = *self.blocks[e2].insts.last().unwrap();
                    self.w[e2_last.at + 1] = m_label;
                    new_exits[side] = e2;
                }
                (None, Some(b2)) => {
                    let b2_lbl = self.blocks[b2].label;
                    let e2 = two.arms[side].exit;
                    self.retarget(h, m_label, b2_lbl);
                    self.preds.insert(b2_lbl, vec![h]);
                    let e2_last = *self.blocks[e2].insts.last().unwrap();
                    self.w[e2_last.at + 1] = m_label;
                    new_exits[side] = e2;
                }
                (Some(_), None) => new_exits[side] = one.arms[side].exit,
                (None, None) => new_exits[side] = h,
            }
        }
        let new_lbls = [self.blocks[new_exits[0]].label, self.blocks[new_exits[1]].label];
        for k in 0..phis {
            let i = self.blocks[m].insts[k];
            for p in (i.at + 4..i.at + i.len).step_by(2) {
                let lbl = self.w[p];
                if lbl == old_exit_lbls[0] {
                    self.w[p] = new_lbls[0];
                } else if lbl == old_exit_lbls[1] {
                    self.w[p] = new_lbls[1];
                }
            }
        }
        for &i in &tail_phis {
            for p in (i.at + 3..i.at + i.len).step_by(2) {
                let side = usize::from(self.w[p + 1] == two_exit_lbls[1]);
                if let Some(&v) = arrived[side].get(&self.w[p]) {
                    self.w[p] = v;
                }
                self.w[p + 1] = new_lbls[side];
            }
        }
        let kept_phis = self.blocks[m].insts[..phis].to_vec();
        let rest = std::mem::take(&mut self.blocks[r].insts);
        self.blocks[r].dead = true;
        let stay = body.iter().zip(&moves).filter(|(_, mv)| !**mv).map(|(&i, _)| i);
        self.blocks[m].insts = kept_phis
            .into_iter()
            .chain(tail_phis)
            .chain(stay)
            .chain(rest.into_iter().skip_while(|i| i.op == OP_PHI))
            .collect();
        self.preds.insert(m_label, new_exits.to_vec());
        for t in self.term_targets(m) {
            if let Some(ps) = self.preds.get_mut(&t) {
                for p in ps {
                    if *p == r {
                        *p = m;
                    }
                }
            }
            if let Some(&succ) = self.at.get(&t) {
                let sphis: Vec<Inst> = self.blocks[succ].insts.iter().take_while(|i| i.op == OP_PHI).copied().collect();
                for phi in sphis {
                    for p in (phi.at + 4..phi.at + phi.len).step_by(2) {
                        if self.w[p] == r_label {
                            self.w[p] = m_label;
                        }
                    }
                }
            }
        }
        Some(())
    }

    fn in_any_order(&self, one: &Selection, two: &Selection, body: &[Inst], moves: &[bool]) -> bool {
        let region_effects = |sel: &Selection| -> Vec<Effect> {
            let mut effs = Vec::new();
            for side in 0..2 {
                for &b in &sel.arms[side].blocks {
                    for &i in &self.blocks[b].insts {
                        effs.push(self.effect(i));
                    }
                }
            }
            effs
        };
        let (first, second) = (region_effects(one), region_effects(two));
        if first.contains(&Effect::Fixed) || second.contains(&Effect::Fixed) {
            return false;
        }
        let mut stayed = Vec::new();
        for (&i, &mv) in body.iter().zip(moves) {
            let e = self.effect(i);
            if mv && (e == Effect::Fixed || !first.iter().chain(&stayed).all(|&s| commute(e, s))) {
                return false;
            }
            if !mv {
                stayed.push(e);
            }
        }
        second.iter().all(|&e| stayed.iter().all(|&s| commute(e, s)))
    }

    fn incoming(&self, phi: Inst, parent: u32) -> Option<u32> {
        self.ops(phi)[2..].chunks_exact(2).find(|p| p[1] == parent).map(|p| p[0])
    }

    fn retarget(&mut self, block: usize, from: u32, to: u32) {
        let i = *self.blocks[block].insts.last().expect("block terminator");
        for t in &mut self.w[i.at + 2..i.at + 4] {
            if *t == from {
                *t = to;
            }
        }
    }
}
