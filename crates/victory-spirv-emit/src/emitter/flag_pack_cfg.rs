//! Packing, bitset CFG dirty-word analysis, mask-compare detection, and SSA alias rewriting
//! for [`super::flag_pack`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{Inst as WInst, OP_NAME, ops_of, rewrite_values};

pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416;
pub(super) const SC_FUNCTION: u32 = 7;

#[cfg(test)]
#[derive(Clone)]
pub(in crate::emitter) struct Inst {
    pub(in crate::emitter) op: u32,
    pub(in crate::emitter) ops: Vec<u32>,
}

#[cfg(test)]
pub(in crate::emitter) fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 { return None; }
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    if words[0] != victory_spirv::MAGIC { return None; }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() { return None; }
        insts.push(Inst { op, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

#[cfg(test)]
pub(in crate::emitter) fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        push_words(&mut words, inst.op, &inst.ops);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[inline]
pub(super) fn push_words(out: &mut Vec<u32>, op: u32, ops: &[u32]) {
    out.push((((ops.len() + 1) as u32) << 16) | op);
    out.extend_from_slice(ops);
}

pub(super) struct Ctx {
    pub(super) init_bound: usize,
    pub(super) bound: u32,
    pub(super) bool_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) ptr_fn_i32: u32,
    pub(super) ptr_fn_u32: u32,
    pub(super) need_ptr_fn_u32: bool,
    pub(super) u32_consts: HashMap<u32, u32>,
    pub(super) new_consts: Vec<u32>,
    pub(super) i32_const_val: Vec<i32>,
    pub(super) i32_has_val: Vec<bool>,
    pub(super) i32_const_id: HashMap<u32, u32>,
}

impl Ctx {
    #[inline]
    pub(super) fn i32_val(&self, id: u32) -> Option<i32> {
        let u = id as usize;
        (u < self.init_bound && self.i32_has_val[u]).then(|| self.i32_const_val[u])
    }

    #[inline]
    pub(super) fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    #[inline]
    pub(super) fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) { return id; }
        let id = self.next_id();
        push_words(&mut self.new_consts, OP_CONSTANT, &[self.u32_ty, id, val]);
        self.u32_consts.insert(val, id);
        id
    }

    #[inline]
    pub(super) fn emit_to(&mut self, out: &mut Vec<u32>, op: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.next_id();
        out.push((((args.len() + 3) as u32) << 16) | op);
        out.push(ty);
        out.push(id);
        out.extend_from_slice(args);
        id
    }
}

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) flag_idx: u32,
    pub(super) bin_idx: u32,
    pub(super) word_var: u32,
    pub(super) offset: u32,
    pub(super) width: u32,
}

#[inline]
pub(super) fn is_barrier_or_call(op: u32) -> bool {
    matches!(op, OP_FUNCTION_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER)
}

#[inline]
pub(super) fn is_terminator_or_merge(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_LOOP_MERGE | OP_SELECTION_MERGE
            | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_KILL | OP_TERMINATE_INVOCATION
    )
}

#[allow(clippy::type_complexity)]
pub(super) fn assign_ffd(eligible: &[(u32, u32)]) -> (Vec<u32>, Vec<(u32, usize, u32, u32)>) {
    let mut sorted = eligible.to_vec();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut bins: Vec<u32> = Vec::new();
    let mut assign = Vec::with_capacity(sorted.len());
    for (var, width) in sorted {
        if let Some((bi, used)) = bins.iter_mut().enumerate().find(|(_, u)| **u + width <= 32) {
            assign.push((var, bi, *used, width));
            *used += width;
        } else {
            let bi = bins.len();
            bins.push(width);
            assign.push((var, bi, 0, width));
        }
    }
    (bins, assign)
}

#[allow(clippy::type_complexity)]
pub(super) fn assign_affinity(
    eligible: &[(u32, u32)],
    var_to_ei: &[u32],
    affinity: &HashMap<(u32, u32), u32>,
) -> (Vec<u32>, Vec<(u32, usize, u32, u32)>) {
    let n = eligible.len();
    let mut total_w = vec![0u32; n];
    let mut adj = vec![Vec::<(usize, u32)>::new(); n];
    for (&(a, b), &w) in affinity {
        let (ai, bi) = (var_to_ei[a as usize] as usize, var_to_ei[b as usize] as usize);
        total_w[ai] += w;
        total_w[bi] += w;
        adj[ai].push((bi, w));
        adj[bi].push((ai, w));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        total_w[b].cmp(&total_w[a])
            .then_with(|| eligible[b].1.cmp(&eligible[a].1))
            .then_with(|| eligible[a].0.cmp(&eligible[b].0))
    });
    let mut bins: Vec<u32> = Vec::new();
    let mut placed = vec![usize::MAX; n];
    let mut scores = vec![0u32; n];
    let mut touched = Vec::with_capacity(16);
    let mut assign = Vec::with_capacity(n);
    for ei in order {
        let (var, width) = eligible[ei];
        let mut best: Option<(u32, usize)> = None;
        touched.clear();
        for &(peer, w) in &adj[ei] {
            let bi = placed[peer];
            if bi != usize::MAX && bins[bi] + width <= 32 {
                if scores[bi] == 0 { touched.push(bi); }
                scores[bi] += w;
            }
        }
        for &bi in &touched {
            let score = scores[bi];
            scores[bi] = 0;
            if best.is_none_or(|(bs, bbi)| score > bs || (score == bs && bi < bbi)) {
                best = Some((score, bi));
            }
        }
        let bi = best.map(|(_, bi)| bi)
            .or_else(|| bins.iter().position(|&u| u + width <= 32))
            .unwrap_or_else(|| { bins.push(0); bins.len() - 1 });
        let off = bins[bi];
        bins[bi] += width;
        placed[ei] = bi;
        assign.push((var, bi, off, width));
    }
    (bins, assign)
}

pub(super) struct PackScratch {
    pub(super) is_cand: Vec<bool>,
    pub(super) max_val: Vec<u32>,
    pub(super) store_cnt: Vec<u32>,
    pub(super) var_width: Vec<u32>,
    pub(super) var_to_ei: Vec<u32>,
    pub(super) slots: Vec<Option<Slot>>,
    pub(super) mask_cmp_state: Vec<Option<(u32, u32, u32)>>,
    pub(super) copy_alias: Vec<u32>,
    pub(super) mc_state: Vec<u8>,
    pub(super) mc_width: Vec<u32>,
    pub(super) mc_out: Vec<bool>,
    pub(super) blk_of_lbl: Vec<u32>,
    pub(super) preds: Vec<u32>,
    pub(super) loop_headers: Vec<bool>,
}

impl PackScratch {
    pub(super) fn new(bound: usize) -> Self {
        Self {
            is_cand: vec![false; bound], max_val: vec![0; bound], store_cnt: vec![0; bound],
            var_width: vec![0; bound], var_to_ei: vec![u32::MAX; bound], slots: vec![None; bound],
            mask_cmp_state: vec![None; bound], copy_alias: vec![0; bound],
            mc_state: vec![0; bound], mc_width: vec![0; bound], mc_out: vec![false; bound],
            blk_of_lbl: vec![u32::MAX; bound], preds: vec![0; bound], loop_headers: vec![false; bound],
        }
    }
}

pub(super) fn find_mask_cmp_loads(
    w: &[u32],
    body: &[WInst],
    entry_label: usize,
    ctx: &Ctx,
    sc: &mut PackScratch,
    touched: &mut Vec<u32>,
) {
    for &id in touched.iter() {
        let u = id as usize;
        sc.mc_state[u] = 0; sc.mc_width[u] = 0; sc.mc_out[u] = false;
    }
    touched.clear();
    if ctx.bool_ty == 0 { return; }
    for &i in &body[entry_label + 1..] {
        let o = ops_of(w, i);
        if i.op == OP_LOAD && o.len() == 3 && o[0] == ctx.i32_ty
            && (o[2] as usize) < ctx.init_bound && sc.var_width[o[2] as usize] != 0
            && (o[1] as usize) < ctx.init_bound
        {
            if sc.mc_state[o[1] as usize] == 0 { touched.push(o[1]); }
            sc.mc_state[o[1] as usize] = 1;
            sc.mc_width[o[1] as usize] = sc.var_width[o[2] as usize];
        }
    }
    if touched.is_empty() { return; }
    for &i in &body[entry_label + 1..] {
        let o = ops_of(w, i);
        if matches!(i.op, OP_IEQUAL | OP_INOT_EQUAL) && o.len() == 4 && o[0] == ctx.bool_ty {
            let (a, b) = (o[2] as usize, o[3] as usize);
            if a == b {
                if a < ctx.init_bound && sc.mc_state[a] != 0 { sc.mc_state[a] = 3; }
                continue;
            }
            if a < ctx.init_bound && (sc.mc_state[a] == 1 || sc.mc_state[a] == 2) {
                let limit = 1u32 << sc.mc_width[a];
                match ctx.i32_val(o[3]) {
                    Some(c) if c >= 0 && (c as u32) < limit => sc.mc_state[a] = 2,
                    _ => sc.mc_state[a] = 3,
                }
            }
            if b < ctx.init_bound && (sc.mc_state[b] == 1 || sc.mc_state[b] == 2) {
                let limit = 1u32 << sc.mc_width[b];
                match ctx.i32_val(o[2]) {
                    Some(c) if c >= 0 && (c as u32) < limit => sc.mc_state[b] = 2,
                    _ => sc.mc_state[b] = 3,
                }
            }
            continue;
        }
        let ops_start = match defined_id_index(i.op as u16) {
            Some(Some(1)) if o.len() >= 2 => 2,
            Some(Some(0)) if !o.is_empty() => 1,
            _ => 0,
        };
        for &id in &o[ops_start..] {
            if (id as usize) < ctx.init_bound && sc.mc_state[id as usize] != 0 { sc.mc_state[id as usize] = 3; }
        }
    }
    for &id in touched.iter() {
        let u = id as usize;
        if sc.mc_state[u] == 2 { sc.mc_out[u] = true; }
    }
}

pub(super) struct DirtyCfg {
    pub(super) wlen: usize,
    pub(super) dirty_in: Vec<u64>,
}

impl DirtyCfg {
    #[inline]
    pub(super) fn is_dirty(&self, blk_of_lbl: &[u32], lbl: u32, bin_idx: usize) -> bool {
        let lu = lbl as usize;
        if lu >= blk_of_lbl.len() { return false; }
        let b = blk_of_lbl[lu];
        if b == u32::MAX { return false; }
        (self.dirty_in[b as usize * self.wlen + bin_idx / 64] >> (bin_idx % 64)) & 1 != 0
    }
}

pub(super) fn compute_dirty_words(
    w: &[u32],
    body: &[WInst],
    entry_label: usize,
    nbins: usize,
    sc: &mut PackScratch,
    lbl_touched: &mut Vec<u32>,
    ctx: &Ctx,
) -> DirtyCfg {
    let bound = ctx.init_bound;
    for &l in lbl_touched.iter() {
        let lu = l as usize;
        sc.blk_of_lbl[lu] = u32::MAX; sc.preds[lu] = 0; sc.loop_headers[lu] = false;
    }
    lbl_touched.clear();
    let mut nb = 0usize;
    for &i in &body[entry_label..] {
        if i.op == OP_LABEL {
            let o = ops_of(w, i);
            if !o.is_empty() && (o[0] as usize) < bound {
                sc.blk_of_lbl[o[0] as usize] = nb as u32;
                lbl_touched.push(o[0]);
            }
            nb += 1;
        }
    }
    let wlen = nbins.div_ceil(64).max(1);
    let mut succs = vec![Vec::<u32>::new(); nb];
    let mut seed = vec![0u64; nb * wlen];
    let mut cur_b = u32::MAX;
    let mut cur_lbl = 0u32;
    for &i in &body[entry_label..] {
        let o = ops_of(w, i);
        match i.op {
            OP_LABEL if !o.is_empty() => {
                cur_lbl = o[0];
                cur_b = if (cur_lbl as usize) < bound { sc.blk_of_lbl[cur_lbl as usize] } else { u32::MAX };
            }
            OP_LOOP_MERGE if cur_lbl != 0 && (cur_lbl as usize) < bound => sc.loop_headers[cur_lbl as usize] = true,
            OP_STORE if cur_b != u32::MAX && o.len() == 2 => {
                if let Some(Some(slot)) = sc.slots.get(o[0] as usize)
                    && ctx.i32_val(o[1]).is_some_and(|v| v != 0)
                {
                    let bi = slot.bin_idx as usize;
                    seed[cur_b as usize * wlen + bi / 64] |= 1u64 << (bi % 64);
                }
            }
            OP_BRANCH if o.len() == 1 => {
                let t = o[0];
                if (t as usize) < bound {
                    sc.preds[t as usize] += 1;
                    if cur_b != u32::MAX && sc.blk_of_lbl[t as usize] != u32::MAX {
                        succs[cur_b as usize].push(sc.blk_of_lbl[t as usize]);
                    }
                }
            }
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                for &t in &o[1..3] {
                    if (t as usize) < bound {
                        sc.preds[t as usize] += 1;
                        if cur_b != u32::MAX && sc.blk_of_lbl[t as usize] != u32::MAX {
                            succs[cur_b as usize].push(sc.blk_of_lbl[t as usize]);
                        }
                    }
                }
            }
            OP_SWITCH if o.len() >= 2 => {
                let mut add = |t: u32| {
                    if (t as usize) < bound {
                        sc.preds[t as usize] += 1;
                        if cur_b != u32::MAX && sc.blk_of_lbl[t as usize] != u32::MAX {
                            succs[cur_b as usize].push(sc.blk_of_lbl[t as usize]);
                        }
                    }
                };
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0.iter() { add(pair[1]); }
            }
            _ => {}
        }
    }
    let mut dirty_in = vec![0u64; nb * wlen];
    let mut queue = Vec::with_capacity(nb);
    let mut in_q = vec![false; nb];
    for (b, succ_b) in succs.iter().enumerate() {
        let bo = b * wlen;
        if seed[bo..bo + wlen].iter().any(|&v| v != 0) {
            for &s in succ_b {
                let so = s as usize * wlen;
                let mut chg = false;
                for k in 0..wlen {
                    let nv = dirty_in[so + k] | seed[bo + k];
                    if nv != dirty_in[so + k] { dirty_in[so + k] = nv; chg = true; }
                }
                if chg && !in_q[s as usize] { in_q[s as usize] = true; queue.push(s as usize); }
            }
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let b = queue[head];
        head += 1;
        in_q[b] = false;
        let bo = b * wlen;
        for &s in &succs[b] {
            let so = s as usize * wlen;
            let mut chg = false;
            for k in 0..wlen {
                let nv = dirty_in[so + k] | dirty_in[bo + k];
                if nv != dirty_in[so + k] { dirty_in[so + k] = nv; chg = true; }
            }
            if chg && !in_q[s as usize] { in_q[s as usize] = true; queue.push(s as usize); }
        }
    }
    DirtyCfg { wlen, dirty_in }
}

pub(super) fn rewrite_aliases_words(words: &mut [u32], alias: &[u32]) -> Option<()> {
    let mut at = 0usize;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() { return None; }
        let ok = rewrite_values(op, &mut words[at + 1..at + wc], |id| {
            let u = id as usize;
            if u < alias.len() && alias[u] != 0 { alias[u] } else { id }
        });
        if !ok { return None; }
        at += wc;
    }
    Some(())
}

pub(super) fn excluded_flags(w: &[u32], insts: &[WInst], bound: usize, protected: &HashSet<u32>) -> Option<Vec<bool>> {
    let mut excluded = vec![false; bound];
    for &id in protected {
        if (id as usize) < bound { excluded[id as usize] = true; }
    }
    for &i in insts {
        if matches!(i.op, 74 | 75) { return None; }
        if super::super::guard_spv::is_id_annotation(i.op) && i.op != OP_NAME {
            let o = ops_of(w, i);
            if !o.is_empty() && (o[0] as usize) < bound { excluded[o[0] as usize] = true; }
        }
    }
    for &i in insts {
        if i.op == OP_LOAD {
            let o = ops_of(w, i);
            if o.len() >= 3 && (o[1] as usize) < bound && excluded[o[1] as usize] && (o[2] as usize) < bound {
                excluded[o[2] as usize] = true;
            }
        }
    }
    Some(excluded)
}
