//! Packing, CFG dirty-word analysis, mask-compare detection, and SSA alias rewriting
//! for [`super::flag_pack`].

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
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
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_DECORATE_STRING: u32 = 5632;

pub(super) const SC_FUNCTION: u32 = 7;

#[derive(Clone)]
pub(in crate::emitter) struct Inst {
    pub(in crate::emitter) op: u32,
    pub(in crate::emitter) ops: Vec<u32>,
}

impl Inst {
    fn push_words(&self, out: &mut Vec<u32>) {
        let wc = (self.ops.len() + 1) as u32;
        out.push((wc << 16) | self.op);
        out.extend_from_slice(&self.ops);
    }
}

pub(in crate::emitter) fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push(Inst { op, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

pub(in crate::emitter) fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) struct Ctx {
    pub(super) bound: u32,
    pub(super) bool_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) ptr_fn_i32: u32,
    pub(super) ptr_fn_u32: u32,
    pub(super) need_ptr_fn_u32: bool,
    pub(super) u32_consts: HashMap<u32, u32>,
    pub(super) new_consts: Vec<Inst>,
    pub(super) i32_const_val: HashMap<u32, i32>,
    pub(super) i32_const_id: HashMap<u32, u32>,
}

impl Ctx {
    pub(super) fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub(super) fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.next_id();
        self.new_consts.push(Inst { op: OP_CONSTANT, ops: vec![self.u32_ty, id, val] });
        self.u32_consts.insert(val, id);
        id
    }

    pub(super) fn emit(&mut self, op: u32, ty: u32, args: &[u32]) -> (u32, Inst) {
        let id = self.next_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(args);
        (id, Inst { op, ops })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) word_var: u32,
    pub(super) offset: u32,
    pub(super) width: u32,
}

pub(super) fn is_barrier_or_call(op: u32) -> bool {
    matches!(op, OP_FUNCTION_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER)
}

pub(super) fn is_terminator_or_merge(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_KILL
            | OP_TERMINATE_INVOCATION
    )
}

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

pub(super) fn assign_affinity(
    eligible: &[(u32, u32)],
    affinity: &HashMap<(u32, u32), u32>,
) -> (Vec<u32>, Vec<(u32, usize, u32, u32)>) {
    let mut total_w: HashMap<u32, u32> = HashMap::default();
    let mut adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::default();
    for (&(a, b), &w) in affinity {
        *total_w.entry(a).or_default() += w;
        *total_w.entry(b).or_default() += w;
        adj.entry(a).or_default().push((b, w));
        adj.entry(b).or_default().push((a, w));
    }
    let mut sorted = eligible.to_vec();
    sorted.sort_by(|a, b| {
        total_w
            .get(&b.0)
            .copied()
            .unwrap_or(0)
            .cmp(&total_w.get(&a.0).copied().unwrap_or(0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut bins: Vec<u32> = Vec::new();
    let mut placed: HashMap<u32, usize> = HashMap::default();
    let mut assign = Vec::with_capacity(sorted.len());
    for (var, width) in sorted {
        let mut best: Option<(u32, usize)> = None;
        if let Some(peers) = adj.get(&var) {
            let mut scores: HashMap<usize, u32> = HashMap::default();
            for &(peer, w) in peers {
                if let Some(&bi) = placed.get(&peer)
                    && bins[bi] + width <= 32
                {
                    *scores.entry(bi).or_default() += w;
                }
            }
            for (bi, score) in scores {
                let better = match best {
                    None => true,
                    Some((bs, bbi)) => score > bs || (score == bs && bi < bbi),
                };
                if better {
                    best = Some((score, bi));
                }
            }
        }
        let bi = best
            .map(|(_, bi)| bi)
            .or_else(|| bins.iter().position(|&u| u + width <= 32))
            .unwrap_or_else(|| {
                bins.push(0);
                bins.len() - 1
            });
        let off = bins[bi];
        bins[bi] += width;
        placed.insert(var, bi);
        assign.push((var, bi, off, width));
    }
    (bins, assign)
}

pub(super) fn find_mask_cmp_loads(
    body: &[Inst],
    entry_label: usize,
    ctx: &Ctx,
    var_width: &HashMap<u32, u32>,
) -> HashSet<u32> {
    if ctx.bool_ty == 0 {
        return HashSet::default();
    }
    // ld_res -> (var_width, all_ok, has_use)
    let mut cands: HashMap<u32, (u32, bool, bool)> = HashMap::default();
    for i in body.iter().skip(entry_label + 1) {
        if i.op == OP_LOAD
            && i.ops.len() == 3
            && i.ops[0] == ctx.i32_ty
            && let Some(&w) = var_width.get(&i.ops[2])
        {
            cands.insert(i.ops[1], (w, true, false));
        }
    }
    if cands.is_empty() {
        return HashSet::default();
    }
    for i in body.iter().skip(entry_label + 1) {
        if matches!(i.op, OP_IEQUAL | OP_INOT_EQUAL) && i.ops.len() == 4 && i.ops[0] == ctx.bool_ty {
            let (a, b) = (i.ops[2], i.ops[3]);
            if a == b {
                if let Some(e) = cands.get_mut(&a) {
                    e.1 = false;
                }
                continue;
            }
            if let Some(e) = cands.get_mut(&a) {
                let limit = 1u32 << e.0;
                match ctx.i32_const_val.get(&b).copied() {
                    Some(c) if c >= 0 && (c as u32) < limit => e.2 = true,
                    _ => e.1 = false,
                }
            }
            if let Some(e) = cands.get_mut(&b) {
                let limit = 1u32 << e.0;
                match ctx.i32_const_val.get(&a).copied() {
                    Some(c) if c >= 0 && (c as u32) < limit => e.2 = true,
                    _ => e.1 = false,
                }
            }
            continue;
        }
        let ops_start = match defined_id_index(i.op as u16) {
            Some(Some(1)) if i.ops.len() >= 2 => 2,
            Some(Some(0)) if i.ops.len() >= 1 => 1,
            _ => 0,
        };
        for &id in &i.ops[ops_start..] {
            if let Some(e) = cands.get_mut(&id) {
                e.1 = false;
            }
        }
    }
    cands.into_iter().filter_map(|(id, (_, ok, used))| (ok && used).then_some(id)).collect()
}

pub(super) fn compute_dirty_words(
    body: &[Inst],
    entry_label: usize,
    slots: &HashMap<u32, Slot>,
    i32_const_val: &HashMap<u32, i32>,
) -> (HashMap<u32, u32>, HashSet<u32>, HashMap<u32, HashSet<u32>>) {
    let mut preds: HashMap<u32, u32> = HashMap::default();
    let mut succs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut loop_headers: HashSet<u32> = HashSet::default();
    let mut seed_dirty: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut cur_lbl = 0u32;
    for i in body.iter().skip(entry_label) {
        match i.op {
            OP_LABEL if !i.ops.is_empty() => cur_lbl = i.ops[0],
            OP_LOOP_MERGE if cur_lbl != 0 => {
                loop_headers.insert(cur_lbl);
            }
            OP_STORE if cur_lbl != 0 && i.ops.len() == 2 => {
                if let Some(&slot) = slots.get(&i.ops[0])
                    && i32_const_val.get(&i.ops[1]).copied().is_some_and(|v| v != 0)
                {
                    seed_dirty.entry(slot.word_var).or_default().push(cur_lbl);
                }
            }
            OP_BRANCH if i.ops.len() == 1 => {
                let t = i.ops[0];
                *preds.entry(t).or_default() += 1;
                if cur_lbl != 0 {
                    succs.entry(cur_lbl).or_default().push(t);
                }
            }
            OP_BRANCH_CONDITIONAL if i.ops.len() >= 3 => {
                for &t in &i.ops[1..3] {
                    *preds.entry(t).or_default() += 1;
                    if cur_lbl != 0 {
                        succs.entry(cur_lbl).or_default().push(t);
                    }
                }
            }
            OP_SWITCH if i.ops.len() >= 2 => {
                *preds.entry(i.ops[1]).or_default() += 1;
                if cur_lbl != 0 {
                    succs.entry(cur_lbl).or_default().push(i.ops[1]);
                }
                for pair in i.ops[2..].chunks_exact(2) {
                    *preds.entry(pair[1]).or_default() += 1;
                    if cur_lbl != 0 {
                        succs.entry(cur_lbl).or_default().push(pair[1]);
                    }
                }
            }
            _ => {}
        }
    }
    // `dirty_by_label[lbl]` holds all `word_var`s that might be non-zero on ENTRY to `lbl`.
    // A block `B` containing a non-zero store to `w` only dirties its successors (so `B` itself
    // still knows `w == 0` on entry unless reachable from a predecessor/back-edge with a write).
    let mut dirty_by_label: HashMap<u32, HashSet<u32>> = HashMap::default();
    let mut queue = VecDeque::new();
    for (word_var, blocks) in seed_dirty {
        let mut seen: HashSet<u32> = HashSet::default();
        for b in blocks {
            if let Some(ss) = succs.get(&b) {
                for &s in ss {
                    if seen.insert(s) {
                        queue.push_back(s);
                    }
                }
            }
        }
        while let Some(lbl) = queue.pop_front() {
            dirty_by_label.entry(lbl).or_default().insert(word_var);
            if let Some(ss) = succs.get(&lbl) {
                for &s in ss {
                    if seen.insert(s) {
                        queue.push_back(s);
                    }
                }
            }
        }
    }
    (preds, loop_headers, dirty_by_label)
}

pub(super) fn rewrite_aliases(insts: &mut [Inst], alias: &HashMap<u32, u32>) {
    if alias.is_empty() {
        return;
    }
    let resolve = |id: u32| alias.get(&id).copied().unwrap_or(id);
    for inst in insts.iter_mut() {
        let op = inst.op;
        let o = &mut inst.ops;
        match op {
            OP_BRANCH_CONDITIONAL | OP_SWITCH if !o.is_empty() => o[0] = resolve(o[0]),
            OP_PHI if o.len() >= 2 => {
                for p in o[2..].chunks_exact_mut(2) {
                    p[0] = resolve(p[0]);
                }
            }
            OP_STORE if o.len() >= 2 => {
                o[0] = resolve(o[0]);
                o[1] = resolve(o[1]);
            }
            OP_LOAD if o.len() >= 3 => o[2] = resolve(o[2]),
            OP_COMPOSITE_EXTRACT if o.len() >= 3 => o[2] = resolve(o[2]),
            OP_EXT_INST if o.len() >= 4 => {
                for x in &mut o[4..] {
                    *x = resolve(*x);
                }
            }
            OP_FUNCTION_CALL if o.len() >= 3 => {
                for x in &mut o[3..] {
                    *x = resolve(*x);
                }
            }
            OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_LABEL
            | OP_BRANCH | OP_LOOP_MERGE | OP_SELECTION_MERGE => {}
            _ if op == OP_RETURN_VALUE && !o.is_empty() => o[0] = resolve(o[0]),
            _ if op == OP_IMAGE_WRITE && o.len() >= 3 => {
                for x in &mut o[0..3] {
                    *x = resolve(*x);
                }
            }
            _ => {
                if let Some(Some(1)) = defined_id_index(op as u16)
                    && o.len() >= 3
                {
                    for x in &mut o[2..] {
                        *x = resolve(*x);
                    }
                }
            }
        }
    }
}
