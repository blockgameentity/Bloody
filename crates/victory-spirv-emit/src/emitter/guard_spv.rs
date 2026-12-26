//! Shared SPIR-V word/metadata/CFG/dominator helpers for `guard_view_opt` and `guard_dyn_coalesce`.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::{dom_children, dominators_with_idom};

pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_MEMBER_NAME: u32 = Op::MemberName as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
pub(super) const OP_DECORATE_STRING: u32 = 5632;

/// Whether `op` is a SPIR-V name/decoration annotation targeting its operand 0 result ID.
#[inline]
pub(super) fn is_id_annotation(op: u32) -> bool {
    matches!(op, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
}

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;

#[derive(Clone, Copy)]
pub(super) struct Inst {
    pub(super) op: u32,
    pub(super) at: usize,
    pub(super) len: usize,
}

pub(super) fn to_words(bytes: &[u8]) -> Option<(Vec<u32>, Vec<Inst>)> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut insts = Vec::with_capacity(w.len() / 4);
    let mut at = 5usize;
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if len == 0 || at + len > w.len() {
            return None;
        }
        insts.push(Inst { op: w[at] & 0xffff, at, len });
        at += len;
    }
    Some((w, insts))
}

pub(super) fn to_bytes(w: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() * 4);
    for &word in w {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

#[inline]
pub(super) fn ops_of(w: &[u32], i: Inst) -> &[u32] {
    &w[i.at + 1..i.at + i.len]
}

#[inline]
pub(super) fn def_id(w: &[u32], i: Inst) -> Option<u32> {
    let idx = defined_id_index(i.op as u16)??;
    w.get(i.at + 1 + idx).copied()
}

pub(super) fn encode(op: u32, ops: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(ops.len() + 1);
    v.push((((ops.len() + 1) as u32) << 16) | op);
    v.extend_from_slice(ops);
    v
}

/// `VICTORY_CHEAP_BOUNDS` (default on, `=0` = the older forms; keyed): the shapes of the range checks NVIDIA's compiler
/// turns into few instructions. Every unsigned spelling of `max(x - c, 0)` (`max(x, c) - c`, `x - min(x, c)`, a compare and
/// a select) becomes eight, a 64-bit subtraction and its clamp; the signed one two. A length past `i32::MAX` is what the
/// flat guard never answers ([`super::ptr_flat`]), so under it the signed form says the same.
pub(crate) fn cheap_bounds() -> bool {
    super::switch::default_on("VICTORY_CHEAP_BOUNDS")
}

/// Whether a guard's lengths are at most `i32::MAX`, so that [`cheap_bounds`] may subtract signed.
pub(crate) fn signed_bounds() -> bool {
    // Unit tests lay out no flat table: `ARCHDIFF_SIGNED_BOUNDS=1` runs them with this form all the same, over a reach
    // cut at `i32::MAX`; any other value only cuts the reach (what still differs then is the cut, not this form).
    let asked = cfg!(test) && std::env::var_os("ARCHDIFF_SIGNED_BOUNDS").is_some_and(|v| v == "1");
    cheap_bounds() && (asked || super::ptr_flat::enabled())
}

/// `max(x - c, 0)` into `out`, where `x` is a guard's length: the id of the result.
pub(super) fn less_or_zero(meta: &ModMeta, x: u32, c: u32, bound: &mut u32, out: &mut Vec<Vec<u32>>) -> u32 {
    let (cut, less) = (*bound, *bound + 1);
    *bound += 2;
    let max = if signed_bounds() { GLSL_SMAX } else { GLSL_UMAX };
    out.push(encode(OP_EXT_INST, &[meta.u32_ty, cut, meta.glsl_id, max, x, c]));
    out.push(encode(OP_ISUB, &[meta.u32_ty, less, cut, c]));
    less
}

pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) u64_ty: u32,
    pub(super) false_id: u32,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) u32_const_id: HashMap<u32, u32>,
    pub(super) const_i32_bits: HashMap<u32, u32>,
    pub(super) u64_const_id: HashMap<u64, u32>,
    pub(super) decorated: HashSet<u32>,
    pub(super) first_fn_inst: usize,
}

impl ModMeta {
    pub(super) fn u32_const(&mut self, val: u32, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>) -> u32 {
        if let Some(&id) = self.u32_const_id.get(&val) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT, &[self.u32_ty, id, val]));
        self.u32_const_id.insert(val, id);
        self.const_u32.insert(id, val);
        id
    }

    pub(super) fn u64_const(&mut self, val: u64, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>) -> u32 {
        if let Some(&id) = self.u64_const_id.get(&val) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT, &[self.u64_ty, id, val as u32, (val >> 32) as u32]));
        self.u64_const_id.insert(val, id);
        id
    }

    pub(super) fn bool_false(&mut self, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>) -> u32 {
        if self.false_id != 0 {
            return self.false_id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT_FALSE, &[self.bool_ty, id]));
        self.false_id = id;
        id
    }
}

pub(super) fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut glsl_id = 0u32;
    let mut bool_ty = 0u32;
    let mut u32_ty = 0u32;
    let mut i32_ty = 0u32;
    let mut u64_ty = 0u32;
    let mut false_id = 0u32;
    let mut const_u32 = HashMap::new();
    let mut u32_const_id = HashMap::new();
    let mut const_i32_bits = HashMap::new();
    let mut u64_const_id = HashMap::new();
    let mut decorated = HashSet::new();
    let mut first_fn_inst = insts.len();
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_EXT_INST_IMPORT if o.len() == 5 => {
                if o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0
                {
                    glsl_id = o[0];
                }
            }
            OP_TYPE_BOOL if o.len() == 1 => bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 64 && o[2] == 0 => u64_ty = o[0],
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == bool_ty => false_id = o[1],
            OP_CONSTANT if o.len() == 3 && o[0] == u32_ty => {
                const_u32.insert(o[1], o[2]);
                u32_const_id.entry(o[2]).or_insert(o[1]);
            }
            OP_CONSTANT if o.len() == 3 && o[0] == i32_ty => {
                const_i32_bits.insert(o[1], o[2]);
            }
            OP_CONSTANT if o.len() == 4 && o[0] == u64_ty => {
                let v = (o[2] as u64) | ((o[3] as u64) << 32);
                u64_const_id.entry(v).or_insert(o[1]);
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                decorated.insert(o[0]);
            }
            OP_FUNCTION if first_fn_inst == insts.len() => first_fn_inst = idx,
            _ => {}
        }
    }
    ModMeta {
        glsl_id,
        bool_ty,
        u32_ty,
        i32_ty,
        u64_ty,
        false_id,
        const_u32,
        u32_const_id,
        const_i32_bits,
        u64_const_id,
        decorated,
        first_fn_inst,
    }
}

pub(super) fn find_functions(insts: &[Inst]) -> Vec<(usize, usize)> {
    let mut fns = Vec::new();
    let mut i = 0;
    while i < insts.len() {
        if insts[i].op == OP_FUNCTION {
            let start = i;
            i += 1;
            while i < insts.len() && insts[i].op != OP_FUNCTION_END {
                i += 1;
            }
            if i < insts.len() {
                fns.push((start, i));
            }
        }
        i += 1;
    }
    fns
}

pub(super) struct FnCfg {
    /// `(label_id, start_inst_idx, end_inst_idx_exclusive)`.
    pub(super) blocks: Vec<(u32, usize, usize)>,
    pub(super) reachable: Vec<bool>,
    pub(super) idom: Vec<usize>,
    /// Successors of each block.
    pub(super) succs: Vec<Vec<usize>>,
    depth: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
}

pub(super) fn build_cfg(w: &[u32], insts: &[Inst], start: usize, end: usize) -> Option<FnCfg> {
    let mut blocks = Vec::new();
    let mut bi = start;
    while bi < end {
        if insts[bi].op == OP_LABEL {
            let lbl = ops_of(w, insts[bi])[0];
            let mut bj = bi + 1;
            while bj < end && insts[bj].op != OP_LABEL {
                bj += 1;
            }
            blocks.push((lbl, bi, bj));
            bi = bj;
        } else {
            bi += 1;
        }
    }
    if blocks.is_empty() {
        return None;
    }
    let lbl_to_bi: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let n = blocks.len();
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (k, &(_, bs, be)) in blocks.iter().enumerate() {
        if be <= bs {
            continue;
        }
        let term = insts[be - 1];
        let o = ops_of(w, term);
        let add_edge = |to: u32, preds: &mut [Vec<usize>], succs: &mut [Vec<usize>]| {
            if let Some(&t) = lbl_to_bi.get(&to) {
                succs[k].push(t);
                preds[t].push(k);
            }
        };
        match term.op {
            OP_BRANCH if !o.is_empty() => add_edge(o[0], &mut preds, &mut succs),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                add_edge(o[1], &mut preds, &mut succs);
                add_edge(o[2], &mut preds, &mut succs);
            }
            OP_SWITCH if o.len() >= 2 => {
                add_edge(o[1], &mut preds, &mut succs);
                for pair in o[2..].chunks_exact(2) {
                    add_edge(pair[1], &mut preds, &mut succs);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    let (_, idom) = dominators_with_idom(&reachable, &preds);
    let children = dom_children(&idom);
    let mut depth = vec![0usize; n];
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        for &c in &children[u] {
            depth[c] = depth[u] + 1;
            stack.push(c);
        }
    }
    Some(FnCfg { blocks, reachable, idom, succs, depth, children })
}

pub(super) fn lca(cfg: &FnCfg, mut a: usize, mut b: usize) -> usize {
    if !cfg.reachable[a] {
        return b;
    }
    if !cfg.reachable[b] {
        return a;
    }
    while cfg.depth[a] > cfg.depth[b] {
        a = cfg.idom[a];
    }
    while cfg.depth[b] > cfg.depth[a] {
        b = cfg.idom[b];
    }
    while a != b {
        a = cfg.idom[a];
        b = cfg.idom[b];
    }
    a
}

pub(super) fn merge_insert_pos(insts: &[Inst], bs: usize, be: usize) -> usize {
    let mut pos = be.saturating_sub(1);
    if pos > bs && matches!(insts[pos - 1].op, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
        pos -= 1;
    }
    pos
}

/// Rewrite value uses only. A switch's only value is the selector, independently
/// of the literal width. Fail closed if the opcode's operand layout is unknown.
pub(super) fn rewrite_values(op: u32, ops: &mut [u32], mut map: impl FnMut(u32) -> u32) -> bool {
    if op == OP_SWITCH {
        let Some(selector) = ops.first_mut() else { return false };
        *selector = map(*selector);
        true
    } else {
        victory_spirv::opt::rewrite_uses(op as u16, ops, map)
    }
}

/// The entries of `map` by key: new ids are handed out in this order, and one
/// program must give the same module every time (pipeline caches key on it).
pub(super) fn in_order<K: Ord, V>(map: &HashMap<K, V>) -> Vec<(&K, &V)> {
    let mut v: Vec<(&K, &V)> = map.iter().collect();
    v.sort_unstable_by(|a, b| a.0.cmp(b.0));
    v
}
