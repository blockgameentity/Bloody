//! Shared IR, CFG, mutation-query, and rebuild helpers for [`super::rt_gi_slim`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;

use super::super::cfg_dom::Intervals;
use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION_END, OP_LABEL, OP_LOOP_MERGE,
    OP_SELECTION_MERGE, OP_SWITCH, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

pub(super) const OP_TYPE_RAY_QUERY: u32 = Op::TypeRayQueryKHR as u32;
pub(super) const OP_CONVERT_U_TO_AS: u32 = Op::ConvertUToAccelerationStructureKHR as u32;
pub(super) const OP_RQ_INIT: u32 = Op::RayQueryInitializeKHR as u32;
pub(super) const OP_RQ_TERM: u32 = Op::RayQueryTerminateKHR as u32;
pub(super) const OP_RQ_GEN: u32 = Op::RayQueryGenerateIntersectionKHR as u32;
pub(super) const OP_RQ_CONFIRM: u32 = Op::RayQueryConfirmIntersectionKHR as u32;
pub(super) const OP_RQ_PROCEED: u32 = Op::RayQueryProceedKHR as u32;
pub(super) const OP_RQ_GET_TYPE: u32 = Op::RayQueryGetIntersectionTypeKHR as u32;
pub(super) const OP_RQ_GET_POSITIONS: u32 = Op::RayQueryGetIntersectionTriangleVertexPositionsKHR as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;

/// Whether `op` is a pure `OpRayQueryGet*KHR` read instruction.
#[inline]
pub(super) fn is_ray_query_get(op: u32) -> bool {
    op == OP_RQ_GET_TYPE
        || op == OP_RQ_GET_POSITIONS
        || (Op::RayQueryGetRayTMinKHR as u32..=Op::RayQueryGetWorldRayOriginKHR as u32).contains(&op)
}

/// Whether `op` is a pure ray-query or acceleration-structure read/conversion.
#[inline]
pub(super) fn is_ray_query_pure_read(op: u32) -> bool {
    is_ray_query_get(op) || op == OP_CONVERT_U_TO_AS
}

/// Whether `op` can mutate ray-query state; returns `Some(query_id)` for known
/// ray-query mutators, or `None` if it is a call (mutates all queries).
#[inline]
pub(super) fn rq_mutated_query(iw: &[u32]) -> Option<Option<u32>> {
    let op = iw[0] & 0xffff;
    match op {
        OP_RQ_INIT | OP_RQ_TERM | OP_RQ_GEN | OP_RQ_CONFIRM if iw.len() >= 2 => {
            Some(Some(iw[1]))
        }
        OP_RQ_PROCEED if iw.len() >= 4 => Some(Some(iw[3])),
        OP_CALL => Some(None),
        _ => None,
    }
}

/// Whether `op` is a side-effect-free instruction safe to move past other pure ops
/// (no memory accesses, no ray-query ops, no barriers, no calls, no subgroup ops,
/// no control flow, no phis).
#[inline]
pub(super) fn is_pure_movable(op: u32) -> bool {
    const PURE: &[u32] = &[
        Op::Bitcast as u32, Op::UConvert as u32, Op::SConvert as u32, Op::FConvert as u32,
        Op::ConvertFToU as u32, Op::ConvertFToS as u32, Op::ConvertSToF as u32, Op::ConvertUToF as u32,
        Op::CopyObject as u32, Op::CompositeExtract as u32, Op::CompositeConstruct as u32,
        Op::CompositeInsert as u32, Op::VectorShuffle as u32, Op::Select as u32,
        Op::IAdd as u32, Op::ISub as u32, Op::IMul as u32, Op::UMulExtended as u32, Op::SMulExtended as u32,
        Op::SDiv as u32, Op::UDiv as u32, Op::SRem as u32, Op::UMod as u32, Op::SNegate as u32,
        Op::FNegate as u32, Op::FAdd as u32, Op::FSub as u32, Op::FMul as u32, Op::FDiv as u32,
        Op::FRem as u32, Op::FMod as u32, Op::BitwiseAnd as u32, Op::BitwiseOr as u32,
        Op::BitwiseXor as u32, Op::Not as u32, Op::ShiftLeftLogical as u32,
        Op::ShiftRightLogical as u32, Op::ShiftRightArithmetic as u32, Op::BitFieldUExtract as u32,
        Op::BitFieldSExtract as u32, Op::BitFieldInsert as u32, Op::BitCount as u32,
        Op::BitReverse as u32, Op::IEqual as u32, Op::INotEqual as u32, Op::ULessThan as u32,
        Op::ULessThanEqual as u32, Op::UGreaterThan as u32, Op::UGreaterThanEqual as u32,
        Op::SLessThan as u32, Op::SLessThanEqual as u32, Op::SGreaterThan as u32,
        Op::SGreaterThanEqual as u32, Op::FOrdEqual as u32, Op::FOrdNotEqual as u32,
        Op::FOrdLessThan as u32, Op::FOrdLessThanEqual as u32, Op::FOrdGreaterThan as u32,
        Op::FOrdGreaterThanEqual as u32, Op::FUnordEqual as u32, Op::FUnordNotEqual as u32,
        Op::FUnordLessThan as u32, Op::FUnordLessThanEqual as u32, Op::FUnordGreaterThan as u32,
        Op::FUnordGreaterThanEqual as u32, Op::IsNan as u32, Op::IsInf as u32,
        Op::LogicalOr as u32, Op::LogicalAnd as u32, Op::LogicalNot as u32,
        Op::LogicalEqual as u32, Op::LogicalNotEqual as u32, Op::ExtInst as u32,
    ];
    PURE.contains(&op)
}

#[inline]
pub(super) fn def_id_w(iw: &[u32]) -> Option<u32> {
    let op = (iw[0] & 0xffff) as u16;
    let idx = victory_spirv::opt::defined_id_index(op)??;
    iw.get(1 + idx).copied()
}

#[inline]
pub(super) fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&n) = alias.get(&id) {
        if n == id {
            break;
        }
        id = n;
    }
    id
}

/// Module-level type and constant metadata needed by `rt_gi_slim`.
pub(super) struct ModInfo {
    pub(super) bool_ty: u32,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) struct_members: HashMap<u32, Vec<u32>>,
    pub(super) dec_other: HashSet<u32>,
}

impl ModInfo {
    pub(super) fn scan(w: &[u32], insts: &[Inst]) -> Option<Self> {
        let mut bool_ty = 0u32;
        let mut const_bool = HashMap::new();
        let mut int_width = HashMap::new();
        let mut const_int = HashMap::new();
        let mut struct_members = HashMap::new();
        let mut dec_other = HashSet::new();
        for &i in insts {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_BOOL if !o.is_empty() => bool_ty = o[0],
                OP_TYPE_INT if o.len() >= 2 => {
                    int_width.insert(o[0], o[1]);
                }
                OP_CONSTANT_TRUE if o.len() >= 2 => {
                    const_bool.insert(o[1], true);
                }
                OP_CONSTANT_FALSE if o.len() >= 2 => {
                    const_bool.insert(o[1], false);
                }
                OP_CONSTANT if o.len() >= 3 => {
                    if let Some(&bw) = int_width.get(&o[0]) {
                        let val = if bw == 64 && o.len() >= 4 {
                            (o[2] as u64) | ((o[3] as u64) << 32)
                        } else {
                            o[2] as u64
                        };
                        const_int.insert(o[1], (o[0], val));
                    }
                }
                op if op == Op::TypeStruct as u32 && !o.is_empty() => {
                    struct_members.insert(o[0], o[1..].to_vec());
                }
                op if is_id_annotation(op) && !o.is_empty() => {
                    // Track non-label decorations so we never delete decorated value IDs.
                    if op != Op::Name as u32 && op != Op::MemberName as u32 {
                        dec_other.insert(o[0]);
                    }
                }
                _ => {}
            }
        }
        Some(Self {
            bool_ty,
            const_bool,
            int_width,
            const_int,
            struct_members,
            dec_other,
        })
    }
}

/// Whether `bytes` contains any ray-query or acceleration-structure opcode/capability.
pub(super) fn has_ray_query(bytes: &[u8]) -> bool {
    let Some((w, insts)) = to_words(bytes) else { return false };
    insts.iter().any(|&i| {
        i.op == OP_TYPE_RAY_QUERY
            || i.op == OP_RQ_INIT
            || i.op == OP_RQ_PROCEED
            || i.op == OP_CONVERT_U_TO_AS
            || is_ray_query_get(i.op)
            || (i.op == Op::Capability as u32 && ops_of(&w, i).first() == Some(&(Op::TypeRayQueryKHR as u32)))
    })
}

pub(super) struct Blk {
    pub(super) label: u32,
    pub(super) label_w: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
    pub(super) dead: bool,
}

impl Blk {
    pub(super) fn is_branch_to(&self, target: u32) -> bool {
        matches!(self.insts.last(), Some(iw) if (iw[0] & 0xffff) == OP_BRANCH && iw.len() == 2 && iw[1] == target)
    }

    pub(super) fn selection_hdr(&self) -> Option<(u32, u32, u32, u32, u32)> {
        let n = self.insts.len();
        if n < 2 {
            return None;
        }
        let m = &self.insts[n - 2];
        let br = &self.insts[n - 1];
        if (m[0] & 0xffff) == OP_SELECTION_MERGE
            && m.len() >= 3
            && (br[0] & 0xffff) == OP_BRANCH_CONDITIONAL
            && br.len() == 4
        {
            Some((m[1], m[2], br[1], br[2], br[3]))
        } else {
            None
        }
    }
}

pub(super) struct FnParts {
    pub(super) prefix: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Blk>,
    pub(super) fn_end: Vec<u32>,
}

pub(super) struct BlkMuts {
    all: Vec<bool>,
    qs: Vec<HashSet<u32>>,
}

pub(super) fn split_blocks(w: &[u32], fn_insts: &[Inst]) -> Option<FnParts> {
    let first_lbl = fn_insts.iter().position(|i| i.op == OP_LABEL)?;
    let last = fn_insts.last()?;
    if last.op != OP_FUNCTION_END {
        return None;
    }
    let prefix: Vec<Vec<u32>> = fn_insts[..first_lbl]
        .iter()
        .map(|i| w[i.at..i.at + i.len].to_vec())
        .collect();
    let mut blocks = Vec::new();
    let mut bi = first_lbl;
    let body_end = fn_insts.len() - 1;
    while bi < body_end {
        let li = fn_insts[bi];
        if li.op != OP_LABEL {
            return None;
        }
        let label_w = w[li.at..li.at + li.len].to_vec();
        let label = label_w[1];
        let mut bj = bi + 1;
        let mut insts = Vec::new();
        while bj < body_end && fn_insts[bj].op != OP_LABEL {
            let cur = fn_insts[bj];
            insts.push(w[cur.at..cur.at + cur.len].to_vec());
            bj += 1;
        }
        blocks.push(Blk { label, label_w, insts, dead: false });
        bi = bj;
    }
    let fn_end = w[last.at..last.at + last.len].to_vec();
    Some(FnParts { prefix, blocks, fn_end })
}

pub(super) struct Cfg {
    pub(super) label_to_bi: HashMap<u32, usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) idom: Vec<usize>,
    pub(super) iv: Intervals,
}

pub(super) fn build_cfg(blocks: &[Blk]) -> Cfg {
    let n = blocks.len();
    let label_to_bi: HashMap<u32, usize> = blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.dead)
        .map(|(i, b)| (b.label, i))
        .collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        if b.dead {
            continue;
        }
        let Some(term) = b.insts.last() else { continue };
        let op = term[0] & 0xffff;
        let mut add = |lbl: u32| {
            if let Some(&ti) = label_to_bi.get(&lbl)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        };
        match op {
            OP_BRANCH if term.len() >= 2 => add(term[1]),
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
                add(term[2]);
                add(term[3]);
            }
            OP_SWITCH if term.len() >= 3 => {
                add(term[2]);
                for pair in term[3..].as_chunks::<2>().0 {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    if n > 0 && !blocks[0].dead {
        reachable[0] = true;
        q.push_back(0);
    }
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    // Filter preds to reachable predecessors only for Cooper-Harvey-Kennedy.
    let reach_preds: Vec<Vec<usize>> = preds
        .iter()
        .map(|ps| ps.iter().copied().filter(|&p| reachable[p]).collect())
        .collect();
    let (iv, _children, idom) = Intervals::build(&reachable, &reach_preds);
    Cfg { label_to_bi, preds: reach_preds, succs, reachable, idom, iv }
}

/// Checks that no instruction strictly after `(db, di)` and strictly before `(ub, ui)`
/// along any reachable path from `(db, di)` to `(ub, ui)` mutates `query`.
pub(super) fn query_unmutated(
    blocks: &[Blk],
    cfg: &Cfg,
    muts_info: &BlkMuts,
    query: u32,
    from: (usize, usize),
    to: (usize, usize),
) -> bool {
    let (db, di) = from;
    let (ub, ui) = to;
    let muts = |iw: &[u32]| match rq_mutated_query(iw) {
        Some(None) => true,
        Some(Some(q)) => q == query,
        None => false,
    };
    if db == ub {
        if di >= ui {
            return false;
        }
        return !blocks[db].insts[di + 1..ui].iter().any(|iw| muts(iw));
    }
    if blocks[db].insts[di + 1..].iter().any(|iw| muts(iw)) {
        return false;
    }
    if blocks[ub].insts[..ui].iter().any(|iw| muts(iw)) {
        return false;
    }
    let mut visited = HashSet::new();
    let mut work: Vec<usize> = cfg.preds[ub].clone();
    while let Some(p) = work.pop() {
        if p == db {
            continue;
        }
        if !visited.insert(p) {
            continue;
        }
        if muts_info.all[p] || muts_info.qs[p].contains(&query) {
            return false;
        }
        for &pp in &cfg.preds[p] {
            if pp == db {
                continue;
            }
            if !visited.contains(&pp) {
                work.push(pp);
            }
        }
    }
    true
}

/// Computes per-block mutation summaries for ray queries.
pub(super) fn compute_blk_muts(blocks: &[Blk]) -> BlkMuts {
    let mut all = vec![false; blocks.len()];
    let mut qs: Vec<HashSet<u32>> = vec![HashSet::new(); blocks.len()];
    for (bi, b) in blocks.iter().enumerate() {
        if b.dead {
            continue;
        }
        for iw in &b.insts {
            match rq_mutated_query(iw) {
                Some(None) => all[bi] = true,
                Some(Some(q)) => {
                    qs[bi].insert(q);
                }
                None => {}
            }
        }
    }
    BlkMuts { all, qs }
}

/// Collects all value IDs read by instruction `iw`.
pub(super) fn inst_uses(iw: &[u32], out: &mut Vec<u32>) {
    let op = iw[0] & 0xffff;
    if iw.len() <= 1 || matches!(op, OP_LABEL | OP_FUNCTION_END) {
        return;
    }
    visit_value_uses(op as u16, &iw[1..], |id| out.push(id));
}

/// Rewrites `old_lbl` -> `new_lbl` inside `OpPhi` predecessor operands of `blocks`.
pub(super) fn redirect_phi_pred(blocks: &mut [Blk], succs: &[usize], old_lbl: u32, new_lbl: u32) {
    for &si in succs {
        if blocks[si].dead {
            continue;
        }
        for iw in &mut blocks[si].insts {
            if (iw[0] & 0xffff) != OP_PHI {
                break;
            }
            let mut k = 4;
            while k < iw.len() {
                if iw[k] == old_lbl {
                    iw[k] = new_lbl;
                }
                k += 2;
            }
        }
    }
}

/// Applies value alias rewrites across all live blocks and drops aliased definitions.
pub(super) fn apply_aliases(blocks: &mut [Blk], alias: &HashMap<u32, u32>) {
    if alias.is_empty() {
        return;
    }
    for b in blocks.iter_mut() {
        if b.dead {
            continue;
        }
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            if !matches!(op, OP_LABEL | OP_FUNCTION_END) {
                rewrite_values(op, &mut iw[1..], |id| resolve(alias, id));
            }
        }
        b.insts
            .retain(|iw| def_id_w(iw).is_none_or(|id| !alias.contains_key(&id)));
    }
}

/// Replaces all uses of `old_lbl` in `OpSelectionMerge`/`OpLoopMerge`/`OpBranch*`/`OpSwitch`/`OpPhi`
/// across the function.
pub(super) fn merge_targets(blocks: &[Blk]) -> HashMap<u32, usize> {
    let mut cnt = HashMap::new();
    for b in blocks {
        if b.dead {
            continue;
        }
        for iw in &b.insts {
            let op = iw[0] & 0xffff;
            if (op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE) && iw.len() >= 2 {
                *cnt.entry(iw[1]).or_insert(0) += 1;
            }
            if op == OP_LOOP_MERGE && iw.len() >= 3 {
                *cnt.entry(iw[2]).or_insert(0) += 1;
            }
        }
    }
    cnt
}

pub(super) fn serialize_fn(prefix: &[Vec<u32>], blocks: &[Blk], fn_end: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for p in prefix {
        out.extend_from_slice(p);
    }
    for b in blocks {
        if b.dead {
            continue;
        }
        out.extend_from_slice(&b.label_w);
        for iw in &b.insts {
            out.extend_from_slice(iw);
        }
    }
    out.extend_from_slice(fn_end);
    out
}

/// Rebuilds the module with updated bound, new constants (before first `OpFunction`),
/// replaced function bodies, and stripped annotations for deleted IDs/labels.
pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    first_fn: usize,
    bound: u32,
    new_consts: &[Vec<u32>],
    blobs: &[(usize, usize, Vec<u32>)],
    deleted_ids: &HashSet<u32>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;

    let mut blob_idx = 0usize;
    let mut i = 0usize;
    while i < insts.len() {
        if i == first_fn {
            for c in new_consts {
                out.extend_from_slice(c);
            }
        }
        if blob_idx < blobs.len() && i == blobs[blob_idx].0 {
            out.extend_from_slice(&blobs[blob_idx].2);
            i = blobs[blob_idx].1 + 1;
            blob_idx += 1;
            continue;
        }
        let cur = insts[i];
        if is_id_annotation(cur.op)
            && ops_of(w, cur).first().is_some_and(|id| deleted_ids.contains(id))
        {
            i += 1;
            continue;
        }
        out.extend_from_slice(&w[cur.at..cur.at + cur.len]);
        i += 1;
    }
    to_bytes(&out)
}
