//! CFG, dominator, loop discovery, and instruction-purity helpers for
//! [`super::super::volumetrics_v2`].

use std::collections::VecDeque;
use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::super::cfg_dom::Intervals;
use super::super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
};
use super::super::super::hoist_gate::{Gate, Widths};
use super::super::super::late_gvn::{is_commutative_exact, is_literal_tail};
use super::{
    Block, GLSL_CEIL, GLSL_EXP2, GLSL_FABS, GLSL_FCLAMP, GLSL_FIND_ILSB, GLSL_FIND_UMSB,
    GLSL_FLOOR, GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_FRACT, GLSL_INV_SQRT, GLSL_LOG2, GLSL_NCLAMP,
    GLSL_NMAX, GLSL_NMIN, GLSL_PACK_HALF2X16, GLSL_ROUND_EVEN, GLSL_SCLAMP, GLSL_SMAX, GLSL_SMIN,
    GLSL_SQRT, GLSL_TRUNC, GLSL_UCLAMP, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF2X16, ModMeta,
    OP_ACCESS_CHAIN, OP_CALL, OP_CONTROL_BARRIER, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED,
    OP_EXT_INST, OP_IMAGE, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_WRITE,
    OP_IN_BOUNDS_AC, OP_MEMORY_BARRIER, OP_RETURN, OP_RETURN_VALUE, OP_SAMPLED_IMAGE, OP_STORE,
    OP_VARIABLE,
};

pub(in super::super) struct Cfg {
    pub(in super::super) label_to_idx: HashMap<u32, usize>,
    pub(in super::super) preds: Vec<Vec<usize>>,
    pub(in super::super) succs: Vec<Vec<usize>>,
    pub(in super::super) reachable: Vec<bool>,
    pub(in super::super) iv: Intervals,
    pub(in super::super) children: Vec<Vec<usize>>,
    pub(in super::super) idom: Vec<usize>,
}

pub(in super::super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        let Some(term) = b.insts.last() else { continue };
        let op = term[0] & 0xffff;
        let targets: Vec<u32> = match op {
            OP_BRANCH if term.len() >= 2 => vec![term[1]],
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
            OP_SWITCH if term.len() >= 3 => {
                let mut t = vec![term[2]];
                for pair in term[3..].as_chunks::<2>().0 {
                    t.push(pair[1]);
                }
                t
            }
            _ => Vec::new(),
        };
        for t in targets {
            if let Some(&ti) = label_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    let mut reachable = vec![false; n];
    if n > 0 {
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(u) = stack.pop() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    let (iv, children, idom) = Intervals::build(&reachable, &preds);
    Cfg { label_to_idx, preds, succs, reachable, iv, children, idom }
}

pub(in super::super) fn fn_peak_dwords(widths: &Widths, blocks: &[Block], cfg: &Cfg) -> u32 {
    let view: Vec<(u32, _)> = blocks
        .iter()
        .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
        .collect();
    Gate::new(widths, &view, cfg.preds.clone(), None).cap()
}

pub(in super::super) fn collect_local_vars(
    blocks: &[Block],
    meta: &ModMeta,
) -> (HashSet<u32>, HashSet<u32>) {
    let mut fn_vars = HashSet::default();
    let mut priv_vars = HashSet::default();
    for b in blocks {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_VARIABLE && o.len() >= 3 {
                if meta.fn_ptr_tys.contains(&o[0]) {
                    fn_vars.insert(o[1]);
                } else if meta.priv_ptr_tys.contains(&o[0]) {
                    priv_vars.insert(o[1]);
                }
            }
        }
    }
    (fn_vars, priv_vars)
}

pub(in super::super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=242).contains(&op) || matches!(op, 5614 | 5615 | 6035)
}

/// True if `iw` can mutate buffer/`PhysicalStorageBuffer` memory or synchronize visibility.
/// Opaque `OpImageWrite` targets `TypeImage` objects, which cannot alias
/// `PhysicalStorageBuffer` or `UniformConstant` descriptors without a barrier in Vulkan.
pub(in super::super) fn mutates_buffer_memory(iw: &[u32], local_vars: &HashSet<u32>) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_STORE if !o.is_empty() => !local_vars.contains(&o[0]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        OP_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => true,
        _ => is_atomic_op(op),
    }
}

pub(in super::super) fn has_buffer_write(blocks: &[Block], local_vars: &HashSet<u32>) -> bool {
    blocks
        .iter()
        .any(|b| b.insts.iter().any(|iw| mutates_buffer_memory(iw, local_vars)))
}

pub(in super::super) fn is_cross_lane_or_barrier(op: u32) -> bool {
    op == OP_CALL
        || op == OP_CONTROL_BARRIER
        || op == OP_MEMORY_BARRIER
        || op == OP_IMAGE_WRITE
        || op == OP_RETURN
        || op == OP_RETURN_VALUE
        || is_atomic_op(op)
        || (Op::GroupNonUniformElect as u32..=Op::GroupNonUniformQuadSwap as u32).contains(&op)
        || op == Op::GroupNonUniformBallot as u32
        || op == Op::GroupNonUniformBroadcastFirst as u32
}

pub(in super::super) fn is_pure_glsl(ext_op: u32) -> bool {
    matches!(
        ext_op,
        GLSL_ROUND_EVEN | GLSL_TRUNC | GLSL_FABS | GLSL_FLOOR | GLSL_CEIL | GLSL_FRACT
            | GLSL_EXP2 | GLSL_LOG2 | GLSL_SQRT | GLSL_INV_SQRT | GLSL_FMIN | GLSL_UMIN
            | GLSL_SMIN | GLSL_FMAX | GLSL_UMAX | GLSL_SMAX | GLSL_FCLAMP | GLSL_UCLAMP
            | GLSL_SCLAMP | GLSL_FMA | GLSL_PACK_HALF2X16 | GLSL_UNPACK_HALF2X16
            | GLSL_FIND_ILSB | GLSL_FIND_UMSB | GLSL_NMIN | GLSL_NMAX | GLSL_NCLAMP
    )
}

pub(in super::super) fn is_pure_hoistable(op: u32, args: &[u32], glsl_id: u32) -> bool {
    if op == OP_EXT_INST {
        return glsl_id != 0 && args.len() >= 2 && args[0] == glsl_id && is_pure_glsl(args[1]);
    }
    matches!(
        op,
        x if x == Op::IAdd as u32 || x == Op::ISub as u32 || x == Op::IMul as u32
            || x == Op::UMulExtended as u32 || x == Op::SMulExtended as u32
            || x == Op::SNegate as u32 || x == Op::FNegate as u32 || x == Op::FAdd as u32
            || x == Op::FSub as u32 || x == Op::FMul as u32 || x == Op::FDiv as u32
            || x == Op::BitwiseAnd as u32 || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32 || x == Op::Not as u32
            || x == Op::ShiftLeftLogical as u32 || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32 || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32 || x == Op::BitFieldInsert as u32
            || x == Op::BitCount as u32 || x == Op::BitReverse as u32 || x == Op::Bitcast as u32
            || x == Op::UConvert as u32 || x == Op::SConvert as u32 || x == Op::FConvert as u32
            || x == Op::ConvertUToF as u32 || x == Op::ConvertSToF as u32
            || x == Op::ConvertFToU as u32 || x == Op::ConvertFToS as u32
            || x == Op::ConvertUToPtr as u32 || x == Op::IEqual as u32 || x == Op::INotEqual as u32
            || x == Op::ULessThan as u32 || x == Op::ULessThanEqual as u32
            || x == Op::UGreaterThan as u32 || x == Op::UGreaterThanEqual as u32
            || x == Op::SLessThan as u32 || x == Op::SLessThanEqual as u32
            || x == Op::SGreaterThan as u32 || x == Op::SGreaterThanEqual as u32
            || x == Op::FOrdEqual as u32 || x == Op::FOrdNotEqual as u32
            || x == Op::FOrdLessThan as u32 || x == Op::FOrdLessThanEqual as u32
            || x == Op::FOrdGreaterThan as u32 || x == Op::FOrdGreaterThanEqual as u32
            || x == Op::FUnordEqual as u32 || x == Op::FUnordNotEqual as u32
            || x == Op::FUnordLessThan as u32 || x == Op::FUnordLessThanEqual as u32
            || x == Op::FUnordGreaterThan as u32 || x == Op::FUnordGreaterThanEqual as u32
            || x == Op::LogicalEqual as u32 || x == Op::LogicalNotEqual as u32
            || x == Op::LogicalAnd as u32 || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32 || x == Op::Select as u32
            || x == Op::CompositeConstruct as u32 || x == Op::CompositeExtract as u32
            || x == Op::CopyObject as u32 || x == Op::VectorShuffle as u32
    )
}

pub(in super::super) fn is_pure_gvn(op: u32, args: &[u32], glsl_id: u32) -> bool {
    is_pure_hoistable(op, args, glsl_id)
        || op == OP_ACCESS_CHAIN
        || op == OP_IN_BOUNDS_AC
        || op == OP_IMAGE
        || op == OP_SAMPLED_IMAGE
        || op == OP_IMAGE_QUERY_SIZE_LOD
        || op == OP_IMAGE_QUERY_LEVELS
}

pub(in super::super) fn is_comm(op: u32) -> bool {
    is_commutative_exact(op)
        || op == Op::IMul as u32
        || op == Op::UMulExtended as u32
        || op == Op::SMulExtended as u32
        || op == Op::LogicalEqual as u32
        || op == Op::LogicalNotEqual as u32
}

pub(in super::super) fn has_merge_op(b: &Block) -> bool {
    b.insts.iter().any(|iw| {
        let op = iw[0] & 0xffff;
        op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE
    })
}

pub(in super::super) fn inst_value_operands(iw: &[u32]) -> Vec<u32> {
    let op = iw[0] & 0xffff;
    let o = &iw[1..];
    if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
        return Vec::new();
    }
    let mut vals = Vec::new();
    for (p, &id) in o[2..].iter().enumerate() {
        if op == OP_EXT_INST && p <= 1 {
            continue;
        }
        if is_literal_tail(op, p) {
            continue;
        }
        vals.push(id);
    }
    vals
}

pub(in super::super) struct LoopInfo {
    pub(in super::super) header: usize,
    pub(in super::super) preheader: usize,
    pub(in super::super) merge: usize,
    pub(in super::super) body: HashSet<usize>,
    pub(in super::super) body_sorted: Vec<usize>,
}

pub(in super::super) fn find_loops(blocks: &[Block], cfg: &Cfg) -> Vec<LoopInfo> {
    let mut loops = Vec::new();
    for (hi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[hi] {
            continue;
        }
        let Some(lm) = b.insts.iter().find(|iw| (iw[0] & 0xffff) == OP_LOOP_MERGE && iw.len() >= 3)
        else {
            continue;
        };
        let Some(&merge) = cfg.label_to_idx.get(&lm[1]) else { continue };
        let mut body = HashSet::default();
        let mut q = VecDeque::new();
        body.insert(hi);
        q.push_back(hi);
        while let Some(u) = q.pop_front() {
            for &v in &cfg.succs[u] {
                if v != merge && cfg.reachable[v] && cfg.iv.contains(hi, v) && body.insert(v) {
                    q.push_back(v);
                }
            }
        }
        let mut outside_preds = Vec::new();
        for &p in &cfg.preds[hi] {
            if cfg.reachable[p] && !body.contains(&p) {
                outside_preds.push(p);
            }
        }
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];
        if cfg.succs[pre].len() != 1
            || cfg.succs[pre][0] != hi
            || has_merge_op(&blocks[pre])
            || blocks[pre].insts.is_empty()
        {
            continue;
        }
        let mut body_sorted: Vec<usize> = body.iter().copied().collect();
        body_sorted.sort_unstable();
        if let Some(pos) = body_sorted.iter().position(|&x| x == hi) {
            body_sorted.remove(pos);
            body_sorted.insert(0, hi);
        }
        loops.push(LoopInfo { header: hi, preheader: pre, merge, body, body_sorted });
    }
    loops.sort_by_key(|l| (l.body.len(), l.header));
    loops
}
