//! CFG, dominator, loop-info, and opcode-eligibility helpers for
//! [`super::ptr_guard_hoist`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::cfg_dom::Intervals;
use super::guard_spv::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE,
    OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION,
    OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, ops_of, rewrite_values,
};
use super::hoist_gate::Widths;
use super::late_gvn::is_cse_eligible;

const GLSL_SMIN: u32 = 39;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;

const OP_NO_CONTRACTION: u32 = Decoration::NoContraction as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_LOAD: u32 = Op::Load as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ISUB: u32 = Op::ISub as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_BAND: u32 = Op::BitwiseAnd as u32;
const OP_BOR: u32 = Op::BitwiseOr as u32;
const OP_BXOR: u32 = Op::BitwiseXor as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGT_EQ: u32 = Op::SGreaterThanEqual as u32;
const OP_IEQ: u32 = Op::IEqual as u32;
const OP_INE: u32 = Op::INotEqual as u32;
const OP_LAND: u32 = Op::LogicalAnd as u32;
const OP_LOR: u32 = Op::LogicalOr as u32;
const OP_LNOT: u32 = Op::LogicalNot as u32;
const OP_SELECT: u32 = Op::Select as u32;
const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct LoopInfo {
    pub(super) preheader: usize,
    pub(super) latch: Option<usize>,
}

pub(super) struct Globals {
    pub(super) glsl_id: u32,
    pub(super) dec_state: HashMap<u32, u8>,
    pub(super) scalar_types: HashSet<u32>,
    pub(super) widths: Widths,
}

pub(super) fn scan_globals(w: &[u32], insts: &[Inst]) -> Option<Globals> {
    let (mut glsl_id, mut dec_state, mut scalar_types) = (0u32, HashMap::new(), HashSet::new());
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 5 => {
                if o[1..5] == [*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes) {
                    glsl_id = o[0];
                }
            }
            OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT if !o.is_empty() => {
                scalar_types.insert(o[0]);
            }
            OP_DECORATE if o.len() >= 2 => {
                let entry = dec_state.entry(o[0]).or_insert(0);
                *entry = if o[1] == OP_NO_CONTRACTION && *entry <= 1 { 1 } else { 2 };
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                dec_state.insert(o[0], 2);
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => return None,
            _ => {}
        }
    }
    Some(Globals { glsl_id, dec_state, scalar_types, widths: Widths::of(w, insts) })
}

#[inline]
pub(super) fn is_ptr_guard_op(op: u32, ty: u32, args: &[u32], g: &Globals) -> bool {
    if !is_cse_eligible(op, args, g.glsl_id) {
        return false;
    }
    match op {
        OP_IADD | OP_ISUB | OP_IMUL | OP_BAND | OP_BOR | OP_BXOR | OP_SHL | OP_SHR_L | OP_SHR_A
        | OP_UCONVERT | OP_SCONVERT | OP_BITCAST | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ
        | OP_SLT | OP_SLE | OP_SGT | OP_SGT_EQ | OP_IEQ | OP_INE | OP_LAND | OP_LOR | OP_LNOT => {
            true
        }
        OP_SELECT => g.scalar_types.contains(&ty),
        OP_EXT_INST => {
            args.len() >= 4
                && args[0] == g.glsl_id
                && matches!(args[1], GLSL_SMAX | GLSL_UMAX | GLSL_SMIN | GLSL_UMIN)
        }
        _ => false,
    }
}

#[inline]
pub(super) fn is_licm_guard_op(op: u32, args: &[u32], glsl_id: u32) -> bool {
    match op {
        OP_IADD | OP_ISUB | OP_BAND | OP_BOR | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLT
        | OP_SLE | OP_SGT | OP_SGT_EQ | OP_IEQ | OP_INE | OP_LAND | OP_LOR | OP_LNOT => true,
        OP_EXT_INST => {
            args.len() >= 4
                && args[0] == glsl_id
                && matches!(args[1], GLSL_SMAX | GLSL_UMAX | GLSL_SMIN | GLSL_UMIN)
        }
        _ => false,
    }
}

pub(super) fn find_single_load_addrs(
    blocks: &[Block],
    idom: &[usize],
    alias: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let (mut use_cnt, mut u2p_use, mut ptr_load) = (HashMap::new(), HashMap::new(), HashSet::new());
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for words in &blk.insts {
            let (op, o) = (words[0] & 0xffff, &words[1..]);
            if op == OP_CONVERT_U_TO_PTR && o.len() >= 3 {
                u2p_use.insert(resolve(alias, o[2]), o[1]);
            }
            if op == OP_LOAD && o.len() >= 3 {
                ptr_load.insert(resolve(alias, o[2]));
            }
            let mut tmp = o.to_vec();
            let _ = rewrite_values(op, &mut tmp, |id| {
                *use_cnt.entry(resolve(alias, id)).or_insert(0usize) += 1;
                id
            });
        }
    }
    u2p_use
        .into_iter()
        .filter(|(addr, ptr)| {
            use_cnt.get(addr) == Some(&1) && ptr_load.contains(ptr) && use_cnt.get(ptr) == Some(&1)
        })
        .map(|(addr, _)| addr)
        .collect()
}

pub(super) fn find_loops(
    blocks: &[Block],
    iv: &Intervals,
    idom: &[usize],
    preds: &[Vec<usize>],
) -> HashMap<usize, LoopInfo> {
    let lbl_to_bi: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut out = HashMap::new();
    for (h, blk) in blocks.iter().enumerate() {
        if idom[h] == usize::MAX {
            continue;
        }
        let Some(m) = blk.insts.iter().find(|w| w[0] & 0xffff == OP_LOOP_MERGE) else {
            continue;
        };
        let after = m.get(1).and_then(|l| lbl_to_bi.get(l)).copied();
        let cont = m.get(2).and_then(|l| lbl_to_bi.get(l)).copied();
        let (mut outside, mut back) = (Vec::new(), Vec::new());
        for &p in &preds[h] {
            if idom[p] == usize::MAX {
                continue;
            }
            if iv.contains(h, p) && !after.is_some_and(|a| iv.contains(a, p)) {
                back.push(p);
            } else {
                outside.push(p);
            }
        }
        if outside.len() != 1 || back.is_empty() {
            continue;
        }
        let pre = outside[0];
        if !blocks[pre].insts.last().is_some_and(|w| w[0] & 0xffff == OP_BRANCH)
            || !iv.contains(pre, h)
        {
            continue;
        }
        let latch = if back.len() == 1 { Some(back[0]) } else { cont };
        out.insert(h, LoopInfo { preheader: pre, latch });
    }
    out
}

pub(super) fn build_dominators(blocks: &[Block]) -> (Intervals, Vec<usize>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (k, blk) in blocks.iter().enumerate() {
        let Some(term) = blk.insts.last() else { continue };
        let (op, o) = (term[0] & 0xffff, &term[1..]);
        let mut add = |to: u32| {
            if let Some(&t) = lbl_to_bi.get(&to) {
                succs[k].push(t);
                preds[t].push(k);
            }
        };
        match op {
            OP_BRANCH if !o.is_empty() => add(o[0]),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                add(o[1]);
                add(o[2]);
            }
            OP_SWITCH if o.len() >= 2 => {
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::from([0usize]);
    reachable[0] = true;
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    let (iv, idom) = Intervals::build_with_idom(&reachable, &preds);
    (iv, idom, preds)
}

pub(super) fn views(
    blocks: &[Block],
) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect()
}

#[inline]
pub(super) fn lca(idom: &[usize], iv: &Intervals, mut a: usize, b: usize) -> usize {
    while a != b && !iv.contains(a, b) {
        let p = idom[a];
        if p == usize::MAX || p == a {
            return 0;
        }
        a = p;
    }
    a
}

#[inline]
pub(super) fn insert_pos(insts: &[Vec<u32>]) -> usize {
    let mut pos = insts.len();
    while pos > 0 {
        let op = insts[pos - 1][0] & 0xffff;
        if matches!(
            op,
            OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_SWITCH
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | OP_KILL
                | OP_TERMINATE_INVOCATION
                | OP_SELECTION_MERGE
                | OP_LOOP_MERGE
        ) {
            pos -= 1;
        } else {
            break;
        }
    }
    pos
}

#[inline]
pub(super) fn inst_def_id(words: &[u32]) -> Option<u32> {
    let idx = victory_spirv::opt::defined_id_index((words[0] & 0xffff) as u16)??;
    words.get(1 + idx).copied()
}

#[inline]
pub(super) fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = alias.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}
