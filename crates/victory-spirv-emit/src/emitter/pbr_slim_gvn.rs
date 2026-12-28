//! Strictly pressure-gated (`<= +0` peak live dwords) dominator-tree GVN over
//! pure instructions for [`super::pbr_slim`] (`VICTORY_PBR_SLIM=1`).
//!
//! Unlike `late_gvn`, this runs after `legacy_mul_finite`, `pbr_slim_alg`, and
//! `pbr_slim_finite`, catching newly identical `FAbs`, `FOrdEqual`, `FOrdLessThan`,
//! `BitwiseAnd`, `IAdd`, `UnpackHalf2x16`, `Fma`, `OpSelect`, and `OpUMulExtended`
//! inside large (> 200-block) PBR pixel shaders and ScreenProbes/TAA compute
//! shaders while bounding peak live dwords by the function's initial worst block.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::cfg_dom::Intervals;
use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_SWITCH, find_functions, ops_of,
    rewrite_values, to_bytes, to_words,
};
use super::super::hoist_gate::{Gate, Widths, loop_nests};
use super::super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};

const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_FNEGATE: u32 = Op::FNegate as u32;
const OP_SELECT: u32 = Op::Select as u32;
const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
const OP_FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQ: u32 = Op::INotEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
const OP_SLESS: u32 = Op::SLessThan as u32;
const OP_SLTE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGTE: u32 = Op::SGreaterThanEqual as u32;
const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ISUB: u32 = Op::ISub as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

struct Block {
    label: u32,
    label_words: Vec<u32>,
    insts: Vec<Vec<u32>>,
}

struct Cfg {
    preds: Vec<Vec<usize>>,
    succs: Vec<Vec<usize>>,
    reachable: Vec<bool>,
    children: Vec<Vec<usize>>,
    nests: Vec<Vec<usize>>,
}

fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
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
                for pair in term[3..].as_chunks::<2>().0.iter() {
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
    let mut q = VecDeque::new();
    if n > 0 {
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
    let rpreds: Vec<Vec<usize>> = (0..n)
        .map(|i| if reachable[i] { preds[i].iter().copied().filter(|&p| reachable[p]).collect() } else { Vec::new() })
        .collect();
    let (iv, children, idom) = Intervals::build(&reachable, &rpreds);
    let nests = loop_nests(
        &blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect::<Vec<_>>(),
        &iv,
        &idom,
    );
    Cfg { preds, succs, reachable, children, nests }
}

fn bar_dirty_entry(blocks: &[Block], cfg: &Cfg) -> Vec<bool> {
    let n = blocks.len();
    let mut dirty = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        if b.insts.iter().any(|iw| (iw[0] & 0xffff) == OP_CONTROL_BARRIER) {
            for &s in &cfg.succs[bi] {
                if cfg.reachable[s] && !dirty[s] {
                    dirty[s] = true;
                    q.push_back(s);
                }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !dirty[v] {
                dirty[v] = true;
                q.push_back(v);
            }
        }
    }
    dirty
}

fn is_pure_gvn(op: u32, o: &[u32], glsl_id: u32) -> bool {
    if is_cse_eligible(op, o, glsl_id) {
        return true;
    }
    matches!(
        op,
        OP_UMUL_EXT | OP_FNEGATE | OP_SELECT | OP_BITCAST | OP_FORD_EQ | OP_FORD_LT
            | OP_FORD_LTE | OP_FORD_GT | OP_FORD_GTE | OP_FUNORD_NE | OP_IEQUAL | OP_INOT_EQ
            | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLESS | OP_SLTE | OP_SGT | OP_SGTE
            | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_LOGICAL_NOT | OP_BITWISE_AND | OP_BITWISE_OR
            | OP_BITWISE_XOR | OP_IADD | OP_ISUB | OP_SHL | OP_SHR_L | OP_SHR_A | OP_BFE_U
            | OP_UCONVERT | OP_SCONVERT
    )
}

fn is_comm(op: u32) -> bool {
    is_commutative_exact(op)
        || matches!(
            op,
            OP_UMUL_EXT | OP_FORD_EQ | OP_FUNORD_NE | OP_IEQUAL | OP_INOT_EQ
                | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_BITWISE_AND | OP_BITWISE_OR
                | OP_BITWISE_XOR | OP_IADD
        )
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

/// Measures the maximum block peak live dwords across all functions in `bytes`.
pub(crate) fn max_peak_dwords(bytes: &[u8]) -> Option<u32> {
    let (w, insts) = to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let mut worst = 0u32;
    for (fstart, fend) in find_functions(&insts) {
        let mut blocks: Vec<Block> = Vec::new();
        let mut in_body = false;
        for &i in &insts[fstart..=fend] {
            let words = w[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                in_body = true;
                blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
            } else if in_body && i.op != Op::FunctionEnd as u32
                && let Some(b) = blocks.last_mut() {
                    b.insts.push(words);
                }
        }
        if blocks.is_empty() {
            continue;
        }
        let cfg = build_cfg(&blocks);
        let views: Vec<_> = blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
        let g = Gate::new(&widths, &views, cfg.preds, None);
        worst = worst.max(g.cap());
    }
    Some(worst)
}

/// Runs pressure-gated pure dominator-tree GVN. Returns `(new_bytes, removed_count)`.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut glsl_id = 0u32;
    let mut nc_ids: HashSet<u32> = HashSet::new();
    let mut other_dec: HashSet<u32> = HashSet::new();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_EXT_INST_IMPORT
                if o.len() >= 5
                    && o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0 => glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::NoContraction as u32 {
                    nc_ids.insert(o[0]);
                } else {
                    other_dec.insert(o[0]);
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = other_dec.insert(o[0]),
            _ => {}
        }
    }
    let widths = Widths::of(&w, &insts);
    let mut total_elim = 0usize;
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();

    for (fstart, fend) in find_functions(&insts) {
        let (mut prefix, mut blocks, mut fn_end, mut in_body) = (Vec::<Vec<u32>>::new(), Vec::<Block>::new(), Vec::new(), false);
        for &i in &insts[fstart..=fend] {
            let words = w[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                in_body = true;
                blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
            } else if !in_body {
                prefix.push(words);
            } else if i.op == Op::FunctionEnd as u32 {
                fn_end = words;
            } else if let Some(b) = blocks.last_mut() {
                b.insts.push(words);
            }
        }
        if blocks.is_empty() || fn_end.is_empty() {
            continue;
        }
        let cfg = build_cfg(&blocks);
        let bar_dirty = bar_dirty_entry(&blocks, &cfg);
        let views: Vec<_> = blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
        let mut g = Gate::new(&widths, &views, cfg.preds.clone(), None);
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let mut remove: HashSet<(usize, usize)> = HashSet::new();
        let mut tbl: HashMap<Key, (u32, usize, usize)> = HashMap::new();
        #[allow(clippy::type_complexity)] let mut stack: Vec<(usize, Option<(Vec<Key>, Option<HashMap<Key, (u32, usize, usize)>>)>)> = vec![(0, None)];

        while let Some((bi, undo)) = stack.pop() {
            if let Some((added, saved)) = undo {
                if let Some(prev) = saved {
                    tbl = prev;
                } else {
                    for k in added {
                        tbl.remove(&k);
                    }
                }
                continue;
            }
            let has_bar = blocks[bi].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_CONTROL_BARRIER);
            let saved = if bar_dirty[bi] || has_bar { Some(tbl.clone()) } else { None };
            if bar_dirty[bi] {
                tbl.clear();
            }
            let mut added = Vec::new();
            for (ii, iw) in blocks[bi].insts.iter().enumerate() {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_CONTROL_BARRIER {
                    tbl.clear();
                    added.clear();
                    continue;
                }
                if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                if other_dec.contains(&o[1]) || !is_pure_gvn(op, &o[2..], glsl_id) {
                    continue;
                }
                let mut args = o[2..].to_vec();
                for (p, a) in args.iter_mut().enumerate() {
                    if !is_literal_tail(op, p) && !(op == OP_EXT_INST && p <= 1) {
                        *a = resolve(&alias, *a);
                    }
                }
                if is_comm(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let key = Key { op, ty: o[0], nc: nc_ids.contains(&o[1]), args };
                if let Some(&(prev, prev_bi, prev_ii)) = tbl.get(&key) {
                    let same_blk = prev_bi == bi;
                    let admit = same_blk
                        || (!bar_dirty[bi]
                            && !has_bar
                            && cfg.nests[prev_bi] == cfg.nests[bi]
                            && !widths.cheap_address(op, o[0], &key.args)
                            && g.admit(prev_bi, Some(prev), &[(prev_bi, prev_ii, prev), (bi, ii, o[1])], &[]));
                    if admit {
                        alias.insert(o[1], prev);
                        remove.insert((bi, ii));
                    }
                } else {
                    tbl.insert(key.clone(), (o[1], bi, ii));
                    added.push(key);
                }
            }
            stack.push((bi, Some((added, saved))));
            for &c in cfg.children[bi].iter().rev() {
                if cfg.reachable[c] {
                    stack.push((c, None));
                }
            }
        }
        if !alias.is_empty() {
            total_elim += alias.len();
            let mut keep_blocks = blocks;
            for (bi, b) in keep_blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !remove.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
                for iw in &mut b.insts {
                    let op = iw[0] & 0xffff;
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
            }
            let mut out = Vec::new();
            for p in prefix { out.extend_from_slice(&p); }
            for b in keep_blocks {
                out.extend_from_slice(&b.label_words);
                for iw in b.insts { out.extend_from_slice(&iw); }
            }
            out.extend_from_slice(&fn_end);
            fn_out.insert((fstart, fend), out);
        }
    }

    if total_elim == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let mut idx = 0usize;
    while idx < insts.len() {
        if let Some((&(_, fend), words)) = fn_out.iter().find(|&(&(fs, _), _)| fs == idx) {
            out.extend_from_slice(words);
            idx = fend + 1;
        } else {
            let i = insts[idx];
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            idx += 1;
        }
    }
    Some((to_bytes(&out), total_elim))
}
