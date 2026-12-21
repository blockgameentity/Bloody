//! `VICTORY_FOLD_CONST_BRANCHES` (default on, `=0` = the old module; translation-keyed): conditional branches whose condition is
//! the literal `true` / `false` become plain branches, and the blocks only they reached are deleted.
//!
//! The emitter and the value numbering leave `OpBranchConditional %true A B` / `%false` behind (a known console
//! scalar compare, a lane flag the structure pass proved): the driver folds them, but they were emitted, inlined into
//! (`inline_expand`, `inline_loops`) and then handed to the driver whole. `CS_ScreenProbes_ActivateRays` (`19f092b5`)
//! holds 8,745 of them in 17,400 branches, and 182k of its 279k `main` instructions sit in blocks that no folded path
//! reaches.
//!
//! The rewrite is exact, not an approximation of the folded graph:
//! * `OpSelectionMerge` of a folded header is dropped with its branch (a merge needs its conditional);
//!   an `OpLoopMerge` stays (a loop header may end in `OpBranch`), unless no back edge survives, then the loop is plain code;
//! * a block no folded edge reaches is deleted, except one a *kept* merge / continue names, which stays as
//!   `OpLabel; OpUnreachable`;
//! * a phi loses the incoming pairs of predecessors that no longer branch to its block;
//! * `OpName` / `OpDecorate` of a deleted id go with it (the validator rejects an unknown target).
//!
//! A value defined in a deleted block cannot be used by a surviving one: that use would need the definition to dominate
//! it, and every path to the user (all of them survive the fold) would have to run through the definition's block.
//! A function with an `OpSwitch` of unknown selector width, or a deleted opcode this crate has no id table for, is
//! left alone. [`settle`] runs the fold, the dead-value sweep and `reg_opt` until the module stops changing (a store
//! forwarded through the new straight line can expose another constant).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

const OP_NAME: u32 = 5;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_DECORATE: u32 = 71;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_UNREACHABLE: u32 = 255;
const OP_DECORATE_ID: u32 = 332;
const OP_DECORATE_STRING: u32 = 5632;
/// Rounds of fold + sweep [`settle`] makes at most.
const ROUNDS: usize = 4;

/// Whether the fold runs (`VICTORY_FOLD_CONST_BRANCHES`, default on; `=0` off).
pub(crate) fn enabled() -> bool {
    std::env::var("VICTORY_FOLD_CONST_BRANCHES").map_or(true, |v| v.trim() != "0")
}

/// Folds, sweeps dead values and re-runs `reg_opt` until a round changes nothing (at most [`ROUNDS`]).
pub(crate) fn settle(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    for _ in 0..ROUNDS {
        let Some(folded) = fold(spirv) else { return };
        *spirv = folded;
        if super::dead_calls::enabled() {
            *spirv = super::dead_calls::run(std::mem::take(spirv));
        }
        super::reg_opt::apply(spirv);
    }
}

#[derive(Clone, Copy)]
struct Inst {
    op: u32,
    at: usize,
    len: usize,
}

/// One basic block of a function: instruction indices `first` (its `OpLabel`) ..= `term`.
struct Block {
    id: u32,
    first: usize,
    term: usize,
}

/// The module with every constant conditional branch folded, or `None` when none exists.
pub(super) fn fold(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut insts = Vec::new();
    let mut at = 5;
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if len == 0 || at + len > w.len() {
            return None;
        }
        insts.push(Inst { op: w[at] & 0xffff, at, len });
        at += len;
    }
    let tru: HashSet<u32> = insts.iter().filter(|i| i.op == OP_CONSTANT_TRUE).map(|i| w[i.at + 2]).collect();
    let fal: HashSet<u32> = insts.iter().filter(|i| i.op == OP_CONSTANT_FALSE).map(|i| w[i.at + 2]).collect();
    let cond = |i: &Inst| -> Option<bool> {
        if i.op != OP_BRANCH_CONDITIONAL {
            return None;
        }
        let c = w[i.at + 1];
        if tru.contains(&c) { Some(true) } else { fal.contains(&c).then_some(false) }
    };
    if !insts.iter().any(|i| cond(i).is_some()) {
        return None;
    }
    let widths = switch_widths(&w, &insts);
    let mut deleted: HashSet<u32> = HashSet::default();
    let mut changed = false;
    let mut body_out: Vec<u32> = Vec::with_capacity(w.len());
    let mut outside: Vec<usize> = Vec::new(); // instruction indices outside functions
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            outside.push(k);
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        let done = Plan::new(&w, &insts, k, end, &cond, &widths).and_then(|p| p.write(&w, &insts, k, end));
        match done {
            Some((text, dead)) => {
                body_out.extend_from_slice(&text);
                deleted.extend(dead);
                changed = true;
            }
            None => copy_range(&w, &insts, k, end + 1, &mut body_out),
        }
        k = end + 1;
    }
    if !changed {
        return None;
    }
    // Header, module-level instructions minus the annotations of deleted ids, then the functions.
    let mut out: Vec<u32> = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for &n in &outside {
        let i = insts[n];
        let target = matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING) && deleted.contains(&w[i.at + 1]);
        if !target {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    out.extend_from_slice(&body_out);
    Some(out.iter().flat_map(|x| x.to_le_bytes()).collect())
}

fn copy_range(w: &[u32], insts: &[Inst], from: usize, to: usize, out: &mut Vec<u32>) {
    for i in &insts[from..to] {
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
}

/// Width in bits of every value of an integer type (for the literal width of an `OpSwitch`; empty without one).
fn switch_widths(w: &[u32], insts: &[Inst]) -> HashMap<u32, u32> {
    if !insts.iter().any(|i| i.op == OP_SWITCH) {
        return HashMap::default();
    }
    let int_width: HashMap<u32, u32> = insts.iter().filter(|i| i.op == OP_TYPE_INT).map(|i| (w[i.at + 1], w[i.at + 2])).collect();
    let mut out = HashMap::default();
    for i in insts {
        if let Some(Some(1)) = defined_id_index(i.op as u16)
            && i.len >= 3
            && let Some(&bits) = int_width.get(&w[i.at + 1])
        {
            out.insert(w[i.at + 2], bits);
        }
    }
    out
}

/// What folding one function does: its blocks, which survive, which terminators fold, which loops lose their merge.
struct Plan {
    blocks: Vec<Block>,
    reach: Vec<bool>,
    /// `Some(live target)` for a folded terminator.
    folded: Vec<Option<u32>>,
    drop_loop: Vec<bool>,
    stub: Vec<bool>,
    /// The blocks that still branch to a block id.
    preds: HashMap<u32, HashSet<u32>>,
}

impl Plan {
    /// `None`: nothing to fold in the function, or it cannot be folded safely.
    fn new(
        w: &[u32],
        insts: &[Inst],
        func: usize,
        end: usize,
        cond: &dyn Fn(&Inst) -> Option<bool>,
        widths: &HashMap<u32, u32>,
    ) -> Option<Self> {
        let body = (func..end).find(|&j| insts[j].op == OP_LABEL)?;
        let mut blocks: Vec<Block> = Vec::new();
        for j in body..end {
            if insts[j].op == OP_LABEL {
                blocks.push(Block { id: w[insts[j].at + 1], first: j, term: j });
            }
            blocks.last_mut()?.term = j;
        }
        if !blocks.iter().any(|b| cond(&insts[b.term]).is_some()) {
            return None;
        }
        let index: HashMap<u32, usize> = blocks.iter().enumerate().map(|(n, b)| (b.id, n)).collect();
        // Reachability over the folded edges.
        let mut reach = vec![false; blocks.len()];
        let mut edges: Vec<Vec<u32>> = vec![Vec::new(); blocks.len()];
        let mut stack = vec![0usize];
        reach[0] = true;
        while let Some(n) = stack.pop() {
            let t = &insts[blocks[n].term];
            let s = successors(w, t, cond(t), widths)?;
            for id in &s {
                let &m = index.get(id)?;
                if !reach[m] {
                    reach[m] = true;
                    stack.push(m);
                }
            }
            edges[n] = s;
        }
        let mut folded: Vec<Option<u32>> = vec![None; blocks.len()];
        for (n, b) in blocks.iter().enumerate() {
            let t = &insts[b.term];
            if reach[n] && let Some(c) = cond(t) {
                folded[n] = Some(w[t.at + if c { 2 } else { 3 }]);
            }
        }
        if folded.iter().all(Option::is_none) {
            return None;
        }
        // A loop without a surviving back edge (a source at or after its header) is plain code.
        let mut drop_loop = vec![false; blocks.len()];
        for (n, b) in blocks.iter().enumerate() {
            if reach[n] && b.term > b.first && insts[b.term - 1].op == OP_LOOP_MERGE {
                drop_loop[n] = !(n..blocks.len()).any(|m| reach[m] && edges[m].contains(&b.id));
            }
        }
        // The merge and continue blocks a kept header names must exist.
        let mut stub = vec![false; blocks.len()];
        for (n, b) in blocks.iter().enumerate() {
            if !reach[n] || b.term == b.first {
                continue;
            }
            let m = &insts[b.term - 1];
            let named: &[usize] = match m.op {
                OP_SELECTION_MERGE if folded[n].is_none() => &[1],
                OP_LOOP_MERGE if !drop_loop[n] => &[1, 2],
                _ => &[],
            };
            for &o in named {
                if let Some(&t) = index.get(&w[m.at + o])
                    && !reach[t]
                {
                    stub[t] = true;
                }
            }
        }
        let mut preds: HashMap<u32, HashSet<u32>> = HashMap::default();
        for (n, b) in blocks.iter().enumerate() {
            if reach[n] {
                for &t in &edges[n] {
                    preds.entry(t).or_default().insert(b.id);
                }
            }
        }
        Some(Plan { blocks, reach, folded, drop_loop, stub, preds })
    }

    /// The function `func..=end` rewritten, and the ids it defined and no longer does; `None` for an opcode unknown to the
    /// id table in a deleted block, or a phi left without a predecessor.
    fn write(&self, w: &[u32], insts: &[Inst], func: usize, end: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        let mut out = Vec::new();
        let mut dead = Vec::new();
        copy_range(w, insts, func, self.blocks[0].first, &mut out);
        for (n, b) in self.blocks.iter().enumerate() {
            if !self.reach[n] {
                for j in b.first..=b.term {
                    if self.stub[n] && j == b.first {
                        continue;
                    }
                    if let Some(o) = defined_id_index(insts[j].op as u16)? {
                        dead.push(w[insts[j].at + 1 + o]);
                    }
                }
                if self.stub[n] {
                    let label = insts[b.first];
                    out.extend_from_slice(&[w[label.at], w[label.at + 1], (1u32 << 16) | OP_UNREACHABLE]);
                }
                continue;
            }
            for j in b.first..=b.term {
                let i = insts[j];
                let before_term = j + 1 == b.term;
                if before_term
                    && ((i.op == OP_SELECTION_MERGE && self.folded[n].is_some()) || (i.op == OP_LOOP_MERGE && self.drop_loop[n]))
                {
                    continue;
                }
                if j == b.term && let Some(live) = self.folded[n] {
                    out.extend_from_slice(&[(2u32 << 16) | OP_BRANCH, live]);
                } else if i.op == OP_PHI {
                    let live = self.preds.get(&b.id);
                    let ops = &w[i.at + 1..i.at + i.len];
                    let kept: Vec<&[u32]> = ops[2..].chunks_exact(2).filter(|p| live.is_some_and(|s| s.contains(&p[1]))).collect();
                    if kept.is_empty() {
                        return None;
                    }
                    out.push((((3 + kept.len() * 2) as u32) << 16) | OP_PHI);
                    out.extend_from_slice(&ops[..2]);
                    kept.iter().for_each(|p| out.extend_from_slice(p));
                } else {
                    out.extend_from_slice(&w[i.at..i.at + i.len]);
                }
            }
        }
        copy_range(w, insts, end, end + 1, &mut out);
        Some((out, dead))
    }
}

/// The block ids a terminator branches to, a constant condition folded; `None` for a switch of unknown literal width.
fn successors(w: &[u32], t: &Inst, folded: Option<bool>, widths: &HashMap<u32, u32>) -> Option<Vec<u32>> {
    let o = &w[t.at + 1..t.at + t.len];
    Some(match t.op {
        OP_BRANCH => vec![o[0]],
        OP_BRANCH_CONDITIONAL => match folded {
            Some(true) => vec![o[1]],
            Some(false) => vec![o[2]],
            None => vec![o[1], o[2]],
        },
        OP_SWITCH => {
            let lits = (*widths.get(&o[0])? as usize).div_ceil(32);
            let mut v = vec![o[1]];
            v.extend(o[2..].chunks(lits + 1).filter(|c| c.len() == lits + 1).map(|c| c[lits]));
            v
        }
        _ => Vec::new(),
    })
}
