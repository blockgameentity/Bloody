//! The entry function's control-flow graph and its post-dominator tools.

use std::collections::HashMap;

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

pub(super) fn is(i: &Instruction, op: Op) -> bool {
    i.op == op as u32
}

pub(super) struct Block {
    pub label: u32,
    /// Instruction range (after the label, up to the next label).
    pub first: usize,
    pub end: usize,
    pub succ: Vec<usize>,
}

pub(super) struct Func<'a> {
    pub ins: Vec<Instruction<'a>>,
    pub blocks: Vec<Block>,
}

impl Func<'_> {
    pub fn n(&self) -> usize {
        self.blocks.len()
    }
}

/// The entry point's function body, split into blocks.
pub(super) fn entry_function<'a>(all: &[Instruction<'a>]) -> Option<Func<'a>> {
    let main = all.iter().find(|i| is(i, Op::EntryPoint))?.operands[1];
    let mut ins = Vec::new();
    let mut inside = false;
    for i in all {
        if is(i, Op::Function) {
            inside = i.operands[1] == main;
        } else if inside {
            ins.push(*i);
            if is(i, Op::FunctionEnd) {
                break;
            }
        }
    }
    let mut blocks: Vec<Block> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in ins.iter().enumerate() {
        if is(i, Op::Label) {
            if let Some(b) = blocks.last_mut() {
                b.end = k;
            }
            at.insert(i.operands[0], blocks.len());
            blocks.push(Block { label: i.operands[0], first: k + 1, end: k, succ: vec![] });
        }
    }
    if let Some(b) = blocks.last_mut() {
        b.end = ins.len();
    }
    for b in &mut blocks {
        let term = ins[b.first..b.end].last()?;
        let labels: Vec<u32> = match term.op {
            x if x == Op::Branch as u32 => vec![term.operands[0]],
            x if x == Op::BranchConditional as u32 => vec![term.operands[1], term.operands[2]],
            x if x == Op::Switch as u32 => {
                let mut v = vec![term.operands[1]];
                v.extend(term.operands[2..].chunks(2).map(|c| c[1]));
                v
            }
            _ => vec![],
        };
        b.succ = labels.iter().filter_map(|l| at.get(l).copied()).collect();
    }
    Some(Func { ins, blocks })
}

/// Immediate post-dominators (Cooper-Harvey-Kennedy on the reverse graph);
/// the virtual exit is `blocks.len()`.
pub(super) fn ipdom(blocks: &[Block]) -> Vec<usize> {
    let n = blocks.len();
    let mut pred: Vec<Vec<usize>> = vec![vec![]; n + 1];
    for (b, blk) in blocks.iter().enumerate() {
        for &s in &blk.succ {
            pred[s].push(b);
        }
        if blk.succ.is_empty() {
            pred[n].push(b);
        }
    }
    let mut order = Vec::new();
    let mut seen = vec![false; n + 1];
    let mut stack = vec![(n, 0usize)];
    seen[n] = true;
    while let Some((x, k)) = stack.pop() {
        if k < pred[x].len() {
            stack.push((x, k + 1));
            let y = pred[x][k];
            if !seen[y] {
                seen[y] = true;
                stack.push((y, 0));
            }
        } else {
            order.push(x);
        }
    }
    let mut num = vec![usize::MAX; n + 1];
    for (k, &x) in order.iter().enumerate() {
        num[x] = k;
    }
    let mut idom = vec![usize::MAX; n + 1];
    idom[n] = n;
    let next = |x: usize| -> Vec<usize> {
        let mut v = blocks[x].succ.clone();
        if v.is_empty() {
            v.push(n);
        }
        v
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &x in order.iter().rev().filter(|&&x| x != n) {
            let mut new = usize::MAX;
            for p in next(x) {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut a, mut b) = (p, new);
                    while a != b {
                        while num[a] < num[b] {
                            a = idom[a];
                        }
                        while num[b] < num[a] {
                            b = idom[b];
                        }
                    }
                    a
                };
            }
            if new != idom[x] {
                idom[x] = new;
                changed = true;
            }
        }
    }
    (0..n).map(|b| if idom[b] == usize::MAX { n } else { idom[b] }).collect()
}

/// Blocks control dependent on a branch block in `divergent`.
pub(super) fn control_dependent(blocks: &[Block], ip: &[usize], divergent: &[bool]) -> Vec<bool> {
    let n = blocks.len();
    let mut out = vec![false; n];
    for x in (0..n).filter(|&x| divergent[x] && blocks[x].succ.len() > 1) {
        for &s in &blocks[x].succ {
            let (mut at, mut steps) = (s, 0);
            while at < n && at != ip[x] && steps <= n {
                out[at] = true;
                at = ip[at];
                steps += 1;
            }
        }
    }
    out
}

/// Blocks reachable from the entry without entering `stop`.
pub(super) fn reach_without(blocks: &[Block], stop: usize) -> Vec<bool> {
    let mut seen = vec![false; blocks.len()];
    let mut q = vec![0usize];
    while let Some(x) = q.pop() {
        if x != stop && !std::mem::replace(&mut seen[x], true) {
            q.extend(&blocks[x].succ);
        }
    }
    seen
}
