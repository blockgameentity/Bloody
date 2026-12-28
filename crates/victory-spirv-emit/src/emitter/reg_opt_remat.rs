//! Recomputes cheap values next to their uses in functions under register pressure.
//!
//! A pure ALU result `v` whose operands stay alive anyway holds a register of its own from its
//! definition to its last use. A copy of the instruction before the first use in each using block
//! needs that register only there. An operand must already be live at every insertion point
//! through an instruction that does not move, so **no program point gains a live value**: the pass
//! can only lower pressure. It runs on functions whose estimated peak is above [`PEAK`] dwords and
//! leaves every other module byte-identical.
//!
//! The estimate is this module's own (SSA values and `Function` variables, bools free), not a
//! driver register count, and a driver may merge the copies again.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

use crate::emitter::guard_spv::{
    Inst, OP_DECORATE, OP_FUNCTION, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, def_id,
    encode, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

#[path = "reg_opt_remat_live.rs"]
mod live;
use live::{Body, Node, add, del, has};

/// Estimated live dwords above which a function is rewritten (the hoist's `DEFAULT_PEAK`).
pub(super) const PEAK: usize = 160;
/// Most blocks a value may be copied into (code size).
const MAX_BLOCKS: usize = 8;
/// Most words of one liveness table (blocks x values / 64): 128 MiB. Larger functions are left alone.
const MAX_SET_WORDS: usize = 1 << 24;

/// GLSL.std.450 operations that cost about one ALU instruction (no transcendentals).
fn cheap_ext(op: u32) -> bool {
    matches!(op, 1..=5 | 8..=10 | 37..=46 | 50 | 73..=75 | 79..=81)
}

fn cheap(op: u32) -> bool {
    [
        Op::IAdd,
        Op::ISub,
        Op::IMul,
        Op::SNegate,
        Op::Not,
        Op::BitwiseAnd,
        Op::BitwiseOr,
        Op::BitwiseXor,
        Op::ShiftLeftLogical,
        Op::ShiftRightLogical,
        Op::ShiftRightArithmetic,
        Op::BitFieldUExtract,
        Op::BitFieldSExtract,
        Op::BitFieldInsert,
        Op::Bitcast,
        Op::UConvert,
        Op::SConvert,
        Op::FConvert,
        Op::ConvertUToF,
        Op::ConvertSToF,
        Op::ConvertFToU,
        Op::ConvertFToS,
        Op::CompositeExtract,
        Op::Select,
        Op::FAdd,
        Op::FSub,
        Op::FMul,
        Op::FNegate,
        Op::ExtInst,
    ]
    .iter()
    .any(|&c| c as u32 == op)
}

#[derive(Default)]
struct Globals {
    /// Dwords of a value of each type id.
    words: HashMap<u32, usize>,
    /// `Function` pointer type id -> dwords of the variable.
    var_words: HashMap<u32, usize>,
    glsl: u32,
    /// Results that carry `NoContraction` and nothing else.
    no_contraction: HashSet<u32>,
    /// Results with any other decoration: never copied.
    pinned: HashSet<u32>,
}

fn globals(w: &[u32], insts: &[Inst]) -> Globals {
    let mut g = Globals::default();
    for &inst in insts {
        let o = ops_of(w, inst);
        match inst.op {
            OP_FUNCTION => break,
            x if x == Op::ExtInstImport as u32 && o.len() >= 2 => {
                if o[1] == u32::from_le_bytes(*b"GLSL") {
                    g.glsl = o[0];
                }
            }
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::NoContraction as u32 {
                    g.no_contraction.insert(o[0]);
                } else {
                    g.pinned.insert(o[0]);
                }
            }
            x if x == Op::TypeInt as u32 || x == Op::TypeFloat as u32 => {
                g.words.insert(o[0], (o[1] as usize).div_ceil(32));
            }
            x if x == Op::TypeVector as u32 => {
                let e = g.words.get(&o[1]).copied().unwrap_or(0);
                g.words.insert(o[0], e * o[2] as usize);
            }
            x if x == Op::TypeStruct as u32 => {
                let n = o[1..].iter().map(|m| g.words.get(m).copied().unwrap_or(0)).sum();
                g.words.insert(o[0], n);
            }
            x if x == Op::TypePointer as u32 && o.len() >= 3 => {
                if o[1] == StorageClass::PhysicalStorageBuffer as u32 {
                    g.words.insert(o[0], 2);
                } else if o[1] == StorageClass::Function as u32 {
                    g.var_words.insert(o[0], g.words.get(&o[2]).copied().unwrap_or(1));
                }
            }
            _ => {}
        }
    }
    g
}

/// A value that may be copied: where it is defined and the node of its first use per block.
struct Candidate {
    node: usize,
    first: Vec<usize>,
}

fn body_of(w: &[u32], insts: &[Inst], g: &Globals) -> Option<(Body, HashMap<u32, Candidate>, Vec<u32>)> {
    // Number the priced values.
    let mut index: HashMap<u32, u32> = HashMap::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut cost: Vec<usize> = Vec::new();
    let mut vars: HashSet<u32> = HashSet::new();
    for &inst in insts {
        let o = ops_of(w, inst);
        let priced = if inst.op == Op::Variable as u32 {
            vars.insert(o[1]);
            Some((o[1], g.var_words.get(&o[0]).copied().unwrap_or(0)))
        } else {
            def_id(w, inst)
                .filter(|&id| o.len() >= 2 && o[1] == id)
                .map(|id| (id, g.words.get(&o[0]).copied().unwrap_or(0)))
        };
        if let Some((id, n)) = priced
            && n > 0
        {
            index.insert(id, cost.len() as u32);
            ids.push(id);
            cost.push(n);
        }
    }

    let mut nodes = Vec::new();
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut labels: HashMap<u32, usize> = HashMap::new();
    let mut block_of = Vec::new();
    // Ids read where this pass cannot rewrite them.
    let mut blocked: HashSet<u32> = HashSet::new();
    let mut phis: Vec<(u32, u32)> = Vec::new();
    for &inst in insts {
        if inst.op == OP_LABEL {
            labels.insert(ops_of(w, inst)[0], blocks.len());
            blocks.push((nodes.len(), nodes.len()));
            continue;
        }
        if blocks.is_empty() {
            continue;
        }
        let o = ops_of(w, inst);
        let mut def = def_id(w, inst).filter(|&id| o.len() >= 2 && o[1] == id).and_then(|id| index.get(&id).copied());
        let mut uses = Vec::new();
        if inst.op == Op::Phi as u32 {
            for pair in o.get(2..)?.as_chunks::<2>().0.iter() {
                if let Some(&v) = index.get(&pair[0]) {
                    phis.push((v, pair[1]));
                    blocked.insert(v);
                }
            }
        } else if inst.op != Op::Variable as u32 {
            let mut scratch = o.to_vec();
            let known = rewrite_values(inst.op, &mut scratch, |id| {
                uses.extend(index.get(&id).copied());
                id
            });
            if !known {
                let skip = if def_id(w, inst).is_some() { 2 } else { 0 };
                blocked.extend(o.iter().skip(skip).filter_map(|id| index.get(id).copied()));
            }
            if inst.op == Op::Store as u32 && vars.contains(&o[0]) {
                def = index.get(&o[0]).copied();
                uses.retain(|&u| Some(u) != def);
            }
        }
        block_of.push(blocks.len() - 1);
        nodes.push(Node { at: inst.at, def, uses });
        blocks.last_mut()?.1 = nodes.len();
    }

    let mut succ = vec![Vec::new(); blocks.len()];
    for (b, &(first, end)) in blocks.iter().enumerate() {
        if end == first {
            return None;
        }
        let at = nodes[end - 1].at;
        let (op, len) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        let o = &w[at + 1..at + len];
        let targets: Vec<u32> = match op {
            x if x == Op::Branch as u32 => vec![o[0]],
            x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
            OP_SWITCH => std::iter::once(o[1]).chain(o[2..].as_chunks::<2>().0.iter().map(|p| p[1])).collect(),
            _ => Vec::new(),
        };
        succ[b] = targets.iter().filter_map(|t| labels.get(t).copied()).collect();
    }
    let mut phi_out = vec![Vec::new(); blocks.len()];
    for (v, pred) in phis {
        phi_out[*labels.get(&pred)?].push(v);
    }

    let mut candidates: HashMap<u32, Candidate> = HashMap::new();
    for (k, node) in nodes.iter().enumerate() {
        let Some(d) = node.def else { continue };
        let at = node.at;
        let (op, len) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        let o = &w[at + 1..at + len];
        let ext_ok = op != Op::ExtInst as u32 || (o.len() >= 4 && o[2] == g.glsl && cheap_ext(o[3]));
        if cheap(op) && ext_ok && !blocked.contains(&d) && !g.pinned.contains(&ids[d as usize]) {
            candidates.insert(d, Candidate { node: k, first: Vec::new() });
        }
    }
    for (k, node) in nodes.iter().enumerate() {
        for u in &node.uses {
            if let Some(c) = candidates.get_mut(u)
                && c.first.last().is_none_or(|&f| block_of[f] != block_of[k])
            {
                c.first.push(k);
            }
        }
    }
    candidates.retain(|_, c| {
        !c.first.is_empty() && c.first.len() <= MAX_BLOCKS && c.first.iter().any(|&f| block_of[f] != block_of[c.node])
    });
    let body = Body { nodes, blocks, block_of, succ, phi_out, cost };
    Some((body, candidates, ids))
}

/// The values to copy: each operand of one is live at every insertion point through
/// instructions that stay, and is itself not copied.
fn choose(body: &Body, candidates: &HashMap<u32, Candidate>) -> HashSet<u32> {
    let mut moving = HashSet::new();
    // First round: as if nothing moved. Each later round drops what the moves themselves unsupport.
    let mut pool: HashSet<u32> = candidates.keys().copied().collect();
    loop {
        let live_out = body.live_out(&moving);
        // Live before each first use, block by block, walking backwards once.
        let mut wanted: HashMap<usize, Vec<u32>> = HashMap::new();
        for &v in &pool {
            for &f in &candidates[&v].first {
                wanted.entry(f).or_default().push(v);
            }
        }
        let mut bad: HashSet<u32> = HashSet::new();
        for (b, &(first, end)) in body.blocks.iter().enumerate() {
            let mut live = live_out[b].clone();
            for k in (first..end).rev() {
                let node = &body.nodes[k];
                if let Some(d) = node.def {
                    del(&mut live, d);
                }
                if !node.def.is_some_and(|d| moving.contains(&d)) {
                    node.uses.iter().for_each(|&u| add(&mut live, u));
                }
                for &v in wanted.get(&k).into_iter().flatten() {
                    if body.nodes[candidates[&v].node].uses.iter().any(|&x| !has(&live, x)) {
                        bad.insert(v);
                    }
                }
            }
        }
        let mut next: HashSet<u32> = pool.difference(&bad).copied().collect();
        let mut order: Vec<u32> = next.iter().copied().collect();
        order.sort_unstable();
        // A copied value is no one's operand: drop the operand, keep the user.
        for v in order {
            if next.contains(&v) {
                for x in &body.nodes[candidates[&v].node].uses {
                    next.remove(x);
                }
            }
        }
        if next == moving {
            return moving;
        }
        moving = next.clone();
        pool = next;
    }
}

/// Applies [`run`] in place.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if let Some(out) = run(spirv, PEAK) {
        *spirv = out;
    }
}

/// Rewrites every function whose estimated peak is above `peak`; `None` if nothing moved.
pub(super) fn run(bytes: &[u8], peak: usize) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let g = globals(&w, &insts);
    let mut bound = w[3];
    // By word offset: instructions to put before, and the ones to drop.
    let mut insert: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut dead: HashSet<usize> = HashSet::new();
    let mut gone: HashSet<u32> = HashSet::new();
    let mut decorate: Vec<u32> = Vec::new();

    for (fs, fe) in find_functions(&insts) {
        let Some((body, mut candidates, ids)) = body_of(&w, &insts[fs..=fe], &g) else { continue };
        if body.blocks.len() * body.cost.len().div_ceil(64) > MAX_SET_WORDS {
            continue;
        }
        let live_out = body.live_out(&HashSet::new());
        let peaks = body.peaks(&live_out);
        if peaks.iter().all(|&p| p <= peak) {
            continue;
        }
        // Only values that are live somewhere the pressure is high.
        let mut hot = vec![0u64; body.cost.len().div_ceil(64)];
        for (out, &p) in live_out.iter().zip(&peaks) {
            if p > peak {
                hot.iter_mut().zip(out).for_each(|(a, b)| *a |= b);
            }
        }
        candidates.retain(|&v, _| has(&hot, v));
        let mut moving: Vec<u32> = choose(&body, &candidates).into_iter().collect();
        // Definition order, so that new ids do not depend on hashing.
        moving.sort_unstable_by_key(|v| candidates[v].node);

        // Block -> old id -> its copy there.
        let mut renames: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
        for v in moving {
            let c = &candidates[&v];
            let (id, at) = (ids[v as usize], body.nodes[c.node].at);
            let len = (w[at] >> 16) as usize;
            for &f in &c.first {
                let b = body.block_of[f];
                let mut before = body.nodes[f].at;
                if f > body.blocks[b].0 {
                    let prev = body.nodes[f - 1].at;
                    if matches!(w[prev] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
                        before = prev;
                    }
                }
                let mut copy = w[at..at + len].to_vec();
                copy[2] = bound;
                if g.no_contraction.contains(&id) {
                    decorate.extend(encode(OP_DECORATE, &[bound, Decoration::NoContraction as u32]));
                }
                insert.entry(before).or_default().extend(copy);
                renames.entry(b).or_default().insert(id, bound);
                bound += 1;
            }
            dead.insert(at);
            gone.insert(id);
        }
        for (b, map) in renames {
            let (first, end) = body.blocks[b];
            for node in &body.nodes[first..end] {
                let len = (w[node.at] >> 16) as usize;
                let op = w[node.at] & 0xffff;
                if op != Op::Phi as u32 {
                    rewrite_values(op, &mut w[node.at + 1..node.at + len], |x| map.get(&x).copied().unwrap_or(x));
                }
            }
        }
    }
    if gone.is_empty() {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + decorate.len() + insert.values().map(Vec::len).sum::<usize>());
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for &inst in &insts {
        // The new annotations go in front of the first type (opcodes 19..=39), after the old ones.
        if (19..=39).contains(&inst.op) {
            out.append(&mut decorate);
        }
        if let Some(words) = insert.get(&inst.at) {
            out.extend_from_slice(words);
        }
        let annotates_gone = is_id_annotation(inst.op) && ops_of(&w, inst).first().is_some_and(|t| gone.contains(t));
        if !dead.contains(&inst.at) && !annotates_gone {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
    }
    Some(to_bytes(&out))
}

#[cfg(test)]
#[path = "tests_reg_opt_remat.rs"]
mod tests;
