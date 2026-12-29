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

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

use crate::emitter::guard_spv::{
    Inst, OP_DECORATE, OP_FUNCTION, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, def_id,
    encode, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

#[path = "reg_opt_remat_live.rs"]
mod live;
use live::{BitGrid, Body, LiveScratch, NONE_U32, Node, add, cross_block_map, del, has};

/// Estimated live dwords above which a function is rewritten (the hoist's `DEFAULT_PEAK`).
pub(super) const PEAK: usize = 160;
/// Most blocks a value may be copied into (code size).
const MAX_BLOCKS: usize = 8;
/// Most words of one liveness table (blocks x values / 64): 128 MiB. Larger functions are left alone.
const MAX_SET_WORDS: usize = 1 << 24;

/// GLSL.std.450 operations that cost about one ALU instruction (no transcendentals).
#[inline]
fn cheap_ext(op: u32) -> bool {
    matches!(op, 1..=5 | 8..=10 | 37..=46 | 50 | 73..=75 | 79..=81)
}

#[inline]
fn cheap(op: u32) -> bool {
    matches!(
        op,
        x if x == Op::IAdd as u32
            || x == Op::ISub as u32
            || x == Op::IMul as u32
            || x == Op::SNegate as u32
            || x == Op::Not as u32
            || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::ShiftLeftLogical as u32
            || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32
            || x == Op::BitFieldInsert as u32
            || x == Op::Bitcast as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::FConvert as u32
            || x == Op::ConvertUToF as u32
            || x == Op::ConvertSToF as u32
            || x == Op::ConvertFToU as u32
            || x == Op::ConvertFToS as u32
            || x == Op::CompositeExtract as u32
            || x == Op::Select as u32
            || x == Op::FAdd as u32
            || x == Op::FSub as u32
            || x == Op::FMul as u32
            || x == Op::FNegate as u32
            || x == Op::ExtInst as u32
    )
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
    val: u32,
    node: usize,
    first: Vec<usize>,
}

struct FnBody {
    body: Body,
    cands: Vec<Candidate>,
    ids: Vec<u32>,
    gmap: Vec<u32>,
    gvals: Vec<u32>,
}

fn body_of(w: &[u32], insts: &[Inst], g: &Globals, bound: usize) -> Option<FnBody> {
    // Dense numbering of priced values.
    let mut index = vec![NONE_U32; bound];
    let mut ids: Vec<u32> = Vec::new();
    let mut cost: Vec<usize> = Vec::new();
    let mut vars = vec![false; bound];
    let mut is_var_val: Vec<bool> = Vec::new();
    for &inst in insts {
        let o = ops_of(w, inst);
        let (priced, is_var) = if inst.op == Op::Variable as u32 {
            if (o[1] as usize) < bound {
                vars[o[1] as usize] = true;
            }
            (Some((o[1], g.var_words.get(&o[0]).copied().unwrap_or(0))), true)
        } else {
            (
                def_id(w, inst)
                    .filter(|&id| o.len() >= 2 && o[1] == id)
                    .map(|id| (id, g.words.get(&o[0]).copied().unwrap_or(0))),
                false,
            )
        };
        if let Some((id, n)) = priced
            && n > 0
            && (id as usize) < bound
        {
            index[id as usize] = cost.len() as u32;
            ids.push(id);
            cost.push(n);
            is_var_val.push(is_var);
        }
    }
    let nvals = cost.len();
    let get_idx = |id: u32| -> Option<u32> {
        let v = *index.get(id as usize)?;
        (v != NONE_U32).then_some(v)
    };

    let mut nodes: Vec<Node> = Vec::with_capacity(insts.len());
    let mut uses_pool: Vec<u32> = Vec::with_capacity(insts.len() * 2);
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut labels: HashMap<u32, usize> = HashMap::default();
    let mut block_of: Vec<usize> = Vec::with_capacity(insts.len());
    let mut blocked = vec![false; nvals];
    let mut phis: Vec<(u32, u32)> = Vec::new();
    let mut scratch: Vec<u32> = Vec::with_capacity(16);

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
        let mut def = def_id(w, inst).filter(|&id| o.len() >= 2 && o[1] == id).and_then(get_idx);
        let use_start = uses_pool.len() as u32;
        if inst.op == Op::Phi as u32 {
            for pair in o.get(2..)?.as_chunks::<2>().0.iter() {
                if let Some(v) = get_idx(pair[0]) {
                    phis.push((v, pair[1]));
                    blocked[v as usize] = true;
                }
            }
        } else if inst.op != Op::Variable as u32 {
            scratch.clear();
            scratch.extend_from_slice(o);
            let known = rewrite_values(inst.op, &mut scratch, |id| {
                if let Some(v) = get_idx(id) {
                    uses_pool.push(v);
                }
                id
            });
            if !known {
                let skip = if def_id(w, inst).is_some() { 2 } else { 0 };
                for &id in o.iter().skip(skip) {
                    if let Some(v) = get_idx(id) {
                        blocked[v as usize] = true;
                    }
                }
            }
            if inst.op == Op::Store as u32 && (o[0] as usize) < bound && vars[o[0] as usize] {
                def = get_idx(o[0]);
                if let Some(d) = def {
                    let s = use_start as usize;
                    let mut write = s;
                    for read in s..uses_pool.len() {
                        let u = uses_pool[read];
                        if u != d {
                            uses_pool[write] = u;
                            write += 1;
                        }
                    }
                    uses_pool.truncate(write);
                }
            }
        }
        let use_len = uses_pool.len() as u32 - use_start;
        block_of.push(blocks.len() - 1);
        nodes.push(Node { at: inst.at, def, use_start, use_len });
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
        match op {
            x if x == Op::Branch as u32 => {
                if let Some(&t) = labels.get(&o[0]) {
                    succ[b].push(t);
                }
            }
            x if x == Op::BranchConditional as u32 => {
                for &lbl in &[o[1], o[2]] {
                    if let Some(&t) = labels.get(&lbl) {
                        succ[b].push(t);
                    }
                }
            }
            OP_SWITCH => {
                if let Some(&t) = labels.get(&o[1]) {
                    succ[b].push(t);
                }
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    if let Some(&t) = labels.get(&pair[1]) {
                        succ[b].push(t);
                    }
                }
            }
            _ => {}
        }
    }
    let mut phi_out = vec![Vec::new(); blocks.len()];
    for (v, pred) in phis {
        phi_out[*labels.get(&pred)?].push(v);
    }

    let mut cand_of = vec![NONE_U32; nvals];
    let mut cands: Vec<Candidate> = Vec::new();
    for (k, node) in nodes.iter().enumerate() {
        let Some(d) = node.def else { continue };
        let at = node.at;
        let (op, len) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        let o = &w[at + 1..at + len];
        let ext_ok = op != Op::ExtInst as u32 || (o.len() >= 4 && o[2] == g.glsl && cheap_ext(o[3]));
        if cheap(op) && ext_ok && !blocked[d as usize] && !g.pinned.contains(&ids[d as usize]) {
            cand_of[d as usize] = cands.len() as u32;
            cands.push(Candidate { val: d, node: k, first: Vec::new() });
        }
    }
    for (k, node) in nodes.iter().enumerate() {
        let s = node.use_start as usize;
        for &u in &uses_pool[s..s + node.use_len as usize] {
            let ci = cand_of[u as usize];
            if ci != NONE_U32 {
                let c = &mut cands[ci as usize];
                if c.first.last().is_none_or(|&f| block_of[f] != block_of[k]) {
                    c.first.push(k);
                }
            }
        }
    }
    cands.retain(|c| {
        !c.first.is_empty() && c.first.len() <= MAX_BLOCKS && c.first.iter().any(|&f| block_of[f] != block_of[c.node])
    });
    let body = Body::new(nodes, uses_pool, blocks, block_of, &succ, &phi_out, cost);
    let (gmap, gvals) = cross_block_map(&body, &is_var_val, &phi_out);
    Some(FnBody { body, cands, ids, gmap, gvals })
}

/// The candidate indices to copy: each operand of one is live at every insertion point through
/// instructions that stay, and is itself not copied. Uses a compact bitset restricted strictly to
/// the distinct operand values of `cands`.
fn choose(body: &Body, cands: &[Candidate]) -> Vec<usize> {
    let nvals = body.cost.len();
    let nc = cands.len();

    // Restrict liveness strictly to operands referenced by `cands` (typically 20-60x fewer bits!).
    let mut qmap = vec![NONE_U32; nvals];
    let mut nquery = 0u32;
    for c in cands {
        for &x in body.node_uses(&body.nodes[c.node]) {
            if qmap[x as usize] == NONE_U32 {
                qmap[x as usize] = nquery;
                nquery += 1;
            }
        }
    }
    let qwords = (nquery as usize).div_ceil(64);
    let mut live_out = BitGrid::new(body.blocks.len(), qwords);
    let mut scratch = LiveScratch::new(body.blocks.len(), qwords);

    let mut moving = vec![false; nvals];
    let mut moving_u8 = vec![0u8; nvals];
    let mut pool = vec![true; nc];
    let mut bad = vec![false; nc];
    let mut bad_u8 = vec![0u8; nc];
    let mut next = vec![false; nc];
    let mut val_to_cand = vec![NONE_U32; nvals];
    let mut cand_node = Vec::with_capacity(nc);
    for (ci, c) in cands.iter().enumerate() {
        val_to_cand[c.val as usize] = ci as u32;
        cand_node.push(c.node as u32);
    }

    // Flat intrusive linked list for `wanted[node_idx] -> list of cand indices`.
    let nn = body.nodes.len();
    let mut head = vec![NONE_U32; nn];
    let total_first: usize = cands.iter().map(|c| c.first.len()).sum();
    let mut list_cand = Vec::with_capacity(total_first);
    let mut list_next = Vec::with_capacity(total_first);

    // Order candidates ascending by `val` once (matches `order.sort_unstable()`).
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_unstable_by_key(|&ci| cands[ci].val);

    let use_v8 = victory_blood::spirv_opt_v8::enabled();
    loop {
        body.live_out_mapped_u8(&qmap, &moving, &moving_u8, &mut live_out, &mut scratch);

        head.fill(NONE_U32);
        list_cand.clear();
        list_next.clear();
        for (ci, c) in cands.iter().enumerate() {
            if !pool[ci] { continue; }
            for &f in &c.first {
                let idx = list_cand.len() as u32;
                list_cand.push(ci as u32);
                list_next.push(head[f]);
                head[f] = idx;
            }
        }

        if use_v8
            && victory_blood::spirv_opt_v8::remat_choose_scan(
                body.blocks.len(), qwords, nvals, nn, nc,
                &body.blk_start, &body.blk_end,
                &body.node_def, &body.node_use_off, &body.node_use_len, &body.uses_pool,
                &qmap, &moving_u8, live_out.data(),
                &head, &list_cand, &list_next, &cand_node,
                &mut scratch.live, &mut bad_u8,
            )
        {
            for ci in 0..nc { bad[ci] = bad_u8[ci] != 0; }
        } else {
            bad.fill(false);
            let live = &mut scratch.live;
            for (b, &(first, end)) in body.blocks.iter().enumerate() {
                live.copy_from_slice(live_out.row(b));
                for k in (first..end).rev() {
                    let node = &body.nodes[k];
                    if let Some(d) = node.def {
                        let md = qmap[d as usize];
                        if md != NONE_U32 { del(live, md); }
                    }
                    if !node.def.is_some_and(|d| moving[d as usize]) {
                        for &u in body.node_uses(node) {
                            let mu = qmap[u as usize];
                            if mu != NONE_U32 { add(live, mu); }
                        }
                    }
                    let mut cur = head[k];
                    while cur != NONE_U32 {
                        let ci = list_cand[cur as usize] as usize;
                        if !bad[ci] {
                            let def_node = &body.nodes[cands[ci].node];
                            if body.node_uses(def_node).iter().any(|&x| !has(live, qmap[x as usize])) {
                                bad[ci] = true;
                            }
                        }
                        cur = list_next[cur as usize];
                    }
                }
            }
        }

        for ci in 0..nc {
            next[ci] = pool[ci] && !bad[ci];
        }
        // A copied value is no one's operand: drop the operand, keep the user.
        for &ci in &order {
            if next[ci] {
                for &x in body.node_uses(&body.nodes[cands[ci].node]) {
                    let xci = val_to_cand[x as usize];
                    if xci != NONE_U32 { next[xci as usize] = false; }
                }
            }
        }
        if cands.iter().enumerate().all(|(ci, c)| next[ci] == moving[c.val as usize]) {
            return (0..nc).filter(|&ci| moving[cands[ci].val as usize]).collect();
        }
        for (ci, c) in cands.iter().enumerate() {
            moving[c.val as usize] = next[ci];
            moving_u8[c.val as usize] = u8::from(next[ci]);
            pool[ci] = next[ci];
        }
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
    let orig_bound = (w[3] as usize).max(1) + 1;
    let mut bound = w[3];
    // By word offset: instructions to put before, and the ones to drop.
    let mut insert: HashMap<usize, Vec<u32>> = HashMap::default();
    let mut dead: HashSet<usize> = HashSet::default();
    let mut gone = vec![false; orig_bound];
    let mut any_gone = false;
    let mut decorate: Vec<u32> = Vec::new();

    for (fs, fe) in find_functions(&insts) {
        let Some(FnBody { body, mut cands, ids, gmap, gvals }) =
            body_of(&w, &insts[fs..=fe], &g, orig_bound)
        else {
            continue;
        };
        if body.blocks.len() * body.cost.len().div_ceil(64) > MAX_SET_WORDS {
            continue;
        }
        let gwords = gvals.len().div_ceil(64);
        let mut live_out = BitGrid::new(body.blocks.len(), gwords);
        let mut scratch = LiveScratch::new(body.blocks.len(), gwords);
        let no_moving = vec![false; body.cost.len()];
        body.live_out_mapped(&gmap, &no_moving, &mut live_out, &mut scratch);
        let peaks = body.peaks_mapped(&gmap, &gvals, &live_out, &mut scratch.live);
        if peaks.iter().all(|&p| p <= peak) {
            continue;
        }
        // Only values that are live somewhere the pressure is high.
        let mut hot = vec![0u64; gwords];
        for (b, &p) in peaks.iter().enumerate() {
            if p > peak {
                hot.iter_mut().zip(live_out.row(b)).for_each(|(a, x)| *a |= x);
            }
        }
        cands.retain(|c| {
            let mg = gmap[c.val as usize];
            mg != NONE_U32 && has(&hot, mg)
        });
        if cands.is_empty() {
            continue;
        }
        drop(live_out);
        drop(scratch);
        let mut moving = choose(&body, &cands);
        // Definition order, so that new ids do not depend on hashing.
        moving.sort_unstable_by_key(|&ci| cands[ci].node);

        // Block -> old id -> its copy there.
        let mut renames: HashMap<usize, HashMap<u32, u32>> = HashMap::default();
        for ci in moving {
            let c = &cands[ci];
            let (id, at) = (ids[c.val as usize], body.nodes[c.node].at);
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
                let entry = insert.entry(before).or_default();
                let start = entry.len();
                entry.extend_from_slice(&w[at..at + len]);
                entry[start + 2] = bound;
                if g.no_contraction.contains(&id) {
                    decorate.extend(encode(OP_DECORATE, &[bound, Decoration::NoContraction as u32]));
                }
                renames.entry(b).or_default().insert(id, bound);
                bound += 1;
            }
            dead.insert(at);
            if (id as usize) < gone.len() {
                gone[id as usize] = true;
            }
            any_gone = true;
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
    if !any_gone {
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
        let annotates_gone = is_id_annotation(inst.op)
            && ops_of(&w, inst)
                .first()
                .is_some_and(|&t| (t as usize) < gone.len() && gone[t as usize]);
        if !dead.contains(&inst.at) && !annotates_gone {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
    }
    Some(to_bytes(&out))
}

#[cfg(test)]
#[path = "tests_reg_opt_remat.rs"]
mod tests;
