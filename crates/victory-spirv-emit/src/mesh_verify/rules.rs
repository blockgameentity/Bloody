//! The rules of [`super`], checked against the entry function.

use std::collections::HashMap;

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

use super::graph::{Func, control_dependent, ipdom, is, reach_without};
use super::taint::{Module, OUTPUT, PRIM_INDICES, Taint};
use super::Verdict;

const UMIN: u32 = 38;
/// Loop bounds above this are not bounds (the default is 65,535).
const MAX_BOUND: u32 = 1 << 20;

pub(super) fn def<'a>(m: &Module<'a>, id: u32) -> Option<Instruction<'a>> {
    m.def.get(&id).copied()
}

pub(super) fn const_of(m: &Module, id: u32) -> Option<u32> {
    m.consts.get(&id).copied()
}

/// Does any value feeding `id` (not through memory) satisfy `pred`?
fn tree_has(m: &Module, id: u32, depth: u32, pred: &dyn Fn(&Module, &Instruction) -> bool) -> bool {
    let Some(i) = def(m, id) else { return false };
    if pred(m, &i) {
        return true;
    }
    if depth == 0 || is(&i, Op::Load) || is(&i, Op::Phi) {
        return false;
    }
    let skip = if is(&i, Op::ExtInst) { 4 } else { 2 };
    i.operands()[skip.min(i.operands().len())..]
        .iter()
        .any(|&o| tree_has(m, o, depth - 1, pred))
}

/// `id` is a constant `<= lim`, or `min(x, const <= lim)` in either of the
/// emitter's shapes (`select(ugt(x, c), c, x)`, `UMin`).
fn clamped(m: &Module, id: u32, lim: u32, depth: u32) -> bool {
    if let Some(c) = const_of(m, id) {
        return c <= lim;
    }
    let Some(i) = def(m, id) else { return false };
    let o = i.operands();
    match i.op {
        x if x == Op::Select as u32 => {
            const_of(m, o[3]).is_some_and(|c| c <= lim)
                && def(m, o[2]).is_some_and(|c| {
                    c.op == Op::UGreaterThan as u32 && c.operands()[3] == o[3] && c.operands()[2] == o[4]
                })
                || (depth > 0 && clamped(m, o[3], lim, depth - 1) && clamped(m, o[4], lim, depth - 1))
        }
        x if x == Op::ExtInst as u32 && o[3] == UMIN => {
            o[4..].iter().any(|&a| const_of(m, a).is_some_and(|c| c <= lim))
        }
        124 | 83 => depth > 0 && clamped(m, o[2], lim, depth - 1),
        _ => false,
    }
}

/// `L` in `x > L ? L : x` is below the vertex count: a constant, or `count - 1`
/// of the `mesh_sync` count.
fn last_vertex_ok(m: &Module, id: u32, max_v: u32) -> bool {
    if let Some(c) = const_of(m, id) {
        return c < max_v;
    }
    def(m, id).is_some_and(|i| {
        let o = i.operands();
        i.op == Op::ISub as u32
            && const_of(m, o[3]) == Some(1)
            && def(m, o[2]).is_some_and(|l| is(&l, Op::Load) && sync_ptr(m, l.operands()[2]))
    })
}

fn sync_ptr(m: &Module, ptr: u32) -> bool {
    m.base.get(&ptr).is_some_and(|b| m.sync.contains(b))
}

/// The slot index of an access chain into `mesh_sync`.
fn sync_slot(m: &Module, ptr: u32) -> Option<u32> {
    let i = def(m, ptr)?;
    (sync_ptr(m, ptr) && i.operands().len() > 3).then(|| const_of(m, i.operands()[3]))?
}

/// A primitive-index store value: three components, each clamped to the last
/// vertex and zeroed when null, or the constant 0: the one index below every count (the store's guard
/// asks for a count above 0). The late SSA fold leaves it of the default primitive, `0 > last ? last : 0`.
fn prim_value_ok(m: &Module, val: u32, max_v: u32) -> bool {
    let Some(c) = def(m, val) else { return false };
    if c.op != Op::CompositeConstruct as u32 {
        return false;
    }
    c.operands()[2..].iter().all(|&e| {
        if const_of(m, e) == Some(0) {
            return true;
        }
        let Some(nul) = def(m, e) else { return false };
        let o = nul.operands();
        if !is(&nul, Op::Select) || const_of(m, o[3]) != Some(0) {
            return false;
        }
        let Some(inner) = def(m, o[4]) else { return false };
        let q = inner.operands();
        is(&inner, Op::Select)
            && def(m, q[2]).is_some_and(|g| {
                g.op == Op::UGreaterThan as u32 && g.operands()[3] == q[3] && g.operands()[2] == q[4]
            })
            && last_vertex_ok(m, q[3], max_v)
    })
}

pub(super) fn run(
    m: &Module,
    f: &Func,
    t: &Taint,
    allocs: usize,
    (max_v, max_p): (u32, u32),
    v: &mut Verdict,
) {
    let n = f.n();
    let ip = ipdom(&f.blocks);
    let mut sets = Vec::new();
    let mut stores = Vec::new();
    let mut barriers = Vec::new();
    let mut loops = Vec::new();
    let mut count_stores: Vec<(usize, usize)> = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        #[allow(clippy::needless_range_loop)] for k in blk.first..blk.end {
            let i = &f.ins[k];
            let o = i.operands();
            match i.op {
                x if x == Op::SetMeshOutputsEXT as u32 => sets.push((b, k)),
                x if x == Op::ControlBarrier as u32 => barriers.push(b),
                x if x == Op::LoopMerge as u32 => loops.push(b),
                x if x == Op::Store as u32 => {
                    if m.base.get(&o[0]).and_then(|b| m.class.get(b)) == Some(&OUTPUT) {
                        stores.push((b, k));
                    } else if let Some(slot) = sync_slot(m, o[0])
                        && slot < 2
                        && { count_stores.push((b, k)); true }
                        && !clamped(m, o[1], if slot == 0 { max_v } else { max_p }, 4)
                    {
                        v.add("count_unclamped", format!("store to mesh_sync[{slot}]"));
                    }
                }
                _ => {}
            }
        }
    }
    v.barriers = barriers.len();
    v.loops = loops.len();
    // 1. The allocation.
    if allocs != sets.len() {
        v.add("alloc_outside_entry", format!("{allocs} in the module, {} in main", sets.len()));
    }
    if let [(ab, ak)] = sets[..] {
        let mut on_cycle = false;
        {
            let mut seen = vec![false; n];
            let mut q = f.blocks[ab].succ.clone();
            while let Some(x) = q.pop() {
                if x == ab {
                    on_cycle = true;
                    break;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    q.extend(&f.blocks[x].succ);
                }
            }
        }
        v.machine = on_cycle;
        let before = reach_without(&f.blocks, ab);
        if !on_cycle {
            if (0..n).any(|b| before[b] && f.blocks[b].succ.is_empty()) {
                v.add("alloc_skipped", "a path to the end bypasses the alloc");
            }
            for &(b, k) in &stores {
                if (b == ab && k < ak) || (b != ab && before[b]) {
                    v.add("alloc_store_before", format!("output store in block {b}"));
                }
            }
        }
        let sync_loads = f.ins[ak].operands().iter().take(2).all(|&id| {
            def(m, id).is_some_and(|l| is(&l, Op::Load) && sync_ptr(m, l.operands()[2]))
        });
        if !on_cycle && sync_loads && !counts_published(m, f, ab, ak, &count_stores) {
            v.add("alloc_count_race", "no barrier between the last count store and the alloc");
        }
        if t.ctrl[ab] {
            v.add("alloc_divergent", format!("alloc block {ab} is control dependent on a lane-dependent branch"));
        }
        let o = f.ins[ak].operands();
        for (slot, lim) in [(0, max_v), (1, max_p)] {
            let id = o[slot];
            let from_sync = def(m, id).is_some_and(|l| is(&l, Op::Load) && sync_ptr(m, l.operands()[2]));
            if t.tainted[id as usize] {
                v.add("alloc_operand_lane_dependent", format!("operand {slot}"));
            }
            if !from_sync && !clamped(m, id, lim, 4) {
                v.add("count_unclamped", format!("alloc operand {slot}"));
            }
        }
    } else if sets.is_empty() && !stores.is_empty() {
        v.add("alloc_missing", "output stores with no OpSetMeshOutputsEXT");
    } else if sets.len() > 1 {
        v.add("alloc_many", format!("{} OpSetMeshOutputsEXT in main", sets.len()));
    }
    if t.lane_counts {
        // Every subgroup that sends the message stores its own broadcast;
        // the counts are clamped and read back after a barrier (below), so a
        // disagreement picks one clamped value, never an out-of-range one.
        v.notes.push("count_from_lane_data");
    }
    // 3. Barriers.
    for &b in &barriers {
        if t.ctrl[b] {
            v.add("barrier_divergent", format!("block {b}"));
        }
    }
    // 2. Loops.
    for &h in &loops {
        if !loop_bounded(m, f, h) {
            v.add("loop_unbounded", format!("loop header block {h}"));
        }
    }
    // 4. Output stores: guarded by `local index < count`, primitive indices clamped.
    let mut deps: HashMap<usize, Vec<bool>> = HashMap::new();
    let has_lt = |_: &Module, i: &Instruction| i.op == Op::ULessThan as u32;
    let has_nonzero = |m: &Module, i: &Instruction| {
        i.op == Op::UGreaterThan as u32 && const_of(m, i.operands()[3]) == Some(0)
    };
    for &(b, k) in &stores {
        let o = f.ins[k].operands();
        let base = m.base.get(&o[0]).copied().unwrap_or(o[0]);
        let prim = m.builtin.get(&base) == Some(&PRIM_INDICES);
        let mut guarded = false;
        for x in 0..n {
            let Some(term) = f.ins[f.blocks[x].first..f.blocks[x].end].last() else { continue };
            if !is(term, Op::BranchConditional) || !tree_has(m, term.operands()[0], 12, &has_lt) {
                continue;
            }
            if prim
                && !(const_of_vertices(m, max_v) || tree_has(m, term.operands()[0], 12, &has_nonzero))
            {
                continue;
            }
            let d = deps.entry(x).or_insert_with(|| {
                let mut only = vec![false; n];
                only[x] = true;
                control_dependent(&f.blocks, &ip, &only)
            });
            if d[b] {
                guarded = true;
                break;
            }
        }
        if !guarded {
            v.add("store_unguarded", format!("output store in block {b} has no count guard"));
        }
        if prim && !prim_value_ok(m, o[1], max_v) {
            v.add("prim_index_unclamped", format!("primitive index store in block {b}"));
        }
    }
}

/// Without `mesh_sync` the guard is a constant limit and the clamp constant;
/// nothing is needed beyond `ULessThan`.
fn const_of_vertices(m: &Module, _max_v: u32) -> bool {
    m.sync.is_empty()
}

/// Every cycle through loop header `h` passes a counter test against a
/// constant bound that leaves the loop, with the counter zeroed outside it.
fn loop_bounded(m: &Module, f: &Func, h: usize) -> bool {
    let n = f.n();
    let fwd = reach_from(f, h);
    let mut back = vec![false; n];
    {
        let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
        for (b, blk) in f.blocks.iter().enumerate() {
            for &s in &blk.succ {
                pred[s].push(b);
            }
        }
        let mut q = vec![h];
        back[h] = true;
        while let Some(x) = q.pop() {
            for &p in &pred[x] {
                if !std::mem::replace(&mut back[p], true) {
                    q.push(p);
                }
            }
        }
    }
    let in_loop: Vec<bool> = (0..n).map(|b| fwd[b] && back[b]).collect();
    for x in (0..n).filter(|&x| in_loop[x]) {
        let Some(term) = f.ins[f.blocks[x].first..f.blocks[x].end].last() else { continue };
        if !is(term, Op::BranchConditional) || f.blocks[x].succ.iter().all(|&s| in_loop[s]) {
            continue;
        }
        let Some(mut cmp) = def(m, term.operands()[0]) else { continue };
        // `per-loop bound || total bound` (or `folded latch && cond`): the
        // per-loop counter test is always the first operand of the chain.
        let exits_on_true = !in_loop[f.blocks[x].succ[0]];
        let exits_on_false = !in_loop[f.blocks[x].succ[1]];
        let expect_op = if exits_on_true
            && (cmp.op == Op::UGreaterThan as u32 || cmp.op == Op::LogicalOr as u32)
        {
            while cmp.op == Op::LogicalOr as u32 {
                let Some(first) = def(m, cmp.operands()[2]) else { break };
                cmp = first;
            }
            Op::UGreaterThan as u32
        } else if exits_on_false
            && (cmp.op == Op::ULessThanEqual as u32 || cmp.op == Op::LogicalAnd as u32)
        {
            while cmp.op == Op::LogicalAnd as u32 {
                let Some(first) = def(m, cmp.operands()[2]) else { break };
                cmp = first;
            }
            Op::ULessThanEqual as u32
        } else {
            continue;
        };
        let c = cmp.operands();
        if cmp.op != expect_op || !const_of(m, c[3]).is_some_and(|k| (1..=MAX_BOUND).contains(&k)) {
            continue;
        }
        let Some(add) = def(m, c[2]) else { continue };
        let a = add.operands();
        if add.op != Op::IAdd as u32 {
            continue;
        }
        let ld = [a[2], a[3]].iter().find_map(|&l| def(m, l).filter(|l| is(l, Op::Load)));
        let var = ld.map(|l| l.operands()[2]);
        let stored = |v: u32| {
            f.ins.iter().any(|i| is(i, Op::Store) && i.operands()[0] == v && i.operands()[1] == c[2])
        };
        if !var.map_or_else(|| super::phi_counter::counts(m, f, h, &in_loop, c[2]), stored) {
            continue;
        }
        // No cycle through `h` avoids this test.
        let mut seen = vec![false; n];
        let mut q: Vec<usize> = f.blocks[h].succ.iter().copied().filter(|&s| s != x && in_loop[s]).collect();
        let mut cyc = false;
        while let Some(y) = q.pop() {
            if y == h {
                cyc = true;
                break;
            }
            if y != x && in_loop[y] && !std::mem::replace(&mut seen[y], true) {
                q.extend(&f.blocks[y].succ);
            }
        }
        if x == h {
            cyc = false;
        }
        // The counter is zeroed outside the loop (`phi_counter` checked its own).
        let zeroed = var.is_none() || f.blocks.iter().enumerate().any(|(b, blk)| {
            !in_loop[b]
                && f.ins[blk.first..blk.end]
                    .iter()
                    .any(|i| is(i, Op::Store) && Some(i.operands()[0]) == var && const_of(m, i.operands()[1]) == Some(0))
        });
        if !cyc && zeroed {
            return true;
        }
    }
    false
}

fn reach_from(f: &Func, h: usize) -> Vec<bool> {
    let mut seen = vec![false; f.n()];
    let mut q = vec![h];
    while let Some(x) = q.pop() {
        if !std::mem::replace(&mut seen[x], true) {
            q.extend(&f.blocks[x].succ);
        }
    }
    seen
}

/// A barrier that every path to the alloc passes, after which no count is
/// stored: the counts the alloc reads are final and the same for every lane.
fn counts_published(m: &Module, f: &Func, ab: usize, ak: usize, stores: &[(usize, usize)]) -> bool {
    let _ = m;
    let sites: Vec<(usize, usize)> = f
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| {
            (blk.first..blk.end).filter(|&k| is(&f.ins[k], Op::ControlBarrier)).map(move |k| (b, k))
        })
        .collect();
    sites.into_iter().any(|(bb, bk)| {
        let dominates = if bb == ab { bk < ak } else { !reach_without(&f.blocks, bb)[ab] };
        if !dominates {
            return false;
        }
        let after = {
            let mut seen = vec![false; f.n()];
            let mut q = f.blocks[bb].succ.clone();
            while let Some(x) = q.pop() {
                if !std::mem::replace(&mut seen[x], true) {
                    q.extend(&f.blocks[x].succ);
                }
            }
            seen
        };
        stores.iter().all(|&(sb, sk)| if sb == bb { sk < bk && !after[bb] } else { !after[sb] })
    })
}
