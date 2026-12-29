//! Rule 4 (same-block exchange fusion) and Rule 5 (across-diamond / straight-line exchange
//! fusion) for [`super::wave_split_v3`].

use std::collections::BTreeMap;

use victory_spirv::det::{HashMap, HashSet};

use super::cfg_graph::bit_is_set;
use super::wave_split_v3_ir::*;
use super::wave_split_v3_match::{Xchg, has_hazard_between};

const MAX_HOIST_OPS: usize = 48;
const MAX_DIAMOND_BLOCKS: usize = 16;
const MAX_FUSED_SLOTS: usize = 8;

/// Fuses independent exchanges in the same block (Rule 4) and across clean acyclic single-entry
/// single-exit diamonds / straight-line edges (Rule 5).
#[allow(clippy::too_many_arguments)]
pub(super) fn fuse_exchanges(
    xchgs: &mut [Xchg],
    blocks: &[Vec<Inst>],
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    reach: &[bool],
    dom: &[Vec<u64>],
    hazards: &HashSet<(usize, usize)>,
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
    rule_a_replaced: &HashSet<u32>,
    extra_before_store: &mut BTreeMap<(usize, usize), Vec<Inst>>,
    remove_ops: &mut HashSet<(usize, usize)>,
    fuse_children: &mut BTreeMap<usize, Vec<usize>>,
) -> (usize, usize, usize) {
    let blk_slices: Vec<&[Inst]> = blocks.iter().map(Vec::as_slice).collect();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for (ki, i) in b.iter().enumerate() {
            if let Some(d) = i.def() {
                def_loc.insert(d, (bi, ki));
            }
        }
    }
    let mut forbidden: HashMap<usize, HashSet<u32>> = HashMap::default();
    for (xi, x) in xchgs.iter().enumerate() {
        if x.deleted {
            continue;
        }
        let mut s: HashSet<u32> = x.loads.iter().map(|l| l.res).collect();
        for &(res, _) in &x.extra_loads {
            s.insert(res);
        }
        for inst in &x.after_loads {
            if let Some(d) = inst.def() {
                s.insert(d);
            }
        }
        s.extend(rule_a_replaced.iter().copied());
        forbidden.insert(xi, s);
    }

    let mut prev_by_blk: HashMap<usize, usize> = HashMap::default();
    let mut last_surviving: HashMap<usize, usize> = HashMap::default();
    for (xi, x) in xchgs.iter().enumerate() {
        if !x.deleted {
            last_surviving.insert(x.blk, xi);
        }
    }

    let (mut fused_same, mut fused_diam, mut max_extra_slots) = (0usize, 0usize, 0usize);
    for xi in 0..xchgs.len() {
        if xchgs[xi].deleted {
            continue;
        }
        let bi = xchgs[xi].blk;
        let mut roots = vec![xchgs[xi].store_val];
        for l in &xchgs[xi].loads {
            if let Some(ln) = l.lane.id_operand() {
                roots.push(ln);
            }
        }
        for &(_, ln) in &xchgs[xi].extra_loads {
            roots.push(ln);
        }

        // Try Rule 4 (same block) first, then Rule 5 (across clean diamond / straight edge).
        let candidate = if let Some(&pi) = prev_by_blk.get(&bi) {
            if !has_hazard_between(hazards, bi, xchgs[pi].barrier_at, xchgs[xi].store_at) {
                Some((bi, pi, true, Vec::new(), true))
            } else {
                None
            }
        } else {
            find_diamond_parent(bi, reach, dom, succs, preds, blocks, &last_surviving, hazards, wg_acs, ctx)
                .map(|(a, region, sg_ok)| (a, last_surviving[&a], false, region, sg_ok))
        };

        let mut fused = false;
        if let Some((a, pi, same_blk, region, sg_ok)) = candidate
            && !xchgs[pi].deleted
        {
            let cur_slots = fuse_children.get(&pi).map_or(1, |v| v.len() + 1);
            if cur_slots < MAX_FUSED_SLOTS {
                let fn_stores = modified_fn_vars(a, xchgs[pi].store_at, bi, xchgs[xi].store_at, &region, blocks, ctx);
                if let Some(slice) = collect_hoist_slice(
                    &roots,
                    &blk_slices,
                    &def_loc,
                    ctx,
                    &dom[a],
                    a,
                    xchgs[pi].store_at,
                    &forbidden[&pi],
                    &fn_stores,
                    sg_ok,
                    remove_ops,
                ) {
                    let slot = cur_slots;
                    xchgs[xi].slot = slot;
                    max_extra_slots = max_extra_slots.max(slot);
                    for (mb, mk) in slice {
                        if remove_ops.insert((mb, mk)) {
                            extra_before_store
                                .entry((a, xchgs[pi].store_at))
                                .or_default()
                                .push(blocks[mb][mk].clone());
                        }
                    }
                    fuse_children.entry(pi).or_default().push(xi);
                    let mut cf = forbidden.remove(&xi).unwrap_or_default();
                    for l in &xchgs[xi].loads {
                        cf.insert(l.res);
                    }
                    forbidden.get_mut(&pi).unwrap().extend(cf);
                    xchgs[xi].deleted = true;
                    if same_blk {
                        fused_same += 1;
                        if last_surviving.get(&bi) == Some(&xi) {
                            last_surviving.insert(bi, pi);
                        }
                    } else {
                        fused_diam += 1;
                    }
                    fused = true;
                }
            }
        }
        if !fused {
            prev_by_blk.insert(bi, xi);
        }
    }
    (fused_same, fused_diam, max_extra_slots)
}

/// Finds a dominating ancestor block `a` with a clean acyclic single-entry single-exit region
/// `R` reaching `b`. Returns `(a, R, allow_subgroup_hoist)`.
#[allow(clippy::too_many_arguments)]
fn find_diamond_parent(
    b: usize,
    reach: &[bool],
    dom: &[Vec<u64>],
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    blocks: &[Vec<Inst>],
    last_surviving: &HashMap<usize, usize>,
    hazards: &HashSet<(usize, usize)>,
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
) -> Option<(usize, Vec<usize>, bool)> {
    // Check immediate predecessor first (fast path for straight-line edges).
    for &p in &preds[b] {
        if p != b
            && reach[p]
            && bit_is_set(&dom[b], p)
            && last_surviving.contains_key(&p)
            && let Some((region, sg_ok)) = clean_diamond(p, b, succs, preds, blocks, hazards, wg_acs, ctx)
        {
            return Some((p, region, sg_ok));
        }
    }
    for &a in last_surviving.keys() {
        if a == b || !reach[a] || !bit_is_set(&dom[b], a) {
            continue;
        }
        if let Some((region, sg_ok)) = clean_diamond(a, b, succs, preds, blocks, hazards, wg_acs, ctx) {
            return Some((a, region, sg_ok));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn clean_diamond(
    a: usize,
    b: usize,
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    blocks: &[Vec<Inst>],
    hazards: &HashSet<(usize, usize)>,
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
) -> Option<(Vec<usize>, bool)> {
    if a == b || succs[a].is_empty() {
        return None;
    }
    // Verify no hazard sits after the last barrier in `a`.
    let a_last_bar = blocks[a].iter().rposition(|i| i.op == OP_CONTROL_BARRIER)?;
    if has_hazard_between(hazards, a, a_last_bar, blocks[a].len()) {
        return None;
    }
    // Verify no hazard sits before the first store in `b`.
    let b_first_bar = blocks[b].iter().position(|i| i.op == OP_CONTROL_BARRIER)?;
    if (0..b_first_bar).any(|k| hazards.contains(&(b, k))) {
        return None;
    }
    let mut visited: HashSet<usize> = HashSet::default();
    let mut region = Vec::new();
    let mut stack = succs[a].clone();
    while let Some(x) = stack.pop() {
        if x == b {
            continue;
        }
        if x == a || !visited.insert(x) || visited.len() > MAX_DIAMOND_BLOCKS {
            return None;
        }
        let body = &blocks[x];
        if body.iter().any(|i| {
            matches!(
                i.op,
                OP_CONTROL_BARRIER
                    | OP_MEMORY_BARRIER
                    | OP_FUNCTION_CALL
                    | OP_IMAGE_WRITE
                    | OP_LOOP_MERGE
                    | OP_RETURN
                    | OP_RETURN_VALUE
                    | OP_UNREACHABLE
                    | OP_KILL
                    | OP_TERMINATE_INVOCATION
                    | OP_ATOMIC_EXCHANGE..=OP_ATOMIC_END
            ) || (i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array))
                || (i.op == OP_STORE && !i.ops.is_empty() && !ctx.fn_vars.contains(&i.ops[0]))
                || (i.op == OP_LOAD && i.ops.len() >= 3 && wg_acs.contains_key(&i.ops[2]))
        }) {
            return None;
        }
        if succs[x].is_empty() {
            return None;
        }
        for &s in &succs[x] {
            if s != b {
                if s == a {
                    return None;
                }
                stack.push(s);
            }
        }
        region.push(x);
    }
    if !preds[b].iter().all(|&p| p == a || visited.contains(&p)) {
        return None;
    }
    // Subgroup ops may only cross `a -> b` when `a` jumps unconditionally to `b` or `b` is
    // `a`'s exact structured `OpSelectionMerge` reconvergence target.
    let b_lbl = blocks[b].first().and_then(|i| i.ops.first().copied());
    let sg_ok = succs[a].len() == 1 && succs[a][0] == b
        || (b_lbl.is_some() && selection_merge_target(&blocks[a]) == b_lbl);
    Some((region, sg_ok))
}

fn modified_fn_vars(
    a: usize,
    a_store_at: usize,
    b: usize,
    b_store_at: usize,
    region: &[usize],
    blocks: &[Vec<Inst>],
    ctx: &Ctx,
) -> HashSet<u32> {
    let mut stored = HashSet::default();
    if a == b {
        for i in &blocks[a][a_store_at..b_store_at] {
            if i.op == OP_STORE && !i.ops.is_empty() && ctx.fn_vars.contains(&i.ops[0]) {
                stored.insert(i.ops[0]);
            }
        }
        return stored;
    }
    for i in &blocks[a][a_store_at..] {
        if i.op == OP_STORE && !i.ops.is_empty() && ctx.fn_vars.contains(&i.ops[0]) {
            stored.insert(i.ops[0]);
        }
    }
    for &r in region {
        for i in &blocks[r] {
            if i.op == OP_STORE && !i.ops.is_empty() && ctx.fn_vars.contains(&i.ops[0]) {
                stored.insert(i.ops[0]);
            }
        }
    }
    for i in &blocks[b][..b_store_at] {
        if i.op == OP_STORE && !i.ops.is_empty() && ctx.fn_vars.contains(&i.ops[0]) {
            stored.insert(i.ops[0]);
        }
    }
    stored
}

#[allow(clippy::too_many_arguments)]
fn collect_hoist_slice(
    roots: &[u32],
    blk_insts: &[&[Inst]],
    def_loc: &HashMap<u32, (usize, usize)>,
    ctx: &Ctx,
    dom_of_a: &[u64],
    a_blk: usize,
    a_bar_at: usize,
    forbidden: &HashSet<u32>,
    fn_stores: &HashSet<u32>,
    allow_subgroup: bool,
    already_removed: &HashSet<(usize, usize)>,
) -> Option<Vec<(usize, usize)>> {
    let mut visited = HashSet::default();
    let mut need: Vec<u32> = roots.to_vec();
    let mut to_move: Vec<(usize, usize)> = Vec::new();
    while let Some(id) = need.pop() {
        if forbidden.contains(&id) {
            return None;
        }
        if !visited.insert(id) {
            continue;
        }
        let Some(&(b, k)) = def_loc.get(&id) else {
            continue;
        };
        if already_removed.contains(&(b, k)) {
            continue;
        }
        if (b == a_blk && k < a_bar_at) || (b != a_blk && bit_is_set(dom_of_a, b)) {
            continue;
        }
        let inst = &blk_insts[b][k];
        if is_subgroup_op(inst.op) && !allow_subgroup {
            return None;
        }
        let fn_load_ok = inst.op == OP_LOAD
            && inst.ops.len() >= 3
            && ctx.fn_vars.contains(&inst.ops[2])
            && !fn_stores.contains(&inst.ops[2]);
        if ctx.is_li_load(inst) || is_pure_hoistable(inst.op) || fn_load_ok {
            to_move.push((b, k));
            if to_move.len() > MAX_HOIST_OPS {
                return None;
            }
            for &op in inst.value_operands() {
                need.push(op);
            }
        } else {
            return None;
        }
    }
    let move_set: HashSet<(usize, usize)> = to_move.iter().copied().collect();
    let mut ordered = Vec::with_capacity(to_move.len());
    let mut state: HashMap<(usize, usize), u8> = HashMap::default();
    fn visit(
        node: (usize, usize),
        blk_insts: &[&[Inst]],
        def_loc: &HashMap<u32, (usize, usize)>,
        move_set: &HashSet<(usize, usize)>,
        state: &mut HashMap<(usize, usize), u8>,
        ordered: &mut Vec<(usize, usize)>,
    ) -> bool {
        match state.get(&node).copied() {
            Some(2) => return true,
            Some(1) => return false,
            _ => {}
        }
        state.insert(node, 1);
        for &op in blk_insts[node.0][node.1].value_operands() {
            if let Some(&loc) = def_loc.get(&op)
                && move_set.contains(&loc)
                && !visit(loc, blk_insts, def_loc, move_set, state, ordered)
            {
                return false;
            }
        }
        state.insert(node, 2);
        ordered.push(node);
        true
    }
    for &n in &to_move {
        if !visit(n, blk_insts, def_loc, &move_set, &mut state, &mut ordered) {
            return None;
        }
    }
    Some(ordered)
}
