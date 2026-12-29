//! Rule 3: two-barrier wave64 reduction broadcast collapse (`2f302729` style) for
//! [`super::wave_split_v3`].
//!
//! Collapses:
//! ```text
//! store wg[b0 + li], v          ; v = bitcast(v_inner)
//! barrier
//! p = load wg[b0 + base + k]
//! r = op(p, v_inner)            ; pure, no subgroup ops, no li-dependence
//! store wg[b1 + li], r
//! barrier
//! res = load wg[b1 + base]
//! ```
//! into a single barrier by loading `self0 = wg[b0 + base]` alongside `p` and cloning `r`'s pure
//! tree with `v -> self0` (and `v_inner -> bitcast(self0)` when `v` is an `OpBitcast`), preserving
//! exact operand order for bit-exact IEEE-754 / integer parity.

use victory_spirv::det::{HashMap, HashSet};

use super::wave_split_v3_ir::*;
use super::wave_split_v3_match::{Xchg, has_hazard_between};
use super::wave_split_v3_pat::wave_base_offset;

/// Collapses adjacent two-barrier wave64 reduction broadcasts in the same basic block.
pub(super) fn collapse_two_barrier_reductions(
    xchgs: &mut [Xchg],
    blocks: &[Vec<Inst>],
    defs: &HashMap<u32, &Inst>,
    hazards: &HashSet<(usize, usize)>,
    ctx: &mut Ctx,
    reps: &mut HashMap<u32, u32>,
) -> usize {
    let mut collapsed = 0usize;
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for (ki, i) in b.iter().enumerate() {
            if let Some(d) = i.def() {
                def_loc.insert(d, (bi, ki));
            }
        }
    }
    let mut pi = 0usize;
    while pi < xchgs.len() {
        if xchgs[pi].deleted || xchgs[pi].loads.len() != 1 {
            pi += 1;
            continue;
        }
        let Some((p_base, _)) = wave_base_offset(xchgs[pi].loads[0].lane, defs, ctx) else {
            pi += 1;
            continue;
        };
        let mut xi = pi + 1;
        while xi < xchgs.len() && xchgs[xi].deleted {
            xi += 1;
        }
        if xi >= xchgs.len()
            || xchgs[xi].blk != xchgs[pi].blk
            || xchgs[xi].loads.len() != 1
            || has_hazard_between(hazards, xchgs[pi].blk, xchgs[pi].barrier_at, xchgs[xi].store_at)
        {
            pi += 1;
            continue;
        }
        let Some((x_base, 0)) = wave_base_offset(xchgs[xi].loads[0].lane, defs, ctx) else {
            pi += 1;
            continue;
        };
        if x_base != p_base {
            pi += 1;
            continue;
        }
        let v_id = xchgs[pi].store_val;
        let p_res = xchgs[pi].loads[0].res;
        let r_id = xchgs[xi].store_val;
        let x_res = xchgs[xi].loads[0].res;
        if r_id == v_id || r_id == p_res {
            pi += 1;
            continue;
        }
        // Also recognize `v_inner` when `v_id = OpBitcast %uint %v_inner` (e.g. f32 NMin/NMax).
        let v_inner = defs.get(&v_id).and_then(|d| {
            (d.op == OP_BITCAST && d.ops.len() == 3)
                .then(|| (d.ops[2], defs.get(&d.ops[2]).and_then(|i| i.res_type())))
                .and_then(|(id, ty)| ty.map(|t| (id, t)))
        });
        let bi = xchgs[pi].blk;
        let p_bar = xchgs[pi].barrier_at;
        let mut stops = HashSet::default();
        stops.insert(v_id);
        if let Some((inner_id, _)) = v_inner {
            stops.insert(inner_id);
        }
        let Some(slice) = collect_reduction_slice(r_id, &stops, p_res, bi, p_bar, &def_loc, blocks, ctx) else {
            pi += 1;
            continue;
        };
        let self0_id = ctx.next_id();
        let mut clone_map: HashMap<u32, u32> = HashMap::default();
        clone_map.insert(v_id, self0_id);
        let mut cloned = Vec::with_capacity(slice.len() + 1);
        if let Some((inner_id, inner_ty)) = v_inner {
            let (bc_id, bc_inst) = ctx.emit(OP_BITCAST, inner_ty, &[self0_id]);
            clone_map.insert(inner_id, bc_id);
            cloned.push(bc_inst);
        }
        let mut ok = true;
        for &(sb, sk) in &slice {
            let orig = &blocks[sb][sk];
            let Some(old_def) = orig.def() else {
                ok = false;
                break;
            };
            let new_def = ctx.next_id();
            let mut new_ops = orig.ops.clone();
            new_ops[1] = new_def;
            let start = if orig.op == OP_EXT_INST { 4 } else { 2 };
            for op in new_ops.iter_mut().skip(start) {
                if let Some(&mapped) = clone_map.get(op) {
                    *op = mapped;
                }
            }
            clone_map.insert(old_def, new_def);
            cloned.push(Inst { op: orig.op, ops: new_ops });
        }
        if !ok {
            pi += 1;
            continue;
        }
        let Some(&final_id) = clone_map.get(&r_id) else {
            pi += 1;
            continue;
        };
        xchgs[pi].extra_loads.push((self0_id, p_base));
        xchgs[pi].after_loads.extend(cloned);
        reps.insert(x_res, final_id);
        xchgs[xi].deleted = true;
        collapsed += 1;
        pi = xi + 1;
    }
    collapsed
}

/// Collects the pure expression tree defining `root`, stopping at `stops`, `p_res`, or any
/// value defined strictly before `p_bar` that does NOT transitively depend on `stops`.
#[allow(clippy::too_many_arguments)]
fn collect_reduction_slice(
    root: u32,
    stops: &HashSet<u32>,
    p_res: u32,
    bi: usize,
    p_bar: usize,
    def_loc: &HashMap<u32, (usize, usize)>,
    blocks: &[Vec<Inst>],
    ctx: &Ctx,
) -> Option<Vec<(usize, usize)>> {
    let mut depends_on_v: HashMap<u32, bool> = HashMap::default();
    let mut visiting: HashSet<u32> = HashSet::default();
    let mut count = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn check(
        id: u32,
        stops: &HashSet<u32>,
        p_res: u32,
        bi: usize,
        p_bar: usize,
        def_loc: &HashMap<u32, (usize, usize)>,
        blocks: &[Vec<Inst>],
        ctx: &Ctx,
        memo: &mut HashMap<u32, bool>,
        visiting: &mut HashSet<u32>,
        count: &mut usize,
    ) -> Option<bool> {
        if stops.contains(&id) {
            return Some(true);
        }
        if id == p_res {
            return Some(false);
        }
        if let Some(&res) = memo.get(&id) {
            return Some(res);
        }
        if !visiting.insert(id) {
            return None;
        }
        *count += 1;
        if *count > 32 {
            return None;
        }
        let Some(&(b, k)) = def_loc.get(&id) else {
            visiting.remove(&id);
            memo.insert(id, false);
            return Some(false);
        };
        let inst = &blocks[b][k];
        if !is_pure_no_subgroup(inst.op) || ctx.is_li_load(inst) {
            if b != bi || k < p_bar {
                visiting.remove(&id);
                memo.insert(id, false);
                return Some(false);
            }
            return None;
        }
        let mut any_v = false;
        for &op in inst.value_operands() {
            if check(op, stops, p_res, bi, p_bar, def_loc, blocks, ctx, memo, visiting, count)? {
                any_v = true;
            }
        }
        visiting.remove(&id);
        if !any_v && (b != bi || k <= p_bar) {
            memo.insert(id, false);
            return Some(false);
        }
        memo.insert(id, any_v);
        Some(any_v)
    }

    if !check(root, stops, p_res, bi, p_bar, def_loc, blocks, ctx, &mut depends_on_v, &mut visiting, &mut count)? {
        return None;
    }
    let mut need_clone: HashSet<(usize, usize)> = HashSet::default();
    let mut ordered = Vec::new();
    let mut done: HashSet<u32> = HashSet::default();
    #[allow(clippy::too_many_arguments)]
    fn emit(
        id: u32,
        stops: &HashSet<u32>,
        p_res: u32,
        bi: usize,
        p_bar: usize,
        def_loc: &HashMap<u32, (usize, usize)>,
        blocks: &[Vec<Inst>],
        memo: &HashMap<u32, bool>,
        need_clone: &mut HashSet<(usize, usize)>,
        done: &mut HashSet<u32>,
        ordered: &mut Vec<(usize, usize)>,
    ) -> bool {
        if stops.contains(&id) || id == p_res || !done.insert(id) {
            return true;
        }
        let Some(&(b, k)) = def_loc.get(&id) else {
            return true;
        };
        let dep_v = memo.get(&id).copied().unwrap_or(false);
        if !dep_v && (b != bi || k <= p_bar) {
            return true;
        }
        if !need_clone.insert((b, k)) {
            return true;
        }
        for &op in blocks[b][k].value_operands() {
            if !emit(op, stops, p_res, bi, p_bar, def_loc, blocks, memo, need_clone, done, ordered) {
                return false;
            }
        }
        ordered.push((b, k));
        ordered.len() <= 16
    }
    if !emit(root, stops, p_res, bi, p_bar, def_loc, blocks, &depends_on_v, &mut need_clone, &mut done, &mut ordered)
        || ordered.is_empty()
    {
        return None;
    }
    Some(ordered)
}
