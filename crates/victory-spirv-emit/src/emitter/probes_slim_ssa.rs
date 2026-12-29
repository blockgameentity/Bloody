//! Dominance-frontier SSA (`mem2reg`) promotion for non-escaping initialized
//! scalar 32-bit/bool `StorageClass::Function` variables in `VICTORY_PROBES_SLIM=1`.
//!
//! Targets the thousands of residual `Function` variable `OpLoad`/`OpStore`
//! instructions left across diamond merges and loops after local forwarding:
//! - `c5860430` (`CS_IrradianceCache_Shade`, #22): 90 vars, 4,047 st / 2,884 ld
//! - `3f197610` (`CS_IrradianceCache_ShadeVerify`, #28): 76 vars, 1,584 st / 945 ld
//! - `f5ee6f5f` (`CS_Primary_GatherVBuffer_WithFar`): 56 vars, 1,003 st / 387 ld
//! - `3e239f11` (`CS_IrradianceCache_GatherVBuffer_WithFar`): 56 vars, 919 st / 385 ld
//!
//! Safety:
//! - Strictly restricted to non-escaping scalar `int`/`uint`/`float`/`bool`
//!   `StorageClass::Function` variables (same filter as `probes_slim_fn.rs`).
//! - Requires every promoted variable to have an initializer (`v.len() >= 5`)
//!   so NO `OpUndef` is ever introduced.
//! - Uses Cooper–Harvey–Kennedy dominance frontiers on reachable blocks only.
//! - Deduplicates predecessor entries in every emitted `OpPhi`.
//! - Pressure-gated at module level (`after_peak <= initial_peak` in `probes_slim.rs`).

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::encode;
use super::ir::{FnCfg, ModInfo, OP_LOAD, OP_PHI, OP_STORE};
use super::ops::apply_subst_to_fn;

const MAX_PHIS_PER_VAR: usize = 512;

/// Promotes eligible scalar `Function` variables to SSA `OpPhi`s.
/// Handles both initialized variables AND uninitialized variables whose every
/// `OpLoad` is mathematically guaranteed to follow an `OpStore` on all paths
/// (zero `OpUndef`; uses a typed zero constant only as a dead entry sentinel).
/// Returns `(promoted_vars, removed_loads, removed_stores, inserted_phis)`.
pub(super) fn promote_locals(
    cfg: &mut FnCfg,
    info: &mut ModInfo,
    locals: &HashMap<u32, u32>,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> (usize, usize, usize, usize) {
    if locals.is_empty() || cfg.blocks.is_empty() || cfg.rpo.is_empty() {
        return (0, 0, 0, 0);
    }

    // Collect initialized locals AND uninitialized locals (verified via `may_uninit` below).
    let mut init_val: HashMap<u32, u32> = HashMap::new();
    let mut uninit_vars: Vec<u32> = Vec::new();
    for v in &cfg.vars {
        if !locals.contains_key(&v[2]) {
            continue;
        }
        if v.len() >= 5 {
            init_val.insert(v[2], v[4]);
        } else {
            uninit_vars.push(v[2]);
        }
    }

    // Build reachable set from `cfg.rpo` so unreachable dead blocks never corrupt OpPhis.
    let n_blks = cfg.blocks.len();
    let mut reachable = vec![false; n_blks];
    for &b in &cfg.rpo {
        reachable[b] = true;
    }
    let mut reach_preds: Vec<Vec<usize>> = vec![Vec::new(); n_blks];
    for b in 0..n_blks {
        if !reachable[b] {
            continue;
        }
        let mut seen = HashSet::new();
        for &p in &cfg.blocks[b].preds {
            if reachable[p] && seen.insert(p) {
                reach_preds[b].push(p);
            }
        }
    }

    // Forward `may_uninit` bitset dataflow for uninitialized vars: keep ONLY
    // vars where every reachable `OpLoad` is strictly must-defined on all paths!
    if !uninit_vars.is_empty() {
        uninit_vars.sort_unstable();
        let n_u = uninit_vars.len();
        let nw = n_u.div_ceil(64);
        let u_idx: HashMap<u32, usize> =
            uninit_vars.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        if n_blks.saturating_mul(nw) <= 2_000_000 {
            let mut gen_kill = vec![0u64; n_blks * nw]; // 1 = definitely stored in block
            for &b in &cfg.rpo {
                let base = b * nw;
                for inst in &cfg.blocks[b].insts {
                    let op = inst[0] & 0xFFFF;
                    if op == OP_STORE
                        && inst.len() == 3
                        && let Some(&vi) = u_idx.get(&inst[1])
                    {
                        gen_kill[base + vi / 64] |= 1u64 << (vi % 64);
                    }
                }
            }
            let mut may_in = vec![0u64; n_blks * nw];
            let mut may_out = vec![0u64; n_blks * nw];
            // Entry block starts with all uninitialized vars marked `may_uninit`.
            for w in 0..nw {
                let bits = if w + 1 == nw && n_u % 64 != 0 {
                    (1u64 << (n_u % 64)) - 1
                } else {
                    u64::MAX
                };
                may_in[w] = bits;
                may_out[w] = bits & !gen_kill[w];
            }
            let mut changed = true;
            let mut iters = 0;
            while changed && iters < 64 {
                changed = false;
                iters += 1;
                for &b in &cfg.rpo[1..] {
                    let base = b * nw;
                    for w in 0..nw {
                        let mut inn = 0u64;
                        for &p in &reach_preds[b] {
                            inn |= may_out[p * nw + w];
                        }
                        if inn != may_in[base + w] {
                            may_in[base + w] = inn;
                            changed = true;
                        }
                        let out = inn & !gen_kill[base + w];
                        if out != may_out[base + w] {
                            may_out[base + w] = out;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                let mut bad_uninit = vec![false; n_u];
                let mut cur = vec![0u64; nw];
                for &b in &cfg.rpo {
                    let base = b * nw;
                    cur.copy_from_slice(&may_in[base..base + nw]);
                    for inst in &cfg.blocks[b].insts {
                        let op = inst[0] & 0xFFFF;
                        if op == OP_STORE
                            && inst.len() == 3
                            && let Some(&vi) = u_idx.get(&inst[1])
                        {
                            cur[vi / 64] &= !(1u64 << (vi % 64));
                        } else if op == OP_LOAD
                            && inst.len() == 4
                            && let Some(&vi) = u_idx.get(&inst[3])
                            && (cur[vi / 64] & (1u64 << (vi % 64))) != 0
                        {
                            bad_uninit[vi] = true;
                        }
                    }
                }
                for (vi, &var) in uninit_vars.iter().enumerate() {
                    if bad_uninit[vi] {
                        continue;
                    }
                    let val_ty = locals[&var];
                    let zero = if val_ty == info.bool_ty {
                        info.get_or_add_bool_const(false, bound, extra_consts)
                    } else if info.is_scalar_f32_ty(val_ty) {
                        info.get_or_add_f32_const(0, bound, extra_consts)
                    } else if info.is_scalar_int32_ty(val_ty) {
                        Some(info.get_or_add_u32_const(val_ty, 0, bound, extra_consts))
                    } else {
                        None
                    };
                    if let Some(z) = zero {
                        init_val.insert(var, z);
                    }
                }
            }
        }
    }

    if init_val.is_empty() {
        return (0, 0, 0, 0);
    }
    // Skip any variable referenced in an unreachable block (rare, stays untouched).
    for (b, blk) in cfg.blocks.iter().enumerate() {
        if reachable[b] {
            continue;
        }
        for inst in &blk.insts {
            let op = inst[0] & 0xFFFF;
            if op == OP_LOAD && inst.len() == 4 {
                init_val.remove(&inst[3]);
            } else if op == OP_STORE && inst.len() == 3 {
                init_val.remove(&inst[1]);
            }
        }
    }
    if init_val.is_empty() {
        return (0, 0, 0, 0);
    }

    // Compute exact dominance frontiers using `cfg.idom` on reachable blocks.
    let mut df: Vec<Vec<usize>> = vec![Vec::new(); n_blks];
    for &b in &cfg.rpo {
        if reach_preds[b].len() < 2 {
            continue;
        }
        let Some(idom_b) = cfg.idom[b] else { continue };
        for &p in &reach_preds[b] {
            let mut runner = Some(p);
            while let Some(r) = runner {
                if r == idom_b {
                    break;
                }
                if !df[r].contains(&b) {
                    df[r].push(b);
                }
                runner = cfg.idom[r];
            }
        }
    }

    // Collect definition blocks per eligible variable.
    let mut def_blocks: HashMap<u32, HashSet<usize>> = HashMap::new();
    for &b in &cfg.rpo {
        for inst in &cfg.blocks[b].insts {
            let op = inst[0] & 0xFFFF;
            if op == OP_STORE && inst.len() == 3 && init_val.contains_key(&inst[1]) {
                def_blocks.entry(inst[1]).or_default().insert(b);
            }
        }
    }

    // Determine which blocks need an `OpPhi` for each eligible variable.
    let mut var_list: Vec<u32> = init_val.keys().copied().collect();
    var_list.sort_unstable();
    let mut promoted: HashSet<u32> = HashSet::new();
    // Map `(block_idx, var_id) -> phi_result_id`.
    let mut phi_id_at: HashMap<(usize, u32), u32> = HashMap::new();
    // Map `block_idx -> Vec<(var_id, val_ty, phi_result_id)>`.
    let mut blk_phis: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); n_blks];
    let mut inserted_phis = 0usize;

    for &var in &var_list {
        let mut phi_blks: HashSet<usize> = HashSet::new();
        let mut work: Vec<usize> =
            def_blocks.get(&var).into_iter().flat_map(|s| s.iter().copied()).collect();
        let mut too_many = false;
        while let Some(b) = work.pop() {
            for &d in &df[b] {
                if phi_blks.insert(d) {
                    if phi_blks.len() > MAX_PHIS_PER_VAR {
                        too_many = true;
                        break;
                    }
                    work.push(d);
                }
            }
            if too_many {
                break;
            }
        }
        if too_many {
            continue;
        }
        let val_ty = locals[&var];
        let mut sorted_blks: Vec<usize> = phi_blks.into_iter().collect();
        sorted_blks.sort_unstable();
        for b in sorted_blks {
            let pid = *bound;
            *bound += 1;
            phi_id_at.insert((b, var), pid);
            blk_phis[b].push((var, val_ty, pid));
            inserted_phis += 1;
        }
        promoted.insert(var);
    }
    if promoted.is_empty() {
        return (0, 0, 0, 0);
    }

    // Dominator-tree DFS renaming (iterative stack to avoid stack overflow on giant shaders).
    let mut stacks: HashMap<u32, Vec<u32>> = HashMap::with_capacity(promoted.len());
    for &var in &promoted {
        stacks.insert(var, vec![init_val[&var]]);
    }
    let mut subst: HashMap<u32, u32> = HashMap::new();
    // Map `(block_idx, var_id) -> Vec<(val_id, pred_label)>`.
    let mut phi_args: HashMap<(usize, u32), Vec<(u32, u32)>> = HashMap::new();
    let mut removed_loads = 0usize;
    let mut removed_stores = 0usize;

    enum Frame {
        Enter(usize),
        Exit(Vec<u32>),
    }
    let mut dfs = vec![Frame::Enter(0)];
    while let Some(frame) = dfs.pop() {
        match frame {
            Frame::Exit(pushed) => {
                for var in pushed.into_iter().rev() {
                    if let Some(st) = stacks.get_mut(&var) {
                        st.pop();
                    }
                }
            }
            Frame::Enter(b) => {
                if !reachable[b] {
                    continue;
                }
                let mut pushed = Vec::new();
                for &(var, _, pid) in &blk_phis[b] {
                    stacks.entry(var).or_default().push(pid);
                    pushed.push(var);
                }
                let mut kept = Vec::with_capacity(cfg.blocks[b].insts.len());
                for inst in std::mem::take(&mut cfg.blocks[b].insts) {
                    let op = inst[0] & 0xFFFF;
                    if op == OP_STORE && inst.len() == 3 && promoted.contains(&inst[1]) {
                        let v = resolve(&subst, inst[2]);
                        stacks.entry(inst[1]).or_default().push(v);
                        pushed.push(inst[1]);
                        removed_stores += 1;
                        continue;
                    }
                    if op == OP_LOAD && inst.len() == 4 && promoted.contains(&inst[3]) {
                        let cur = *stacks[&inst[3]].last().expect("initialized local stack");
                        subst.insert(inst[2], cur);
                        removed_loads += 1;
                        continue;
                    }
                    kept.push(inst);
                }
                cfg.blocks[b].insts = kept;

                // Record incoming values for every reachable successor's newly inserted OpPhis.
                let pred_lbl = cfg.blocks[b].label;
                let mut seen_succ = HashSet::new();
                for &s in &cfg.blocks[b].succs {
                    if !reachable[s] || !seen_succ.insert(s) {
                        continue;
                    }
                    for &(var, _, _) in &blk_phis[s] {
                        let cur = *stacks[&var].last().expect("initialized local stack");
                        phi_args.entry((s, var)).or_default().push((cur, pred_lbl));
                    }
                }

                dfs.push(Frame::Exit(pushed));
                for &ch in cfg.dom_children[b].iter().rev() {
                    dfs.push(Frame::Enter(ch));
                }
            }
        }
    }

    // Insert finalized `OpPhi` instructions at the very start of each block.
    for (b, phis) in blk_phis.into_iter().enumerate() {
        if phis.is_empty() {
            continue;
        }
        let mut head = Vec::with_capacity(phis.len() + cfg.blocks[b].insts.len());
        for (var, val_ty, pid) in phis {
            let mut ops = Vec::with_capacity(2 + reach_preds[b].len() * 2);
            ops.push(val_ty);
            ops.push(pid);
            if let Some(args) = phi_args.get(&(b, var)) {
                for &(val, plbl) in args {
                    ops.push(resolve(&subst, val));
                    ops.push(plbl);
                }
            }
            head.push(encode(OP_PHI, &ops));
        }
        head.append(&mut cfg.blocks[b].insts);
        cfg.blocks[b].insts = head;
    }

    if !subst.is_empty() {
        apply_subst_to_fn(cfg, &subst);
    }

    // Remove promoted `OpVariable` declarations.
    let before_v = cfg.vars.len();
    cfg.vars.retain(|v| !(v.len() >= 3 && promoted.contains(&v[2])));
    let promoted_vars = before_v - cfg.vars.len();
    (promoted_vars, removed_loads, removed_stores, inserted_phis)
}

fn resolve(subst: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut steps = 0;
    while let Some(&n) = subst.get(&id) {
        if n == id || steps > 64 {
            break;
        }
        id = n;
        steps += 1;
    }
    id
}
