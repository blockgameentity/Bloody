//! Extended scalar `Private` cleanup, single-function `Private` discovery,
//! and pressure-safe local forwarding + reverse-CFG dead-store elimination
//! for unpromoted scalar `Function` variables in [`super::fn_ssa`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    Cfg, FuncIr, ModuleIr, OP_LOAD, OP_STORE, OP_VARIABLE, SC_PRIVATE, inst_op, remap_func,
    visit_operands,
};

/// Removes completely unreferenced scalar `Private` variables (zero live-dword
/// cost; safe even when `mem2reg` is disabled).
pub(super) fn remove_dead_priv_vars(m: &mut ModuleIr) -> usize {
    let mut priv_vars: HashSet<u32> = HashSet::default();
    for inst in &m.preamble {
        if inst_op(inst) == OP_VARIABLE
            && inst.len() == 4
            && inst[3] == SC_PRIVATE
            && let Some(&(sc, elem_ty)) = m.ptr_info.get(&inst[1])
            && sc == SC_PRIVATE
            && m.scalar_types.contains(&elem_ty)
            && !m.removed_globals.contains(&inst[2])
        {
            priv_vars.insert(inst[2]);
        }
    }
    if priv_vars.is_empty() {
        return 0;
    }
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst_op(inst) == OP_VARIABLE {
                    continue;
                }
                for &w in &inst[1..] {
                    priv_vars.remove(&w);
                }
            }
        }
    }
    let removed = priv_vars.len();
    for v in priv_vars {
        m.removed_globals.insert(v);
    }
    removed
}

/// For each function index `fi`, collects uninitialized scalar `Private`
/// variables that are referenced ONLY inside function `fi` (never escaped).
/// Unlike requiring `m.funcs.len() == 1`, this also promotes `%42..%44` in
/// multi-function shaders like `41fa1c8d`.
pub(super) fn collect_single_fn_priv_vars(m: &ModuleIr) -> Vec<HashMap<u32, u32>> {
    let mut per_fn = vec![HashMap::default(); m.funcs.len()];
    let mut cands: HashMap<u32, u32> = HashMap::default();
    for inst in &m.preamble {
        if inst_op(inst) == OP_VARIABLE
            && inst.len() == 4
            && inst[3] == SC_PRIVATE
            && let Some(&(sc, elem_ty)) = m.ptr_info.get(&inst[1])
            && sc == SC_PRIVATE
            && m.scalar_types.contains(&elem_ty)
            && !m.removed_globals.contains(&inst[2])
        {
            cands.insert(inst[2], elem_ty);
        }
    }
    if cands.is_empty() {
        return per_fn;
    }
    let mut owner: HashMap<u32, usize> = HashMap::default();
    let mut bad: HashSet<u32> = HashSet::default();
    for (fi, f) in m.funcs.iter().enumerate() {
        for b in &f.blocks {
            for inst in &b.insts {
                let op = inst_op(inst);
                if op == OP_VARIABLE {
                    continue;
                }
                if op == OP_LOAD && inst.len() == 4 && cands.contains_key(&inst[3]) {
                    let v = inst[3];
                    if let Some(&prev) = owner.get(&v) {
                        if prev != fi {
                            bad.insert(v);
                        }
                    } else {
                        owner.insert(v, fi);
                    }
                    continue;
                }
                if op == OP_STORE && inst.len() == 3 && cands.contains_key(&inst[1]) {
                    let v = inst[1];
                    if let Some(&prev) = owner.get(&v) {
                        if prev != fi {
                            bad.insert(v);
                        }
                    } else {
                        owner.insert(v, fi);
                    }
                    if cands.contains_key(&inst[2]) {
                        bad.insert(inst[2]);
                    }
                    continue;
                }
                for &w in &inst[1..] {
                    if cands.contains_key(&w) {
                        bad.insert(w);
                    }
                }
            }
        }
    }
    for (v, fi) in owner {
        if !bad.contains(&v) {
            per_fn[fi].insert(v, cands[&v]);
        }
    }
    per_fn
}

/// Same-block store-to-load / load-to-load forwarding plus reverse-CFG
/// dead-store elimination for unpromoted scalar `Function` variables.
/// Creates zero `OpPhi` nodes. Returns `(removed_loads, removed_stores)`.
pub(super) fn local_fwd_and_dse(f: &mut FuncIr, cands: &HashMap<u32, u32>) -> (usize, usize) {
    if cands.is_empty() || f.blocks.is_empty() {
        return (0, 0);
    }
    let mut vars: Vec<u32> = cands.keys().copied().collect();
    vars.sort_unstable();
    let var_idx: HashMap<u32, usize> = vars.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let nv = vars.len();
    let n = f.blocks.len();

    // 1. Same-block store-to-load & load-to-load forwarding.
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut drop: Vec<HashSet<usize>> = vec![HashSet::default(); n];
    let mut rem_ld = 0usize;
    let resolve = |mut id: u32, rm: &HashMap<u32, u32>| -> u32 {
        let mut s = 0;
        while let Some(&next) = rm.get(&id) {
            if next == id || s >= 32 {
                break;
            }
            id = next;
            s += 1;
        }
        id
    };
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut cur: Vec<Option<u32>> = vec![None; nv];
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                cur[vi] = Some(resolve(inst[2], &remap));
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                if let Some(val) = cur[vi] {
                    remap.insert(inst[2], val);
                    drop[bi].insert(ii);
                    rem_ld += 1;
                } else {
                    cur[vi] = Some(inst[2]);
                }
            }
        }
    }
    if rem_ld > 0 {
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            if !drop[bi].is_empty() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop[bi].contains(&ii);
                    ii += 1;
                    keep
                });
            }
        }
        remap_func(f, &remap);
    }

    // 2. Exact reverse-CFG liveness dead-store elimination.
    let cfg = Cfg::build(f);
    let mut blk_use = vec![vec![false; nv]; n];
    let mut blk_def = vec![vec![false; nv]; n];
    for bi in 0..n {
        if cfg.rpo_idx[bi] == usize::MAX {
            continue;
        }
        for inst in &f.blocks[bi].insts {
            let op = inst_op(inst);
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
                && !blk_def[bi][vi]
            {
                blk_use[bi][vi] = true;
            } else if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                blk_def[bi][vi] = true;
            }
        }
    }
    let mut live_in = blk_use.clone();
    let mut live_out = vec![vec![false; nv]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in cfg.rpo.iter().rev() {
            for &s in &cfg.succs[bi] {
                for vi in 0..nv {
                    if live_in[s][vi] && !live_out[bi][vi] {
                        live_out[bi][vi] = true;
                        changed = true;
                    }
                }
            }
            for vi in 0..nv {
                let want = blk_use[bi][vi] || (live_out[bi][vi] && !blk_def[bi][vi]);
                if want && !live_in[bi][vi] {
                    live_in[bi][vi] = true;
                    changed = true;
                }
            }
        }
    }
    let mut drop_st: Vec<HashSet<usize>> = vec![HashSet::default(); n];
    let mut rem_st = 0usize;
    for &bi in &cfg.rpo {
        let mut live = live_out[bi].clone();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                if !live[vi] {
                    drop_st[bi].insert(ii);
                    rem_st += 1;
                } else {
                    live[vi] = false;
                }
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                live[vi] = true;
            }
        }
    }
    if rem_st > 0 {
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            if !drop_st[bi].is_empty() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop_st[bi].contains(&ii);
                    ii += 1;
                    keep
                });
            }
        }
    }
    // Also drop any Function OpVariable with zero remaining uses.
    let mut used = HashSet::default();
    for b in &f.blocks {
        for inst in &b.insts {
            if inst_op(inst) == OP_VARIABLE {
                continue;
            }
            visit_operands(inst, inst_op(inst), |u| {
                if cands.contains_key(&u) {
                    used.insert(u);
                }
            });
        }
    }
    for b in &mut f.blocks {
        b.insts.retain(|inst| {
            !(inst_op(inst) == OP_VARIABLE
                && (inst.len() == 4 || inst.len() == 5)
                && cands.contains_key(&inst[2])
                && !used.contains(&inst[2]))
        });
    }
    (rem_ld, rem_st)
}
