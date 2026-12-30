//! Memory & load optimization sub-pass for [`super::tiled_dof_slim`]:
//! 1. Dominator-tree immutable load CSE (`UniformConstant`, `NonWritable
//!    StorageBuffer`, and immutable `Input` builtins).
//! 2. Clobber-safe `PhysicalStorageBuffer` load CSE:
//!    - Keys on `(ty, ptr, flags)` AND `(ty, addr, flags)` through `OpConvertUToPtr`.
//!    - Strictly invalidates on global stores, non-Workgroup atomics, non-readonly
//!      calls, and loop headers.
//!    - Safely crosses Workgroup-only `OpControlBarrier` / `OpAtomic*` when
//!      [`super::ir::may_have_psb_write`] proves NO PSB write is reachable from
//!      entry to the block (catches `9c6a0916b376a83f`'s 12 duplicate `v4uint`
//!      descriptor loads across lines 1243..4535!).
//! 3. Cross-block `Function`-variable dominator store-to-load forwarding,
//!    redundant same-value store elimination, backward bitset liveness DSE,
//!    and dead `Function`-variable removal.

use victory_spirv::det::{HashMap, HashSet};

use super::super::compute_opt::visit_value_uses;
use super::ir::{
    ModIr, NO_DOM, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_FUNCTION_CALL, OP_IADD, OP_IN_BOUNDS_AC, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_STORE, OP_VARIABLE, SC_FUNCTION, SC_INPUT, SC_PRIVATE, SC_WORKGROUP,
    SCOPE_WORKGROUP, WG_ONLY_SEM_MASK, apply_replacements, build_cfg, inst_op, is_atomic_op,
    may_have_psb_write,
};

#[path = "tiled_dof_slim_mem_ext.rs"]
mod ext;

use self::ext::{canon_addr, has_psb_write_between, is_blk_psb_write};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MemStats {
    pub(super) imm_loads_cse: usize,
    pub(super) psb_loads_cse: usize,
    pub(super) fn_loads_fwd: usize,
    pub(super) fn_stores_dead: usize,
    pub(super) fn_vars_dropped: usize,
}

impl MemStats {
    pub(super) fn any(self) -> bool {
        self.imm_loads_cse
            + self.psb_loads_cse
            + self.fn_loads_fwd
            + self.fn_stores_dead
            + self.fn_vars_dropped
            > 0
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct LoadKey {
    ty: u32,
    key: u32,
    flags: Vec<u32>,
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct BaseOffKey {
    ty: u32,
    base: u32,
    off: u64,
    flags: Vec<u32>,
}

fn collect_eligible_fn_vars(blocks: &[super::ir::Block]) -> (Vec<u32>, HashMap<u32, usize>) {
    let mut vars: Vec<u32> = Vec::new();
    let mut vset: HashSet<u32> = HashSet::default();
    for b in blocks {
        for iw in &b.insts {
            if inst_op(iw) == OP_VARIABLE && iw.len() >= 4 && iw[3] == SC_FUNCTION {
                vars.push(iw[2]);
                vset.insert(iw[2]);
            }
        }
    }
    if vars.is_empty() {
        return (vars, HashMap::default());
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    for b in blocks {
        for iw in &b.insts {
            let op = inst_op(iw);
            if op == OP_LOAD && iw.len() >= 4 && vset.contains(&iw[3]) {
                if iw.get(4).is_some_and(|&fl| (fl & 1) != 0) {
                    escaped.insert(iw[3]);
                }
                continue;
            }
            if op == OP_STORE && iw.len() >= 3 && vset.contains(&iw[1]) {
                if iw.get(3).is_some_and(|&fl| (fl & 1) != 0) {
                    escaped.insert(iw[1]);
                }
                if vset.contains(&iw[2]) {
                    escaped.insert(iw[2]);
                }
                continue;
            }
            let _ = visit_value_uses(op as u16, &iw[1..], |id| {
                if vset.contains(&id) {
                    escaped.insert(id);
                }
            });
        }
    }
    vars.retain(|v| !escaped.contains(v));
    let idx: HashMap<u32, usize> = vars.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    (vars, idx)
}

fn is_wg_only_barrier(m: &ModIr, iw: &[u32]) -> bool {
    let op = inst_op(iw);
    if op == OP_CONTROL_BARRIER && iw.len() == 4 {
        let exec_wg = m.const_int.get(&iw[1]).is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64);
        let mem_wg = m.const_int.get(&iw[2]).is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64);
        let sem_ok = m.const_int.get(&iw[3]).is_some_and(|&(_, v)| (v as u32 & !WG_ONLY_SEM_MASK) == 0);
        exec_wg && mem_wg && sem_ok
    } else if op == OP_MEMORY_BARRIER && iw.len() == 3 {
        let mem_wg = m.const_int.get(&iw[1]).is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64);
        let sem_ok = m.const_int.get(&iw[2]).is_some_and(|&(_, v)| (v as u32 & !WG_ONLY_SEM_MASK) == 0);
        mem_wg && sem_ok
    } else {
        false
    }
}

pub(super) fn run_mode(
    m: &mut ModIr,
    do_imm: bool,
    do_builtins: bool,
    do_psb: bool,
    do_fn: bool,
) -> MemStats {
    let mut stats = MemStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();

    for fi in 0..m.funcs.len() {
        if m.funcs[fi].blocks.is_empty() {
            continue;
        }
        let cfg = build_cfg(&m.funcs[fi].blocks);
        let n = m.funcs[fi].blocks.len();
        let may_w = may_have_psb_write(m, &m.funcs[fi], &cfg);

        let mut ac_map: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
        let mut utoptr_addr: HashMap<u32, u32> = HashMap::default();
        let mut addr_add: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut is_loop_hdr = vec![false; n];
        for (bi, b) in m.funcs[fi].blocks.iter().enumerate() {
            for iw in &b.insts {
                let op = inst_op(iw);
                if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC) && iw.len() >= 4 {
                    ac_map.insert(iw[2], (iw[3], iw[4..].to_vec()));
                } else if op == OP_CONVERT_UTOPTR && iw.len() == 4 {
                    utoptr_addr.insert(iw[2], iw[3]);
                } else if op == OP_IADD && iw.len() == 5 && m.int_width.get(&iw[1]) == Some(&64) {
                    addr_add.insert(iw[2], (iw[3], iw[4]));
                } else if op == OP_LOOP_MERGE {
                    is_loop_hdr[bi] = true;
                }
            }
        }
        let blk_writes: Vec<bool> = m.funcs[fi]
            .blocks
            .iter()
            .map(|b| is_blk_psb_write(m, b, &ac_map))
            .collect();

        // 1. Dominator-tree immutable + clobber-safe PSB load CSE.
        let mut imm_map: HashMap<LoadKey, u32> = HashMap::default();
        let mut psb_ptr_map: HashMap<LoadKey, u32> = HashMap::default();
        let mut psb_addr_map: HashMap<LoadKey, u32> = HashMap::default();
        let mut psb_bo_map: HashMap<BaseOffKey, u32> = HashMap::default();
        let mut drop_insts: HashMap<usize, HashSet<usize>> = HashMap::default();
        if !do_imm && !do_psb {
            // Skip load CSE pass completely when neither mode is requested.
        } else {

        // Pre-order DFS over the dominator tree for exact scoping.
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        let mut saved_imm: Vec<Vec<(LoadKey, Option<u32>)>> = Vec::new();
        type PsbSnap = (HashMap<LoadKey, u32>, HashMap<LoadKey, u32>, HashMap<BaseOffKey, u32>);
        let mut saved_psb_snap: Vec<PsbSnap> = Vec::new();
        while let Some((bi, leaving)) = stack.pop() {
            if leaving {
                if let Some(undo) = saved_imm.pop() {
                    for (k, prev) in undo {
                        match prev {
                            Some(v) => { imm_map.insert(k, v); }
                            None => { imm_map.remove(&k); }
                        }
                    }
                }
                if let Some((pp, pa, pb)) = saved_psb_snap.pop() {
                    psb_ptr_map = pp;
                    psb_addr_map = pa;
                    psb_bo_map = pb;
                }
                continue;
            }
            stack.push((bi, true));
            let mut undo_imm: Vec<(LoadKey, Option<u32>)> = Vec::new();
            let snap_psb = (psb_ptr_map.clone(), psb_addr_map.clone(), psb_bo_map.clone());

            // Invalidate PSB cache at loop headers or when a write may occur between idom and bi.
            if is_loop_hdr[bi] {
                psb_ptr_map.clear();
                psb_addr_map.clear();
                psb_bo_map.clear();
            } else if cfg.preds[bi].len() > 1 {
                let idom = cfg.idom[bi];
                if idom == NO_DOM || has_psb_write_between(&cfg, &blk_writes, idom, bi) {
                    psb_ptr_map.clear();
                    psb_addr_map.clear();
                    psb_bo_map.clear();
                }
            }

            let mut blk_may_w = if bi == 0 { false } else { cfg.preds[bi].iter().any(|&p| may_w[p]) };
            for (ii, iw) in m.funcs[fi].blocks[bi].insts.iter().enumerate() {
                let op = inst_op(iw);
                if op == OP_LOAD && iw.len() >= 4 {
                    let volatile = iw.get(4).is_some_and(|&fl| (fl & 1) != 0);
                    if volatile {
                        continue;
                    }
                    let (ty, dst, ptr) = (iw[1], iw[2], iw[3]);
                    let flags = iw[4..].to_vec();
                    let is_builtin = m.var_sc.get(&ptr) == Some(&SC_INPUT);
                    if do_imm && (do_builtins || !is_builtin) && m.is_immutable_ptr(ptr, &ac_map) {
                        let k = LoadKey { ty, key: ptr, flags };
                        if let Some(&prev) = imm_map.get(&k) {
                            repl.insert(dst, prev);
                            drop_insts.entry(bi).or_default().insert(ii);
                            stats.imm_loads_cse += 1;
                        } else {
                            let old = imm_map.insert(k.clone(), dst);
                            undo_imm.push((k, old));
                        }
                        continue;
                    }
                    if do_psb && m.is_psb_ptr(ptr, &ac_map) {
                        let kp = LoadKey { ty, key: ptr, flags: flags.clone() };
                        let ka = utoptr_addr.get(&ptr).map(|&a| LoadKey { ty, key: a, flags: flags.clone() });
                        let kbo = utoptr_addr.get(&ptr).map(|&a| {
                            let (base, off) = canon_addr(m, &addr_add, a);
                            BaseOffKey { ty, base, off, flags }
                        });
                        if let Some(&prev) = psb_ptr_map.get(&kp) {
                            repl.insert(dst, prev);
                            drop_insts.entry(bi).or_default().insert(ii);
                            stats.psb_loads_cse += 1;
                        } else if let Some(ref ka) = ka
                            && let Some(&prev) = psb_addr_map.get(ka)
                        {
                            repl.insert(dst, prev);
                            drop_insts.entry(bi).or_default().insert(ii);
                            stats.psb_loads_cse += 1;
                        } else if let Some(ref kbo) = kbo
                            && let Some(&prev) = psb_bo_map.get(kbo)
                        {
                            repl.insert(dst, prev);
                            drop_insts.entry(bi).or_default().insert(ii);
                            stats.psb_loads_cse += 1;
                        } else {
                            psb_ptr_map.insert(kp, dst);
                            if let Some(ka) = ka {
                                psb_addr_map.insert(ka, dst);
                            }
                            if let Some(kbo) = kbo {
                                psb_bo_map.insert(kbo, dst);
                            }
                        }
                    }
                } else if op == OP_STORE && iw.len() >= 2 {
                    let sc = m
                        .type_of
                        .get(&iw[1])
                        .and_then(|t| m.ptr_sc.get(t))
                        .copied()
                        .or_else(|| m.var_sc.get(&iw[1]).copied());
                    if !matches!(sc, Some(SC_FUNCTION | SC_PRIVATE | SC_WORKGROUP)) {
                        psb_ptr_map.clear();
                        psb_addr_map.clear();
                        psb_bo_map.clear();
                        blk_may_w = true;
                    }
                } else if matches!(op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED) {
                    psb_ptr_map.clear();
                    psb_addr_map.clear();
                    psb_bo_map.clear();
                    blk_may_w = true;
                } else if is_atomic_op(op) {
                    let ptr = iw.get(3).copied().unwrap_or(0);
                    let is_wg_ptr = m.var_sc.get(&ptr) == Some(&SC_WORKGROUP)
                        || ac_map.get(&ptr).is_some_and(|(b, _)| m.var_sc.get(b) == Some(&SC_WORKGROUP));
                    let scope_wg = iw.get(4).is_some_and(|s| {
                        m.const_int.get(s).is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64)
                    });
                    if !(is_wg_ptr && scope_wg) {
                        psb_ptr_map.clear();
                        psb_addr_map.clear();
                        psb_bo_map.clear();
                        blk_may_w = true;
                    }
                } else if op == OP_FUNCTION_CALL && iw.len() >= 4 {
                    if !m.readonly_fns.contains(&iw[3]) {
                        psb_ptr_map.clear();
                        psb_addr_map.clear();
                        psb_bo_map.clear();
                        blk_may_w = true;
                    }
                } else if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER)
                    && (blk_may_w || !is_wg_only_barrier(m, iw))
                {
                    psb_ptr_map.clear();
                    psb_addr_map.clear();
                    psb_bo_map.clear();
                }
            }
            saved_imm.push(undo_imm);
            saved_psb_snap.push(snap_psb);
            for &ch in cfg.dom_children[bi].iter().rev() {
                stack.push((ch, false));
            }
        }
        }

        // 2. Cross-block Function-variable store-to-load forwarding & same-value store drop.
        let (fn_vars, var_idx) = if do_fn {
            collect_eligible_fn_vars(&m.funcs[fi].blocks)
        } else {
            (Vec::new(), HashMap::default())
        };
        if !fn_vars.is_empty() {
            // Forward must-reach values along CFG using a simple lattice:
            // None = unvisited, Some(None) = top (conflicting), Some(Some(val)) = exact value.
            type Lat = Option<Option<u32>>;
            let mut in_val: Vec<HashMap<u32, u32>> = vec![HashMap::default(); n];
            let mut out_val: Vec<HashMap<u32, u32>> = vec![HashMap::default(); n];
            let mut out_init = vec![false; n];
            let mut changed = true;
            let mut iters = 0usize;
            while changed && iters < 12 {
                changed = false;
                iters += 1;
                for &bi in &cfg.rpo {
                    let mut cur: HashMap<u32, u32> = HashMap::default();
                    if !cfg.preds[bi].is_empty() {
                        let mut lat: HashMap<u32, Lat> = HashMap::default();
                        let mut any_vis = false;
                        for &p in &cfg.preds[bi] {
                            if !out_init[p] {
                                continue;
                            }
                            if !any_vis {
                                any_vis = true;
                                for (&v, &val) in &out_val[p] {
                                    lat.insert(v, Some(Some(val)));
                                }
                            } else {
                                lat.retain(|v, state| {
                                    matches!(
                                        (*state, out_val[p].get(v).copied()),
                                        (Some(Some(a)), Some(b)) if a == b
                                    )
                                });
                            }
                        }
                        if any_vis {
                            for (v, st) in lat {
                                if let Some(Some(val)) = st {
                                    cur.insert(v, val);
                                }
                            }
                        }
                    }
                    in_val[bi] = cur.clone();
                    for iw in &m.funcs[fi].blocks[bi].insts {
                        if inst_op(iw) == OP_STORE && iw.len() >= 3 && var_idx.contains_key(&iw[1]) {
                            cur.insert(iw[1], iw[2]);
                        }
                    }
                    if !out_init[bi] || cur != out_val[bi] {
                        out_init[bi] = true;
                        out_val[bi] = cur;
                        changed = true;
                    }
                }
            }

            // Apply forwarding & redundant same-value store removal.
            for (bi, b) in m.funcs[fi].blocks.iter().enumerate() {
                if !cfg.reachable[bi] {
                    continue;
                }
                let mut cur = in_val[bi].clone();
                for (ii, iw) in b.insts.iter().enumerate() {
                    let op = inst_op(iw);
                    if op == OP_STORE && iw.len() >= 3 && var_idx.contains_key(&iw[1]) {
                        if cur.get(&iw[1]) == Some(&iw[2]) {
                            drop_insts.entry(bi).or_default().insert(ii);
                            stats.fn_stores_dead += 1;
                        } else {
                            cur.insert(iw[1], iw[2]);
                        }
                    } else if op == OP_LOAD && iw.len() >= 4 && var_idx.contains_key(&iw[3])
                        && let Some(&val) = cur.get(&iw[3])
                    {
                        repl.insert(iw[2], val);
                        drop_insts.entry(bi).or_default().insert(ii);
                        stats.fn_loads_fwd += 1;
                    }
                }
            }
        }

        // Remove dropped instructions from step 1 & 2.
        for (bi, ds) in drop_insts {
            let mut out = Vec::with_capacity(m.funcs[fi].blocks[bi].insts.len());
            for (ii, iw) in m.funcs[fi].blocks[bi].insts.drain(..).enumerate() {
                if !ds.contains(&ii) {
                    out.push(iw);
                }
            }
            m.funcs[fi].blocks[bi].insts = out;
        }

        // Apply replacements before liveness DSE so forwarded loads stop keeping stores live.
        apply_replacements(m, &repl);
        repl.clear();

        // 3. Backward bitset liveness DSE for eligible Function variables.
        let (fn_vars, var_idx) = if do_fn {
            collect_eligible_fn_vars(&m.funcs[fi].blocks)
        } else {
            (Vec::new(), HashMap::default())
        };
        if !fn_vars.is_empty() {
            let words = fn_vars.len().div_ceil(64);
            let mut use_b = vec![vec![0u64; words]; n];
            let mut def_b = vec![vec![0u64; words]; n];
            for (bi, b) in m.funcs[fi].blocks.iter().enumerate() {
                for iw in &b.insts {
                    let op = inst_op(iw);
                    if op == OP_LOAD && iw.len() >= 4
                        && let Some(&idx) = var_idx.get(&iw[3])
                    {
                        let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                        if (def_b[bi][w] & bit) == 0 {
                            use_b[bi][w] |= bit;
                        }
                    } else if op == OP_STORE && iw.len() >= 3
                        && let Some(&idx) = var_idx.get(&iw[1])
                    {
                        def_b[bi][idx / 64] |= 1u64 << (idx % 64);
                    }
                }
            }
            let mut live_in = vec![vec![0u64; words]; n];
            let mut live_out = vec![vec![0u64; words]; n];
            let mut changed = true;
            while changed {
                changed = false;
                for &bi in cfg.rpo.iter().rev() {
                    let mut out = vec![0u64; words];
                    for &s in &cfg.succs[bi] {
                        for k in 0..words {
                            out[k] |= live_in[s][k];
                        }
                    }
                    let mut lin = vec![0u64; words];
                    for k in 0..words {
                        lin[k] = use_b[bi][k] | (out[k] & !def_b[bi][k]);
                    }
                    if out != live_out[bi] || lin != live_in[bi] {
                        live_out[bi] = out;
                        live_in[bi] = lin;
                        changed = true;
                    }
                }
            }
            let mut ever_loaded = vec![false; fn_vars.len()];
            for (bi, b) in m.funcs[fi].blocks.iter_mut().enumerate() {
                let mut live = live_out[bi].clone();
                let mut keep = vec![true; b.insts.len()];
                for (ii, iw) in b.insts.iter().enumerate().rev() {
                    let op = inst_op(iw);
                    if op == OP_STORE && iw.len() >= 3
                        && let Some(&idx) = var_idx.get(&iw[1])
                    {
                        let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                        if (live[w] & bit) == 0 {
                            keep[ii] = false;
                            stats.fn_stores_dead += 1;
                        } else {
                            live[w] &= !bit;
                        }
                    } else if op == OP_LOAD && iw.len() >= 4
                        && let Some(&idx) = var_idx.get(&iw[3])
                    {
                        ever_loaded[idx] = true;
                        live[idx / 64] |= 1u64 << (idx % 64);
                    }
                }
                if keep.iter().any(|&k| !k) {
                    let mut out = Vec::with_capacity(b.insts.len());
                    for (ii, iw) in b.insts.drain(..).enumerate() {
                        if keep[ii] {
                            out.push(iw);
                        }
                    }
                    b.insts = out;
                }
            }
            // Drop Function OpVariables that are never loaded anywhere.
            let dead_vars: HashSet<u32> = fn_vars
                .iter()
                .enumerate()
                .filter(|&(i, _)| !ever_loaded[i])
                .map(|(_, &v)| v)
                .collect();
            if !dead_vars.is_empty() {
                for b in &mut m.funcs[fi].blocks {
                    b.insts.retain(|iw| {
                        let op = inst_op(iw);
                        if op == OP_VARIABLE && iw.len() >= 4 && dead_vars.contains(&iw[2]) {
                            stats.fn_vars_dropped += 1;
                            return false;
                        }
                        !(op == OP_STORE && iw.len() >= 3 && dead_vars.contains(&iw[1]))
                    });
                }
            }
        }
    }

    if !repl.is_empty() {
        apply_replacements(m, &repl);
    }
    stats
}
