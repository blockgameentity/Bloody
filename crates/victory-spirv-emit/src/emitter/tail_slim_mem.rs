//! Memory & load optimization sub-pass for [`super::tail_slim`] across
//! `Stage::Compute | Stage::Pixel | Stage::Mesh`:
//! 1. Cross-block `Function`-var dominator store-to-load forwarding + backward
//!    bitset liveness dead-store elimination + dead `Function`-var removal.
//! 2. Dominator-tree immutable load CSE (`UniformConstant` & `NonWritable
//!    StorageBuffer` root-table loads — catches `OpLoad %ulong %448` x11 in
//!    `CS_DepthProcessingHBO` and `OpLoad %18 %3199` x3 in `PS_DeferredTextured`).
//! 3. Dominator-tree `PhysicalStorageBuffer` load CSE within clobber-free
//!    regions (invalidating at loop headers, global stores, atomics, calls,
//!    barriers, image writes).
//! 4. Dominator-tree guarded-PSB-diamond CSE: recognizes
//!    `if (%c) { %p = ConvertUToPtr %addr; %v = Load %p flags } -> %phi = Phi(%v, %def)`
//!    and replaces subsequent identical guarded diamonds with `%phi` when no
//!    global clobber intervenes (catches `CS_DepthProcessingHBO`'s 4x repeated
//!    guarded PSB loads on `%1538`/`%13086`).

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    ModIr, NO_DOM, OP_ACCESS_CHAIN, OP_BRANCH, OP_CONVERT_UTOPTR, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_LOAD, OP_LOOP_MERGE, OP_PHI, OP_SELECTION_MERGE, OP_STORE, SC_PSB, apply_replacements,
    build_cfg, inst_op, is_global_clobber,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MemStats {
    pub(super) fn_loads_fwd: usize,
    pub(super) fn_stores_dead: usize,
    pub(super) fn_vars_dropped: usize,
    pub(super) imm_loads_cse: usize,
    pub(super) psb_loads_cse: usize,
    pub(super) guarded_psb_cse: usize,
}

impl MemStats {
    pub(super) fn any(self) -> bool {
        self.fn_loads_fwd
            + self.fn_stores_dead
            + self.fn_vars_dropped
            + self.imm_loads_cse
            + self.psb_loads_cse
            + self.guarded_psb_cse
            > 0
    }
}

#[path = "tail_slim_mem_dse.rs"]
mod dse;

use dse::{collect_promotable_fn_vars, eliminate_dead_fn_stores};

#[derive(Clone, Hash, PartialEq, Eq)]
struct LoadKey {
    ty: u32,
    ptr: u32,
    flags: Vec<u32>,
}

#[path = "tail_slim_mem_guard.rs"]
mod guard;

use guard::{GuardedMatch, GuardedPsbKey, match_guarded_psb};

pub(super) fn run(m: &mut ModIr) -> MemStats {
    let mut stats = MemStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let type_of_snap = m.type_of.clone();
    let ptr_sc_snap = m.ptr_sc.clone();
    let var_sc_snap = m.var_sc.clone();

    // Immutable metadata snapshot for `is_immutable_ptr` checks.
    let mut ac_base_all: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
    for f in &m.funcs {
        for b in &f.blocks {
            for ins in &b.insts {
                let op = inst_op(ins);
                if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4 {
                    ac_base_all.insert(ins[2], (ins[3], ins[4..].to_vec()));
                }
            }
        }
    }
    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    for f in &m.funcs {
        for b in &f.blocks {
            for ins in &b.insts {
                if inst_op(ins) == OP_LOAD
                    && ins.len() >= 4
                    && !ins.get(4).is_some_and(|&fl| (fl & 1) != 0)
                    && m.is_immutable_ptr(ins[3], &ac_base_all)
                {
                    imm_ptrs.insert(ins[3]);
                }
            }
        }
    }

    for f in &mut m.funcs {
        if f.blocks.is_empty() {
            continue;
        }
        let cfg = build_cfg(&f.blocks);
        let n = f.blocks.len();
        let (promo_vars, id_to_bit, local_vars) = collect_promotable_fn_vars(&f.blocks);
        let words_per_var = promo_vars.len().div_ceil(64);

        // Precompute loop headers and OpConvertUToPtr addresses.
        let mut is_loop_hdr = vec![false; n];
        let mut utoptr_addr: HashMap<u32, u32> = HashMap::default();
        for (i, b) in f.blocks.iter().enumerate() {
            for ins in &b.insts {
                if inst_op(ins) == OP_LOOP_MERGE {
                    is_loop_hdr[i] = true;
                } else if inst_op(ins) == OP_CONVERT_UTOPTR && ins.len() == 4 {
                    utoptr_addr.insert(ins[2], ins[3]);
                }
            }
        }
        // Mark any block reachable from a backedge or loop body header as clobbering
        // if it has multiple predecessors.
        let mut has_loop_store = vec![false; n];
        if !promo_vars.is_empty() {
            for (i, b) in f.blocks.iter().enumerate() {
                if is_loop_hdr[i] && cfg.preds[i].len() > 1 {
                    let _ = b;
                    has_loop_store[i] = true;
                }
            }
        }

        // Precompute per-block global clobber flag and written local-var bitmask.
        let mut blk_global_clobber = vec![false; n];
        let mut blk_fn_writes: Vec<u64> = vec![0; n];
        let mut blk_fn_writes_overflow = vec![false; n];
        for (i, b) in f.blocks.iter().enumerate() {
            for ins in &b.insts {
                if is_global_clobber(ins, &local_vars) {
                    blk_global_clobber[i] = true;
                }
                if inst_op(ins) == OP_STORE
                    && ins.len() >= 3
                    && let Some(&bit) = id_to_bit.get(&ins[1])
                {
                    if bit < 64 {
                        blk_fn_writes[i] |= 1u64 << bit;
                    } else {
                        blk_fn_writes_overflow[i] = true;
                    }
                }
            }
        }
        // Returns `(clear_psb, written_fn_mask, overflow_fn)` over all blocks
        // strictly between `idom[u]` and `u` (excluding `idom[u]` and `u`).
        let dag_between_clobbers = |u: usize| -> (bool, u64, bool) {
            let dom = cfg.idom[u];
            if dom == NO_DOM || dom == u || is_loop_hdr[u] {
                return (true, u64::MAX, true);
            }
            let mut work: Vec<usize> = Vec::new();
            let mut seen: HashSet<usize> = HashSet::default();
            for &p in &cfg.preds[u] {
                if p != dom && seen.insert(p) {
                    work.push(p);
                }
            }
            let mut clobber_g = false;
            let mut wmask = 0u64;
            let mut overflow = false;
            while let Some(b) = work.pop() {
                if seen.len() > 32 || is_loop_hdr[b] || cfg.rpo_pos[b] == NO_DOM {
                    return (true, u64::MAX, true);
                }
                if blk_global_clobber[b] {
                    clobber_g = true;
                }
                wmask |= blk_fn_writes[b];
                overflow |= blk_fn_writes_overflow[b];
                for &p in &cfg.preds[b] {
                    if p != dom && seen.insert(p) {
                        work.push(p);
                    }
                }
            }
            (clobber_g, wmask, overflow)
        };

        // Precompute guarded-PSB diamonds before modifying blocks.
        let mut guarded_matches: HashMap<usize, (GuardedPsbKey, GuardedMatch)> = HashMap::default();
        for i in 0..n {
            if cfg.rpo_pos[i] == NO_DOM {
                continue;
            }
            if let Some(gm) =
                match_guarded_psb(&f.blocks, &cfg, i, &utoptr_addr, &ptr_sc_snap, &type_of_snap)
            {
                guarded_matches.insert(i, gm);
            }
        }
        let guarded_arms: HashSet<usize> =
            guarded_matches.values().map(|(_, gm)| gm.arm_idx).collect();

        // Determine which functions contain any global clobber in loops; for each
        // dominator DFS frame we undo our edits cleanly.
        let mut imm_map: HashMap<LoadKey, u32> = HashMap::default();
        let mut psb_map: HashMap<LoadKey, u32> = HashMap::default();
        let mut fn_map: HashMap<u32, u32> = HashMap::default();
        let mut g_map: HashMap<GuardedPsbKey, (u32, u32)> = HashMap::default();
        let mut psb_epoch = 0usize;
        let mut psb_epochs: Vec<usize> = Vec::new();
        let mut fn_epoch = 0usize;
        let mut fn_epochs: Vec<usize> = Vec::new();

        // Track dead Function stores in this pass via separate backward liveness below.
        let mut drop_insts: HashSet<(usize, usize)> = HashSet::default();
        let mut bypass_guarded: Vec<(usize, usize, usize, u32)> = Vec::new();

        enum Undo {
            Imm(LoadKey),
            Psb(LoadKey, usize),
            PsbRestore(HashMap<LoadKey, u32>),
            FnInsert(u32, Option<u32>, usize),
            FnRestore(HashMap<u32, u32>),
            Guarded(GuardedPsbKey, usize),
            GuardedRestore(HashMap<GuardedPsbKey, (u32, u32)>),
            EpochPop,
        }

        type DomFrame = (usize, bool, Vec<Undo>, Option<(GuardedPsbKey, (u32, u32))>);
        let mut stk: Vec<DomFrame> = vec![(0, false, Vec::new(), None)];
        if cfg.rpo_pos[0] != NO_DOM {
            while let Some((u, done, mut undo, enter_guarded)) = stk.pop() {
                if done {
                    while let Some(rec) = undo.pop() {
                        match rec {
                            Undo::Imm(k) => {
                                imm_map.remove(&k);
                            }
                            Undo::Psb(k, ep) => {
                                if ep == psb_epoch {
                                    psb_map.remove(&k);
                                }
                            }
                            Undo::PsbRestore(old) => {
                                psb_map = old;
                            }
                            Undo::FnInsert(v, old, ep) => {
                                if ep == fn_epoch {
                                    if let Some(ov) = old {
                                        fn_map.insert(v, ov);
                                    } else {
                                        fn_map.remove(&v);
                                    }
                                }
                            }
                            Undo::FnRestore(old) => {
                                fn_map = old;
                            }
                            Undo::Guarded(k, ep) => {
                                if ep == psb_epoch {
                                    g_map.remove(&k);
                                }
                            }
                            Undo::GuardedRestore(old) => {
                                g_map = old;
                            }
                            Undo::EpochPop => {
                                psb_epoch = psb_epochs.pop().unwrap_or(0);
                                fn_epoch = fn_epochs.pop().unwrap_or(0);
                            }
                        }
                    }
                    continue;
                }

                // Clear only what paths between `idom[u]` and `u` can actually clobber!
                // Unrelated read-only diamonds preserve `psb_map`, `g_map`, and `fn_map`.
                let is_merge = cfg.preds[u].len() > 1;
                if is_loop_hdr[u] || is_merge {
                    let (clobber_g, fn_wmask, fn_overflow) = if is_loop_hdr[u] {
                        (true, u64::MAX, true)
                    } else {
                        dag_between_clobbers(u)
                    };
                    if clobber_g {
                        let old_psb = std::mem::take(&mut psb_map);
                        let old_g = std::mem::take(&mut g_map);
                        psb_epochs.push(psb_epoch);
                        psb_epoch += 1;
                        fn_epochs.push(fn_epoch);
                        undo.push(Undo::EpochPop);
                        undo.push(Undo::PsbRestore(old_psb));
                        undo.push(Undo::GuardedRestore(old_g));
                    }
                    if fn_overflow {
                        let old_fn = std::mem::take(&mut fn_map);
                        psb_epochs.push(psb_epoch);
                        fn_epochs.push(fn_epoch);
                        fn_epoch += 1;
                        undo.push(Undo::EpochPop);
                        undo.push(Undo::FnRestore(old_fn));
                    } else if fn_wmask != 0 {
                        let killed: Vec<u32> = fn_map
                            .keys()
                            .copied()
                            .filter(|v| {
                                id_to_bit
                                    .get(v)
                                    .is_none_or(|&bit| bit >= 64 || (fn_wmask & (1u64 << bit)) != 0)
                            })
                            .collect();
                        for v in killed {
                            let prev = fn_map.remove(&v);
                            undo.push(Undo::FnInsert(v, prev, fn_epoch));
                        }
                    }
                }
                if let Some((gk, gv)) = enter_guarded {
                    g_map.insert(gk.clone(), gv);
                    undo.push(Undo::Guarded(gk, psb_epoch));
                }

                let skip_psb_inside = guarded_arms.contains(&u);
                for (ii, ins) in f.blocks[u].insts.iter().enumerate() {
                    let op = inst_op(ins);
                    if op == OP_LOAD && ins.len() >= 4 {
                        let ty = ins[1];
                        let res = ins[2];
                        let ptr = ins[3];
                        let flags = ins[4..].to_vec();
                        let volatile = flags.first().is_some_and(|&fl| (fl & 1) != 0);
                        if volatile {
                            continue;
                        }
                        if imm_ptrs.contains(&ptr) {
                            let key = LoadKey { ty, ptr, flags };
                            if let Some(&prev) = imm_map.get(&key) {
                                repl.insert(res, prev);
                                drop_insts.insert((u, ii));
                                stats.imm_loads_cse += 1;
                            } else {
                                imm_map.insert(key.clone(), res);
                                undo.push(Undo::Imm(key));
                            }
                        } else if local_vars.contains(&ptr) {
                            if let Some(&val) = fn_map.get(&ptr)
                                && type_of_snap.get(&val) == Some(&ty)
                            {
                                repl.insert(res, val);
                                drop_insts.insert((u, ii));
                                stats.fn_loads_fwd += 1;
                            } else {
                                let prev = fn_map.insert(ptr, res);
                                undo.push(Undo::FnInsert(ptr, prev, fn_epoch));
                            }
                        } else if !skip_psb_inside {
                            let psc = var_sc_snap.get(&ptr).copied().or_else(|| {
                                type_of_snap.get(&ptr).and_then(|pt| ptr_sc_snap.get(pt).map(|x| x.0))
                            });
                            if psc == Some(SC_PSB) {
                                let key = LoadKey { ty, ptr, flags };
                                if let Some(&prev) = psb_map.get(&key) {
                                    repl.insert(res, prev);
                                    drop_insts.insert((u, ii));
                                    stats.psb_loads_cse += 1;
                                } else {
                                    psb_map.insert(key.clone(), res);
                                    undo.push(Undo::Psb(key, psb_epoch));
                                }
                            }
                        }
                    } else if op == OP_STORE && ins.len() >= 3 && local_vars.contains(&ins[1]) {
                        let prev = fn_map.insert(ins[1], ins[2]);
                        undo.push(Undo::FnInsert(ins[1], prev, fn_epoch));
                    } else if is_global_clobber(ins, &local_vars) && !skip_psb_inside {
                        if !psb_map.is_empty() {
                            let old_psb = std::mem::take(&mut psb_map);
                            undo.push(Undo::PsbRestore(old_psb));
                        }
                        if !g_map.is_empty() {
                            let old_g = std::mem::take(&mut g_map);
                            undo.push(Undo::GuardedRestore(old_g));
                        }
                        psb_epochs.push(psb_epoch);
                        fn_epochs.push(fn_epoch);
                        psb_epoch += 1;
                        undo.push(Undo::EpochPop);
                    }
                }

                // Check guarded PSB diamond rooted at `u`.
                // Note: record on `u` only AFTER checking clobbers in `u`'s body;
                // because `arm` is a pure PSB load with no clobbers, its result
                // is valid at `merge_idx` (a child in `dom_kids[u]`).
                let mut child_guarded: Option<(GuardedPsbKey, GuardedMatch)> = None;
                if let Some((key, gm)) = guarded_matches.get(&u) {
                    if let Some(&(prev_phi, prev_ty)) = g_map.get(key)
                        && prev_ty == gm.phi_ty
                    {
                        repl.insert(gm.phi_res, prev_phi);
                        bypass_guarded.push((u, gm.arm_idx, gm.merge_idx, gm.phi_res));
                        stats.guarded_psb_cse += 1;
                    } else {
                        child_guarded = Some((key.clone(), *gm));
                    }
                }

                // Push frame back for undo AFTER children finish.
                stk.push((u, true, undo, None));

                // Visit `dom_kids[u]`; if `u` defines a guarded PSB diamond, pass
                // its fact ONLY to `gm.merge_idx` so it activates after the merge
                // clear and stays live across `gm.merge_idx`'s dominator subtree.
                if let Some((key, gm)) = child_guarded {
                    for &v in &cfg.dom_kids[u] {
                        if v == gm.merge_idx {
                            stk.push((v, false, Vec::new(), Some((key.clone(), (gm.phi_res, gm.phi_ty)))));
                        } else {
                            stk.push((v, false, Vec::new(), None));
                        }
                    }
                } else {
                    for &v in &cfg.dom_kids[u] {
                        stk.push((v, false, Vec::new(), None));
                    }
                }
            }
        }

        // Apply guarded-diamond bypasses (convert `H` to `OpBranch merge_lbl`,
        // delete `OpPhi` in `merge_lbl`, and drop now-unreachable `arm_idx`).
        if !bypass_guarded.is_empty() {
            let mut drop_blocks: HashSet<usize> = HashSet::default();
            for (h_idx, arm_idx, merge_idx, phi_res) in bypass_guarded {
                let merge_lbl = f.blocks[merge_idx].label;
                let hb = &mut f.blocks[h_idx];
                if hb.insts.len() >= 2
                    && inst_op(&hb.insts[hb.insts.len() - 2]) == OP_SELECTION_MERGE
                {
                    hb.insts.remove(hb.insts.len() - 2);
                }
                if let Some(last) = hb.insts.last_mut() {
                    *last = super::ir::enc(OP_BRANCH, &[merge_lbl]);
                }
                f.blocks[merge_idx]
                    .insts
                    .retain(|ins| !(inst_op(ins) == OP_PHI && ins.len() >= 3 && ins[2] == phi_res));
                drop_blocks.insert(arm_idx);
            }
            if !drop_insts.is_empty() {
                for (bi, b) in f.blocks.iter_mut().enumerate() {
                    if drop_blocks.contains(&bi) {
                        continue;
                    }
                    let mut idx = 0usize;
                    b.insts.retain(|_| {
                        let keep = !drop_insts.contains(&(bi, idx));
                        idx += 1;
                        keep
                    });
                }
            }
            let mut bi = 0usize;
            f.blocks.retain(|_| {
                let keep = !drop_blocks.contains(&bi);
                bi += 1;
                keep
            });
        } else if !drop_insts.is_empty() {
            for (bi, b) in f.blocks.iter_mut().enumerate() {
                let mut idx = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop_insts.contains(&(bi, idx));
                    idx += 1;
                    keep
                });
            }
        }

        // Backward bitset liveness DSE + dead `Function`-var removal.
        if words_per_var > 0 && words_per_var <= 32 {
            eliminate_dead_fn_stores(
                &mut f.blocks,
                &id_to_bit,
                &local_vars,
                words_per_var,
                &mut stats,
            );
        }
    }

    apply_replacements(&mut m.funcs, &repl);
    stats
}

#[cfg(test)]
#[path = "tail_slim_mem_tests.rs"]
mod w11_tests;
