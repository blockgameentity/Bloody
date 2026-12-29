//! Function-local scalar variable optimization for `VICTORY_PROBES_SLIM=1`.
//!
//! Targets the thousands of residual `StorageClass::Function` `OpLoad`/`OpStore`
//! instructions remaining in `indirect_light_probes` after `mem2reg`/`fn_mem_opt`
//! (`c5860430`: 3,909 stores / 3,358 loads across 91 locals; `3e239f11`: 2,816
//! stores / 2,186 loads).
//!
//! Because `StorageClass::Function` is strictly invocation-private, barriers
//! (`OpControlBarrier`, `OpMemoryBarrier`) do NOT observe or mutate it; only
//! passing a local variable pointer to `OpFunctionCall` (or `OpAccessChain`)
//! escapes it. We restrict strictly to non-escaping scalar 32-bit/bool locals:
//! 1. Same-block load-after-store and load-after-load forwarding.
//! 2. Cross-block single-dominating-store forwarding (when no other store to the
//!    same variable reaches the load — proven by immediate-dom + store-count == 1).
//! 3. Reverse-CFG bitset liveness dead-store elimination (removes overwritten or
//!    never-read stores across arbitrary loops and barriers).
//! 4. Write-only / unused `Function` variable declaration removal.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{find_functions, to_words};
use super::ir::{
    FnCfg, ModInfo, OP_ACCESS_CHAIN, OP_FUNCTION_CALL, OP_LOAD, OP_STORE, OP_VARIABLE,
    SC_FUNCTION, rebuild_module,
};
use super::ops::{apply_subst_to_fn, visit_uses};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnStats {
    pub(super) fwd_loads: usize,
    pub(super) dead_stores: usize,
    pub(super) dead_vars: usize,
    pub(super) single_def_fwd: usize,
    pub(super) ssa_vars: usize,
    pub(super) ssa_phis: usize,
}

impl FnStats {
    pub(super) fn any(self) -> bool {
        self.fwd_loads > 0
            || self.dead_stores > 0
            || self.dead_vars > 0
            || self.single_def_fwd > 0
            || self.ssa_vars > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.fwd_loads += o.fwd_loads;
        self.dead_stores += o.dead_stores;
        self.dead_vars += o.dead_vars;
        self.single_def_fwd += o.single_def_fwd;
        self.ssa_vars += o.ssa_vars;
        self.ssa_phis += o.ssa_phis;
    }
}

pub(super) fn run(bytes: &[u8], use_ssa: bool) -> Option<(Vec<u8>, FnStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    let mut bound = w[3];
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let fn_spans = find_functions(&insts);
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut total = FnStats::default();

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let st = optimize_fn(&mut cfg, &mut info, use_ssa, &mut bound, &mut extra_consts);
        if st.any() {
            total.add(st);
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }
    if !total.any() {
        return None;
    }
    let out = rebuild_module(
        &w,
        &insts,
        bound,
        info.const_end_idx,
        &extra_consts,
        &replacements,
        &fn_spans,
    );
    Some((out, total))
}

fn find_scalar_locals(cfg: &FnCfg, info: &ModInfo) -> HashMap<u32, u32> {
    let mut locals: HashMap<u32, u32> = HashMap::new();
    for v in &cfg.vars {
        let op = v[0] & 0xFFFF;
        if op != OP_VARIABLE || v.len() < 4 || v[3] != SC_FUNCTION {
            continue;
        }
        let ptr_ty = v[1];
        let var_id = v[2];
        if let Some(&(SC_FUNCTION, val_ty)) = info.ptr_storage.get(&ptr_ty)
            && info.is_scalar_32_or_bool_ty(val_ty)
        {
            locals.insert(var_id, val_ty);
        }
    }
    // Reject any local that escapes (used in any op other than plain OpLoad/OpStore ptr).
    let mut escaped: HashSet<u32> = HashSet::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            let op = inst[0] & 0xFFFF;
            match op {
                OP_LOAD => {
                    // OpLoad %ty %res %ptr [mem_access...]
                    if inst.len() >= 4
                        && let Some(&val_ty) = locals.get(&inst[3])
                        && (inst[1] != val_ty || inst.len() > 4)
                    {
                        escaped.insert(inst[3]);
                    }
                }
                OP_STORE => {
                    // OpStore %ptr %val [mem_access...]
                    if inst.len() >= 3 {
                        if locals.contains_key(&inst[2]) {
                            escaped.insert(inst[2]);
                        }
                        if locals.contains_key(&inst[1]) && inst.len() > 3 {
                            escaped.insert(inst[1]);
                        }
                    }
                }
                OP_ACCESS_CHAIN | OP_FUNCTION_CALL => {
                    for &id in &inst[3..] {
                        if locals.contains_key(&id) {
                            escaped.insert(id);
                        }
                    }
                }
                _ => {
                    visit_uses(inst, |id| {
                        if locals.contains_key(&id) {
                            escaped.insert(id);
                        }
                    });
                }
            }
        }
    }
    locals.retain(|id, _| !escaped.contains(id));
    locals
}

fn optimize_fn(
    cfg: &mut FnCfg,
    info: &mut ModInfo,
    use_ssa: bool,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> FnStats {
    let mut st = FnStats::default();
    let locals = find_scalar_locals(cfg, info);
    if locals.is_empty() {
        return st;
    }

    // 1. Same-block load-after-store and load-after-load forwarding.
    // Note: Function vars are invocation-private, so barriers do NOT alias them.
    let mut subst: HashMap<u32, u32> = HashMap::new();
    for blk in &mut cfg.blocks {
        let mut avail: HashMap<u32, u32> = HashMap::new();
        let mut kept = Vec::with_capacity(blk.insts.len());
        for inst in std::mem::take(&mut blk.insts) {
            let op = inst[0] & 0xFFFF;
            if op == OP_STORE && inst.len() == 3 && locals.contains_key(&inst[1]) {
                let val = resolve(&subst, inst[2]);
                if avail.get(&inst[1]).copied() == Some(val) {
                    // Redundant identical store right after same value.
                    st.dead_stores += 1;
                    continue;
                }
                avail.insert(inst[1], val);
                kept.push(inst);
                continue;
            }
            if op == OP_LOAD && inst.len() == 4 && locals.contains_key(&inst[3]) {
                if let Some(&val) = avail.get(&inst[3]) {
                    subst.insert(inst[2], val);
                    st.fwd_loads += 1;
                    continue;
                }
                avail.insert(inst[3], inst[2]);
                kept.push(inst);
                continue;
            }
            kept.push(inst);
        }
        blk.insts = kept;
    }
    if !subst.is_empty() {
        apply_subst_to_fn(cfg, &subst);
        subst.clear();
    }

    // 2. Cross-block single-store forwarding (when a local has exactly 1 OpStore in the
    //    entire function and that store's block strictly dominates the OpLoad's block).
    let mut store_count: HashMap<u32, usize> = HashMap::new();
    let mut store_loc: HashMap<u32, (usize, u32)> = HashMap::new();
    let mut has_init: HashSet<u32> = HashSet::new();
    for v in &cfg.vars {
        if v.len() >= 5 && locals.contains_key(&v[2]) {
            has_init.insert(v[2]);
        }
    }
    for (b, blk) in cfg.blocks.iter().enumerate() {
        for inst in &blk.insts {
            let op = inst[0] & 0xFFFF;
            if op == OP_STORE && inst.len() == 3 && locals.contains_key(&inst[1]) {
                *store_count.entry(inst[1]).or_default() += 1;
                store_loc.insert(inst[1], (b, inst[2]));
            }
        }
    }
    let dom_check = |def_b: usize, use_b: usize, idom: &[Option<usize>]| -> bool {
        if def_b == use_b {
            return false; // already handled above
        }
        let mut cur = Some(use_b);
        while let Some(x) = cur {
            if x == def_b {
                return true;
            }
            cur = idom[x];
        }
        false
    };
    for b in 0..cfg.blocks.len() {
        let mut kept = Vec::with_capacity(cfg.blocks[b].insts.len());
        for inst in std::mem::take(&mut cfg.blocks[b].insts) {
            let op = inst[0] & 0xFFFF;
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&var) = locals.get(&inst[3]).map(|_| &inst[3])
                && !has_init.contains(&var)
                && store_count.get(&var).copied() == Some(1)
                && let Some(&(def_b, val)) = store_loc.get(&var)
                && dom_check(def_b, b, &cfg.idom)
            {
                subst.insert(inst[2], val);
                st.single_def_fwd += 1;
                continue;
            }
            kept.push(inst);
        }
        cfg.blocks[b].insts = kept;
    }
    if !subst.is_empty() {
        apply_subst_to_fn(cfg, &subst);
    }

    // 2b. Dominance-frontier SSA (`mem2reg`) promotion for initialized & must-def scalar locals.
    if use_ssa {
        let (pv, rld, rst, phis) = super::ssa::promote_locals(cfg, info, &locals, bound, extra_consts);
        st.ssa_vars += pv;
        st.fwd_loads += rld;
        st.dead_stores += rst;
        st.dead_vars += pv;
        st.ssa_phis += phis;
    }

    // 3. Reverse-CFG bitset liveness dead-store elimination for non-escaping locals.
    let mut local_list: Vec<u32> = locals.keys().copied().collect();
    local_list.sort_unstable();
    let n_vars = local_list.len();
    let n_words = n_vars.div_ceil(64);
    let mut var_idx: HashMap<u32, usize> = HashMap::with_capacity(n_vars);
    for (i, &v) in local_list.iter().enumerate() {
        var_idx.insert(v, i);
    }
    let n_blks = cfg.blocks.len();
    // Cap bitset matrix at ~8M words to keep memory tiny even on giant shaders.
    if n_blks.saturating_mul(n_words) <= 2_000_000 {
        let mut use_b = vec![0u64; n_blks * n_words];
        let mut def_b = vec![0u64; n_blks * n_words];
        for (b, blk) in cfg.blocks.iter().enumerate() {
            let base = b * n_words;
            for inst in &blk.insts {
                let op = inst[0] & 0xFFFF;
                if op == OP_LOAD && inst.len() == 4 {
                    if let Some(&vi) = var_idx.get(&inst[3]) {
                        let w = vi / 64;
                        let bit = 1u64 << (vi % 64);
                        if (def_b[base + w] & bit) == 0 {
                            use_b[base + w] |= bit;
                        }
                    }
                } else if op == OP_STORE
                    && inst.len() == 3
                    && let Some(&vi) = var_idx.get(&inst[1])
                {
                    let w = vi / 64;
                    let bit = 1u64 << (vi % 64);
                    def_b[base + w] |= bit;
                }
            }
        }
        let mut live_in = vec![0u64; n_blks * n_words];
        let mut live_out = vec![0u64; n_blks * n_words];
        let mut changed = true;
        let mut iters = 0;
        // Iterate in reverse RPO order for fast convergence.
        while changed && iters < 64 {
            changed = false;
            iters += 1;
            for &b in cfg.rpo.iter().rev() {
                let base = b * n_words;
                for w in 0..n_words {
                    let mut out = 0u64;
                    for &s in &cfg.blocks[b].succs {
                        out |= live_in[s * n_words + w];
                    }
                    if out != live_out[base + w] {
                        live_out[base + w] = out;
                        changed = true;
                    }
                    let inn = use_b[base + w] | (out & !def_b[base + w]);
                    if inn != live_in[base + w] {
                        live_in[base + w] = inn;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            let mut live = vec![0u64; n_words];
            for (b, blk) in cfg.blocks.iter_mut().enumerate() {
                let base = b * n_words;
                live.copy_from_slice(&live_out[base..base + n_words]);
                let mut rev_kept = Vec::with_capacity(blk.insts.len());
                for inst in blk.insts.drain(..).rev() {
                    let op = inst[0] & 0xFFFF;
                    if op == OP_STORE
                        && inst.len() == 3
                        && let Some(&vi) = var_idx.get(&inst[1])
                    {
                        let w = vi / 64;
                        let bit = 1u64 << (vi % 64);
                        if (live[w] & bit) == 0 {
                            st.dead_stores += 1;
                            continue;
                        }
                        live[w] &= !bit;
                    } else if op == OP_LOAD
                        && inst.len() == 4
                        && let Some(&vi) = var_idx.get(&inst[3])
                    {
                        live[vi / 64] |= 1u64 << (vi % 64);
                    }
                    rev_kept.push(inst);
                }
                rev_kept.reverse();
                blk.insts = rev_kept;
            }
        }
    }

    // 4. Remove dead / write-only scalar Function variable declarations.
    let mut read_vars: HashSet<u32> = HashSet::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            let op = inst[0] & 0xFFFF;
            if op == OP_LOAD && inst.len() == 4 && locals.contains_key(&inst[3]) {
                read_vars.insert(inst[3]);
            }
        }
    }
    let write_only: HashSet<u32> =
        locals.keys().copied().filter(|id| !read_vars.contains(id)).collect();
    if !write_only.is_empty() {
        for blk in &mut cfg.blocks {
            let before = blk.insts.len();
            blk.insts.retain(|inst| {
                let op = inst[0] & 0xFFFF;
                !(op == OP_STORE && inst.len() == 3 && write_only.contains(&inst[1]))
            });
            st.dead_stores += before - blk.insts.len();
        }
        let before_v = cfg.vars.len();
        cfg.vars.retain(|v| !(v.len() >= 3 && write_only.contains(&v[2])));
        st.dead_vars += before_v - cfg.vars.len();
    }

    st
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
