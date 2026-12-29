//! Cross-block backward-liveness dead-store elimination and optional same-block
//! load forwarding on non-escaping scalar `StorageClass::Function` variables
//! for [`super::shadowmask_loop_opt`] (`VICTORY_SHADOWMASK_LOOP_OPT=1`).
//!
//! Measured on the cached shadowmask shaders:
//! - `b2c93c42`: 56 dead `Function` stores (6.9% of 812), 6 redundant loads.
//! - `0c9f3d9e`: 382 dead `Function` stores (16.7% of 2,289), 130 redundant loads
//!   (skipped by `rt_shadow_slim` because its `blk` fallback turned off `fn_fwd`/`fn_dse`).

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_FUNCTION, build_cfg, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes,
    to_words,
};

const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const MEM_OPERAND_ALIGNED: u32 = 0x2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnDseStats {
    pub(crate) dead_stores: usize,
    pub(crate) fwd_loads: usize,
}

impl FnDseStats {
    pub(crate) fn any(self) -> bool {
        self.dead_stores > 0 || self.fwd_loads > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.dead_stores += o.dead_stores;
        self.fwd_loads += o.fwd_loads;
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

pub(super) fn run(bytes: &[u8], use_fwd: bool) -> Option<(Vec<u8>, FnDseStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut fn_ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut pinned: HashSet<u32> = HashSet::new();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_POINTER if o.len() == 3 && o[1] == StorageClass::Function as u32 => {
                fn_ptr_pointee.insert(o[0], o[2]);
            }
            op if is_id_annotation(op) && !o.is_empty() => {
                pinned.insert(o[0]);
            }
            _ => {}
        }
    }

    let mut remove: HashSet<usize> = HashSet::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut stats = FnDseStats::default();

    for (fstart, fend) in find_functions(&insts) {
        // Strictly identify non-escaping Function variables (only plain/Aligned Load/Store ptr).
        let mut fn_vars: HashSet<u32> = HashSet::new();
        let mut var_ty: HashMap<u32, u32> = HashMap::new();
        let mut escaped: HashSet<u32> = HashSet::new();

        for &i in &insts[fstart..=fend] {
            let o = ops_of(&w, i);
            if i.op == OP_VARIABLE && o.len() >= 3 && o[2] == StorageClass::Function as u32 {
                fn_vars.insert(o[1]);
                if let Some(&pty) = fn_ptr_pointee.get(&o[0]) {
                    var_ty.insert(o[1], pty);
                }
            }
        }
        if fn_vars.is_empty() {
            continue;
        }
        for &i in &insts[fstart..=fend] {
            let o = ops_of(&w, i);
            match i.op {
                OP_VARIABLE => {}
                OP_LOAD if o.len() == 3 || (o.len() == 5 && o[3] == MEM_OPERAND_ALIGNED) => {
                    // Pointer is o[2] — allowed.
                }
                OP_STORE if o.len() == 2 || (o.len() == 4 && o[2] == MEM_OPERAND_ALIGNED) => {
                    // Pointer is o[0] — allowed; value o[1] escapes if it's a Function var.
                    if fn_vars.contains(&o[1]) {
                        escaped.insert(o[1]);
                    }
                }
                _ => {
                    for &v in o {
                        if fn_vars.contains(&v) {
                            escaped.insert(v);
                        }
                    }
                }
            }
        }
        let locals: HashSet<u32> = fn_vars
            .into_iter()
            .filter(|v| !escaped.contains(v) && !pinned.contains(v))
            .collect();
        if locals.is_empty() {
            continue;
        }

        let Some(cfg) = build_cfg(&w, &insts, fstart, fend) else { continue };
        let nb = cfg.blocks.len();

        // Map local vars to dense bitset indices for fast backward liveness.
        let mut var_list: Vec<u32> = locals.into_iter().collect();
        var_list.sort_unstable();
        let var_idx: HashMap<u32, usize> =
            var_list.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let nwords = var_list.len().div_ceil(64);

        // Step 1: Optional same-block load forwarding (before backward liveness so newly
        // unread stores are also eliminated in the same pass).
        if use_fwd {
            for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
                if !cfg.reachable[bi] {
                    continue;
                }
                let mut known: HashMap<u32, (u32, u32)> = HashMap::new();
                for (idx, &i) in insts.iter().enumerate().take(be).skip(bs) {
                    let o = ops_of(&w, i);
                    if i.op == OP_FUNCTION_CALL {
                        known.clear();
                        continue;
                    }
                    if i.op == OP_STORE
                        && (o.len() == 2 || (o.len() == 4 && o[2] == MEM_OPERAND_ALIGNED))
                        && var_idx.contains_key(&o[0])
                    {
                        let var = o[0];
                        let val = resolve(&alias, o[1]);
                        if let Some(&ty) = var_ty.get(&var) {
                            known.insert(var, (ty, val));
                        } else {
                            known.remove(&var);
                        }
                        continue;
                    }
                    if i.op == OP_LOAD
                        && (o.len() == 3 || (o.len() == 5 && o[3] == MEM_OPERAND_ALIGNED))
                        && var_idx.contains_key(&o[2])
                    {
                        let (ty, id, var) = (o[0], o[1], o[2]);
                        var_ty.insert(var, ty);
                        if !pinned.contains(&id)
                            && let Some(&(kty, kval)) = known.get(&var)
                            && kty == ty
                        {
                            alias.insert(id, kval);
                            remove.insert(idx);
                            stats.fwd_loads += 1;
                            continue;
                        }
                        known.insert(var, (ty, id));
                    }
                }
            }
        }

        // Step 2: Cross-block backward liveness over remaining loads/stores of locals.
        let mut use_b = vec![vec![0u64; nwords]; nb];
        let mut def_b = vec![vec![0u64; nwords]; nb];
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for (idx, &i) in insts.iter().enumerate().take(be).skip(bs) {
                if remove.contains(&idx) {
                    continue;
                }
                let o = ops_of(&w, i);
                if i.op == OP_LOAD
                    && (o.len() == 3 || (o.len() == 5 && o[3] == MEM_OPERAND_ALIGNED))
                    && let Some(&vi) = var_idx.get(&o[2])
                {
                    let (wi, bit) = (vi / 64, 1u64 << (vi % 64));
                    if (def_b[bi][wi] & bit) == 0 {
                        use_b[bi][wi] |= bit;
                    }
                } else if i.op == OP_STORE
                    && (o.len() == 2 || (o.len() == 4 && o[2] == MEM_OPERAND_ALIGNED))
                    && let Some(&vi) = var_idx.get(&o[0])
                {
                    def_b[bi][vi / 64] |= 1u64 << (vi % 64);
                }
            }
        }

        let mut live_in = vec![vec![0u64; nwords]; nb];
        let mut live_out = vec![vec![0u64; nwords]; nb];
        let mut scratch_out = vec![0u64; nwords];
        let mut changed = true;
        let mut iters = 0usize;
        while changed && iters < 256 {
            changed = false;
            iters += 1;
            for bi in (0..nb).rev() {
                if !cfg.reachable[bi] {
                    continue;
                }
                scratch_out.fill(0);
                for &s in &cfg.succs[bi] {
                    if !cfg.reachable[s] {
                        continue;
                    }
                    for k in 0..nwords {
                        scratch_out[k] |= live_in[s][k];
                    }
                }
                if scratch_out != live_out[bi] {
                    live_out[bi].copy_from_slice(&scratch_out);
                    changed = true;
                }
                for k in 0..nwords {
                    let ni = use_b[bi][k] | (live_out[bi][k] & !def_b[bi][k]);
                    if ni != live_in[bi][k] {
                        live_in[bi][k] = ni;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            // Did not converge within safety cap — fail closed for this function.
            continue;
        }

        // Step 3: Walk each reachable block backward and drop dead OpStores.
        let mut live = vec![0u64; nwords];
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            live.copy_from_slice(&live_out[bi]);
            for idx in (bs..be).rev() {
                if remove.contains(&idx) {
                    continue;
                }
                let i = insts[idx];
                let o = ops_of(&w, i);
                if i.op == OP_STORE
                    && (o.len() == 2 || (o.len() == 4 && o[2] == MEM_OPERAND_ALIGNED))
                    && let Some(&vi) = var_idx.get(&o[0])
                {
                    let (wi, bit) = (vi / 64, 1u64 << (vi % 64));
                    if (live[wi] & bit) == 0 {
                        remove.insert(idx);
                        stats.dead_stores += 1;
                    } else {
                        live[wi] &= !bit;
                    }
                } else if i.op == OP_LOAD
                    && (o.len() == 3 || (o.len() == 5 && o[3] == MEM_OPERAND_ALIGNED))
                    && let Some(&vi) = var_idx.get(&o[2])
                {
                    live[vi / 64] |= 1u64 << (vi % 64);
                }
            }
        }
    }

    if !stats.any() {
        return None;
    }

    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &i) in insts.iter().enumerate() {
        if remove.contains(&idx) {
            continue;
        }
        let mut tmp = w[i.at..i.at + i.len].to_vec();
        if idx >= first_fn && !alias.is_empty() {
            rewrite_values(i.op, &mut tmp[1..], |v| resolve(&alias, v));
        }
        out.extend_from_slice(&tmp);
    }
    Some((to_bytes(&out), stats))
}
