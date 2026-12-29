//! Cross-block backward-liveness dead-store elimination, intra-block store-to-load
//! forwarding, redundant same-value store elimination, and dead variable removal for
//! non-escaped scalar/vector `Function`-storage variables in [`super::tiled_taa_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{find_functions, rewrite_values, to_words};
use super::ir::{
    FnIr, OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, rebuild_module, scan_mod_meta, serialize_fn,
    split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct FnMemStats {
    pub(super) stores_dead: usize,
    pub(super) loads_fwd: usize,
    pub(super) vars_dropped: usize,
}

impl FnMemStats {
    pub(super) fn any(self) -> bool {
        self.stores_dead + self.loads_fwd + self.vars_dropped > 0
    }
}

/// Identifies `Function`-storage variables in `fn_ir` that are ONLY accessed directly by
/// non-volatile `OpLoad` and `OpStore` instructions (no address escape, no `OpAccessChain`).
fn eligible_fn_vars(fn_ir: &FnIr, var_sc: &HashMap<u32, u32>) -> Vec<u32> {
    let mut vars: Vec<u32> = Vec::new();
    let mut var_set: HashSet<u32> = HashSet::default();
    for b in &fn_ir.blocks {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_VARIABLE && o.len() >= 3 && o[2] == StorageClass::Function as u32 {
                vars.push(o[1]);
                var_set.insert(o[1]);
            }
        }
    }
    if vars.is_empty() {
        return vars;
    }
    let _ = var_sc;
    let mut escaped: HashSet<u32> = HashSet::default();
    for b in &fn_ir.blocks {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_LOAD && o.len() >= 3 && var_set.contains(&o[2]) {
                // Reject volatile / non-plain loads (memory operands tail).
                if o.len() > 3 && (o[3] & 0x1) != 0 {
                    escaped.insert(o[2]);
                }
                continue;
            }
            if op == OP_STORE && o.len() >= 2 && var_set.contains(&o[0]) {
                if o.len() > 2 && (o[2] & 0x1) != 0 {
                    escaped.insert(o[0]);
                }
                // Check value operand doesn't itself reference a Function var pointer.
                if var_set.contains(&o[1]) {
                    escaped.insert(o[1]);
                }
                continue;
            }
            let _ = visit_value_uses(op as u16, o, |id| {
                if var_set.contains(&id) {
                    escaped.insert(id);
                }
            });
        }
    }
    vars.retain(|v| !escaped.contains(v));
    vars
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn optimize_fn(fn_ir: &mut FnIr, var_sc: &HashMap<u32, u32>) -> FnMemStats {
    let vars = eligible_fn_vars(fn_ir, var_sc);
    if vars.is_empty() {
        return FnMemStats::default();
    }
    let mut stats = FnMemStats::default();
    let var_idx: HashMap<u32, usize> = vars.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let nvars = vars.len();
    let words = nvars.div_ceil(64);

    // Pass 1: intra-block store-to-load forwarding & redundant same-value store removal.
    let mut alias: HashMap<u32, u32> = HashMap::default();
    for b in &mut fn_ir.blocks {
        let mut known: HashMap<u32, u32> = HashMap::default();
        let mut kept: Vec<Vec<u32>> = Vec::with_capacity(b.insts.len());
        for mut iw in b.insts.drain(..) {
            let op = iw[0] & 0xffff;
            if op == OP_STORE && iw.len() >= 3 && var_idx.contains_key(&iw[1]) {
                let ptr = iw[1];
                let val = resolve(&alias, iw[2]);
                iw[2] = val;
                if known.get(&ptr) == Some(&val) {
                    stats.stores_dead += 1;
                    continue;
                }
                known.insert(ptr, val);
                kept.push(iw);
                continue;
            }
            if op == OP_LOAD && iw.len() >= 4 && var_idx.contains_key(&iw[3]) {
                let (dst, ptr) = (iw[2], iw[3]);
                if let Some(&val) = known.get(&ptr) {
                    alias.insert(dst, resolve(&alias, val));
                    stats.loads_fwd += 1;
                    continue;
                }
                known.insert(ptr, dst);
                kept.push(iw);
                continue;
            }
            kept.push(iw);
        }
        b.insts = kept;
    }
    if !alias.is_empty() {
        for b in &mut fn_ir.blocks {
            for iw in &mut b.insts {
                let op = iw[0] & 0xffff;
                let mut buf = iw[1..].to_vec();
                let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
                iw[1..].copy_from_slice(&buf);
            }
        }
    }

    // Pass 2: exact cross-block backward liveness dead-store elimination.
    let cfg = build_cfg(&fn_ir.blocks);
    let nb = fn_ir.blocks.len();
    let mut use_gen = vec![vec![0u64; words]; nb];
    let mut def_kill = vec![vec![0u64; words]; nb];
    for (bi, b) in fn_ir.blocks.iter().enumerate() {
        for iw in b.insts.iter().rev() {
            let op = iw[0] & 0xffff;
            if op == OP_STORE && iw.len() >= 3 {
                if let Some(&vi) = var_idx.get(&iw[1]) {
                    let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                    use_gen[bi][w] &= !bit;
                    def_kill[bi][w] |= bit;
                }
            } else if op == OP_LOAD
                && iw.len() >= 4
                && let Some(&vi) = var_idx.get(&iw[3])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                use_gen[bi][w] |= bit;
                def_kill[bi][w] &= !bit;
            }
        }
    }

    let mut live_in = vec![vec![0u64; words]; nb];
    let mut live_out = vec![vec![0u64; words]; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            if !cfg.reachable[bi] {
                continue;
            }
            for w in 0..words {
                let mut out_w = 0u64;
                for &s in &cfg.succs[bi] {
                    out_w |= live_in[s][w];
                }
                live_out[bi][w] = out_w;
                let in_w = use_gen[bi][w] | (out_w & !def_kill[bi][w]);
                if in_w != live_in[bi][w] {
                    live_in[bi][w] = in_w;
                    changed = true;
                }
            }
        }
    }

    let mut still_used: HashSet<u32> = HashSet::default();
    for (bi, b) in fn_ir.blocks.iter_mut().enumerate() {
        if !cfg.reachable[bi] {
            // Preserve variables still referenced by unreachable blocks so
            // deleting `OpVariable` never leaves a dangling ID for `spirv-val`.
            for iw in &b.insts {
                let op = iw[0] & 0xffff;
                if op == OP_LOAD && iw.len() >= 4 {
                    still_used.insert(iw[3]);
                } else if op == OP_STORE && iw.len() >= 3 {
                    still_used.insert(iw[1]);
                }
            }
            continue;
        }
        let mut live = live_out[bi].clone();
        let mut drop_idx: HashSet<usize> = HashSet::default();
        for (ii, iw) in b.insts.iter().enumerate().rev() {
            let op = iw[0] & 0xffff;
            if op == OP_STORE && iw.len() >= 3 {
                if let Some(&vi) = var_idx.get(&iw[1]) {
                    let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                    if (live[w] & bit) == 0 {
                        drop_idx.insert(ii);
                        stats.stores_dead += 1;
                    } else {
                        live[w] &= !bit;
                        still_used.insert(iw[1]);
                    }
                }
            } else if op == OP_LOAD
                && iw.len() >= 4
                && let Some(&vi) = var_idx.get(&iw[3])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                live[w] |= bit;
                still_used.insert(iw[3]);
            }
        }
        if !drop_idx.is_empty() {
            let mut k = 0usize;
            b.insts.retain(|_| {
                let keep = !drop_idx.contains(&k);
                k += 1;
                keep
            });
        }
    }

    // Pass 3: drop Function variables with zero remaining loads/stores.
    let dead_vars: HashSet<u32> = vars.into_iter().filter(|v| !still_used.contains(v)).collect();
    if !dead_vars.is_empty() {
        for b in &mut fn_ir.blocks {
            let before = b.insts.len();
            b.insts.retain(|iw| !((iw[0] & 0xffff) == OP_VARIABLE && iw.len() >= 3 && dead_vars.contains(&iw[2])));
            stats.vars_dropped += before - b.insts.len();
        }
    }
    stats
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FnMemStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut total = FnMemStats::default();
    let mut repl = Vec::new();
    for (fstart, fend) in fns {
        let Some(mut fn_ir) = split_fn(&w, &insts, fstart, fend) else { continue };
        let st = optimize_fn(&mut fn_ir, &meta.var_storage);
        if st.any() {
            total.stores_dead += st.stores_dead;
            total.loads_fwd += st.loads_fwd;
            total.vars_dropped += st.vars_dropped;
            repl.push((fstart, fend, serialize_fn(&fn_ir)));
        }
    }
    if !total.any() || repl.is_empty() {
        return None;
    }
    let empty_set = HashSet::default();
    let out = rebuild_module(&w, &insts, w[3], &[], meta.first_const, &repl, &empty_set);
    (out != bytes).then_some((out, total))
}
