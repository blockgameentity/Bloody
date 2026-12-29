//! Lightweight O(N) same-block `StorageClass::Function` scalar variable
//! load forwarding and overwritten dead-store elimination for
//! [`super::rt_resolve_slim`].
//!
//! Unlocks direct SSA forwarding across freshly unwrapped waterfall loops
//! (where `latch` stored into a `Function` variable and the fused `exit`
//! immediately loaded it back). Strictly skips escaping variables whose
//! pointer is used outside plain `OpLoad`/`OpStore`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::ir::{
    FnIr, ModIr, OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, inst_op, rewrite_map,
    visit_inst_values,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnMemStats {
    pub(crate) loads_fwd: usize,
    pub(crate) stores_dse: usize,
    pub(crate) dead_vars: usize,
}

impl FnMemStats {
    pub(crate) fn any(self) -> bool {
        self.loads_fwd > 0 || self.stores_dse > 0 || self.dead_vars > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.loads_fwd += o.loads_fwd;
        self.stores_dse += o.stores_dse;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FnMemStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = FnMemStats::default();
    for f in &mut m.funcs {
        stats.add(opt_fn(f));
    }
    stats.any().then(|| (m.finish(), stats))
}

fn opt_fn(f: &mut FnIr) -> FnMemStats {
    let mut st = FnMemStats::default();
    // Collect local Function variables (no initializer issues; strictly scalar/non-escaping).
    let mut fn_vars: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() >= 4
                && inst[3] == StorageClass::Function as u32
            {
                fn_vars.insert(inst[2]);
            }
        }
    }
    if fn_vars.is_empty() {
        return st;
    }
    // Disqualify any variable whose pointer escapes (used by anything other than Load/Store ptr).
    let mut escaped: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            let op = inst_op(inst);
            if op == OP_LOAD && inst.len() >= 4 && fn_vars.contains(&inst[3]) {
                continue;
            }
            if op == OP_STORE && inst.len() >= 3 && fn_vars.contains(&inst[1]) {
                if fn_vars.contains(&inst[2]) {
                    escaped.insert(inst[2]);
                }
                continue;
            }
            visit_inst_values(inst, |u| {
                if fn_vars.contains(&u) {
                    escaped.insert(u);
                }
            });
        }
    }
    fn_vars.retain(|v| !escaped.contains(v));
    if fn_vars.is_empty() {
        return st;
    }

    // 1. Same-block store->load forwarding and overwritten dead-store elimination.
    let mut remap: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &mut f.blocks {
        let mut last_val: HashMap<u32, u32> = HashMap::default();
        let mut last_store_idx: HashMap<u32, usize> = HashMap::default();
        let mut kill: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                let v = inst[1];
                if let Some(prev_ii) = last_store_idx.insert(v, ii) {
                    kill.insert(prev_ii);
                    st.stores_dse += 1;
                }
                last_val.insert(v, inst[2]);
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                let v = inst[3];
                if let Some(&val) = last_val.get(&v) {
                    remap.insert(inst[2], val);
                    kill.insert(ii);
                    st.loads_fwd += 1;
                } else {
                    last_store_idx.remove(&v);
                }
            }
        }
        if !kill.is_empty() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }

    // 2. Cross-block backward liveness dead-store elimination for non-escaping Function vars.
    st.stores_dse += cross_block_fn_dse(f, &fn_vars);

    // 3. Remove write-only / completely unused Function variables (and their dead stores).
    let mut loaded: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && fn_vars.contains(&inst[3]) {
                loaded.insert(inst[3]);
            }
        }
    }
    let dead_vars: HashSet<u32> = fn_vars.into_iter().filter(|v| !loaded.contains(v)).collect();
    if !dead_vars.is_empty() {
        for (_, body) in &mut f.blocks {
            body.retain(|inst| {
                let op = inst_op(inst);
                if op == OP_STORE && inst.len() >= 2 && dead_vars.contains(&inst[1]) {
                    st.stores_dse += 1;
                    return false;
                }
                if op == OP_VARIABLE && inst.len() >= 3 && dead_vars.contains(&inst[2]) {
                    st.dead_vars += 1;
                    return false;
                }
                true
            });
        }
    }
    st
}

/// Backward liveness DSE for non-escaping `StorageClass::Function` variables.
/// Eliminates any non-volatile `OpStore` from which no `OpLoad` of the same variable
/// is reachable before either function exit or an overwriting `OpStore`.
fn cross_block_fn_dse(f: &mut FnIr, fn_vars: &HashSet<u32>) -> usize {
    let n = f.blocks.len();
    if n == 0 || fn_vars.is_empty() {
        return 0;
    }
    let (succs, _) = build_cfg(&f.blocks);
    // Collect only variables that have at least one store AND at least one load.
    let mut has_st: HashSet<u32> = HashSet::default();
    let mut has_ld: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                has_st.insert(inst[1]);
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                has_ld.insert(inst[3]);
            }
        }
    }
    let vars: Vec<u32> = has_st.into_iter().filter(|v| has_ld.contains(v)).collect();
    if vars.is_empty() {
        return 0;
    }
    // Map each tracked var to a compact index and run word-packed bitset liveness (64 vars/word).
    let words = vars.len().div_ceil(64);
    let mut var_idx: HashMap<u32, usize> = HashMap::default();
    for (i, &v) in vars.iter().enumerate() {
        var_idx.insert(v, i);
    }
    let mut use_b = vec![0u64; n * words];
    let mut def_b = vec![0u64; n * words];
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        let base = bi * words;
        for inst in body {
            let op = inst_op(inst);
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                if (def_b[base + wi] & bm) == 0 {
                    use_b[base + wi] |= bm;
                }
            } else if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                def_b[base + wi] |= bm;
            }
        }
    }
    let mut live_in = vec![0u64; n * words];
    let mut live_out = vec![0u64; n * words];
    for _ in 0..n.saturating_add(4) {
        let mut changed = false;
        for bi in (0..n).rev() {
            let base = bi * words;
            for wi in 0..words {
                let mut lo = 0u64;
                for &s in &succs[bi] {
                    lo |= live_in[s * words + wi];
                }
                let li = use_b[base + wi] | (lo & !def_b[base + wi]);
                if lo != live_out[base + wi] || li != live_in[base + wi] {
                    live_out[base + wi] = lo;
                    live_in[base + wi] = li;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut removed = 0usize;
    let mut live = vec![0u64; words];
    for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
        let base = bi * words;
        live.copy_from_slice(&live_out[base..base + words]);
        let mut kill = HashSet::default();
        for (ii, inst) in body.iter().enumerate().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                if (live[wi] & bm) == 0 {
                    kill.insert(ii);
                } else {
                    live[wi] &= !bm;
                }
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                live[vi / 64] |= 1u64 << (vi % 64);
            }
        }
        if !kill.is_empty() {
            removed += kill.len();
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    removed
}
