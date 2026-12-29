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
    FnIr, ModIr, OP_LOAD, OP_STORE, OP_VARIABLE, inst_op, rewrite_map, visit_inst_values,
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

    // 2. Remove write-only / completely unused Function variables (and their dead stores).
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
