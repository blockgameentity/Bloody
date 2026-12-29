//! Function-local scalar variable forwarding, overwritten dead-store elimination,
//! and write-only `StorageClass::Function` variable cleanup for [`super::bvh_skin_slim`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;

use super::super::guard_spv::find_functions;
use super::ir::{
    FnBlocks, ModMeta, OP_CONTROL_BARRIER, OP_FUNCTION_CALL, OP_KILL, OP_LOAD,
    OP_MEMORY_BARRIER, OP_STORE, OP_VARIABLE, inst_def, inst_op, inst_ref_ids, remap_inst,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnLocalStats {
    pub(super) fwd: usize,
    pub(super) dse: usize,
    pub(super) dead_vars: usize,
}

impl FnLocalStats {
    pub(super) fn any(self) -> bool {
        self.fwd > 0 || self.dse > 0 || self.dead_vars > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.fwd += o.fwd;
        self.dse += o.dse;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FnLocalStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = FnLocalStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        stats.add(opt_fn(&mut fb));
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

fn non_escaping_fn_vars(fb: &FnBlocks) -> HashSet<u32> {
    let mut vars = HashSet::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() >= 4
                && inst[3] == StorageClass::Function as u32
            {
                vars.insert(inst[2]);
            }
        }
    }
    if vars.is_empty() {
        return vars;
    }
    let mut escaped = HashSet::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            let op = inst_op(inst);
            match op {
                OP_LOAD if inst.len() == 4 => {}
                OP_STORE if inst.len() == 3 => {
                    if vars.contains(&inst[2]) {
                        escaped.insert(inst[2]);
                    }
                }
                OP_VARIABLE => {}
                _ => {
                    inst_ref_ids(inst, |id| {
                        if vars.contains(&id) {
                            escaped.insert(id);
                        }
                    });
                }
            }
        }
    }
    for e in escaped {
        vars.remove(&e);
    }
    vars
}

fn opt_fn(fb: &mut FnBlocks) -> FnLocalStats {
    let mut st = FnLocalStats::default();
    let locals = non_escaping_fn_vars(fb);
    if locals.is_empty() {
        return st;
    }
    // 1. Same-block load forwarding + overwritten dead-store elimination.
    let mut fwd_map: HashMap<u32, u32> = HashMap::new();
    for (_, body) in &mut fb.blocks {
        let mut cur_val: HashMap<u32, u32> = HashMap::new();
        let mut last_store_idx: HashMap<u32, usize> = HashMap::new();
        let mut dead_insts: HashSet<usize> = HashSet::new();

        for (idx, inst) in body.iter_mut().enumerate() {
            remap_inst(inst, &fwd_map);
            let op = inst_op(inst);
            if matches!(
                op,
                OP_FUNCTION_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_KILL | 5380 | 4416
            ) {
                cur_val.clear();
                last_store_idx.clear();
                continue;
            }
            if op == OP_STORE && inst.len() == 3 && locals.contains(&inst[1]) {
                let var = inst[1];
                let val = inst[2];
                // Redundant store of exact same value already in var.
                if cur_val.get(&var) == Some(&val) {
                    dead_insts.insert(idx);
                    st.dse += 1;
                    continue;
                }
                if let Some(prev) = last_store_idx.insert(var, idx) {
                    dead_insts.insert(prev);
                    st.dse += 1;
                }
                cur_val.insert(var, val);
            } else if op == OP_LOAD && inst.len() == 4 && locals.contains(&inst[3]) {
                let var = inst[3];
                if let Some(&v) = cur_val.get(&var) {
                    fwd_map.insert(inst[2], v);
                    dead_insts.insert(idx);
                    st.fwd += 1;
                    // The previous store is now read via the forwarded value;
                    // keep it alive for successors, only allow a later store to kill it?
                    // Actually, wait: a later store in the SAME block STILL overwrites
                    // `var` before exiting the block, so `last_store_idx` remains valid!
                } else {
                    last_store_idx.remove(&var);
                }
            }
        }
        if !dead_insts.is_empty() {
            let mut keep = Vec::with_capacity(body.len() - dead_insts.len());
            for (idx, inst) in std::mem::take(body).into_iter().enumerate() {
                if !dead_insts.contains(&idx) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
    }
    if !fwd_map.is_empty() {
        for (_, body) in &mut fb.blocks {
            for inst in body {
                remap_inst(inst, &fwd_map);
            }
        }
    }

    // 2. Module-function-wide write-only Function variable elimination.
    let mut loaded: HashSet<u32> = HashSet::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && locals.contains(&inst[3]) {
                loaded.insert(inst[3]);
            }
        }
    }
    let write_only: HashSet<u32> =
        locals.into_iter().filter(|v| !loaded.contains(v)).collect();
    if !write_only.is_empty() {
        st.dead_vars += write_only.len();
        for (_, body) in &mut fb.blocks {
            body.retain(|inst| {
                let op = inst_op(inst);
                if op == OP_VARIABLE && inst_def(inst).is_some_and(|d| write_only.contains(&d)) {
                    return false;
                }
                if op == OP_STORE && inst.len() >= 2 && write_only.contains(&inst[1]) {
                    st.dse += 1;
                    return false;
                }
                true
            });
        }
    }
    st
}
