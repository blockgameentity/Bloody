//! Interprocedural function purity, immutable-descriptor, and non-negative
//! return/field range facts for [`super::pixel_4k_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{Inst, find_functions, ops_of};
use super::ir::{
    GLSL_SMAX, GLSL_UMIN, ModMeta, OP_BITCAST, OP_BITFIELD_UEXTRACT, OP_BITWISE_AND, OP_CALL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONSTANT_NULL, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_COPY_OBJECT, OP_EXT_INST, OP_IMAGE_WRITE, OP_LOAD, OP_PHI,
    OP_RETURN_VALUE, OP_SELECT, OP_SHIFT_RIGHT_L, OP_STORE, OP_VARIABLE, is_atomic_op,
    is_barrier_or_side_effect, is_immutable_descriptor_name,
};

/// Interprocedural function summary facts for `pixel_4k_slim`.
pub(super) struct FnFacts {
    /// Functions proven to perform no writes/atomics/barriers/kills/workgroup loads.
    pub(super) read_only: HashSet<u32>,
    /// Functions explicitly known to read only immutable descriptor/page-table state.
    pub(super) immutable_desc: HashSet<u32>,
    /// Functions whose scalar return value is provably `0 <= v <= i32::MAX`.
    pub(super) ret_nonneg: HashSet<u32>,
    /// Functions whose returned struct has field `f` provably `0 <= v <= i32::MAX` (bit `f`).
    pub(super) ret_field_nonneg: HashMap<u32, u64>,
    /// True if the module has zero writes to StorageBuffer / PSB / Uniform / Image / Atomics.
    pub(super) no_global_writes: bool,
}

pub(super) fn analyze_functions(w: &[u32], insts: &[Inst], meta: &ModMeta) -> FnFacts {
    let fns = find_functions(insts);
    let mut local_ro: HashMap<u32, bool> = HashMap::default();
    let mut immutable_desc: HashSet<u32> = HashSet::default();
    let mut callees: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut no_global_writes = true;

    let mut global_local_vars: HashSet<u32> = HashSet::default();
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(w, inst);
        if inst.op == OP_VARIABLE && o.len() >= 3 {
            let sc = o[2];
            if sc == StorageClass::Function as u32
                || sc == StorageClass::Private as u32
                || sc == StorageClass::Output as u32
            {
                global_local_vars.insert(o[1]);
            }
        }
    }
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(w, inst);
        if inst.op == OP_STORE && !o.is_empty() {
            if !global_local_vars.contains(&o[0]) {
                no_global_writes = false;
            }
        } else if matches!(inst.op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE)
            || is_atomic_op(inst.op)
        {
            no_global_writes = false;
        }
    }

    for &(fstart, fend) in &fns {
        let fid = ops_of(w, insts[fstart])[1];
        let mut local_fn_vars: HashSet<u32> = HashSet::default();
        for &inst in &insts[fstart..=fend] {
            let o = ops_of(w, inst);
            if inst.op == OP_VARIABLE && o.len() >= 3 && o[2] == StorageClass::Function as u32 {
                local_fn_vars.insert(o[1]);
            }
        }
        let mut ok = true;
        let mut deps = Vec::new();
        for &inst in &insts[fstart..=fend] {
            let o = ops_of(w, inst);
            match inst.op {
                OP_STORE if !o.is_empty() && !local_fn_vars.contains(&o[0]) => ok = false,
                OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE => ok = false,
                x if is_barrier_or_side_effect(x) || is_atomic_op(x) => ok = false,
                OP_CALL if o.len() >= 3 => deps.push(o[2]),
                OP_LOAD if o.len() >= 3 => {
                    if meta.var_storage.get(&o[2]) == Some(&(StorageClass::Workgroup as u32)) {
                        ok = false;
                    }
                    if o.len() > 3 && (o[3] & 0x1) != 0 {
                        ok = false;
                    }
                }
                _ => {}
            }
        }
        local_ro.insert(fid, ok);
        callees.insert(fid, deps);
        if ok && meta.fn_names.get(&fid).is_some_and(|n| is_immutable_descriptor_name(n)) {
            immutable_desc.insert(fid);
        }
    }

    let mut read_only: HashSet<u32> = local_ro
        .iter()
        .filter(|(_, v)| **v)
        .map(|(&k, _)| k)
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        let drop_ids: Vec<u32> = read_only
            .iter()
            .copied()
            .filter(|fid| callees.get(fid).is_some_and(|ds| ds.iter().any(|d| !read_only.contains(d))))
            .collect();
        for fid in drop_ids {
            read_only.remove(&fid);
            immutable_desc.remove(&fid);
            changed = true;
        }
    }
    let (ret_nonneg, ret_field_nonneg) = compute_return_nonneg(w, insts, &fns, meta);
    FnFacts { read_only, immutable_desc, ret_nonneg, ret_field_nonneg, no_global_writes }
}

fn is_nonneg_op(
    op: u32,
    o: &[u32],
    meta: &ModMeta,
    nn: &HashSet<u32>,
    field_nn: &HashMap<u32, u64>,
) -> bool {
    match op {
        OP_CONSTANT | OP_CONSTANT_NULL => meta.const_int(o[1]).is_some_and(|v| (v as i32) >= 0),
        OP_BITWISE_AND if o.len() == 4 => {
            meta.const_int(o[2]).is_some_and(|v| (v as i32) >= 0)
                || meta.const_int(o[3]).is_some_and(|v| (v as i32) >= 0)
                || nn.contains(&o[2])
                || nn.contains(&o[3])
        }
        OP_SHIFT_RIGHT_L if o.len() == 4 => {
            meta.const_int(o[3]).is_some_and(|sh| (1..32).contains(&sh)) || nn.contains(&o[2])
        }
        OP_BITFIELD_UEXTRACT if o.len() == 5 => {
            meta.const_int(o[4]).is_some_and(|count| count < 32)
        }
        OP_EXT_INST if o.len() >= 5 && o[2] == meta.glsl_id => match o[3] {
            GLSL_SMAX if o.len() == 6 => {
                meta.const_int(o[4]).is_some_and(|v| (v as i32) >= 0)
                    || meta.const_int(o[5]).is_some_and(|v| (v as i32) >= 0)
                    || nn.contains(&o[4])
                    || nn.contains(&o[5])
            }
            GLSL_UMIN if o.len() == 6 => nn.contains(&o[4]) || nn.contains(&o[5]),
            _ => false,
        },
        OP_SELECT if o.len() == 5 => nn.contains(&o[3]) && nn.contains(&o[4]),
        OP_BITCAST | OP_COPY_OBJECT if o.len() == 3 => nn.contains(&o[2]),
        OP_COMPOSITE_EXTRACT if o.len() == 4 && o[3] < 64 => {
            field_nn.get(&o[2]).is_some_and(|&mask| (mask & (1u64 << o[3])) != 0)
        }
        _ => false,
    }
}

fn compute_return_nonneg(
    w: &[u32],
    insts: &[Inst],
    fns: &[(usize, usize)],
    meta: &ModMeta,
) -> (HashSet<u32>, HashMap<u32, u64>) {
    let mut ret_nn: HashSet<u32> = HashSet::default();
    let mut ret_fnn: HashMap<u32, u64> = HashMap::default();
    for _ in 0..4 {
        let mut changed = false;
        for &(fstart, fend) in fns {
            let fid = ops_of(w, insts[fstart])[1];
            let mut nn: HashSet<u32> = HashSet::default();
            let mut fnn: HashMap<u32, u64> = HashMap::default();
            for &id in meta.const_u32.keys().chain(meta.const_i32_bits.keys()) {
                if meta.const_int(id).is_some_and(|v| (v as i32) >= 0) {
                    nn.insert(id);
                }
            }
            let mut rets = Vec::new();
            for &inst in &insts[fstart..=fend] {
                let o = ops_of(w, inst);
                if inst.op == OP_RETURN_VALUE && !o.is_empty() {
                    rets.push(o[0]);
                }
            }
            if rets.is_empty() {
                continue;
            }
            for _ in 0..3 {
                let mut inner = false;
                for &inst in &insts[fstart..=fend] {
                    let o = ops_of(w, inst);
                    match inst.op {
                        OP_CALL if o.len() >= 3 => {
                            if ret_nn.contains(&o[2]) && nn.insert(o[1]) {
                                inner = true;
                            }
                            if let Some(&mask) = ret_fnn.get(&o[2])
                                && fnn.insert(o[1], mask) != Some(mask)
                            {
                                inner = true;
                            }
                        }
                        OP_COMPOSITE_CONSTRUCT if o.len() >= 3 => {
                            let mut mask = 0u64;
                            for (fi, &arg) in o[2..].iter().take(64).enumerate() {
                                if nn.contains(&arg) {
                                    mask |= 1u64 << fi;
                                }
                            }
                            if mask != 0 && fnn.insert(o[1], mask) != Some(mask) {
                                inner = true;
                            }
                        }
                        OP_PHI if o.len() >= 4 => {
                            let vals: Vec<u32> = o[2..].iter().step_by(2).copied().collect();
                            if vals.iter().all(|v| nn.contains(v)) && nn.insert(o[1]) {
                                inner = true;
                            }
                            let mask = vals
                                .iter()
                                .fold(!0u64, |acc, v| acc & fnn.get(v).copied().unwrap_or(0));
                            if mask != 0 && fnn.insert(o[1], mask) != Some(mask) {
                                inner = true;
                            }
                        }
                        op if o.len() >= 2
                            && is_nonneg_op(op, o, meta, &nn, &fnn)
                            && nn.insert(o[1]) =>
                        {
                            inner = true;
                        }
                        _ => {}
                    }
                }
                if !inner {
                    break;
                }
            }
            if rets.iter().all(|r| nn.contains(r)) && ret_nn.insert(fid) {
                changed = true;
            }
            let rmask = rets
                .iter()
                .fold(!0u64, |acc, r| acc & fnn.get(r).copied().unwrap_or(0));
            if rmask != 0 && ret_fnn.get(&fid).copied().unwrap_or(0) != rmask {
                ret_fnn.insert(fid, rmask);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (ret_nn, ret_fnn)
}
