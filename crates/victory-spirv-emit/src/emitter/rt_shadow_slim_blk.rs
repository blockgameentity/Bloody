//! Same-block optimizations for [`super::rt_shadow_slim`] (`VICTORY_RT_SHADOW_SLIM=1`):
//! 1. Same-block `OpGroupNonUniformBallot` and `OpGroupNonUniformBroadcastFirst` CSE
//!    (cleared on barriers, demote/kill, and calls).
//! 2. Same-block `StorageClass::Function` scalar variable load forwarding and
//!    overwritten dead-store elimination (strictly non-escaping locals).
//! 3. Same-block pure GVN (collapses duplicate ballot mask extract/shift/select chains
//!    and redundant pure ops with zero cross-block live-range extension).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BITCAST, OP_COMPOSITE_EXTRACT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FNEGATE, OP_FORD_LT, OP_FUNCTION, OP_LABEL, OP_SELECT,
    find_functions, ops_of, rewrite_values, to_bytes, to_words,
};
use super::super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};

const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_INBOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
const OP_PTR_AC: u32 = 67;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_DEMOTE: u32 = 5380;
const OP_TERMINATE: u32 = 4416;
const OP_GROUP_BALLOT: u32 = Op::GroupNonUniformBallot as u32;
const OP_GROUP_BCAST_FIRST: u32 = Op::GroupNonUniformBroadcastFirst as u32;
const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQ: u32 = Op::INotEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
const OP_SLESS: u32 = Op::SLessThan as u32;
const OP_SLTE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGTE: u32 = Op::SGreaterThanEqual as u32;
const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ISUB: u32 = Op::ISub as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_BFE_S: u32 = Op::BitFieldSExtract as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlkStats {
    pub(crate) ballot_cse: usize,
    pub(crate) bcast_cse: usize,
    pub(crate) fn_fwd: usize,
    pub(crate) fn_dse: usize,
    pub(crate) local_gvn: usize,
}

impl BlkStats {
    pub(crate) fn any(self) -> bool {
        self.ballot_cse > 0
            || self.bcast_cse > 0
            || self.fn_fwd > 0
            || self.fn_dse > 0
            || self.local_gvn > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.ballot_cse += o.ballot_cse;
        self.bcast_cse += o.bcast_cse;
        self.fn_fwd += o.fn_fwd;
        self.fn_dse += o.fn_dse;
        self.local_gvn += o.local_gvn;
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

fn is_pure_local_op(op: u32, o: &[u32], glsl_id: u32) -> bool {
    if is_cse_eligible(op, o, glsl_id) {
        return true;
    }
    matches!(
        op,
        OP_COMPOSITE_EXTRACT | OP_UMUL_EXT | OP_FNEGATE | OP_SELECT | OP_BITCAST
            | OP_FORD_EQ | OP_FORD_LT | OP_FORD_LTE | OP_FORD_GT | OP_FORD_GTE
            | OP_FUNORD_NE | OP_IEQUAL | OP_INOT_EQ | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ
            | OP_SLESS | OP_SLTE | OP_SGT | OP_SGTE | OP_LOGICAL_OR | OP_LOGICAL_AND
            | OP_LOGICAL_NOT | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR
            | OP_IADD | OP_ISUB | OP_SHL | OP_SHR_L | OP_SHR_A | OP_BFE_U | OP_BFE_S
            | OP_UCONVERT | OP_SCONVERT
    )
}

fn is_comm(op: u32) -> bool {
    is_commutative_exact(op)
        || matches!(
            op,
            OP_UMUL_EXT | OP_FORD_EQ | OP_FUNORD_NE | OP_IEQUAL | OP_INOT_EQ
                | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_BITWISE_AND | OP_BITWISE_OR
                | OP_BITWISE_XOR | OP_IADD
        )
}

fn is_subgroup_barrier_like(op: u32) -> bool {
    matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_KILL | OP_DEMOTE | OP_TERMINATE | OP_FUNCTION_CALL)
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

#[derive(Clone, Copy, Debug)]
pub(super) struct BlkCfg {
    pub(super) ballot_cse: bool,
    pub(super) bcast_cse: bool,
    pub(super) fn_fwd: bool,
    pub(super) fn_dse: bool,
    pub(super) local_gvn: bool,
}

/// Runs configured same-block ballot/broadcastFirst CSE, `Function`-local forwarding/DSE, and local pure GVN.
pub(super) fn run_cfg(bytes: &[u8], cfg: BlkCfg) -> Option<(Vec<u8>, BlkStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut glsl_id = 0u32;
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::default();
    let mut nc_ids: HashSet<u32> = HashSet::default();
    let mut other_dec: HashSet<u32> = HashSet::default();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_POINTER if o.len() == 3 && o[1] == StorageClass::Function as u32 => {
                ptr_pointee.insert(o[0], o[2]);
            }
            OP_EXT_INST_IMPORT
                if o.len() >= 5
                    && o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0 => glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::NoContraction as u32 {
                    nc_ids.insert(o[0]);
                } else {
                    other_dec.insert(o[0]);
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                other_dec.insert(o[0]);
            }
            _ => {}
        }
    }

    let mut stats = BlkStats::default();
    let mut remove: HashSet<usize> = HashSet::default();
    let mut alias: HashMap<u32, u32> = HashMap::default();

    for (fstart, fend) in find_functions(&insts) {
        // Strictly track non-escaping Function-storage variables in this function.
        let mut fn_vars: HashSet<u32> = HashSet::default();
        let mut escaped: HashSet<u32> = HashSet::default();
        let mut var_ty: HashMap<u32, u32> = HashMap::default();
        for &i in &insts[fstart..=fend] {
            let o = ops_of(&w, i);
            match i.op {
                OP_VARIABLE if o.len() >= 3 && o[2] == StorageClass::Function as u32 => {
                    fn_vars.insert(o[1]);
                    if let Some(&pty) = ptr_pointee.get(&o[0]) {
                        var_ty.insert(o[1], pty);
                    }
                }
                OP_ACCESS_CHAIN | OP_INBOUNDS_AC | OP_PTR_AC if o.len() >= 3 => {
                    escaped.insert(o[2]);
                }
                OP_FUNCTION_CALL if o.len() >= 4 => {
                    for &arg in &o[3..] {
                        escaped.insert(arg);
                    }
                }
                _ => {}
            }
        }
        // Any Function var used as a value in a non-(Load/Store-pointer) op escapes.
        for &i in &insts[fstart..=fend] {
            let o = ops_of(&w, i);
            match i.op {
                OP_VARIABLE | OP_LOAD | OP_STORE => {
                    if i.op == OP_STORE && o.len() >= 2 {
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
        let local_vars: HashSet<u32> = fn_vars.difference(&escaped).copied().collect();

        // State reset at every OpLabel.
        let mut ballots: HashMap<(u32, u32, u32), u32> = HashMap::default();
        let mut bcasts: HashMap<(u32, u32, u32), u32> = HashMap::default();
        let mut pure_tbl: HashMap<Key, u32> = HashMap::default();
        let mut fn_val: HashMap<u32, (u32, u32)> = HashMap::default(); // var -> (ty, val_id)
        let mut fn_last_st: HashMap<u32, usize> = HashMap::default(); // var -> inst idx of unread store

        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            let o = ops_of(&w, i);
            if i.op == OP_LABEL {
                ballots.clear();
                bcasts.clear();
                pure_tbl.clear();
                fn_val.clear();
                fn_last_st.clear();
                continue;
            }
            if is_subgroup_barrier_like(i.op) {
                ballots.clear();
                bcasts.clear();
                if i.op == OP_CONTROL_BARRIER {
                    // Keep pure GVN from extending live ranges across workgroup barriers.
                    pure_tbl.clear();
                }
                if i.op == OP_FUNCTION_CALL {
                    fn_val.clear();
                    fn_last_st.clear();
                }
                continue;
            }
            // Same-block Function-local variable load forwarding and dead-store elimination.
            if i.op == OP_STORE && o.len() == 2 && local_vars.contains(&o[0]) {
                let var = o[0];
                let val = resolve(&alias, o[1]);
                if let Some(prev_idx) = fn_last_st.insert(var, idx)
                    && cfg.fn_dse
                {
                    remove.insert(prev_idx);
                    stats.fn_dse += 1;
                }
                if cfg.fn_fwd {
                    if let Some(&ty) = var_ty.get(&var) {
                        fn_val.insert(var, (ty, val));
                    } else {
                        fn_val.remove(&var);
                    }
                }
                continue;
            }
            if i.op == OP_LOAD && o.len() == 3 && local_vars.contains(&o[2]) {
                let (ty, id, var) = (o[0], o[1], o[2]);
                var_ty.insert(var, ty);
                if cfg.fn_fwd
                    && !other_dec.contains(&id)
                    && let Some(&(vty, val)) = fn_val.get(&var)
                    && vty == ty
                {
                    alias.insert(id, val);
                    remove.insert(idx);
                    stats.fn_fwd += 1;
                    continue;
                }
                fn_last_st.remove(&var);
                if cfg.fn_fwd {
                    fn_val.insert(var, (ty, id));
                }
                continue;
            }
            if !matches!(defined_id_index(i.op as u16), Some(Some(1))) || o.len() < 3 {
                continue;
            }
            let (ty, id) = (o[0], o[1]);
            if other_dec.contains(&id) {
                continue;
            }
            // Same-block OpGroupNonUniformBallot CSE.
            if cfg.ballot_cse && i.op == OP_GROUP_BALLOT && o.len() == 4 {
                let key = (ty, resolve(&alias, o[2]), resolve(&alias, o[3]));
                if let Some(&prev) = ballots.get(&key) {
                    alias.insert(id, prev);
                    remove.insert(idx);
                    stats.ballot_cse += 1;
                } else {
                    ballots.insert(key, id);
                }
                continue;
            }
            // Same-block OpGroupNonUniformBroadcastFirst CSE.
            if cfg.bcast_cse && i.op == OP_GROUP_BCAST_FIRST && o.len() == 4 {
                let key = (ty, resolve(&alias, o[2]), resolve(&alias, o[3]));
                if let Some(&prev) = bcasts.get(&key) {
                    alias.insert(id, prev);
                    remove.insert(idx);
                    stats.bcast_cse += 1;
                } else {
                    bcasts.insert(key, id);
                }
                continue;
            }
            // Same-block pure GVN.
            if !cfg.local_gvn || !is_pure_local_op(i.op, o, glsl_id) {
                continue;
            }
            let mut args = o[2..].to_vec();
            for (p, a) in args.iter_mut().enumerate() {
                if !is_literal_tail(i.op, p) && !(i.op == OP_EXT_INST && p <= 1) {
                    *a = resolve(&alias, *a);
                }
            }
            if is_comm(i.op) && args.len() == 2 && args[0] > args[1] {
                args.swap(0, 1);
            } else if i.op == OP_EXT_INST && args.len() == 4 && args[0] == glsl_id
                && matches!(args[1], 37 | 38 | 39 | 40 | 41 | 42 | 79 | 80)
                && args[2] > args[3]
            {
                args.swap(2, 3);
            }
            let key = Key { op: i.op, ty, nc: nc_ids.contains(&id), args };
            if let Some(&prev) = pure_tbl.get(&key) {
                alias.insert(id, prev);
                remove.insert(idx);
                stats.local_gvn += 1;
            } else {
                pure_tbl.insert(key, id);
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
