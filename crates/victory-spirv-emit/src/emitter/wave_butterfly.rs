//! `VICTORY_WAVE_BUTTERFLY` (default off, `=1` on; keyed): collapses single-block 32-lane
//! shuffle butterfly reductions into `OpGroupNonUniform<op> Reduce`.
//!
//! Unlike `wave_reduce.rs` (which matches integer butterflies inside `s_or_saveexec` at GFX10 IR
//! time), this SPIR-V pass catches unguarded/post-select 32-lane butterflies such as:
//! - `GpuParticleUpdate` (`2f302729`): 7 back-to-back float `NMin`/`NMax` butterflies with
//!   `OpBitcast` round-trips, DPP8 permutations, `row_xmask:15`, and `permlanex16`.
//! - `sr_tracing` (`0f82c700`): 2 `OpIAdd` butterflies with trailing `Shuffle %final 0`.
//!
//! Correctness:
//! - Every `OpGroupNonUniformShuffleXor` (constant mask `< 32`) and `OpGroupNonUniformShuffle`
//!   (index expression evaluated symbolically over `SubgroupLocalInvocationId` in `0..32`) must
//!   execute with `ExecutionScope = Subgroup` (3) in the same basic block as the combining ops,
//!   with no intervening barriers, memory writes, atomics, or calls (immutable
//!   `SubgroupLocalInvocationId` loads do not break the chain).
//! - Source-lane multiplicity `counts[dst][src]` (saturated at 2) is propagated across the chain:
//!   non-idempotent ops (`IAdd`, `BitwiseXor`) require every `counts[dst][src] == 1`;
//!   idempotent ops (`BitwiseAnd`, `BitwiseOr`, `UMin`, `UMax`, `SMin`, `SMax`, `NMin`, `NMax`)
//!   require every `counts[dst][src] >= 1`.
//! - Interior chain values (intermediate `binop` results before the final step) must have no uses
//!   outside the chain.
//! - For `NMin`/`NMax`, `OpGroupNonUniformFMin`/`FMax` matches RDNA2 `v_min_f32`/`v_max_f32` and
//!   GLSL `NMin`/`NMax` (returns the non-NaN operand if one is NaN; `-0.0` vs `+0.0` tie order
//!   follows hardware).
//! - A trailing `OpGroupNonUniformShuffle %final %const_lane` (`const_lane < 32`, scope Subgroup)
//!   is replaced with `%final` only when `%final` is a proven uniform butterfly result.
//! - Targets 32-lane subgroups (Victory's `w32` compute emission).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_coalesce::pure_dce_with;
use super::guard_spv::{
    Inst, OP_BITCAST, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_LABEL,
    OP_SWITCH, def_id, encode, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes,
    to_words,
};
use super::wave_butterfly_sym::{
    CAP_GROUP_ARITH, MAX_LANES, ModMeta, SymEnv, combine_counts, identity_counts, is_complete,
    scan_meta,
};

const OP_CAPABILITY: u32 = Op::Capability as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_BIT_OR: u32 = Op::BitwiseOr as u32;
const OP_BIT_XOR: u32 = Op::BitwiseXor as u32;
const OP_BIT_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHFL: u32 = Op::GroupNonUniformShuffle as u32;
const OP_SHFL_XOR: u32 = Op::GroupNonUniformShuffleXor as u32;

const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReduceOp {
    IAdd,
    BitAnd,
    BitOr,
    BitXor,
    UMin,
    SMin,
    UMax,
    SMax,
    FMin,
    FMax,
}

impl ReduceOp {
    fn is_float(self) -> bool {
        matches!(self, Self::FMin | Self::FMax)
    }

    fn idempotent(self) -> bool {
        !matches!(self, Self::IAdd | Self::BitXor)
    }

    fn spirv_op(self) -> u32 {
        match self {
            Self::IAdd => Op::GroupNonUniformIAdd as u32,
            Self::BitAnd => Op::GroupNonUniformBitwiseAnd as u32,
            Self::BitOr => Op::GroupNonUniformBitwiseOr as u32,
            Self::BitXor => Op::GroupNonUniformBitwiseXor as u32,
            Self::UMin => Op::GroupNonUniformUMin as u32,
            Self::SMin => Op::GroupNonUniformSMin as u32,
            Self::UMax => Op::GroupNonUniformUMax as u32,
            Self::SMax => Op::GroupNonUniformSMax as u32,
            Self::FMin => Op::GroupNonUniformFMin as u32,
            Self::FMax => Op::GroupNonUniformFMax as u32,
        }
    }
}

fn is_pure_op(op: u32) -> bool {
    matches!(op, 65..=67 | 77..=84 | 109..=124 | 126..=205)
        || op == OP_EXT_INST
        || op == OP_SHFL
        || op == OP_SHFL_XOR
}

fn match_reduce_op(op: u32, o: &[u32], meta: &ModMeta) -> Option<(ReduceOp, u32, u32, u32)> {
    match op {
        OP_IADD if o.len() == 4 && meta.u32_tys.contains(&o[0]) => {
            Some((ReduceOp::IAdd, o[0], o[2], o[3]))
        }
        OP_BIT_AND if o.len() == 4 && meta.u32_tys.contains(&o[0]) => {
            Some((ReduceOp::BitAnd, o[0], o[2], o[3]))
        }
        OP_BIT_OR if o.len() == 4 && meta.u32_tys.contains(&o[0]) => {
            Some((ReduceOp::BitOr, o[0], o[2], o[3]))
        }
        OP_BIT_XOR if o.len() == 4 && meta.u32_tys.contains(&o[0]) => {
            Some((ReduceOp::BitXor, o[0], o[2], o[3]))
        }
        OP_EXT_INST if o.len() == 6 && meta.glsl_id != 0 && o[2] == meta.glsl_id => {
            let ty = o[0];
            let rop = match o[3] {
                GLSL_UMIN if meta.u32_tys.contains(&ty) => ReduceOp::UMin,
                GLSL_SMIN if meta.u32_tys.contains(&ty) => ReduceOp::SMin,
                GLSL_UMAX if meta.u32_tys.contains(&ty) => ReduceOp::UMax,
                GLSL_SMAX if meta.u32_tys.contains(&ty) => ReduceOp::SMax,
                GLSL_NMIN if meta.f32_tys.contains(&ty) => ReduceOp::FMin,
                GLSL_NMAX if meta.f32_tys.contains(&ty) => ReduceOp::FMax,
                _ => return None,
            };
            Some((rop, ty, o[4], o[5]))
        }
        _ => None,
    }
}

fn inst_value_uses(w: &[u32], i: Inst, out: &mut Vec<u32>) {
    let o = ops_of(w, i);
    match i.op {
        OP_LABEL => {}
        op if is_id_annotation(op) => {}
        OP_SWITCH | OP_BRANCH_CONDITIONAL => {
            if let Some(&id) = o.first() {
                out.push(id);
            }
        }
        OP_PHI => {
            if let Some(rest) = o.get(2..) {
                for p in rest.as_chunks::<2>().0.iter() {
                    out.push(p[0]);
                }
            }
        }
        OP_COMPOSITE_EXTRACT | OP_LOAD => {
            if let Some(&id) = o.get(2) {
                out.push(id);
            }
        }
        OP_STORE => out.extend(o.iter().take(2).copied()),
        OP_EXT_INST => {
            if let Some(rest) = o.get(4..) {
                out.extend_from_slice(rest);
            }
        }
        OP_FUNCTION_CALL => {
            if let Some(rest) = o.get(3..) {
                out.extend_from_slice(rest);
            }
        }
        op if (Op::GroupNonUniformIAdd as u32..=Op::GroupNonUniformBitwiseXor as u32)
            .contains(&op) =>
        {
            if let Some(&scope) = o.get(2) {
                out.push(scope);
            }
            if let Some(&val) = o.get(4) {
                out.push(val);
            }
        }
        _ => {
            if let Some(Some(1)) = defined_id_index(i.op as u16) {
                if let Some(rest) = o.get(2..) {
                    out.extend_from_slice(rest);
                }
            } else {
                out.extend_from_slice(o);
            }
        }
    }
}

struct ShuffleInfo {
    src_val: u32,
    scope_id: u32,
    perm: [u8; MAX_LANES],
    epoch: u32,
}

struct ChainState {
    root: u32,
    root_ty: u32,
    op: ReduceOp,
    counts: [[u8; MAX_LANES]; MAX_LANES],
    epoch: u32,
    interiors: Vec<u32>,
    internal_uses: HashMap<u32, u32>,
}

struct Replacement {
    inst_idx: usize,
    rop: ReduceOp,
    ty: u32,
    res_id: u32,
    scope_id: u32,
    root_id: u32,
}

fn unwrap_bitcast(id: u32, bitcast_src: &HashMap<u32, u32>) -> u32 {
    let mut cur = id;
    for _ in 0..8 {
        match bitcast_src.get(&cur) {
            Some(&src) => cur = src,
            None => break,
        }
    }
    cur
}

fn process_function(
    w: &[u32],
    insts: &[Inst],
    meta: &ModMeta,
    start: usize,
    end: usize,
    replacements: &mut Vec<Replacement>,
    remaps: &mut HashMap<u32, u32>,
) {
    let mut def_at = HashMap::new();
    let mut ty_of = HashMap::new();
    let mut total_uses: HashMap<u32, u32> = HashMap::new();
    let mut tmp_uses = Vec::new();
    for (idx, &i) in insts.iter().enumerate().take(end).skip(start + 1) {
        if let Some(d) = def_id(w, i) {
            def_at.insert(d, idx);
            let o = ops_of(w, i);
            if !o.is_empty() && matches!(defined_id_index(i.op as u16), Some(Some(1))) {
                ty_of.insert(d, o[0]);
            }
        }
        tmp_uses.clear();
        inst_value_uses(w, i, &mut tmp_uses);
        for &u in &tmp_uses {
            *total_uses.entry(u).or_insert(0) += 1;
        }
    }

    let mut env = SymEnv::new(w, insts, meta, &def_at);
    let mut i = start + 1;
    while i < end {
        if insts[i].op != OP_LABEL {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < end && insts[j].op != OP_LABEL {
            j += 1;
        }
        process_block(w, insts, meta, &mut env, &ty_of, &total_uses, i + 1, j, replacements, remaps);
        i = j;
    }
}

#[allow(clippy::too_many_arguments)]
fn process_block(
    w: &[u32],
    insts: &[Inst],
    meta: &ModMeta,
    env: &mut SymEnv<'_>,
    ty_of: &HashMap<u32, u32>,
    total_uses: &HashMap<u32, u32>,
    start: usize,
    end: usize,
    replacements: &mut Vec<Replacement>,
    remaps: &mut HashMap<u32, u32>,
) {
    let mut epoch = 0u32;
    let mut bitcast_src: HashMap<u32, u32> = HashMap::new();
    let mut shuffles: HashMap<u32, ShuffleInfo> = HashMap::new();
    let mut chains: HashMap<u32, ChainState> = HashMap::new();
    let mut completed: HashSet<u32> = HashSet::new();

    #[allow(clippy::needless_range_loop)] for idx in start..end {
        let inst = insts[idx];
        let o = ops_of(w, inst);
        if inst.op == OP_LOAD && o.len() >= 3 && meta.lane_id_vars.contains(&o[2]) {
            continue;
        }
        if inst.op == OP_BITCAST && o.len() == 3 {
            bitcast_src.insert(o[1], o[2]);
            continue;
        }
        if (inst.op == OP_SHFL_XOR || inst.op == OP_SHFL) && o.len() == 5 {
            let (res_id, scope_id, val_id, arg_id) = (o[1], o[2], o[3], o[4]);
            if meta.const_u32.get(&scope_id).copied() == Some(SCOPE_SUBGROUP) {
                if inst.op == OP_SHFL {
                    if let Some(&lane) = meta.const_u32.get(&arg_id)
                        && lane < MAX_LANES as u32
                        && completed.contains(&val_id)
                    {
                        remaps.insert(res_id, val_id);
                        continue;
                    }
                    if let Some(lanes) = env.eval_u32(arg_id, 0)
                        && lanes.iter().all(|&l| l < MAX_LANES as u32)
                    {
                        let mut perm = [0u8; MAX_LANES];
                        for l in 0..MAX_LANES {
                            perm[l] = lanes[l] as u8;
                        }
                        let src_val = unwrap_bitcast(val_id, &bitcast_src);
                        shuffles.insert(res_id, ShuffleInfo { src_val, scope_id, perm, epoch });
                    }
                } else if let Some(&mask) = meta.const_u32.get(&arg_id)
                    && mask < MAX_LANES as u32
                {
                    let mut perm = [0u8; MAX_LANES];
                    for (l, slot) in perm.iter_mut().enumerate() {
                        *slot = (l as u32 ^ mask) as u8;
                    }
                    let src_val = unwrap_bitcast(val_id, &bitcast_src);
                    shuffles.insert(res_id, ShuffleInfo { src_val, scope_id, perm, epoch });
                }
            }
            continue;
        }

        if let Some((rop, ty, a, b)) = match_reduce_op(inst.op, o, meta) {
            let res_id = o[1];
            let ua = unwrap_bitcast(a, &bitcast_src);
            let ub = unwrap_bitcast(b, &bitcast_src);
            let pair = if let Some(sh) = shuffles.get(&ua)
                && sh.src_val == ub
                && sh.epoch == epoch
            {
                Some((sh, b))
            } else if let Some(sh) = shuffles.get(&ub)
                && sh.src_val == ua
                && sh.epoch == epoch
            {
                Some((sh, a))
            } else {
                None
            };
            if let Some((sh, prev_val)) = pair {
                let (root, root_ty, prev_counts, interiors, internal_uses) =
                    if let Some(prev) = chains.get(&prev_val)
                        && prev.op == rop
                        && prev.epoch == epoch
                        && prev.root_ty == ty
                    {
                        let mut ints = prev.interiors.clone();
                        let mut uses = prev.internal_uses.clone();
                        ints.push(prev_val);
                        *uses.entry(prev_val).or_insert(0) += 2;
                        (prev.root, prev.root_ty, prev.counts, ints, uses)
                    } else if ty_of.get(&prev_val).copied() == Some(ty)
                        && (!rop.is_float() || meta.f32_tys.contains(&ty))
                    {
                        (prev_val, ty, identity_counts(), Vec::new(), HashMap::new())
                    } else {
                        continue;
                    };
                let next_counts = combine_counts(&prev_counts, &sh.perm);
                if is_complete(&next_counts, rop.idempotent()) {
                    let clean = interiors.iter().all(|id| {
                        total_uses.get(id).copied().unwrap_or(0)
                            == internal_uses.get(id).copied().unwrap_or(0)
                    });
                    if clean {
                        replacements.push(Replacement {
                            inst_idx: idx,
                            rop,
                            ty,
                            res_id,
                            scope_id: sh.scope_id,
                            root_id: root,
                        });
                        completed.insert(res_id);
                    }
                    continue;
                }
                chains.insert(
                    res_id,
                    ChainState { root, root_ty, op: rop, counts: next_counts, epoch, interiors, internal_uses },
                );
                continue;
            }
        }

        if !is_pure_op(inst.op) {
            epoch = epoch.wrapping_add(1);
        }
    }
}

/// Pure transform entry point for unit tests and pass execution.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.lane_id_vars.is_empty() && !insts.iter().any(|i| i.op == OP_SHFL_XOR) {
        return None;
    }

    let mut replacements = Vec::new();
    let mut remaps = HashMap::new();
    for (start, end) in find_functions(&insts) {
        process_function(&w, &insts, &meta, start, end, &mut replacements, &mut remaps);
    }
    if replacements.is_empty() && remaps.is_empty() {
        return None;
    }

    let by_idx: HashMap<usize, &Replacement> = replacements.iter().map(|r| (r.inst_idx, r)).collect();
    let insert_cap_after = (!meta.has_group_arith_cap && !replacements.is_empty())
        .then_some(meta.last_cap_idx);

    let mut out = Vec::with_capacity(w.len() + 4);
    out.extend_from_slice(&w[..5]);
    if matches!(insert_cap_after, Some(None)) {
        out.extend_from_slice(&encode(OP_CAPABILITY, &[CAP_GROUP_ARITH]));
    }
    for (idx, &inst) in insts.iter().enumerate() {
        if let Some(r) = by_idx.get(&idx) {
            let mut enc = encode(r.rop.spirv_op(), &[r.ty, r.res_id, r.scope_id, GROUP_OP_REDUCE, r.root_id]);
            if !remaps.is_empty() {
                let _ = rewrite_values(r.rop.spirv_op(), &mut enc[1..], |id| remaps.get(&id).copied().unwrap_or(id));
            }
            out.extend_from_slice(&enc);
        } else {
            let mut words = w[inst.at..inst.at + inst.len].to_vec();
            if !remaps.is_empty() && inst.op != OP_LABEL && !is_id_annotation(inst.op) {
                let _ = rewrite_values(inst.op, &mut words[1..], |id| remaps.get(&id).copied().unwrap_or(id));
            }
            out.extend_from_slice(&words);
        }
        if insert_cap_after == Some(Some(idx)) {
            out.extend_from_slice(&encode(OP_CAPABILITY, &[CAP_GROUP_ARITH]));
        }
    }

    let rewritten = to_bytes(&out);
    Some(pure_dce_with(&rewritten, |op, _| matches!(op, OP_SHFL | OP_SHFL_XOR)).unwrap_or(rewritten))
}

/// Whether `VICTORY_WAVE_BUTTERFLY=1` is set (default off, keyed).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_WAVE_BUTTERFLY").is_some_and(|v| v == "1")
}

/// Runs the pass on `spirv` when `VICTORY_WAVE_BUTTERFLY=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(next) = run(spirv) {
        *spirv = next;
    }
}
