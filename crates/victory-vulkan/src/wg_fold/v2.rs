//! Workgroup folding V2 (`VICTORY_WG_FOLD_V2=1`):
//! 1. Barrier-free `Workgroup` (LDS) slice partitioning: each `Workgroup` variable `T` becomes
//!    `[K] x T` and is indexed by the logical slice `0..K`, keeping every folded group strictly
//!    isolated within a conservative shared-memory budget (`MAX_FOLDED_WG_BYTES`).
//! 2. Flattened 1D N-D whole-subgroup folding: `[lx, ly, lz]` with `volume % subgroup == 0`
//!    (e.g. `[8,4,1]`, `[4,8,1]`, `[2,2,8]`) folds to `[volume * K, 1, 1]` so every subgroup holds
//!    exactly the lanes of one original group in Vulkan's linear `LocalInvocationIndex` order.
//! 3. `LocalInvocationIndex` (built-in 29) remapping to `tid % volume` when flattened.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::Skip;

pub(super) const MAX_FOLDED_WG_BYTES: u64 = 32 * 1024;

// Opcodes used by V2 analysis & rewrite.
pub(super) const OP_ENTRY_POINT: u32 = 15;
pub(super) const OP_NAME: u32 = 5;
pub(super) const OP_TYPE_INT: u32 = 21;
pub(super) const OP_TYPE_FLOAT: u32 = 22;
pub(super) const OP_TYPE_VECTOR: u32 = 23;
pub(super) const OP_TYPE_MATRIX: u32 = 24;
pub(super) const OP_TYPE_ARRAY: u32 = 28;
pub(super) const OP_TYPE_STRUCT: u32 = 30;
pub(super) const OP_TYPE_POINTER: u32 = 32;
pub(super) const OP_VARIABLE: u32 = 59;
pub(super) const OP_LOAD: u32 = 61;
pub(super) const OP_STORE: u32 = 62;
pub(super) const OP_ACCESS_CHAIN: u32 = 65;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
pub(super) const OP_DECORATE: u32 = 71;
pub(super) const OP_MEMBER_DECORATE: u32 = 72;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = 80;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = 81;
pub(super) const OP_UDIV: u32 = 134;
pub(super) const OP_UMOD: u32 = 137;
pub(super) const OP_MEMORY_BARRIER: u32 = 225;
pub(super) const OP_EXECUTION_MODE: u32 = 16;
pub(super) const MODE_SUBGROUP_SIZE: u32 = 4461;
pub(super) const DEC_OFFSET: u32 = 35;
pub(super) const STORAGE_WORKGROUP: u32 = 4;
pub(super) const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;

/// Metadata for one `Workgroup` variable to partition into `[K] x T`.
#[derive(Debug, Clone, Copy)]
pub(super) struct WgVar {
    pub(super) id: u32,
    pub(super) old_ptr_ty: u32,
    pub(super) elem_ty: u32,
}

/// Validated plan for partitioning all `Workgroup` variables in a module.
#[derive(Debug, Default)]
pub(super) struct WgPlan {
    pub(super) vars: Vec<WgVar>,
    pub(super) var_set: HashSet<u32>,
    /// All SSA IDs known to be pointers derived solely from a partitioned `Workgroup` variable.
    pub(super) derived_ptrs: HashSet<u32>,
}

impl WgPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }
}

/// Computes a conservative static byte size of SPIR-V type `ty` (no recursion cycles).
fn type_size_bytes(
    ty: u32,
    w: &[u32],
    type_spans: &HashMap<u32, Range<usize>>,
    consts: &HashMap<u32, u32>,
    member_offsets: &HashMap<(u32, u32), u32>,
    depth: u32,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    let s = type_spans.get(&ty)?;
    let op = w[s.start] & 0xffff;
    match op {
        OP_TYPE_INT | OP_TYPE_FLOAT => {
            let bits = w[s.start + 2];
            if bits == 0 || bits % 8 != 0 {
                return None;
            }
            Some(u64::from(bits / 8))
        }
        OP_TYPE_VECTOR => {
            let elem = type_size_bytes(w[s.start + 2], w, type_spans, consts, member_offsets, depth + 1)?;
            Some(elem.checked_mul(u64::from(w[s.start + 3]))?)
        }
        OP_TYPE_MATRIX => {
            let col = type_size_bytes(w[s.start + 2], w, type_spans, consts, member_offsets, depth + 1)?;
            Some(col.checked_mul(u64::from(w[s.start + 3]))?)
        }
        OP_TYPE_ARRAY => {
            let elem = type_size_bytes(w[s.start + 2], w, type_spans, consts, member_offsets, depth + 1)?;
            let count = *consts.get(&w[s.start + 3])?;
            Some(elem.checked_mul(u64::from(count))?)
        }
        OP_TYPE_STRUCT => {
            let mut total = 0u64;
            for (idx, &member_ty) in w[s.start + 2..s.end].iter().enumerate() {
                let sz = type_size_bytes(member_ty, w, type_spans, consts, member_offsets, depth + 1)?;
                if let Some(&off) = member_offsets.get(&(ty, idx as u32)) {
                    total = total.max(u64::from(off).checked_add(sz)?);
                } else {
                    // Without an explicit offset, round up conservatively to 16-byte alignment per member.
                    total = total.checked_add(sz)?.next_multiple_of(16);
                }
            }
            Some(total)
        }
        _ => None,
    }
}

/// Validates and builds a [`WgPlan`] for all `STORAGE_WORKGROUP` variables in a module.
/// Callers must already have refused `OpControlBarrier`.
pub(super) fn plan_workgroup_vars(
    w: &[u32],
    spans: &[Range<usize>],
    first_fn: usize,
    k: u32,
    shared_limit: u32,
    consts: &HashMap<u32, u32>,
) -> Result<WgPlan, Skip> {
    let mut type_spans: HashMap<u32, Range<usize>> = HashMap::new();
    let mut ptr_to: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut decorated_vars: HashSet<u32> = HashSet::new();
    let mut vars = Vec::new();
    let mut var_set = HashSet::new();

    for s in &spans[..first_fn] {
        let op = w[s.start] & 0xffff;
        match op {
            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY | OP_TYPE_STRUCT => {
                type_spans.insert(w[s.start + 1], s.clone());
            }
            OP_TYPE_POINTER if s.len() >= 4 => {
                ptr_to.insert(w[s.start + 1], (w[s.start + 2], w[s.start + 3]));
            }
            OP_DECORATE if s.len() >= 3 => {
                decorated_vars.insert(w[s.start + 1]);
            }
            OP_MEMBER_DECORATE if s.len() >= 5 && w[s.start + 3] == DEC_OFFSET => {
                member_offsets.insert((w[s.start + 1], w[s.start + 2]), w[s.start + 4]);
            }
            OP_VARIABLE if s.len() >= 4 && w[s.start + 3] == STORAGE_WORKGROUP => {
                if s.len() > 4 {
                    return Err("workgroup memory");
                }
                let old_ptr_ty = w[s.start + 1];
                let id = w[s.start + 2];
                let Some(&(STORAGE_WORKGROUP, elem_ty)) = ptr_to.get(&old_ptr_ty) else {
                    return Err("workgroup memory");
                };
                vars.push(WgVar { id, old_ptr_ty, elem_ty });
                var_set.insert(id);
            }
            _ => {}
        }
    }

    if vars.is_empty() {
        return Ok(WgPlan::default());
    }

    // Refuse any decoration or unexpected header reference on a Workgroup variable.
    for v in &vars {
        if decorated_vars.contains(&v.id) {
            return Err("workgroup memory");
        }
    }
    for s in &spans[..first_fn] {
        let op = w[s.start] & 0xffff;
        if matches!(op, OP_ENTRY_POINT | OP_NAME | OP_VARIABLE) {
            continue;
        }
        if (s.start + 1..s.end).any(|i| var_set.contains(&w[i])) {
            return Err("workgroup memory");
        }
    }

    // Compute and bound static shared-memory bytes for K slices.
    let mut bytes_per_group = 0u64;
    for v in &vars {
        let sz = type_size_bytes(v.elem_ty, w, &type_spans, consts, &member_offsets, 0)
            .ok_or("workgroup memory")?;
        bytes_per_group = bytes_per_group.checked_add(sz).ok_or("workgroup memory")?;
    }
    let folded_bytes = bytes_per_group.checked_mul(u64::from(k)).ok_or("workgroup memory")?;
    let budget = u64::from(shared_limit).min(MAX_FOLDED_WG_BYTES);
    if folded_bytes > budget {
        return Err("workgroup memory exceeds budget");
    }

    // Collect derived Workgroup pointers and ensure every direct use of a Workgroup variable is
    // strictly an AccessChain, InBoundsAccessChain, Load, or Store inside `main`.
    let mut derived_ptrs = var_set.clone();
    for s in &spans[first_fn..] {
        let op = w[s.start] & 0xffff;
        let text = &w[s.clone()];
        if op == OP_MEMORY_BARRIER {
            return Err("a memory barrier with workgroup memory");
        }
        let uses_root = text[1..].iter().any(|id| var_set.contains(id));
        if uses_root {
            match op {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if text.len() >= 4 && var_set.contains(&text[3]) => {
                    // Reject if the root variable also appears as an index operand.
                    if text[4..].iter().any(|id| var_set.contains(id)) {
                        return Err("workgroup memory");
                    }
                    derived_ptrs.insert(text[2]);
                }
                OP_LOAD if text.len() >= 4 && var_set.contains(&text[3]) => {}
                OP_STORE if text.len() >= 3 && var_set.contains(&text[1]) && !var_set.contains(&text[2]) => {}
                _ => return Err("workgroup memory"),
            }
        } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
            && text.len() >= 4
            && derived_ptrs.contains(&text[3])
        {
            derived_ptrs.insert(text[2]);
        }
    }

    Ok(WgPlan { vars, var_set, derived_ptrs })
}

/// Checks that no `Workgroup` variable is accessed outside `main_fn` (so `main`'s slice SSA value
/// strictly dominates every rewritten access).
pub(super) fn check_wg_only_in_main(
    w: &[u32],
    spans: &[Range<usize>],
    first_fn: usize,
    main_fn: u32,
    var_set: &HashSet<u32>,
) -> Result<(), Skip> {
    if var_set.is_empty() {
        return Ok(());
    }
    let mut in_main = false;
    for s in &spans[first_fn..] {
        let op = w[s.start] & 0xffff;
        if op == 54 {
            in_main = w[s.start + 2] == main_fn;
        } else if !in_main && (s.start + 1..s.end).any(|i| var_set.contains(&w[i])) {
            return Err("workgroup memory in helper");
        }
    }
    Ok(())
}

/// Checks `OpExecutionMode SubgroupSize N`: when `subgroup_size > 0` and the module pins a
/// subgroup size, it must match the device's width.
pub(super) fn check_subgroup_mode(
    w: &[u32],
    spans: &[Range<usize>],
    main_fn: u32,
    subgroup_size: u32,
    uses_subgroup: bool,
) -> Result<(), Skip> {
    if !uses_subgroup {
        return Ok(());
    }
    for s in spans {
        if (w[s.start] & 0xffff) == OP_EXECUTION_MODE
            && w[s.start + 1] == main_fn
            && w[s.start + 2] == MODE_SUBGROUP_SIZE
            && s.len() >= 4
            && w[s.start + 3] != subgroup_size
        {
            return Err("subgroup size mismatch");
        }
    }
    Ok(())
}

/// Emits `rem = (load(lid).x) % vol` and reconstructs the logical `(x, y, z)` `LocalInvocationId`
/// from a flattened 1D `[vol * K, 1, 1]` workgroup.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_flattened_lid(
    out: &mut Vec<u32>,
    next_id: &mut impl FnMut() -> u32,
    inst: fn(u32, &[u32]) -> Vec<u32>,
    ty_v3: u32,
    ty_u: u32,
    lid_var: u32,
    res: u32,
    local: [u32; 3],
    consts: [u32; 4], // [c_vol, c_lx, c_ly, c_zero]
    load_tail: &[u32],
) {
    let [c_vol, c_lx, c_ly, c_zero] = consts;
    let [t, x, rem] = [(); 3].map(|()| next_id());
    let mut load_ops = vec![ty_v3, t, lid_var];
    load_ops.extend_from_slice(load_tail);
    out.extend(inst(OP_LOAD, &load_ops));
    out.extend(inst(OP_COMPOSITE_EXTRACT, &[ty_u, x, t, 0]));
    out.extend(inst(OP_UMOD, &[ty_u, rem, x, c_vol]));
    let ox = if local[1] == 1 && local[2] == 1 {
        rem
    } else {
        let id = next_id();
        out.extend(inst(OP_UMOD, &[ty_u, id, rem, c_lx]));
        id
    };
    let oy = if local[1] == 1 {
        c_zero
    } else {
        let q = next_id();
        out.extend(inst(OP_UDIV, &[ty_u, q, rem, c_lx]));
        if local[2] == 1 {
            q
        } else {
            let id = next_id();
            out.extend(inst(OP_UMOD, &[ty_u, id, q, c_ly]));
            id
        }
    };
    let oz = if local[2] == 1 {
        c_zero
    } else {
        let q1 = next_id();
        let q2 = next_id();
        out.extend(inst(OP_UDIV, &[ty_u, q1, rem, c_lx]));
        out.extend(inst(OP_UDIV, &[ty_u, q2, q1, c_ly]));
        q2
    };
    out.extend(inst(OP_COMPOSITE_CONSTRUCT, &[ty_v3, res, ox, oy, oz]));
}

/// Emits `res = load(lid).x % vol` (exact `LocalInvocationIndex` for flattened `[vol * K, 1, 1]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_local_index(
    out: &mut Vec<u32>,
    next_id: &mut impl FnMut() -> u32,
    inst: fn(u32, &[u32]) -> Vec<u32>,
    ty_v3: u32,
    ty_u: u32,
    lid_var: u32,
    res: u32,
    c_vol: u32,
) {
    let (t, x) = (next_id(), next_id());
    out.extend(inst(OP_LOAD, &[ty_v3, t, lid_var]));
    out.extend(inst(OP_COMPOSITE_EXTRACT, &[ty_u, x, t, 0]));
    out.extend(inst(OP_UMOD, &[ty_u, res, x, c_vol]));
}

/// Emits `[K] x T` array/pointer types and re-declared `Workgroup` variables into `globals`.
pub(super) fn emit_wg_globals(
    plan: &WgPlan,
    globals: &mut Vec<u32>,
    next_id: &mut impl FnMut() -> u32,
    inst: fn(u32, &[u32]) -> Vec<u32>,
    c_k: u32,
) -> HashMap<u32, u32> {
    let mut old_ptr = HashMap::with_capacity(plan.vars.len());
    for v in &plan.vars {
        let arr_ty = next_id();
        let ptr_ty = next_id();
        globals.extend(inst(OP_TYPE_ARRAY, &[arr_ty, v.elem_ty, c_k]));
        globals.extend(inst(OP_TYPE_POINTER, &[ptr_ty, STORAGE_WORKGROUP, arr_ty]));
        globals.extend(inst(OP_VARIABLE, &[ptr_ty, v.id, STORAGE_WORKGROUP]));
        old_ptr.insert(v.id, v.old_ptr_ty);
    }
    old_ptr
}

/// Attempts to rewrite a `Workgroup` variable access (`OpAccessChain`, `OpInBoundsAccessChain`,
/// `OpLoad`, or `OpStore`) inside `main`. Returns `true` if handled.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_rewrite_wg_op(
    op: u32,
    text: &[u32],
    wg_plan: &WgPlan,
    wg_old_ptr: &HashMap<u32, u32>,
    main_slice: u32,
    out: &mut Vec<u32>,
    next_id: &mut impl FnMut() -> u32,
    inst: fn(u32, &[u32]) -> Vec<u32>,
) -> bool {
    match op {
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if text.len() >= 4 && wg_plan.var_set.contains(&text[3]) => {
            let mut ops = vec![text[1], text[2], text[3], main_slice];
            ops.extend_from_slice(&text[4..]);
            out.extend(inst(op, &ops));
            true
        }
        OP_LOAD if wg_plan.var_set.contains(&text[3]) => {
            let tmp = next_id();
            out.extend(inst(OP_ACCESS_CHAIN, &[wg_old_ptr[&text[3]], tmp, text[3], main_slice]));
            let mut ops = vec![text[1], text[2], tmp];
            ops.extend_from_slice(&text[4..]);
            out.extend(inst(OP_LOAD, &ops));
            true
        }
        OP_STORE if wg_plan.var_set.contains(&text[1]) => {
            let tmp = next_id();
            out.extend(inst(OP_ACCESS_CHAIN, &[wg_old_ptr[&text[1]], tmp, text[1], main_slice]));
            let mut ops = vec![tmp, text[2]];
            ops.extend_from_slice(&text[3..]);
            out.extend(inst(OP_STORE, &ops));
            true
        }
        _ => false,
    }
}
