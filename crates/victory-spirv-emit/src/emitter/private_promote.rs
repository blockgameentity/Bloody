//! Promotes read-only-after-init `StorageClass::Private` scalar/vector variables in the entry
//! function to SSA (`VICTORY_PRIVATE_PROMOTE`, default on, `=0` off).
//!
//! `memory_guard` stores the guard-table pointers, fast-path ranges, and region count into
//! `Private` globals once in `%main`'s entry diamond, then reloads them at every guarded memory
//! access (1,326 loads in `f5ee6f5f`, 210 in `e93df671`, 94 each in `b2c93c42`/`0c9f3d9e`).
//! Helper functions only read these globals (zero stores outside `%main`).
//!
//! Complexity: strict O(N) time and memory (`cfg_dom::Intervals`, zero O(N²) bitsets).

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{StorageClass, memory_access};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::Intervals;
use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_SWITCH, def_id, encode, find_functions,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const SC_PRIVATE: u32 = StorageClass::Private as u32;

/// Whether `VICTORY_PRIVATE_PROMOTE` is on (default on; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_PRIVATE_PROMOTE")
}

/// Applies [`run`] in place when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

struct PrivVar {
    decl_idx: usize,
    pointee_ty: u32,
    init: u32,
    eligible: bool,
    other_fn_reads: bool,
    other_fn_writes: bool,
    entry_stores: Vec<(usize, usize, u32)>, // (blk, inst_idx, val_id)
    entry_loads: Vec<(usize, usize, u32, u32)>, // (blk, inst_idx, res_ty, res_id)
}

/// Promotes qualifying `StorageClass::Private` variables in the sole entry function.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> { run_with_min_loads(bytes, 2) }
pub(crate) fn run_with_min_loads(bytes: &[u8], min_loads: usize) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }

    let mut entry_points = Vec::new();
    let mut scalar_or_vec_ty: HashSet<u32> = HashSet::new();
    let mut priv_ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut decorated: HashSet<u32> = HashSet::new();
    let mut has_group_dec = false;
    let mut vars: HashMap<u32, PrivVar> = HashMap::new();
    let mut first_fn = insts.len();

    for (idx, &inst) in insts.iter().enumerate() {
        let o = ops_of(&w, inst);
        match inst.op {
            OP_FUNCTION => {
                first_fn = idx;
                break;
            }
            OP_ENTRY_POINT if o.len() >= 2 => entry_points.push(o[1]),
            OP_TYPE_BOOL if !o.is_empty() => {
                scalar_or_vec_ty.insert(o[0]);
            }
            OP_TYPE_INT if o.len() >= 2 => {
                scalar_or_vec_ty.insert(o[0]);
            }
            OP_TYPE_FLOAT if o.len() >= 2 => {
                scalar_or_vec_ty.insert(o[0]);
            }
            OP_TYPE_VECTOR if o.len() >= 2 && scalar_or_vec_ty.contains(&o[1]) => {
                scalar_or_vec_ty.insert(o[0]);
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_PRIVATE => {
                priv_ptr_pointee.insert(o[0], o[2]);
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                decorated.insert(o[0]);
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => has_group_dec = true,
            OP_VARIABLE if o.len() >= 3 && o[2] == SC_PRIVATE => {
                if let Some(&pointee_ty) = priv_ptr_pointee.get(&o[0])
                    && scalar_or_vec_ty.contains(&pointee_ty)
                {
                    vars.insert(
                        o[1],
                        PrivVar {
                            decl_idx: idx,
                            pointee_ty,
                            init: o.get(3).copied().unwrap_or(0),
                            eligible: true,
                            other_fn_reads: false,
                            other_fn_writes: false,
                            entry_stores: Vec::new(),
                            entry_loads: Vec::new(),
                        },
                    );
                }
            }
            _ => {}
        }
    }

    if has_group_dec || vars.is_empty() || entry_points.len() != 1 {
        return None;
    }
    let entry_fn_id = entry_points[0];
    let mut entry_span = None;
    for &(fs, fe) in &fns {
        let fid = ops_of(&w, insts[fs]).get(1).copied().unwrap_or(0);
        if fid == entry_fn_id {
            entry_span = Some((fs, fe));
        }
    }
    let (efs, efe) = entry_span?;

    // Check declarations/global ops don't reference candidate vars unexpectedly (real ID operands only).
    for &inst in &insts[..first_fn] {
        if matches!(inst.op, OP_VARIABLE | OP_ENTRY_POINT)
            || is_id_annotation(inst.op)
            || matches!(
                inst.op,
                x if x == Op::Constant as u32
                    || x == Op::SpecConstant as u32
                    || x == Op::ConstantTrue as u32
                    || x == Op::ConstantFalse as u32
                    || x == Op::SpecConstantTrue as u32
                    || x == Op::SpecConstantFalse as u32
                    || x == Op::ConstantNull as u32
                    || x == Op::Undef as u32
                    || x == Op::Capability as u32
                    || x == Op::Extension as u32
                    || x == Op::ExtInstImport as u32
                    || x == Op::MemoryModel as u32
                    || x == Op::ExecutionMode as u32
                    || x == 331 // OpExecutionModeId
                    || x == Op::Source as u32
                    || x == Op::SourceContinued as u32
                    || x == Op::SourceExtension as u32
                    || x == Op::String as u32
                    || x == 330 // OpModuleProcessed
                    || (19..=39).contains(&x) // OpTypeVoid..OpTypeForwardPointer
            )
        {
            continue;
        }
        let mut ops = ops_of(&w, inst).to_vec();
        let ok = rewrite_values(inst.op, &mut ops, |id| {
            if let Some(v) = vars.get_mut(&id) {
                v.eligible = false;
            }
            id
        });
        if !ok {
            let skip = match defined_id_index(inst.op as u16) {
                Some(Some(di)) => di + 1,
                _ => 0,
            };
            for &id in ops.iter().skip(skip) {
                if let Some(v) = vars.get_mut(&id) {
                    v.eligible = false;
                }
            }
        }
    }
    for (&id, v) in &mut vars {
        if decorated.contains(&id) {
            v.eligible = false;
        }
    }

    // Build block list for entry function so we can record `(blk, idx)` directly.
    let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
    let mut idx_to_blk = vec![usize::MAX; insts.len()];
    {
        let mut bi = efs + 1;
        while bi < efe {
            if insts[bi].op == OP_LABEL {
                let lbl = ops_of(&w, insts[bi])[0];
                let mut bj = bi + 1;
                while bj < efe && insts[bj].op != OP_LABEL {
                    bj += 1;
                }
                let bk = blocks.len();
                for slot in &mut idx_to_blk[bi..bj] {
                    *slot = bk;
                }
                blocks.push((lbl, bi, bj));
                bi = bj;
            } else {
                bi += 1;
            }
        }
    }
    if blocks.is_empty() {
        return None;
    }

    // Scan all functions to classify every use of every candidate Private variable.
    for &(fs, fe) in &fns {
        let is_entry = fs == efs;
        for (idx, &inst) in insts[fs..=fe].iter().enumerate() {
            let abs_idx = fs + idx;
            let o = ops_of(&w, inst);
            match inst.op {
                OP_LOAD if o.len() >= 3 => {
                    let is_vol = o.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0);
                    if let Some(v) = vars.get_mut(&o[2]) {
                        if is_vol {
                            v.eligible = false;
                        } else if is_entry {
                            let bk = idx_to_blk[abs_idx];
                            if bk != usize::MAX {
                                v.entry_loads.push((bk, abs_idx, o[0], o[1]));
                            } else {
                                v.eligible = false;
                            }
                        } else {
                            v.other_fn_reads = true;
                        }
                    }
                    // Disqualify if var appears in any non-pointer operand.
                    for &id in &o[3..] {
                        if let Some(v) = vars.get_mut(&id) {
                            v.eligible = false;
                        }
                    }
                }
                OP_STORE if o.len() >= 2 => {
                    let is_vol = o.get(2).is_some_and(|&m| m & memory_access::VOLATILE != 0);
                    if let Some(v) = vars.get_mut(&o[0]) {
                        if is_vol {
                            v.eligible = false;
                        } else if is_entry {
                            let bk = idx_to_blk[abs_idx];
                            if bk != usize::MAX {
                                v.entry_stores.push((bk, abs_idx, o[1]));
                            } else {
                                v.eligible = false;
                            }
                        } else {
                            v.other_fn_writes = true;
                            v.eligible = false;
                        }
                    }
                    if let Some(v) = vars.get_mut(&o[1]) {
                        v.eligible = false;
                    }
                }
                OP_FUNCTION | OP_FUNCTION_END | OP_LABEL => {}
                _ => {
                    let mut ops = o.to_vec();
                    let ok = rewrite_values(inst.op, &mut ops, |id| {
                        if let Some(v) = vars.get_mut(&id) {
                            v.eligible = false;
                        }
                        id
                    });
                    if !ok {
                        let skip = match defined_id_index(inst.op as u16) {
                            Some(Some(di)) => di + 1,
                            _ => 0,
                        };
                        for &id in o.iter().skip(skip) {
                            if let Some(v) = vars.get_mut(&id) {
                                v.eligible = false;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build lightweight CFG + O(N) DFS dominance intervals for entry function.
    let nb = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut succs = vec![Vec::new(); nb];
    let mut preds = vec![Vec::new(); nb];
    for (k, &(_, bs, be)) in blocks.iter().enumerate() {
        if be <= bs {
            continue;
        }
        let term = insts[be - 1];
        let o = ops_of(&w, term);
        let mut add = |to: u32| {
            if let Some(&t) = lbl_to_bi.get(&to)
                && !succs[k].contains(&t)
            {
                succs[k].push(t);
                preds[t].push(k);
            }
        };
        match term.op {
            OP_BRANCH if !o.is_empty() => add(o[0]),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                add(o[1]);
                add(o[2]);
            }
            OP_SWITCH if o.len() >= 2 => {
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; nb];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    let (intervals, _, _) = Intervals::build(&reachable, &preds);

    // Track deterministic order of candidate variable IDs.
    let mut var_ids: Vec<u32> = vars.keys().copied().collect();
    var_ids.sort_unstable();

    let mut bound = w[3];
    let mut dead_inst = vec![false; insts.len()];
    let mut alias: HashMap<u32, u32> = HashMap::new();
    #[allow(clippy::type_complexity)] let mut insert_phis: HashMap<usize, Vec<(u32, u32, u32, u32, u32, u32)>> = HashMap::new(); // merge_blk -> (ty, phi, v0, l0, v1, l1)
    let mut any_change = false;

    for vid in var_ids {
        let v = &vars[&vid];
        if !v.eligible || v.other_fn_writes || v.entry_loads.is_empty() {
            continue;
        }
        // Refuse if any load has decorated result or mismatched type.
        if v.entry_loads.iter().any(|&(_, _, ty, res)| ty != v.pointee_ty || decorated.contains(&res)) {
            continue;
        }

        // Determine distinct blocks storing to `v`.
        let mut store_blks: Vec<usize> = Vec::new();
        for &(sb, _, _) in &v.entry_stores {
            if !store_blks.contains(&sb) {
                store_blks.push(sb);
            }
        }

        // Pattern A: all stores occur in a single reachable block `sb` that dominates all loads.
        if store_blks.len() == 1 {
            let sb = store_blks[0];
            if !reachable[sb] {
                continue;
            }
            let all_ok = v.entry_loads.iter().all(|&(lb, li, _, _)| {
                if lb == sb {
                    v.entry_stores.iter().any(|&(b, si, _)| b == sb && si < li) || v.init != 0
                } else {
                    reachable[lb] && intervals.contains(sb, lb)
                }
            });
            if !all_ok {
                continue;
            }
            let last_val = v.entry_stores.last().map(|s| s.2).unwrap_or(v.init);
            if last_val == 0 {
                continue;
            }
            for &(lb, li, _, res) in &v.entry_loads {
                let val = if lb == sb {
                    let mut cur = v.init;
                    for &(b, si, sv) in &v.entry_stores {
                        if b == sb && si < li {
                            cur = sv;
                        }
                    }
                    cur
                } else {
                    last_val
                };
                if val != 0 {
                    alias.insert(res, val);
                    dead_inst[li] = true;
                    any_change = true;
                }
            }
            if !v.other_fn_reads && v.entry_loads.iter().all(|&(_, li, _, _)| dead_inst[li]) {
                for &(_, si, _) in &v.entry_stores {
                    dead_inst[si] = true;
                }
                dead_inst[v.decl_idx] = true;
            }
            continue;
        }

        // Pattern B: entry-diamond init — stored in block `0` and one immediate successor `ib`
        // such that `preds[ib] == [0]`, `succs[ib] == [mb]`, and `preds[mb] == {0, ib}`.
        if store_blks.len() == 2 && store_blks.contains(&0) && v.entry_loads.len() >= min_loads {
            let ib = if store_blks[0] == 0 { store_blks[1] } else { store_blks[0] };
            if !reachable[ib] || preds[ib].len() != 1 || preds[ib][0] != 0 || succs[ib].len() != 1 {
                continue;
            }
            let mb = succs[ib][0];
            if mb == 0 || mb == ib || !reachable[mb] || preds[mb].len() != 2 {
                continue;
            }
            if !preds[mb].contains(&0) || !preds[mb].contains(&ib) {
                continue;
            }
            // Verify every load is either in `0`, in `ib`, or dominated by `mb`.
            let all_dom = v.entry_loads.iter().all(|&(lb, li, _, _)| {
                if lb == 0 {
                    v.entry_stores.iter().any(|&(b, si, _)| b == 0 && si < li) || v.init != 0
                } else if lb == ib {
                    true
                } else {
                    reachable[lb] && intervals.contains(mb, lb)
                }
            });
            if !all_dom {
                continue;
            }
            let Some(&(_, _, v0)) = v.entry_stores.iter().rev().find(|&&(b, _, _)| b == 0) else {
                continue;
            };
            let Some(&(_, _, v1)) = v.entry_stores.iter().rev().find(|&&(b, _, _)| b == ib) else {
                continue;
            };
            // Only insert an OpPhi if it actually saves instructions.
            let phi_id = bound;
            bound += 1;
            insert_phis.entry(mb).or_default().push((
                v.pointee_ty,
                phi_id,
                v0,
                blocks[0].0,
                v1,
                blocks[ib].0,
            ));
            for &(lb, li, _, res) in &v.entry_loads {
                let val = if lb == 0 {
                    let mut cur = v.init;
                    for &(b, si, sv) in &v.entry_stores {
                        if b == 0 && si < li {
                            cur = sv;
                        }
                    }
                    cur
                } else if lb == ib {
                    let mut cur = v0;
                    for &(b, si, sv) in &v.entry_stores {
                        if b == ib && si < li {
                            cur = sv;
                        }
                    }
                    cur
                } else {
                    phi_id
                };
                if val != 0 {
                    alias.insert(res, val);
                    dead_inst[li] = true;
                    any_change = true;
                }
            }
            if !v.other_fn_reads && v.entry_loads.iter().all(|&(_, li, _, _)| dead_inst[li]) {
                for &(_, si, _) in &v.entry_stores {
                    dead_inst[si] = true;
                }
                dead_inst[v.decl_idx] = true;
            }
        }
    }

    if !any_change {
        return None;
    }

    let resolve = |mut id: u32| -> u32 {
        while let Some(&next) = alias.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    };

    // Rewrite all uses in the entry function.
    for (idx, &inst) in insts[efs..=efe].iter().enumerate() {
        let abs = efs + idx;
        if dead_inst[abs] {
            continue;
        }
        let ops = &mut w[inst.at + 1..inst.at + inst.len];
        rewrite_values(inst.op, ops, |id| if alias.contains_key(&id) { resolve(id) } else { id });
    }

    // Collect deleted result IDs to prune orphaned OpName/OpDecorate annotations & OpEntryPoint refs.
    let mut deleted_ids: HashSet<u32> = HashSet::new();
    for (idx, &inst) in insts.iter().enumerate() {
        if dead_inst[idx]
            && let Some(id) = def_id(&w, inst)
        {
            deleted_ids.insert(id);
        }
    }

    // Rebuild module words, inserting new OpPhis right after each merge block's OpLabel.
    let mut out = Vec::with_capacity(w.len() + insert_phis.len() * 16);
    out.extend_from_slice(&w[..3]);
    out.push(bound);
    out.push(w[4]);
    let mut lbl_to_merge_phis: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
    for (mb, phis) in insert_phis {
        let encoded = phis
            .into_iter()
            .map(|(ty, phi_id, v0, l0, v1, l1)| {
                encode(OP_PHI, &[ty, phi_id, resolve(v0), l0, resolve(v1), l1])
            })
            .collect();
        lbl_to_merge_phis.insert(blocks[mb].0, encoded);
    }
    for (idx, &inst) in insts.iter().enumerate() {
        if dead_inst[idx] {
            continue;
        }
        if is_id_annotation(inst.op)
            && let Some(&tgt) = ops_of(&w, inst).first()
            && deleted_ids.contains(&tgt)
        {
            continue;
        }
        if inst.op == OP_ENTRY_POINT {
            let o = ops_of(&w, inst);
            if o.len() >= 3 {
                // Skip ExecutionModel (0), EntryPoint ID (1), and NUL-terminated UTF-8 Name starting at 2.
                let mut p = 2;
                while p < o.len() {
                    let word = o[p];
                    p += 1;
                    if (word & 0xff) == 0
                        || (word & 0xff00) == 0
                        || (word & 0xff_0000) == 0
                        || (word & 0xff00_0000) == 0
                    {
                        break;
                    }
                }
                if o[p..].iter().any(|id| deleted_ids.contains(id)) {
                    let mut new_ops = Vec::with_capacity(o.len());
                    new_ops.extend_from_slice(&o[..p]);
                    for &id in &o[p..] {
                        if !deleted_ids.contains(&id) {
                            new_ops.push(id);
                        }
                    }
                    out.extend_from_slice(&encode(OP_ENTRY_POINT, &new_ops));
                    continue;
                }
            }
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        if idx >= efs
            && idx <= efe
            && inst.op == OP_LABEL
            && let Some(phis) = lbl_to_merge_phis.get(&ops_of(&w, inst)[0])
        {
            for phi in phis {
                out.extend_from_slice(phi);
            }
        }
    }
    Some(to_bytes(&out))
}
