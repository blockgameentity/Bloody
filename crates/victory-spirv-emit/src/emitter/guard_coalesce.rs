//! `VICTORY_GUARD_COALESCE` (default on, `=0` off; keyed in both shader caches):
//! buffer guard and range-check coalescing across all shader stages (compute, mesh, pixel, ...).
//!
//! Three exact, semantics-preserving transformations run after `mem2reg`, `reg_opt`,
//! `const_branches`, and `gvn` (before `interlock::wrap`):
//! 1. **Empty guard diamond elimination**: folds `OpSelectionMerge %m; OpBranchConditional %c %t %m`
//!    (when `%t` is empty `OpLabel; OpBranch %m` and `%m` has no `OpPhi`) and fuses single-pred
//!    fallthrough blocks, then sweeps dead comparisons/selects.
//! 2. **Dominating bound propagation**: walks the dominator tree tracking proven lower bounds
//!    `x >= K` from dominating guard checks (both `OpUGreaterThanEqual(x, K)` and
//!    `OpUGreaterThanEqual(OpSelect(OpULessThanEqual(A, view_len), reach, 0), B)` with `B > 0`),
//!    simplifying dominated checks/masks to `%true` / unmasked values and reusing
//!    `const_branches::fold` to prune dead branches.
//! 3. **Straight-line guarded load chain coalescing**: groups `k >= 2` independent guarded
//!    `PhysicalStorageBuffer` loads in a pure-separated chain sharing the same
//!    `(view_len, reach)` or `(avail)` guard key. Checks `max_len` / `max_reach` ONCE on a
//!    single fast-path branch (all `k` loads unconditional, zero per-load branches/PHIs/tail
//!    masks). The slow fallback handles partial out-of-bounds (`min_end <= avail < max_end`)
//!    with exact per-load zeroing and tail masks (branchless safe-anchor clamping when one
//!    anchor load's `(A, B, width)` covers every load in the group; exact per-load guarded
//!    diamonds otherwise).

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::memory_access;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::dominators_with_idom;

const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONSTANT: u32 = Op::Constant as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
const OP_SELECT: u32 = Op::Select as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_NAME: u32 = Op::Name as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces `VICTORY_GUARD_COALESCE` on the current thread (`None`: use env). Tests & sweeps.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

/// Whether `VICTORY_GUARD_COALESCE` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    FORCE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| super::switch::default_on("VICTORY_GUARD_COALESCE"))
}

/// Applies the coalescing pipeline if enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    let preserve = super::lane_batch::enabled() && super::guard_view_opt::has_control_barrier(spirv);
    if let Some(out) = run_mode(spirv, preserve) {
        *spirv = out;
    }
}

/// Finishes `LocalInvocationIndex` load/mask CSE after `lane_batch` has merged barriers.
pub(crate) fn apply_post_lane_batch(spirv: &mut Vec<u8>) {
    if !enabled() || !super::lane_batch::enabled() || !super::guard_view_opt::has_control_barrier(spirv) {
        return;
    }
    let mut cur = spirv.as_slice();
    let mut owned: Option<Vec<u8>> = None;
    if let Some(next) = super::guard_view_opt::cse_pure_dom(cur) {
        owned = Some(next);
        cur = owned.as_deref().unwrap();
    }
    if let Some(next) = super::bool_select_opt::run(cur) {
        owned = Some(next);
        cur = owned.as_deref().unwrap();
    }
    if let Some(next) = pure_dce(cur) {
        owned = Some(next);
    }
    if let Some(out) = owned {
        *spirv = out;
    }
}

/// Runs the guard coalescing pass on raw SPIR-V bytes. Returns `Some(new_bytes)` if modified.
#[cfg(test)]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_mode(bytes, false)
}

fn run_mode(bytes: &[u8], preserve_local_idx: bool) -> Option<Vec<u8>> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    let mut cur = bytes.to_vec();
    let mut any = false;
    for _ in 0..2 {
        let mut round = false;
        if let Some(next) = fold_empty_diamonds(&cur) {
            cur = next;
            round = true;
        }
        if let Some(next) = propagate_dom_bounds(&cur) {
            cur = next;
            round = true;
            if let Some(folded) = super::const_branches::fold(&cur) {
                cur = folded;
            }
            if let Some(next2) = fold_empty_diamonds(&cur) {
                cur = next2;
            }
        }
        if let Some(next) = coalesce_chains(&cur) {
            cur = next;
            round = true;
            if let Some(next2) = fold_empty_diamonds(&cur) {
                cur = next2;
            }
        }
        if let Some(next) = pure_dce(&cur) {
            cur = next;
            round = true;
        }
        if !round {
            break;
        }
        any = true;
    }
    let mut dyn_any = false;
    for _ in 0..256 {
        if let Some(next) = super::guard_dyn_coalesce::coalesce_dynamic_base(&cur) {
            cur = next;
            dyn_any = true;
            any = true;
        } else {
            break;
        }
    }
    if dyn_any
        && let Some(next) = fold_empty_diamonds(&cur)
    {
        cur = next;
    }
    if let Some(next) = super::guard_view_opt::simplify_view_guards(&cur) {
        cur = next;
        any = true;
    }
    if let Some(next) = super::bool_select_opt::run(&cur) {
        cur = next;
        any = true;
    }
    if let Some(next) = super::guard_view_opt::cse_pure_dom_mode(&cur, preserve_local_idx) {
        cur = next;
        any = true;
        if let Some(next2) = super::bool_select_opt::run(&cur) {
            cur = next2;
        }
    }
    if let Some(next) = pure_dce(&cur) {
        cur = next;
        any = true;
    }
    any.then_some(cur)
}

#[derive(Clone, Copy)]
struct Inst {
    op: u32,
    at: usize,
    len: usize,
}

fn to_words(bytes: &[u8]) -> Option<(Vec<u32>, Vec<Inst>)> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut insts = Vec::with_capacity(w.len() / 4);
    let mut at = 5usize;
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if len == 0 || at + len > w.len() {
            return None;
        }
        insts.push(Inst { op: w[at] & 0xffff, at, len });
        at += len;
    }
    Some((w, insts))
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn enc(op: u32, ops: &[u32], out: &mut Vec<u32>) {
    out.push((((1 + ops.len()) as u32) << 16) | op);
    out.extend_from_slice(ops);
}

fn ops_of(w: &[u32], i: Inst) -> &[u32] {
    &w[i.at + 1..i.at + i.len]
}

fn def_id(w: &[u32], i: Inst) -> Option<u32> {
    let idx = defined_id_index(i.op as u16)??;
    w.get(i.at + 1 + idx).copied()
}

fn pure_value_op(op: u32, ops: &[u32]) -> bool {
    match op {
        OP_LOAD | OP_STORE | OP_FUNCTION_CALL | OP_PHI | OP_VARIABLE | OP_BRANCH
        | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_LABEL => {
            false
        }
        // GLSL Modf and Frexp write through an output pointer.
        OP_EXT_INST => ops.len() >= 4 && !matches!(ops[3], 35 | 51),
        _ => (65..=67).contains(&op)
            || (77..=84).contains(&op)
            || (109..=124).contains(&op)
            || (126..=205).contains(&op),
    }
}

pub(super) fn pure_dce_op(op: u32) -> bool {
    // Includes SampledImage (86), Image (100), ImageQuerySizeLod (103),
    // ImageQuerySize (104), and ImageQueryLevels (106).
    matches!(op, 65..=67 | 77..=84 | 86 | 100 | 103 | 104 | 106 | 109..=124 | 126..=205)
}

struct LabelInfo {
    label_at: Vec<usize>,
    refs: Vec<u32>,
    protected: Vec<bool>,
    /// True only for `OpLoopMerge`, `OpSwitch`, `OpName`, `OpDecorate*` targets (excludes `OpPhi`).
    pinned: Vec<bool>,
    /// Number of `OpPhi` incoming block pairs naming this label.
    phi_refs: Vec<u32>,
}

fn label_info(w: &[u32], insts: &[Inst], bound: usize) -> LabelInfo {
    let mut label_at = vec![usize::MAX; bound];
    let mut refs = vec![0u32; bound];
    let mut protected = vec![false; bound];
    let mut pinned = vec![false; bound];
    let mut phi_refs = vec![0u32; bound];
    let mut cur_block = 0usize;
    for (k, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_LABEL if !o.is_empty() => {
                cur_block = o[0] as usize;
                if cur_block < bound {
                    label_at[cur_block] = k;
                }
            }
            OP_LOOP_MERGE if o.len() >= 2 => {
                if cur_block < bound {
                    protected[cur_block] = true;
                    pinned[cur_block] = true;
                }
                for &id in &o[..2] {
                    if let Some(r) = refs.get_mut(id as usize) {
                        *r = r.saturating_add(1);
                    }
                    if let Some(p) = protected.get_mut(id as usize) {
                        *p = true;
                    }
                    if let Some(p) = pinned.get_mut(id as usize) {
                        *p = true;
                    }
                }
            }
            OP_SELECTION_MERGE if !o.is_empty() => {
                if let Some(r) = refs.get_mut(o[0] as usize) {
                    *r = r.saturating_add(1);
                }
            }
            OP_BRANCH if !o.is_empty() => {
                if let Some(r) = refs.get_mut(o[0] as usize) {
                    *r = r.saturating_add(1);
                }
            }
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                for &id in &o[1..3] {
                    if let Some(r) = refs.get_mut(id as usize) {
                        *r = r.saturating_add(1);
                    }
                }
            }
            OP_SWITCH if o.len() >= 2 => {
                for &id in &o[1..] {
                    if let Some(r) = refs.get_mut(id as usize) {
                        *r = r.saturating_add(1);
                    }
                    if let Some(p) = protected.get_mut(id as usize) {
                        *p = true;
                    }
                    if let Some(p) = pinned.get_mut(id as usize) {
                        *p = true;
                    }
                }
            }
            OP_PHI if o.len() >= 2 => {
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    if let Some(r) = refs.get_mut(pair[1] as usize) {
                        *r = r.saturating_add(1);
                    }
                    if let Some(r) = phi_refs.get_mut(pair[1] as usize) {
                        *r = r.saturating_add(1);
                    }
                    if let Some(p) = protected.get_mut(pair[1] as usize) {
                        *p = true;
                    }
                }
            }
            OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                if let Some(r) = refs.get_mut(o[0] as usize) {
                    *r = r.saturating_add(1);
                }
                if let Some(p) = protected.get_mut(o[0] as usize) {
                    *p = true;
                }
                if let Some(p) = pinned.get_mut(o[0] as usize) {
                    *p = true;
                }
            }
            _ => {}
        }
    }
    LabelInfo { label_at, refs, protected, pinned, phi_refs }
}

fn label_refs(w: &[u32], insts: &[Inst], bound: usize) -> (Vec<usize>, Vec<u32>, Vec<bool>) {
    let li = label_info(w, insts, bound);
    (li.label_at, li.refs, li.protected)
}

/// Pass 1: eliminates empty `OpSelectionMerge %m; OpBranchConditional %c %t %m` diamonds
/// (including dead guard checks left behind after `dead_calls` / `reg_opt`), and fuses
/// single-predecessor fallthrough blocks so straight-line guarded load chains become contiguous.
pub(super) fn fold_empty_diamonds(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let (label_at, mut refs, protected) = label_refs(&w, &insts, bound);
    let mut skip = vec![false; insts.len()];
    let mut to_branch: HashMap<usize, u32> = HashMap::default();
    let mut changed = false;

    for (k, &i) in insts.iter().enumerate() {
        if i.op != OP_SELECTION_MERGE || k + 1 >= insts.len() || insts[k + 1].op != OP_BRANCH_CONDITIONAL {
            continue;
        }
        let merge = ops_of(&w, i)[0];
        if (merge as usize) >= bound {
            continue;
        }
        let dest = label_at[merge as usize];
        if dest == usize::MAX || dest + 1 >= insts.len() {
            continue;
        }
        // Do not collapse a merge block whose OpPhi distinguishes the incoming edges.
        if insts[dest + 1].op == OP_PHI {
            continue;
        }
        let bc_ops = ops_of(&w, insts[k + 1]);
        let (t, f) = (bc_ops[1], bc_ops[2]);
        let is_empty_arm = |id: u32| -> bool {
            if id == merge {
                return true;
            }
            let idu = id as usize;
            if idu >= bound || refs[idu] != 1 || protected[idu] {
                return false;
            }
            let at = label_at[idu];
            at != usize::MAX
                && at + 1 < insts.len()
                && insts[at + 1].op == OP_BRANCH
                && ops_of(&w, insts[at + 1])[0] == merge
        };
        if !is_empty_arm(t) || !is_empty_arm(f) {
            continue;
        }
        for id in [t, f] {
            if id != merge {
                let at = label_at[id as usize];
                skip[at] = true;
                skip[at + 1] = true;
                refs[id as usize] = refs[id as usize].saturating_sub(1);
            }
        }
        // SelectionMerge (1) + BranchConditional/arms (2) -> single Branch (1): net delta -2.
        refs[merge as usize] = refs[merge as usize].saturating_sub(2);
        skip[k] = true;
        skip[k + 1] = true;
        to_branch.insert(k, merge);
        changed = true;
    }

    // Fuse `OpBranch %m; OpLabel %m` when `%m` is a unique fallthrough target with no OpPhi.
    for (k, &i) in insts.iter().enumerate() {
        if skip[k] || i.op != OP_BRANCH || (k > 0 && insts[k - 1].op == OP_LOOP_MERGE) {
            continue;
        }
        let tgt = ops_of(&w, i)[0];
        if (tgt as usize) >= bound || refs[tgt as usize] != 1 || protected[tgt as usize] {
            continue;
        }
        let at = label_at[tgt as usize];
        if at == k + 1 && at + 1 < insts.len() && insts[at + 1].op != OP_PHI && !skip[at] {
            skip[k] = true;
            skip[at] = true;
            changed = true;
        }
    }

    // Also fuse rewritten `to_branch` directly if its merge block immediately follows and is unshared.
    for (&k, &merge) in super::guard_spv::in_order(&to_branch) {
        let mut mid_skip = true;
        let dest = label_at[merge as usize];
        if dest != usize::MAX && dest > k + 1 && dest + 1 < insts.len() {
            for s in &skip[k + 2..dest] {
                if !*s {
                    mid_skip = false;
                    break;
                }
            }
            if mid_skip
                && refs[merge as usize] == 1
                && !protected[merge as usize]
                && insts[dest + 1].op != OP_PHI
            {
                skip[dest] = true;
            }
        }
    }

    if !changed {
        return None;
    }

    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (k, &i) in insts.iter().enumerate() {
        if let Some(&merge) = to_branch.get(&k) {
            let dest = label_at[merge as usize];
            if dest == usize::MAX || !skip[dest] {
                enc(OP_BRANCH, &[merge], &mut out);
            }
            continue;
        }
        if !skip[k] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}

/// Drops dead pure value instructions (excluding loads/calls/side effects) in one O(N) pass.
pub(super) fn pure_dce(bytes: &[u8]) -> Option<Vec<u8>> {
    super::pure_dce_blood::run(bytes).unwrap_or_else(|| pure_dce_with(bytes, |_, _| false))
}

/// [`pure_dce`], which also drops the unused results of instructions `more` names by opcode and operands.
pub(super) fn pure_dce_with(bytes: &[u8], more: impl Fn(u32, &[u32]) -> bool) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut def_at = vec![usize::MAX; bound];
    let mut uses = vec![0u32; bound];
    let mut decorated = vec![false; bound];
    let mut glsl_id = 0u32;
    let ext_import = Op::ExtInstImport as u32;
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == ext_import
            && o.len() == 5
            && o[1] == u32::from_le_bytes(*b"GLSL")
            && o[2] == u32::from_le_bytes(*b".std")
            && o[3] == u32::from_le_bytes(*b".450")
            && o[4] == 0
        {
            glsl_id = o[0];
        } else if matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
            && let Some(&id) = o.first()
                && (id as usize) < bound
            {
                decorated[id as usize] = true;
            }
    }
    let is_dead_cand = |i: Inst| -> bool {
        if pure_dce_op(i.op) || more(i.op, ops_of(&w, i)) {
            return true;
        }
        if i.op == OP_EXT_INST && glsl_id != 0 {
            let o = ops_of(&w, i);
            // Exclude Modf (35) and Frexp (51), which write through a pointer operand.
            return o.len() >= 4 && o[2] == glsl_id && o[3] != 35 && o[3] != 51;
        }
        false
    };
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        #[allow(clippy::needless_range_loop)] for j in k + 1..end {
            let i = insts[j];
            if let Some(d) = def_id(&w, i)
                && (d as usize) < bound
            {
                def_at[d as usize] = j;
            }
            for u in operand_uses(&w, i) {
                if (u as usize) < bound {
                    uses[u as usize] = uses[u as usize].saturating_add(1);
                }
            }
        }
        k = end + 1;
    }
    let mut dead = vec![false; insts.len()];
    let mut work = VecDeque::new();
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        #[allow(clippy::needless_range_loop)] for j in k + 1..end {
            let i = insts[j];
            if is_dead_cand(i)
                && let Some(d) = def_id(&w, i)
                && (d as usize) < bound
                && uses[d as usize] == 0
                && !decorated[d as usize]
            {
                work.push_back(j);
            }
        }
        k = end + 1;
    }
    let mut changed = false;
    while let Some(j) = work.pop_front() {
        if dead[j] {
            continue;
        }
        dead[j] = true;
        changed = true;
        for u in operand_uses(&w, insts[j]) {
            let uu = u as usize;
            if uu < bound && uses[uu] > 0 {
                uses[uu] -= 1;
                if uses[uu] == 0 && !decorated[uu] {
                    let dj = def_at[uu];
                    if dj != usize::MAX && !dead[dj] && is_dead_cand(insts[dj]) {
                        work.push_back(dj);
                    }
                }
            }
        }
    }
    if !changed {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (j, &i) in insts.iter().enumerate() {
        if !dead[j] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}

/// Returns all value/id operands read by `i` (conservative for unknown/no-result ops).
fn operand_uses(w: &[u32], i: Inst) -> Vec<u32> {
    let o = ops_of(w, i);
    match i.op {
        OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_BRANCH | OP_NAME | OP_DECORATE
        | OP_DECORATE_ID | OP_DECORATE_STRING => Vec::new(),
        OP_SWITCH | OP_BRANCH_CONDITIONAL => o.first().copied().into_iter().collect(),
        OP_PHI => o.get(2..).map_or(Vec::new(), |s| s.as_chunks::<2>().0.iter().map(|p| p[0]).collect()),
        OP_COMPOSITE_EXTRACT => o.get(2).copied().into_iter().collect(),
        OP_LOAD => o.get(2).copied().into_iter().collect(),
        OP_STORE => o.iter().take(2).copied().collect(),
        OP_EXT_INST => o.get(4..).unwrap_or(&[]).to_vec(),
        OP_FUNCTION_CALL => o.get(3..).unwrap_or(&[]).to_vec(),
        OP_VARIABLE => o.get(3..).unwrap_or(&[]).to_vec(),
        _ => match defined_id_index(i.op as u16) {
            Some(Some(1)) => o.get(2..).unwrap_or(&[]).to_vec(),
            // Instructions without a result ID (OpReturnValue, OpImageWrite, OpAtomic*,
            // mesh outputs, etc.) may read any operand: keep them all conservatively alive.
            _ => o.to_vec(),
        },
    }
}

/// Parsed type/constant table from a module's header section.
struct ModInfo {
    bool_ty: u32,
    u32_ty: u32,
    u64_ty: u32,
    const_true: u32,
    const_false: u32,
    int_info: HashMap<u32, (u32, bool)>, // ty -> (width, signed)
    vec_info: HashMap<u32, (u32, u32)>,  // ty -> (elem_ty, count)
    ptr_info: HashMap<u32, (u32, u32)>,  // ty -> (storage_class, pointee_ty)
    const_u32: HashMap<u32, u32>,
    const_u64: HashMap<u32, u64>,
    is_zero: HashSet<u32>,
    res_ty: HashMap<u32, u32>,
    insert_at: usize, // instruction index right before first OpFunction
    next_id: u32,
    new_decls: Vec<u32>,
    u32_const_by_val: HashMap<u32, u32>,
    u64_const_by_val: HashMap<u64, u32>,
    zero_by_ty: HashMap<u32, u32>,
}

impl ModInfo {
    fn parse(w: &[u32], insts: &[Inst]) -> Self {
        let mut m = ModInfo {
            bool_ty: 0,
            u32_ty: 0,
            u64_ty: 0,
            const_true: 0,
            const_false: 0,
            int_info: HashMap::new(),
            vec_info: HashMap::new(),
            ptr_info: HashMap::new(),
            const_u32: HashMap::new(),
            const_u64: HashMap::new(),
            is_zero: HashSet::new(),
            res_ty: HashMap::new(),
            insert_at: insts.iter().position(|i| i.op == OP_FUNCTION).unwrap_or(insts.len()),
            next_id: w[3],
            new_decls: Vec::new(),
            u32_const_by_val: HashMap::new(),
            u64_const_by_val: HashMap::new(),
            zero_by_ty: HashMap::new(),
        };
        for &i in &insts[..m.insert_at] {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_BOOL if !o.is_empty() => m.bool_ty = o[0],
                OP_TYPE_INT if o.len() >= 3 => {
                    let signed = o[2] != 0;
                    m.int_info.insert(o[0], (o[1], signed));
                    if o[1] == 32 && !signed && m.u32_ty == 0 {
                        m.u32_ty = o[0];
                    }
                    if o[1] == 64 && !signed && m.u64_ty == 0 {
                        m.u64_ty = o[0];
                    }
                }
                OP_TYPE_VECTOR if o.len() >= 3 => {
                    m.vec_info.insert(o[0], (o[1], o[2]));
                }
                OP_TYPE_POINTER if o.len() >= 3 => {
                    m.ptr_info.insert(o[0], (o[1], o[2]));
                }
                OP_CONSTANT_TRUE if o.len() >= 2 => {
                    m.const_true = o[1];
                    m.res_ty.insert(o[1], o[0]);
                }
                OP_CONSTANT_FALSE if o.len() >= 2 => {
                    m.const_false = o[1];
                    m.res_ty.insert(o[1], o[0]);
                }
                OP_CONSTANT if o.len() >= 3 => {
                    let (ty, id) = (o[0], o[1]);
                    m.res_ty.insert(id, ty);
                    if let Some(&(width, signed)) = m.int_info.get(&ty) {
                        if width == 32 {
                            m.const_u32.insert(id, o[2]);
                            if !signed {
                                m.u32_const_by_val.entry(o[2]).or_insert(id);
                            }
                            if o[2] == 0 {
                                m.is_zero.insert(id);
                                m.zero_by_ty.entry(ty).or_insert(id);
                            }
                        } else if width == 64 && o.len() >= 4 {
                            let val = u64::from(o[2]) | (u64::from(o[3]) << 32);
                            m.const_u64.insert(id, val);
                            if !signed {
                                m.u64_const_by_val.entry(val).or_insert(id);
                            }
                            if val == 0 {
                                m.is_zero.insert(id);
                                m.zero_by_ty.entry(ty).or_insert(id);
                            }
                        }
                    }
                }
                OP_CONSTANT_NULL if o.len() >= 2 => {
                    m.res_ty.insert(o[1], o[0]);
                    m.is_zero.insert(o[1]);
                    m.zero_by_ty.entry(o[0]).or_insert(o[1]);
                }
                OP_CONSTANT_COMPOSITE if o.len() >= 2 => {
                    m.res_ty.insert(o[1], o[0]);
                    if o[2..].iter().all(|c| m.is_zero.contains(c)) {
                        m.is_zero.insert(o[1]);
                        m.zero_by_ty.entry(o[0]).or_insert(o[1]);
                    }
                }
                _ => {}
            }
        }
        // Record result types of function instructions too.
        for &i in &insts[m.insert_at..] {
            let o = ops_of(w, i);
            if let Some(Some(1)) = defined_id_index(i.op as u16)
                && o.len() >= 2
            {
                m.res_ty.insert(o[1], o[0]);
            }
        }
        m
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn ensure_true(&mut self) -> Option<u32> {
        if self.const_true != 0 {
            return Some(self.const_true);
        }
        if self.bool_ty == 0 {
            return None;
        }
        let id = self.alloc();
        enc(OP_CONSTANT_TRUE, &[self.bool_ty, id], &mut self.new_decls);
        self.const_true = id;
        self.res_ty.insert(id, self.bool_ty);
        Some(id)
    }

    fn ensure_false(&mut self) -> Option<u32> {
        if self.const_false != 0 {
            return Some(self.const_false);
        }
        if self.bool_ty == 0 {
            return None;
        }
        let id = self.alloc();
        enc(OP_CONSTANT_FALSE, &[self.bool_ty, id], &mut self.new_decls);
        self.const_false = id;
        self.res_ty.insert(id, self.bool_ty);
        Some(id)
    }

    fn ensure_u32_const(&mut self, val: u32) -> Option<u32> {
        if let Some(&id) = self.u32_const_by_val.get(&val) {
            return Some(id);
        }
        if self.u32_ty == 0 {
            return None;
        }
        let id = self.alloc();
        enc(OP_CONSTANT, &[self.u32_ty, id, val], &mut self.new_decls);
        self.u32_const_by_val.insert(val, id);
        self.const_u32.insert(id, val);
        self.res_ty.insert(id, self.u32_ty);
        if val == 0 {
            self.is_zero.insert(id);
            self.zero_by_ty.entry(self.u32_ty).or_insert(id);
        }
        Some(id)
    }

    fn ensure_u64_const(&mut self, val: u64) -> Option<u32> {
        if let Some(&id) = self.u64_const_by_val.get(&val) {
            return Some(id);
        }
        if self.u64_ty == 0 {
            return None;
        }
        let id = self.alloc();
        enc(
            OP_CONSTANT,
            &[self.u64_ty, id, val as u32, (val >> 32) as u32],
            &mut self.new_decls,
        );
        self.u64_const_by_val.insert(val, id);
        self.const_u64.insert(id, val);
        self.res_ty.insert(id, self.u64_ty);
        if val == 0 {
            self.is_zero.insert(id);
            self.zero_by_ty.entry(self.u64_ty).or_insert(id);
        }
        Some(id)
    }

    fn ensure_zero(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.zero_by_ty.get(&ty) {
            return id;
        }
        let id = self.alloc();
        enc(OP_CONSTANT_NULL, &[ty, id], &mut self.new_decls);
        self.is_zero.insert(id);
        self.zero_by_ty.insert(ty, id);
        self.res_ty.insert(id, ty);
        id
    }

    fn ensure_bool_vec_ty(&mut self, count: u32) -> u32 {
        if let Some((&ty, _)) =
            self.vec_info.iter().find(|&(_, &(e, c))| e == self.bool_ty && c == count)
        {
            return ty;
        }
        let ty = self.alloc();
        enc(OP_TYPE_VECTOR, &[ty, self.bool_ty, count], &mut self.new_decls);
        self.vec_info.insert(ty, (self.bool_ty, count));
        ty
    }

    /// Byte width of an integer or vector-of-integer/float type (`None` if unsupported).
    fn type_bytes(&self, ty: u32) -> Option<(u32, u32, u32)> {
        // returns (total_bytes, elem_ty, lanes)
        if let Some(&(width, _)) = self.int_info.get(&ty) {
            return (width == 32).then_some((4, ty, 1));
        }
        if let Some(&(elem, count)) = self.vec_info.get(&ty)
            && let Some(&(width, _)) = self.int_info.get(&elem)
                && width == 32
            {
                return Some((count * 4, elem, count));
            }
        None
    }
}

/// Pass 2: dominator-scoped lower-bound propagation for `u32` / `u64` range checks.
fn propagate_dom_bounds(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::parse(&w, &insts);
    if info.bool_ty == 0 {
        return None;
    }
    let mut def_inst: HashMap<u32, Inst> = HashMap::new();
    let mut changed = false;
    let mut repl: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();

    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        let body = (k..end).find(|&j| insts[j].op == OP_LABEL);
        let Some(body) = body else {
            k = end + 1;
            continue;
        };
        let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
        #[allow(clippy::needless_range_loop)] for j in body..end {
            if insts[j].op == OP_LABEL {
                blocks.push((ops_of(&w, insts[j])[0], j, j + 1));
            } else if let Some(last) = blocks.last_mut() {
                last.2 = j + 1;
            }
            if let Some(d) = def_id(&w, insts[j]) {
                def_inst.insert(d, insts[j]);
            }
        }
        let nb = blocks.len();
        if nb < 2 {
            k = end + 1;
            continue;
        }
        let lbl_to_blk: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(bi, b)| (b.0, bi)).collect();
        let mut succ = vec![Vec::new(); nb];
        let mut preds = vec![Vec::new(); nb];
        for (bi, &(_, bs, be)) in blocks.iter().enumerate() {
            if bs >= be {
                continue;
            }
            let term = insts[be - 1];
            let o = ops_of(&w, term);
            let push = |t: u32, succ: &mut [Vec<usize>], preds: &mut [Vec<usize>]| {
                if let Some(&ti) = lbl_to_blk.get(&t) {
                    succ[bi].push(ti);
                    preds[ti].push(bi);
                }
            };
            if term.op == OP_BRANCH && !o.is_empty() {
                push(o[0], &mut succ, &mut preds);
            } else if term.op == OP_BRANCH_CONDITIONAL && o.len() >= 3 {
                push(o[1], &mut succ, &mut preds);
                push(o[2], &mut succ, &mut preds);
            } else if term.op == OP_SWITCH {
                // Ignoring case edges can turn a join into a single-predecessor
                // block and incorrectly prove a bound on every incoming path.
                let ty = info.res_ty.get(&o[0])?;
                let stride = if info.int_info.get(ty)?.0 > 32 { 3 } else { 2 };
                push(o[1], &mut succ, &mut preds);
                for case in o[2..].chunks_exact(stride) {
                    push(case[stride - 1], &mut succ, &mut preds);
                }
            }
        }
        let mut reach = vec![false; nb];
        let mut q = VecDeque::from([0usize]);
        reach[0] = true;
        while let Some(u) = q.pop_front() {
            for &v in &succ[u] {
                if !reach[v] {
                    reach[v] = true;
                    q.push_back(v);
                }
            }
        }
        for p in &mut preds {
            p.retain(|&u| reach[u]);
        }
        let (_dom, idom) = dominators_with_idom(&reach, &preds);
        let mut children = vec![Vec::new(); nb];
        for (bi, &parent) in idom.iter().enumerate() {
            if bi != 0 && reach[bi] && parent != usize::MAX {
                children[parent].push(bi);
            }
        }

        // DFS over the dominator tree with scoped facts.
        let mut ge32: HashMap<u32, u32> = HashMap::new();
        let mut ge64: HashMap<u32, u64> = HashMap::new();
        let mut known_true: HashSet<u32> = HashSet::new();
        let mut known_false: HashSet<u32> = HashSet::new();

        struct Frame {
            bi: usize,
            saved_ge32: Vec<(u32, Option<u32>)>,
            saved_ge64: Vec<(u32, Option<u64>)>,
            saved_true: Vec<u32>,
            exit: bool,
        }
        let mut stack = vec![Frame {
            bi: 0,
            saved_ge32: Vec::new(),
            saved_ge64: Vec::new(),
            saved_true: Vec::new(),
            exit: false,
        }];
        while let Some(frame) = stack.pop() {
            let bi = frame.bi;
            if frame.exit {
                // A conjunction may strengthen one bound twice. Undo in stack order.
                for (id, prev) in frame.saved_ge32.into_iter().rev() {
                    match prev {
                        Some(v) => {
                            ge32.insert(id, v);
                        }
                        None => {
                            ge32.remove(&id);
                        }
                    }
                }
                for (id, prev) in frame.saved_ge64.into_iter().rev() {
                    match prev {
                        Some(v) => {
                            ge64.insert(id, v);
                        }
                        None => {
                            ge64.remove(&id);
                        }
                    }
                }
                for id in frame.saved_true {
                    known_true.remove(&id);
                }
                continue;
            }
            let mut saved_ge32 = Vec::new();
            let mut saved_ge64 = Vec::new();
            let mut saved_true = Vec::new();

            // If this block has a single reachable predecessor that conditionally branches here on `true`:
            if preds[bi].len() == 1 {
                let p = preds[bi][0];
                let (_, ps, pe) = blocks[p];
                if ps < pe && insts[pe - 1].op == OP_BRANCH_CONDITIONAL {
                    let bo = ops_of(&w, insts[pe - 1]);
                    if bo.len() >= 3 && bo[1] == blocks[bi].0 && bo[2] != blocks[bi].0 {
                        record_true_facts(
                            bo[0],
                            &w,
                            &def_inst,
                            &info,
                            &mut ge32,
                            &mut ge64,
                            &mut known_true,
                            &mut saved_ge32,
                            &mut saved_ge64,
                            &mut saved_true,
                            0,
                        );
                    }
                }
            }

            // Simplify instructions inside block `bi`.
            let (_, bs, be) = blocks[bi];
            #[allow(clippy::needless_range_loop)] for j in bs..be {
                let i = insts[j];
                let o = ops_of(&w, i);
                let resolve = |id: u32| -> u32 {
                    let mut cur = id;
                    for _ in 0..alias.len() {
                        match alias.get(&cur) {
                            Some(&n) if n != cur => cur = n,
                            _ => break,
                        }
                    }
                    cur
                };
                match i.op {
                    OP_UGE if o.len() >= 4 => {
                        let (ty, res, a, b) = (o[0], o[1], resolve(o[2]), resolve(o[3]));
                        let const_cmp = match (info.const_u32.get(&a), info.const_u32.get(&b)) {
                            (Some(&ca), Some(&cb)) => Some(ca >= cb),
                            _ => match (info.const_u64.get(&a), info.const_u64.get(&b)) {
                                (Some(&ca), Some(&cb)) => Some(ca >= cb),
                                _ => None,
                            },
                        };
                        let proved_true = const_cmp == Some(true)
                            || info.const_u32.get(&b).is_some_and(|&kb| kb == 0 || ge32.get(&a).is_some_and(|&ka| ka >= kb))
                            || info.const_u64.get(&b).is_some_and(|&kb| kb == 0 || ge64.get(&a).is_some_and(|&ka| ka >= kb));
                        if proved_true && let Some(t_id) = info.ensure_true() {
                            alias.insert(res, t_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, t_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if const_cmp == Some(false) && let Some(f_id) = info.ensure_false() {
                            known_false.insert(res);
                            alias.insert(res, f_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, f_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_ULE if o.len() >= 4 => {
                        let (ty, res, a, b) = (o[0], o[1], resolve(o[2]), resolve(o[3]));
                        let const_cmp = match (info.const_u32.get(&a), info.const_u32.get(&b)) {
                            (Some(&ca), Some(&cb)) => Some(ca <= cb),
                            _ => match (info.const_u64.get(&a), info.const_u64.get(&b)) {
                                (Some(&ca), Some(&cb)) => Some(ca <= cb),
                                _ => None,
                            },
                        };
                        let proved_true = const_cmp == Some(true)
                            || info.const_u32.get(&a).is_some_and(|&ka| ka == 0 || ge32.get(&b).is_some_and(|&kb| kb >= ka))
                            || info.const_u64.get(&a).is_some_and(|&ka| ka == 0 || ge64.get(&b).is_some_and(|&kb| kb >= ka));
                        if proved_true && let Some(t_id) = info.ensure_true() {
                            alias.insert(res, t_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, t_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if const_cmp == Some(false) && let Some(f_id) = info.ensure_false() {
                            known_false.insert(res);
                            alias.insert(res, f_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, f_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_ULT if o.len() >= 4 => {
                        let (ty, res, a, b) = (o[0], o[1], resolve(o[2]), resolve(o[3]));
                        let const_cmp = match (info.const_u32.get(&a), info.const_u32.get(&b)) {
                            (Some(&ca), Some(&cb)) => Some(ca < cb),
                            _ => match (info.const_u64.get(&a), info.const_u64.get(&b)) {
                                (Some(&ca), Some(&cb)) => Some(ca < cb),
                                _ => None,
                            },
                        };
                        let proved_true = const_cmp == Some(true)
                            || info.const_u32.get(&a).is_some_and(|&ka| ge32.get(&b).is_some_and(|&kb| kb > ka))
                            || info.const_u64.get(&a).is_some_and(|&ka| ge64.get(&b).is_some_and(|&kb| kb > ka));
                        if proved_true && let Some(t_id) = info.ensure_true() {
                            alias.insert(res, t_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, t_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if const_cmp == Some(false) && let Some(f_id) = info.ensure_false() {
                            known_false.insert(res);
                            alias.insert(res, f_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, f_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_UGT if o.len() >= 4 => {
                        let (ty, res, a, b) = (o[0], o[1], resolve(o[2]), resolve(o[3]));
                        let const_cmp = match (info.const_u32.get(&a), info.const_u32.get(&b)) {
                            (Some(&ca), Some(&cb)) => Some(ca > cb),
                            _ => match (info.const_u64.get(&a), info.const_u64.get(&b)) {
                                (Some(&ca), Some(&cb)) => Some(ca > cb),
                                _ => None,
                            },
                        };
                        let proved_true = const_cmp == Some(true)
                            || info.const_u32.get(&b).is_some_and(|&kb| ge32.get(&a).is_some_and(|&ka| ka > kb))
                            || info.const_u64.get(&b).is_some_and(|&kb| ge64.get(&a).is_some_and(|&ka| ka > kb));
                        if proved_true && let Some(t_id) = info.ensure_true() {
                            alias.insert(res, t_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, t_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if const_cmp == Some(false) && let Some(f_id) = info.ensure_false() {
                            known_false.insert(res);
                            alias.insert(res, f_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, f_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_SELECT if o.len() >= 5 => {
                        let (ty, res, c, tv, fv) =
                            (o[0], o[1], resolve(o[2]), resolve(o[3]), resolve(o[4]));
                        if known_true.contains(&c) || c == info.const_true {
                            alias.insert(res, tv);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, tv], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if known_false.contains(&c) || c == info.const_false {
                            alias.insert(res, fv);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, fv], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_LOGICAL_AND if o.len() >= 4 => {
                        let (ty, res, a, b) = (o[0], o[1], resolve(o[2]), resolve(o[3]));
                        let a_t = known_true.contains(&a) || a == info.const_true;
                        let b_t = known_true.contains(&b) || b == info.const_true;
                        let a_f = known_false.contains(&a) || a == info.const_false;
                        let b_f = known_false.contains(&b) || b == info.const_false;
                        if (a_f || b_f) && let Some(f_id) = info.ensure_false() {
                            known_false.insert(res);
                            alias.insert(res, f_id);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, f_id], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        } else if a_t || b_t {
                            let target = if a_t { b } else { a };
                            alias.insert(res, target);
                            let mut rw = Vec::new();
                            enc(OP_COPY_OBJECT, &[ty, res, target], &mut rw);
                            repl.insert(j, rw);
                            changed = true;
                        }
                    }
                    OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                        let c = resolve(o[0]);
                        if (known_true.contains(&c) || c == info.const_true)
                            && let Some(t_id) = info.ensure_true()
                        {
                            if o[0] != t_id {
                                let mut rw = Vec::new();
                                enc(OP_BRANCH_CONDITIONAL, &[t_id, o[1], o[2]], &mut rw);
                                repl.insert(j, rw);
                                changed = true;
                            }
                        } else if (known_false.contains(&c) || c == info.const_false)
                            && let Some(f_id) = info.ensure_false()
                            && o[0] != f_id {
                                let mut rw = Vec::new();
                                enc(OP_BRANCH_CONDITIONAL, &[f_id, o[1], o[2]], &mut rw);
                                repl.insert(j, rw);
                                changed = true;
                            }
                    }
                    _ => {}
                }
            }

            stack.push(Frame {
                bi,
                saved_ge32,
                saved_ge64,
                saved_true,
                exit: true,
            });
            for &ch in children[bi].iter().rev() {
                stack.push(Frame {
                    bi: ch,
                    saved_ge32: Vec::new(),
                    saved_ge64: Vec::new(),
                    saved_true: Vec::new(),
                    exit: false,
                });
            }
        }
        k = end + 1;
    }

    if !changed {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + info.new_decls.len() + 64);
    out.extend_from_slice(&[w[0], w[1], w[2], info.next_id, w[4]]);
    for (j, &i) in insts.iter().enumerate() {
        if j == info.insert_at {
            out.extend_from_slice(&info.new_decls);
        }
        if let Some(rw) = repl.get(&j) {
            out.extend_from_slice(rw);
        } else {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    // Propagate alias copies globally (every replacement dominates its original id's uses).
    Some(to_bytes(&propagate_copies(&out, &alias)))
}

fn propagate_copies(words: &[u32], alias: &HashMap<u32, u32>) -> Vec<u32> {
    if alias.is_empty() {
        return words.to_vec();
    }
    let resolve = |mut id: u32| -> u32 {
        for _ in 0..alias.len() {
            match alias.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    };
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    let mut at = 5usize;
    let mut in_function = false;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        let ops = &words[at + 1..at + len];
        // Drop the redundant OpCopyObject definitions we inserted for aliased ids,
        // and any OpName/OpDecorate* targeting those removed ids.
        if op == OP_COPY_OBJECT && ops.len() == 3 && alias.contains_key(&ops[1]) {
            at += len;
            continue;
        }
        if super::guard_spv::is_id_annotation(op)
            && ops.first().is_some_and(|id| alias.contains_key(id))
        {
            at += len;
            continue;
        }
        let start = out.len();
        out.extend_from_slice(&words[at..at + len]);
        if op == OP_FUNCTION {
            in_function = true;
        } else if op == OP_FUNCTION_END {
            in_function = false;
        } else if in_function && op != OP_LABEL {
            // In particular, never substitute a coincident literal (shuffle lanes,
            // image operand masks, etc.) or a word in a global constant.
            if !super::guard_spv::rewrite_values(op, &mut out[start + 1..], resolve) {
                return words.to_vec(); // retain the valid OpCopyObject definitions
            }
        }
        at += len;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn record_true_facts(
    cond: u32,
    w: &[u32],
    def_inst: &HashMap<u32, Inst>,
    info: &ModInfo,
    ge32: &mut HashMap<u32, u32>,
    ge64: &mut HashMap<u32, u64>,
    known_true: &mut HashSet<u32>,
    saved_ge32: &mut Vec<(u32, Option<u32>)>,
    saved_ge64: &mut Vec<(u32, Option<u64>)>,
    saved_true: &mut Vec<u32>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    if known_true.insert(cond) {
        saved_true.push(cond);
    }
    let Some(&inst) = def_inst.get(&cond) else {
        return;
    };
    let o = ops_of(w, inst);
    let bump32 = |x: u32,
                  k: u32,
                  ge32: &mut HashMap<u32, u32>,
                  saved: &mut Vec<(u32, Option<u32>)>| {
        let prev = ge32.get(&x).copied();
        if prev.is_none_or(|p| k > p) {
            saved.push((x, prev));
            ge32.insert(x, k);
        }
    };
    let bump64 = |x: u32,
                  k: u64,
                  ge64: &mut HashMap<u32, u64>,
                  saved: &mut Vec<(u32, Option<u64>)>| {
        let prev = ge64.get(&x).copied();
        if prev.is_none_or(|p| k > p) {
            saved.push((x, prev));
            ge64.insert(x, k);
        }
    };
    match inst.op {
        OP_LOGICAL_AND if o.len() >= 4 => {
            record_true_facts(
                o[2], w, def_inst, info, ge32, ge64, known_true, saved_ge32, saved_ge64,
                saved_true, depth + 1,
            );
            record_true_facts(
                o[3], w, def_inst, info, ge32, ge64, known_true, saved_ge32, saved_ge64,
                saved_true, depth + 1,
            );
        }
        OP_UGE | OP_ULE | OP_UGT | OP_ULT if o.len() >= 4 => {
            let (a, b) = (o[2], o[3]);
            let (var, k32, k64) = match inst.op {
                OP_UGE => (a, info.const_u32.get(&b).copied(), info.const_u64.get(&b).copied()),
                OP_ULE => (b, info.const_u32.get(&a).copied(), info.const_u64.get(&a).copied()),
                OP_UGT => (
                    a,
                    info.const_u32.get(&b).and_then(|v| v.checked_add(1)),
                    info.const_u64.get(&b).and_then(|v| v.checked_add(1)),
                ),
                OP_ULT => (
                    b,
                    info.const_u32.get(&a).and_then(|v| v.checked_add(1)),
                    info.const_u64.get(&a).and_then(|v| v.checked_add(1)),
                ),
                _ => unreachable!(),
            };
            if let Some(k) = k32 {
                bump32(var, k, ge32, saved_ge32);
                if k > 0
                    && let Some(&sinst) = def_inst.get(&var)
                    && sinst.op == OP_SELECT
                {
                    let so = ops_of(w, sinst);
                    if so.len() >= 5 && info.is_zero.contains(&so[4]) {
                        bump32(so[3], k, ge32, saved_ge32);
                        record_true_facts(
                            so[2], w, def_inst, info, ge32, ge64, known_true, saved_ge32,
                            saved_ge64, saved_true, depth + 1,
                        );
                    }
                }
            }
            if let Some(k) = k64 {
                bump64(var, k, ge64, saved_ge64);
                if k > 0
                    && let Some(&sinst) = def_inst.get(&var)
                    && sinst.op == OP_SELECT
                {
                    let so = ops_of(w, sinst);
                    if so.len() >= 5 && info.is_zero.contains(&so[4]) {
                        bump64(so[3], k, ge64, saved_ge64);
                        record_true_facts(
                            so[2], w, def_inst, info, ge32, ge64, known_true, saved_ge32,
                            saved_ge64, saved_true, depth + 1,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Guard key identifying accesses bounded by the exact same buffer limits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum GuardKey {
    /// `view_len >= A && reach >= B` (with `B > 0`).
    View { view_len: u32, reach: u32 },
    /// `avail >= B` (with `B > 0`), e.g. `ptr_check_root_reach`.
    Direct { avail: u32 },
}

/// One parsed guarded load diamond in a straight-line chain.
struct GuardedLoad {
    key: GuardKey,
    /// `A`: minimum `view_len` for dword 0 (`0` for `GuardKey::Direct`).
    len0_need: u32,
    /// `B`: minimum `reach` (or `avail`) for the whole load.
    reach_need: u32,
    /// Constant base pointer (`u64` id) and byte offset (`0` if direct).
    base_u64: u32,
    byte_off: u32,
    /// Loaded value type (`int`, `v2int`, `v4int`, ...), pointer type, element type, lane count, byte width.
    val_ty: u32,
    ptr_ty: u32,
    elem_ty: u32,
    lanes: u32,
    width: u32,
    align: u32,
    /// The `OpPhi` id produced at the merge block.
    phi_id: u32,
    /// Then and merge block labels.
    then_lbl: u32,
    merge_lbl: u32,
    /// Per-lane tail masks on `view_len`: `lane -> Some(threshold)` if masked by `OpSelect(ULE(M, view_len), extract(phi, lane), 0)`.
    tail_masks: Vec<(u32, u32, u32)>, // (lane, threshold, select_result_id)
    /// `OpCompositeExtract` result id for each lane if present outside the diamond.
    extracts: HashMap<u32, u32>,
    /// True if `base_u64` is used via `OpIAdd` (`base + const_off`) rather than directly.
    uses_offset: bool,
    /// The `OpConstant` zero id for `val_ty`.
    zero_val: u32,
}

/// Matches `cond` as `(GuardKey, len0_need, reach_need)`.
fn match_guard_cond(
    cond: u32,
    w: &[u32],
    def_inst: &HashMap<u32, Inst>,
    info: &ModInfo,
) -> Option<(GuardKey, u32, u32)> {
    let i = *def_inst.get(&cond)?;
    let o = ops_of(w, i);
    match i.op {
        OP_UGE | OP_ULE if o.len() >= 4 => {
            let (avail, need) = if i.op == OP_UGE {
                (o[2], info.const_u32.get(&o[3]).copied()?)
            } else {
                (o[3], info.const_u32.get(&o[2]).copied()?)
            };
            if need == 0 {
                return None;
            }
            if let Some(&si) = def_inst.get(&avail)
                && si.op == OP_SELECT
            {
                let so = ops_of(w, si);
                if so.len() >= 5 && info.is_zero.contains(&so[4]) {
                    let reach = so[3];
                    if let Some(&ci) = def_inst.get(&so[2])
                        && ci.op == OP_ULE
                    {
                        let co = ops_of(w, ci);
                        if co.len() >= 4
                            && let Some(&a) = info.const_u32.get(&co[2])
                        {
                            let view_len = co[3];
                            return Some((GuardKey::View { view_len, reach }, a, need));
                        }
                    }
                }
            }
            Some((GuardKey::Direct { avail }, 0, need))
        }
        OP_LOGICAL_AND if o.len() >= 4 => {
            let lhs = match_guard_cond(o[2], w, def_inst, info);
            let rhs = match_guard_cond(o[3], w, def_inst, info);
            let as_ule_const = |id: u32| -> Option<(u32, u32)> {
                let ci = *def_inst.get(&id)?;
                if ci.op == OP_ULE {
                    let co = ops_of(w, ci);
                    if co.len() >= 4 {
                        return Some((co[3], info.const_u32.get(&co[2]).copied()?));
                    }
                } else if ci.op == OP_UGE {
                    let co = ops_of(w, ci);
                    if co.len() >= 4 {
                        return Some((co[2], info.const_u32.get(&co[3]).copied()?));
                    }
                }
                None
            };
            if let (Some((view_len, a)), Some((GuardKey::Direct { avail: reach }, 0, b))) =
                (as_ule_const(o[2]), rhs)
            {
                return Some((GuardKey::View { view_len, reach }, a, b));
            }
            if let (Some((GuardKey::Direct { avail: reach }, 0, b)), Some((view_len, a))) =
                (lhs, as_ule_const(o[3]))
            {
                return Some((GuardKey::View { view_len, reach }, a, b));
            }
            None
        }
        _ => None,
    }
}

/// Parses the `then` block of a guarded load diamond: expects only optional `OpIAdd base + const`,
/// `OpConvertUToPtr`, one or more aligned `PhysicalStorageBuffer` `OpLoad`s, and `OpBranch merge`.
#[allow(clippy::type_complexity)]
fn match_then_loads(
    then_bs: usize,
    then_be: usize,
    merge_lbl: u32,
    w: &[u32],
    insts: &[Inst],
    info: &ModInfo,
) -> Option<Vec<(u32, u32, u32, u32, u32, u32, u32, bool)>> {
    // returns Vec<(base_u64, byte_off, val_ty, ptr_ty, align, load_res, width, uses_offset?)>
    if then_be < then_bs + 3 {
        return None;
    }
    let last = insts[then_be - 1];
    if last.op != OP_BRANCH || ops_of(w, last)[0] != merge_lbl {
        return None;
    }
    let mut base_add: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut ptr_to_addr: HashMap<u32, (u32, u32, u32, bool)> = HashMap::new();
    let mut found = Vec::new();
    let mut seen_res = HashSet::new();
    for &i in &insts[then_bs + 1..then_be - 1] {
        let o = ops_of(w, i);
        match i.op {
            OP_IADD if o.len() >= 4 && o[0] == info.u64_ty => {
                if let Some(&c) = info.const_u64.get(&o[3]) {
                    let off = u32::try_from(c).ok()?;
                    base_add.insert(o[1], (o[2], off));
                } else if let Some(&c) = info.const_u64.get(&o[2]) {
                    let off = u32::try_from(c).ok()?;
                    base_add.insert(o[1], (o[3], off));
                } else {
                    return None;
                }
            }
            OP_CONVERT_U_TO_PTR if o.len() >= 3 => {
                let (ptr_ty, res, addr) = (o[0], o[1], o[2]);
                let &(sc, _pointee) = info.ptr_info.get(&ptr_ty)?;
                if sc != SC_PHYSICAL_STORAGE_BUFFER {
                    return None;
                }
                if let Some(&(base, off)) = base_add.get(&addr) {
                    ptr_to_addr.insert(res, (base, off, ptr_ty, true));
                } else {
                    ptr_to_addr.insert(res, (addr, 0, ptr_ty, false));
                }
            }
            OP_LOAD if o.len() >= 3 => {
                let (val_ty, res, ptr) = (o[0], o[1], o[2]);
                if !seen_res.insert(res) {
                    return None;
                }
                let &(base, off, ptr_ty, uses_off) = ptr_to_addr.get(&ptr)?;
                // Re-emission retains only Aligned. Never discard memory semantics.
                if o.len() != 5 || o[3] != memory_access::ALIGNED {
                    return None;
                }
                let align = o[4];
                // The original then-block disappears, including intermediate sums
                // and loads. An address depending on one would become undefined.
                if base_add.contains_key(&base) || seen_res.contains(&base) {
                    return None;
                }
                if align < 4 {
                    return None;
                }
                let (width, _elem, _lanes) = info.type_bytes(val_ty)?;
                found.push((base, off, val_ty, ptr_ty, align, res, width, uses_off));
            }
            _ => return None,
        }
    }
    (!found.is_empty()).then_some(found)
}

/// Pass 3: coalesces contiguous/pure-separated chains of guarded loads sharing the same `GuardKey`.
fn coalesce_chains(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut info = ModInfo::parse(&w, &insts);
    if info.bool_ty == 0 || info.u32_ty == 0 || info.u64_ty == 0 {
        return None;
    }
    let li = label_info(&w, &insts, bound);
    let (label_at, refs, protected, pinned, phi_refs) =
        (li.label_at, li.refs, li.protected, li.pinned, li.phi_refs);
    let mut def_inst: HashMap<u32, Inst> = HashMap::new();
    for &i in &insts {
        if let Some(d) = def_id(&w, i) {
            def_inst.insert(d, i);
        }
    }
    // Count uses inside function bodies (skip header declarations whose literal operands
    // such as OpTypeInt 64 or OpConstant 43 can numerically equal function-local SSA ids).
    let mut all_uses: HashMap<u32, Vec<usize>> = HashMap::new();
    for (j, &i) in insts.iter().enumerate().skip(info.insert_at) {
        for u in operand_uses(&w, i) {
            all_uses.entry(u).or_default().push(j);
        }
    }

    // Track per-function rewritten blocks.
    let mut changed = false;
    let mut out_funcs: Vec<u32> = Vec::new();
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        let body = (k..end).find(|&j| insts[j].op == OP_LABEL);
        let Some(body) = body else {
            for &i in &insts[k..=end] {
                out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
            }
            k = end + 1;
            continue;
        };

        // Parse blocks of this function.
        let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
        #[allow(clippy::needless_range_loop)] for j in body..end {
            if insts[j].op == OP_LABEL {
                blocks.push((ops_of(&w, insts[j])[0], j, j + 1));
            } else if let Some(last) = blocks.last_mut() {
                last.2 = j + 1;
            }
        }
        let lbl_to_bi: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(bi, b)| (b.0, bi)).collect();

        // Try to match each block header as the start of a guarded load diamond (1 or more loads).
        let try_diamond = |bi: usize, info: &ModInfo| -> Option<Vec<GuardedLoad>> {
            let (hdr_lbl, bs, be) = blocks[bi];
            if be < bs + 3 {
                return None;
            }
            let sm = insts[be - 2];
            let bc = insts[be - 1];
            if sm.op != OP_SELECTION_MERGE || bc.op != OP_BRANCH_CONDITIONAL {
                return None;
            }
            let merge_lbl = ops_of(&w, sm)[0];
            let bo = ops_of(&w, bc);
            let (cond, then_lbl, else_lbl) = (bo[0], bo[1], bo[2]);
            if else_lbl != merge_lbl {
                return None;
            }
            if (then_lbl as usize) >= bound
                || (merge_lbl as usize) >= bound
                || refs[then_lbl as usize] != 1 + phi_refs[then_lbl as usize]
                || pinned[then_lbl as usize]
                || protected[then_lbl as usize] && phi_refs[then_lbl as usize] == 0
            {
                return None;
            }
            let &then_bi = lbl_to_bi.get(&then_lbl)?;
            let &merge_bi = lbl_to_bi.get(&merge_lbl)?;
            let (_, tbs, tbe) = blocks[then_bi];
            let (_, mbs, mbe) = blocks[merge_bi];
            let (key, len0_need, reach_need) = match_guard_cond(cond, &w, &def_inst, info)?;
            let raw_loads = match_then_loads(tbs, tbe, merge_lbl, &w, &insts, info)?;
            let k_loads = raw_loads.len();
            if phi_refs[then_lbl as usize] != k_loads as u32 {
                return None;
            }
            // Merge block must start with EXACTLY `k_loads` OpPhis matching the `then` loads.
            if mbs + k_loads >= mbe {
                return None;
            }
            if mbs + 1 + k_loads < mbe && insts[mbs + 1 + k_loads].op == OP_PHI {
                return None;
            }
            #[allow(clippy::type_complexity)] let mut by_res: HashMap<u32, (u32, u32, u32, u32, u32, u32, u32, bool)> =
                raw_loads.into_iter().map(|rl| (rl.5, rl)).collect();
            let mut out_loads = Vec::with_capacity(k_loads);
            for p_idx in 0..k_loads {
                let phi_inst = insts[mbs + 1 + p_idx];
                if phi_inst.op != OP_PHI {
                    return None;
                }
                let po = ops_of(&w, phi_inst);
                if po.len() != 6 {
                    return None;
                }
                let phi_id = po[1];
                let (load_res, zero_val) = if po[3] == then_lbl && po[5] == hdr_lbl {
                    (po[2], po[4])
                } else if po[5] == then_lbl && po[3] == hdr_lbl {
                    (po[4], po[2])
                } else {
                    return None;
                };
                if !info.is_zero.contains(&zero_val) {
                    return None;
                }
                let (base_u64, byte_off, val_ty, ptr_ty, align, _, width, uses_offset) =
                    by_res.remove(&load_res)?;
                if po[0] != val_ty {
                    return None;
                }
                let (_, elem_ty, lanes) = info.type_bytes(val_ty)?;
                out_loads.push(GuardedLoad {
                    key,
                    len0_need,
                    reach_need,
                    base_u64,
                    byte_off,
                    val_ty,
                    ptr_ty,
                    elem_ty,
                    lanes,
                    width,
                    align,
                    phi_id,
                    then_lbl,
                    merge_lbl,
                    tail_masks: Vec::new(),
                    extracts: HashMap::new(),
                    uses_offset,
                    zero_val,
                });
            }
            if !by_res.is_empty() {
                return None;
            }
            let _ = label_at[hdr_lbl as usize];
            Some(out_loads)
        };

        // Copy function preamble (everything before first OpLabel).
        for &i in &insts[k..body] {
            out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
        }

        let mut consumed = vec![false; blocks.len()];
        let mut bi = 0usize;
        while bi < blocks.len() {
            if consumed[bi] {
                bi += 1;
                continue;
            }
            let Some(first_loads) = try_diamond(bi, &info) else {
                let (_, bs, be) = blocks[bi];
                for &i in &insts[bs..be] {
                    out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
                }
                bi += 1;
                continue;
            };
            // Extend straight-line chain of contiguous guarded load diamonds sharing the same GuardKey
            // (with only pure non-memory instructions between them).
            let mut diamond_meta: Vec<(u32, u32, usize)> = vec![(
                first_loads[0].then_lbl,
                first_loads[0].merge_lbl,
                first_loads.len(),
            )];
            let mut chain: Vec<GuardedLoad> = first_loads;
            let mut pure_between: Vec<Vec<usize>> = Vec::new();
            let mut visited_bis: Vec<usize> = vec![bi];
            loop {
                let last_m_lbl = chain.last().unwrap().merge_lbl;
                let prev_phi_cnt = diamond_meta.last().unwrap().2;
                let Some(&m_bi) = lbl_to_bi.get(&last_m_lbl) else {
                    break;
                };
                if consumed[m_bi] || pinned[last_m_lbl as usize] {
                    break;
                }
                let Some(next_loads) = try_diamond(m_bi, &info) else {
                    break;
                };
                if next_loads[0].key != chain[0].key {
                    break;
                }
                // Verify all instructions in `m_bi` between its `prev_phi_cnt` OpPhis and its SelectionMerge are pure.
                let (_, mbs, mbe) = blocks[m_bi];
                let mut pure_ok = true;
                let mut mid = Vec::new();
                #[allow(clippy::needless_range_loop)] for j in mbs + 1 + prev_phi_cnt..mbe - 2 {
                    if !pure_value_op(insts[j].op, ops_of(&w, insts[j])) {
                        pure_ok = false;
                        break;
                    }
                    mid.push(j);
                }
                if !pure_ok {
                    break;
                }
                // Ensure `next`'s guard/addresses do not depend on any earlier diamond's phis or mid values.
                let mut chain_defs: HashSet<u32> = chain.iter().map(|g| g.phi_id).collect();
                for pvec in &pure_between {
                    for &pj in pvec {
                        if let Some(d) = def_id(&w, insts[pj]) {
                            chain_defs.insert(d);
                        }
                    }
                }
                for &pj in &mid {
                    if let Some(d) = def_id(&w, insts[pj]) {
                        chain_defs.insert(d);
                    }
                }
                let mut bad_dep = next_loads.iter().any(|nl| chain_defs.contains(&nl.base_u64));
                match next_loads[0].key {
                    GuardKey::View { view_len, reach } => {
                        bad_dep |= chain_defs.contains(&view_len) || chain_defs.contains(&reach);
                    }
                    GuardKey::Direct { avail } => {
                        bad_dep |= chain_defs.contains(&avail);
                    }
                }
                if bad_dep {
                    break;
                }
                // Intermediate merge block `last_m_lbl` must have ONLY:
                // SelectionMerge + BranchConditional + then Branch (3) + next's `prev_phi_cnt` OpPhis.
                let pc = prev_phi_cnt as u32;
                if refs[last_m_lbl as usize] != 3 + pc || phi_refs[last_m_lbl as usize] != pc {
                    break;
                }
                diamond_meta.push((
                    next_loads[0].then_lbl,
                    next_loads[0].merge_lbl,
                    next_loads.len(),
                ));
                pure_between.push(mid);
                visited_bis.push(m_bi);
                chain.extend(next_loads);
            }

            if diamond_meta.len() < 2 {
                let (_, bs, be) = blocks[bi];
                for &i in &insts[bs..be] {
                    out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
                }
                bi += 1;
                continue;
            }

            // Detect per-dword tail masks for `GuardKey::View` inside `pure_between` AND the last merge block.
            let last_m_bi = *lbl_to_bi.get(&chain.last().unwrap().merge_lbl).unwrap();
            let last_phi_cnt = diamond_meta.last().unwrap().2;
            let (_, lmbs, lmbe) = blocks[last_m_bi];
            let mut tail_select_insts: HashSet<usize> = HashSet::new();
            let mut pure_check_ranges: Vec<usize> = Vec::new();
            for pvec in &pure_between {
                pure_check_ranges.extend(pvec.iter().copied());
            }
            #[allow(clippy::needless_range_loop)] for j in lmbs + 1 + last_phi_cnt..lmbe {
                if insts[j].op == OP_SELECT || insts[j].op == OP_COMPOSITE_EXTRACT {
                    pure_check_ranges.push(j);
                }
            }
            if let GuardKey::View { view_len, .. } = chain[0].key {
                // Collect `OpCompositeExtract(phi, lane) -> id`.
                for &j in &pure_check_ranges {
                    let i = insts[j];
                    let o = ops_of(&w, i);
                    if i.op == OP_COMPOSITE_EXTRACT && o.len() >= 4 {
                        for gl in &mut chain {
                            if o[2] == gl.phi_id {
                                gl.extracts.insert(o[3], o[1]);
                            }
                        }
                    }
                }
                // Match `OpSelect elem_ty (OpULessThanEqual const(M), view_len) extract_id zero`.
                for &j in &pure_check_ranges {
                    let i = insts[j];
                    let o = ops_of(&w, i);
                    if i.op == OP_SELECT && o.len() >= 5 && info.is_zero.contains(&o[4]) {
                        let Some(&ci) = def_inst.get(&o[2]) else {
                            continue;
                        };
                        if ci.op != OP_ULE {
                            continue;
                        }
                        let co = ops_of(&w, ci);
                        if co.len() < 4 || co[3] != view_len {
                            continue;
                        }
                        let Some(&thresh) = info.const_u32.get(&co[2]) else {
                            continue;
                        };
                        for gl in &mut chain {
                            // Folding a tail select changes the vector itself on
                            // the slow path. Require unique extracts for every use,
                            // excluding duplicate lanes and raw vector consumers.
                            if o[0] != gl.elem_ty
                                || all_uses.get(&gl.phi_id).map(Vec::len) != Some(gl.extracts.len())
                            {
                                continue;
                            }
                            if let Some((&lane, &ext_id)) =
                                gl.extracts.iter().find(|&(_, &eid)| eid == o[3])
                                && all_uses.get(&ext_id).is_some_and(|u| u.len() == 1)
                            {
                                gl.tail_masks.push((lane, thresh, o[1]));
                                tail_select_insts.insert(j);
                                break;
                            }
                        }
                    }
                }
            }

            let all_mid_insts: Vec<usize> = pure_between.iter().flatten().copied().collect();

            // Check that no `all_uses` of any `then` instruction escapes its own merge OpPhis.
            let mut safe = true;
            for &(t_lbl, m_lbl, phi_cnt) in &diamond_meta {
                let &tbi = lbl_to_bi.get(&t_lbl).unwrap();
                let (_, tbs, tbe) = blocks[tbi];
                let phi_lo = blocks[*lbl_to_bi.get(&m_lbl).unwrap()].1 + 1;
                let phi_hi = phi_lo + phi_cnt;
                #[allow(clippy::needless_range_loop)] for j in tbs + 1..tbe - 1 {
                    if let Some(d) = def_id(&w, insts[j])
                        && let Some(ul) = all_uses.get(&d)
                    {
                        for &u_j in ul {
                            if !(u_j >= tbs && u_j < tbe) && !(u_j >= phi_lo && u_j < phi_hi) {
                                safe = false;
                                break;
                            }
                        }
                    }
                    if !safe {
                        break;
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe {
                let (_, bs, be) = blocks[bi];
                for &i in &insts[bs..be] {
                    out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
                }
                bi += 1;
                continue;
            }

            // Compute `max_len` (including all tail masks!) and `max_reach`.
            let mut max_len = 0u32;
            let mut max_reach = 0u32;
            for gl in &chain {
                max_len = max_len.max(gl.len0_need);
                max_reach = max_reach.max(gl.reach_need);
                for &(_, thresh, _) in &gl.tail_masks {
                    max_len = max_len.max(thresh);
                }
            }
            // Check for a safe anchor (for branchless partial fallback): one load `a` covers
            // `len0_a <= len0_i`, `reach_a <= reach_i`, `width_i <= width_a` for all non-skipped `i`.
            let guaranteed_oob_cnt = chain
                .iter()
                .filter(|g| g.len0_need >= max_len && g.reach_need >= max_reach)
                .count();
            let anchor_idx = (0..chain.len()).find(|&a| {
                !(chain[a].len0_need >= max_len && chain[a].reach_need >= max_reach)
                    && chain.iter().all(|g| {
                        (g.len0_need >= max_len && g.reach_need >= max_reach)
                            || (chain[a].len0_need <= g.len0_need
                                && chain[a].reach_need <= g.reach_need
                                && g.width <= chain[a].width
                                && chain[a].align >= g.align
                                && chain[a].base_u64 == g.base_u64)
                    })
            });
            // Skip chains where no load is guaranteed OOB when `!all_ok` and either only 2 diamonds
            // or there is no safe anchor (duplicating all loads plus adding a branch strictly bloats).
            if guaranteed_oob_cnt == 0 && (diamond_meta.len() == 2 || anchor_idx.is_none()) {
                let (_, bs, be) = blocks[bi];
                for &i in &insts[bs..be] {
                    out_funcs.extend_from_slice(&w[i.at..i.at + i.len]);
                }
                bi += 1;
                continue;
            }

            // Mark consumed blocks (`H_0`, all `T_i`, and intermediate `M_0..M_{k-2}`).
            for &vbi in &visited_bis {
                consumed[vbi] = true;
            }
            for gl in &chain {
                consumed[*lbl_to_bi.get(&gl.then_lbl).unwrap()] = true;
            }
            consumed[last_m_bi] = true;

            changed = true;
            emit_coalesced_group(
                &w,
                &insts,
                blocks[bi],
                blocks[last_m_bi],
                last_phi_cnt,
                &chain,
                &all_mid_insts,
                &tail_select_insts,
                anchor_idx,
                max_len,
                max_reach,
                &mut info,
                &mut out_funcs,
            );

            bi += 1;
        }
        out_funcs.extend_from_slice(&w[insts[end].at..insts[end].at + insts[end].len]);
        k = end + 1;
    }

    if !changed {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + info.new_decls.len() + 256);
    out.extend_from_slice(&[w[0], w[1], w[2], info.next_id, w[4]]);
    for &i in &insts[..info.insert_at] {
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    out.extend_from_slice(&info.new_decls);
    out.extend_from_slice(&out_funcs);
    Some(to_bytes(&out))
}

#[allow(clippy::too_many_arguments)]
fn emit_coalesced_group(
    w: &[u32],
    insts: &[Inst],
    first_blk: (u32, usize, usize),
    last_merge_blk: (u32, usize, usize),
    last_phi_cnt: usize,
    chain: &[GuardedLoad],
    all_mid_insts: &[usize],
    tail_select_insts: &HashSet<usize>,
    anchor_idx: Option<usize>,
    max_len: u32,
    max_reach: u32,
    info: &mut ModInfo,
    out: &mut Vec<u32>,
) {
    let bool_ty = info.bool_ty;
    let u32_ty = info.u32_ty;
    let u64_ty = info.u64_ty;
    let key = chain[0].key;

    // Emit the header block instructions up to (not including) OpSelectionMerge.
    let (_, fbs, fbe) = first_blk;
    for &i in &insts[fbs..fbe - 2] {
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }

    let emit_guard_check = |key: GuardKey,
                            len_need: u32,
                            reach_need: u32,
                            info: &mut ModInfo,
                            out: &mut Vec<u32>|
     -> u32 {
        match key {
            GuardKey::View { view_len, reach } => {
                let c_len = info.ensure_u32_const(len_need).unwrap();
                let ok_len = info.alloc();
                enc(OP_ULE, &[bool_ty, ok_len, c_len, view_len], out);
                let c_reach = info.ensure_u32_const(reach_need).unwrap();
                let ok_reach = info.alloc();
                enc(OP_UGE, &[bool_ty, ok_reach, reach, c_reach], out);
                let both = info.alloc();
                enc(OP_LOGICAL_AND, &[bool_ty, both, ok_len, ok_reach], out);
                both
            }
            GuardKey::Direct { avail } => {
                let c_reach = info.ensure_u32_const(reach_need).unwrap();
                let ok = info.alloc();
                enc(OP_UGE, &[bool_ty, ok, avail, c_reach], out);
                ok
            }
        }
    };

    let all_ok = emit_guard_check(key, max_len, max_reach, info, out);
    let fast_lbl = info.alloc();
    let slow_lbl = info.alloc();
    let merge_lbl = chain.last().unwrap().merge_lbl;
    enc(OP_SELECTION_MERGE, &[merge_lbl, 0], out);
    enc(OP_BRANCH_CONDITIONAL, &[all_ok, fast_lbl, slow_lbl], out);

    // Emit `%fast`: ALL `k` loads directly, unconditionally, zero tail masks, zero branches!
    enc(OP_LABEL, &[fast_lbl], out);
    let mut fast_vals = Vec::with_capacity(chain.len());
    for gl in chain {
        let addr_id = if gl.uses_offset {
            let off_c = info.ensure_u64_const(u64::from(gl.byte_off)).unwrap();
            let sum = info.alloc();
            enc(OP_IADD, &[u64_ty, sum, gl.base_u64, off_c], out);
            sum
        } else {
            gl.base_u64
        };
        let ptr_id = info.alloc();
        enc(OP_CONVERT_U_TO_PTR, &[gl.ptr_ty, ptr_id, addr_id], out);
        let val_id = info.alloc();
        enc(
            OP_LOAD,
            &[gl.val_ty, val_id, ptr_id, memory_access::ALIGNED, gl.align],
            out,
        );
        fast_vals.push(val_id);
    }
    enc(OP_BRANCH, &[merge_lbl], out);

    // Emit `%slow`: exact fallback for `!all_ok`.
    // Any load with `len0_need >= max_len && reach_need >= max_reach` is GUARANTEED OOB
    // whenever `!all_ok`, so we emit its `zero_val` directly without loading or branching!
    let is_guaranteed_oob =
        |gl: &GuardedLoad| gl.len0_need >= max_len && gl.reach_need >= max_reach;
    enc(OP_LABEL, &[slow_lbl], out);
    let (slow_exit_lbl, slow_vals) = if let Some(a_idx) = anchor_idx {
        let anchor = &chain[a_idx];
        let anchor_ok = emit_guard_check(key, anchor.len0_need, anchor.reach_need, info, out);
        let partial_lbl = info.alloc();
        let slow_merge_lbl = info.alloc();
        enc(OP_SELECTION_MERGE, &[slow_merge_lbl, 0], out);
        enc(OP_BRANCH_CONDITIONAL, &[anchor_ok, partial_lbl, slow_merge_lbl], out);

        enc(OP_LABEL, &[partial_lbl], out);
        // Compute anchor's valid `u64` address.
        let anchor_addr = if anchor.uses_offset {
            let off_c = info.ensure_u64_const(u64::from(anchor.byte_off)).unwrap();
            let sum = info.alloc();
            enc(OP_IADD, &[u64_ty, sum, anchor.base_u64, off_c], out);
            sum
        } else {
            anchor.base_u64
        };
        let mut partial_vals = Vec::with_capacity(chain.len());
        let mut ok_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let zero_u32 = info.ensure_u32_const(0).unwrap();
        for (idx, gl) in chain.iter().enumerate() {
            if is_guaranteed_oob(gl) {
                partial_vals.push(gl.zero_val);
                continue;
            }
            let is_covered =
                idx == a_idx || (gl.len0_need <= anchor.len0_need && gl.reach_need <= anchor.reach_need);
            let raw_addr = if gl.uses_offset {
                let off_c = info.ensure_u64_const(u64::from(gl.byte_off)).unwrap();
                let sum = info.alloc();
                enc(OP_IADD, &[u64_ty, sum, gl.base_u64, off_c], out);
                sum
            } else {
                gl.base_u64
            };
            let (ok_i, safe_addr) = if is_covered {
                (None, raw_addr)
            } else {
                let ok_i = *ok_cache
                    .entry((gl.len0_need, gl.reach_need))
                    .or_insert_with(|| emit_guard_check(key, gl.len0_need, gl.reach_need, info, out));
                let sel = info.alloc();
                enc(OP_SELECT, &[u64_ty, sel, ok_i, raw_addr, anchor_addr], out);
                (Some(ok_i), sel)
            };
            let ptr_id = info.alloc();
            enc(OP_CONVERT_U_TO_PTR, &[gl.ptr_ty, ptr_id, safe_addr], out);
            let raw_val = info.alloc();
            enc(
                OP_LOAD,
                &[gl.val_ty, raw_val, ptr_id, memory_access::ALIGNED, gl.align],
                out,
            );
            // Apply whole-load mask and per-lane tail masks cleanly in scalar (SPIR-V 1.3 valid!).
            let final_val = if gl.lanes == 1 {
                match ok_i {
                    None => raw_val,
                    Some(ok) => {
                        let sel = info.alloc();
                        enc(OP_SELECT, &[gl.val_ty, sel, ok, raw_val, gl.zero_val], out);
                        sel
                    }
                }
            } else if ok_i.is_none() && gl.tail_masks.is_empty() {
                raw_val
            } else if let Some(ok) = ok_i
                && gl.tail_masks.is_empty()
            {
                let bvec_ty = info.ensure_bool_vec_ty(gl.lanes);
                let vok = info.alloc();
                let mut bops = Vec::with_capacity(2 + gl.lanes as usize);
                bops.push(bvec_ty);
                bops.push(vok);
                for _ in 0..gl.lanes {
                    bops.push(ok);
                }
                enc(OP_COMPOSITE_CONSTRUCT, &bops, out);
                let sel = info.alloc();
                enc(OP_SELECT, &[gl.val_ty, sel, vok, raw_val, gl.zero_val], out);
                sel
            } else {
                let zero_elem = info.ensure_zero(gl.elem_ty);
                let mut comps = Vec::with_capacity(gl.lanes as usize);
                for lane in 0..gl.lanes {
                    let ext = info.alloc();
                    enc(OP_COMPOSITE_EXTRACT, &[gl.elem_ty, ext, raw_val, lane], out);
                    let mut cond = ok_i;
                    if let GuardKey::View { view_len, .. } = key
                        && let Some(&(_, thresh, _)) =
                            gl.tail_masks.iter().find(|&&(l, _, _)| l == lane)
                    {
                        let tc = info.ensure_u32_const(thresh).unwrap();
                        let t_ok = info.alloc();
                        enc(OP_ULE, &[bool_ty, t_ok, tc, view_len], out);
                        cond = Some(match cond {
                            None => t_ok,
                            Some(prev) => {
                                let both = info.alloc();
                                enc(OP_LOGICAL_AND, &[bool_ty, both, prev, t_ok], out);
                                both
                            }
                        });
                    }
                    let lane_val = match cond {
                        None => ext,
                        Some(c) => {
                            let s = info.alloc();
                            enc(OP_SELECT, &[gl.elem_ty, s, c, ext, zero_elem], out);
                            s
                        }
                    };
                    comps.push(lane_val);
                }
                let cons = info.alloc();
                let mut ops = vec![gl.val_ty, cons];
                ops.extend(comps);
                enc(OP_COMPOSITE_CONSTRUCT, &ops, out);
                cons
            };
            partial_vals.push(final_val);
        }
        let _ = zero_u32;
        let _ = u32_ty;
        enc(OP_BRANCH, &[slow_merge_lbl], out);

        enc(OP_LABEL, &[slow_merge_lbl], out);
        let mut s_phis = Vec::with_capacity(chain.len());
        for (gl, &pval) in chain.iter().zip(&partial_vals) {
            if is_guaranteed_oob(gl) {
                s_phis.push(gl.zero_val);
                continue;
            }
            let sphi = info.alloc();
            enc(
                OP_PHI,
                &[gl.val_ty, sphi, pval, partial_lbl, gl.zero_val, slow_lbl],
                out,
            );
            s_phis.push(sphi);
        }
        enc(OP_BRANCH, &[merge_lbl], out);
        (slow_merge_lbl, s_phis)
    } else {
        // Mixed-width exact fallback: group non-skipped loads with identical `(len0_need, reach_need)`
        // into one guarded diamond inside `%slow` (so multi-load diamonds keep a single check).
        let mut cur_lbl = slow_lbl;
        let mut s_vals = vec![0u32; chain.len()];
        let mut groups: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        let mut group_idx: HashMap<(u32, u32), usize> = HashMap::new();
        for (idx, gl) in chain.iter().enumerate() {
            if is_guaranteed_oob(gl) {
                s_vals[idx] = gl.zero_val;
                continue;
            }
            let gk = (gl.len0_need, gl.reach_need);
            if let Some(&gi) = group_idx.get(&gk) {
                groups[gi].2.push(idx);
            } else {
                group_idx.insert(gk, groups.len());
                groups.push((gl.len0_need, gl.reach_need, vec![idx]));
            }
        }
        for (len_need, reach_need, idxs) in groups {
            let ok_i = emit_guard_check(key, len_need, reach_need, info, out);
            let t_lbl = info.alloc();
            let m_lbl = info.alloc();
            enc(OP_SELECTION_MERGE, &[m_lbl, 0], out);
            enc(OP_BRANCH_CONDITIONAL, &[ok_i, t_lbl, m_lbl], out);
            enc(OP_LABEL, &[t_lbl], out);
            let mut loaded_vals = Vec::with_capacity(idxs.len());
            for &idx in &idxs {
                let gl = &chain[idx];
                let addr_id = if gl.uses_offset {
                    let off_c = info.ensure_u64_const(u64::from(gl.byte_off)).unwrap();
                    let sum = info.alloc();
                    enc(OP_IADD, &[u64_ty, sum, gl.base_u64, off_c], out);
                    sum
                } else {
                    gl.base_u64
                };
                let ptr_id = info.alloc();
                enc(OP_CONVERT_U_TO_PTR, &[gl.ptr_ty, ptr_id, addr_id], out);
                let raw_val = info.alloc();
                enc(
                    OP_LOAD,
                    &[gl.val_ty, raw_val, ptr_id, memory_access::ALIGNED, gl.align],
                    out,
                );
                let masked_val = if gl.tail_masks.is_empty() {
                    raw_val
                } else {
                    let zero_elem = info.ensure_zero(gl.elem_ty);
                    let mut comps = Vec::with_capacity(gl.lanes as usize);
                    for lane in 0..gl.lanes {
                        let ext = info.alloc();
                        enc(OP_COMPOSITE_EXTRACT, &[gl.elem_ty, ext, raw_val, lane], out);
                        let lv = if let GuardKey::View { view_len, .. } = key
                            && let Some(&(_, thresh, _)) =
                                gl.tail_masks.iter().find(|&&(l, _, _)| l == lane)
                        {
                            let tc = info.ensure_u32_const(thresh).unwrap();
                            let t_ok = info.alloc();
                            enc(OP_ULE, &[bool_ty, t_ok, tc, view_len], out);
                            let s = info.alloc();
                            enc(OP_SELECT, &[gl.elem_ty, s, t_ok, ext, zero_elem], out);
                            s
                        } else {
                            ext
                        };
                        comps.push(lv);
                    }
                    let cons = info.alloc();
                    let mut ops = vec![gl.val_ty, cons];
                    ops.extend(comps);
                    enc(OP_COMPOSITE_CONSTRUCT, &ops, out);
                    cons
                };
                loaded_vals.push(masked_val);
            }
            enc(OP_BRANCH, &[m_lbl], out);
            enc(OP_LABEL, &[m_lbl], out);
            for (&idx, mval) in idxs.iter().zip(loaded_vals) {
                let gl = &chain[idx];
                let sphi = info.alloc();
                enc(
                    OP_PHI,
                    &[gl.val_ty, sphi, mval, t_lbl, gl.zero_val, cur_lbl],
                    out,
                );
                s_vals[idx] = sphi;
            }
            cur_lbl = m_lbl;
        }
        enc(OP_BRANCH, &[merge_lbl], out);
        (cur_lbl, s_vals)
    };

    // Emit `%merge`: keeps the last diamond's exact merge label `merge_lbl` and exact `phi_id`s!
    enc(OP_LABEL, &[merge_lbl], out);
    for ((gl, &fval), &sval) in chain.iter().zip(&fast_vals).zip(&slow_vals) {
        enc(
            OP_PHI,
            &[gl.val_ty, gl.phi_id, fval, fast_lbl, sval, slow_exit_lbl],
            out,
        );
    }
    // Note: any tail-mask `OpSelect(ULE(M, view_len), extract, 0)` is now replaced by a copy
    // of `extract` (both fast and slow paths already hold the exact masked value in `phi_id`!).
    let mut mask_repl: HashMap<u32, u32> = HashMap::new();
    for gl in chain {
        for &(lane, _, sel_res) in &gl.tail_masks {
            if let Some(&ext_id) = gl.extracts.get(&lane) {
                mask_repl.insert(sel_res, ext_id);
            }
        }
    }
    for &j in all_mid_insts {
        if tail_select_insts.contains(&j) {
            let o = ops_of(w, insts[j]);
            if let Some(&ext_id) = mask_repl.get(&o[1]) {
                enc(OP_COPY_OBJECT, &[o[0], o[1], ext_id], out);
            }
            continue;
        }
        out.extend_from_slice(&w[insts[j].at..insts[j].at + insts[j].len]);
    }
    // Emit the tail of `last_merge_blk` (after its `last_phi_cnt` OpPhis).
    let (_, lmbs, lmbe) = last_merge_blk;
    for j in lmbs + 1 + last_phi_cnt..lmbe {
        if tail_select_insts.contains(&j) {
            let o = ops_of(w, insts[j]);
            if let Some(&ext_id) = mask_repl.get(&o[1]) {
                enc(OP_COPY_OBJECT, &[o[0], o[1], ext_id], out);
            }
            continue;
        }
        out.extend_from_slice(&w[insts[j].at..insts[j].at + insts[j].len]);
    }
}
