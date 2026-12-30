//! Sub-CFG extraction and alpha-equivalence matching helpers for
//! [`super::branch`] (`probes_slim_branch.rs`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
};
use super::super::ir::{
    FnCfg, OP_CONTROL_BARRIER, OP_FUNCTION_CALL, OP_IMAGE_WRITE, OP_LOAD,
    OP_MEMORY_BARRIER, OP_PHI, OP_RETURN_VALUE, OP_STORE,
};

const OP_RETURN: u32 = Op::Return as u32;

/// Maximum blocks in a single matched sub-CFG diamond.
pub(super) const MAX_SUB_BLOCKS: usize = 32;
/// Maximum differing same-type leaf operands allowed when sinking a common tail.
pub(super) const MAX_TAIL_PARAMS: usize = 4;

/// Returns true if `inst` may write memory, synchronize, or call an arbitrary function.
pub(super) fn is_side_effect_inst(inst: &[u32]) -> bool {
    let op = inst[0] & 0xFFFF;
    op == OP_STORE
        || op == OP_IMAGE_WRITE
        || op == OP_CONTROL_BARRIER
        || op == OP_MEMORY_BARRIER
        || op == OP_FUNCTION_CALL
        || matches!(op, 227..=242 | 6035..=6037)
}

/// Returns true if `inst` produces a result ID at word 2 (standard SPIR-V layout).
pub(super) fn has_result_at_2(inst: &[u32]) -> bool {
    if inst.len() < 3 {
        return false;
    }
    let op = inst[0] & 0xFFFF;
    !matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SELECTION_MERGE
            | OP_LOOP_MERGE
            | OP_SWITCH
            | OP_STORE
            | OP_IMAGE_WRITE
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_RETURN
            | OP_RETURN_VALUE
    ) && op != 228 // OpAtomicStore
}

/// Collects a self-contained single-entry, single-exit sub-CFG starting at `entry`
/// and stopping before `exit` (exclusive). Returns `None` if `exit` is unreachable,
/// any block jumps outside `sub ∪ {exit}`, any block outside `sub` jumps into
/// `sub` (other than `entry`), or `sub.len() > MAX_SUB_BLOCKS`.
pub(super) fn collect_sese(cfg: &FnCfg, entry: usize, exit: usize) -> Option<Vec<usize>> {
    if entry == exit {
        return None;
    }
    let mut seen: HashSet<usize> = HashSet::default();
    let mut order = Vec::new();
    let mut stack = vec![entry];
    while let Some(u) = stack.pop() {
        if u == exit || !seen.insert(u) {
            continue;
        }
        order.push(u);
        if order.len() > MAX_SUB_BLOCKS {
            return None;
        }
        let term = cfg.blocks[u].insts.last()?;
        let top = term[0] & 0xFFFF;
        if top == OP_RETURN || top == OP_RETURN_VALUE || top == Op::Unreachable as u32 {
            return None;
        }
        for &s in &cfg.blocks[u].succs {
            if s != exit && !seen.contains(&s) {
                stack.push(s);
            }
        }
    }
    if order.is_empty() {
        return None;
    }
    // Check no external block jumps into `seen \ {entry}`.
    for (i, blk) in cfg.blocks.iter().enumerate() {
        if seen.contains(&i) {
            continue;
        }
        for &s in &blk.succs {
            if s != entry && seen.contains(&s) {
                return None;
            }
        }
    }
    // Check every block inside `seen` only exits to `seen ∪ {exit}`.
    for &u in &order {
        if cfg.blocks[u].succs.iter().any(|s| *s != exit && !seen.contains(s)) {
            return None;
        }
    }
    // Return in strict RPO order so every dominator precedes its dominated blocks.
    let mut rpo_order: Vec<usize> =
        cfg.rpo.iter().copied().filter(|u| seen.contains(u)).collect();
    if rpo_order.len() != order.len() {
        rpo_order = order;
        rpo_order.sort_unstable();
    }
    if rpo_order[0] != entry {
        return None;
    }
    Some(rpo_order)
}

/// Returns the `type_id` of every instruction result and function parameter in `cfg`.
pub(super) fn collect_val_types(cfg: &FnCfg) -> HashMap<u32, u32> {
    let mut tys = HashMap::default();
    for h in &cfg.header {
        if (h[0] & 0xFFFF) == Op::FunctionParameter as u32 && h.len() >= 3 {
            tys.insert(h[2], h[1]);
        }
    }
    for v in &cfg.vars {
        if v.len() >= 3 {
            tys.insert(v[2], v[1]);
        }
    }
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if has_result_at_2(inst) {
                tys.insert(inst[2], inst[1]);
            }
        }
    }
    tys
}

/// Returns the single exit predecessor block of `exit` inside `sub`, or `None`.
pub(super) fn unique_exit_in(cfg: &FnCfg, sub: &[usize], exit: usize) -> Option<usize> {
    let sub_set: HashSet<usize> = sub.iter().copied().collect();
    let mut found = None;
    for &p in &cfg.blocks[exit].preds {
        if sub_set.contains(&p) {
            if found.is_some() && found != Some(p) {
                return None;
            }
            found = Some(p);
        }
    }
    found
}

/// Compares two instructions for alpha-equivalence, mapping `e_def -> t_def` and
/// optionally collecting up to `MAX_TAIL_PARAMS` differing leaf operand pairs `(t_id, e_id)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn match_inst_alpha(
    ti: &[u32],
    ei: &[u32],
    id_map: &mut HashMap<u32, u32>,
    lbl_map: &HashMap<u32, u32>,
    val_tys: &HashMap<u32, u32>,
    no_contract: &HashSet<u32>,
    diff_params: Option<&mut Vec<(u32, u32, u32)>>,
) -> bool {
    if ti.len() != ei.len() || ti.is_empty() || ti[0] != ei[0] {
        return false;
    }
    let op = ti[0] & 0xFFFF;
    let mut diff_params = diff_params;
    // Literal-bearing opcodes handled explicitly so literals are compared verbatim.
    match op {
        OP_BRANCH => {
            return ti.len() == 2 && lbl_map.get(&ei[1]).copied() == Some(ti[1]);
        }
        OP_SELECTION_MERGE => {
            return ti.len() == 3
                && lbl_map.get(&ei[1]).copied() == Some(ti[1])
                && ti[2] == ei[2];
        }
        OP_BRANCH_CONDITIONAL => {
            if ti.len() != 4 {
                return false;
            }
            if !match_val(ti[1], ei[1], id_map, val_tys, &mut diff_params) {
                return false;
            }
            return lbl_map.get(&ei[2]).copied() == Some(ti[2])
                && lbl_map.get(&ei[3]).copied() == Some(ti[3]);
        }
        OP_PHI => {
            if ti.len() < 5 || ti[1] != ei[1] || (ti.len() - 3) % 2 != 0 {
                return false;
            }
            let (mut k, len) = (3, ti.len());
            let t_pairs: Vec<(u32, u32)> =
                (k..len).step_by(2).map(|i| (ti[i + 1], ti[i])).collect();
            let mut e_map: HashMap<u32, u32> = HashMap::default();
            while k + 1 < len {
                e_map.insert(ei[k + 1], ei[k]);
                k += 2;
            }
            for (tl, tv) in t_pairs {
                let Some((&el, &ev)) = e_map.iter().find(|&(&el, _)| lbl_map.get(&el) == Some(&tl))
                else {
                    return false;
                };
                let _ = el;
                if !match_val(tv, ev, id_map, val_tys, &mut diff_params) {
                    return false;
                }
            }
            if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        OP_STORE => {
            if ti.len() < 3 || ti[3..] != ei[3..] {
                return false;
            }
            return match_val(ti[1], ei[1], id_map, val_tys, &mut diff_params)
                && match_val(ti[2], ei[2], id_map, val_tys, &mut diff_params);
        }
        OP_LOAD => {
            if ti.len() < 4 || ti[1] != ei[1] || ti[4..] != ei[4..] {
                return false;
            }
            if !match_val(ti[3], ei[3], id_map, val_tys, &mut diff_params) {
                return false;
            }
            if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        OP_FUNCTION_CALL => {
            if ti.len() < 4 || ti[1] != ei[1] || ti[3] != ei[3] {
                return false;
            }
            for (&tv, &ev) in ti[4..].iter().zip(&ei[4..]) {
                if !match_val(tv, ev, id_map, val_tys, &mut diff_params) {
                    return false;
                }
            }
            if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        x if x == Op::ExtInst as u32 => {
            if ti.len() < 5 || ti[1] != ei[1] || ti[3] != ei[3] || ti[4] != ei[4] {
                return false;
            }
            for (&tv, &ev) in ti[5..].iter().zip(&ei[5..]) {
                if !match_val(tv, ev, id_map, val_tys, &mut diff_params) {
                    return false;
                }
            }
            if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        x if x == Op::CompositeExtract as u32 => {
            if ti.len() < 5 || ti[1] != ei[1] || ti[4..] != ei[4..] {
                return false;
            }
            if !match_val(ti[3], ei[3], id_map, val_tys, &mut diff_params) {
                return false;
            }
            if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        x if x == Op::CompositeInsert as u32 || x == Op::VectorShuffle as u32 => {
            if ti.len() < 5 || ti[1] != ei[1] || ti[5..] != ei[5..] {
                return false;
            }
            if !match_val(ti[3], ei[3], id_map, val_tys, &mut diff_params)
                || !match_val(ti[4], ei[4], id_map, val_tys, &mut diff_params)
            {
                return false;
            }
            id_map.insert(ei[2], ti[2]);
            return true;
        }
        OP_LOOP_MERGE | OP_SWITCH | OP_IMAGE_WRITE | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER
        | OP_RETURN | OP_RETURN_VALUE => return false,
        227..=242 | 6035..=6037 => return false,
        _ => {}
    }
    if !has_result_at_2(ti) || ti[1] != ei[1] {
        return false;
    }
    for (&tv, &ev) in ti[3..].iter().zip(&ei[3..]) {
        if !match_val(tv, ev, id_map, val_tys, &mut diff_params) {
            return false;
        }
    }
    if no_contract.contains(&ei[2]) && !no_contract.contains(&ti[2]) {
        return false;
    }
    id_map.insert(ei[2], ti[2]);
    true
}

fn match_val(
    tv: u32,
    ev: u32,
    id_map: &HashMap<u32, u32>,
    val_tys: &HashMap<u32, u32>,
    diff_params: &mut Option<&mut Vec<(u32, u32, u32)>>,
) -> bool {
    if let Some(&mapped) = id_map.get(&ev) {
        return mapped == tv;
    }
    if tv == ev {
        return true;
    }
    if let Some(params) = diff_params.as_deref_mut() {
        if let Some(&(_, e_prev, _)) = params.iter().find(|&&(t, _, _)| t == tv) {
            return e_prev == ev;
        }
        if params.iter().any(|&(_, e, _)| e == ev) {
            return false;
        }
        if params.len() < MAX_TAIL_PARAMS
            && let (Some(&tt), Some(&et)) = (val_tys.get(&tv), val_tys.get(&ev))
            && tt == et
            && !id_map.values().any(|&v| v == tv)
        {
            params.push((tv, ev, tt));
            return true;
        }
    }
    false
}

/// Matches two SESE sub-CFGs `(t_sub, e_sub)` block-by-block for alpha-equivalence.
#[allow(clippy::too_many_arguments)]
pub(super) fn match_sub_cfg(
    cfg: &FnCfg,
    t_sub: &[usize],
    t_exit: usize,
    e_sub: &[usize],
    e_exit: usize,
    allow_side_effects: bool,
    val_tys: &HashMap<u32, u32>,
    no_contract: &HashSet<u32>,
    id_map: &mut HashMap<u32, u32>,
    diff_params: Option<&mut Vec<(u32, u32, u32)>>,
) -> bool {
    if t_sub.len() != e_sub.len() || t_sub.is_empty() {
        return false;
    }
    let mut lbl_map: HashMap<u32, u32> = HashMap::default();
    for (&tb, &eb) in t_sub.iter().zip(e_sub.iter()) {
        lbl_map.insert(cfg.blocks[eb].label, cfg.blocks[tb].label);
    }
    lbl_map.insert(cfg.blocks[e_exit].label, cfg.blocks[t_exit].label);

    let mut diff_params = diff_params;
    for (&tb, &eb) in t_sub.iter().zip(e_sub.iter()) {
        let ti_list = &cfg.blocks[tb].insts;
        let ei_list = &cfg.blocks[eb].insts;
        if ti_list.len() != ei_list.len() {
            return false;
        }
        for (ti, ei) in ti_list.iter().zip(ei_list.iter()) {
            if !allow_side_effects && is_side_effect_inst(ti) {
                return false;
            }
            if !match_inst_alpha(
                ti,
                ei,
                id_map,
                &lbl_map,
                val_tys,
                no_contract,
                diff_params.as_deref_mut(),
            ) {
                return false;
            }
        }
    }
    true
}
