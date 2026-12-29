//! Single-entry, single-exit structured region analysis for
//! [`super::fuse`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::super::compute_opt::visit_value_uses;
use super::super::ir::{
    Cfg, FnBlock, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CALL, OP_CONTROL_BARRIER, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_DEMOTE_TO_HELPER, OP_IMAGE_WRITE, OP_KILL, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_PHI, OP_RETURN, OP_RETURN_VALUE, OP_SELECTION_MERGE, OP_STORE,
    OP_TERMINATE_INVOCATION, OP_UNREACHABLE, OP_VARIABLE, is_atomic_op,
    is_derivative_or_implicit_op, is_subgroup_op,
};

pub(super) struct CleanRegion {
    pub(super) entry_bi: usize,
    pub(super) entry_lbl: u32,
    pub(super) exit_bi: usize,
    pub(super) exit_lbl: u32,
    pub(super) blocks: Vec<usize>,
    pub(super) block_set: HashSet<usize>,
}

pub(super) enum ArmKind {
    Empty,
    Region(CleanRegion),
}

impl ArmKind {
    pub(super) fn entry_lbl(&self, merge_lbl: u32) -> u32 {
        match self {
            ArmKind::Empty => merge_lbl,
            ArmKind::Region(r) => r.entry_lbl,
        }
    }

    pub(super) fn incoming_lbl(&self, parent_lbl: u32) -> u32 {
        match self {
            ArmKind::Empty => parent_lbl,
            ArmKind::Region(r) => r.exit_lbl,
        }
    }

    pub(super) fn blocks(&self) -> &[usize] {
        match self {
            ArmKind::Empty => &[],
            ArmKind::Region(r) => &r.blocks,
        }
    }

    pub(super) fn overlaps(&self, other: &ArmKind) -> bool {
        match (self, other) {
            (ArmKind::Region(a), ArmKind::Region(b)) => {
                a.blocks.iter().any(|x| b.block_set.contains(x))
            }
            _ => false,
        }
    }
}

fn inst_forbidden_in_arm(ins: &[u32], outer_merge_lbl: u32) -> bool {
    let op = ins[0] & 0xffff;
    if op == OP_SELECTION_MERGE {
        return ins.len() < 2 || ins[1] == outer_merge_lbl;
    }
    matches!(
        op,
        OP_LOOP_MERGE
            | OP_VARIABLE
            | OP_CALL
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_IMAGE_WRITE
            | OP_KILL
            | OP_DEMOTE_TO_HELPER
            | OP_TERMINATE_INVOCATION
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
    ) || is_atomic_op(op)
        || is_subgroup_op(op)
}

pub(super) fn classify_arm(
    blocks: &[FnBlock],
    cfg: &Cfg,
    parent_bi: usize,
    arm_lbl: u32,
    merge_lbl: u32,
    forbidden: &[usize],
) -> Option<ArmKind> {
    if arm_lbl == merge_lbl {
        return Some(ArmKind::Empty);
    }
    let &entry_bi = cfg.idx.get(&arm_lbl)?;
    let &merge_bi = cfg.idx.get(&merge_lbl)?;
    if forbidden.contains(&entry_bi) {
        return None;
    }
    if cfg.preds[entry_bi].len() != 1 || cfg.preds[entry_bi][0] != parent_bi {
        return None;
    }

    // Iterative DFS collecting the acyclic single-entry region up to `merge_bi`.
    let mut color: HashMap<usize, u8> = HashMap::default(); // 1 = visiting, 2 = done
    let mut region_blocks: Vec<usize> = Vec::new();
    let mut exits: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(entry_bi, 0)];
    color.insert(entry_bi, 1);

    while let Some((u, si)) = stack.last_mut() {
        let u = *u;
        if *si == 0 {
            if forbidden.contains(&u) || blocks[u].insts.is_empty() {
                return None;
            }
            let last = blocks[u].insts.last().unwrap();
            let lop = last[0] & 0xffff;
            if !matches!(lop, OP_BRANCH | OP_BRANCH_CONDITIONAL) {
                return None;
            }
            for ins in &blocks[u].insts[..blocks[u].insts.len() - 1] {
                if inst_forbidden_in_arm(ins, merge_lbl) {
                    return None;
                }
            }
            if u == entry_bi && blocks[u].insts.iter().any(|i| (i[0] & 0xffff) == OP_PHI) {
                return None;
            }
            region_blocks.push(u);
        }

        if *si < cfg.succs[u].len() {
            let v = cfg.succs[u][*si];
            *si += 1;
            if v == merge_bi {
                let last = blocks[u].insts.last().unwrap();
                if (last[0] & 0xffff) != OP_BRANCH || last.len() != 2 || last[1] != merge_lbl {
                    return None;
                }
                if !exits.contains(&u) {
                    exits.push(u);
                }
                continue;
            }
            if color.get(&v).copied() == Some(1) {
                return None; // Cycle / backedge inside region.
            }
            if let std::collections::hash_map::Entry::Vacant(e) = color.entry(v) {
                e.insert(1);
                stack.push((v, 0));
            }
        } else {
            color.insert(u, 2);
            stack.pop();
        }
    }

    if exits.len() != 1 {
        return None;
    }
    let exit_bi = exits[0];
    let block_set: HashSet<usize> = region_blocks.iter().copied().collect();
    for &u in &region_blocks {
        if u == entry_bi {
            continue;
        }
        if cfg.preds[u].is_empty() || cfg.preds[u].iter().any(|p| !block_set.contains(p)) {
            return None; // External entry into nested block.
        }
    }
    Some(ArmKind::Region(CleanRegion {
        entry_bi,
        entry_lbl: blocks[entry_bi].label,
        exit_bi,
        exit_lbl: blocks[exit_bi].label,
        blocks: region_blocks,
        block_set,
    }))
}

pub(super) fn inst_is_hoist_safe(
    ins: &[u32],
    local_vars: &HashSet<u32>,
    var_sc: &HashMap<u32, u32>,
) -> bool {
    let op = ins[0] & 0xffff;
    if matches!(
        op,
        OP_CALL
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_IMAGE_WRITE
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_KILL
            | OP_DEMOTE_TO_HELPER
            | OP_TERMINATE_INVOCATION
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_VARIABLE
            | OP_PHI
    ) || is_atomic_op(op)
        || is_subgroup_op(op)
        || is_derivative_or_implicit_op(op)
    {
        return false;
    }
    if op == OP_LOAD && ins.len() >= 4 {
        let ptr = ins[3];
        if local_vars.contains(&ptr) {
            return false;
        }
        if ins.get(4).is_some_and(|&f| (f & 1) != 0) {
            return false;
        }
        let sc = var_sc.get(&ptr).copied();
        if !matches!(
            sc,
            Some(x)
                if x == StorageClass::UniformConstant as u32
                    || x == StorageClass::PhysicalStorageBuffer as u32
                    || x == StorageClass::StorageBuffer as u32
        ) {
            return false;
        }
    }
    true
}

pub(super) fn arm_has_non_local_write(
    blocks: &[FnBlock],
    arm: &ArmKind,
    local_vars: &HashSet<u32>,
) -> bool {
    arm.blocks().iter().any(|&bi| {
        blocks[bi].insts.iter().any(|ins| {
            let op = ins[0] & 0xffff;
            (op == OP_STORE && ins.len() >= 3 && !local_vars.contains(&ins[1]))
                || matches!(op, OP_IMAGE_WRITE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
                || is_atomic_op(op)
        })
    })
}

pub(super) fn arm_has_local_store(
    blocks: &[FnBlock],
    arm: &ArmKind,
    local_vars: &HashSet<u32>,
) -> bool {
    arm.blocks().iter().any(|&bi| {
        blocks[bi].insts.iter().any(|ins| {
            let op = ins[0] & 0xffff;
            op == OP_STORE && ins.len() >= 3 && local_vars.contains(&ins[1])
        })
    })
}

pub(super) fn used_ids(ins: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let op = ins[0] & 0xffff;
    visit_value_uses(op as u16, &ins[1..], |id| {
        out.push(id);
    });
    out
}
