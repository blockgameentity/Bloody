//! Address canonicalization and path-local PSB write-between helpers for
//! [`super::mem`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    Block, Cfg, ModIr, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_FUNCTION_CALL, OP_STORE,
    SC_FUNCTION, SC_PRIVATE, SC_WORKGROUP, SCOPE_WORKGROUP, inst_op, is_atomic_op,
};

pub(super) fn canon_addr(m: &ModIr, addr_add: &HashMap<u32, (u32, u32)>, mut id: u32) -> (u32, u64) {
    let mut off = 0u64;
    for _ in 0..8 {
        let Some(&(a, b)) = addr_add.get(&id) else {
            break;
        };
        if let Some(&(_, c)) = m.const_int.get(&b) {
            off = off.wrapping_add(c);
            id = a;
        } else if let Some(&(_, c)) = m.const_int.get(&a) {
            off = off.wrapping_add(c);
            id = b;
        } else {
            break;
        }
    }
    (id, off)
}

pub(super) fn is_blk_psb_write(
    m: &ModIr,
    b: &Block,
    ac_map: &HashMap<u32, (u32, Vec<u32>)>,
) -> bool {
    for iw in &b.insts {
        let op = inst_op(iw);
        if op == OP_STORE && iw.len() >= 2 {
            let sc = m
                .type_of
                .get(&iw[1])
                .and_then(|t| m.ptr_sc.get(t))
                .copied()
                .or_else(|| m.var_sc.get(&iw[1]).copied());
            if !matches!(sc, Some(SC_FUNCTION | SC_PRIVATE | SC_WORKGROUP)) {
                return true;
            }
        } else if matches!(op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED) {
            return true;
        } else if is_atomic_op(op) {
            let ptr = iw.get(3).copied().unwrap_or(0);
            let is_wg_ptr = m.var_sc.get(&ptr) == Some(&SC_WORKGROUP)
                || ac_map
                    .get(&ptr)
                    .is_some_and(|(base, _)| m.var_sc.get(base) == Some(&SC_WORKGROUP));
            let scope_wg = iw.get(4).is_some_and(|s| {
                m.const_int
                    .get(s)
                    .is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64)
            });
            if !(is_wg_ptr && scope_wg) {
                return true;
            }
        } else if op == OP_FUNCTION_CALL && iw.len() >= 4 && !m.readonly_fns.contains(&iw[3]) {
            return true;
        }
    }
    false
}

/// Returns `true` if any reachable block strictly between `stop_idom` and
/// `target` (along any backward path from `preds[target]` stopping at
/// `stop_idom`) may write PSB memory.
pub(super) fn has_psb_write_between(
    cfg: &Cfg,
    blk_writes: &[bool],
    stop_idom: usize,
    target: usize,
) -> bool {
    let mut work: Vec<usize> = cfg.preds[target].clone();
    let mut seen: HashSet<usize> = HashSet::default();
    while let Some(u) = work.pop() {
        if u == stop_idom || !seen.insert(u) {
            continue;
        }
        if !cfg.reachable[u] || blk_writes[u] {
            return true;
        }
        for &p in &cfg.preds[u] {
            if p != stop_idom && !seen.contains(&p) {
                work.push(p);
            }
        }
    }
    false
}
