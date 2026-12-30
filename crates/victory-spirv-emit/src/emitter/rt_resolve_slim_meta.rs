//! Shared module metadata, `NonWritable`/`NonUniform` analysis, loop-depth,
//! and dominator-tree LCA helpers for `rt_resolve_slim` sub-passes.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_DECORATE, OP_LOOP_MERGE,
};
use super::ir::{
    FnIr, ModIr, OP_ACCESS_CHAIN, OP_STORE, OP_VARIABLE, build_cfg, compute_idom,
    inst_def, inst_op, term_succs, visit_inst_values,
};

pub(super) const OP_MEMBER_DECORATE: u32 = 72;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;
pub(super) const DEC_NON_UNIFORM: u32 = Decoration::NonUniform as u32;
pub(super) const OP_ATOMIC_MIN: u32 = Op::AtomicLoad as u32;
pub(super) const OP_ATOMIC_MAX: u32 = Op::AtomicUMax as u32;

/// Immutable decoration & alias summary parsed from a module preamble.
pub(super) struct MemMeta {
    pub(super) non_writable_vars: HashSet<u32>,
    pub(super) non_writable_members: HashSet<(u32, u32)>,
    pub(super) non_uniform_ids: HashSet<u32>,
    pub(super) written_vars: HashSet<u32>,
    pub(super) written_members: HashSet<(u32, u32)>,
    pub(super) uc_vars: HashSet<u32>,
    pub(super) sb_vars: HashSet<u32>,
}

impl MemMeta {
    pub(super) fn from_mod(m: &ModIr) -> Self {
        let mut non_writable_vars = HashSet::default();
        let mut non_writable_members = HashSet::default();
        let mut non_uniform_ids = HashSet::default();
        let mut uc_vars = HashSet::default();
        let mut sb_vars = HashSet::default();

        for inst in &m.preamble {
            match inst_op(inst) {
                OP_DECORATE if inst.len() >= 3 => {
                    if inst[2] == DEC_NON_WRITABLE {
                        non_writable_vars.insert(inst[1]);
                    } else if inst[2] == DEC_NON_UNIFORM {
                        non_uniform_ids.insert(inst[1]);
                    }
                }
                OP_MEMBER_DECORATE if inst.len() >= 4 && inst[3] == DEC_NON_WRITABLE => {
                    non_writable_members.insert((inst[1], inst[2]));
                }
                OP_VARIABLE if inst.len() >= 4 => {
                    let sc = inst[3];
                    if sc == StorageClass::UniformConstant as u32 {
                        uc_vars.insert(inst[2]);
                    } else if sc == StorageClass::StorageBuffer as u32 {
                        sb_vars.insert(inst[2]);
                    }
                }
                _ => {}
            }
        }

        // Conservative write/escape check across all functions for SB/UC variables.
        // Tracks `(root_var, Option<member_idx>)` so writing member 1 does NOT taint
        // a `NonWritable` member 0 of the same struct.
        let mut ptr_root: HashMap<u32, (u32, Option<u32>)> = HashMap::default();
        for &v in &uc_vars {
            ptr_root.insert(v, (v, None));
        }
        for &v in &sb_vars {
            ptr_root.insert(v, (v, None));
        }
        for f in &m.funcs {
            for (_, body) in &f.blocks {
                for inst in body {
                    let op = inst_op(inst);
                    if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.len() >= 4
                        && let Some(&(root, root_mem)) = ptr_root.get(&inst[3])
                    {
                        let mem = if root_mem.is_some() {
                            root_mem
                        } else if inst.len() >= 5 {
                            m.const_u64
                                .get(&inst[4])
                                .and_then(|&(_, c)| (c <= u32::MAX as u64).then_some(c as u32))
                        } else {
                            None
                        };
                        ptr_root.insert(inst[2], (root, mem));
                    } else if op == OP_COPY_OBJECT
                        && inst.len() == 4
                        && let Some(&info) = ptr_root.get(&inst[3])
                    {
                        ptr_root.insert(inst[2], info);
                    }
                }
            }
        }
        let mut written_vars = HashSet::default();
        let mut written_members = HashSet::default();
        let mut mark_written = |u: u32| {
            if let Some(&(root, mem)) = ptr_root.get(&u) {
                match mem {
                    Some(mi) => {
                        written_members.insert((root, mi));
                    }
                    None => {
                        written_vars.insert(root);
                    }
                }
            }
        };
        for f in &m.funcs {
            for (_, body) in &f.blocks {
                for inst in body {
                    let op = inst_op(inst);
                    if op == OP_STORE && inst.len() >= 2 {
                        mark_written(inst[1]);
                        if inst.len() >= 3 {
                            mark_written(inst[2]);
                        }
                    } else if (OP_ATOMIC_MIN..=OP_ATOMIC_MAX).contains(&op)
                        || matches!(op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
                    {
                        visit_inst_values(inst, &mut mark_written);
                    }
                }
            }
        }

        Self {
            non_writable_vars,
            non_writable_members,
            non_uniform_ids,
            written_vars,
            written_members,
            uc_vars,
            sb_vars,
        }
    }

    /// Returns true if an `OpAccessChain` / `OpInBoundsAccessChain` instruction
    /// statically addresses an immutable `UniformConstant` variable or a
    /// `NonWritable`, never-written `StorageBuffer` variable/struct member.
    pub(super) fn is_immutable_ac(
        &self,
        inst: &[u32],
        m: &ModIr,
        imm_ptrs: &HashSet<u32>,
    ) -> bool {
        let op = inst_op(inst);
        if (op != OP_ACCESS_CHAIN && op != OP_IN_BOUNDS_ACCESS_CHAIN) || inst.len() < 4 {
            return false;
        }
        let base = inst[3];
        if self.uc_vars.contains(&base) || imm_ptrs.contains(&base) {
            return true;
        }
        if !self.sb_vars.contains(&base) || self.written_vars.contains(&base) {
            return false;
        }
        if self.non_writable_vars.contains(&base) {
            return true;
        }
        // Check `OpMemberDecorate %struct_ty member_idx NonWritable`.
        if inst.len() >= 5
            && let Some(&pty) = m.var_ptr_ty.get(&base)
            && let Some(&(_, elem_ty)) = m.ptr_tys.get(&pty)
            && let Some(&(_, c0)) = m.const_u64.get(&inst[4])
            && c0 <= u32::MAX as u64
            && !self.written_members.contains(&(base, c0 as u32))
            && self.non_writable_members.contains(&(elem_ty, c0 as u32))
        {
            return true;
        }
        false
    }

    /// Returns true if `var_id` is a `NonWritable`, never-written `StorageBuffer`
    /// or `UniformConstant` variable.
    pub(super) fn is_immutable_var(&self, var_id: u32) -> bool {
        self.uc_vars.contains(&var_id)
            || (self.sb_vars.contains(&var_id)
                && self.non_writable_vars.contains(&var_id)
                && !self.written_vars.contains(&var_id))
    }

    /// Returns true if an `OpLoad` has the `Volatile` memory access bit set.
    #[inline]
    pub(super) fn is_volatile_load(inst: &[u32]) -> bool {
        inst.len() >= 5 && (inst[4] & 1) != 0
    }
}

/// Computes dominator tree depth for every block (`0` for entry, `usize::MAX` unreachable).
pub(super) fn compute_dom_depth(idom: &[Option<usize>]) -> Vec<usize> {
    let n = idom.len();
    let mut depth = vec![usize::MAX; n];
    if n == 0 {
        return depth;
    }
    depth[0] = 0;
    for b in 1..n {
        let mut cur = b;
        let mut chain = Vec::new();
        while depth[cur] == usize::MAX {
            match idom[cur] {
                Some(p) if p != cur => {
                    chain.push(cur);
                    cur = p;
                }
                _ => break,
            }
        }
        let mut d = depth[cur];
        if d == usize::MAX {
            continue;
        }
        for node in chain.into_iter().rev() {
            d += 1;
            depth[node] = d;
        }
    }
    depth
}

/// Returns true if block `a` dominates block `b` (reflexive).
#[inline]
pub(super) fn dominates(a: usize, mut b: usize, idom: &[Option<usize>], dom_depth: &[usize]) -> bool {
    let da = dom_depth[a];
    if da == usize::MAX || dom_depth[b] == usize::MAX || da > dom_depth[b] {
        return false;
    }
    while dom_depth[b] > da {
        match idom[b] {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
    a == b
}

/// Nearest common dominator (LCA) of blocks `a` and `b`.
pub(super) fn dom_lca(
    mut a: usize,
    mut b: usize,
    idom: &[Option<usize>],
    dom_depth: &[usize],
) -> Option<usize> {
    if dom_depth[a] == usize::MAX || dom_depth[b] == usize::MAX {
        return None;
    }
    while dom_depth[a] > dom_depth[b] {
        a = idom[a]?;
    }
    while dom_depth[b] > dom_depth[a] {
        b = idom[b]?;
    }
    while a != b {
        a = idom[a]?;
        b = idom[b]?;
    }
    Some(a)
}

/// Computes conservative loop nesting depth for each block in structured SPIR-V CFG.
/// Every block strictly inside a loop (`[header..exit)` reachable from header without
/// crossing `exit`) gets `+1` depth.
pub(super) fn compute_loop_depth(f: &FnIr) -> Vec<usize> {
    let n = f.blocks.len();
    let mut depth = vec![0usize; n];
    if n == 0 {
        return depth;
    }
    let (succs, _) = build_cfg(&f.blocks);
    let l2i: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let (idom, _) = compute_idom(&f.blocks);
    let dom_d = compute_dom_depth(&idom);

    // Find all backedges `b -> h` where `h` dominates `b`, or structured `OpLoopMerge`.
    let mut loop_spans: Vec<(usize, Option<usize>)> = Vec::new();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if let Some(lm) = body.iter().find(|i| inst_op(i) == OP_LOOP_MERGE && i.len() >= 3) {
            let exit = l2i.get(&lm[1]).copied();
            loop_spans.push((bi, exit));
        }
    }
    for (h, exit_opt) in loop_spans {
        if dom_d[h] == usize::MAX {
            continue;
        }
        // BFS backwards from backedge predecessors of `h`, stopping at `h` (and never crossing `exit`).
        // Forward BFS from `h` skipping `exit` (bounded to blocks dominated by `h`) is exact for
        // structured SPIR-V loops.
        let mut seen = vec![false; n];
        let mut stack = vec![h];
        seen[h] = true;
        while let Some(u) = stack.pop() {
            if Some(u) == exit_opt {
                continue;
            }
            depth[u] += 1;
            for &v in &succs[u] {
                if !seen[v] && Some(v) != exit_opt && dominates(h, v, &idom, &dom_d) {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    depth
}

/// Builds reverse CFG predecessor lists (utility shared by callers).
#[allow(dead_code)]
pub(super) fn block_def_map(f: &FnIr) -> HashMap<u32, usize> {
    let mut def_blk = HashMap::default();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
            }
        }
    }
    def_blk
}

/// Returns true if any successor of `bi` is not strictly dominated by `bi` (unused helper guard).
#[allow(dead_code)]
pub(super) fn block_succs_in(body: &[Vec<u32>]) -> Vec<u32> {
    body.last().map(|t| term_succs(t)).unwrap_or_default()
}
