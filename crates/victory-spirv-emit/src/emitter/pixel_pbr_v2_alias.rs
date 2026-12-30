//! Sound non-aliasing & CFG write-reachability analysis for
//! [`super::pixel_pbr_v2`] (`lca` and `licm`).
//!
//! Distinguishes:
//! - Always-immutable pointers: `UniformConstant` and `NonWritable`
//!   `StorageBuffer` variables (and any `OpAccessChain` derived from them, even
//!   with non-constant uniform/loop-invariant indices).
//! - Potentially-aliasing writes: `OpStore` to non-`Function`/`Private`/
//!   `Output`, `OpAtomic*`, `OpImageWrite`, `OpCopyMemory*`, barriers, and calls
//!   to functions not in `read_only`.
//! - Per-block `has_write[bi]` and `write_may_precede[bi]` so read-only `PSB`
//!   loads and `read_only` helper calls (`resolve_table_*_root`) can be safely
//!   hoisted in write-free regions and read-only loops even when another part
//!   of the shader contains atomics or `PSB` stores (e.g. `7989d90b`).

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::ir::{
    Cfg, FnBlock, ModMeta, OP_ACCESS_CHAIN, OP_CALL, OP_CONTROL_BARRIER, OP_CONVERT_U_TO_PTR,
    OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_IMAGE_WRITE, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_MEMORY_BARRIER, OP_STORE, OP_VARIABLE, is_atomic_op,
};

pub(super) struct AliasInfo {
    pub(super) var_sc: HashMap<u32, u32>,
    /// `UniformConstant` or `NonWritable` `StorageBuffer` vars & all derived `AccessChain`s
    /// (immutable even with non-constant indices).
    pub(super) imm_ptrs: HashSet<u32>,
    /// `PhysicalStorageBuffer` pointers (`OpConvertUToPtr` and derived `AccessChain`s).
    pub(super) psb_ptrs: HashSet<u32>,
    pub(super) has_write: Vec<bool>,
    pub(super) write_may_precede: Vec<bool>,
}

impl AliasInfo {
    pub(super) fn build(
        blocks: &[FnBlock],
        cfg: &Cfg,
        meta: &ModMeta,
        read_only_fns: &HashSet<u32>,
        no_global_writes: bool,
        global_sc: &HashMap<u32, u32>,
        global_nw: &HashSet<u32>,
    ) -> Self {
        let mut var_sc = global_sc.clone();
        let mut imm_ptrs = global_nw.clone();
        let mut psb_ptrs: HashSet<u32> = HashSet::default();
        let mut local_vars: HashSet<u32> = HashSet::default();
        for (&vid, &sc) in global_sc {
            if sc == StorageClass::Function as u32
                || sc == StorageClass::Private as u32
                || sc == StorageClass::Output as u32
            {
                local_vars.insert(vid);
            }
        }
        // Two passes over RPO handles chained AccessChains cleanly.
        for _ in 0..2 {
            for &bi in &cfg.rpo {
                for ins in &blocks[bi].insts {
                    let op = ins[0] & 0xffff;
                    if op == OP_VARIABLE && ins.len() >= 4 {
                        var_sc.insert(ins[2], ins[3]);
                        if ins[3] == StorageClass::Function as u32
                            || ins[3] == StorageClass::Private as u32
                            || ins[3] == StorageClass::Output as u32
                        {
                            local_vars.insert(ins[2]);
                        }
                    } else if op == OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                        var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                        psb_ptrs.insert(ins[2]);
                    } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && ins.len() >= 4
                    {
                        if let Some(&sc) = var_sc.get(&ins[3]) {
                            var_sc.insert(ins[2], sc);
                            if sc == StorageClass::PhysicalStorageBuffer as u32 {
                                psb_ptrs.insert(ins[2]);
                            }
                        }
                        if imm_ptrs.contains(&ins[3]) {
                            imm_ptrs.insert(ins[2]);
                        }
                    }
                }
            }
        }

        let n = blocks.len();
        let mut has_write = vec![false; n];
        let mut write_may_precede = vec![false; n];
        if !no_global_writes {
            let mut q = VecDeque::new();
            for (bi, b) in blocks.iter().enumerate() {
                let dirty = b.insts.iter().any(|ins| {
                    let op = ins[0] & 0xffff;
                    (op == OP_STORE && ins.len() >= 2 && !local_vars.contains(&ins[1]))
                        || matches!(
                            op,
                            OP_COPY_MEMORY
                                | OP_COPY_MEMORY_SIZED
                                | OP_IMAGE_WRITE
                                | OP_CONTROL_BARRIER
                                | OP_MEMORY_BARRIER
                        )
                        || is_atomic_op(op)
                        || (op == OP_CALL && ins.len() >= 4 && !read_only_fns.contains(&ins[3]))
                });
                if dirty {
                    has_write[bi] = true;
                    for &s in &cfg.succs[bi] {
                        if !write_may_precede[s] {
                            write_may_precede[s] = true;
                            q.push_back(s);
                        }
                    }
                }
            }
            while let Some(u) = q.pop_front() {
                for &v in &cfg.succs[u] {
                    if !write_may_precede[v] {
                        write_may_precede[v] = true;
                        q.push_back(v);
                    }
                }
            }
        }
        let _ = meta;
        Self { var_sc, imm_ptrs, psb_ptrs, has_write, write_may_precede }
    }

    /// True if a `PSB` load or `read_only` helper call can safely be hoisted
    /// across `sites` into `lca` without crossing any potentially aliasing write.
    #[inline]
    pub(super) fn can_hoist_read(&self, lca: usize, sites: &[usize], no_global_writes: bool) -> bool {
        if no_global_writes {
            return true;
        }
        if self.has_write[lca] || self.write_may_precede[lca] {
            return false;
        }
        sites
            .iter()
            .all(|&bi| !self.has_write[bi] && !self.write_may_precede[bi])
    }

    /// True if no potentially aliasing write occurs anywhere inside `lp_blocks`.
    #[inline]
    pub(super) fn is_loop_read_only(&self, lp_blocks: &[usize], no_global_writes: bool) -> bool {
        no_global_writes || lp_blocks.iter().all(|&bi| !self.has_write[bi])
    }
}
