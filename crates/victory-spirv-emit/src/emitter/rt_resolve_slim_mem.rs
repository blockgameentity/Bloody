//! O(N) dominator-tree read-only memory GVN for [`super::rt_resolve_slim`]:
//! 1. Immutable `UniformConstant` `OpAccessChain` / `OpLoad` deduplication
//!    (e.g. 142 duplicate texture/sampler descriptor loads in `5cfa847a`).
//! 2. Immutable `NonWritable`, never-written `StorageBuffer` member
//!    `OpAccessChain` / `OpLoad` deduplication (e.g. 54 duplicate root-table
//!    loads of `%59 %uint_0 %uint_60` in `0f82c700`).
//! 3. Alias-safe `PhysicalStorageBuffer` `OpLoad` deduplication (e.g. 184
//!    duplicate PSB loads in `5cfa847a`, 103 in `0f82c700`, 37 in `8b87b774`):
//!    cross-block reuse is permitted ONLY in blocks provably unreachable from
//!    any potentially aliasing write (`OpStore` to non-`Function`/`Private`/
//!    `Output`, `OpAtomic*`, `OpMemoryBarrier`, `OpControlBarrier`,
//!    `OpFunctionCall`, `OpCopyMemory*`); inside dirty blocks, reuse is
//!    strictly same-block between writes.
//!
//! Preserves `OpDecorate %id NonUniform` whenever a surviving ID replaces a
//! `NonUniform`-decorated load or access chain.

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::ir::{
    FnIr, ModIr, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR, OP_FUNCTION_CALL,
    OP_LOAD, OP_MEMORY_BARRIER, OP_STORE, OP_VARIABLE, build_cfg, compute_idom, inst_def, inst_op,
    rewrite_map,
};
use super::meta::{
    DEC_NON_UNIFORM, MemMeta, OP_ATOMIC_MAX, OP_ATOMIC_MIN, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED,
    OP_COPY_OBJECT, OP_IN_BOUNDS_ACCESS_CHAIN,
};

#[path = "rt_resolve_slim_mem_gate.rs"]
mod gate;
pub(super) use self::gate::run_gated;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemStats {
    pub(crate) ac_deduped: usize,
    pub(crate) imm_loads_deduped: usize,
    pub(crate) psb_loads_deduped: usize,
}

impl MemStats {
    pub(crate) fn any(self) -> bool {
        self.ac_deduped > 0 || self.imm_loads_deduped > 0 || self.psb_loads_deduped > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.ac_deduped += o.ac_deduped;
        self.imm_loads_deduped += o.imm_loads_deduped;
        self.psb_loads_deduped += o.psb_loads_deduped;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemMode {
    /// Immutable `UniformConstant`/`NonWritable` SB + alias-safe `PSB` loads.
    Full,
    /// Immutable + alias-safe `PSB` loads within a 64-block window (low peak impact).
    Near,
    /// Immutable `UniformConstant`/`NonWritable` SB only (lower register pressure).
    ImmutableOnly,
    /// Same-block only (minimal register pressure impact).
    LocalOnly,
}

const NEAR_BLOCK_SPAN: usize = 64;

#[derive(Clone, Hash, PartialEq, Eq)]
struct AcKey {
    op: u32,
    ptr_ty: u32,
    args: Vec<u32>,
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct LoadKey {
    ty: u32,
    ptr: u32,
    extra: Vec<u32>,
}

pub(super) fn run(bytes: &[u8], mode: MemMode) -> Option<(Vec<u8>, MemStats)> {
    let mut m = ModIr::parse(bytes)?;
    let meta = MemMeta::from_mod(&m);
    let mut stats = MemStats::default();
    let mut promote_nu: Vec<u32> = Vec::new();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        if f.blocks.is_empty() {
            continue;
        }
        stats.add(opt_fn(f, &m, &meta, mode, &mut promote_nu));
    }
    m.funcs = fns;
    let mut seen_nu = meta.non_uniform_ids.clone();
    let dec_pos = m
        .preamble
        .iter()
        .position(|i| matches!(inst_op(i), 19..=39 | 41..=53))
        .unwrap_or(m.preamble.len());
    let mut new_nu_decs = Vec::new();
    for id in promote_nu {
        if seen_nu.insert(id) {
            new_nu_decs.push(super::ir::enc(
                super::super::guard_spv::OP_DECORATE,
                &[id, DEC_NON_UNIFORM],
            ));
        }
    }
    if !new_nu_decs.is_empty() {
        m.preamble.splice(dec_pos..dec_pos, new_nu_decs);
    }
    stats.any().then(|| (m.finish(), stats))
}

fn collect_ptr_info(f: &FnIr, m: &ModIr) -> (HashMap<u32, u32>, HashMap<u32, u32>) {
    let mut ptr_sc: HashMap<u32, u32> = HashMap::default();
    let mut u2p_addr: HashMap<u32, u32> = HashMap::default();
    for (&v, &pty) in &m.var_ptr_ty {
        if let Some(&(sc, _)) = m.ptr_tys.get(&pty) {
            ptr_sc.insert(v, sc);
        }
    }
    for inst in &f.header {
        if inst_op(inst) == OP_VARIABLE && inst.len() >= 4 {
            ptr_sc.insert(inst[2], inst[3]);
        }
    }
    for (_, body) in &f.blocks {
        for inst in body {
            match inst_op(inst) {
                OP_VARIABLE if inst.len() >= 4 => {
                    ptr_sc.insert(inst[2], inst[3]);
                }
                OP_CONVERT_UTOPTR if inst.len() == 4 => {
                    if let Some(&(sc, _)) = m.ptr_tys.get(&inst[1]) {
                        ptr_sc.insert(inst[2], sc);
                        if sc == StorageClass::PhysicalStorageBuffer as u32 {
                            u2p_addr.insert(inst[2], inst[3]);
                        }
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if inst.len() >= 4 => {
                    if let Some(&(sc, _)) = m.ptr_tys.get(&inst[1]) {
                        ptr_sc.insert(inst[2], sc);
                    }
                }
                OP_COPY_OBJECT if inst.len() == 4 => {
                    if let Some(&sc) = ptr_sc.get(&inst[3]) {
                        ptr_sc.insert(inst[2], sc);
                    }
                    if let Some(&addr) = u2p_addr.get(&inst[3]) {
                        u2p_addr.insert(inst[2], addr);
                    }
                }
                _ => {}
            }
        }
    }
    (ptr_sc, u2p_addr)
}

#[inline]
fn is_psb_clobber(inst: &[u32], ptr_sc: &HashMap<u32, u32>) -> bool {
    let op = inst_op(inst);
    if matches!(
        op,
        OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_FUNCTION_CALL
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
    ) || (OP_ATOMIC_MIN..=OP_ATOMIC_MAX).contains(&op)
    {
        return true;
    }
    if op == OP_STORE && inst.len() >= 2 {
        let sc = ptr_sc.get(&inst[1]).copied();
        return !matches!(
            sc,
            Some(x)
                if x == StorageClass::Function as u32
                    || x == StorageClass::Private as u32
                    || x == StorageClass::Output as u32
        );
    }
    false
}

/// Computes `write_may_precede[bi]`: true if ANY block containing a potentially
/// aliasing write can reach `bi` via a path of length >= 1 (including self-loops).
fn compute_write_may_precede(f: &FnIr, ptr_sc: &HashMap<u32, u32>) -> (Vec<bool>, Vec<bool>) {
    let n = f.blocks.len();
    let (succs, _) = build_cfg(&f.blocks);
    let mut has_write = vec![false; n];
    let mut may_precede = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if body.iter().any(|i| is_psb_clobber(i, ptr_sc)) {
            has_write[bi] = true;
            for &s in &succs[bi] {
                if !may_precede[s] {
                    may_precede[s] = true;
                    q.push_back(s);
                }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !may_precede[v] {
                may_precede[v] = true;
                q.push_back(v);
            }
        }
    }
    (has_write, may_precede)
}

fn opt_fn(
    f: &mut FnIr,
    m: &ModIr,
    meta: &MemMeta,
    mode: MemMode,
    promote_nu: &mut Vec<u32>,
) -> MemStats {
    let mut st = MemStats::default();
    let n = f.blocks.len();
    let (ptr_sc, u2p_addr) = collect_ptr_info(f, m);
    let (has_write, write_may_precede) = compute_write_may_precede(f, &ptr_sc);
    let (_, children) = compute_idom(&f.blocks);

    // Track NonUniform ids so we never lose NonUniform decoration on a surviving load/AC.
    let mut nu_ids = meta.non_uniform_ids.clone();

    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    let mut imm_ptrs_undo: Vec<u32> = Vec::new();
    let mut ac_tbl: HashMap<AcKey, u32> = HashMap::default();
    let mut ac_undo: Vec<AcKey> = Vec::new();
    let mut imm_ld_tbl: HashMap<LoadKey, u32> = HashMap::default();
    let mut imm_ld_undo: Vec<LoadKey> = Vec::new();
    let mut psb_ld_tbl: HashMap<LoadKey, u32> = HashMap::default();
    let mut psb_ld_undo: Vec<LoadKey> = Vec::new();
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut remap: HashMap<u32, u32> = HashMap::default();

    let mut stack: Vec<(usize, bool, usize, usize, usize, usize)> = vec![(0, false, 0, 0, 0, 0)];
    let mut visited = vec![false; n];
    while let Some((bi, exiting, ip0, ac0, il0, pl0)) = stack.pop() {
        if exiting {
            while imm_ptrs_undo.len() > ip0 {
                if let Some(id) = imm_ptrs_undo.pop() {
                    imm_ptrs.remove(&id);
                }
            }
            while ac_undo.len() > ac0 {
                if let Some(k) = ac_undo.pop() {
                    ac_tbl.remove(&k);
                }
            }
            while imm_ld_undo.len() > il0 {
                if let Some(k) = imm_ld_undo.pop() {
                    imm_ld_tbl.remove(&k);
                }
            }
            while psb_ld_undo.len() > pl0 {
                if let Some(k) = psb_ld_undo.pop() {
                    psb_ld_tbl.remove(&k);
                }
            }
            continue;
        }
        if visited[bi] {
            continue;
        }
        visited[bi] = true;
        let ip0 = imm_ptrs_undo.len();
        let ac0 = ac_undo.len();
        let il0 = imm_ld_undo.len();
        let pl0 = psb_ld_undo.len();

        let psb_dom_ok = matches!(mode, MemMode::Full | MemMode::Near) && !write_may_precede[bi];
        let is_near = |db: &HashMap<u32, usize>, prev: u32| -> bool {
            mode != MemMode::Near
                || db
                    .get(&prev)
                    .is_some_and(|&d| bi.saturating_sub(d) <= NEAR_BLOCK_SPAN)
        };
        let mut psb_local: HashMap<LoadKey, u32> = HashMap::default();
        let mut imm_ac_local: HashMap<AcKey, u32> = HashMap::default();
        let mut imm_ld_local: HashMap<LoadKey, u32> = HashMap::default();
        let mut dirty_in_blk = false;

        let body = &mut f.blocks[bi].1;
        let mut kill: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            let op = inst_op(inst);
            if mode != MemMode::ImmutableOnly && is_psb_clobber(inst, &ptr_sc) {
                dirty_in_blk = true;
                psb_local.clear();
                continue;
            }
            let Some(rid) = inst_def(inst) else { continue };

            // 1. Immutable AccessChain (UniformConstant or NonWritable never-written SB).
            if meta.is_immutable_ac(inst, m, &imm_ptrs) {
                let key = AcKey { op, ptr_ty: inst[1], args: inst[3..].to_vec() };
                let hit = if mode == MemMode::LocalOnly {
                    imm_ac_local.get(&key).copied()
                } else {
                    ac_tbl.get(&key).copied().filter(|&p| is_near(&def_blk, p))
                };
                if let Some(prev) = hit {
                    if nu_ids.contains(&rid) && nu_ids.insert(prev) {
                        promote_nu.push(prev);
                    }
                    remap.insert(rid, prev);
                    kill.insert(ii);
                    st.ac_deduped += 1;
                } else {
                    def_blk.insert(rid, bi);
                    if imm_ptrs.insert(rid) {
                        imm_ptrs_undo.push(rid);
                    }
                    if mode == MemMode::LocalOnly {
                        imm_ac_local.insert(key, rid);
                    } else {
                        ac_tbl.insert(key.clone(), rid);
                        ac_undo.push(key);
                    }
                }
                continue;
            }

            // 2. Non-volatile OpLoad from immutable ptr or alias-safe PSB.
            if op == OP_LOAD && inst.len() >= 4 && !MemMeta::is_volatile_load(inst) {
                let ptr = inst[3];
                if imm_ptrs.contains(&ptr) || meta.is_immutable_var(ptr) {
                    let key = LoadKey { ty: inst[1], ptr, extra: inst[4..].to_vec() };
                    let hit = if mode == MemMode::LocalOnly {
                        imm_ld_local.get(&key).copied()
                    } else {
                        imm_ld_tbl.get(&key).copied().filter(|&p| is_near(&def_blk, p))
                    };
                    if let Some(prev) = hit {
                        if nu_ids.contains(&rid) && nu_ids.insert(prev) {
                            promote_nu.push(prev);
                        }
                        remap.insert(rid, prev);
                        kill.insert(ii);
                        st.imm_loads_deduped += 1;
                    } else {
                        def_blk.insert(rid, bi);
                        if mode == MemMode::LocalOnly {
                            imm_ld_local.insert(key, rid);
                        } else {
                            imm_ld_tbl.insert(key.clone(), rid);
                            imm_ld_undo.push(key);
                        }
                    }
                    continue;
                }
                if mode != MemMode::ImmutableOnly
                    && ptr_sc.get(&ptr).copied() == Some(StorageClass::PhysicalStorageBuffer as u32)
                    && let Some(&addr) = u2p_addr.get(&ptr)
                {
                    let canon_addr = super::ir::resolve_id(&remap, addr);
                    let key = LoadKey { ty: inst[1], ptr: canon_addr, extra: inst[4..].to_vec() };
                    if psb_dom_ok && !dirty_in_blk {
                        let hit = psb_ld_tbl
                            .get(&key)
                            .copied()
                            .filter(|&p| is_near(&def_blk, p))
                            .or_else(|| psb_local.get(&key).copied());
                        if let Some(prev) = hit {
                            if nu_ids.contains(&rid) && nu_ids.insert(prev) {
                                promote_nu.push(prev);
                            }
                            remap.insert(rid, prev);
                            kill.insert(ii);
                            st.psb_loads_deduped += 1;
                        } else if !has_write[bi] {
                            def_blk.insert(rid, bi);
                            psb_ld_tbl.insert(key.clone(), rid);
                            psb_ld_undo.push(key);
                        } else {
                            psb_local.insert(key, rid);
                        }
                    } else if let Some(&prev) = psb_local.get(&key) {
                        if nu_ids.contains(&rid) && nu_ids.insert(prev) {
                            promote_nu.push(prev);
                        }
                        remap.insert(rid, prev);
                        kill.insert(ii);
                        st.psb_loads_deduped += 1;
                    } else {
                        psb_local.insert(key, rid);
                    }
                }
            }
        }
        if !kill.is_empty() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }

        // Wait: if `bi` itself has a write, children already see `write_may_precede[c] == true`.
        stack.push((bi, true, ip0, ac0, il0, pl0));
        for &c in children[bi].iter().rev() {
            stack.push((c, false, 0, 0, 0, 0));
        }
    }

    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    st
}
