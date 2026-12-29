//! Strictly pressure-gated (`<= +0` peak live dwords) dominator-tree GVN and
//! sound read-only `PhysicalStorageBuffer` `OpLoad` CSE for [`super::rtgi_loop_slim`].
//!
//! Covers:
//! - Duplicate pure instructions across dominated blocks (including across loop nests
//!   whenever `hoist_gate::Gate::admit` approves), `OpAccessChain`, `OpConvertUToPtr`,
//!   `UnpackHalf2x16`, `FAbs`, `FOrdLessThan`, `FNegate`, `IAdd`, `BitwiseAnd`, `Select`.
//! - Duplicate non-volatile `PhysicalStorageBuffer` `OpLoad`s with matching result type,
//!   resolved pointer id, and memory-operand tail words whenever no memory write,
//!   barrier, call, atomic, or image write can intervene.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_FUNCTION, find_functions, rewrite_values, to_words,
};
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::is_literal_tail;
use super::ir::{
    Block, Cfg, ModMeta, OP_CALL, OP_CONTROL_BARRIER, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED,
    OP_EXT_INST, OP_IMAGE_WRITE, OP_LOAD, OP_MEMORY_BARRIER, OP_STORE, build_cfg, is_comm,
    is_pure_gvn, rebuild_module, serialize_fn, split_fn,
};

const MEM_OP_VOLATILE: u32 = 0x1;
const MEM_OP_MAKE_PTR_AVAIL: u32 = 0x20;
const MEM_OP_MAKE_PTR_VISIBLE: u32 = 0x40;
const MEM_OP_BLOCKED: u32 = MEM_OP_VOLATILE | MEM_OP_MAKE_PTR_AVAIL | MEM_OP_MAKE_PTR_VISIBLE;

#[derive(Clone, Copy, Default)]
pub(super) struct GvnStats {
    pub(super) pure_elim: usize,
    pub(super) psb_load_elim: usize,
}

impl GvnStats {
    pub(super) fn any(self) -> bool {
        self.pure_elim + self.psb_load_elim > 0
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PureKey {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LoadKey {
    ty: u32,
    ptr: u32,
    tail: Vec<u32>,
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=Op::AtomicFlagClear as u32).contains(&op)
        || op == Op::AtomicFAddEXT as u32
        || op == Op::AtomicFMinEXT as u32
        || op == Op::AtomicFMaxEXT as u32
}

/// True if `iw` can mutate non-`Function` memory or synchronize memory visibility.
fn mutates_global_memory(iw: &[u32], meta: &ModMeta, local_fn_vars: &HashSet<u32>) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_STORE if !o.is_empty() => !local_fn_vars.contains(&o[0]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        OP_IMAGE_WRITE | OP_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => true,
        _ => is_atomic_op(op),
    }
}

/// Compute blocks reachable from the *exit* of any memory-mutating block (excluding self-only
/// if a block only writes after earlier reads; intra-block invalidation handles that).
fn compute_mem_dirty(blocks: &[Block], cfg: &Cfg, meta: &ModMeta, local_fn_vars: &HashSet<u32>) -> Vec<bool> {
    let n = blocks.len();
    let mut dirty = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        if b.insts.iter().any(|iw| mutates_global_memory(iw, meta, local_fn_vars)) {
            for &succ in &cfg.succs[bi] {
                if cfg.reachable[succ] && !dirty[succ] {
                    dirty[succ] = true;
                    q.push_back(succ);
                }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !dirty[v] {
                dirty[v] = true;
                q.push_back(v);
            }
        }
    }
    dirty
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, GvnStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let funcs = find_functions(&insts);
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut total = GvnStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        // Identify local Function-storage OpVariable IDs (stores to these cannot alias PSB).
        let mut local_fn_vars: HashSet<u32> = HashSet::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == Op::Variable as u32 && o.len() >= 3 && meta.fn_ptr_tys.contains(&o[0]) {
                    local_fn_vars.insert(o[1]);
                }
            }
        }

        let cfg = build_cfg(&fd.blocks);
        let mem_dirty = compute_mem_dirty(&fd.blocks, &cfg, &meta, &local_fn_vars);
        let view: Vec<(u32, &[Vec<u32>])> =
            fd.blocks.iter().map(|b| (b.label, b.insts.as_slice())).collect();
        let mut gate = Gate::new(&widths, &view, cfg.preds.clone(), None);

        let mut pure_tbl: HashMap<PureKey, (u32, usize, usize)> = HashMap::new();
        let mut load_tbl: HashMap<LoadKey, (u32, usize, usize)> = HashMap::new();
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let mut remove: HashSet<(usize, usize)> = HashSet::new();
        let mut fn_st = GvnStats::default();

        // Iterative dominator-tree DFS with scoped undo stacks.
        type UndoFrame = (Vec<PureKey>, Vec<LoadKey>, Option<HashMap<LoadKey, (u32, usize, usize)>>);
        let mut stack: Vec<(usize, Option<UndoFrame>)> = vec![(0, None)];
        while let Some((bi, undo)) = stack.pop() {
            if let Some((pure_added, load_added, saved_loads)) = undo {
                for k in pure_added {
                    pure_tbl.remove(&k);
                }
                if let Some(prev) = saved_loads {
                    load_tbl = prev;
                } else {
                    for k in load_added {
                        load_tbl.remove(&k);
                    }
                }
                continue;
            }
            if !cfg.reachable[bi] {
                continue;
            }
            let saved_loads = if mem_dirty[bi] {
                let s = std::mem::take(&mut load_tbl);
                Some(s)
            } else {
                None
            };
            let mut pure_added = Vec::new();
            let mut load_added = Vec::new();
            let mut local_load_tbl: HashMap<LoadKey, (u32, usize, usize)> = HashMap::new();
            let mut cleared_in_blk = false;

            for (ii, iw) in fd.blocks[bi].insts.iter().enumerate() {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if mutates_global_memory(iw, &meta, &local_fn_vars) {
                    local_load_tbl.clear();
                    cleared_in_blk = true;
                    continue;
                }
                if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                if meta.other_dec.contains(&res) {
                    continue;
                }

                // 1. Non-volatile PhysicalStorageBuffer OpLoad CSE.
                if op == OP_LOAD && o.len() >= 3 {
                    let ptr = resolve(&alias, o[2]);
                    let ptr_is_psb = meta.type_of.get(&o[2]).is_some_and(|t| meta.is_psb_ptr_ty(*t));
                    let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
                    if ptr_is_psb && (mem_ops & MEM_OP_BLOCKED) == 0 {
                        let lk = LoadKey { ty, ptr, tail: o[3..].to_vec() };
                        if let Some(&(prev, _, _)) = local_load_tbl.get(&lk) {
                            alias.insert(res, prev);
                            remove.insert((bi, ii));
                            fn_st.psb_load_elim += 1;
                            continue;
                        }
                        if !cleared_in_blk
                            && !mem_dirty[bi]
                            && let Some(&(prev, prev_bi, prev_ii)) = load_tbl.get(&lk)
                            && (prev_bi == bi
                                || gate.admit(
                                    prev_bi,
                                    Some(prev),
                                    &[(prev_bi, prev_ii, prev), (bi, ii, res)],
                                    &[],
                                ))
                        {
                            alias.insert(res, prev);
                            remove.insert((bi, ii));
                            fn_st.psb_load_elim += 1;
                            continue;
                        }
                        local_load_tbl.insert(lk.clone(), (res, bi, ii));
                        if !cleared_in_blk && !mem_dirty[bi] && !load_tbl.contains_key(&lk) {
                            load_tbl.insert(lk.clone(), (res, bi, ii));
                            load_added.push(lk);
                        }
                    }
                    continue;
                }

                // 2. Pure instruction GVN (including OpAccessChain & OpConvertUToPtr).
                if !is_pure_gvn(op, &o[2..], meta.glsl_id) {
                    continue;
                }
                let mut args = o[2..].to_vec();
                for (p, a) in args.iter_mut().enumerate() {
                    if !is_literal_tail(op, p) && !(op == OP_EXT_INST && p <= 1) {
                        *a = resolve(&alias, *a);
                    }
                }
                if is_comm(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let pk = PureKey { op, ty, nc: meta.nc_ids.contains(&res), args };
                if let Some(&(prev, prev_bi, prev_ii)) = pure_tbl.get(&pk) {
                    let admit = prev_bi == bi
                        || gate.admit(
                            prev_bi,
                            Some(prev),
                            &[(prev_bi, prev_ii, prev), (bi, ii, res)],
                            &[],
                        );
                    if admit {
                        alias.insert(res, prev);
                        remove.insert((bi, ii));
                        fn_st.pure_elim += 1;
                    }
                } else {
                    pure_tbl.insert(pk.clone(), (res, bi, ii));
                    pure_added.push(pk);
                }
            }

            stack.push((bi, Some((pure_added, load_added, saved_loads))));
            for &c in cfg.children[bi].iter().rev() {
                if cfg.reachable[c] {
                    stack.push((c, None));
                }
            }
        }

        if fn_st.any() {
            for (bi, b) in fd.blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !remove.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
                for iw in &mut b.insts {
                    let op = iw[0] & 0xffff;
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
            }
            total.pure_elim += fn_st.pure_elim;
            total.psb_load_elim += fn_st.psb_load_elim;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, w[3], &[], &fn_out);
    (out != bytes).then_some((out, total))
}
