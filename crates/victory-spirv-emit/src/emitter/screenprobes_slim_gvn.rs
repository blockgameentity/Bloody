//! Pressure-gated dominator-tree GVN and immutable/read-only load CSE for
//! [`super::screenprobes_slim`]:
//! 1. **Immutable `UniformConstant` `OpLoad` CSE**: descriptor array loads
//!    (`OpTypeImage`, `OpTypeSampler`, `OpTypeSampledImage`) are strictly read-only
//!    for the lifetime of a shader invocation, so identical dominated loads are
//!    safely deduplicated even across PSB stores, atomics, and barriers.
//! 2. **Immutable `NonWritable` `StorageBuffer` `OpLoad` CSE**: root-table and
//!    non-writable storage-buffer loads never change during invocation execution.
//! 3. **Mutation-checked `PhysicalStorageBuffer` `OpLoad` CSE**: deduplicates
//!    non-volatile PSB loads along the dominator tree when no global store, atomic,
//!    barrier, call, or image write can intervene.
//! 4. **Dominator-tree pure GVN**: deduplicates identical pure instructions
//!    (including inline typed-load alignment masks, format decoding, `OpAccessChain`,
//!    `OpConvertUToPtr`, `OpBitFieldUExtract`, `OpUConvert`, `OpSelect`, `OpExtInst`).
//!
//! Every replacement is gated via [`super::hoist_gate::Gate`] (`<= +0` peak live dwords).

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::to_words;
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::is_literal_tail;
use super::ir::{
    FnBlocks, ModInfo, OP_ACCESS_CHAIN, OP_BAND, OP_BOR, OP_BXOR, OP_CALL, OP_CONTROL_BARRIER,
    OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_EXT_FMAX, OP_EXT_FMIN, OP_EXT_INST, OP_EXT_NMAX,
    OP_EXT_NMIN, OP_EXT_SMAX, OP_EXT_SMIN, OP_EXT_UMAX, OP_EXT_UMIN, OP_FADD, OP_FMUL, OP_IADD,
    OP_IEQUAL, OP_IMAGE_WRITE, OP_IMUL, OP_INOTEQUAL, OP_IN_BOUNDS_AC, OP_LOAD, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_MEMORY_BARRIER, OP_STORE, SC_PSB, SC_STORAGE_BUFFER,
    SC_UNIFORM_CONSTANT, inst_def, inst_op, is_atomic_op, is_pure_op_for_hoist, remap_value_ids,
};

const MEM_OP_VOLATILE: u32 = 0x1;
const MEM_OP_MAKE_PTR_AVAIL: u32 = 0x20;
const MEM_OP_MAKE_PTR_VISIBLE: u32 = 0x40;
const MEM_OP_BLOCKED: u32 = MEM_OP_VOLATILE | MEM_OP_MAKE_PTR_AVAIL | MEM_OP_MAKE_PTR_VISIBLE;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GvnStats {
    pub(crate) pure_elim: usize,
    pub(crate) uc_load_elim: usize,
    pub(crate) nw_load_elim: usize,
    pub(crate) psb_load_elim: usize,
}

impl GvnStats {
    pub(crate) fn any(self) -> bool {
        self.pure_elim + self.uc_load_elim + self.nw_load_elim + self.psb_load_elim > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.pure_elim += o.pure_elim;
        self.uc_load_elim += o.uc_load_elim;
        self.nw_load_elim += o.nw_load_elim;
        self.psb_load_elim += o.psb_load_elim;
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
    sc_kind: u8, // 0 = UC, 1 = NW SB, 2 = PSB
    ty: u32,
    ptr: u32,
    tail: Vec<u32>,
}

fn is_comm(op: u32, iw: &[u32], info: &ModInfo) -> bool {
    match op {
        OP_IADD | OP_IMUL | OP_BAND | OP_BOR | OP_BXOR | OP_LOGICAL_AND | OP_LOGICAL_OR
        | OP_IEQUAL | OP_INOTEQUAL | OP_FADD | OP_FMUL => true,
        OP_EXT_INST if info.glsl_ext.is_some() && iw.len() >= 5 && iw[3] == info.glsl_ext.unwrap() => {
            matches!(
                iw[4],
                OP_EXT_FMIN | OP_EXT_FMAX | OP_EXT_NMIN | OP_EXT_NMAX | OP_EXT_SMIN | OP_EXT_SMAX
                    | OP_EXT_UMIN | OP_EXT_UMAX
            )
        }
        _ => op == Op::FOrdEqual as u32,
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..16 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => return id,
        }
    }
    id
}

fn mutates_global_mem(iw: &[u32], fn_vars: &HashSet<u32>) -> bool {
    let op = inst_op(iw);
    match op {
        OP_STORE if iw.len() >= 2 => !fn_vars.contains(&iw[1]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        OP_IMAGE_WRITE | OP_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => true,
        _ => is_atomic_op(op),
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, GvnStats)> {
    let (w, insts) = to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let (info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = GvnStats::default();
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        if !fb.blocks.is_empty() {
            total.add(opt_fn(&mut fb, &info, &widths));
        }
        fn_words.push(fb.into_words());
    }
    total.any().then(|| (info.finish(fn_words), total))
}

fn opt_fn(fb: &mut FnBlocks, info: &ModInfo, widths: &Widths) -> GvnStats {
    let mut st = GvnStats::default();
    let fn_vars = super::ir::collect_fn_vars(fb);

    // Propagate storage class and NonWritable status for pointers produced by AccessChain.
    let mut ptr_sc: HashMap<u32, u32> = info.var_sc.clone();
    let mut ptr_nw: HashSet<u32> = info.non_writable_vars.clone();
    for (_, body) in &fb.blocks {
        for iw in body {
            let op = inst_op(iw);
            if op == Op::TypePointer as u32 {
                continue;
            }
            if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC) && iw.len() >= 4 {
                if let Some(&sc) = ptr_sc.get(&iw[3]) {
                    ptr_sc.insert(iw[2], sc);
                }
                if ptr_nw.contains(&iw[3]) {
                    ptr_nw.insert(iw[2]);
                } else if let Some(&base_var_ty) = info.var_ty.get(&iw[3])
                    && let Some(&base_elem) = info.ptr_elem_ty.get(&base_var_ty)
                    && iw.len() >= 5
                    && let Some(&idx) = info.const_u32.get(&iw[4])
                    && info.non_writable_members.contains(&(base_elem, idx))
                {
                    ptr_nw.insert(iw[2]);
                }
            } else if op == Op::ConvertUToPtr as u32
                && iw.len() >= 4
                && let Some(&sc) = info.ptr_sc.get(&iw[1])
            {
                ptr_sc.insert(iw[2], sc);
            }
        }
    }

    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let (idom, _) = fb.idom(&succs);
    let children = FnBlocks::dom_children(&idom);

    // Precompute `mem_dirty[b]`: reachable from the exit of any global-memory-mutating block.
    let mut mem_dirty = vec![false; fb.blocks.len()];
    let mut q = VecDeque::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        if body.iter().any(|iw| mutates_global_mem(iw, &fn_vars)) {
            for &v in &succs[bi] {
                if idom[v] != usize::MAX && !mem_dirty[v] {
                    mem_dirty[v] = true;
                    q.push_back(v);
                }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if idom[v] != usize::MAX && !mem_dirty[v] {
                mem_dirty[v] = true;
                q.push_back(v);
            }
        }
    }

    // Build pressure gate on a snapshot so `fb.blocks` can be rewritten cleanly.
    let preds = FnBlocks::preds(&succs);
    let snap = fb.blocks.clone();
    let block_views: Vec<(u32, _)> = snap
        .iter()
        .map(|(l, b)| (*l, b.iter().map(Vec::as_slice)))
        .collect();
    let mut gate = Gate::new(widths, &block_views, preds, None);

    // Iterative DFS over dominator tree with scoped pure + load tables.
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut pure_tbl: HashMap<PureKey, (u32, usize)> = HashMap::default();
    let mut load_tbl: HashMap<LoadKey, (u32, usize)> = HashMap::default();
    let mut psb_dirty_depth: usize = 0;

    struct DomFrame {
        bi: usize,
        exiting: bool,
        p_undo: Vec<PureKey>,
        l_undo: Vec<LoadKey>,
        was_dirty: bool,
    }
    let mut stk: Vec<DomFrame> = vec![DomFrame {
        bi: 0,
        exiting: false,
        p_undo: Vec::new(),
        l_undo: Vec::new(),
        was_dirty: false,
    }];

    while let Some(DomFrame { bi, exiting, mut p_undo, mut l_undo, was_dirty }) = stk.pop() {
        if exiting {
            for k in p_undo {
                pure_tbl.remove(&k);
            }
            for k in l_undo {
                load_tbl.remove(&k);
            }
            if was_dirty {
                psb_dirty_depth -= 1;
            }
            continue;
        }
        let entered_dirty = mem_dirty[bi];
        if entered_dirty {
            psb_dirty_depth += 1;
        }
        let mut local_psb_dirty = psb_dirty_depth > 0;
        let body_len = fb.blocks[bi].1.len();

        for (ii, iw) in fb.blocks[bi].1.iter_mut().enumerate().take(body_len) {
            if !alias.is_empty() {
                remap_value_ids(iw, &alias);
            }
            let op = inst_op(iw);
            if mutates_global_mem(iw, &fn_vars) {
                local_psb_dirty = true;
            }
            let Some(def) = inst_def(iw) else { continue };

            // 1. Load CSE (UniformConstant, NonWritable SB, clean PSB).
            if op == OP_LOAD && iw.len() >= 4 {
                let ptr = resolve(&alias, iw[3]);
                let tail: Vec<u32> = iw[4..].to_vec();
                let mem_ops = tail.first().copied().unwrap_or(0);
                if (mem_ops & MEM_OP_BLOCKED) != 0 {
                    continue;
                }
                let sc = ptr_sc.get(&ptr).copied().unwrap_or(u32::MAX);
                let sc_kind = if sc == SC_UNIFORM_CONSTANT {
                    Some(0u8)
                } else if sc == SC_STORAGE_BUFFER && ptr_nw.contains(&ptr) {
                    Some(1u8)
                } else if (sc == SC_PSB || sc == SC_STORAGE_BUFFER) && !local_psb_dirty {
                    Some(2u8)
                } else {
                    None
                };
                if let Some(kind) = sc_kind {
                    let key = LoadKey { sc_kind: kind, ty: iw[1], ptr, tail };
                    if let Some(&(prev, prev_bi)) = load_tbl.get(&key) {
                        let list = [(bi, ii, def)];
                        if prev != def && gate.admit(prev_bi, Some(prev), &list, &[ptr]) {
                            alias.insert(def, prev);
                            match kind {
                                0 => st.uc_load_elim += 1,
                                1 => st.nw_load_elim += 1,
                                _ => st.psb_load_elim += 1,
                            }
                            continue;
                        }
                    } else if kind != 2 || !local_psb_dirty {
                        load_tbl.insert(key.clone(), (def, bi));
                        l_undo.push(key);
                    }
                }
                continue;
            }

            // 2. Pure expression GVN (incl. OpAccessChain / OpConvertUToPtr / OpUMulExtended / ExtInst).
            let is_ac = op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC;
            if !is_ac && op != super::ir::OP_UMUL_EXTENDED && !is_pure_op_for_hoist(op, iw, info) {
                continue;
            }
            if is_ac && iw.len() >= 4 && fn_vars.contains(&iw[3]) {
                continue;
            }
            let mut args: Vec<u32> = Vec::with_capacity(iw.len());
            if op == OP_EXT_INST {
                if iw.len() < 5 {
                    continue;
                }
                args.push(iw[3]);
                args.push(iw[4]);
                for &id in &iw[5..] {
                    args.push(resolve(&alias, id));
                }
            } else {
                for (p, &id) in iw[3..].iter().enumerate() {
                    if is_literal_tail(op, p) {
                        args.push(id);
                    } else {
                        args.push(resolve(&alias, id));
                    }
                }
            }
            if is_comm(op, iw, info) {
                if op == OP_EXT_INST && args.len() == 4 {
                    if args[2] > args[3] {
                        args.swap(2, 3);
                    }
                } else if args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
            }
            let key = PureKey { op, ty: iw[1], nc: info.no_contraction.contains(&def), args: args.clone() };
            if let Some(&(prev, prev_bi)) = pure_tbl.get(&key) {
                let list = [(bi, ii, def)];
                if prev != def && gate.admit(prev_bi, Some(prev), &list, &args) {
                    alias.insert(def, prev);
                    st.pure_elim += 1;
                }
            } else {
                pure_tbl.insert(key.clone(), (def, bi));
                p_undo.push(key);
            }
        }

        stk.push(DomFrame { bi, exiting: true, p_undo, l_undo, was_dirty: entered_dirty });
        for &ch in children[bi].iter().rev() {
            stk.push(DomFrame {
                bi: ch,
                exiting: false,
                p_undo: Vec::new(),
                l_undo: Vec::new(),
                was_dirty: false,
            });
        }
    }

    if !alias.is_empty() {
        for (_, body) in &mut fb.blocks {
            for iw in body.iter_mut() {
                remap_value_ids(iw, &alias);
            }
        }
    }
    st
}
