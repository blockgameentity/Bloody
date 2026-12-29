//! Flat instruction spans, zero-alloc expression grouping table, and CFG builder for [`super`].

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::cfg_dom::{Intervals, dom_children};
use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_SWITCH, ops_of,
};
use super::super::hoist_gate::{Widths, loop_nests};
use super::super::late_gvn::{ExprTable, expr_hash};
use super::is_access_chain;

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COPY_MEM: u32 = Op::CopyMemory as u32;
const OP_COPY_MEM_SIZED: u32 = Op::CopyMemorySized as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const MEM_UNSAFE_SEMANTICS: u32 = 0x40 | 0x200 | 0x2000 | 0x4000 | 0x8000;

pub(super) struct ModMeta {
    pub(super) bound: usize, pub(super) glsl_id: u32, pub(super) dec_state: Vec<u8>, pub(super) has_group_dec: bool,
    pub(super) ptr_sc: Vec<u32>, pub(super) var_sc: Vec<u32>, pub(super) bad_vars: Vec<bool>,
    pub(super) i32_tys: Vec<bool>, pub(super) narrow_u_tys: Vec<bool>, pub(super) const_u32_ty: Vec<u32>, pub(super) const_u32_val: Vec<u32>,
    pub(super) sb_readonly: bool, pub(super) psb_readonly: bool, pub(super) widths: Widths,
}

pub(super) fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let bound = (w[3] as usize).max(1) + 1;
    let mut m = ModMeta {
        bound, glsl_id: 0, dec_state: vec![0; bound], has_group_dec: false,
        ptr_sc: vec![u32::MAX; bound], var_sc: vec![u32::MAX; bound], bad_vars: vec![false; bound],
        i32_tys: vec![false; bound], narrow_u_tys: vec![false; bound],
        const_u32_ty: vec![0; bound], const_u32_val: vec![0; bound],
        sb_readonly: false, psb_readonly: false, widths: Widths::of(w, insts),
    };
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 && (o[0] as usize) < bound => {
                let id = o[0] as usize;
                if o[1] == Decoration::Coherent as u32 || o[1] == Decoration::Volatile as u32 { m.bad_vars[id] = true; }
                let s = &mut m.dec_state[id];
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() && (o[0] as usize) < bound => m.dec_state[o[0] as usize] = 2,
            74 | 75 => m.has_group_dec = true,
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && (o[0] as usize) < bound => m.i32_tys[o[0] as usize] = true,
            OP_TYPE_INT if o.len() == 3 && o[1] < 32 && o[2] == 0 && (o[0] as usize) < bound => m.narrow_u_tys[o[0] as usize] = true,
            OP_TYPE_POINTER if o.len() >= 3 && (o[0] as usize) < bound => m.ptr_sc[o[0] as usize] = o[1],
            OP_VARIABLE if o.len() >= 3 && (o[1] as usize) < bound => m.var_sc[o[1] as usize] = o[2],
            OP_CONSTANT if o.len() == 3 && (o[0] as usize) < bound && (o[1] as usize) < bound && m.i32_tys[o[0] as usize] => {
                m.const_u32_ty[o[1] as usize] = o[0]; m.const_u32_val[o[1] as usize] = o[2];
            }
            _ => {}
        }
    }
    m
}

#[inline]
fn is_local_sc(sc: u32) -> bool {
    sc == StorageClass::Private as u32 || sc == StorageClass::Function as u32
        || sc == StorageClass::Output as u32 || sc == StorageClass::Workgroup as u32
}

pub(super) fn compute_readonly(w: &[u32], insts: &[Inst], funcs: &[(usize, usize)], meta: &mut ModMeta) {
    let mut ptr_ty = vec![0u32; meta.bound];
    for &i in insts {
        let o = ops_of(w, i);
        if let Some(id) = defined_id_index(i.op as u16).flatten().and_then(|k| o.get(k).copied())
            && (id as usize) < meta.bound && let Some(&t) = o.first() { ptr_ty[id as usize] = t; }
    }
    let mut defined_funcs = vec![false; meta.bound];
    for &(fs, _) in funcs {
        if let Some(&fid) = ops_of(w, insts[fs]).get(1) && (fid as usize) < meta.bound { defined_funcs[fid as usize] = true; }
    }
    let (mut sb_ok, mut psb_ok) = (true, true);
    let sc_of = |ptr: u32| -> Option<u32> {
        let t = *ptr_ty.get(ptr as usize)? as usize;
        let sc = *meta.ptr_sc.get(t)?;
        (sc != u32::MAX).then_some(sc)
    };
    let mark = |sc: Option<u32>, sb: &mut bool, psb: &mut bool| match sc {
        Some(x) if is_local_sc(x) => {}
        Some(x) if x == StorageClass::PhysicalStorageBuffer as u32 => *psb = false,
        Some(x) if x == StorageClass::StorageBuffer as u32 => *sb = false,
        _ => { *sb = false; *psb = false; }
    };
    'outer: for &(fs, fe) in funcs {
        for &i in &insts[fs..=fe] {
            let o = ops_of(w, i);
            match i.op {
                OP_STORE | OP_COPY_MEM | OP_COPY_MEM_SIZED => mark(o.first().copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                227..=242 => mark(o.get(2).copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                    let sem = if i.op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
                    let ok = sem.is_some_and(|&id| (id as usize) < meta.bound && meta.const_u32_ty[id as usize] != 0 && (meta.const_u32_val[id as usize] & MEM_UNSAFE_SEMANTICS) == 0);
                    if !ok { sb_ok = false; psb_ok = false; }
                }
                OP_FUNCTION_CALL if !o.get(2).is_some_and(|&c| (c as usize) < meta.bound && defined_funcs[c as usize]) => { sb_ok = false; psb_ok = false; }
                _ => {}
            }
            if !sb_ok && !psb_ok { break 'outer; }
        }
    }
    meta.sb_readonly = sb_ok; meta.psb_readonly = psb_ok;
}

pub(super) struct Scratch {
    pub(super) sc_of: Vec<u32>, pub(super) const_sb_ac: Vec<bool>, pub(super) bad_ptrs: Vec<bool>,
    pub(super) alias: Vec<u32>, pub(super) alias_touched: Vec<u32>, pub(super) def_blk: Vec<u32>, pub(super) moved_to: Vec<bool>,
    pub(super) nonneg: Vec<bool>, pub(super) def_ty: Vec<u32>, pub(super) def_at: Vec<(u32, u32)>,
    pub(super) lbl_to_bi: Vec<u32>, pub(super) def_touched: Vec<u32>, pub(super) lbl_touched: Vec<u32>,
    pub(super) ty_touched: Vec<u32>, pub(super) nn_touched: Vec<u32>, pub(super) dat_touched: Vec<u32>,
    pub(super) ptr_touched: Vec<u32>,
    pub(super) expr_tbl: ExprTable, pub(super) group_tbl: GroupTable, pub(super) args: Vec<u32>,
}

impl Scratch {
    pub(super) fn new(bound: usize, est_insts: usize) -> Self {
        Self {
            sc_of: vec![u32::MAX; bound], const_sb_ac: vec![false; bound], bad_ptrs: vec![false; bound],
            alias: vec![0; bound], alias_touched: Vec::new(), def_blk: vec![u32::MAX; bound], moved_to: vec![false; bound],
            nonneg: vec![false; bound], def_ty: vec![0; bound], def_at: vec![(u32::MAX, u32::MAX); bound],
            lbl_to_bi: vec![u32::MAX; bound], def_touched: Vec::new(), lbl_touched: Vec::new(),
            ty_touched: Vec::new(), nn_touched: Vec::new(), dat_touched: Vec::new(), ptr_touched: Vec::new(),
            expr_tbl: ExprTable::with_capacity(est_insts / 2), group_tbl: GroupTable::with_capacity(est_insts / 2),
            args: Vec::with_capacity(16),
        }
    }
    pub(super) fn clear_alias(&mut self) {
        for &id in &self.alias_touched { self.alias[id as usize] = 0; }
        self.alias_touched.clear();
    }
    pub(super) fn fill_ptr_info(&mut self, blocks: &[Block], pool: &[u32], meta: &ModMeta) {
        if self.ptr_touched.is_empty() {
            self.sc_of.copy_from_slice(&meta.var_sc);
            self.bad_ptrs.copy_from_slice(&meta.bad_vars);
        } else {
            for &id in &self.ptr_touched {
                let u = id as usize;
                self.sc_of[u] = meta.var_sc[u];
                self.bad_ptrs[u] = meta.bad_vars[u];
                self.const_sb_ac[u] = false;
            }
            self.ptr_touched.clear();
        }
        let sb_sc = StorageClass::StorageBuffer as u32;
        for b in blocks {
            for &s in &b.insts {
                let iw = s.slice(pool);
                if let Some(id) = s.def_id(pool) && (id as usize) < meta.bound && iw.len() >= 2 {
                    let iu = id as usize;
                    let ty = iw[1] as usize;
                    let mut touched = false;
                    if ty < meta.bound && meta.ptr_sc[ty] != u32::MAX { self.sc_of[iu] = meta.ptr_sc[ty]; touched = true; }
                    if is_access_chain(s.op as u32) && iw.len() >= 4 {
                        let base = iw[3] as usize;
                        if base < meta.bound && self.bad_ptrs[base] { self.bad_ptrs[iu] = true; touched = true; }
                        if base < meta.bound && meta.var_sc[base] == sb_sc && !self.bad_ptrs[base]
                            && iw[4..].iter().all(|&a| (a as usize) < meta.bound && meta.const_u32_ty[a as usize] != 0)
                        { self.const_sb_ac[iu] = true; touched = true; }
                    }
                    if touched { self.ptr_touched.push(id); }
                }
            }
        }
    }
}

pub(super) fn build_cfg_lut(blocks: &[Block], pool: &[u32], lbl_to_bi: &mut [u32], lbl_touched: &mut Vec<u32>) -> Cfg {
    let n = blocks.len();
    let bound = lbl_to_bi.len();
    for &l in lbl_touched.iter() { lbl_to_bi[l as usize] = u32::MAX; }
    lbl_touched.clear();
    for (k, b) in blocks.iter().enumerate() {
        if (b.label as usize) < bound { lbl_to_bi[b.label as usize] = k as u32; lbl_touched.push(b.label); }
    }
    let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (k, b) in blocks.iter().enumerate() {
        let Some(&ts) = b.insts.last() else { continue };
        let t = ts.slice(pool);
        let mut add = |lbl: u32| {
            let lu = lbl as usize;
            if lu < bound && lbl_to_bi[lu] != u32::MAX {
                let to = lbl_to_bi[lu] as usize;
                succs[k].push(to);
                preds[to].push(k);
            }
        };
        match ts.op as u32 {
            OP_BRANCH if t.len() >= 2 => add(t[1]),
            OP_BRANCH_CONDITIONAL if t.len() >= 4 => { add(t[2]); add(t[3]); }
            OP_SWITCH if t.len() >= 3 => {
                add(t[2]);
                for p in t[3..].as_chunks::<2>().0.iter() { add(p[1]); }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut q = Vec::with_capacity(n);
    reachable[0] = true;
    q.push(0usize);
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &succs[u] {
            if !reachable[v] { reachable[v] = true; q.push(v); }
        }
    }
    let (iv, _, idom) = Intervals::build(&reachable, &preds);
    let children = dom_children(&idom);
    let nests = loop_nests(&views(blocks, pool), &iv, &idom);
    Cfg { preds, reachable, iv, idom, children, nests }
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) off: u32,
    pub(super) len: u16,
    pub(super) op: u16,
}

impl Span {
    #[inline]
    pub(super) fn slice(self, pool: &[u32]) -> &[u32] {
        let s = self.off as usize;
        &pool[s..s + self.len as usize]
    }
    #[inline]
    pub(super) fn slice_mut(self, pool: &mut [u32]) -> &mut [u32] {
        let s = self.off as usize;
        &mut pool[s..s + self.len as usize]
    }
    #[inline]
    pub(super) fn def_id(self, pool: &[u32]) -> Option<u32> {
        let idx = defined_id_index(self.op)??;
        let off = self.off as usize;
        (1 + idx < self.len as usize).then(|| pool[off + 1 + idx])
    }
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_span: Span,
    pub(super) insts: Vec<Span>,
}

pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) iv: Intervals,
    pub(super) idom: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    pub(super) nests: Vec<Vec<usize>>,
}

pub(super) fn views<'a>(
    blocks: &'a [Block],
    pool: &'a [u32],
) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(move |s| s.slice(pool)))).collect()
}

pub(super) struct SiteNode {
    pub(super) bi: u32,
    pub(super) ii: u32,
    pub(super) res: u32,
    pub(super) next: u32,
}

pub(super) struct GroupEntry {
    pub(super) hash: u64,
    pub(super) op: u32,
    pub(super) ty: u32,
    pub(super) dec: u8,
    pub(super) args_off: u32,
    pub(super) args_len: u16,
    pub(super) head: u32,
    pub(super) tail: u32,
    pub(super) count: u32,
    pub(super) first_bi: u32,
    pub(super) first_ii: u32,
    pub(super) next: u32,
}

/// Zero-alloc-per-instruction expression grouper preserving exact insertion order per group.
pub(super) struct GroupTable {
    buckets: Vec<u32>,
    pub(super) entries: Vec<GroupEntry>,
    pub(super) sites: Vec<SiteNode>,
    pub(super) args_pool: Vec<u32>,
}

impl GroupTable {
    pub(super) fn with_capacity(cap: usize) -> Self {
        let nb = (cap.max(32).saturating_mul(2)).next_power_of_two();
        Self {
            buckets: vec![u32::MAX; nb],
            entries: Vec::with_capacity(cap.max(32)),
            sites: Vec::with_capacity(cap.max(32)),
            args_pool: Vec::with_capacity(cap.max(32).saturating_mul(3)),
        }
    }

    pub(super) fn clear(&mut self) {
        self.buckets.fill(u32::MAX);
        self.entries.clear();
        self.sites.clear();
        self.args_pool.clear();
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_site(&mut self, op: u32, ty: u32, dec: u8, args: &[u32], bi: u32, ii: u32, res: u32) {
        let hash = expr_hash(op, ty, dec, args);
        let mask = self.buckets.len() - 1;
        let b = (hash as usize) & mask;
        let mut idx = self.buckets[b];
        while idx != u32::MAX {
            let e = &mut self.entries[idx as usize];
            if e.hash == hash && e.op == op && e.ty == ty && e.dec == dec && e.args_len as usize == args.len() {
                let eo = e.args_off as usize;
                if &self.args_pool[eo..eo + args.len()] == args {
                    let sidx = self.sites.len() as u32;
                    self.sites.push(SiteNode { bi, ii, res, next: u32::MAX });
                    self.sites[e.tail as usize].next = sidx;
                    e.tail = sidx;
                    e.count += 1;
                    return;
                }
            }
            idx = e.next;
        }
        if (self.entries.len() + 1) * 2 > self.buckets.len() {
            self.grow();
        }
        let b = (hash as usize) & (self.buckets.len() - 1);
        let args_off = self.args_pool.len() as u32;
        self.args_pool.extend_from_slice(args);
        let sidx = self.sites.len() as u32;
        self.sites.push(SiteNode { bi, ii, res, next: u32::MAX });
        let eidx = self.entries.len() as u32;
        self.entries.push(GroupEntry {
            hash, op, ty, dec, args_off, args_len: args.len() as u16,
            head: sidx, tail: sidx, count: 1, first_bi: bi, first_ii: ii,
            next: self.buckets[b],
        });
        self.buckets[b] = eidx;
    }

    fn grow(&mut self) {
        let new_len = (self.buckets.len() * 2).max(64);
        self.buckets.clear();
        self.buckets.resize(new_len, u32::MAX);
        let mask = new_len - 1;
        for (i, e) in self.entries.iter_mut().enumerate() {
            let b = (e.hash as usize) & mask;
            e.next = self.buckets[b];
            self.buckets[b] = i as u32;
        }
    }
}
