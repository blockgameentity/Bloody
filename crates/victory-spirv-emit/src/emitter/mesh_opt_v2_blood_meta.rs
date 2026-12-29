//! Module metadata, readonly analysis, and Blood scratch buffers for [`super`].

use victory_blood::spirv_opt_v7::{NONE_U32, V7Scratch};
use victory_blood::spirv_opt_v8;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

use super::super::super::guard_spv::{
    OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION,
};
use super::super::super::late_gvn::ExprTable;
use super::super::super::spirv_v7_common_blood::{OP_CLASS, inst_def_id_flat};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COPY_MEM: u32 = Op::CopyMemory as u32;
const OP_COPY_MEM_SIZED: u32 = Op::CopyMemorySized as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const MEM_ACCESS_UNSAFE: u32 = 0x1 | 0x8 | 0x10;
const MEM_UNSAFE_SEMANTICS: u32 = 0x40 | 0x200 | 0x2000 | 0x4000 | 0x8000;

pub(super) struct M2Meta {
    pub(super) bound: usize,
    pub(super) glsl_id: u32,
    pub(super) has_group_dec: bool,
    pub(super) ptr_sc: Vec<u32>,
    pub(super) var_sc: Vec<u32>,
    pub(super) bad_vars: Vec<u8>,
    pub(super) i32_tys: Vec<bool>,
    pub(super) narrow_u_tys: Vec<bool>,
    pub(super) const_u32_ty: Vec<u32>,
    pub(super) const_u32_val: Vec<u32>,
    pub(super) const_ok: Vec<u8>,
    pub(super) sb_readonly: bool,
    pub(super) psb_readonly: bool,
}

pub(super) struct M2Scratch {
    pub(super) sc_of: Vec<u32>,
    pub(super) bad_ptrs: Vec<u8>,
    pub(super) const_sb_ac: Vec<u8>,
    pub(super) ptr_touched: Vec<u32>,
    pub(super) ptr_t_len: usize,
    pub(super) nonneg: Vec<bool>,
    pub(super) def_ty: Vec<u32>,
    pub(super) nn_touched: Vec<u32>,
    pub(super) ty_touched: Vec<u32>,
    pub(super) def_at: Vec<(u32, u32)>,
    pub(super) dat_touched: Vec<u32>,
    pub(super) def_touched: Vec<u32>,
    pub(super) moved_to: Vec<bool>,
    pub(super) alias_touched: Vec<u32>,
    pub(super) removed: Vec<u8>,
    pub(super) expr_tbl: ExprTable,
    pub(super) group_misc: [u32; 4],
}

impl M2Scratch {
    pub(super) fn new(bound: usize, est_insts: usize) -> Self {
        Self {
            sc_of: vec![NONE_U32; bound],
            bad_ptrs: vec![0; bound],
            const_sb_ac: vec![0; bound],
            ptr_touched: vec![0; est_insts.max(256)],
            ptr_t_len: 0,
            nonneg: vec![false; bound],
            def_ty: vec![0; bound],
            nn_touched: Vec::new(),
            ty_touched: Vec::new(),
            def_at: vec![(NONE_U32, NONE_U32); bound],
            dat_touched: Vec::new(),
            def_touched: vec![0; est_insts.max(256)],
            moved_to: vec![false; bound],
            alias_touched: Vec::new(),
            removed: Vec::new(),
            expr_tbl: ExprTable::with_capacity(est_insts / 2),
            group_misc: [0; 4],
        }
    }

    pub(super) fn reset_for_module(&mut self, bound: usize, est_insts: usize) {
        if self.sc_of.len() < bound {
            self.sc_of.resize(bound, NONE_U32);
            self.bad_ptrs.resize(bound, 0);
            self.const_sb_ac.resize(bound, 0);
            self.nonneg.resize(bound, false);
            self.def_ty.resize(bound, 0);
            self.def_at.resize(bound, (NONE_U32, NONE_U32));
            self.moved_to.resize(bound, false);
        }
        if self.ptr_touched.len() < est_insts.max(256) {
            self.ptr_touched.resize(est_insts.max(256), 0);
        }
        if self.def_touched.len() < est_insts.max(256) {
            self.def_touched.resize(est_insts.max(256), 0);
        }
        self.ptr_t_len = 0;
        for &id in &self.nn_touched { self.nonneg[id as usize] = false; }
        self.nn_touched.clear();
        for &id in &self.ty_touched { self.def_ty[id as usize] = 0; }
        self.ty_touched.clear();
        for &id in &self.dat_touched { self.def_at[id as usize] = (NONE_U32, NONE_U32); }
        self.dat_touched.clear();
        self.alias_touched.clear();
        self.expr_tbl.pop_to((0, 0));
        self.group_misc = [0; 4];
    }

    pub(super) fn clear_alias(&mut self, sc: &mut V7Scratch) {
        for &id in &self.alias_touched {
            sc.alias[id as usize] = NONE_U32;
        }
        self.alias_touched.clear();
    }

    pub(super) fn fill_ptr_info(&mut self, sc: &V7Scratch, nb: usize, meta: &M2Meta) {
        loop {
            match spirv_opt_v8::m2_fill_ptr_info(
                nb, meta.bound, self.ptr_t_len,
                &sc.words, OP_CLASS.as_slice(), &sc.inst_op, &sc.inst_at, &sc.inst_len,
                &sc.blk_off, &sc.blk_end, &sc.blk_insts,
                &meta.ptr_sc, &meta.var_sc, &meta.bad_vars, &meta.const_ok,
                &mut self.sc_of, &mut self.bad_ptrs, &mut self.const_sb_ac, &mut self.ptr_touched,
            ) {
                Some(n) => {
                    self.ptr_t_len = n;
                    return;
                }
                None => {
                    let c = (self.ptr_touched.len() * 2).max(512);
                    self.ptr_touched.resize(c, 0);
                }
            }
        }
    }
}

pub(super) fn scan_m2_meta(sc: &V7Scratch, fns: &[(u32, u32)], bound: usize) -> M2Meta {
    let ni = sc.out_meta[2] as usize;
    let mbound = bound + 1;
    let mut m = M2Meta {
        bound: mbound, glsl_id: 0, has_group_dec: sc.out_meta[4] != 0,
        ptr_sc: vec![NONE_U32; mbound], var_sc: vec![NONE_U32; mbound], bad_vars: vec![0; mbound],
        i32_tys: vec![false; mbound], narrow_u_tys: vec![false; mbound],
        const_u32_ty: vec![0; mbound], const_u32_val: vec![0; mbound], const_ok: vec![0; mbound],
        sb_readonly: false, psb_readonly: false,
    };
    for i in 0..ni {
        let (op, at, len) = (sc.inst_op[i], sc.inst_at[i] as usize, sc.inst_len[i] as usize);
        if op == OP_FUNCTION { break; }
        let o = &sc.words[at + 1..at + len];
        match op {
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 && (o[0] as usize) < mbound => {
                let id = o[0] as usize;
                if o[1] == Decoration::Coherent as u32 || o[1] == Decoration::Volatile as u32 { m.bad_vars[id] = 1; }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING => {}
            74 | 75 => m.has_group_dec = true,
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && (o[0] as usize) < mbound => m.i32_tys[o[0] as usize] = true,
            OP_TYPE_INT if o.len() == 3 && o[1] < 32 && o[2] == 0 && (o[0] as usize) < mbound => m.narrow_u_tys[o[0] as usize] = true,
            OP_TYPE_POINTER if o.len() >= 3 && (o[0] as usize) < mbound => m.ptr_sc[o[0] as usize] = o[1],
            OP_VARIABLE if o.len() >= 3 && (o[1] as usize) < mbound => m.var_sc[o[1] as usize] = o[2],
            OP_CONSTANT if o.len() == 3 && (o[0] as usize) < mbound && (o[1] as usize) < mbound && m.i32_tys[o[0] as usize] => {
                m.const_u32_ty[o[1] as usize] = o[0];
                m.const_u32_val[o[1] as usize] = o[2];
                m.const_ok[o[1] as usize] = 1;
            }
            _ => {}
        }
    }
    compute_readonly(sc, fns, &mut m);
    m
}

#[inline]
fn is_local_sc(sc: u32) -> bool {
    sc == StorageClass::Private as u32 || sc == StorageClass::Function as u32
        || sc == StorageClass::Output as u32 || sc == StorageClass::Workgroup as u32
}

fn compute_readonly(sc: &V7Scratch, fns: &[(u32, u32)], meta: &mut M2Meta) {
    let mut ptr_ty = vec![0u32; meta.bound];
    let ni = sc.out_meta[2] as usize;
    for i in 0..ni {
        if let Some(id) = inst_def_id_flat(sc, i) && (id as usize) < meta.bound {
            let at = sc.inst_at[i] as usize;
            let len = sc.inst_len[i] as usize;
            if len >= 2 { ptr_ty[id as usize] = sc.words[at + 1]; }
        }
    }
    let mut defined_funcs = vec![false; meta.bound];
    for &(fs, _) in fns {
        let at = sc.inst_at[fs as usize] as usize;
        if sc.inst_len[fs as usize] >= 3 {
            let fid = sc.words[at + 2] as usize;
            if fid < meta.bound { defined_funcs[fid] = true; }
        }
    }
    let (mut sb_ok, mut psb_ok) = (true, true);
    let sc_of = |ptr: u32| -> Option<u32> {
        let t = *ptr_ty.get(ptr as usize)? as usize;
        let s = *meta.ptr_sc.get(t)?;
        (s != NONE_U32).then_some(s)
    };
    let mark = |s: Option<u32>, sb: &mut bool, psb: &mut bool| match s {
        Some(x) if is_local_sc(x) => {}
        Some(x) if x == StorageClass::PhysicalStorageBuffer as u32 => *psb = false,
        Some(x) if x == StorageClass::StorageBuffer as u32 => *sb = false,
        _ => { *sb = false; *psb = false; }
    };
    'outer: for &(fs, fe) in fns {
        for i in fs as usize..=fe as usize {
            let (op, at, len) = (sc.inst_op[i], sc.inst_at[i] as usize, sc.inst_len[i] as usize);
            let o = &sc.words[at + 1..at + len];
            match op {
                OP_STORE | OP_COPY_MEM | OP_COPY_MEM_SIZED => mark(o.first().copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                227..=242 => mark(o.get(2).copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                    let sem = if op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
                    let ok = sem.is_some_and(|&id| (id as usize) < meta.bound && meta.const_u32_ty[id as usize] != 0 && (meta.const_u32_val[id as usize] & MEM_UNSAFE_SEMANTICS) == 0);
                    if !ok { sb_ok = false; psb_ok = false; }
                }
                OP_FUNCTION_CALL if !o.get(2).is_some_and(|&c| (c as usize) < meta.bound && defined_funcs[c as usize]) => { sb_ok = false; psb_ok = false; }
                _ => {}
            }
            if !sb_ok && !psb_ok { break 'outer; }
        }
    }
    meta.sb_readonly = sb_ok;
    meta.psb_readonly = psb_ok;
}

#[inline]
pub(super) fn is_unsafe_load(iw: &[u32], bad_ptrs: &[u8]) -> bool {
    iw.len() < 4 || (iw[3] as usize) >= bad_ptrs.len() || bad_ptrs[iw[3] as usize] != 0
        || iw.get(4).is_some_and(|&m| (m & MEM_ACCESS_UNSAFE) != 0)
}
