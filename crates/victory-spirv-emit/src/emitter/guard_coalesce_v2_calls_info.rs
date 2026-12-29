//! Module metadata, callee purity, and alias/write-barrier queries for
//! `guard_coalesce_v2_calls`.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, Inst, OP_DECORATE, OP_FUNCTION, OP_LABEL, OP_NAME, def_id, ops_of,
};

pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
const ATOMICS: std::ops::RangeInclusive<u32> = 227..=242;

const SC_FUNCTION: u32 = StorageClass::Function as u32;
const SC_PRIVATE: u32 = StorageClass::Private as u32;
pub(super) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
pub(super) const SC_PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;

pub(super) const DISALLOWED_LOAD_BITS: u32 = memory_access::VOLATILE
    | memory_access::ACQUIRE
    | memory_access::ACQUIRE_RELEASE
    | memory_access::MAKE_POINTER_AVAILABLE
    | memory_access::NON_PRIVATE_POINTER;

pub(super) struct ModInfo {
    pub(super) ptr_sc: HashMap<u32, u32>,
    pub(super) val_ty: HashMap<u32, u32>,
    pub(super) non_writable: HashSet<u32>,
    pub(super) glsl_id: u32,
    pub(super) pure_fns: HashMap<u32, FnPurity>,
    pub(super) names: HashMap<u32, String>,
    pub(super) decorated: HashSet<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct FnPurity {
    pub(super) reads_private: bool,
    pub(super) reads_psb_or_sb: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct WriteMask {
    pub(super) psb: bool,
    pub(super) priv_var: bool,
}

impl WriteMask {
    pub(super) fn blocks_call(self, p: FnPurity) -> bool {
        (p.reads_psb_or_sb && self.psb) || (p.reads_private && self.priv_var)
    }
}

fn decode_name(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        for b in word.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn scan_mod_info(w: &[u32], insts: &[Inst], fns: &[(usize, usize)]) -> ModInfo {
    let mut ptr_sc = HashMap::new();
    let mut val_ty = HashMap::new();
    let mut non_writable = HashSet::new();
    let mut decorated = HashSet::new();
    let mut names = HashMap::new();
    let mut glsl_id = 0u32;
    let non_w = Decoration::NonWritable as u32;

    for &ins in insts {
        let o = ops_of(w, ins);
        match ins.op {
            OP_EXT_INST_IMPORT if o.len() == 5 => {
                if o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0
                {
                    glsl_id = o[0];
                }
            }
            OP_TYPE_POINTER if o.len() >= 2 => {
                ptr_sc.insert(o[0], o[1]);
            }
            OP_DECORATE if o.len() >= 2 => {
                decorated.insert(o[0]);
                if o[1] == non_w {
                    non_writable.insert(o[0]);
                }
            }
            OP_NAME if o.len() >= 2 => {
                names.insert(o[0], decode_name(&o[1..]));
            }
            OP_VARIABLE if o.len() >= 2 => {
                val_ty.insert(o[1], o[0]);
            }
            OP_FUNCTION => break,
            _ => {}
        }
    }
    for &ins in insts {
        if ins.op != OP_TYPE_POINTER
            && ins.op != OP_VARIABLE
            && let Some(id) = def_id(w, ins)
            && let Some(&ty) = ops_of(w, ins).first()
            && ins.op != OP_LABEL
        {
            val_ty.insert(id, ty);
        }
    }

    let pure_fns = compute_pure_fns(w, insts, fns, &ptr_sc, &val_ty, glsl_id);
    ModInfo { ptr_sc, val_ty, non_writable, glsl_id, pure_fns, names, decorated }
}

pub(super) fn ptr_storage_class(
    info_sc: &HashMap<u32, u32>,
    val_ty: &HashMap<u32, u32>,
    ptr: u32,
) -> Option<u32> {
    let ty = val_ty.get(&ptr)?;
    info_sc.get(ty).copied()
}

fn compute_pure_fns(
    w: &[u32],
    insts: &[Inst],
    fns: &[(usize, usize)],
    ptr_sc: &HashMap<u32, u32>,
    val_ty: &HashMap<u32, u32>,
    glsl_id: u32,
) -> HashMap<u32, FnPurity> {
    let mut local_ok: HashMap<u32, bool> = HashMap::new();
    let mut local_priv: HashMap<u32, bool> = HashMap::new();
    let mut local_mem: HashMap<u32, bool> = HashMap::new();
    let mut callees: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(fs, fe) in fns {
        let fid = ops_of(w, insts[fs])[1];
        let (mut ok, mut rp, mut rm) = (true, false, false);
        let mut calls = Vec::new();
        for &ins in &insts[fs + 1..fe] {
            let o = ops_of(w, ins);
            match ins.op {
                OP_STORE if !o.is_empty() => match ptr_storage_class(ptr_sc, val_ty, o[0]) {
                    Some(SC_FUNCTION) => {}
                    _ => ok = false,
                },
                OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE
                | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => ok = false,
                op if ATOMICS.contains(&op) => ok = false,
                207..=215 | 333..=366 | 98 | 103..=107 => ok = false,
                OP_EXT_INST if o.len() >= 4 && o[2] == glsl_id && matches!(o[3], 35 | 51) => {
                    ok = false;
                }
                OP_LOAD if o.len() >= 3 => {
                    let bits = if o.len() >= 4 { o[3] } else { 0 };
                    if bits & DISALLOWED_LOAD_BITS != 0 {
                        ok = false;
                    }
                    match ptr_storage_class(ptr_sc, val_ty, o[2]) {
                        Some(SC_PRIVATE) => rp = true,
                        Some(SC_PHYSICAL | SC_STORAGE_BUFFER) => rm = true,
                        Some(SC_FUNCTION) => {}
                        _ => ok = false,
                    }
                }
                OP_CALL if o.len() >= 3 => calls.push(o[2]),
                _ => {}
            }
        }
        local_ok.insert(fid, ok);
        local_priv.insert(fid, rp);
        local_mem.insert(fid, rm);
        callees.insert(fid, calls);
    }
    let mut changed = true;
    while changed {
        changed = false;
        let ids: Vec<u32> = local_ok.keys().copied().collect();
        for fid in ids {
            if !local_ok[&fid] {
                continue;
            }
            let (mut rp, mut rm) = (local_priv[&fid], local_mem[&fid]);
            for &c in &callees[&fid] {
                if !local_ok.get(&c).copied().unwrap_or(false) {
                    local_ok.insert(fid, false);
                    changed = true;
                    break;
                }
                rp |= local_priv.get(&c).copied().unwrap_or(false);
                rm |= local_mem.get(&c).copied().unwrap_or(false);
            }
            if local_ok[&fid] && (rp != local_priv[&fid] || rm != local_mem[&fid]) {
                local_priv.insert(fid, rp);
                local_mem.insert(fid, rm);
                changed = true;
            }
        }
    }
    let mut out = HashMap::new();
    for (&fid, &ok) in &local_ok {
        if ok {
            out.insert(
                fid,
                FnPurity { reads_private: local_priv[&fid], reads_psb_or_sb: local_mem[&fid] },
            );
        }
    }
    out
}

pub(super) fn inst_write_mask(w: &[u32], ins: Inst, info: &ModInfo) -> WriteMask {
    let o = ops_of(w, ins);
    match ins.op {
        OP_STORE if !o.is_empty() => match ptr_storage_class(&info.ptr_sc, &info.val_ty, o[0]) {
            Some(SC_FUNCTION) => WriteMask::default(),
            Some(SC_PRIVATE) => WriteMask { psb: false, priv_var: true },
            _ => WriteMask { psb: true, priv_var: false },
        },
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE
        | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => WriteMask { psb: true, priv_var: true },
        op if ATOMICS.contains(&op) => WriteMask { psb: true, priv_var: true },
        OP_EXT_INST if o.len() >= 4 && o[2] == info.glsl_id && matches!(o[3], 35 | 51) => {
            WriteMask { psb: true, priv_var: true }
        }
        OP_CALL if o.len() >= 3 => {
            if info.pure_fns.contains_key(&o[2]) {
                WriteMask::default()
            } else {
                WriteMask { psb: true, priv_var: true }
            }
        }
        _ => WriteMask::default(),
    }
}

/// Returns `true` if any reachable path from `d` (after `d_pos`) to `u` (before `u_pos`),
/// including loop back-edges returning to `u`, contains a write matching `blocks`.
#[allow(clippy::too_many_arguments)]
pub(super) fn has_write_between(
    w: &[u32],
    insts: &[Inst],
    cfg: &FnCfg,
    preds: &[Vec<usize>],
    blk_writes: &[WriteMask],
    info: &ModInfo,
    d: usize,
    d_pos: usize,
    u: usize,
    u_pos: usize,
    blocks: impl Fn(WriteMask) -> bool,
) -> bool {
    if d == u {
        return insts[d_pos + 1..u_pos].iter().any(|&ins| blocks(inst_write_mask(w, ins, info)));
    }
    let (_, _, de) = cfg.blocks[d];
    if insts[d_pos + 1..de].iter().any(|&ins| blocks(inst_write_mask(w, ins, info))) {
        return true;
    }
    let (_, us, _) = cfg.blocks[u];
    if insts[us + 1..u_pos].iter().any(|&ins| blocks(inst_write_mask(w, ins, info))) {
        return true;
    }
    let mut seen = vec![false; cfg.blocks.len()];
    let mut q = VecDeque::new();
    for &p in &preds[u] {
        if !cfg.reachable[p] || p == d {
            continue;
        }
        if !seen[p] {
            seen[p] = true;
            q.push_back(p);
        }
    }
    while let Some(b) = q.pop_front() {
        if b == u {
            let (_, _, ue) = cfg.blocks[u];
            if insts[u_pos..ue].iter().any(|&ins| blocks(inst_write_mask(w, ins, info))) {
                return true;
            }
        } else if blocks(blk_writes[b]) {
            return true;
        }
        for &p in &preds[b] {
            if !cfg.reachable[p] || p == d || seen[p] {
                continue;
            }
            seen[p] = true;
            q.push_back(p);
        }
    }
    false
}
