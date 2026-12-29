//! Alias-safe dominating deduplication of immutable guard helper calls and repeated
//! `PhysicalStorageBuffer` / `NonWritable` `StorageBuffer` loads for
//! `VICTORY_GUARD_COALESCE_V2`.
//!
//! Safety rules:
//! - A callee is treated as immutable-read-only only when its body contains no writes to
//!   non-`Function` memory, no atomics, no barriers, no image writes, and no calls to
//!   impure callees.
//! - A dominating call or `OpLoad` in block `d` may stand for a duplicate in block `u`
//!   only when NO reachable path from `d` to `u` (including loop back-edges around `u`)
//!   contains a memory write, atomic, barrier, image write, or impure call.
//! - `Volatile`, `Acquire`, `MakePointerAvailable`, and `NonPrivatePointer` loads are
//!   never deduplicated.
//! - Every cross-block reuse is gated by the caller's peak-live-dwords ceiling.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, Inst, OP_CONSTANT, OP_DECORATE, OP_FUNCTION, OP_LABEL, OP_NAME, build_cfg, def_id,
    find_functions, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
const ATOMICS: std::ops::RangeInclusive<u32> = 227..=242;

const SC_FUNCTION: u32 = StorageClass::Function as u32;
const SC_PRIVATE: u32 = StorageClass::Private as u32;
const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
const SC_PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;

const DISALLOWED_LOAD_BITS: u32 = memory_access::VOLATILE
    | memory_access::ACQUIRE
    | memory_access::ACQUIRE_RELEASE
    | memory_access::MAKE_POINTER_AVAILABLE
    | memory_access::NON_PRIVATE_POINTER;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CallLoadStats {
    pub(super) calls_deduped: usize,
    pub(super) psb_loads_deduped: usize,
    pub(super) sb_loads_deduped: usize,
}

impl CallLoadStats {
    pub(super) fn total(self) -> usize {
        self.calls_deduped + self.psb_loads_deduped + self.sb_loads_deduped
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum AddrKey {
    /// Exact SSA pointer ID.
    Ptr(u32),
    /// `OpConvertUToPtr(addr)` where `addr` is an exact u64 ID.
    PsbAddr(u32),
    /// `OpConvertUToPtr(OpIAdd %u64 %a %b)` with commutative operand order.
    PsbAdd(u32, u32),
    /// `OpAccessChain` / `OpInBoundsAccessChain` into a `NonWritable` `StorageBuffer`.
    SbChain(u32, Vec<u32>),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LoadKey {
    ty: u32,
    mem_op: u32,
    align: u32,
    addr: AddrKey,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct CallKey {
    ty: u32,
    callee: u32,
    args: Vec<u32>,
}

struct ModInfo {
    ptr_sc: HashMap<u32, u32>,
    val_ty: HashMap<u32, u32>,
    non_writable: HashSet<u32>,
    const_u64: HashSet<u32>,
    glsl_id: u32,
    /// Functions that only read memory (no PSB/SB/Workgroup/Image/Output writes, atomics, barriers).
    /// Split into: `reads_private` (if it reads `Private` globals, caller `Private` stores also block).
    pure_fns: HashMap<u32, FnPurity>,
    names: HashMap<u32, String>,
    decorated: HashSet<u32>,
}

#[derive(Clone, Copy)]
struct FnPurity {
    reads_private: bool,
    reads_psb_or_sb: bool,
}

#[derive(Clone, Copy, Default)]
struct WriteMask {
    psb: bool,
    priv_var: bool,
}

impl WriteMask {
    fn any(self) -> bool {
        self.psb || self.priv_var
    }
    fn blocks_call(self, p: FnPurity) -> bool {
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

fn scan_mod_info(w: &[u32], insts: &[Inst], fns: &[(usize, usize)]) -> ModInfo {
    let mut ptr_sc = HashMap::new();
    let mut val_ty = HashMap::new();
    let mut non_writable = HashSet::new();
    let mut decorated = HashSet::new();
    let mut const_u64 = HashSet::new();
    let mut names = HashMap::new();
    let mut glsl_id = 0u32;
    let mut u64_ty = 0u32;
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
            x if x == Op::TypeInt as u32 && o.len() == 3 && o[1] == 64 && o[2] == 0 => {
                u64_ty = o[0];
            }
            OP_CONSTANT if o.len() == 4 && o[0] == u64_ty => {
                const_u64.insert(o[1]);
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
        if ins.op != OP_TYPE_POINTER && ins.op != OP_VARIABLE
            && let Some(id) = def_id(w, ins)
            && let Some(&ty) = ops_of(w, ins).first()
            && ins.op != OP_LABEL
        {
            val_ty.insert(id, ty);
        }
    }

    let pure_fns = compute_pure_fns(w, insts, fns, &ptr_sc, &val_ty, glsl_id);
    ModInfo { ptr_sc, val_ty, non_writable, const_u64, glsl_id, pure_fns, names, decorated }
}

fn ptr_storage_class(info_sc: &HashMap<u32, u32>, val_ty: &HashMap<u32, u32>, ptr: u32) -> Option<u32> {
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
    // Pass 1: local effects per function.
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
                // Group ops depend on active lanes; derivatives depend on quad control flow;
                // image reads/queries could observe image writes.
                207..=215 | 333..=366 | 98 | 103..=107 => ok = false,
                OP_EXT_INST if o.len() >= 4 && o[2] == glsl_id && matches!(o[3], 35 | 51) => {
                    // Modf/Frexp write through a pointer.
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
    // Fixed-point propagation.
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
            out.insert(fid, FnPurity { reads_private: local_priv[&fid], reads_psb_or_sb: local_mem[&fid] });
        }
    }
    out
}

fn is_guard_helper_name(name: &str) -> bool {
    name.starts_with("resolve_table_")
        || name.starts_with("ptr_check_root_reach")
        || name.starts_with("ptr_check_reach")
}

fn inst_write_mask(w: &[u32], ins: Inst, info: &ModInfo) -> WriteMask {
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
fn has_write_between(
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
    // Check if any block on a path from `d` to `preds[u]` writes memory (stopping at `d`).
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
            // `u` lies inside a loop reachable from `d`: also check the tail of `u`.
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

fn is_non_writable_sb_root(root: u32, info: &ModInfo, vars: &HashSet<u32>) -> bool {
    vars.contains(&root) && info.non_writable.contains(&root)
}

/// Runs alias-safe dominating deduplication of immutable guard helper calls and repeated
/// `PhysicalStorageBuffer` / `NonWritable` `StorageBuffer` loads.
/// Returns `None` when nothing changed.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CallLoadStats)> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let info = scan_mod_info(&w, &insts, &fns);
    let mut sb_vars = HashSet::new();
    for &ins in &insts {
        if ins.op == OP_VARIABLE {
            let o = ops_of(&w, ins);
            if o.len() >= 3 && o[2] == SC_STORAGE_BUFFER {
                sb_vars.insert(o[1]);
            }
        } else if ins.op == OP_FUNCTION {
            break;
        }
    }
    let mut stats = CallLoadStats::default();
    let mut remove: HashSet<usize> = HashSet::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();

    for &(fs, fe) in &fns {
        let Some(cfg) = build_cfg(&w, &insts, fs, fe) else { continue };
        let n = cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for (u, succs) in cfg.succs.iter().enumerate() {
            if cfg.reachable[u] {
                for &v in succs {
                    if cfg.reachable[v] {
                        preds[v].push(u);
                    }
                }
            }
        }
        let blk_writes: Vec<WriteMask> = cfg
            .blocks
            .iter()
            .map(|&(_, bs, be)| {
                let mut m = WriteMask::default();
                for &ins in &insts[bs + 1..be] {
                    let wm = inst_write_mask(&w, ins, &info);
                    m.psb |= wm.psb;
                    m.priv_var |= wm.priv_var;
                }
                m
            })
            .collect();

        // Map pointer-building instructions inside this function for canonical address keys.
        let mut addr_keys: HashMap<u32, AddrKey> = HashMap::new();
        let mut defs: HashMap<u32, Inst> = HashMap::new();
        for &ins in &insts[fs + 1..fe] {
            if let Some(id) = def_id(&w, ins) {
                defs.insert(id, ins);
            }
        }
        for &ins in &insts[fs + 1..fe] {
            let o = ops_of(&w, ins);
            match ins.op {
                OP_CONVERT_U_TO_PTR if o.len() == 3 && info.ptr_sc.get(&o[0]) == Some(&SC_PHYSICAL) => {
                    let a = o[2];
                    let key = if let Some(&def) = defs.get(&a)
                        && def.op == OP_IADD
                        && ops_of(&w, def).len() == 4
                    {
                        let d_o = ops_of(&w, def);
                        let (x, y) = (d_o[2], d_o[3]);
                        // Normalize commutative `OpIAdd %u64 %x %y` (skipping non-const pairs? both are fine!).
                        let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
                        let _ = &info.const_u64;
                        AddrKey::PsbAdd(lo, hi)
                    } else {
                        AddrKey::PsbAddr(a)
                    };
                    addr_keys.insert(o[1], key);
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if o.len() >= 3 => {
                    if is_non_writable_sb_root(o[2], &info, &sb_vars) {
                        addr_keys.insert(o[1], AddrKey::SbChain(o[2], o[3..].to_vec()));
                    }
                }
                _ => {}
            }
        }

        // Dominator-tree DFS with scoped undo stacks.
        let mut seen_calls: HashMap<CallKey, Vec<(usize, usize, u32)>> = HashMap::new();
        let mut seen_loads: HashMap<LoadKey, Vec<(usize, usize, u32)>> = HashMap::new();
        let mut stack: Vec<(usize, Option<(Vec<CallKey>, Vec<LoadKey>)>)> = vec![(0, None)];
        while let Some((bi, exit)) = stack.pop() {
            if let Some((uc, ul)) = exit {
                for k in uc.into_iter().rev() {
                    if let Some(v) = seen_calls.get_mut(&k) {
                        v.pop();
                    }
                }
                for k in ul.into_iter().rev() {
                    if let Some(v) = seen_loads.get_mut(&k) {
                        v.pop();
                    }
                }
                continue;
            }
            let (mut uc, mut ul) = (Vec::new(), Vec::new());
            let (_, bs, be) = cfg.blocks[bi];
            for at in bs + 1..be {
                let ins = insts[at];
                let o = ops_of(&w, ins);
                match ins.op {
                    OP_CALL if o.len() >= 3 => {
                        let (ty, res, callee) = (o[0], o[1], o[2]);
                        if info.decorated.contains(&res) {
                            continue;
                        }
                        let Some(&purity) = info.pure_fns.get(&callee) else { continue };
                        let Some(name) = info.names.get(&callee) else { continue };
                        if !is_guard_helper_name(name) {
                            continue;
                        }
                        let args: Vec<u32> = o[3..].iter().map(|&a| resolve(&alias, a)).collect();
                        let key = CallKey { ty, callee, args };
                        let found = seen_calls.get(&key).and_then(|v| {
                            v.iter().rev().find(|&&(db, dp, _)| {
                                !has_write_between(&w, &insts, &cfg, &preds, &blk_writes, &info, db, dp, bi, at, |wm| {
                                    wm.blocks_call(purity)
                                })
                            })
                        });
                        if let Some(&(_, _, prev)) = found {
                            remove.insert(at);
                            alias.insert(res, prev);
                            stats.calls_deduped += 1;
                        } else {
                            seen_calls.entry(key.clone()).or_default().push((bi, at, res));
                            uc.push(key);
                        }
                    }
                    OP_LOAD if o.len() >= 3 => {
                        let (ty, res, ptr) = (o[0], o[1], o[2]);
                        if info.decorated.contains(&res) {
                            continue;
                        }
                        let mem_op = if o.len() >= 4 { o[3] } else { 0 };
                        if mem_op & DISALLOWED_LOAD_BITS != 0 {
                            continue;
                        }
                        let align = if o.len() >= 5 && (mem_op & memory_access::ALIGNED != 0) { o[4] } else { 0 };
                        let sc = ptr_storage_class(&info.ptr_sc, &info.val_ty, ptr);
                        let (addr, is_psb) = match sc {
                            Some(SC_PHYSICAL) => {
                                let k = addr_keys.get(&ptr).cloned().unwrap_or(AddrKey::Ptr(ptr));
                                let k = match k {
                                    AddrKey::PsbAddr(a) => AddrKey::PsbAddr(resolve(&alias, a)),
                                    AddrKey::PsbAdd(a, b) => {
                                        let (ra, rb) = (resolve(&alias, a), resolve(&alias, b));
                                        AddrKey::PsbAdd(ra.min(rb), ra.max(rb))
                                    }
                                    other => other,
                                };
                                (k, true)
                            }
                            Some(SC_STORAGE_BUFFER) => {
                                let Some(AddrKey::SbChain(root, idxs)) = addr_keys.get(&ptr) else { continue };
                                let r_idxs = idxs.iter().map(|&i| resolve(&alias, i)).collect();
                                (AddrKey::SbChain(*root, r_idxs), false)
                            }
                            _ => continue,
                        };
                        let key = LoadKey { ty, mem_op, align, addr };
                        let found = seen_loads.get(&key).and_then(|v| {
                            v.iter().rev().find(|&&(db, dp, _)| {
                                !is_psb
                                    || !has_write_between(
                                        &w,
                                        &insts,
                                        &cfg,
                                        &preds,
                                        &blk_writes,
                                        &info,
                                        db,
                                        dp,
                                        bi,
                                        at,
                                        |wm| wm.psb,
                                    )
                            })
                        });
                        if let Some(&(_, _, prev)) = found {
                            remove.insert(at);
                            alias.insert(res, prev);
                            if is_psb {
                                stats.psb_loads_deduped += 1;
                            } else {
                                stats.sb_loads_deduped += 1;
                            }
                        } else {
                            seen_loads.entry(key.clone()).or_default().push((bi, at, res));
                            ul.push(key);
                        }
                    }
                    _ => {}
                }
            }
            stack.push((bi, Some((uc, ul))));
            for &ch in &cfg.children[bi] {
                stack.push((ch, None));
            }
        }
    }

    if stats.total() == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (at, &ins) in insts.iter().enumerate() {
        if !remove.contains(&at) {
            out.extend_from_slice(&w[ins.at..ins.at + ins.len]);
        }
    }
    let (_, new_insts) = to_words(&to_bytes(&out))?;
    let mut in_fn = false;
    for ins in new_insts {
        if ins.op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn || ins.op == OP_LABEL {
            continue;
        }
        rewrite_values(ins.op, &mut out[ins.at + 1..ins.at + ins.len], |id| resolve(&alias, id))
            .then_some(())?;
    }
    Some((to_bytes(&out), stats))
}

#[inline]
fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut steps = 0;
    while let Some(&n) = alias.get(&id) {
        if n == id || steps >= 1024 {
            break;
        }
        id = n;
        steps += 1;
    }
    id
}
