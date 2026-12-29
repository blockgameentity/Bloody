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

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::memory_access;
use victory_spirv::ops::Op;

use super::guard_coalesce_v2_calls_info::{
    DISALLOWED_LOAD_BITS, ModInfo, OP_CALL, OP_LOAD, OP_VARIABLE, SC_PHYSICAL, SC_STORAGE_BUFFER,
    WriteMask, has_write_between, inst_write_mask, ptr_storage_class, scan_mod_info,
};
use super::guard_spv::{
    Inst, OP_FUNCTION, OP_LABEL, build_cfg, def_id, find_functions, ops_of, rewrite_values,
    to_bytes, to_words,
};

const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;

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

fn is_guard_helper_name(name: &str) -> bool {
    name.starts_with("resolve_table_")
        || name.starts_with("ptr_check_root_reach")
        || name.starts_with("ptr_check_reach")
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
                        let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
                        AddrKey::PsbAdd(lo, hi)
                    } else {
                        AddrKey::PsbAddr(a)
                    };
                    addr_keys.insert(o[1], key);
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                    if o.len() >= 3 && is_non_writable_sb_root(o[2], &info, &sb_vars) =>
                {
                    addr_keys.insert(o[1], AddrKey::SbChain(o[2], o[3..].to_vec()));
                }
                _ => {}
            }
        }

        // Dominator-tree DFS with scoped undo stacks.
        let mut seen_calls: HashMap<CallKey, Vec<(usize, usize, u32)>> = HashMap::new();
        let mut seen_loads: HashMap<LoadKey, Vec<(usize, usize, u32)>> = HashMap::new();
        type CallLoadUndo = (Vec<CallKey>, Vec<LoadKey>);
        let mut stack: Vec<(usize, Option<CallLoadUndo>)> = vec![(0, None)];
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
