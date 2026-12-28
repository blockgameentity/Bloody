//! `VICTORY_RESOLVE_HOIST=1` (default off; keyed in both shader caches): systemic hoisting and
//! cleanup for `ptr_check_root_reach` and flattened `resolve_batch` descriptors.
//!
//! 1. [`hoist_root_reach`] (before inlining and GVN): hoists duplicate constant-slot
//!    `ptr_check_root_reach(slot)` calls to the loop-exited dominator LCA when no store to any
//!    `Private` variable read transitively by the helper can run after the insertion point.
//! 2. Cross-group reuse in [`super::resolve_batch`] / [`super::resolve_batch_flat`]: keeps emitted
//!    instructions across dominating groups so `resolve_table_view_root` reuses identical root
//!    loads, descriptor loads, decode, and flat-table checks emitted by `resolve_table_bounds_root`.
//! 3. [`post_batch`] (right after `resolve_batch::apply`): runs
//!    [`super::resolve_hoist_post::hoist_root_loads`],
//!    [`super::resolve_hoist_post::fold_const_u64_ops`], `private_promote`, `late_gvn` (with
//!    `OpUMulExtended`), and `guard_coalesce::pure_dce`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::gvn::Roles;
use super::guard_spv::{
    FnCfg, Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_LABEL, OP_LOOP_MERGE, OP_NAME, OP_SWITCH, OP_TYPE_INT, build_cfg,
    def_id, encode, find_functions, lca, merge_insert_pos, ops_of, rewrite_values, to_bytes,
    to_words,
};

pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
const ATOMICS: std::ops::RangeInclusive<u32> = 227..=242;

const SC_PRIVATE: u32 = StorageClass::Private as u32;
pub(super) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces `VICTORY_RESOLVE_HOIST` on the current thread (`None`: read env). Tests only.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

/// Whether `VICTORY_RESOLVE_HOIST` is enabled (default off; `=1` enables).
pub(crate) fn enabled() -> bool {
    FORCE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| std::env::var("VICTORY_RESOLVE_HOIST").is_ok_and(|v| v.trim() == "1"))
}

/// Hoists duplicate constant-slot `ptr_check_root_reach(slot)` calls before inlining and GVN.
pub(crate) fn hoist_root_reach(spirv: &mut Vec<u8>, roles: &Roles) {
    if !enabled() {
        return;
    }
    if let Some(out) = hoist_root_reach_run(spirv, roles) {
        *spirv = out;
    }
}

/// Runs post-`resolve_batch` cleanup passes when `VICTORY_RESOLVE_HOIST=1`.
pub(crate) fn post_batch(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = super::resolve_hoist_post::hoist_root_loads(spirv) {
        *spirv = out;
    }
    if let Some(out) = super::resolve_hoist_post::fold_const_u64_ops(spirv) {
        *spirv = out;
    }
    super::private_promote::apply(spirv);
    super::late_gvn::apply(spirv);
    if let Some(out) = super::guard_coalesce::pure_dce(spirv) {
        *spirv = out;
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

pub(super) fn loop_headers_by_block(w: &[u32], insts: &[Inst], cfg: &FnCfg) -> Vec<Vec<usize>> {
    let labels: HashMap<u32, usize> = cfg.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut loops = vec![Vec::new(); cfg.blocks.len()];
    for (k, &(_, from, to)) in cfg.blocks.iter().enumerate() {
        if !cfg.reachable[k] {
            continue;
        }
        let Some(&m) = insts[from..to].iter().find(|i| i.op == OP_LOOP_MERGE) else { continue };
        let Some(&after) = labels.get(&ops_of(w, m)[0]) else { continue };
        for (b, around) in loops.iter_mut().enumerate() {
            if cfg.reachable[b] && lca(cfg, k, b) == k && !(cfg.reachable[after] && lca(cfg, after, b) == after) {
                around.push(k);
            }
        }
    }
    loops
}

pub(super) fn exit_loops(cfg: &FnCfg, loops: &[Vec<usize>], mut blk: usize) -> usize {
    while !loops[blk].is_empty() && cfg.idom[blk] != blk {
        blk = cfg.idom[blk];
    }
    blk
}

fn reachable_from(cfg: &FnCfg, start: usize) -> Vec<bool> {
    let mut vis = vec![false; cfg.blocks.len()];
    let mut q = VecDeque::new();
    if cfg.reachable[start] {
        vis[start] = true;
        q.push_back(start);
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !vis[v] {
                vis[v] = true;
                q.push_back(v);
            }
        }
    }
    vis
}

pub(super) fn first_non_phi(insts: &[Inst], bs: usize, be: usize) -> usize {
    let mut pos = bs + 1;
    while pos < be && insts[pos].op == OP_PHI {
        pos += 1;
    }
    pos
}

pub(super) fn has_storage_buffer_write(w: &[u32], insts: &[Inst]) -> bool {
    let mut ssbo_ptrs: HashSet<u32> = HashSet::new();
    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    for &i in insts {
        let o = ops_of(w, i);
        if i.op == OP_TYPE_POINTER && o.len() >= 2 {
            ptr_class.insert(o[0], o[1]);
        } else if let Some(id) = def_id(w, i)
            && let Some(&ty) = o.first()
            && ptr_class.get(&ty).copied() == Some(SC_STORAGE_BUFFER)
        {
            ssbo_ptrs.insert(id);
        }
    }
    insts.iter().any(|&i| {
        let o = ops_of(w, i);
        (i.op == OP_STORE && o.first().is_some_and(|p| ssbo_ptrs.contains(p)))
            || (i.op == OP_COPY_MEMORY && o.first().is_some_and(|p| ssbo_ptrs.contains(p)))
            || (i.op == OP_COPY_MEMORY_SIZED && o.first().is_some_and(|p| ssbo_ptrs.contains(p)))
            || (ATOMICS.contains(&i.op) && o.get(2).is_some_and(|p| ssbo_ptrs.contains(p)))
    })
}

pub(super) fn block_of_inst(cfg: &FnCfg, n: usize) -> Vec<usize> {
    let mut out = vec![usize::MAX; n];
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
        out[bs..be].fill(k);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rewrite_module(
    w: &[u32],
    insts: &[Inst],
    bound: u32,
    new_consts: &[Vec<u32>],
    first_fn: usize,
    remove: &HashSet<usize>,
    insert_before: &BTreeMap<usize, Vec<Vec<u32>>>,
    rename: &HashMap<u32, u32>,
) -> Vec<u8> {
    let map_id = |mut id: u32| {
        for _ in 0..64 {
            let Some(&next) = rename.get(&id) else { break };
            if next == id {
                break;
            }
            id = next;
        }
        id
    };
    let mut out = Vec::with_capacity(w.len() + 64);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == first_fn {
            for c in new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(extras) = insert_before.get(&idx) {
            for e in extras {
                out.extend_from_slice(e);
            }
        }
        if remove.contains(&idx) {
            continue;
        }
        if matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
            && ops_of(w, i).first().is_some_and(|id| rename.contains_key(id))
        {
            continue;
        }
        let mut words = w[i.at..i.at + i.len].to_vec();
        if idx >= first_fn && !matches!(i.op, OP_LABEL | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH) {
            let _ = rewrite_values(i.op, &mut words[1..], map_id);
        } else if idx >= first_fn && matches!(i.op, OP_BRANCH_CONDITIONAL | OP_SWITCH) && words.len() >= 2 {
            words[1] = map_id(words[1]);
        }
        out.extend_from_slice(&words);
    }
    to_bytes(&out)
}

/// Core implementation of [`hoist_root_reach`].
pub(super) fn hoist_root_reach_run(bytes: &[u8], roles: &Roles) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    let (efs, efe) = *fns.first()?;
    let first_fn = fns[0].0;

    let mut reach_fn = 0u32;
    let mut u32_ty = 0u32;
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut priv_vars: HashSet<u32> = HashSet::new();
    let mut decorated: HashSet<u32> = HashSet::new();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_NAME if o.len() >= 2 && decode_name(&o[1..]) == "ptr_check_root_reach" => reach_fn = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_CONSTANT if o.len() == 3 && o[0] == u32_ty => _ = const_u32.insert(o[1], o[2]),
            OP_VARIABLE if o.len() >= 3 && o[2] == SC_PRIVATE => _ = priv_vars.insert(o[1]),
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = decorated.insert(o[0]),
            _ => {}
        }
    }
    if reach_fn == 0 || (!roles.table.is_empty() && !roles.table.contains(&reach_fn)) {
        return None;
    }
    if has_storage_buffer_write(&w, &insts) {
        return None;
    }

    let fn_spans: HashMap<u32, (usize, usize)> =
        fns.iter().map(|&(s, e)| (ops_of(&w, insts[s])[1], (s, e))).collect();
    if !fn_spans.contains_key(&reach_fn) {
        return None;
    }
    let mut seen_fns: HashSet<u32> = [reach_fn].into_iter().collect();
    let mut q: VecDeque<u32> = [reach_fn].into_iter().collect();
    let mut priv_read: HashSet<u32> = HashSet::new();
    while let Some(fid) = q.pop_front() {
        let &(fs, fe) = fn_spans.get(&fid)?;
        for &i in &insts[fs + 1..fe] {
            let o = ops_of(&w, i);
            match i.op {
                OP_LOAD if o.len() >= 3 && priv_vars.contains(&o[2]) => _ = priv_read.insert(o[2]),
                OP_CALL if o.len() >= 3 && seen_fns.insert(o[2]) => q.push_back(o[2]),
                OP_STORE if o.len() >= 2 && priv_vars.contains(&o[0]) => return None,
                _ => {}
            }
        }
    }
    for &(fs, fe) in fns.iter().skip(1) {
        if insts[fs + 1..fe].iter().any(|&i| {
            let o = ops_of(&w, i);
            i.op == OP_STORE && o.len() >= 2 && priv_read.contains(&o[0])
        }) {
            return None;
        }
    }

    let cfg = build_cfg(&w, &insts, efs + 1, efe)?;
    let blk_of = block_of_inst(&cfg, insts.len());
    let loops = loop_headers_by_block(&w, &insts, &cfg);
    let priv_stores: Vec<(usize, usize)> = (efs + 1..efe)
        .filter_map(|idx| {
            let o = ops_of(&w, insts[idx]);
            (insts[idx].op == OP_STORE && o.len() >= 2 && priv_read.contains(&o[0]) && blk_of[idx] != usize::MAX)
                .then_some((blk_of[idx], idx))
        })
        .collect();

    #[allow(clippy::type_complexity)] let mut by_slot: BTreeMap<u32, Vec<(usize, usize, u32, u32, u32)>> = BTreeMap::new();
    for idx in efs + 1..efe {
        let o = ops_of(&w, insts[idx]);
        if insts[idx].op != OP_CALL || o.len() != 4 || o[2] != reach_fn || decorated.contains(&o[1]) {
            continue;
        }
        let bk = blk_of[idx];
        if bk == usize::MAX || !cfg.reachable[bk] {
            continue;
        }
        let Some(&slot) = const_u32.get(&o[3]) else { continue };
        by_slot.entry(slot).or_default().push((bk, idx, o[0], o[1], o[3]));
    }

    let (mut remove, mut insert_before, mut rename, mut changed) =
        (HashSet::new(), BTreeMap::<usize, Vec<Vec<u32>>>::new(), HashMap::new(), false);
    for sites in by_slot.into_values().filter(|s| s.len() >= 2) {
        let mut target = sites.iter().skip(1).fold(sites[0].0, |acc, &(bk, _, _, _, _)| lca(&cfg, acc, bk));
        target = exit_loops(&cfg, &loops, target);
        let (_, bs, be) = cfg.blocks[target];
        let mut insert_at = first_non_phi(&insts, bs, be);
        if let Some(si) = priv_stores.iter().filter(|&&(sb, _)| sb == target).map(|&(_, si)| si).max() {
            insert_at = insert_at.max(si + 1);
        }
        if insert_at > merge_insert_pos(&insts, bs, be)
            || sites.iter().any(|&(bk, idx, _, _, _)| bk == target && idx < insert_at)
        {
            continue;
        }
        let reach = reachable_from(&cfg, target);
        if !priv_stores.iter().all(|&(sb, si)| if sb == target { si < insert_at } else { !reach[sb] }) {
            continue;
        }
        let (_, keep_idx, keep_ty, keep_id, slot_id) = sites[0];
        if let Some(&(_, k_idx, _, k_id, _)) = sites.iter().find(|&&(bk, idx, _, _, _)| bk == target && idx >= insert_at) {
            for &(_, idx, _, id, _) in &sites {
                if idx != k_idx {
                    remove.insert(idx);
                    rename.insert(id, k_id);
                }
            }
        } else {
            insert_before.entry(insert_at).or_default().push(encode(OP_CALL, &[keep_ty, keep_id, reach_fn, slot_id]));
            for &(_, idx, _, id, _) in &sites {
                remove.insert(idx);
                if idx != keep_idx {
                    rename.insert(id, keep_id);
                }
            }
        }
        changed = true;
    }

    changed.then(|| rewrite_module(&w, &insts, w[3], &[], first_fn, &remove, &insert_before, &rename))
}

#[cfg(test)]
#[path = "tests_resolve_hoist.rs"]
mod tests;
