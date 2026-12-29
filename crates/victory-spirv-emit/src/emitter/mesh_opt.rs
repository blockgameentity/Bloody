//! `VICTORY_MESH_OPT=1` (default off; keyed in both shader caches): general post-`lca_hoist`
//! optimization pass targeting remaining bloat in mesh shaders (and pure bloat in all stages).
//!
//! Sub-passes (all strict, fail-closed, pure SPIR-V 1.4):
//! 1. `forward_mesh_sync`: in `MeshEXT`, forwards `OpSetMeshOutputsEXT %verts %prims` to later
//!    dominated loads of `mesh_sync[0..=1]` when no `Workgroup` write, atomic, barrier, or
//!    effectful call is reachable from `OpSetMeshOutputsEXT`.
//! 2. `hoist_lca_deep`: uncapped (up to 40 rounds) dominator-tree LCA hoisting of pure ops
//!    reusing `late_gvn`'s whitelist and exact `NoContraction` isolation (closes `lca_hoist`'s
//!    8-round cap that left 20–36 duplicate sampler-hash tails in `af41f5f8`/`15520833`/`8c964b1c`).
//! 3. `hoist_pure_licm`: non-speculative LICM of pure loop-invariant ops from guaranteed-to-run
//!    loop blocks into the unique unconditional dominating preheader (`pre -> hdr`).
//! 4. `sink_pure_into_branch`: sinks pure ops used solely inside one single-entry arm of an
//!    `OpSelectionMerge` branch out of the shared predecessor into that arm.
//! 5. Runs `guard_coalesce::pure_dce` when anything changed to drop dead `OpAccessChain`s.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{ExecutionModel, Op};
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::Intervals;
use super::hoist_gate::{Gate, Widths, loop_nests};
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_LOOP_MERGE,
    OP_SELECTION_MERGE, OP_SWITCH, find_functions, is_id_annotation, ops_of, rewrite_values,
    to_bytes, to_words,
};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use crate::module::Stage;

const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32; const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32; const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32; const OP_STORE: u32 = Op::Store as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32; const OP_SET_MESH_OUTPUTS: u32 = Op::SetMeshOutputsEXT as u32;
const MAX_LCA_ROUNDS: usize = 40; const MAX_LICM_ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) mesh_sync_loads: usize, pub(super) lca_elim: usize,
    pub(super) lca_hoisted: usize, pub(super) licm_hoisted: usize, pub(super) sunk: usize,
}
impl Stats {
    pub(super) fn any(self) -> bool { self.mesh_sync_loads + self.lca_elim + self.licm_hoisted + self.sunk > 0 }
}

#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32, pub(super) dec_state: HashMap<u32, u8>, has_group_dec: bool,
    ptr_sc: HashMap<u32, u32>, wg_vars: HashSet<u32>, const_u32: HashMap<u32, u32>,
    mesh_entry: Option<u32>, pub(super) widths: Widths,
}
pub(super) struct Block { pub(super) label: u32, pub(super) label_words: Vec<u32>, pub(super) insts: Vec<Vec<u32>> }
pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>, pub(super) succs: Vec<Vec<usize>>, pub(super) reachable: Vec<bool>,
    pub(super) iv: Intervals, pub(super) idom: Vec<usize>, pub(super) lbl_to_bi: HashMap<u32, usize>, pub(super) nests: Vec<Vec<usize>>,
}
#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey { op: u32, ty: u32, dec: u8, args: Vec<u32> }

pub(crate) fn enabled() -> bool { std::env::var_os("VICTORY_MESH_OPT").is_none_or(|v| v != "0") }
pub(crate) fn apply(_stage: Stage, spirv: &mut Vec<u8>) {
    if enabled() && let Some((out, _)) = run(spirv) { *spirv = out; }
}

/// Runs all sub-passes on `bytes`, returning `None` if nothing changed.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.has_group_dec { return None; }
    let funcs = find_functions(&insts);
    let wg_clean = compute_wg_clean(&w, &insts, &funcs, &meta);
    let (mut total, mut deleted, mut blobs) = (Stats::default(), HashSet::new(), Vec::new());
    let bound = w.get(3).copied().unwrap_or(0);
    for &(fs, fe) in &funcs {
        let is_mesh = meta.mesh_entry.is_some() && meta.mesh_entry == ops_of(&w, insts[fs]).get(1).copied();
        let res = match super::mesh_opt_blood::optimize_fn(&w, &insts[fs..=fe], &meta, &wg_clean, is_mesh, bound, &mut deleted) {
            Some(Ok(pair)) => Some(pair),
            Some(Err(())) => None,
            None => optimize_fn(&w, &insts[fs..=fe], &meta, &wg_clean, is_mesh, &mut deleted),
        };
        if let Some((words, st)) = res {
            total.mesh_sync_loads += st.mesh_sync_loads; total.lca_elim += st.lca_elim;
            total.lca_hoisted += st.lca_hoisted; total.licm_hoisted += st.licm_hoisted; total.sunk += st.sunk;
            blobs.push((fs, fe, words));
        }
    }
    if !total.any() { return None; }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let (mut bi, mut idx) = (0usize, 0usize);
    while idx < insts.len() {
        if bi < blobs.len() && idx == blobs[bi].0 { out.extend_from_slice(&blobs[bi].2); idx = blobs[bi].1 + 1; bi += 1; continue; }
        let inst = insts[idx];
        if !(is_id_annotation(inst.op) && ops_of(&w, inst).first().is_some_and(|t| deleted.contains(t))) {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
        idx += 1;
    }
    let mut res = to_bytes(&out);
    if let Some(dced) = super::guard_coalesce::pure_dce(&res) { res = dced; }
    Some((res, total))
}

fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let (mut m, mut i32_tys) = (ModMeta { widths: Widths::of(w, insts), ..ModMeta::default() }, HashSet::new());
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_ENTRY_POINT if o.len() >= 2 && o[0] == ExecutionModel::MeshEXT as u32 => m.mesh_entry = Some(o[1]),
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                let s = m.dec_state.entry(o[0]).or_insert(0);
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => { m.dec_state.insert(o[0], 2); }
            74 | 75 => m.has_group_dec = true,
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => { i32_tys.insert(o[0]); }
            OP_TYPE_POINTER if o.len() >= 3 => { m.ptr_sc.insert(o[0], o[1]); }
            OP_VARIABLE if o.len() >= 3 && o[2] == StorageClass::Workgroup as u32 => { m.wg_vars.insert(o[1]); }
            OP_CONSTANT if o.len() == 3 && i32_tys.contains(&o[0]) => { m.const_u32.insert(o[1], o[2]); }
            _ => {}
        }
    }
    m
}

fn non_wg_sc(sc: Option<u32>) -> bool {
    matches!(sc, Some(x) if x == StorageClass::Private as u32 || x == StorageClass::Function as u32
        || x == StorageClass::Output as u32 || x == StorageClass::PhysicalStorageBuffer as u32)
}
fn is_access_chain(op: u32) -> bool { op == Op::AccessChain as u32 || op == Op::InBoundsAccessChain as u32 }
fn is_sync_or_copy(op: u32) -> bool { matches!(op, 63 | 64 | 224 | 225 | 227..=242) }

fn compute_wg_clean(w: &[u32], insts: &[Inst], funcs: &[(usize, usize)], meta: &ModMeta) -> HashSet<u32> {
    let mut ptr_ty = HashMap::new();
    for &i in insts {
        if let Some(id) = defined_id_index(i.op as u16).flatten().and_then(|k| ops_of(w, i).get(k).copied())
            && let Some(&t) = ops_of(w, i).first() { ptr_ty.insert(id, t); }
    }
    let (mut clean, mut callees) = (HashSet::new(), HashMap::<u32, Vec<u32>>::new());
    for &(fs, fe) in funcs {
        let Some(&fid) = ops_of(w, insts[fs]).get(1) else { continue };
        let (mut ok, mut calls) = (true, Vec::new());
        for &i in &insts[fs..=fe] {
            let o = ops_of(w, i);
            if is_sync_or_copy(i.op)
                || (i.op == OP_STORE && !o.is_empty() && !non_wg_sc(ptr_ty.get(&o[0]).and_then(|t| meta.ptr_sc.get(t)).copied()))
            { ok = false; }
            else if i.op == OP_FUNCTION_CALL && o.len() >= 3 { calls.push(o[2]); }
        }
        if ok { clean.insert(fid); }
        callees.insert(fid, calls);
    }
    loop {
        let prev = clean.clone();
        clean.retain(|f| callees.get(f).is_none_or(|cs| cs.iter().all(|c| prev.contains(c))));
        if clean.len() == prev.len() { break; }
    }
    clean
}

fn optimize_fn(
    w: &[u32], slice: &[Inst], meta: &ModMeta, wg_clean: &HashSet<u32>, is_mesh: bool, deleted: &mut HashSet<u32>,
) -> Option<(Vec<u32>, Stats)> {
    let (mut prefix, mut blocks, mut fn_end, mut in_body) = (Vec::new(), Vec::<Block>::new(), Vec::new(), false);
    for &i in slice {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL { in_body = true; blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() }); }
        else if !in_body { prefix.push(words); }
        else if i.op == Op::FunctionEnd as u32 { fn_end = words; }
        else if let Some(b) = blocks.last_mut() { b.insts.push(words); }
    }
    if blocks.is_empty() || fn_end.is_empty() { return None; }
    let cfg = build_cfg(&blocks);
    let mut st = Stats::default();
    if is_mesh { st.mesh_sync_loads = forward_mesh_sync(&mut blocks, &cfg, meta, wg_clean, deleted); }
    let cap = gate(&blocks, &cfg, meta, None).cap();
    (st.lca_elim, st.lca_hoisted) = hoist_lca_deep(&mut blocks, &cfg, meta, cap, deleted);
    st.licm_hoisted = hoist_pure_licm(&mut blocks, &cfg, meta, cap);
    if st.licm_hoisted > 0 {
        let (e2, h2) = hoist_lca_deep(&mut blocks, &cfg, meta, cap, deleted);
        st.lca_elim += e2; st.lca_hoisted += h2;
    }
    st.sunk = sink_pure_into_branch(&mut blocks, &cfg, meta, cap);
    if !st.any() { return None; }
    let mut out = Vec::new();
    for p in prefix { out.extend_from_slice(&p); }
    for b in blocks { out.extend_from_slice(&b.label_words); for iw in b.insts { out.extend_from_slice(&iw); } }
    out.extend_from_slice(&fn_end);
    Some((out, st))
}

pub(super) fn forward_mesh_sync(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, wg_clean: &HashSet<u32>, deleted: &mut HashSet<u32>) -> usize {
    let (mut sets, mut ptr_ty, mut defs) = (Vec::new(), HashMap::new(), HashMap::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if (iw[0] & 0xffff) == OP_SET_MESH_OUTPUTS && cfg.reachable[bi] { sets.push((bi, ii, iw[1], iw[2])); }
            if let Some(id) = def_id_w(iw) { if iw.len() >= 3 { ptr_ty.insert(id, iw[1]); } defs.insert(id, iw.as_slice()); }
        }
    }
    if sets.len() != 1 { return 0; }
    let (set_bi, set_ii, verts, prims) = sets[0];
    let wg_of = |load_id: u32, slot: u32| -> Option<u32> {
        let liw = *defs.get(&load_id)?;
        if (liw[0] & 0xffff) != OP_LOAD || liw.len() != 4 { return None; }
        let aiw = *defs.get(&liw[3])?;
        (is_access_chain(aiw[0] & 0xffff) && aiw.len() == 5
            && meta.wg_vars.contains(&aiw[3]) && meta.const_u32.get(&aiw[4]).copied() == Some(slot)).then_some(aiw[3])
    };
    let Some(wg_var) = wg_of(verts, 0).filter(|&v| wg_of(prims, 1) == Some(v)) else { return 0 };
    let (mut reach, mut q) = (vec![false; blocks.len()], VecDeque::from([set_bi]));
    reach[set_bi] = true;
    while let Some(u) = q.pop_front() { for &v in &cfg.succs[u] { if !reach[v] { reach[v] = true; q.push_back(v); } } }
    for (bi, b) in blocks.iter().enumerate().filter(|(bi, _)| reach[*bi]) {
        for iw in &b.insts[if bi == set_bi { set_ii + 1 } else { 0 }..] {
            let op = iw[0] & 0xffff;
            if is_sync_or_copy(op)
                || (op == OP_STORE && iw.len() >= 2 && !non_wg_sc(ptr_ty.get(&iw[1]).and_then(|t| meta.ptr_sc.get(t)).copied()))
                || (op == OP_FUNCTION_CALL && iw.len() >= 4 && !wg_clean.contains(&iw[3]))
            { return 0; }
        }
    }
    let (mut v_ptrs, mut p_ptrs) = (HashSet::new(), HashSet::new());
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if is_access_chain(iw[0] & 0xffff) && iw.len() == 5 && iw[3] == wg_var {
            match meta.const_u32.get(&iw[4]).copied() { Some(0) => { v_ptrs.insert(iw[2]); } Some(1) => { p_ptrs.insert(iw[2]); } _ => {} }
        }
    }
    let (mut alias, mut replaced) = (HashMap::new(), 0usize);
    for (bi, b) in blocks.iter_mut().enumerate().filter(|(bi, _)| cfg.reachable[*bi] && cfg.iv.contains(set_bi, *bi)) {
        let start = if bi == set_bi { set_ii + 1 } else { 0 };
        let mut kept = Vec::with_capacity(b.insts.len());
        for (ii, iw) in b.insts.drain(..).enumerate() {
            if ii >= start && (iw[0] & 0xffff) == OP_LOAD && iw.len() == 4
                && let Some(t) = v_ptrs.contains(&iw[3]).then_some(verts).or_else(|| p_ptrs.contains(&iw[3]).then_some(prims))
            {
                alias.insert(iw[2], t); deleted.insert(iw[2]); replaced += 1; continue;
            }
            kept.push(iw);
        }
        b.insts = kept;
    }
    if replaced > 0 { rewrite_all(blocks, &alias); }
    replaced
}

/// Label and instructions of each block, as [`Gate`] reads them.
fn views(blocks: &[Block]) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect()
}
fn gate(blocks: &[Block], cfg: &Cfg, meta: &ModMeta, cap: Option<u32>) -> Gate {
    Gate::new(&meta.widths, &views(blocks), cfg.preds.clone(), cap)
}

fn hoist_lca_deep(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, cap: u32, deleted: &mut HashSet<u32>) -> (usize, usize) {
    let (mut elim, mut hoisted, mut alias) = (0usize, 0usize, HashMap::new());
    for _ in 0..MAX_LCA_ROUNDS {
        let (mut def_blk, mut groups) = (HashMap::new(), HashMap::<ExprKey, Vec<(usize, usize, u32)>>::new());
        for (bi, b) in blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                if let Some(id) = def_id_w(iw) { def_blk.insert(id, bi); }
                if !cfg.reachable[bi] { continue; }
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if !is_cse_eligible(op, o, meta.glsl_id) || o.len() < 2 { continue; }
                let dec = meta.dec_state.get(&o[1]).copied().unwrap_or(0);
                if dec == 2 { continue; }
                let mut args = o[2..].to_vec();
                if is_commutative_exact(op) && args.len() == 2 && args[0] > args[1] { args.swap(0, 1); }
                groups.entry(ExprKey { op, ty: o[0], dec, args }).or_default().push((bi, ii, o[1]));
            }
        }
        let mut order: Vec<_> = groups.into_iter().filter(|(_, v)| v.len() >= 2).map(|(k, v)| (v[0].0, v[0].1, k, v)).collect();
        order.sort_by_key(|(b, i, _, _)| (*b, *i));
        let (mut remove, mut insert, mut r_alias) = (HashSet::new(), HashMap::<usize, Vec<Vec<u32>>>::new(), HashMap::new());
        let (mut r_elim, mut r_hoist) = (0usize, 0usize);
        let mut gate = gate(blocks, cfg, meta, Some(cap));
        for (_, _, key, list) in order {
            let cur = list[1..].iter().fold(list[0].0, |a, &(bi, _, _)| lca(cfg, a, bi));
            if !key.args.iter().enumerate().all(|(p, &a)| is_literal_tail(key.op, p) || def_blk.get(&a).is_none_or(|&db| cfg.iv.contains(db, cur))) { continue; }
            let chosen = list.iter().position(|&(bi, _, _)| bi == cur)
                .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, ii, _))| *ii).unwrap().0);
            let (cbi, cii, cid) = list[chosen];
            if list.iter().any(|&(bi, _, _)| cfg.nests[bi] != cfg.nests[cur])
                || (cbi != cur && meta.widths.cheap_address(key.op, key.ty, &key.args))
                || !gate.admit(cur, (cbi == cur).then_some(cid), &list, &key.args)
            { continue; }
            if cbi != cur { remove.insert((cbi, cii)); insert.entry(cur).or_default().push(blocks[cbi].insts[cii].clone()); def_blk.insert(cid, cur); r_hoist += 1; }
            for (k, &(bi, ii, res)) in list.iter().enumerate() {
                if k != chosen { remove.insert((bi, ii)); r_alias.insert(res, cid); deleted.insert(res); r_elim += 1; }
            }
        }
        if r_elim == 0 { break; }
        elim += r_elim; hoisted += r_hoist; alias.extend(r_alias);
        apply_moves(blocks, &remove, &mut insert);
        rewrite_all(blocks, &alias);
    }
    (elim, hoisted)
}

fn hoist_pure_licm(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, cap: u32) -> usize {
    let mut moved = 0usize;
    let reuse_gate = super::licm_pressure_blood::enabled();
    for _ in 0..MAX_LICM_ROUNDS {
        let mut r_moved = 0usize;
        let mut def_blk: HashMap<u32, usize> = HashMap::new();
        if reuse_gate {
            for (bi, b) in blocks.iter().enumerate() {
                for iw in &b.insts {
                    if let Some(id) = def_id_w(iw) { def_blk.insert(id, bi); }
                }
            }
        }
        let mut cached_gate: Option<Gate> = None;
        for hdr in 0..blocks.len() {
            if !cfg.reachable[hdr] { continue; }
            let Some(m) = blocks[hdr].insts.iter().find(|i| (i[0] & 0xffff) == OP_LOOP_MERGE) else { continue };
            let after_dom = cfg.lbl_to_bi.get(&m[1]).copied().filter(|&a| cfg.reachable[a]);
            let loop_blks: HashSet<usize> = (0..blocks.len())
                .filter(|&b| cfg.reachable[b] && cfg.iv.contains(hdr, b) && !after_dom.is_some_and(|a| cfg.iv.contains(a, b)))
                .collect();
            let pre = cfg.idom[hdr];
            if pre == usize::MAX || pre == hdr || loop_blks.contains(&pre) || !cfg.reachable[pre] { continue; }
            if blocks[pre].insts.last().is_none_or(|t| (t[0] & 0xffff) != OP_BRANCH || t.get(1).copied() != Some(blocks[hdr].label)) { continue; }
            if cfg.preds[hdr].iter().any(|&p| !loop_blks.contains(&p) && p != pre) { continue; }
            let guaranteed = guaranteed_loop_blocks(blocks, cfg, hdr, &loop_blks);
            let mut loop_defs = HashSet::new();
            let mut local_def_blk = HashMap::new();
            if reuse_gate {
                for &bi in &loop_blks {
                    for iw in &blocks[bi].insts {
                        if let Some(id) = def_id_w(iw) { loop_defs.insert(id); }
                    }
                }
            } else {
                for (bi, b) in blocks.iter().enumerate() {
                    for iw in &b.insts {
                        if let Some(id) = def_id_w(iw) { local_def_blk.insert(id, bi); if loop_blks.contains(&bi) { loop_defs.insert(id); } }
                    }
                }
            }
            let defs_ref = if reuse_gate { &def_blk } else { &local_def_blk };
            let (mut inv, mut remove, mut hoists) = (HashSet::new(), HashSet::new(), Vec::new());
            let mut own_gate = (!reuse_gate).then(|| gate(blocks, cfg, meta, Some(cap)));
            loop {
                let mut added = false;
                for &bi in &guaranteed {
                    for (ii, iw) in blocks[bi].insts.iter().enumerate() {
                        if remove.contains(&(bi, ii)) { continue; }
                        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                        if !is_cse_eligible(op, o, meta.glsl_id) || o.len() < 2 || meta.dec_state.get(&o[1]).copied().unwrap_or(0) == 2 { continue; }
                        let ok = o[2..].iter().enumerate().all(|(p, &a)| is_literal_tail(op, p) || inv.contains(&a) || (!loop_defs.contains(&a) && defs_ref.get(&a).is_none_or(|&db| cfg.iv.contains(db, pre))));
                        if !ok || meta.widths.cheap_address(op, o[0], &o[2..]) { continue; }
                        let g = if reuse_gate {
                            cached_gate.get_or_insert_with(|| gate(blocks, cfg, meta, Some(cap)))
                        } else {
                            own_gate.as_mut().unwrap()
                        };
                        if g.admit(pre, None, &[(bi, ii, o[1])], &o[2..]) { inv.insert(o[1]); remove.insert((bi, ii)); hoists.push(iw.clone()); added = true; }
                    }
                }
                if !added { break; }
            }
            if !hoists.is_empty() {
                r_moved += hoists.len();
                if reuse_gate {
                    for iw in &hoists {
                        if let Some(id) = def_id_w(iw) { def_blk.insert(id, pre); }
                    }
                    cached_gate = None;
                }
                apply_moves(blocks, &remove, &mut HashMap::from([(pre, hoists)]));
            }
        }
        if r_moved == 0 { break; }
        moved += r_moved;
    }
    moved
}

fn guaranteed_loop_blocks(blocks: &[Block], cfg: &Cfg, hdr: usize, loop_blks: &HashSet<usize>) -> Vec<usize> {
    let (mut out, mut cur, mut seen) = (vec![hdr], hdr, HashSet::from([hdr]));
    while let Some(term) = blocks[cur].insts.last() {
        let next = match term[0] & 0xffff {
            OP_BRANCH if term.len() >= 2 => cfg.lbl_to_bi.get(&term[1]).copied(),
            OP_BRANCH_CONDITIONAL if blocks[cur].insts.len() >= 2 => {
                let mg = &blocks[cur].insts[blocks[cur].insts.len() - 2];
                ((mg[0] & 0xffff) == OP_SELECTION_MERGE).then(|| cfg.lbl_to_bi.get(&mg[1]).copied()).flatten()
                    .filter(|&m| cfg.iv.contains(cur, m) && reaches_only_via(cfg, cur, m, loop_blks))
            }
            _ => None,
        };
        let Some(n) = next.filter(|n| loop_blks.contains(n) && seen.insert(*n)) else { break };
        out.push(n); cur = n;
    }
    out
}

fn reaches_only_via(cfg: &Cfg, start: usize, merge: usize, loop_blks: &HashSet<usize>) -> bool {
    let (mut seen, mut q) = (HashSet::new(), VecDeque::new());
    for &s in &cfg.succs[start] { if s != merge && seen.insert(s) { q.push_back(s); } }
    while let Some(u) = q.pop_front() {
        if !loop_blks.contains(&u) { return false; }
        for &v in &cfg.succs[u] { if v != merge && seen.insert(v) { q.push_back(v); } }
    }
    true
}

fn sink_pure_into_branch(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, cap: u32) -> usize {
    let mut uses: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
    for (bi, b) in blocks.iter_mut().enumerate() {
        for (ii, iw) in b.insts.iter_mut().enumerate() {
            rewrite_values(iw[0] & 0xffff, &mut iw[1..], |id| { uses.entry(id).or_default().push((bi, ii)); id });
        }
    }
    let mut sunk = 0usize;
    let mut gate = gate(blocks, cfg, meta, Some(cap));
    for bi in 0..blocks.len() {
        let len = blocks[bi].insts.len();
        if !cfg.reachable[bi] || len < 2 || (blocks[bi].insts[len - 2][0] & 0xffff) != OP_SELECTION_MERGE || (blocks[bi].insts[len - 1][0] & 0xffff) != OP_BRANCH_CONDITIONAL { continue; }
        let (Some(&m_bi), Some(&t_bi), Some(&f_bi)) = (cfg.lbl_to_bi.get(&blocks[bi].insts[len - 2][1]), cfg.lbl_to_bi.get(&blocks[bi].insts[len - 1][2]), cfg.lbl_to_bi.get(&blocks[bi].insts[len - 1][3])) else { continue };
        if t_bi == f_bi { continue; }
        let cands: Vec<usize> = [t_bi, f_bi].into_iter().filter(|&x| x != m_bi && cfg.preds[x].len() == 1).collect();
        if cands.is_empty() { continue; }
        let (mut remove, mut prepend) = (HashSet::new(), HashMap::<usize, Vec<Vec<u32>>>::new());
        for ii in (0..len - 2).rev() {
            let mut iw = blocks[bi].insts[ii].clone();
            let op = iw[0] & 0xffff;
            if !is_cse_eligible(op, &iw[1..], meta.glsl_id) || iw.len() < 3 || meta.dec_state.get(&iw[2]).copied().unwrap_or(0) == 2 { continue; }
            let Some(us) = uses.get(&iw[2]).filter(|u| !u.is_empty()) else { continue };
            let Some(&tgt) = cands.iter().find(|&&t| us.iter().all(|&(ub, _)| ub != bi && cfg.iv.contains(t, ub))) else { continue };
            if !gate.admit(tgt, None, &[(bi, ii, iw[2])], &iw[3..]) { continue; }
            remove.insert((bi, ii)); prepend.entry(tgt).or_default().push(iw.clone());
            rewrite_values(op, &mut iw[1..], |a| {
                if let Some(list) = uses.get_mut(&a) { for l in list.iter_mut() { if *l == (bi, ii) { *l = (tgt, 0); } } }
                a
            });
            sunk += 1;
        }
        if !remove.is_empty() {
            let mut kept = Vec::with_capacity(blocks[bi].insts.len());
            for (ii, iw) in blocks[bi].insts.drain(..).enumerate() { if !remove.contains(&(bi, ii)) { kept.push(iw); } }
            blocks[bi].insts = kept;
            for (tgt, mut list) in prepend { list.reverse(); blocks[tgt].insts.splice(0..0, list); }
        }
    }
    sunk
}

pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (k, b) in blocks.iter().enumerate() {
        let Some(t) = b.insts.last() else { continue };
        let mut add = |lbl: u32| { if let Some(&to) = lbl_to_bi.get(&lbl) { succs[k].push(to); preds[to].push(k); } };
        match t[0] & 0xffff {
            OP_BRANCH if t.len() >= 2 => add(t[1]),
            OP_BRANCH_CONDITIONAL if t.len() >= 4 => { add(t[2]); add(t[3]); }
            OP_SWITCH if t.len() >= 3 => { add(t[2]); for p in t[3..].as_chunks::<2>().0.iter() { add(p[1]); } }
            _ => {}
        }
    }
    let (mut reachable, mut q) = (vec![false; n], VecDeque::from([0usize]));
    reachable[0] = true;
    while let Some(u) = q.pop_front() { for &v in &succs[u] { if !reachable[v] { reachable[v] = true; q.push_back(v); } } }
    let (iv, _, idom) = Intervals::build(&reachable, &preds);
    let nests = loop_nests(&views(blocks), &iv, &idom);
    Cfg { preds, succs, reachable, iv, idom, lbl_to_bi, nests }
}

fn apply_moves(blocks: &mut [Block], remove: &HashSet<(usize, usize)>, insert: &mut HashMap<usize, Vec<Vec<u32>>>) {
    for (bi, b) in blocks.iter_mut().enumerate() {
        if !remove.is_empty() {
            let mut kept = Vec::with_capacity(b.insts.len());
            for (ii, iw) in b.insts.drain(..).enumerate() { if !remove.contains(&(bi, ii)) { kept.push(iw); } }
            b.insts = kept;
        }
        if let Some(h) = insert.remove(&bi) {
            let mut pos = b.insts.len();
            while pos > 0 && matches!(b.insts[pos - 1][0] & 0xffff, 246..=255 | 4416) { pos -= 1; }
            b.insts.splice(pos..pos, h);
        }
    }
}

fn rewrite_all(blocks: &mut [Block], alias: &HashMap<u32, u32>) {
    for iw in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |mut id| { while let Some(&n) = alias.get(&id) { if n == id { break; } id = n; } id });
    }
}

fn lca(cfg: &Cfg, mut a: usize, b: usize) -> usize {
    while a != b && !cfg.iv.contains(a, b) { let p = cfg.idom[a]; if p == usize::MAX || p == a { return 0; } a = p; }
    a
}

pub(super) fn def_id_w(iw: &[u32]) -> Option<u32> { defined_id_index((iw[0] & 0xffff) as u16).flatten().and_then(|i| iw.get(1 + i).copied()) }
