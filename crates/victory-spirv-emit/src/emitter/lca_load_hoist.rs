//! `VICTORY_LCA_LOAD_HOIST=1` (default off; keyed in both shader caches): deep
//! dominator-tree LCA hoisting for pure SPIR-V instructions and fault-free,
//! clobber-free `PhysicalStorageBuffer` `OpLoad`s.
//!
//! `lca_hoist` stops after 8 rounds, leaving deep expression cascades unmerged
//! in large compute kernels (e.g. `19f092b5c239b260`: ~6.6k pure instructions
//! remain ready past round 8) and never merges `PhysicalStorageBuffer` loads in
//! sibling branches (`5f4a8014`, `8c496945`, `b95d0de4`, `f2a28c4c`, `e089ea70`,
//! `19f092b5`). Safety proofs live in [`super::lca_load_guard`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::memory_access;

use super::cfg_dom::Intervals;
use super::hoist_gate::{Gate, loop_nests};
use super::guard_spv::{
    Inst, OP_LABEL, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::lca_load_guard::{
    Block, ModInfo, OP_ACCESS_CHAIN, OP_CONVERT_U_TO_PTR, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD,
    OP_VARIABLE, SC_PHYSICAL, build_dom, build_preds, find_zeros, insert_pos, inst_def_id,
    is_clobber_raw, is_safe_spec_ptr, lca, path_has_clobber, resolve_alias, scan_module,
};

const MAX_PURE_ROUNDS: usize = 32;
const MAX_OUTER_ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) pure_eliminated: usize,
    pub(super) loads_eliminated: usize,
    pub(super) loads_hoisted: usize,
    pub(super) rounds: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PureKey {
    op: u32,
    ty: u32,
    dec: u8,
    args: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LoadKey {
    ty: u32,
    ptr: u32,
    mem: Vec<u32>,
}

/// Whether `VICTORY_LCA_LOAD_HOIST` is enabled (default on; `=0` disables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LCA_LOAD_HOIST").is_none_or(|v| v != "0")
}

/// Applies [`run`] in place when `VICTORY_LCA_LOAD_HOIST=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>, wants_fresh: bool) {
    if enabled()
        && let Some(out) = run(spirv, wants_fresh)
    {
        *spirv = out;
    }
}

/// Runs deep pure LCA + safe PSB load LCA hoisting on raw SPIR-V bytes.
pub(crate) fn run(bytes: &[u8], wants_fresh: bool) -> Option<Vec<u8>> {
    run_with_stats(bytes, wants_fresh).map(|(b, _)| b)
}

pub(super) fn run_with_stats(bytes: &[u8], wants_fresh: bool) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let info = scan_module(&w, &insts, &fns, wants_fresh)?;
    let mut total = Stats::default();
    let mut deleted: HashSet<u32> = HashSet::new();
    let mut blobs: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(fns.len());
    for &(fs, fe) in &fns {
        let res = match super::lca_load_hoist_blood::optimize_fn(&w, &insts, fs, fe, w[3], &info, &mut deleted) {
            Some(Ok(x)) => Some(x),
            Some(Err(())) => None,
            None => optimize_fn(&w, &insts, fs, fe, &info, &mut deleted),
        };
        if let Some((words, st)) = res {
            total.pure_eliminated += st.pure_eliminated;
            total.loads_eliminated += st.loads_eliminated;
            total.loads_hoisted += st.loads_hoisted;
            total.rounds = total.rounds.max(st.rounds);
            blobs.push((fs, fe, words));
        }
    }
    if total.pure_eliminated == 0 && total.loads_eliminated == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let (mut bi, mut i) = (0usize, 0usize);
    while i < insts.len() {
        if bi < blobs.len() && i == blobs[bi].0 {
            out.extend_from_slice(&blobs[bi].2);
            i = blobs[bi].1 + 1;
            bi += 1;
            continue;
        }
        let inst = insts[i];
        if is_id_annotation(inst.op)
            && ops_of(&w, inst).first().is_some_and(|t| deleted.contains(t))
        {
            i += 1;
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        i += 1;
    }
    let mut result = to_bytes(&out);
    if let Some(dced) = super::guard_coalesce::pure_dce(&result) {
        result = dced;
    }
    Some((result, total))
}

fn optimize_fn(
    w: &[u32],
    insts: &[Inst],
    fs: usize,
    fe: usize,
    info: &ModInfo,
    deleted: &mut HashSet<u32>,
) -> Option<(Vec<u32>, Stats)> {
    let mut prefix: Vec<Vec<u32>> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut i = fs;
    while i < fe && insts[i].op != OP_LABEL {
        prefix.push(w[insts[i].at..insts[i].at + insts[i].len].to_vec());
        i += 1;
    }
    while i < fe {
        if insts[i].op != OP_LABEL {
            return None;
        }
        let label = ops_of(w, insts[i])[0];
        let label_words = w[insts[i].at..insts[i].at + insts[i].len].to_vec();
        i += 1;
        let mut body = Vec::new();
        while i < fe && insts[i].op != OP_LABEL {
            body.push(w[insts[i].at..insts[i].at + insts[i].len].to_vec());
            i += 1;
        }
        blocks.push(Block { label, label_words, insts: body });
    }
    if blocks.is_empty() {
        return None;
    }
    let fn_end = w[insts[fe].at..insts[fe].at + insts[fe].len].to_vec();
    let (iv, idom) = build_dom(&blocks);
    let mut ptr_cls: HashMap<u32, u32> = HashMap::new();
    for &inst in &insts[..fs] {
        let o = ops_of(w, inst);
        if inst.op == OP_VARIABLE
            && o.len() >= 3
            && let Some(&c) = info.ptr_class.get(&o[0])
        {
            ptr_cls.insert(o[1], c);
        }
    }
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for words in &blk.insts {
            let (op, o) = (words[0] & 0xffff, &words[1..]);
            if let Some(id) = inst_def_id(words) {
                def_blk.insert(id, bi);
                if matches!(
                    op,
                    OP_VARIABLE
                        | OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_LOAD
                        | OP_CONVERT_U_TO_PTR
                ) && let Some(&c) = o.first().and_then(|ty| info.ptr_class.get(ty))
                {
                    ptr_cls.insert(id, c);
                }
            }
        }
    }
    let nests = loop_nests(&views(&blocks), &iv, &idom);
    let mut cap = None;
    let mut stats = Stats::default();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    for _ in 0..MAX_OUTER_ROUNDS {
        for _ in 0..MAX_PURE_ROUNDS {
            let (elim, rnd_alias) =
                pure_round(&mut blocks, &iv, &idom, &nests, &mut cap, &mut def_blk, &alias, info, deleted);
            if elim == 0 {
                break;
            }
            stats.pure_eliminated += elim;
            stats.rounds += 1;
            alias.extend(rnd_alias);
            apply_rewrites(&mut blocks, &alias);
        }
        if !info.loads_ok {
            break;
        }
        let (elim, hoisted, rnd_alias) = load_round(
            &mut blocks, &iv, &idom, &nests, &mut cap, &mut def_blk, &ptr_cls, &alias, info, deleted,
        );
        if elim == 0 {
            break;
        }
        stats.loads_eliminated += elim;
        stats.loads_hoisted += hoisted;
        stats.rounds += 1;
        alias.extend(rnd_alias);
        apply_rewrites(&mut blocks, &alias);
    }
    if stats.pure_eliminated == 0 && stats.loads_eliminated == 0 {
        return None;
    }
    let mut out = Vec::new();
    for p in prefix {
        out.extend_from_slice(&p);
    }
    for b in blocks {
        out.extend_from_slice(&b.label_words);
        for words in b.insts {
            out.extend_from_slice(&words);
        }
    }
    out.extend_from_slice(&fn_end);
    Some((out, stats))
}

/// Label and instructions of each block, as [`Gate`] reads them.
fn views(blocks: &[Block]) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect()
}

#[allow(clippy::too_many_arguments)]
fn pure_round(
    blocks: &mut [Block],
    iv: &Intervals,
    idom: &[usize],
    nests: &[Vec<usize>],
    cap: &mut Option<u32>,
    def_blk: &mut HashMap<u32, usize>,
    alias: &HashMap<u32, u32>,
    info: &ModInfo,
    deleted: &mut HashSet<u32>,
) -> (usize, HashMap<u32, u32>) {
    let mut occ: HashMap<PureKey, Vec<(usize, usize, u32)>> = HashMap::new();
    let mut order: Vec<PureKey> = Vec::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for (ii, words) in blk.insts.iter().enumerate() {
            let (op, o) = (words[0] & 0xffff, &words[1..]);
            if o.len() < 2 || !is_cse_eligible(op, &o[2..], info.glsl_id) {
                continue;
            }
            let dec = info.dec_state.get(&o[1]).copied().unwrap_or(0);
            if dec >= 2 {
                continue;
            }
            let mut args: Vec<u32> = o[2..]
                .iter()
                .enumerate()
                .map(|(p, &a)| {
                    if is_literal_tail(op, p) { a } else { resolve_alias(alias, a) }
                })
                .collect();
            if is_commutative_exact(op) && args.len() == 2 && args[0] > args[1] {
                args.swap(0, 1);
            }
            let key = PureKey { op, ty: o[0], dec, args };
            occ.entry(key.clone())
                .or_insert_with(|| {
                    order.push(key);
                    Vec::new()
                })
                .push((bi, ii, o[1]));
        }
    }
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut insert: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut hoisted_ids: HashSet<u32> = HashSet::new();
    let mut round_alias: HashMap<u32, u32> = HashMap::new();
    let mut elim = 0usize;
    let mut gate = Gate::new(&info.widths, &views(blocks), build_preds(blocks), *cap);
    *cap = Some(gate.cap());
    for key in order {
        let list = &occ[&key];
        if list.len() < 2 {
            continue;
        }
        let cur = list[1..].iter().fold(list[0].0, |a, &(b, _, _)| lca(idom, iv, a, b));
        if idom[cur] == usize::MAX {
            continue;
        }
        let ok = key.args.iter().enumerate().all(|(p, &arg)| {
            is_literal_tail(key.op, p)
                || (!hoisted_ids.contains(&arg)
                    && def_blk.get(&arg).is_none_or(|&d| d == cur || iv.contains(d, cur)))
        });
        if !ok {
            continue;
        }
        let chosen = list
            .iter()
            .enumerate()
            .filter(|(_, (b, _, _))| *b == cur)
            .min_by_key(|(_, (_, ii, _))| *ii)
            .map(|(k, _)| k)
            .unwrap_or(0);
        let (cb, ci, cid) = list[chosen];
        if cb == cur {
            let def_after = key.args.iter().enumerate().any(|(p, &arg)| {
                !is_literal_tail(key.op, p)
                    && blocks[cur].insts[ci + 1..].iter().any(|w| inst_def_id(w) == Some(arg))
            });
            if def_after {
                continue;
            }
        }
        if list.iter().any(|&(b, _, _)| nests[b] != nests[cur])
            || (cb != cur && info.widths.cheap_address(key.op, key.ty, &key.args))
            || !gate.admit(cur, (cb == cur).then_some(cid), list, &key.args)
        {
            continue;
        }
        if cb != cur {
            remove.insert((cb, ci));
            insert.entry(cur).or_default().push(blocks[cb].insts[ci].clone());
            def_blk.insert(cid, cur);
            hoisted_ids.insert(cid);
        }
        for (k, &(b, ii, res)) in list.iter().enumerate() {
            if k != chosen {
                remove.insert((b, ii));
                round_alias.insert(res, cid);
                deleted.insert(res);
                elim += 1;
            }
        }
    }
    if elim > 0 {
        commit_edits(blocks, &remove, &mut insert);
    }
    (elim, round_alias)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_round(
    blocks: &mut [Block],
    iv: &Intervals,
    idom: &[usize],
    nests: &[Vec<usize>],
    cap: &mut Option<u32>,
    def_blk: &mut HashMap<u32, usize>,
    ptr_cls: &HashMap<u32, u32>,
    alias: &HashMap<u32, u32>,
    info: &ModInfo,
    deleted: &mut HashSet<u32>,
) -> (usize, usize, HashMap<u32, u32>) {
    let mut defs: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut blk_clob = vec![false; blocks.len()];
    let mut occ: HashMap<LoadKey, Vec<(usize, usize, u32)>> = HashMap::new();
    let mut order: Vec<LoadKey> = Vec::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for (ii, words) in blk.insts.iter().enumerate() {
            let (op, o) = (words[0] & 0xffff, &words[1..]);
            if is_clobber_raw(op, o, info.glsl_id, ptr_cls, &info.ro_fns) {
                blk_clob[bi] = true;
            }
            if let Some(id) = inst_def_id(words) {
                defs.insert(id, (op, o.to_vec()));
            }
            if op == OP_LOAD
                && o.len() >= 3
                && ptr_cls.get(&resolve_alias(alias, o[2])) == Some(&SC_PHYSICAL)
                && matches!(&o[3..], [] | [memory_access::ALIGNED, _])
                && info.dec_state.get(&o[1]).copied().unwrap_or(0) == 0
            {
                let key = LoadKey {
                    ty: o[0],
                    ptr: resolve_alias(alias, o[2]),
                    mem: o[3..].to_vec(),
                };
                occ.entry(key.clone())
                    .or_insert_with(|| {
                        order.push(key);
                        Vec::new()
                    })
                    .push((bi, ii, o[1]));
            }
        }
    }
    let zeros = find_zeros(&blocks[0], &defs, ptr_cls, info);
    let preds = build_preds(blocks);
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut insert: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut round_alias: HashMap<u32, u32> = HashMap::new();
    let (mut elim, mut hoisted) = (0usize, 0usize);
    let mut gate = Gate::new(&info.widths, &views(blocks), preds.clone(), *cap);
    *cap = Some(gate.cap());
    for key in order {
        let list = &occ[&key];
        if list.len() < 2 {
            continue;
        }
        let cur = list[1..].iter().fold(list[0].0, |a, &(b, _, _)| lca(idom, iv, a, b));
        if idom[cur] == usize::MAX
            || def_blk.get(&key.ptr).is_some_and(|&d| d != cur && !iv.contains(d, cur))
        {
            continue;
        }
        let in_cur = list
            .iter()
            .enumerate()
            .filter(|(_, (b, _, _))| *b == cur)
            .min_by_key(|(_, (_, ii, _))| *ii)
            .map(|(k, _)| k);
        if in_cur.is_none() && !is_safe_spec_ptr(key.ptr, &defs, &zeros, &info.u64_consts) {
            continue;
        }
        let chosen = in_cur.unwrap_or(0);
        let (cb, ci, cid) = list[chosen];
        let clob = |w: &Vec<u32>| is_clobber_raw(w[0] & 0xffff, &w[1..], info.glsl_id, ptr_cls, &info.ro_fns);
        if in_cur.is_some() && blocks[cur].insts[ci + 1..].iter().any(clob) {
            continue;
        }
        if list.iter().any(|&(b, ii, _)| b != cur && blocks[b].insts[..ii].iter().any(clob))
            || path_has_clobber(cur, list, &preds, &blk_clob)
            || list.iter().any(|&(b, ii, _)| remove.contains(&(b, ii)) || nests[b] != nests[cur])
            || !gate.admit(cur, in_cur.map(|_| cid), list, &[key.ptr])
        {
            continue;
        }
        if cb != cur {
            remove.insert((cb, ci));
            insert.entry(cur).or_default().push(blocks[cb].insts[ci].clone());
            def_blk.insert(cid, cur);
            hoisted += 1;
        }
        for (k, &(b, ii, res)) in list.iter().enumerate() {
            if k != chosen {
                remove.insert((b, ii));
                round_alias.insert(res, cid);
                deleted.insert(res);
                elim += 1;
            }
        }
    }
    if elim > 0 {
        commit_edits(blocks, &remove, &mut insert);
    }
    (elim, hoisted, round_alias)
}

fn commit_edits(
    blocks: &mut [Block],
    remove: &HashSet<(usize, usize)>,
    insert: &mut HashMap<usize, Vec<Vec<u32>>>,
) {
    for (bi, blk) in blocks.iter_mut().enumerate() {
        if !remove.is_empty() {
            blk.insts = blk
                .insts
                .drain(..)
                .enumerate()
                .filter(|(ii, _)| !remove.contains(&(bi, *ii)))
                .map(|(_, w)| w)
                .collect();
        }
        if let Some(hoisted) = insert.remove(&bi) {
            let pos = insert_pos(&blk.insts);
            blk.insts.splice(pos..pos, hoisted);
        }
    }
}

fn apply_rewrites(blocks: &mut [Block], alias: &HashMap<u32, u32>) {
    for blk in blocks {
        for words in &mut blk.insts {
            rewrite_values(words[0] & 0xffff, &mut words[1..], |id| resolve_alias(alias, id));
        }
    }
}
