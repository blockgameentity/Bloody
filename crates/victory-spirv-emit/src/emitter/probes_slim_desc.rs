//! Descriptor load hoisting, splat `typed_st` dispatch, and PSB read CSE for
//! `VICTORY_PROBES_SLIM=1`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode, find_functions, ops_of, to_words,
};
use super::ir::{
    Block, FnCfg, ModInfo, OP_ACCESS_CHAIN, OP_CONVERT_U_TO_PTR, OP_IMAGE_WRITE, OP_LOAD,
    OP_STORE, SC_PHYSICAL_STORAGE_BUFFER, SC_UNIFORM_CONSTANT, branch_targets, is_barrier_or_call,
    rebuild_module,
};
use super::ops::apply_subst_to_fn;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescStats {
    pub(super) uc_load_cse: usize,
    pub(super) psb_load_cse: usize,
    pub(super) img_guard_lifts: usize,
    pub(super) typed_st_splat: usize,
}

impl DescStats {
    pub(super) fn any(self) -> bool {
        self.uc_load_cse > 0
            || self.psb_load_cse > 0
            || self.img_guard_lifts > 0
            || self.typed_st_splat > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.uc_load_cse += o.uc_load_cse;
        self.psb_load_cse += o.psb_load_cse;
        self.img_guard_lifts += o.img_guard_lifts;
        self.typed_st_splat += o.typed_st_splat;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, DescStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    let mut bound = w[3];
    let fn_spans = find_functions(&insts);
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let mut total = DescStats::default();

    let mut typed_st_id = 0u32;
    let mut typed_st_span = None;
    let mut typed_enc_id = 0u32;
    let mut typed_st_splat_id = 0u32;
    for &(fs, fe) in &fn_spans {
        let fid = ops_of(&w, insts[fs])[1];
        if let Some(name) = info.fn_names.get(&fid) {
            if name == "typed_st" {
                typed_st_id = fid;
                typed_st_span = Some((fs, fe));
            } else if name == "typed_enc" {
                typed_enc_id = fid;
            } else if name == "typed_st_splat" {
                typed_st_splat_id = fid;
            }
        }
    }

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let mut changed = false;
        let st_uc = cse_uc_loads(&mut cfg, &info);
        if st_uc > 0 {
            total.uc_load_cse += st_uc;
            changed = true;
        }
        let st_psb = cse_psb_loads(&mut cfg, &info);
        if st_psb > 0 {
            total.psb_load_cse += st_psb;
            changed = true;
        }
        let st_img = hoist_repeated_img_write_loads(&mut cfg, &info, &mut bound);
        if st_img > 0 {
            total.img_guard_lifts += st_img;
            changed = true;
        }
        if changed {
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }

    if typed_st_id != 0
        && typed_enc_id != 0
        && typed_st_splat_id == 0
        && has_splat_typed_st_call(&w, &insts, &fn_spans, typed_st_id)
        && let Some((ts_s, ts_e)) = typed_st_span
        && info.bool_ty != 0
        && info.u32_ty != 0
    {
        let mut cfg_opt = None;
        if let Some(b) = replacements.get(&ts_s) {
            let tmp = rebuild_module(
                &w,
                &insts,
                bound,
                info.const_end_idx,
                &extra_consts,
                &HashMap::from([(ts_s, b.clone())]),
                &fn_spans,
            );
            if let Some((bw, bi)) = to_words(&tmp) {
                for &(s, e) in &find_functions(&bi) {
                    if ops_of(&bw, bi[s])[1] == typed_st_id {
                        cfg_opt = FnCfg::parse(&bw, &bi, s, e);
                        break;
                    }
                }
            }
        } else {
            cfg_opt = FnCfg::parse(&w, &insts, ts_s, ts_e);
        }
        if let Some(mut cfg) = cfg_opt
            && let Some(n) = super::typed::specialize_typed_st_splat(
                &mut cfg,
                &mut info,
                typed_enc_id,
                &mut bound,
                &mut extra_consts,
            )
        {
            total.typed_st_splat += n;
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(ts_s, body);
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(
        &w,
        &insts,
        bound,
        info.const_end_idx,
        &extra_consts,
        &replacements,
        &fn_spans,
    );
    Some((out, total))
}

fn has_splat_typed_st_call(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    fn_spans: &[(usize, usize)],
    typed_st_id: u32,
) -> bool {
    let call_op = Op::FunctionCall as u32;
    for &(fs, fe) in fn_spans {
        for &i in &insts[fs..=fe] {
            if i.op == call_op {
                let o = ops_of(w, i);
                // OpFunctionCall %void %res %typed_st %base %off %len %fmt %v0 %v1 %v2 %v3
                if o.len() == 11
                    && o[2] == typed_st_id
                    && o[7] == o[8]
                    && o[8] == o[9]
                    && o[9] == o[10]
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_uc_ptr_ty(info: &ModInfo, ty: u32) -> bool {
    info.ptr_storage.get(&ty).is_some_and(|&(sc, _)| sc == SC_UNIFORM_CONSTANT)
}

fn is_psb_ptr_ty(info: &ModInfo, ty: u32) -> bool {
    info.ptr_storage.get(&ty).is_some_and(|&(sc, _)| sc == SC_PHYSICAL_STORAGE_BUFFER)
}

fn cse_uc_loads(cfg: &mut FnCfg, info: &ModInfo) -> usize {
    let mut uc_ptrs: HashSet<u32> = HashSet::new();
    for (&gid, &gty) in &info.globals {
        if is_uc_ptr_ty(info, gty) {
            uc_ptrs.insert(gid);
        }
    }
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if (inst[0] & 0xFFFF) == OP_ACCESS_CHAIN && is_uc_ptr_ty(info, inst[1]) {
                uc_ptrs.insert(inst[2]);
            }
        }
    }
    let mut subst: HashMap<u32, u32> = HashMap::new();
    let mut dom_ac: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut dom_ld: HashMap<(u32, u32), u32> = HashMap::new();
    let mut saved = 0usize;
    dom_walk_uc(0, cfg, info, &uc_ptrs, &mut dom_ac, &mut dom_ld, &mut subst, &mut saved);
    if saved > 0 {
        apply_subst_to_fn(cfg, &subst);
    }
    saved
}

#[allow(clippy::too_many_arguments)]
fn dom_walk_uc(
    b: usize,
    cfg: &mut FnCfg,
    info: &ModInfo,
    uc_ptrs: &HashSet<u32>,
    dom_ac: &mut HashMap<Vec<u32>, u32>,
    dom_ld: &mut HashMap<(u32, u32), u32>,
    subst: &mut HashMap<u32, u32>,
    saved: &mut usize,
) {
    let mut added_ac = Vec::new();
    let mut added_ld = Vec::new();
    let mut kept = Vec::with_capacity(cfg.blocks[b].insts.len());

    for mut inst in std::mem::take(&mut cfg.blocks[b].insts) {
        let op = inst[0] & 0xFFFF;
        if op == OP_ACCESS_CHAIN && is_uc_ptr_ty(info, inst[1]) {
            let mut key = Vec::with_capacity(inst.len());
            key.push(inst[1]);
            for &id in &inst[3..] {
                key.push(resolve(subst, id));
            }
            if let Some(&prev) = dom_ac.get(&key) {
                subst.insert(inst[2], prev);
                *saved += 1;
                continue;
            }
            dom_ac.insert(key.clone(), inst[2]);
            added_ac.push(key);
            kept.push(inst);
            continue;
        }
        if op == OP_LOAD && inst.len() == 4 && uc_ptrs.contains(&inst[3]) {
            let ptr = resolve(subst, inst[3]);
            let key = (inst[1], ptr);
            if let Some(&prev) = dom_ld.get(&key) {
                subst.insert(inst[2], prev);
                *saved += 1;
                continue;
            }
            inst[3] = ptr;
            dom_ld.insert(key, inst[2]);
            added_ld.push(key);
            kept.push(inst);
            continue;
        }
        kept.push(inst);
    }
    cfg.blocks[b].insts = kept;
    let children = cfg.dom_children[b].clone();
    for ch in children {
        dom_walk_uc(ch, cfg, info, uc_ptrs, dom_ac, dom_ld, subst, saved);
    }
    for k in added_ac {
        dom_ac.remove(&k);
    }
    for k in added_ld {
        dom_ld.remove(&k);
    }
}

fn is_psb_write_or_sync(inst: &[u32]) -> bool {
    let op = inst[0] & 0xFFFF;
    if is_barrier_or_call(op) {
        return true;
    }
    (op == Op::AtomicAnd as u32
        || op == Op::AtomicOr as u32
        || op == Op::AtomicIAdd as u32
        || op == Op::AtomicExchange as u32
        || op == Op::AtomicCompareExchange as u32
        || op == Op::AtomicSMax as u32
        || op == Op::AtomicSMin as u32
        || op == Op::AtomicUMax as u32
        || op == Op::AtomicUMin as u32
        || op == Op::AtomicXor as u32)
        || (op == OP_STORE && inst.len() >= 4)
}

fn cse_psb_loads(cfg: &mut FnCfg, info: &ModInfo) -> usize {
    let mut subst: HashMap<u32, u32> = HashMap::new();
    let mut saved = 0usize;
    for blk in &mut cfg.blocks {
        let mut ptr_addr: HashMap<u32, u32> = HashMap::new();
        let mut seen_ld: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut seen_c2p: HashMap<(u32, u32), u32> = HashMap::new();
        let mut kept = Vec::with_capacity(blk.insts.len());
        for mut inst in std::mem::take(&mut blk.insts) {
            if is_psb_write_or_sync(&inst) {
                seen_ld.clear();
                kept.push(inst);
                continue;
            }
            let op = inst[0] & 0xFFFF;
            if op == OP_CONVERT_U_TO_PTR && inst.len() == 4 && is_psb_ptr_ty(info, inst[1]) {
                let addr = resolve(&subst, inst[3]);
                if let Some(&prev) = seen_c2p.get(&(inst[1], addr)) {
                    subst.insert(inst[2], prev);
                    ptr_addr.insert(inst[2], addr);
                    saved += 1;
                    continue;
                }
                inst[3] = addr;
                seen_c2p.insert((inst[1], addr), inst[2]);
                ptr_addr.insert(inst[2], addr);
                kept.push(inst);
                continue;
            }
            if op == OP_LOAD
                && inst.len() >= 4
                && let Some(&addr) = ptr_addr.get(&resolve(&subst, inst[3]))
            {
                let mut key = Vec::with_capacity(inst.len());
                key.push(inst[1]);
                key.push(addr);
                key.extend_from_slice(&inst[4..]);
                if let Some(&prev) = seen_ld.get(&key) {
                    subst.insert(inst[2], prev);
                    saved += 1;
                    continue;
                }
                inst[3] = resolve(&subst, inst[3]);
                seen_ld.insert(key, inst[2]);
            }
            kept.push(inst);
        }
        blk.insts = kept;
    }
    if saved > 0 {
        apply_subst_to_fn(cfg, &subst);
    }
    saved
}

/// Lifts a repeated `if (%outer_cond) { if (%inner_cond) { load; imageWrite } else { ... } }`
/// guard to wrap a pure `OpImageWrite`-only tail ending at a unique `OpReturn`.
/// Inserts a fresh `outer_merge_lbl` so no two active selection constructs share a merge block.
fn hoist_repeated_img_write_loads(cfg: &mut FnCfg, info: &ModInfo, bound: &mut u32) -> usize {
    let match_inner = |b_idx: usize, cfg: &FnCfg| -> Option<(u32, u32, u32, usize)> {
        let blk = &cfg.blocks[b_idx];
        let term = blk.insts.last()?;
        if (term[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL || term.len() < 4 {
            return None;
        }
        let tb = &cfg.blocks[*cfg.label_to_blk.get(&term[2])?];
        let fb = &cfg.blocks[*cfg.label_to_blk.get(&term[3])?];
        if tb.insts.len() != 3 || fb.insts.len() != 3 {
            return None;
        }
        let (la, wa, ba) = (&tb.insts[0], &tb.insts[1], &tb.insts[2]);
        let (lb, wb, bb) = (&fb.insts[0], &fb.insts[1], &fb.insts[2]);
        if (la[0] & 0xFFFF) != OP_LOAD
            || (wa[0] & 0xFFFF) != OP_IMAGE_WRITE
            || (ba[0] & 0xFFFF) != OP_BRANCH
            || (lb[0] & 0xFFFF) != OP_LOAD
            || (wb[0] & 0xFFFF) != OP_IMAGE_WRITE
            || (bb[0] & 0xFFFF) != OP_BRANCH
            || ba[1] != bb[1]
            || la.len() != 4
            || lb.len() != 4
            || wa.len() < 4
            || wb.len() < 4
            || wa[1] != la[2]
            || wb[1] != lb[2]
            || !info.opaque_tys.contains(&la[1])
            || !info.opaque_tys.contains(&lb[1])
        {
            return None;
        }
        Some((term[1], la[3], lb[3], *cfg.label_to_blk.get(&ba[1])?))
    };

    type GuardKey = (u32, u32, u32, u32);
    let mut groups: HashMap<GuardKey, Vec<(usize, usize)>> = HashMap::new();
    for b in 0..cfg.blocks.len() {
        let blk = &cfg.blocks[b];
        if blk.insts.len() < 2 {
            continue;
        }
        let term = blk.insts.last().unwrap();
        if (term[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL || term.len() < 4 {
            continue;
        }
        let Some(&t_idx) = cfg.label_to_blk.get(&term[2]) else { continue };
        let Some(&m_idx) = cfg.label_to_blk.get(&term[3]) else { continue };
        let Some((ic, ac_a, ac_b, inner_m)) = match_inner(t_idx, cfg) else { continue };
        if cfg.blocks[inner_m].insts.len() != 1
            || (cfg.blocks[inner_m].insts[0][0] & 0xFFFF) != OP_BRANCH
            || cfg.blocks[inner_m].insts[0][1] != cfg.blocks[m_idx].label
        {
            continue;
        }
        groups.entry((term[1], ic, ac_a, ac_b)).or_default().push((b, m_idx));
    }

    let dom = |d: usize, u: usize, idom: &[Option<usize>]| -> bool {
        let mut cur = Some(u);
        while let Some(x) = cur {
            if x == d {
                return true;
            }
            cur = idom[x];
        }
        false
    };

    for ((outer_cond, ic, ac_a, ac_b), sites) in groups {
        if sites.len() < 3 {
            continue;
        }
        let (first_b, first_m) = sites[0];
        if !sites[1..].iter().all(|&(s, _)| dom(first_m, s, &cfg.idom)) {
            continue;
        }
        if sites.iter().any(|&(s, _)| cfg.blocks[s].merge.is_some_and(|(op, _)| op != OP_SELECTION_MERGE)) {
            continue;
        }
        let mut stack = vec![first_b];
        let mut seen = HashSet::new();
        let mut reach_end = Vec::new();
        let mut pure_writes_only = true;
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            reach_end.push(u);
            if u != first_b {
                for inst in &cfg.blocks[u].insts {
                    let op = inst[0] & 0xFFFF;
                    if op == OP_STORE
                        || is_psb_write_or_sync(inst)
                        || (op == OP_LOAD
                            && inst.len() >= 4
                            && inst[3] != ac_a
                            && inst[3] != ac_b)
                    {
                        pure_writes_only = false;
                        break;
                    }
                }
            }
            if !pure_writes_only {
                break;
            }
            stack.extend(cfg.blocks[u].succs.iter().copied());
        }
        if !pure_writes_only {
            continue;
        }
        let mut ret_blocks = Vec::new();
        let mut has_phi = false;
        for &u in &reach_end {
            if u != first_b
                && cfg.blocks[u].insts.iter().any(|i| (i[0] & 0xFFFF) == Op::Phi as u32)
            {
                has_phi = true;
                break;
            }
            if cfg.blocks[u].insts.last().is_some_and(|i| (i[0] & 0xFFFF) == Op::Return as u32) {
                ret_blocks.push(u);
            }
        }
        if has_phi || ret_blocks.len() != 1 || cfg.blocks[ret_blocks[0]].insts.len() != 1 {
            continue;
        }
        let ret_idx = ret_blocks[0];
        let has_external_entry = cfg.blocks.iter().enumerate().any(|(i, blk)| {
            !seen.contains(&i)
                && blk.succs.iter().any(|s| *s != first_b && *s != ret_idx && seen.contains(s))
        });
        if has_external_entry {
            continue;
        }
        let first_insts = std::mem::take(&mut cfg.blocks[first_b].insts);
        let Some(merge_pos) = first_insts.iter().position(|i| (i[0] & 0xFFFF) == OP_SELECTION_MERGE)
        else {
            cfg.blocks[first_b].insts = first_insts;
            continue;
        };
        let orig_then_lbl = first_insts[merge_pos + 1][2];
        // Also try splitting the pure image-write tail by `inner_cond` so each
        // `UniformConstant` image handle (`ac_a`, `ac_b`) is loaded ONCE instead of 9x!
        if let Some(saved) = super::typed::hoist_inner_img_loads(
            cfg,
            info,
            first_b,
            first_insts[..merge_pos].to_vec(),
            orig_then_lbl,
            ret_idx,
            &reach_end,
            outer_cond,
            ic,
            ac_a,
            ac_b,
            bound,
        ) {
            return saved;
        }
        let enter_lbl = *bound;
        *bound += 1;
        let outer_merge_lbl = *bound;
        *bound += 1;

        let mut new_first = first_insts[..merge_pos].to_vec();
        new_first.push(encode(OP_SELECTION_MERGE, &[outer_merge_lbl, 0]));
        new_first.push(encode(OP_BRANCH_CONDITIONAL, &[outer_cond, enter_lbl, outer_merge_lbl]));
        cfg.blocks[first_b].insts = new_first;
        cfg.blocks[ret_idx].insts = vec![encode(OP_BRANCH, &[outer_merge_lbl])];

        let mut lifted = 0usize;
        for &u in &reach_end {
            if u == first_b || u == ret_idx {
                continue;
            }
            let len = cfg.blocks[u].insts.len();
            if len >= 2
                && (cfg.blocks[u].insts[len - 2][0] & 0xFFFF) == OP_SELECTION_MERGE
                && (cfg.blocks[u].insts[len - 1][0] & 0xFFFF) == OP_BRANCH_CONDITIONAL
                && cfg.blocks[u].insts[len - 1][1] == outer_cond
            {
                let t_lbl = cfg.blocks[u].insts[len - 1][2];
                cfg.blocks[u].insts.truncate(len - 2);
                cfg.blocks[u].insts.push(encode(OP_BRANCH, &[t_lbl]));
                lifted += 1;
            }
        }
        cfg.blocks.insert(
            first_b + 1,
            Block {
                label: enter_lbl,
                insts: vec![encode(OP_BRANCH, &[orig_then_lbl])],
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            },
        );
        cfg.blocks.push(Block {
            label: outer_merge_lbl,
            insts: vec![encode(Op::Return as u32, &[])],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        rebuild_cfg_edges(cfg);
        return lifted;
    }
    0
}

pub(super) fn rebuild_cfg_edges(cfg: &mut FnCfg) {
    cfg.label_to_blk.clear();
    for (i, blk) in cfg.blocks.iter_mut().enumerate() {
        cfg.label_to_blk.insert(blk.label, i);
        blk.succs.clear();
        blk.preds.clear();
    }
    for b in 0..cfg.blocks.len() {
        if let Some(term) = cfg.blocks[b].insts.last() {
            for t in branch_targets(term[0] & 0xFFFF, &term[1..]) {
                if let Some(&s) = cfg.label_to_blk.get(&t) {
                    cfg.blocks[b].succs.push(s);
                    cfg.blocks[s].preds.push(b);
                }
            }
        }
    }
}

fn resolve(subst: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut steps = 0;
    while let Some(&n) = subst.get(&id) {
        if n == id || steps > 64 {
            break;
        }
        id = n;
        steps += 1;
    }
    id
}
