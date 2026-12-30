//! Per-candidate `hoist_gate::Gate::admit` pressure-gated read-only memory GVN
//! for [`super::rt_resolve_slim`].
//!
//! Unlocks duplicate `UniformConstant`, `NonWritable` `StorageBuffer`, and
//! alias-safe `PhysicalStorageBuffer` load deduplication in shaders where
//! deduplicating all sites at once would exceed `initial_peak`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::super::hoist_gate::{Gate, Widths};
use super::super::ir::{FnIr, ModIr, OP_LOAD, build_cfg, compute_idom, inst_def, inst_op, rewrite_map};
use super::super::meta::{DEC_NON_UNIFORM, MemMeta};
use super::{AcKey, LoadKey, MemStats, collect_ptr_info, compute_write_may_precede, is_psb_clobber};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tier {
    ImmLoad = 0,
    PsbLoad = 1,
    ImmAc = 2,
}

struct Cand {
    tier: Tier,
    prev_bi: usize,
    prev_ii: usize,
    prev_id: u32,
    dup_bi: usize,
    dup_ii: usize,
    dup_id: u32,
    ty: u32,
}

pub(in super::super) fn run_gated(bytes: &[u8], cap: u32) -> Option<(Vec<u8>, MemStats)> {
    let (w, insts) = super::super::super::guard_spv::to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let mut m = ModIr::parse(bytes)?;
    let meta = MemMeta::from_mod(&m);
    let mut stats = MemStats::default();
    let mut promote_nu: Vec<u32> = Vec::new();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        if f.blocks.is_empty() {
            continue;
        }
        stats.add(opt_fn_gated(f, &m, &meta, &widths, cap, &mut promote_nu));
    }
    m.funcs = fns;
    let mut seen_nu = meta.non_uniform_ids.clone();
    let dec_pos = m
        .preamble
        .iter()
        .position(|i| matches!(inst_op(i), 19..=39 | 41..=53))
        .unwrap_or(m.preamble.len());
    let mut new_nu_decs = Vec::new();
    for id in promote_nu {
        if seen_nu.insert(id) {
            new_nu_decs.push(super::super::ir::enc(
                super::super::super::guard_spv::OP_DECORATE,
                &[id, DEC_NON_UNIFORM],
            ));
        }
    }
    if !new_nu_decs.is_empty() {
        m.preamble.splice(dec_pos..dec_pos, new_nu_decs);
    }
    stats.any().then(|| (m.finish(), stats))
}

fn opt_fn_gated(
    f: &mut FnIr,
    m: &ModIr,
    meta: &MemMeta,
    widths: &Widths,
    cap: u32,
    promote_nu: &mut Vec<u32>,
) -> MemStats {
    let mut st = MemStats::default();
    let n = f.blocks.len();
    let (ptr_sc, u2p_addr) = collect_ptr_info(f, m);
    let (has_write, write_may_precede) = compute_write_may_precede(f, &ptr_sc);
    let (_, preds) = build_cfg(&f.blocks);
    let (_, children) = compute_idom(&f.blocks);

    let mut nu_ids = meta.non_uniform_ids.clone();
    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    let mut imm_ptrs_undo: Vec<u32> = Vec::new();
    let mut ac_tbl: HashMap<AcKey, (usize, usize, u32)> = HashMap::default();
    let mut ac_undo: Vec<AcKey> = Vec::new();
    let mut imm_ld_tbl: HashMap<LoadKey, (usize, usize, u32)> = HashMap::default();
    let mut imm_ld_undo: Vec<LoadKey> = Vec::new();
    let mut psb_ld_tbl: HashMap<LoadKey, (usize, usize, u32)> = HashMap::default();
    let mut psb_ld_undo: Vec<LoadKey> = Vec::new();
    let mut cands: Vec<Cand> = Vec::new();

    // First collect all valid dominator-tree dedup pairs (without mutating yet).
    let mut stack: Vec<(usize, bool, usize, usize, usize, usize)> = vec![(0, false, 0, 0, 0, 0)];
    let mut visited = vec![false; n];
    while let Some((bi, exiting, ip0, ac0, il0, pl0)) = stack.pop() {
        if exiting {
            while imm_ptrs_undo.len() > ip0 {
                if let Some(id) = imm_ptrs_undo.pop() {
                    imm_ptrs.remove(&id);
                }
            }
            while ac_undo.len() > ac0 {
                if let Some(k) = ac_undo.pop() {
                    ac_tbl.remove(&k);
                }
            }
            while imm_ld_undo.len() > il0 {
                if let Some(k) = imm_ld_undo.pop() {
                    imm_ld_tbl.remove(&k);
                }
            }
            while psb_ld_undo.len() > pl0 {
                if let Some(k) = psb_ld_undo.pop() {
                    psb_ld_tbl.remove(&k);
                }
            }
            continue;
        }
        if visited[bi] {
            continue;
        }
        visited[bi] = true;
        let ip0 = imm_ptrs_undo.len();
        let ac0 = ac_undo.len();
        let il0 = imm_ld_undo.len();
        let pl0 = psb_ld_undo.len();
        let psb_dom_ok = !write_may_precede[bi];
        let mut psb_local: HashMap<LoadKey, (usize, usize, u32)> = HashMap::default();
        let mut dirty_in_blk = false;

        for (ii, inst) in f.blocks[bi].1.iter().enumerate() {
            let op = inst_op(inst);
            if is_psb_clobber(inst, &ptr_sc) {
                dirty_in_blk = true;
                psb_local.clear();
                continue;
            }
            let Some(rid) = inst_def(inst) else { continue };
            if meta.is_immutable_ac(inst, m, &imm_ptrs) {
                let key = AcKey { op, ptr_ty: inst[1], args: inst[3..].to_vec() };
                if let Some(&(pbi, pii, pid)) = ac_tbl.get(&key) {
                    cands.push(Cand {
                        tier: Tier::ImmAc,
                        prev_bi: pbi,
                        prev_ii: pii,
                        prev_id: pid,
                        dup_bi: bi,
                        dup_ii: ii,
                        dup_id: rid,
                        ty: inst[1],
                    });
                } else {
                    if imm_ptrs.insert(rid) {
                        imm_ptrs_undo.push(rid);
                    }
                    ac_tbl.insert(key.clone(), (bi, ii, rid));
                    ac_undo.push(key);
                }
                continue;
            }
            if op == OP_LOAD && inst.len() >= 4 && !MemMeta::is_volatile_load(inst) {
                let ptr = inst[3];
                if imm_ptrs.contains(&ptr) || meta.is_immutable_var(ptr) {
                    let key = LoadKey { ty: inst[1], ptr, extra: inst[4..].to_vec() };
                    if let Some(&(pbi, pii, pid)) = imm_ld_tbl.get(&key) {
                        cands.push(Cand {
                            tier: Tier::ImmLoad,
                            prev_bi: pbi,
                            prev_ii: pii,
                            prev_id: pid,
                            dup_bi: bi,
                            dup_ii: ii,
                            dup_id: rid,
                            ty: inst[1],
                        });
                    } else {
                        imm_ld_tbl.insert(key.clone(), (bi, ii, rid));
                        imm_ld_undo.push(key);
                    }
                    continue;
                }
                if ptr_sc.get(&ptr).copied() == Some(StorageClass::PhysicalStorageBuffer as u32)
                    && let Some(&addr) = u2p_addr.get(&ptr)
                {
                    let key = LoadKey { ty: inst[1], ptr: addr, extra: inst[4..].to_vec() };
                    if psb_dom_ok && !dirty_in_blk {
                        let hit = psb_ld_tbl.get(&key).or_else(|| psb_local.get(&key)).copied();
                        if let Some((pbi, pii, pid)) = hit {
                            cands.push(Cand {
                                tier: Tier::PsbLoad,
                                prev_bi: pbi,
                                prev_ii: pii,
                                prev_id: pid,
                                dup_bi: bi,
                                dup_ii: ii,
                                dup_id: rid,
                                ty: inst[1],
                            });
                        } else if !has_write[bi] {
                            psb_ld_tbl.insert(key.clone(), (bi, ii, rid));
                            psb_ld_undo.push(key);
                        } else {
                            psb_local.insert(key, (bi, ii, rid));
                        }
                    } else if let Some(&(pbi, pii, pid)) = psb_local.get(&key) {
                        cands.push(Cand {
                            tier: Tier::PsbLoad,
                            prev_bi: pbi,
                            prev_ii: pii,
                            prev_id: pid,
                            dup_bi: bi,
                            dup_ii: ii,
                            dup_id: rid,
                            ty: inst[1],
                        });
                    } else {
                        psb_local.insert(key, (bi, ii, rid));
                    }
                }
            }
        }
        stack.push((bi, true, ip0, ac0, il0, pl0));
        for &c in children[bi].iter().rev() {
            stack.push((c, false, 0, 0, 0, 0));
        }
    }

    if cands.is_empty() {
        return st;
    }
    // Pressure-aware ordering: same-block first, then immutable loads, PSB loads, ACs;
    // within each tier prefer narrow width and short block span.
    cands.sort_by_key(|c| {
        let same_blk = u8::from(c.prev_bi != c.dup_bi);
        let w = widths.word_of(c.ty).max(1);
        let span = c.dup_bi.abs_diff(c.prev_bi);
        (same_blk, c.tier, w, span, c.dup_bi, c.dup_ii)
    });

    let views: Vec<_> = f
        .blocks
        .iter()
        .map(|(l, body)| (*l, body.iter().map(Vec::as_slice)))
        .collect();
    let mut gate = Gate::new(widths, &views, preds, Some(cap));
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut kill: HashSet<(usize, usize)> = HashSet::default();

    for c in cands {
        let list = [(c.prev_bi, c.prev_ii, c.prev_id), (c.dup_bi, c.dup_ii, c.dup_id)];
        if !gate.admit(c.prev_bi, Some(c.prev_id), &list, &[]) {
            continue;
        }
        if nu_ids.contains(&c.dup_id) && nu_ids.insert(c.prev_id) {
            promote_nu.push(c.prev_id);
        }
        remap.insert(c.dup_id, c.prev_id);
        kill.insert((c.dup_bi, c.dup_ii));
        match c.tier {
            Tier::ImmAc => st.ac_deduped += 1,
            Tier::ImmLoad => st.imm_loads_deduped += 1,
            Tier::PsbLoad => st.psb_loads_deduped += 1,
        }
    }

    if !kill.is_empty() {
        for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&(bi, idx));
                idx += 1;
                keep
            });
        }
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    st
}
