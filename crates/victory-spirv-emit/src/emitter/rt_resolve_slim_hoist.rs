//! O(N) common-dominator (LCA) sibling hoisting of repeated pure expressions
//! and immutable `UniformConstant` / `NonWritable` `StorageBuffer` accesses
//! for [`super::rt_resolve_slim`].
//!
//! `CS_RaytracingResolve` shaders (especially `5cfa847a`: 771 global pure
//! duplicates across sibling branches + 142 duplicate descriptor loads;
//! `0f82c700`: 105 pure duplicates + 54 duplicate root-table loads) guard
//! descriptor lookups and pointer-guard range checks inside sibling branches,
//! hiding them from ordinary dominator-tree GVN.
//!
//! Safety invariants:
//! - Only strictly pure, non-trapping ops and immutable (`UniformConstant` /
//!   never-written `NonWritable` `StorageBuffer`) `OpAccessChain`+`OpLoad` are
//!   hoisted.
//! - The LCA `home` block must satisfy `loop_depth[home] <= min(loop_depth[s])`
//!   so we never hoist an expression into a deeper loop.
//! - Every operand must be module-level or defined in a block strictly
//!   dominating `home` (or earlier in `home` before the terminator).
//! - Insertion always precedes `OpSelectionMerge`, `OpLoopMerge`, and the block
//!   terminator.
//! - `NoContraction` and `NonUniform` decorations are preserved on the hoisted
//!   instruction.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_DECORATE, OP_LOOP_MERGE, OP_SELECTION_MERGE};
use super::super::hoist_gate::{Gate, Widths};
use super::ir::{
    FnIr, ModIr, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_UTOPTR, OP_EXT_INST, OP_FNEGATE, OP_IADD, OP_IEQ, OP_IMUL, OP_INEQ, OP_ISUB,
    OP_LOAD, OP_LOG_AND, OP_LOG_NOT, OP_LOG_OR, OP_SCONVERT, OP_SELECT, OP_SGE, OP_SGT, OP_SHL,
    OP_SHR_A, OP_SHR_L, OP_SLE, OP_SLT, OP_UCONVERT, OP_UGE, OP_UGT, OP_ULE, OP_ULT, build_cfg,
    compute_idom, enc, inst_def, inst_op, is_pure_ext_id, rewrite_map, visit_inst_values,
};
use super::meta::{DEC_NON_UNIFORM, MemMeta, compute_dom_depth, compute_loop_depth, dom_lca, dominates};

const MAX_ROUNDS: usize = 6;
const MAX_HOISTS_PER_ROUND: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HoistStats {
    pub(crate) hoisted: usize,
    pub(crate) sites_removed: usize,
}

impl HoistStats {
    pub(crate) fn any(self) -> bool {
        self.hoisted > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.hoisted += o.hoisted;
        self.sites_removed += o.sites_removed;
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct HoistKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

fn is_comm_hoist(op: u32) -> bool {
    matches!(
        op,
        OP_IADD
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_IEQ
            | OP_INEQ
            | OP_LOG_AND
            | OP_LOG_OR
    )
}

fn is_pure_hoistable(inst: &[u32], glsl: u32) -> bool {
    let op = inst_op(inst);
    matches!(
        op,
        OP_UCONVERT
            | OP_SCONVERT
            | OP_BITCAST
            | OP_CONVERT_UTOPTR
            | OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_SHL
            | OP_SHR_L
            | OP_SHR_A
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_IEQ
            | OP_INEQ
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGE
            | OP_SLT
            | OP_SLE
            | OP_SGT
            | OP_SGE
            | OP_LOG_AND
            | OP_LOG_OR
            | OP_LOG_NOT
            | OP_SELECT
            | OP_FNEGATE
            | OP_COMPOSITE_EXTRACT
    ) || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FMul as u32
        || op == Op::FAdd as u32
        || op == Op::FSub as u32
        || op == Op::ConvertSToF as u32
        || op == Op::ConvertUToF as u32
        || op == Op::ConvertFToS as u32
        || op == Op::ConvertFToU as u32
        || op == Op::Not as u32
        || op == Op::SNegate as u32
        || (op == OP_EXT_INST && inst.len() >= 5 && inst[3] == glsl && is_pure_ext_id(inst[4]))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HoistCfg {
    pub(super) min_sites: usize,
    pub(super) allow_entry: bool,
    pub(super) max_span: Option<usize>,
    pub(super) gated_cap: Option<u32>,
}

pub(super) fn run(bytes: &[u8], cfg: HoistCfg) -> Option<(Vec<u8>, HoistStats)> {
    let widths = cfg
        .gated_cap
        .and_then(|_| super::super::guard_spv::to_words(bytes))
        .map(|(w, insts)| Widths::of(&w, &insts));
    let mut m = ModIr::parse(bytes)?;
    let meta = MemMeta::from_mod(&m);
    let glsl = m.glsl_ext;
    let mut stats = HoistStats::default();
    let mut promote_nc = Vec::new();
    let mut promote_nu = Vec::new();
    let mut nu_ids = meta.non_uniform_ids.clone();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        if f.blocks.len() < 3 {
            continue;
        }
        for _ in 0..MAX_ROUNDS {
            let st = hoist_fn_round(
                f,
                &m,
                &meta,
                glsl,
                cfg,
                widths.as_ref(),
                &mut nu_ids,
                &mut promote_nc,
                &mut promote_nu,
            );
            if !st.any() {
                break;
            }
            stats.add(st);
        }
    }
    m.funcs = fns;
    for id in promote_nc {
        m.mark_no_contraction(id);
    }
    let mut seen_nu = meta.non_uniform_ids.clone();
    let dec_pos = m
        .preamble
        .iter()
        .position(|i| matches!(inst_op(i), 19..=39 | 41..=53))
        .unwrap_or(m.preamble.len());
    let mut new_nu = Vec::new();
    for id in promote_nu {
        if seen_nu.insert(id) {
            new_nu.push(enc(OP_DECORATE, &[id, DEC_NON_UNIFORM]));
        }
    }
    if !new_nu.is_empty() {
        m.preamble.splice(dec_pos..dec_pos, new_nu);
    }
    stats.any().then(|| (m.finish(), stats))
}

#[allow(clippy::too_many_arguments)]
fn hoist_fn_round(
    f: &mut FnIr,
    m: &ModIr,
    meta: &MemMeta,
    glsl: u32,
    cfg: HoistCfg,
    widths: Option<&Widths>,
    nu_ids: &mut HashSet<u32>,
    promote_nc: &mut Vec<u32>,
    promote_nu: &mut Vec<u32>,
) -> HoistStats {
    let n = f.blocks.len();
    let (idom, _) = compute_idom(&f.blocks);
    let dom_d = compute_dom_depth(&idom);
    let loop_d = compute_loop_depth(f);
    let mut gate = match (cfg.gated_cap, widths) {
        (Some(cap), Some(ws)) => {
            let (_, preds) = build_cfg(&f.blocks);
            let views: Vec<_> = f
                .blocks
                .iter()
                .map(|(l, body)| (*l, body.iter().map(Vec::as_slice)))
                .collect();
            Some(Gate::new(ws, &views, preds, Some(cap)))
        }
        _ => None,
    };

    // Build def -> (bi, ii) and immutable pointer set (forward order covers most chains; 2 passes).
    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    for _ in 0..2 {
        for (_, body) in &f.blocks {
            for inst in body {
                if let Some(d) = inst_def(inst)
                    && meta.is_immutable_ac(inst, m, &imm_ptrs)
                {
                    imm_ptrs.insert(d);
                }
            }
        }
    }

    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut def_pos: HashMap<u32, usize> = HashMap::default();
    let mut groups: HashMap<HoistKey, Vec<(usize, usize, u32)>> = HashMap::default();
    let mut group_order: Vec<HoistKey> = Vec::new();

    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if dom_d[bi] == usize::MAX {
            continue;
        }
        for (ii, inst) in body.iter().enumerate() {
            let Some(rid) = inst_def(inst) else { continue };
            def_blk.insert(rid, bi);
            def_pos.insert(rid, ii);
            let op = inst_op(inst);
            let hoistable = is_pure_hoistable(inst, glsl)
                || meta.is_immutable_ac(inst, m, &imm_ptrs)
                || (op == OP_LOAD
                    && inst.len() >= 4
                    && !MemMeta::is_volatile_load(inst)
                    && (imm_ptrs.contains(&inst[3]) || meta.is_immutable_var(inst[3])));
            if !hoistable || inst.len() < 4 {
                continue;
            }
            let mut args = inst[3..].to_vec();
            if is_comm_hoist(op) && args.len() == 2 && args[0] > args[1] {
                args.swap(0, 1);
            }
            let key = HoistKey { op, ty: inst[1], args };
            let entry = groups.entry(key.clone()).or_insert_with(|| {
                group_order.push(key);
                Vec::new()
            });
            entry.push((bi, ii, rid));
        }
    }

    // Track insertion points per block (before OpSelectionMerge/OpLoopMerge/terminator).
    let insert_idx = |body: &[Vec<u32>]| -> usize {
        let mut at = body.len().saturating_sub(1);
        while at > 0
            && matches!(inst_op(&body[at - 1]), OP_SELECTION_MERGE | OP_LOOP_MERGE)
        {
            at -= 1;
        }
        at
    };

    // When pressure-gated, order candidates by leverage (loads & address ops
    // first, high fan-in, narrow width) so high-value hoists get slack first.
    if let Some(ws) = widths {
        group_order.sort_by_key(|k| {
            let tier = match k.op {
                OP_LOAD => 0u8,
                OP_CONVERT_UTOPTR | OP_COMPOSITE_EXTRACT => 1,
                _ => 2,
            };
            let n_sites = groups.get(k).map_or(0, Vec::len);
            let w = ws.word_of(k.ty).max(1);
            (tier, std::cmp::Reverse(n_sites), w, k.op)
        });
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut to_insert: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut kill: HashSet<(usize, usize)> = HashSet::default();
    let mut hoisted_ids: HashSet<u32> = HashSet::default();
    let mut st = HoistStats::default();

    for key in group_order {
        if st.hoisted >= MAX_HOISTS_PER_ROUND {
            break;
        }
        let Some(sites) = groups.get(&key) else { continue };
        if sites.len() < cfg.min_sites {
            continue;
        }
        // Compute LCA `home` across all sites.
        let mut home = sites[0].0;
        let mut min_ld = loop_d[home];
        let mut max_bi = home;
        let mut ok = true;
        for &(bi, _, _) in &sites[1..] {
            min_ld = min_ld.min(loop_d[bi]);
            max_bi = max_bi.max(bi);
            match dom_lca(home, bi, &idom, &dom_d) {
                Some(lca) => home = lca,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || home >= n || loop_d[home] > min_ld {
            continue;
        }
        if !cfg.allow_entry && home == 0 {
            continue;
        }
        if let Some(span) = cfg.max_span
            && max_bi.saturating_sub(home) > span
        {
            continue;
        }
        // Require at least 2 distinct sites strictly dominated by or at `home`
        // (avoid hoisting into a block that already computes it — GVN handles that,
        // unless we reuse the existing site inside `home`).
        let existing_in_home = sites.iter().copied().find(|&(bi, _, _)| bi == home);
        let template_site = existing_in_home.unwrap_or(sites[0]);
        let template = &f.blocks[template_site.0].1[template_site.1];

        // Verify all value operands are module-level or strictly dominate `home`
        // (or are defined in `home` before `insert_idx`, or earlier hoisted).
        let home_ins = insert_idx(&f.blocks[home].1);
        let mut ops_dom = true;
        let mut uses_unhoisted_in_home = false;
        visit_inst_values(template, |u| {
            if hoisted_ids.contains(&u) {
                return;
            }
            if let Some(&db) = def_blk.get(&u) {
                if db == home {
                    if def_pos.get(&u).copied().unwrap_or(usize::MAX) >= home_ins {
                        ops_dom = false;
                    } else {
                        uses_unhoisted_in_home = true;
                    }
                } else if !dominates(db, home, &idom, &dom_d) {
                    ops_dom = false;
                }
            }
        });
        let _ = uses_unhoisted_in_home;
        if !ops_dom {
            continue;
        }

        // If any operand was already rewritten in this round, skip until next round.
        let mut op_remapped = false;
        visit_inst_values(template, |u| {
            if remap.contains_key(&u) || hoisted_ids.contains(&u) {
                op_remapped = true;
            }
        });
        if op_remapped {
            continue;
        }

        // Do not double-process a site killed by an earlier hoist in this round.
        if sites.iter().any(|&(bi, ii, _)| kill.contains(&(bi, ii))) {
            continue;
        }

        let winner_id = if let Some((_, _, eid)) = existing_in_home {
            // Existing copy in `home` must appear before `sites` — guaranteed since
            // `home` dominates all other sites (for sibling sites inside `home`, we only
            // reuse if `existing_in_home` is the earliest occurrence in `home`).
            let earliest_in_home = sites
                .iter()
                .filter(|&&(bi, _, _)| bi == home)
                .map(|&(_, ii, _)| ii)
                .min()
                .unwrap();
            if template_site.1 != earliest_in_home {
                continue;
            }
            if let Some(g) = gate.as_mut() {
                let mut args = Vec::new();
                visit_inst_values(template, |u| args.push(u));
                if !g.admit(home, Some(eid), sites, &args) {
                    continue;
                }
            }
            eid
        } else {
            if let Some(g) = gate.as_mut() {
                let mut args = Vec::new();
                visit_inst_values(template, |u| args.push(u));
                if !g.admit(home, None, sites, &args) {
                    continue;
                }
            }
            // Emit hoisted clone into `home` right before merges/terminator.
            let winner = template[2];
            let hoisted_inst = template.clone();
            to_insert.entry(home).or_default().push(hoisted_inst);
            hoisted_ids.insert(winner);
            kill.insert((template_site.0, template_site.1));
            winner
        };

        let mut any_nc = false;
        let mut any_nu = false;
        let mut removed_here = 0usize;
        for &(bi, ii, rid) in sites {
            if m.no_contraction.contains(&rid) {
                any_nc = true;
            }
            if nu_ids.contains(&rid) {
                any_nu = true;
            }
            if rid != winner_id {
                remap.insert(rid, winner_id);
                kill.insert((bi, ii));
                removed_here += 1;
            }
        }
        if any_nc && !m.no_contraction.contains(&winner_id) {
            promote_nc.push(winner_id);
        }
        if any_nu && nu_ids.insert(winner_id) {
            promote_nu.push(winner_id);
        }
        if removed_here > 0 {
            st.hoisted += 1;
            st.sites_removed += removed_here;
        }
    }

    if !st.any() {
        return st;
    }

    // Apply removals and insertions cleanly.
    for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
        let ins_at = insert_idx(body);
        let extras = to_insert.remove(&bi);
        if extras.is_none() && !(0..body.len()).any(|ii| kill.contains(&(bi, ii))) {
            continue;
        }
        let mut rebuilt = Vec::with_capacity(body.len() + extras.as_ref().map_or(0, Vec::len));
        let mut inserted = false;
        for (ii, inst) in body.drain(..).enumerate() {
            if !inserted && ii == ins_at
                && let Some(ref ex) = extras
            {
                rebuilt.extend(ex.iter().cloned());
                inserted = true;
            }
            if !kill.contains(&(bi, ii)) {
                rebuilt.push(inst);
            }
        }
        if !inserted
            && let Some(ex) = extras
        {
            rebuilt.extend(ex);
        }
        *body = rebuilt;
    }

    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    st
}
