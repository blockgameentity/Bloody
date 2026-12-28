//! `VICTORY_REG_SINK_MESH=1` (default OFF; keyed in both shader caches): general, strictly sound
//! pressure-driven sinking and split-range rematerialization for Mesh shaders (runs in `post_licm`
//! after `cull_mesh_slim`).
//!
//! Cuts peak CFG live dwords (and thus NVIDIA register allocation / warp occupancy) without
//! spilling to local memory:
//! 1. **Zero-duplication dominator sinking:** moves pure ops and immutable/kill-free read-only
//!    loads down to `clamp_to_depth(def_b, LCA(uses))` when that leaves the peak block lower.
//! 2. **Split-range rematerialization + local CSE + shared-slice bundling:** keeps the original
//!    for early uses and emits a deduplicated clone DAG at the clamped dominator cluster(s) of
//!    late uses — using exact post-order CSE keying and inserting before each block's earliest
//!    local use so later rounds can rematerialize operands stopped at earlier.
//! 3. **Exact dead-instruction sweep:** removes dead pure ops, `OpAccessChain`, `OpUMulExtended`,
//!    and dead read-only loads, and strips annotations for deleted IDs.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION, OP_LABEL, find_functions,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::reg_sink_mesh_live::{Block, Cfg, END, Liveness};
use super::reg_sink_mesh_meta::{
    CseKey, ModMeta, OP_CONSTANT, OP_MEMBER_DECORATE, OP_TYPE_INT, OP_TYPE_POINTER, PtrInfo,
    compute_sb_ro, scan_meta, sweep_dce,
};
use super::reg_sink_mesh_plan::{build_cse_prefix, cse_key_nc, pick_best};
use crate::module::Stage;

/// Only run on functions whose initial peak live dwords exceed this threshold.
const TRIGGER_PEAK: u32 = 136;
/// Stop refining once peak live dwords drops to or below this threshold.
const TARGET_PEAK: u32 = 116;
/// Maximum module body growth (percentage of initial body instructions).
const MAX_GROWTH_PCT: usize = 12;
const MAX_ROUNDS: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) initial_peak: u32,
    pub(super) final_peak: u32,
    pub(super) sunk: usize,
    pub(super) remat: usize,
    pub(super) cloned_ops: usize,
    pub(super) dce_removed: usize,
}

impl Stats {
    pub(super) fn changed(self) -> bool {
        self.sunk + self.remat > 0
    }
}

/// Whether `VICTORY_REG_SINK_MESH` is enabled (default OFF; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_REG_SINK_MESH").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies the pass in place when `VICTORY_REG_SINK_MESH=1` and `stage == Stage::Mesh`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Mesh
        && enabled()
        && let Some((out, _)) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the pass on `bytes`, returning `None` if unsafe, below trigger peak, or unchanged.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.unsafe_mod {
        return None;
    }
    let funcs = find_functions(&insts);
    compute_sb_ro(&w, &insts, &funcs, &mut meta);
    let mut bound = w[3];
    let mut deleted: HashSet<u32> = HashSet::new();
    let mut new_nc_decs: Vec<u32> = Vec::new();
    let mut blobs: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut total = Stats::default();
    for &(fs, fe) in &funcs {
        if let Some((words, st)) =
            optimize_fn(&w, &insts[fs..=fe], &meta, &mut bound, &mut deleted, &mut new_nc_decs)
        {
            total.initial_peak = total.initial_peak.max(st.initial_peak);
            total.final_peak = total.final_peak.max(st.final_peak);
            total.sunk += st.sunk;
            total.remat += st.remat;
            total.cloned_ops += st.cloned_ops;
            total.dce_removed += st.dce_removed;
            blobs.push((fs, fe, words));
        }
    }
    if !total.changed() {
        return None;
    }
    let dec_at = insts
        .iter()
        .rposition(|i| {
            matches!(
                i.op,
                OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING
            )
        })
        .map(|i| i + 1)
        .or_else(|| {
            insts
                .iter()
                .position(|i| matches!(i.op, OP_TYPE_INT | OP_TYPE_POINTER | OP_FUNCTION | OP_CONSTANT))
        })
        .unwrap_or(insts.len());
    let mut out = Vec::with_capacity(w.len() + total.cloned_ops * 6 + new_nc_decs.len() * 3);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let (mut bi, mut idx) = (0usize, 0usize);
    while idx <= insts.len() {
        if idx == dec_at {
            for id in &new_nc_decs {
                out.extend_from_slice(&[
                    (3u32 << 16) | OP_DECORATE,
                    *id,
                    Decoration::NoContraction as u32,
                ]);
            }
        }
        if idx == insts.len() {
            break;
        }
        if bi < blobs.len() && idx == blobs[bi].0 {
            out.extend_from_slice(&blobs[bi].2);
            idx = blobs[bi].1 + 1;
            bi += 1;
            continue;
        }
        let inst = insts[idx];
        if !(is_id_annotation(inst.op)
            && ops_of(&w, inst).first().is_some_and(|t| deleted.contains(t)))
        {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
        idx += 1;
    }
    Some((to_bytes(&out), total))
}

fn optimize_fn(
    w: &[u32],
    slice: &[Inst],
    meta: &ModMeta,
    bound: &mut u32,
    deleted: &mut HashSet<u32>,
    new_nc_decs: &mut Vec<u32>,
) -> Option<(Vec<u32>, Stats)> {
    let (mut prefix, mut blocks, mut fn_end, mut in_body) =
        (Vec::new(), Vec::<Block>::new(), Vec::new(), false);
    for &i in slice {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL {
            in_body = true;
            blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
        } else if !in_body {
            prefix.push(words);
        } else if i.op == Op::FunctionEnd as u32 {
            fn_end = words;
        } else if let Some(b) = blocks.last_mut() {
            b.insts.push(words);
        }
    }
    if blocks.is_empty() || fn_end.is_empty() {
        return None;
    }
    let cfg = Cfg::build(&blocks);
    let initial_live = Liveness::compute(&blocks, &cfg, &meta.widths);
    let (_, initial_peak) = initial_live.max_peak(&cfg);
    if initial_peak <= TRIGGER_PEAK {
        return None;
    }
    let initial_ops: usize = blocks.iter().map(|b| b.insts.len()).sum();
    let max_added_ops = (initial_ops * MAX_GROWTH_PCT) / 100;
    let mut pi = PtrInfo::build(&blocks, meta);
    let has_kill: Vec<bool> = blocks
        .iter()
        .map(|b| b.insts.iter().any(|iw| pi.is_psb_kill(iw, meta)))
        .collect();
    let mut nc_state: HashMap<u32, u8> = meta.dec_state.clone();
    let mut st = Stats { initial_peak, final_peak: initial_peak, ..Stats::default() };
    let top_start: Vec<usize> = blocks.iter().map(Block::top_insert_pos).collect();
    let mut ins_cursor: Vec<usize> = top_start.clone();
    let mut live = initial_live;
    let mut cur_peak = initial_peak;
    let mut stalled_at: HashSet<u32> = HashSet::new();

    for _ in 0..MAX_ROUNDS {
        if cur_peak <= TARGET_PEAK {
            break;
        }
        let (peak_b, pk) = live.max_peak(&cfg);
        cur_peak = pk;
        if pk <= TARGET_PEAK {
            break;
        }
        let live_at_peak: HashSet<u32> = live.live_top[peak_b].iter().copied().collect();
        let Some(plan) = pick_best(
            peak_b, pk, &blocks, &cfg, &live, &live_at_peak, &pi, meta, &has_kill,
            &top_start, &ins_cursor, &nc_state, &stalled_at,
            max_added_ops.saturating_sub(st.cloned_ops),
        ) else {
            break;
        };
        let mut touched_any = false;
        let mut blk_shifts: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut root_rewrites: Vec<Vec<(u32, u32)>> = Vec::with_capacity(plan.slices.len());
        for sp in &plan.slices {
            let insert_at = sp.insert_at.min(blocks[sp.tgt].merge_or_term_pos());
            let mut cse_local: HashMap<CseKey, u32> =
                build_cse_prefix(&blocks[sp.tgt], top_start[sp.tgt], insert_at, &nc_state);
            let mut local_map: HashMap<u32, u32> = sp.pre_mapped.clone();
            let mut emitted: Vec<Vec<u32>> = Vec::new();
            for &old_id in &sp.order {
                let (sb, si) = live.def_pos[&old_id];
                let mut nw = blocks[sb].insts[si].clone();
                rewrite_values(nw[0] & 0xffff, &mut nw[1..], |x| {
                    local_map.get(&x).copied().unwrap_or(x)
                });
                let key = cse_key_nc(&nw, &nc_state, old_id);
                if let Some(&hit) = cse_local.get(&key) {
                    local_map.insert(old_id, hit);
                    continue;
                }
                let nid = *bound;
                *bound += 1;
                nw[2] = nid;
                if let Some(&sc) = meta.ptr_sc.get(&nw[1]) {
                    pi.sc_of.insert(nid, sc);
                }
                if pi.sb_ro_ptr.contains_key(&old_id) {
                    pi.sb_ro_ptr.insert(nid, old_id);
                }
                if nc_state.get(&old_id).copied().unwrap_or(0) == 1 {
                    nc_state.insert(nid, 1);
                    new_nc_decs.push(nid);
                }
                cse_local.insert(key, nid);
                local_map.insert(old_id, nid);
                emitted.push(nw);
            }
            let added = emitted.len();
            if added > 0 {
                blocks[sp.tgt].insts.splice(insert_at..insert_at, emitted);
                ins_cursor[sp.tgt] += added;
                blk_shifts.insert(sp.tgt, (insert_at, added));
            }
            root_rewrites.push(
                plan.vids.iter().filter_map(|&v| local_map.get(&v).map(|&nr| (v, nr))).collect(),
            );
        }
        for (sp, mapped) in plan.slices.iter().zip(root_rewrites.iter()) {
            for &(vid, new_root) in mapped {
                for u in &sp.uses {
                    if u.vid != vid {
                        continue;
                    }
                    let shift = blk_shifts
                        .get(&u.inst_blk)
                        .filter(|&&(ins_at, _)| u.inst_idx >= ins_at)
                        .map_or(0, |&(_, added)| added);
                    let iw = &mut blocks[u.inst_blk].insts[u.inst_idx + shift];
                    if u.eff_inst == END {
                        for pair in iw[3..].as_chunks_mut::<2>().0.iter_mut() {
                            if pair[0] == vid && pair[1] == u.phi_pred_lbl {
                                pair[0] = new_root;
                                touched_any = true;
                            }
                        }
                    } else {
                        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |x| {
                            if x == vid {
                                touched_any = true;
                                new_root
                            } else {
                                x
                            }
                        });
                    }
                }
            }
        }
        if !touched_any {
            for &v in &plan.vids {
                stalled_at.insert(v);
            }
            continue;
        }
        if plan.is_move {
            st.sunk += plan.vids.len();
        } else {
            st.remat += plan.vids.len();
        }
        st.cloned_ops += plan.eff_new;
        live = Liveness::compute(&blocks, &cfg, &meta.widths);
        cur_peak = live.max_peak(&cfg).1;
    }
    if !st.changed() {
        return None;
    }
    st.dce_removed = sweep_dce(&mut blocks, meta, &pi, deleted);
    let final_cfg = Cfg::build(&blocks);
    st.final_peak = Liveness::compute(&blocks, &final_cfg, &meta.widths).max_peak(&final_cfg).1;
    let mut out = Vec::new();
    for p in prefix {
        out.extend_from_slice(&p);
    }
    for b in blocks {
        out.extend_from_slice(&b.label_words);
        for iw in b.insts {
            out.extend_from_slice(&iw);
        }
    }
    out.extend_from_slice(&fn_end);
    Some((out, st))
}

#[cfg(test)]
#[path = "tests_reg_sink_mesh.rs"]
mod tests;
