//! `VICTORY_SHADOWMASK_LOOP_OPT=1` (default off; keyed in both shader caches):
//! general, bit-exact post-emit loop and register-pressure optimization pass
//! targeting `shadowmask:CS_GenerateShadowMasks_*` compute shaders (especially
//! `b2c93c42aec7b260` Checkerboard_NoHair and `0c9f3d9ebbfdbfb6` HairOnly).
//!
//! All sub-passes are strictly sound across wave32 and wave64, preserve
//! `NoContraction`, `SignedZeroInfNanPreserve`, `MaximallyReconvergesKHR`,
//! `SpecId`, and memory ordering, and revert if peak live dwords exceed the
//! input module's peak:
//! - [`sroa`] (`shadowmask_loop_opt_sroa.rs`): scalarizes struct `OpPhi` chains
//!   whose uses are exclusively single-index `OpCompositeExtract` down to only
//!   their demanded fields (eliminating 7–9-dword resolve structs and sentinel
//!   `OpCompositeConstruct`s held live across ~20k-line light loops), and folds
//!   remaining all-constant `OpCompositeConstruct`s into deduplicated
//!   `OpConstantComposite`s.
//! - [`load`] (`shadowmask_loop_opt_load.rs`): narrows `PhysicalStorageBuffer`
//!   `OpLoad %v2/%v3/%v4` (32-bit scalar elements, plain/`Aligned` >= 4) to a
//!   scalar load when only one component is extracted, or to `v2` for contiguous
//!   pairs `(0, 1)` / `(2, 3)`.
//! - [`fn_dse`] (`shadowmask_loop_opt_fn_dse.rs`): cross-block backward-liveness
//!   dead-store elimination + same-block load forwarding on non-escaping scalar
//!   `StorageClass::Function` variables.
//! - [`alg`] (`shadowmask_loop_opt_alg.rs`): exact boolean distributive
//!   factoring (`(a && b) || (a && c) -> a && (b || c)` on single-use inner ops),
//!   same-condition nested `OpSelect` folding, and pure boolean identities.

#[path = "shadowmask_loop_opt_alg.rs"]
mod alg;
#[path = "shadowmask_loop_opt_fn_dse.rs"]
mod fn_dse;
#[path = "shadowmask_loop_opt_load.rs"]
mod load;
#[path = "shadowmask_loop_opt_sroa.rs"]
mod sroa;

pub(crate) use self::alg::BoolStats;
pub(crate) use self::fn_dse::FnDseStats;
pub(crate) use self::load::LoadStats;
pub(crate) use self::sroa::SroaStats;

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;

use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION, OP_LABEL, OP_SWITCH, find_functions,
    is_id_annotation, ops_of, to_bytes, to_words,
};
use super::hoist_gate::{Gate, Widths};
use crate::module::Stage;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) sroa: SroaStats,
    pub(crate) load: LoadStats,
    pub(crate) fn_dse: FnDseStats,
    pub(crate) alg: BoolStats,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.sroa.any() || self.load.any() || self.fn_dse.any() || self.alg.any()
    }
}

/// Whether `VICTORY_SHADOWMASK_LOOP_OPT` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SHADOWMASK_LOOP_OPT").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for compute modules when `VICTORY_SHADOWMASK_LOOP_OPT=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, _)) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the full `shadowmask_loop_opt` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = max_peak_dwords(bytes)?;
    if let Some(res) = run_mode(bytes, initial_peak, true) {
        return Some(res);
    }
    // Fallback without same-block Function-var forwarding in case forwarding
    // alone raised a block's peak live dwords.
    run_mode(bytes, initial_peak, false)
}

fn run_mode(bytes: &[u8], initial_peak: u32, use_fn_fwd: bool) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();

    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = sroa::run(&cur) {
            total.sroa.add(st);
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = load::run(&cur) {
            total.load.add(st);
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = fn_dse::run(&cur, use_fn_fwd) {
            total.fn_dse.add(st);
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = alg::run(&cur) {
            total.alg.add(st);
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            cur = cleaned;
            changed = true;
        }
        if let Some(cleaned) = strip_dangling_annotations(&cur, bytes) {
            cur = cleaned;
        }
        if !changed {
            break;
        }
    }

    if !total.any() {
        return None;
    }
    let after_peak = max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(
            initial_peak,
            after_peak,
            use_fn_fwd,
            "shadowmask_loop_opt reverted: peak live dwords grew"
        );
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

/// Drops `OpName`/`OpDecorate*` annotations targeting function-body result IDs
/// that existed in `before_bytes` and were removed from `bytes` (e.g. by `pure_dce`
/// or SROA), never touching types, globals, functions, imports, or spec constants.
fn strip_dangling_annotations(bytes: &[u8], before_bytes: &[u8]) -> Option<Vec<u8>> {
    let (bw, binsts) = to_words(before_bytes)?;
    let b_first_fn = binsts.iter().position(|i| i.op == OP_FUNCTION)?;
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut cur_body_defs: HashSet<u32> = HashSet::new();
    for &i in &insts[first_fn..] {
        if let Some(id) = super::guard_spv::def_id(&w, i) {
            cur_body_defs.insert(id);
        }
    }
    let mut removed_body_defs: HashSet<u32> = HashSet::new();
    for &i in &binsts[b_first_fn..] {
        if let Some(id) = super::guard_spv::def_id(&bw, i)
            && !cur_body_defs.contains(&id)
        {
            removed_body_defs.insert(id);
        }
    }
    if removed_body_defs.is_empty() {
        return None;
    }

    let mut dropped = false;
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for &i in &insts {
        if is_id_annotation(i.op)
            && i.op != Op::MemberDecorate as u32
            && i.op != Op::MemberName as u32
            && i.at < insts[first_fn].at
            && let Some(&target) = ops_of(&w, i).first()
            && removed_body_defs.contains(&target)
        {
            dropped = true;
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    dropped.then(|| to_bytes(&out))
}

/// Measures the maximum block peak live dwords across all functions in `bytes`.
pub(crate) fn max_peak_dwords(bytes: &[u8]) -> Option<u32> {
    let (w, insts) = to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let mut worst = 0u32;
    for (fstart, fend) in find_functions(&insts) {
        let mut blocks: Vec<(u32, Vec<Vec<u32>>)> = Vec::new();
        let mut in_body = false;
        for &i in &insts[fstart..=fend] {
            let words = w[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                in_body = true;
                blocks.push((words[1], Vec::new()));
            } else if in_body
                && i.op != Op::FunctionEnd as u32
                && let Some((_, bi)) = blocks.last_mut()
            {
                bi.push(words);
            }
        }
        if blocks.is_empty() {
            continue;
        }
        let preds = build_preds(&blocks);
        let views: Vec<_> =
            blocks.iter().map(|(l, bi)| (*l, bi.iter().map(Vec::as_slice))).collect();
        let g = Gate::new(&widths, &views, preds, None);
        worst = worst.max(g.cap());
    }
    Some(worst)
}

fn build_preds(blocks: &[(u32, Vec<Vec<u32>>)]) -> Vec<Vec<usize>> {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, (_, insts)) in blocks.iter().enumerate() {
        let Some(term) = insts.last() else { continue };
        let op = term[0] & 0xffff;
        let targets: Vec<u32> = match op {
            OP_BRANCH if term.len() >= 2 => vec![term[1]],
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
            OP_SWITCH if term.len() >= 3 => {
                let mut t = vec![term[2]];
                for pair in term[3..].as_chunks::<2>().0 {
                    t.push(pair[1]);
                }
                t
            }
            _ => Vec::new(),
        };
        for t in targets {
            if let Some(&ti) = label_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    if n > 0 {
        reachable[0] = true;
        q.push_back(0);
    }
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    (0..n)
        .map(|i| {
            if reachable[i] {
                preds[i].iter().copied().filter(|&p| reachable[p]).collect()
            } else {
                Vec::new()
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "tests_shadowmask_loop_opt.rs"]
mod tests;
