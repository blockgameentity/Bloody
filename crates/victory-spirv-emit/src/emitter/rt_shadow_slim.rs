//! `VICTORY_RT_SHADOW_SLIM=1` (default off; keyed in both shader caches): general,
//! bit-exact post-emit optimization pass targeting the top native-4K-RT compute shaders:
//! shadowmask (`CS_GenerateShadowMasks_Checkerboard_NoHair`, `CS_GenerateShadowMasks_HairOnly`)
//! and BVH skinning (`CSComputeSkinningRigidVelocity`, `CSComputeSkinningDefaultVelocity`,
//! `CSComputeSkinningPedBlendShapesSecMotionVelocity`, `CSComputeSkinningPedVelocity`).
//!
//! All sub-passes are strictly sound across wave32 and wave64, respect `NoContraction`,
//! and are gated so peak live dwords never exceed the input module's peak:
//! - [`alg`] (`rt_shadow_slim_alg.rs`):
//!   - `bperm_idx` bitfield-shift collapse: `UExtract(Bitcast(Shl(SExtract(x,0,w),k)),k,n)`
//!     -> `x & ((1<<n)-1)` (4 ops -> 1-2 ops).
//!   - `med3` / `SClamp` select collapse: `SMax(SMin(x,lo), SMin(SMax(x,lo),hi))`
//!     -> `SMax(SMin(x,hi), lo)` (7 ops -> 2 ops, using simulated `SMin`/`SMax`).
//!   - Redundant `SMax(x, 0)` elimination via sound `[0, 0x7FFF_FFFF]` dataflow
//!     (incl. `OpPhi` and `OpCompositeExtract` across struct producers).
//!   - Exact `clamp(x, 0.0, 1.0)` and `clamp(x, -1.0, 1.0)` select chains
//!     -> `NMin(NMax(x, lo), hi)`.
//!   - `OpBitcast` roundtrip, `Select`, `LogicalAnd`/`LogicalOr`, and `BitwiseAnd`/`BitwiseOr`
//!     constant identities.
//! - [`blk`] (`rt_shadow_slim_blk.rs`):
//!   - Same-block `OpGroupNonUniformBallot` and `OpGroupNonUniformBroadcastFirst` CSE
//!     (cleared on barriers, demote/kill, and calls).
//!   - Same-block `StorageClass::Function` scalar variable load forwarding and
//!     overwritten dead-store elimination (strictly non-escaping locals).
//!   - Same-block pure GVN (collapses duplicate ballot mask extraction/shift/select chains
//!     with zero cross-block live-range growth).

#[path = "rt_shadow_slim_alg.rs"]
mod alg;
#[path = "rt_shadow_slim_blk.rs"]
mod blk;
#[path = "rt_shadow_slim_extra.rs"]
mod extra;
#[path = "rt_shadow_slim_licm.rs"]
mod licm;
#[path = "rt_shadow_slim_nonneg.rs"]
mod nonneg;

pub(crate) use self::alg::AlgStats;
pub(crate) use self::blk::BlkStats;
pub(crate) use self::extra::ExtraStats;

use std::collections::VecDeque;
use victory_spirv::det::HashMap;

use victory_spirv::ops::Op;

use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_SWITCH, find_functions, to_words,
};
use super::hoist_gate::{Gate, Widths};

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) alg: AlgStats,
    pub(crate) blk: BlkStats,
    pub(crate) extra: ExtraStats,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.alg.any() || self.blk.any() || self.extra.any()
    }
}

/// Whether `VICTORY_RT_SHADOW_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RT_SHADOW_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_RT_SHADOW_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, _)) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the full `rt_shadow_slim` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = max_peak_dwords(bytes)?;
    let configs = [
        // Full pipeline.
        (Some(blk::BlkCfg { ballot_cse: true, bcast_cse: true, fn_fwd: true, fn_dse: true, local_gvn: true }), true),
        // Drop local_gvn if it extends live ranges across a big block.
        (Some(blk::BlkCfg { ballot_cse: true, bcast_cse: true, fn_fwd: true, fn_dse: true, local_gvn: false }), true),
        // Drop fn_fwd (keeps ballot/bcast CSE + non-pressure-growing fn_dse).
        (Some(blk::BlkCfg { ballot_cse: true, bcast_cse: true, fn_fwd: false, fn_dse: true, local_gvn: false }), true),
        // fn_dse only (strictly never grows peak live dwords).
        (Some(blk::BlkCfg { ballot_cse: false, bcast_cse: false, fn_fwd: false, fn_dse: true, local_gvn: false }), true),
        // alg + extra only.
        (None, true),
        // alg only fallback.
        (None, false),
    ];
    for (blk_cfg, use_extra) in configs {
        if let Some(res) = run_mode(bytes, initial_peak, blk_cfg, use_extra) {
            return Some(res);
        }
    }
    None
}

fn run_mode(
    bytes: &[u8],
    initial_peak: u32,
    blk_cfg: Option<blk::BlkCfg>,
    use_extra: bool,
) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some(cfg) = blk_cfg
            && let Some((next, st)) = blk::run_cfg(&cur, cfg)
        {
            total.blk.add(st);
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = alg::run(&cur) {
            total.alg.add(st);
            cur = next;
            changed = true;
        }
        if use_extra
            && let Some((next, st)) = extra::run(&cur)
        {
            total.extra.add(st);
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            cur = cleaned;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    if use_extra
        && let Some((next, _)) = super::rt_resolve_slim::run(&cur)
        && max_peak_dwords(&next).is_some_and(|p| p <= initial_peak)
    {
        cur = next;
    }
    if use_extra {
        for cap in [initial_peak, initial_peak.saturating_sub(2)] {
            if let Some((next, _)) = licm::run(&cur, cap)
                && max_peak_dwords(&next).is_some_and(|p| p <= initial_peak)
            {
                cur = next;
                break;
            }
        }
    }
    if let Some((pruned, n)) = extra::prune_dangling_decorations(&cur) {
        total.extra.dangling_dec += n;
        cur = pruned;
    }
    if !total.any() && cur == bytes {
        return None;
    }
    let after_peak = max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, ?blk_cfg, use_extra, "rt_shadow_slim reverted: peak live dwords grew");
        return None;
    }
    (cur != bytes).then_some((cur, total))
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
            } else if in_body && i.op != Op::FunctionEnd as u32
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
#[path = "tests_rt_shadow_slim.rs"]
mod tests;
#[cfg(test)]
#[path = "rt_shadow_slim_w13_tests.rs"]
mod w13_tests;
