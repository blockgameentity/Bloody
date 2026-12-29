//! `VICTORY_RT_GI_SLIM=1` (default off; keyed in both shader caches): general,
//! strictly sound post-emit optimization pass for Vulkan ray-query (`OpRayQuery*KHR`)
//! GI / light-probe / shadow-trace shaders:
//!
//! 1. **Redundant committed hit-type diamond collapsing** ([`rq::collapse_redundant_hit_diamonds`]):
//!    collapses repeated `if (valid) { t = GetIntersectionTypeKHR(q, Committed); h = (t == 1); }`
//!    diamonds emitted per output by `rt_steps::hit` whenever `q` is unmutated along every
//!    path between them.
//! 2. **Single-arm `OpSelectionMerge` diamond fusion** ([`fuse::fuse_single_arm_diamonds`]):
//!    merges consecutive `if (c) { T }` selections with strictly pure intervening ops into a
//!    single selection (sinking post-merge pure ops, hoisting `T2`/phi2-needed pure ops).
//! 3. **Mutation-checked `OpRayQueryGet*KHR` & `OpConvertUToAccelerationStructureKHR` CSE**
//!    ([`rq::cse_ray_query_gets`]): eliminates duplicate `GetBarycentrics`, `GetType`, `GetT`,
//!    and `ConvertUToAccelerationStructureKHR` reads across dominated blocks with no intervening
//!    ray-query mutation (`Initialize`, `Proceed`, `Confirm`, `Terminate`, `FunctionCall`).
//! 4. **Double-branch `cap` guard merge inside `OpRayQueryProceedKHR` loops**
//!    ([`rq::merge_cap_break_diamonds`]): folds `if (past) { terminate; [done=true]; } if (past) { break; }`
//!    into a single `if (past) { terminate; [done=true]; break; }`.
//! 5. **Same-block `OpIMul` + `OpUMulExtended` pairing** ([`rq::pair_imul_umul`]): hoists
//!    `OpUMulExtended` to `OpIMul` and extracts `.0`.
//! 6. **Shared `OpLogicalAnd` tail factoring** ([`rq::factor_shared_and_tails`]): factors
//!    repeated ray origin/direction finiteness chains (`!(isnan||isinf)`) across walks into one
//!    shared boolean, shrinking live ranges and ALU ops.
//! 7. **Duplicate `OpPhi` collapsing + RT-aware pure DCE** ([`fuse::collapse_duplicate_phis`],
//!    [`rq::pure_dce_rt`]): removes unused pure `OpRayQueryGet*KHR` reads (e.g. dead
//!    `InstanceCustomIndex` reads) and dead pure ops left behind by folding.

use std::collections::HashSet;

#[path = "rt_gi_slim_aux.rs"]
mod aux;
#[path = "rt_gi_slim_fuse.rs"]
mod fuse;
#[path = "rt_gi_slim_ir.rs"]
mod ir;
#[path = "rt_gi_slim_rq.rs"]
mod rq;

use self::ir::{ModInfo, has_ray_query, rebuild_module, serialize_fn, split_blocks};
use super::guard_spv::{OP_FUNCTION, find_functions, to_words};

const MAX_ROUNDS: usize = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) hit_diamonds_collapsed: usize,
    pub(crate) diamonds_fused: usize,
    pub(crate) rq_cse: usize,
    pub(crate) cap_breaks_merged: usize,
    pub(crate) imul_umul_paired: usize,
    pub(crate) and_tails_factored: usize,
    pub(crate) phis_collapsed: usize,
    pub(crate) pure_dce: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.hit_diamonds_collapsed
            + self.diamonds_fused
            + self.rq_cse
            + self.cap_breaks_merged
            + self.imul_umul_paired
            + self.and_tails_factored
            + self.phis_collapsed
            + self.pure_dce
            > 0
    }

    pub(crate) fn add(&mut self, o: Stats) {
        self.hit_diamonds_collapsed += o.hit_diamonds_collapsed;
        self.diamonds_fused += o.diamonds_fused;
        self.rq_cse += o.rq_cse;
        self.cap_breaks_merged += o.cap_breaks_merged;
        self.imul_umul_paired += o.imul_umul_paired;
        self.and_tails_factored += o.and_tails_factored;
        self.phis_collapsed += o.phis_collapsed;
        self.pure_dce += o.pure_dce;
    }
}

/// Whether `VICTORY_RT_GI_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RT_GI_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_RT_GI_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, st)) = run_with_stats(spirv)
    {
        tracing::debug!(?st, "rt_gi_slim applied");
        *spirv = out;
    }
}

/// Runs `rt_gi_slim` on `bytes`, returning `None` if no ray-query ops are present or unchanged.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `rt_gi_slim` on `bytes` and returns both the optimized bytes and detailed [`Stats`].
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    if !has_ray_query(bytes) {
        return None;
    }
    let (w, insts) = to_words(bytes)?;
    let info = ModInfo::scan(&w, &insts)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let funcs = find_functions(&insts);
    let mut bound = w[3];
    let mut deleted: HashSet<u32> = HashSet::new();
    let mut blobs = Vec::new();
    let mut total = Stats::default();

    for &(fs, fe) in &funcs {
        let Some(ir::FnParts { prefix, mut blocks, fn_end }) = split_blocks(&w, &insts[fs..=fe]) else {
            continue;
        };
        let mut fn_st = Stats::default();
        for _ in 0..MAX_ROUNDS {
            let r = Stats {
                hit_diamonds_collapsed: rq::collapse_redundant_hit_diamonds(&mut blocks, &info, &mut deleted),
                phis_collapsed: fuse::collapse_duplicate_phis(&mut blocks),
                diamonds_fused: fuse::fuse_single_arm_diamonds(&mut blocks, &mut deleted),
                rq_cse: rq::cse_ray_query_gets(&mut blocks),
                cap_breaks_merged: rq::merge_cap_break_diamonds(&mut blocks, &mut deleted),
                imul_umul_paired: aux::pair_imul_umul(&mut blocks, &info),
                and_tails_factored: aux::factor_shared_and_tails(&mut blocks, &info, &mut bound),
                pure_dce: aux::pure_dce_rt(&mut blocks, &info),
            };
            if !r.any() {
                break;
            }
            fn_st.add(r);
        }
        if fn_st.any() {
            total.add(fn_st);
            blobs.push((fs, fe, serialize_fn(&prefix, &blocks, &fn_end)));
        }
    }

    if !total.any() {
        return None;
    }
    let mut out = rebuild_module(&w, &insts, first_fn, bound, &[], &blobs, &deleted);
    if let Some(cleaned) = super::guard_coalesce::pure_dce(&out) {
        out = cleaned;
    }
    (out != bytes).then_some((out, total))
}

#[cfg(test)]
#[path = "tests_rt_gi_slim.rs"]
mod tests;
