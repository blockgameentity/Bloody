//! `VICTORY_RT_RESOLVE_SLIM=1` (default OFF; `Stage::Compute`):
//! strictly sound, general, O(N), `NoContraction`-safe, pressure-gated
//! (`after_peak <= initial_peak`) post-emit optimization pass targeting the
//! remaining top raytracing / GI / shadowmask / TAA2 compute shaders after all
//! W5–W8 passes:
//! - `64bcafb833497cc2` (`prop_batch:CS_RaytracingResolve`, 0.70 ms/f)
//! - `225f7456a170b50e` (`TAA2:CS_TAA2_Resolve`, 0.59 ms/f)
//! - `5f4a8014ca7c61c7` (`indirect_diffuse_lighting:CS_FinalGather_0_1_1_0`, 0.57 ms/f)
//! - `b2c93c42aec7b260` (`shadowmask:CS_GenerateShadowMasks_Checkerboard_NoHair`, 0.49 ms/f)
//! - `8c496945ebc9d5fe` (`indirect_diffuse_lighting:CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`, 0.38 ms/f)
//! - `0f82c70098f4c4df` (`sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`, 0.36 ms/f)
//! - `0c9f3d9ebbfdbfb6` (`shadowmask:CS_GenerateShadowMasks_HairOnly`, 0.29 ms/f)
//! - `5cfa847a4eacf23c` (`standard_vehicle_2lyr:CS_RaytracingResolve`, 0.29 ms/f)
//!
//! Sub-passes:
//! - [`wf`] (`rt_resolve_slim_wf.rs`): unwraps pure `PhysicalStorageBuffer`-load
//!   `OpGroupNonUniformBroadcastFirst` waterfall loops when fuel is provably
//!   sufficient for wave64 (`64bcafb8`: 21 loops, `5cfa847a`: 49 loops).
//! - [`alg`] (`rt_resolve_slim_alg.rs`): 7-op `med3`/`SClamp` select collapse,
//!   64-bit `OpUConvert` compare narrowing, `(base + aligned_k) & ~mask`
//!   alignment hoisting, and exact `Bitcast`/`UConvert`/`Select`/logical/bitwise/
//!   `OpPhi` identities.
//! - [`gvn`] (`rt_resolve_slim_gvn.rs`): O(N) scoped dominator-tree pure GVN
//!   (with same-block fallback on pressure growth) and constant-offset unsigned
//!   bound implication folding.
//! - [`cfg`] (`rt_resolve_slim_cfg.rs`): structured-CFG trampoline collapse and
//!   unreachable block pruning.
//! - [`ir::pure_dce_and_prune`]: iterative pure DCE and dangling
//!   `OpDecorate NoContraction` pruning.

use crate::module::Stage;

#[path = "rt_resolve_slim_alg.rs"]
mod alg;
#[path = "rt_resolve_slim_cfg.rs"]
mod cfg;
#[path = "rt_resolve_slim_dom.rs"]
mod dom;
#[path = "rt_resolve_slim_fn.rs"]
mod fn_opt;
#[path = "rt_resolve_slim_gvn.rs"]
mod gvn;
#[path = "rt_resolve_slim_hoist.rs"]
mod hoist;
#[path = "rt_resolve_slim_ir.rs"]
mod ir;
#[path = "rt_resolve_slim_med3.rs"]
mod med3;
#[path = "rt_resolve_slim_mem.rs"]
mod mem;
#[path = "rt_resolve_slim_meta.rs"]
mod meta;
#[path = "rt_resolve_slim_wf.rs"]
mod wf;

const MAX_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) wf_loops_unwrapped: usize,
    pub(crate) fn_opt: fn_opt::FnMemStats,
    pub(crate) mem: mem::MemStats,
    pub(crate) hoist: hoist::HoistStats,
    pub(crate) alg: alg::AlgStats,
    pub(crate) gvn: gvn::GvnStats,
    pub(crate) cfg: cfg::CfgStats,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.wf_loops_unwrapped > 0
            || self.fn_opt.any()
            || self.mem.any()
            || self.hoist.any()
            || self.alg.any()
            || self.gvn.any()
            || self.cfg.any()
            || self.dce_rounds > 0
    }
}

/// Whether `VICTORY_RT_RESOLVE_SLIM` is enabled (default OFF; `1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RT_RESOLVE_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_RT_RESOLVE_SLIM=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "rt_resolve_slim applied");
        *spirv = out;
    }
}

/// Runs `rt_resolve_slim` on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak (`after_peak <= initial_peak`).
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut stats = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let accept = |cur: &mut Vec<u8>, cand: Vec<u8>| -> Option<u32> {
        let pk = super::rt_shadow_slim::max_peak_dwords(&cand)?;
        if pk <= initial_peak && cand != *cur {
            *cur = cand;
            Some(pk)
        } else {
            None
        }
    };

    // 1. Unwrap pure PhysicalStorageBuffer waterfall loops.
    if let Some((next, ws)) = wf::run(&cur) {
        let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
        let folded = super::const_branches::fold(&cleaned).unwrap_or(cleaned);
        let final_c = ir::pure_dce_and_prune(&folded).unwrap_or(folded);
        if let Some(pk) = accept(&mut cur, final_c) {
            stats.wf_loops_unwrapped += ws.loops_unwrapped;
            stats.after_peak = pk;
        }
    }

    // 2. Iterative algebraic, GVN/bounds, CFG trampoline, and pure DCE rounds.
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;

        if let Some((next, cst)) = cfg::run(&cur) {
            let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
            if let Some(pk) = accept(&mut cur, cleaned) {
                stats.cfg.add(cst);
                stats.after_peak = pk;
                changed = true;
            }
        }

        let mut fn_done = false;
        for do_fwd in [true, false] {
            if let Some((next, fst)) = fn_opt::run(&cur, do_fwd) {
                let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
                if let Some(pk) = accept(&mut cur, cleaned) {
                    stats.fn_opt.add(fst);
                    stats.after_peak = pk;
                    changed = true;
                    fn_done = true;
                    break;
                }
            }
        }
        if !fn_done {
            let fn_fallbacks = [
                fn_opt::run_gated(&cur, initial_peak),
                fn_opt::run_dse_only(&cur),
            ];
            for cand in fn_fallbacks.into_iter().flatten() {
                let (next, fst) = cand;
                let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
                if let Some(pk) = accept(&mut cur, cleaned) {
                    stats.fn_opt.add(fst);
                    stats.after_peak = pk;
                    changed = true;
                    break;
                }
            }
        }

        // Read-only memory GVN: Full -> Near -> Gated -> ImmutableOnly -> LocalOnly.
        let mut mem_done = false;
        for mode in [
            mem::MemMode::Full,
            mem::MemMode::Near,
            mem::MemMode::ImmutableOnly,
            mem::MemMode::LocalOnly,
        ] {
            if let Some((next, mst)) = mem::run(&cur, mode) {
                let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
                if let Some(pk) = accept(&mut cur, cleaned) {
                    stats.mem.add(mst);
                    stats.after_peak = pk;
                    changed = true;
                    mem_done = true;
                    break;
                }
            }
        }
        if !mem_done
            && let Some((next, mst)) = mem::run_gated(&cur, initial_peak)
        {
            let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
            if let Some(pk) = accept(&mut cur, cleaned) {
                stats.mem.add(mst);
                stats.after_peak = pk;
                changed = true;
            }
        }

        if let Some((next, ast)) = alg::run(&cur) {
            let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
            if let Some(pk) = accept(&mut cur, cleaned) {
                stats.alg.add(ast);
                stats.after_peak = pk;
                changed = true;
            }
        }

        // Common-dominator (LCA) sibling hoisting with pressure-aware fallbacks.
        for hcfg in [
            hoist::HoistCfg { min_sites: 2, allow_entry: true, max_span: None, gated_cap: None },
            hoist::HoistCfg {
                min_sites: 2,
                allow_entry: true,
                max_span: None,
                gated_cap: Some(initial_peak),
            },
            hoist::HoistCfg { min_sites: 2, allow_entry: false, max_span: None, gated_cap: None },
            hoist::HoistCfg { min_sites: 3, allow_entry: false, max_span: None, gated_cap: None },
            hoist::HoistCfg {
                min_sites: 2,
                allow_entry: false,
                max_span: Some(64),
                gated_cap: None,
            },
        ] {
            if let Some((next, hst)) = hoist::run(&cur, hcfg) {
                let cleaned = ir::pure_dce_and_prune(&next).unwrap_or(next);
                if let Some(pk) = accept(&mut cur, cleaned) {
                    stats.hoist.add(hst);
                    stats.after_peak = pk;
                    changed = true;
                    break;
                }
            }
        }

        // Smooth 4-tier GVN fallback: Full -> HighValue -> BoundsOnly -> Local.
        for mode in [
            gvn::GvnMode::Full,
            gvn::GvnMode::HighValue,
            gvn::GvnMode::BoundsOnly,
            gvn::GvnMode::Local,
        ] {
            if let Some((next, gst)) = gvn::run(&cur, mode) {
                let folded = if mode != gvn::GvnMode::Local {
                    super::const_branches::fold(&next).unwrap_or(next)
                } else {
                    next
                };
                let cleaned = ir::pure_dce_and_prune(&folded).unwrap_or(folded);
                if let Some(pk) = accept(&mut cur, cleaned) {
                    stats.gvn.add(gst);
                    stats.after_peak = pk;
                    changed = true;
                    break;
                }
            }
        }

        if let Some(cleaned) = ir::pure_dce_and_prune(&cur)
            && let Some(pk) = accept(&mut cur, cleaned)
        {
            stats.dce_rounds += 1;
            stats.after_peak = pk;
            changed = true;
        }

        if !changed {
            break;
        }
    }

    if !stats.any() && cur == bytes {
        return None;
    }
    let final_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    if final_peak > initial_peak {
        return None;
    }
    stats.after_peak = final_peak;
    (cur != bytes).then_some((cur, stats))
}

#[cfg(test)]
#[path = "tests_rt_resolve_slim.rs"]
mod tests;
#[cfg(test)]
#[path = "rt_resolve_slim_w12_tests.rs"]
mod w12_tests;
