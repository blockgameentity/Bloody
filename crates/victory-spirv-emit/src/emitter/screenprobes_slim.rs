//! `VICTORY_SCREENPROBES_SLIM=1` (default off; keyed in both shader caches):
//! strictly sound, register-pressure-gated (`after_peak <= initial_peak`) post-emit
//! compute shader optimization pass targeting the ScreenProbes raybin / gather /
//! resolve cluster:
//! - `151fe94a551b2bbe` (`CS_ScreenProbes_EvaluateRayRequests_RayBinning`, #1 shader, 3.0–5.5 ms/f)
//! - `6397c5b9f3ba17cf` (`CS_ScreenProbes_GenerateRayBins`)
//! - `8c496945ebc9d5fe` (`CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`)
//! - `5f4a8014ca7c61c7` (`CS_FinalGather_0_1_1_0`)
//! - `f2a28c4c3a4cbe6f` (`CS_ScreenProbes_RadianceSpatialFilter`)
//! - `e089ea7099b26de6` (`CS_ScreenSpaceBentConesCheckerboard`)
//! - `19f092b5c239b260` (`CS_ScreenProbes_ActivateRays`)
//!
//! Combines strictly sound, wave32/wave64-safe sub-passes (respecting `NoContraction`):
//! - [`loop_opt`] (`screenprobes_slim_loop.rs`): structured loop-invariant `if`
//!   unswitching (isolates Texture2DArray vs Texture2D descriptor fetches out of
//!   `151fe94a`'s raymarch loop), pure invariant hoisting, and guarded
//!   `UniformConstant` descriptor-load hoisting into loop preheaders.
//! - [`alg`] (`screenprobes_slim_alg.rs`): bit-exact `NMax(x,x)`/`NMin(x,x)`,
//!   `FAbs(x)^2`, `FAbs`/`FNegate`/`Fma(-a,-b,c)`/`Fma(a,1.0,c)`, `Select`/`Bitcast`/
//!   `CompositeExtract`/`OpPhi` folds, integer identities, and same-condition
//!   guard-store-before-break fusion (`151fe94a` `%2664/%2665`).
//! - [`gvn`] (`screenprobes_slim_gvn.rs`): pressure-gated dominator-tree CSE for
//!   immutable `UniformConstant` descriptor loads, `NonWritable` `StorageBuffer`
//!   loads, clean `PhysicalStorageBuffer` loads, and pure expressions (incl.
//!   inline typed-load alignment/format decode chains in `19f092b5`).
//! - Reuses `bvh_skin_slim::run` (bit-cascade collapse, duplicate waterfall resolve
//!   hoisting/unwrap, `typed_st` ncomp gating, `SMax`-`Select` pushdown, `fn_local`
//!   fwd/DSE), `pbr_slim::run`, `rtgi_loop_slim::run_with_stats`, and
//!   `guard_coalesce::pure_dce`, with smooth peak-gated fallbacks.

#[path = "screenprobes_slim_alg.rs"]
mod alg;
#[path = "screenprobes_slim_cfg.rs"]
mod cfg;
#[path = "screenprobes_slim_fn.rs"]
mod fn_var;
#[path = "screenprobes_slim_gvn.rs"]
mod gvn;
#[path = "screenprobes_slim_hoist.rs"]
mod hoist;
#[path = "screenprobes_slim_ir.rs"]
mod ir;
#[path = "screenprobes_slim_loop.rs"]
mod loop_opt;
#[path = "screenprobes_slim_sibling.rs"]
mod sibling;

use crate::module::Stage;

pub(crate) use self::alg::AlgStats;
pub(crate) use self::fn_var::FnVarStats;
pub(crate) use self::gvn::GvnStats;
pub(crate) use self::loop_opt::LoopStats;

const MAX_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) loop_opt: LoopStats,
    pub(crate) fn_var: FnVarStats,
    pub(crate) alg: AlgStats,
    pub(crate) gvn: GvnStats,
    pub(crate) sibling_elim: usize,
    pub(crate) bvh_skin: bool,
    pub(crate) pbr: bool,
    pub(crate) rtgi_loop: bool,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.loop_opt.any()
            || self.fn_var.any()
            || self.alg.any()
            || self.gvn.any()
            || self.sibling_elim > 0
            || self.bvh_skin
            || self.pbr
            || self.rtgi_loop
            || self.dce_rounds > 0
    }
}

/// Whether `VICTORY_SCREENPROBES_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SCREENPROBES_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run_with_stats`] in place for `Stage::Compute` when `VICTORY_SCREENPROBES_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run_with_stats(spirv)
    {
        tracing::debug!(?st, "screenprobes_slim applied");
        *spirv = out;
    }
}

/// Runs `screenprobes_slim` on raw SPIR-V bytes; returns `None` if unchanged or peak grew.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `screenprobes_slim` on raw SPIR-V bytes with full statistics and per-sub-pass
/// peak-live-dword gating (`after_peak <= initial_peak`).
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let accept = |cur: &mut Vec<u8>, mut cand: Vec<u8>| -> Option<u32> {
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cand) {
            cand = cleaned;
        }
        let pk = super::rt_shadow_slim::max_peak_dwords(&cand)?;
        if pk <= initial_peak && cand != *cur {
            *cur = cand;
            Some(pk)
        } else {
            None
        }
    };

    // 1. Multi-block non-escaping Function variable forwarding + backward DSE + dead-var removal
    //    (fall back to DSE + dead-var only if forwarding raises peak live dwords).
    if let Some((cand, st)) = fn_var::run(&cur, true)
        && let Some(pk) = accept(&mut cur, cand)
    {
        total.fn_var.add(st);
        total.after_peak = pk;
    } else if let Some((cand, st)) = fn_var::run(&cur, false)
        && let Some(pk) = accept(&mut cur, cand)
    {
        total.fn_var.add(st);
        total.after_peak = pk;
    }

    // 2. Loop unswitching + invariant/descriptor/speculative hoisting with smooth peak fallbacks.
    for (do_unswitch, allow_spec) in [(true, true), (false, true), (true, false), (false, false)] {
        if let Some((cand, st)) = loop_opt::run(&cur, do_unswitch, allow_spec)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.loop_opt.add(st);
            total.after_peak = pk;
            break;
        }
    }

    // 3. Reuse BVH skinning slimming (bit-cascade collapse, waterfall resolve hoist/unwrap,
    //    typed_st ncomp gating, SMax-Select pushdown, dup loop caps, Function-local fwd/DSE).
    if let Some((cand, _)) = super::bvh_skin_slim::run(&cur)
        && let Some(pk) = accept(&mut cur, cand)
    {
        total.bvh_skin = true;
        total.after_peak = pk;
    }

    // 4. Iterative ScreenProbes exact algebraic folds + Function-var cleanup + UC/NW-SB/PSB load CSE + pure GVN + sibling hoist + DCE.
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((cand, st)) = fn_var::run(&cur, true)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.fn_var.add(st);
            total.after_peak = pk;
            changed = true;
        } else if let Some((cand, st)) = fn_var::run(&cur, false)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.fn_var.add(st);
            total.after_peak = pk;
            changed = true;
        }
        if let Some((cand, st)) = alg::run(&cur)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.alg.add(st);
            total.after_peak = pk;
            changed = true;
        }
        if let Some((cand, st)) = gvn::run(&cur)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.gvn.add(st);
            total.after_peak = pk;
            changed = true;
        }
        if let Some((cand, n)) = sibling::run(&cur)
            && let Some(pk) = accept(&mut cur, cand)
        {
            total.sibling_elim += n;
            total.after_peak = pk;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur)
            && let Some(pk) = accept(&mut cur, cleaned)
        {
            total.dce_rounds += 1;
            total.after_peak = pk;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    // 4. Reuse PBR slimming (finite/sign-bit/NR/legacy-mul/align/unpack-half folds + GVN).
    if let Some((cand, _)) = super::pbr_slim::run(&cur)
        && let Some(pk) = accept(&mut cur, cand)
    {
        total.pbr = true;
        total.after_peak = pk;
    }

    // 5. Reuse RTGI loop slimming (structured pure LICM + dominator GVN + PSB CSE).
    if let Some((cand, _)) = super::rtgi_loop_slim::run_with_stats(&cur)
        && let Some(pk) = accept(&mut cur, cand)
    {
        total.rtgi_loop = true;
        total.after_peak = pk;
    }

    // 6. Final pure DCE cleanup.
    if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur)
        && let Some(pk) = accept(&mut cur, cleaned)
    {
        total.dce_rounds += 1;
        total.after_peak = pk;
    }

    if !total.any() || cur == bytes {
        return None;
    }
    Some((cur, total))
}

#[cfg(test)]
#[path = "tests_screenprobes_slim.rs"]
mod tests;
#[cfg(test)]
#[path = "screenprobes_slim_tests.rs"]
mod extra_tests;
#[cfg(test)]
#[path = "screenprobes_slim_tests_w13.rs"]
mod w13_tests;
