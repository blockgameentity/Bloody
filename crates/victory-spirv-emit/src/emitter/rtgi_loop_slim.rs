//! `VICTORY_RTGI_LOOP_SLIM=1` (default off; keyed in both shader caches):
//! strictly sound, register-pressure-gated (`after_peak <= initial_peak`) post-emit
//! optimization pass targeting hot-loop lighting and RTGI shaders:
//! - `CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar` (`7de70a3e90f83bf1`)
//! - `TL_PS_NoDir_PBR_MATERIAL_STANDARD` (`000d0757f026318b`)
//! - `CS_FinalGather_0_1_1_0` (`5f4a8014ca7c61c7`)
//! - `CS_GatherRaymarchedLocalLightsClassified16` (`e93df6716fe499af`)
//! - `CS_ScreenProbes_EvaluateRayRequests_RayBinning` (`151fe94a551b2bbe`)
//! - `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` (`8c496945ebc9d5fe`)
//!
//! Runs right after [`super::rt_gi_slim`] and combines four strictly sound sub-passes:
//! 1. **Exact algebraic & canonical folds** ([`alg::run`]): `FAbs(FNegate|FAbs)`,
//!    `FNegate(FNegate)`, `Fma(-a,-b,c)`, `Fma(a,1.0,c)`, `BitwiseAnd`/`BitwiseOr`/`IAdd`
//!    constant-chain folding & identities, `OpSelect` identities and same-condition
//!    simplification, `OpBitcast` roundtrips, `OpCompositeExtract(OpCompositeConstruct)`,
//!    high-half `UnpackHalf2x16`, and uniform `OpPhi` collapsing.
//! 2. **Pressure-gated structured loop-invariant code motion** ([`loop_licm::run`]):
//!    hoists pure non-trapping invariant expressions (`OpIAdd`, `OpFNegate`, `OpBitwiseAnd`,
//!    `OpULessThanEqual`, `OpIEqual`, `OpConvertUToPtr`, `OpExtInst`, etc.) into dedicated
//!    unconditional loop preheaders (innermost-first), accepting each loop's hoist only
//!    when peak live dwords do not grow.
//! 3. **Pressure-gated dominator-tree GVN + read-only PSB load CSE** ([`gvn::run`]):
//!    deduplicates identical dominated pure instructions (including `OpAccessChain`,
//!    `OpConvertUToPtr`, `UnpackHalf2x16`, `FAbs`, `FOrdLessThan`, `FNegate`, `IAdd`,
//!    `BitwiseAnd`) and non-volatile `PhysicalStorageBuffer` loads uninvalidated by memory
//!    writes, gated via [`super::hoist_gate::Gate`].
//! 4. **Pure DCE** via [`super::guard_coalesce::pure_dce`].
//!
//! Global gate: if the final module's peak live dwords exceed `initial_peak`, returns
//! `None` so register pressure never grows.

#[path = "rtgi_loop_slim_alg.rs"]
mod alg;
#[path = "rtgi_loop_slim_gvn.rs"]
mod gvn;
#[path = "rtgi_loop_slim_ir.rs"]
mod ir;
#[path = "rtgi_loop_slim_loop.rs"]
mod loop_licm;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) alg_folds: usize,
    pub(crate) licm_hoisted: usize,
    pub(crate) gvn_elim: usize,
    pub(crate) psb_load_cse: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.alg_folds + self.licm_hoisted + self.gvn_elim + self.psb_load_cse + self.dce_rounds > 0
    }
}

/// Whether `VICTORY_RTGI_LOOP_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RTGI_LOOP_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_RTGI_LOOP_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, st)) = run_with_stats(spirv)
    {
        tracing::debug!(?st, "rtgi_loop_slim applied");
        *spirv = out;
    }
}

/// Runs `rtgi_loop_slim` on `bytes`, returning `None` if unchanged or peak live dwords grew.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `rtgi_loop_slim` on `bytes` and returns the optimized bytes plus detailed [`Stats`].
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, n)) = alg::run(&cur) {
            total.alg_folds += n;
            cur = next;
            changed = true;
        }
        if let Some((next, n)) = gvn::run(&cur) {
            total.gvn_elim += n.pure_elim;
            total.psb_load_cse += n.psb_load_elim;
            cur = next;
            changed = true;
        }
        if let Some((next, n)) = loop_licm::run(&cur) {
            total.licm_hoisted += n;
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            total.dce_rounds += 1;
            cur = cleaned;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    if !total.any() || cur == bytes {
        return None;
    }
    let after_peak = super::pbr_slim::max_peak_dwords(&cur)?;
    total.after_peak = after_peak;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, "rtgi_loop_slim reverted: peak live dwords grew");
        return None;
    }
    Some((cur, total))
}

#[cfg(test)]
#[path = "tests_rtgi_loop_slim.rs"]
mod tests;
