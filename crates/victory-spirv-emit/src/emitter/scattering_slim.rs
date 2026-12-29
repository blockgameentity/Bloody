//! `VICTORY_SCATTERING_SLIM=1` (default off; keyed in both shader caches):
//! strictly sound, register-pressure-gated (`after_peak <= initial_peak`) post-emit
//! optimization pass targeting the `scattering_transmittance_system` compute cluster:
//! - `CS_Gather_Classified_2` (`30c0886eacc6b1a1`)
//! - `CS_GatherRaymarchedLocalLightsClassified16` (`e93df6716fe499af`)
//! - `CS_ApplyCombinedDeferred` (`4de1ae2668d2d882`)
//! - `CS_ReconstructRaymarchClassifiedNoAlpha` (`8e2d50089bcc03b5`)
//! - Siblings (`CS_SkyRadianceCache_Camera_Gather` `3036945a8f6aeccb`,
//!   `CS_Gather_Classified_18` `390928c0ae771245`,
//!   `CS_IndirectApplyDiffusionInScattering_HeatHaze` `994d219facaf0ec0`,
//!   `CS_GeneratePrecisionVolume` `276aff95acea8f4e`,
//!   `CS_GenerateDiffusionMask` `70882439c6d13439`).
//!
//! Runs on `Stage::Compute` only and iterates four strictly sound sub-passes to fixpoint:
//! 1. **Exact algebraic/canonical folds + non-escaped `Function`-local memory cleanup**
//!    ([`alg::run`]): respects `NoContraction`, wave32/wave64 exact, IEEE bit-exact.
//! 2. **Same-condition structured diamond fusion, both-arms hoisting, and condition-matched
//!    `OpImageQuerySizeLod`/`OpImageQueryLevels` `OpPhi` reuse** ([`desc::run`]): eliminates
//!    redundant `OpBranchConditional` tap splits (`4de1ae26`), hoists shared descriptor/pure
//!    ops non-speculatively, and removes redundant loop-inner image dimension queries (`30c0886e`).
//! 3. **Pressure-gated dominator-tree GVN + immutable `UniformConstant`/descriptor/image-query
//!    CSE + sound read-only `PhysicalStorageBuffer` `OpLoad` CSE** ([`gvn::run`]).
//! 4. **Pressure-gated structured loop-invariant code motion** ([`loop_licm::run`]):
//!    innermost-first hoisting of pure non-trapping ops and unmodified unconditional
//!    `Function` loads into dedicated preheaders (hits `e93df671`'s 4x innermost light loops
//!    and `30c0886e`'s shadow-raymarch loops).
//! 5. **Pure DCE** via [`super::guard_coalesce::pure_dce`].
//!
//! Global gate: if the final module's peak live dwords exceed `initial_peak`, returns `None`
//! so register pressure never grows.

use crate::module::Stage;

#[path = "scattering_slim_alg.rs"]
mod alg;
#[path = "scattering_slim_desc.rs"]
mod desc;
#[path = "scattering_slim_gvn.rs"]
mod gvn;
#[path = "scattering_slim_ir.rs"]
mod ir;
#[path = "scattering_slim_loop.rs"]
mod loop_licm;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) alg_folds: usize,
    pub(crate) fn_mem_elim: usize,
    pub(crate) diamonds_fused: usize,
    pub(crate) both_arms_hoisted: usize,
    pub(crate) img_query_reused: usize,
    pub(crate) gvn_elim: usize,
    pub(crate) uc_desc_cse: usize,
    pub(crate) psb_load_cse: usize,
    pub(crate) licm_hoisted: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.alg_folds
            + self.fn_mem_elim
            + self.diamonds_fused
            + self.both_arms_hoisted
            + self.img_query_reused
            + self.gvn_elim
            + self.uc_desc_cse
            + self.psb_load_cse
            + self.licm_hoisted
            + self.dce_rounds
            > 0
    }
}

/// Whether `VICTORY_SCATTERING_SLIM` is enabled (default off; `=1|on|true|ON|TRUE` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SCATTERING_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_SCATTERING_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run_with_stats(spirv)
    {
        tracing::debug!(?st, "scattering_slim applied");
        *spirv = out;
    }
}

/// Runs `scattering_slim` on `bytes`, returning `None` if unchanged or peak live dwords grew.
#[allow(dead_code)]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `scattering_slim` on `bytes` and returns the optimized bytes plus detailed [`Stats`].
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    for _ in 0..MAX_ROUNDS {
        let mut changed = false;

        if let Some((next, st)) = alg::run(&cur) {
            total.alg_folds += st.alg_folds;
            total.fn_mem_elim += st.fn_mem_elim;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = desc::run(&cur) {
            total.diamonds_fused += st.fused;
            total.both_arms_hoisted += st.both_arms;
            total.img_query_reused += st.query_reused;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = gvn::run(&cur) {
            total.gvn_elim += st.pure_elim;
            total.uc_desc_cse += st.uc_desc_elim;
            total.psb_load_cse += st.psb_load_elim;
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
        tracing::debug!(initial_peak, after_peak, "scattering_slim reverted: peak live dwords grew");
        return None;
    }
    Some((cur, total))
}

#[cfg(test)]
#[path = "tests_scattering_slim.rs"]
mod tests;
