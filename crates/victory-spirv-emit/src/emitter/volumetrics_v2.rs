//! `VICTORY_VOLUMETRICS_V2=1` (default OFF; `Stage::Compute` only):
//! Round-2 strictly sound, O(N), `NoContraction`-safe, register-pressure-gated
//! (`after_peak <= initial_peak`) post-emit optimization pass targeting the
//! `scattering_transmittance_system` compute cluster:
//! - `CS_Gather_Classified_2` (`30c0886eacc6b1a1`)
//! - `CS_GatherRaymarchedLocalLightsClassified16` (`e93df6716fe499af`)
//! - `CS_SkyRadianceCache_Camera_Gather` (`3036945a8f6aeccb`)
//! - `CS_ReconstructRaymarchClassifiedNoAlpha` (`8e2d50089bcc03b5`)
//! - `CS_ApplyCombinedDeferred` (`4de1ae2668d2d882`)
//! - Plus siblings (`390928c0`, `994d219f`, `276aff95`, `70882439`).
//!
//! Iterates three complementary sub-passes to fixpoint (up to `MAX_ROUNDS`):
//! 1. [`psb_narrow::run`]:
//!    - Narrows single-lane-only `PhysicalStorageBuffer` vector `OpLoad`s (`v2`/`v3`/`v4`)
//!      to 32-bit scalar `OpLoad`s, freeing 3 dwords per load and unblocking LICM/GVN.
//! 2. [`alg::run`]:
//!    - 64-bit sign-extend shift-truncate collapse (`11 -> 2` instructions).
//!    - De Morgan `FOrd*`/`FUnord*` complement reuse (`OpFUnordGe -> !OpFOrdLt`, etc.)
//!      and `(!a && !b) -> !(a || b)` / `(!!x) -> x` / `Select(!c, a, b) -> Select(c, b, a)`.
//!    - Exact bit-exact `NMin`/`NMax` nesting collapse, `BitwiseAnd`/`BitwiseOr` constant
//!      mask folding, `Bitcast` roundtrip removal, and `Select(c, x, x) -> x`.
//!    - Single-store dominating `Function`-variable forwarding + dead store/var elimination
//!      and cross-block same-value `Function`-var forwarding.
//! 2. [`loop_opt::run`]:
//!    - Structured loop-invariant `if` unswitching for compact loops whose invariant diamond
//!      guards `UniformConstant` descriptor loads or `OpImageQuery*` ops (unlocks hoisting).
//!    - Extended `always_exec` preheader LICM (innermost-first, per-loop peak-gated) hoisting
//!      pure ops, `OpFDiv`, `UniformConstant` `OpAccessChain`/`OpLoad`, read-only
//!      `PhysicalStorageBuffer` `OpLoad` (when `!has_global_write`, ignoring `OpImageWrite`),
//!      `OpImageQuerySizeLod`/`OpImageQueryLevels` (with same-block `OpImage` cloning for
//!      Vulkan standalone validity), and unmodified `Function`-var loads.
//! 3. [`gvn::run`]:
//!    - Pressure-gated dominator-tree GVN + canonical-address `PhysicalStorageBuffer` load
//!      CSE (not poisoned by opaque `OpImageWrite` when `!has_global_write`) + immutable
//!      `UniformConstant` descriptor CSE + `OpImageQuery*` CSE (keeping `OpImage` and
//!      `OpSampledImage` strictly same-block per Vulkan standalone rules).
//! 4. Pure DCE via [`super::guard_coalesce::pure_dce`].
//!
//! Global gate: if the final module's peak live dwords exceed `initial_peak`, returns `None`
//! so register pressure never grows. Every module rebuild prunes dangling
//! `OpDecorate NoContraction` annotations and preserves structured merge ops.

use crate::module::Stage;

#[path = "volumetrics_v2_alg.rs"]
mod alg;
#[path = "volumetrics_v2_gvn.rs"]
mod gvn;
#[path = "volumetrics_v2_ir.rs"]
mod ir;
#[path = "volumetrics_v2_loop.rs"]
mod loop_opt;
#[path = "volumetrics_v2_psb_narrow.rs"]
mod psb_narrow;

const MAX_ROUNDS: usize = 4;

/// Detailed counters returned by [`run`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) sext64_collapsed: usize,
    pub(crate) alg_folds: usize,
    pub(crate) demorgan_folds: usize,
    pub(crate) fn_var_fwd: usize,
    pub(crate) loops_unswitched: usize,
    pub(crate) licm_hoisted: usize,
    pub(crate) licm_loads: usize,
    pub(crate) licm_queries: usize,
    pub(crate) gvn_pure: usize,
    pub(crate) gvn_uc_desc: usize,
    pub(crate) gvn_psb_load: usize,
    pub(crate) psb_narrowed: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.sext64_collapsed
            + self.alg_folds
            + self.demorgan_folds
            + self.fn_var_fwd
            + self.loops_unswitched
            + self.licm_hoisted
            + self.licm_loads
            + self.licm_queries
            + self.gvn_pure
            + self.gvn_uc_desc
            + self.gvn_psb_load
            + self.psb_narrowed
            + self.dce_rounds
            > 0
    }
}

/// Whether `VICTORY_VOLUMETRICS_V2` is enabled (default OFF; `1|on|true|ON|TRUE` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_VOLUMETRICS_V2").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_VOLUMETRICS_V2=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "volumetrics_v2 applied");
        *spirv = out;
    }
}

/// Runs `volumetrics_v2` on `bytes`, returning `None` if unchanged or peak live dwords grew.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    if let Some((next, nst)) = psb_narrow::run(&cur) {
        total.psb_narrowed += nst.loads_narrowed;
        cur = next;
    }

    for round in 0..MAX_ROUNDS {
        let mut changed = false;

        if let Some((next, st)) = alg::run(&cur) {
            total.sext64_collapsed += st.sext64_collapsed;
            total.alg_folds += st.alg_folds;
            total.demorgan_folds += st.demorgan_folds;
            total.fn_var_fwd += st.fn_var_fwd;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = loop_opt::run(&cur, round == 0, initial_peak) {
            total.loops_unswitched += st.loops_unswitched;
            total.licm_hoisted += st.licm_hoisted;
            total.licm_loads += st.licm_loads;
            total.licm_queries += st.licm_queries;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = gvn::run(&cur) {
            total.gvn_pure += st.pure_elim;
            total.gvn_uc_desc += st.uc_desc_elim;
            total.gvn_psb_load += st.psb_load_elim;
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
    // Always prune any dangling NoContraction decorations introduced by external DCE.
    if let Some(pruned) = ir::prune_dangling_decorations(&cur) {
        cur = pruned;
    }
    let after_peak = super::pbr_slim::max_peak_dwords(&cur)?;
    total.after_peak = after_peak;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, "volumetrics_v2 reverted: peak live dwords grew");
        return None;
    }
    Some((cur, total))
}

#[cfg(test)]
#[path = "tests_volumetrics_v2.rs"]
mod tests;
