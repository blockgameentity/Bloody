//! `VICTORY_TILED_TAA_SLIM=1` (default off; keyed in both shader caches):
//! strictly sound, register-pressure-gated (`after_peak <= initial_peak`) post-emit
//! optimization pass for Compute + Pixel shaders targeting tiled lighting & post-FX:
//! - `993228c80de75c41` (`tiled_lighting:CS_ClusterLightsWorldSpace`)
//! - `000d0757f026318b` (`TL_PS_NoDir_PBR_MATERIAL_STANDARD`)
//! - `ed39f2d03ec43980` (`TL_PS_NoDir_PBR_MATERIAL_SKIN`)
//! - `225f7456a170b50e` (`TAA2:CS_TAA2_Resolve`)
//! - `8a807bf7cf216f60` (`tiled_lighting:CS_GenerateMaterialMasks`)
//! - `9c6a0916b376a83f` (`tiled_lighting:CS_MaterialTilesInitial`)
//! - `2b01576397e1cc14` (`PS_CompositeNMBNoise`)
//!
//! Combines four strictly sound sub-passes (iterated to fixed point, up to 4 rounds):
//! 1. **Wave64-on-Wave32 barrier batching & wave-base folding** ([`barrier::run`]):
//!    - Folds `gl_LocalInvocationIndex & ~63 -> 0` when `LocalSize` product <= 64.
//!    - Reuses same-predicate `readfirstlane` ballot / `FindILsb` / winner-half loads
//!      across reconvergent structured regions without intervening barriers or WG writes.
//!    - Fuses independent same-predicate `readfirstlane` exchanges into a single packed
//!      bank write + single `OpControlBarrier` (using the last exchange's bank so the
//!      following barrier always hits the opposite bank).
//! 2. **Cross-block `Function`-variable liveness DSE + forwarding** ([`fn_mem::run`]):
//!    exact backward liveness dead-store elimination, intra-block store-to-load
//!    forwarding, redundant same-value store elimination, and dead variable removal on
//!    non-escaped scalar/vector `Function` variables.
//! 3. **Read-only call & image CSE** ([`resolve::run`]):
//!    pressure-gated dominator-tree CSE for proven read-only `OpFunctionCall`s (e.g.
//!    `resolve_table_bounds_root`) and read-only `OpImage*` fetch/sample/query ops.
//! 4. **Exact `NoContraction`-respecting FP/algebraic folds & pressure-gated GVN**
//!    ([`fp::run`]): redundant `FAbs` drops on provably non-negative values,
//!    `NMax(NMax(x,x), finite_c) -> NMax(x, finite_c)`, `Fma(-a,-b,c) -> Fma(a,b,c)`,
//!    `Fma(a,1.0,c) -> FAdd(a,c)` (non-NC), bitcast/extract/select/int folds, and
//!    dominated pure GVN.
//! 5. **Pure DCE** via [`super::guard_coalesce::pure_dce`].
//!
//! Global gate: reverts to input bytes if peak live dwords exceed `initial_peak`.

#[path = "tiled_taa_slim_barrier.rs"]
mod barrier;
#[path = "tiled_taa_slim_fn.rs"]
mod fn_mem;
#[path = "tiled_taa_slim_fp.rs"]
mod fp;
#[path = "tiled_taa_slim_ir.rs"]
mod ir;
#[path = "tiled_taa_slim_resolve.rs"]
mod resolve;

use crate::module::Stage;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) wave_base_folded: usize,
    pub(crate) ballot_reused: usize,
    pub(crate) barriers_fused: usize,
    pub(crate) fn_stores_dead: usize,
    pub(crate) fn_loads_fwd: usize,
    pub(crate) fn_vars_dropped: usize,
    pub(crate) call_cse: usize,
    pub(crate) img_cse: usize,
    pub(crate) fp_folds: usize,
    pub(crate) gvn_elim: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.wave_base_folded
            + self.ballot_reused
            + self.barriers_fused
            + self.fn_stores_dead
            + self.fn_loads_fwd
            + self.fn_vars_dropped
            + self.call_cse
            + self.img_cse
            + self.fp_folds
            + self.gvn_elim
            + self.dce_rounds
            > 0
    }
}

/// Whether `VICTORY_TILED_TAA_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TILED_TAA_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for Compute and Pixel shaders when `VICTORY_TILED_TAA_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || !matches!(stage, Stage::Compute | Stage::Pixel) {
        return;
    }
    if let Some((out, st)) = run_with_stats(spirv) {
        tracing::debug!(?st, "tiled_taa_slim applied");
        *spirv = out;
    }
}

/// Runs `tiled_taa_slim` on `bytes`, returning `None` if unchanged or peak live dwords grew.
#[allow(dead_code)]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `tiled_taa_slim` on `bytes` and returns optimized bytes plus detailed [`Stats`].
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = barrier::run(&cur) {
            total.wave_base_folded += st.wave_base_folded;
            total.ballot_reused += st.ballot_reused;
            total.barriers_fused += st.barriers_fused;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = fn_mem::run(&cur) {
            total.fn_stores_dead += st.stores_dead;
            total.fn_loads_fwd += st.loads_fwd;
            total.fn_vars_dropped += st.vars_dropped;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = resolve::run(&cur) {
            total.call_cse += st.call_cse;
            total.img_cse += st.img_cse;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = fp::run(&cur) {
            total.fp_folds += st.folds;
            total.gvn_elim += st.gvn_elim;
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
        tracing::debug!(initial_peak, after_peak, "tiled_taa_slim reverted: peak live dwords grew");
        return None;
    }
    Some((cur, total))
}

#[cfg(test)]
#[path = "tests_tiled_taa_slim.rs"]
mod tests;
