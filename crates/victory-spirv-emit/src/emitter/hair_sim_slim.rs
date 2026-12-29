//! `VICTORY_HAIR_SIM_SLIM=1` (default off; keyed in both shader caches, `Stage::Compute`):
//! general, strictly sound post-emit optimization pass targeting the `smh_sim` hair physics
//! compute cluster (`4105abc0`, `4411bf2b`, `aae719f5`, `5e360aed`, `d62ea878`, `737053ae`,
//! `e57b21ee`, `0e213b68` — ~5.45 ms/frame, 9.9% of total RTX 4090 GPU time).
//!
//! All sub-passes are strictly sound across wave32 and wave64, respect `NoContraction`
//! and `SignedZeroInfNanPreserve 32`, and are gated so peak live dwords never exceed the
//! input module's peak (`after_peak <= initial_peak`):
//! - [`fn_opt`] (`hair_sim_slim_fn.rs`): scalar `Function` variable load forwarding,
//!   diamond SSA promotion (`OpPhi`), reverse-CFG liveness dead-store elimination, and
//!   unused variable removal.
//! - [`bool_opt`] (`hair_sim_slim_bool.rs` + `hair_sim_slim_bool_tree.rs`): exact boolean
//!   identities and monotone mask-tree factoring (`Select(c, x, And/Or(m, x))` -> `And/Or(x, K)`).
//! - [`math`] (`hair_sim_slim_math.rs` + `hair_sim_slim_math_pat.rs`): 7-op NaN-preserving
//!   constant clamp collapse (`NMin(NMax(x, lo), hi)`), `PackHalf2x16` pair merging,
//!   strictly-exact `FLT_MIN` zero-test elimination, and exact float/integer identities.
//! - [`bounds`] (`hair_sim_slim_bounds.rs`): dominated constant-offset unsigned bounds
//!   elimination, duplicate loop induction-counter consolidation, and loop-invariant
//!   pure instruction hoisting.
//! - [`gvn`] (`hair_sim_slim_gvn.rs`): dominator-tree pure value numbering (with
//!   same-block-only fallback under register pressure).

use crate::module::Stage;

#[path = "hair_sim_slim_bool.rs"]
mod bool_opt;
#[path = "hair_sim_slim_bool_tree.rs"]
mod bool_tree;
#[path = "hair_sim_slim_bounds.rs"]
mod bounds;
#[path = "hair_sim_slim_cfg.rs"]
mod cfg;
#[path = "hair_sim_slim_fn.rs"]
mod fn_opt;
#[path = "hair_sim_slim_gvn.rs"]
mod gvn;
#[path = "hair_sim_slim_ir.rs"]
mod ir;
#[path = "hair_sim_slim_math.rs"]
mod math;
#[path = "hair_sim_slim_math_pat.rs"]
mod math_pat;

const MAX_ROUNDS: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) bool_opt: bool_opt::BoolStats,
    pub(crate) math: math::MathStats,
    pub(crate) fn_opt: fn_opt::FnStats,
    pub(crate) bounds: bounds::BoundsStats,
    pub(crate) gvn: gvn::GvnStats,
    pub(crate) const_folds: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.bool_opt.any()
            || self.math.any()
            || self.fn_opt.any()
            || self.bounds.any()
            || self.gvn.any()
            || self.const_folds > 0
    }
}

/// Whether `VICTORY_HAIR_SIM_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_HAIR_SIM_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_HAIR_SIM_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "hair_sim_slim applied");
        *spirv = out;
    }
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    use_bool: bool,
    use_licm: bool,
    gvn_mode: u8, // 2 = cross-block, 1 = local, 0 = off
}

/// Runs the full `hair_sim_slim` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let modes = [
        Mode { use_bool: true, use_licm: true, gvn_mode: 2 },
        Mode { use_bool: true, use_licm: false, gvn_mode: 2 },
        Mode { use_bool: true, use_licm: true, gvn_mode: 1 },
        Mode { use_bool: true, use_licm: false, gvn_mode: 1 },
        Mode { use_bool: true, use_licm: false, gvn_mode: 0 },
        Mode { use_bool: false, use_licm: true, gvn_mode: 1 },
        Mode { use_bool: false, use_licm: false, gvn_mode: 1 },
        Mode { use_bool: false, use_licm: false, gvn_mode: 0 },
    ];
    for mode in modes {
        if let Some(res) = run_mode(bytes, initial_peak, mode) {
            return Some(res);
        }
    }
    None
}

fn run_mode(bytes: &[u8], initial_peak: u32, mode: Mode) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();
    for _ in 0..MAX_ROUNDS {
        let mut m = ir::ModuleIr::parse(&cur)?;
        let mut round_changed = false;
        let fs = fn_opt::run(&mut m);
        if fs.any() {
            total.fn_opt.add(fs);
            round_changed = true;
        }
        let ms = math::run(&mut m);
        if ms.any() {
            total.math.add(ms);
            round_changed = true;
        }
        if mode.use_bool {
            let bs = bool_opt::run(&mut m);
            if bs.any() {
                total.bool_opt.add(bs);
                round_changed = true;
            }
        }
        let bds = bounds::run(&mut m, mode.use_licm);
        if bds.any() {
            total.bounds.add(bds);
            round_changed = true;
        }
        if mode.gvn_mode > 0 {
            let gs = gvn::run(&mut m, mode.gvn_mode == 2);
            if gs.any() {
                total.gvn.add(gs);
                round_changed = true;
            }
        }
        if !round_changed {
            break;
        }
        cur = m.rebuild();
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            cur = cleaned;
        }
        if let Some(folded) = super::dead_branches::fold(&cur) {
            total.const_folds += 1;
            cur = folded;
            if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
                cur = cleaned;
            }
        }
    }
    if !total.any() && cur.len() >= bytes.len() {
        return None;
    }
    let after_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(
            initial_peak,
            after_peak,
            ?mode,
            "hair_sim_slim reverted: peak live dwords grew"
        );
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_hair_sim_slim.rs"]
mod tests;
