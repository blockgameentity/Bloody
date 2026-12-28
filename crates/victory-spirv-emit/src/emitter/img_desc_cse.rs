//! `VICTORY_IMG_DESC_CSE=1` (default off; keyed in both shader caches):
//! image/sampler descriptor CSE, both-arms hoisting, structured same-condition
//! branch fusion, dominated boolean/dimension fact folding, and canonical
//! guarded PSB descriptor load CSE.
//!
//! Sub-passes (iterated to a fixpoint, max 4 rounds):
//! 1. [`uc_cse::fold_op_image_sampled`]: unwraps `OpImage(OpSampledImage(img, samp))`.
//! 2. [`uc_cse::hoist_both_arms`]: non-speculative hoisting of identical
//!    immutable `UniformConstant` `OpAccessChain`/`OpLoad`/`OpImage` from both
//!    arms of a 2-way selection into its header.
//! 3. [`dom_facts`]: dominator-tree boolean/dimension fact folding.
//! 4. [`region_fuse`]: structured SESE same-condition selection fusion
//!    (handles nested `OpSelectionMerge`s and safe `OpImageSampleImplicitLod`).
//! 5. [`uc_cse::cse_dom_uc_and_image`]: dominator-tree `UniformConstant` +
//!    `OpImage` CSE across blocks exposed by fusion/folding.
//! 6. [`guarded_psb`]: canonical-address guarded PSB load CSE.

mod dom_facts;
mod guarded_psb;
mod region_fuse;
mod region_fuse_flow;
mod uc_cse;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) op_image_folded: usize,
    pub(super) both_arms_hoisted: usize,
    pub(super) dom_uc_eliminated: usize,
    pub(super) regions_fused: usize,
    pub(super) facts_folded: usize,
    pub(super) guarded_psb_saved: usize,
    pub(super) rounds: usize,
}

impl Stats {
    fn total(self) -> usize {
        self.op_image_folded
            + self.both_arms_hoisted
            + self.dom_uc_eliminated
            + self.regions_fused
            + self.facts_folded
            + self.guarded_psb_saved
    }
}

/// Default ON; `VICTORY_IMG_DESC_CSE=0|off|false` disables.
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_IMG_DESC_CSE").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_IMG_DESC_CSE=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the full `img_desc_cse` pass pipeline on raw SPIR-V bytes.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut stats = Stats::default();
    let base_peak = region_fuse::module_peak_dwords(&cur);
    let within_cap = |cand: Vec<u8>| -> Option<Vec<u8>> {
        let cleaned = super::guard_coalesce::pure_dce(&cand).unwrap_or(cand);
        (base_peak == 0 || region_fuse::module_peak_dwords(&cleaned) <= base_peak).then_some(cleaned)
    };
    for _ in 0..MAX_ROUNDS {
        let before = stats.total();
        if let Some((next, n)) = uc_cse::fold_op_image_sampled(&cur) {
            cur = next;
            stats.op_image_folded += n;
        }
        if let Some((next, n)) = uc_cse::hoist_both_arms(&cur)
            && let Some(ok) = within_cap(next)
        {
            cur = ok;
            stats.both_arms_hoisted += n;
        }
        if let Some((next, n)) = dom_facts::run(&cur) {
            cur = next;
            stats.facts_folded += n;
        }
        if let Some((next, n)) = region_fuse::run(&cur, base_peak) {
            cur = next;
            stats.regions_fused += n;
        }
        if let Some((next, n)) = uc_cse::cse_dom_uc_and_image(&cur)
            && let Some(ok) = within_cap(next)
        {
            cur = ok;
            stats.dom_uc_eliminated += n;
        }
        if let Some((next, n)) = guarded_psb::run(&cur)
            && let Some(ok) = within_cap(next)
        {
            cur = ok;
            stats.guarded_psb_saved += n;
        }
        if stats.total() == before {
            break;
        }
        stats.rounds += 1;
        if let Some(dced) = super::guard_coalesce::pure_dce(&cur) {
            cur = dced;
        }
    }
    if stats.total() == 0 {
        return None;
    }
    if let Some(dced) = super::guard_coalesce::pure_dce(&cur) {
        cur = dced;
    }
    tracing::debug!(?stats, "img_desc_cse finished");
    Some((cur, stats))
}

#[cfg(test)]
#[path = "tests_img_desc_cse.rs"]
mod tests;
