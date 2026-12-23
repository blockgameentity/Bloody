//! Compute modules leave the emitter without a real call (default on; `VICTORY_GUARD_INLINE_BUDGET=0`, `off` or
//! `false` = off; keyed in both shader caches).
//!
//! One `DontInline` call *anywhere* in a compute module makes the NVIDIA driver compile the whole program in a mode
//! that can call: the active mask lives on a software stack in local memory, and every divergent branch, the main
//! loop's included, pays a `VOTE`, a `WARPSYNC` and one to seven stores there. [`super::inline_auto`] inlines the
//! helpers of modules up to 256 KiB; above that [`super::inline_loops`] inlines the calls in loops and leaves the
//! ones before them, and those few (10 to 26 table resolves) put the whole program in that mode. A pass that grows
//! a module past the byte cap therefore costs far more than the code it adds.
//!
//! RTX 4090, 2026-12-23, only the control words of the finished module changed. Real SASS of
//! `CS_GenerateShadowMasks_NoHair`: local stores 981 -> 0, `VOTE` 515 -> 79, `WARPSYNC` 350 -> 53, instructions
//! -11 %. Timed on the device (gate G21: synthetic data, so a direction and not a frame time): `CS_TAA2_Resolve`
//! 2.5 times faster, `CS_ReconstructRaymarch` 4.4, `CS_Gather_Classified_2` 3.2, `CS_GatherRaymarched` 2.7, six skinning
//! and buffer kernels 2.8 to 4.8, two of those with 70 % more instructions. The driver's compile time over the 16
//! modules of 75k to 130k expanded instructions did not grow in sum (nine giants: 88 -> 87 s, peak memory +5 %); over 36
//! smaller hot ones it grew 7 %.
//!
//! So the last step counts what is left with every call expanded ([`super::inline_budget::expanded_raw`]) and, up to
//! the budget, turns every `DontInline` into `Inline`. Only control words change: the module computes the same.
//! It releases the bodies [`super::typed_pin`] kept out of the earlier passes' copies (the driver copies them
//! instead). A search loop pinned by an opt-in switch (`VICTORY_GUARD_SPLIT_SEARCH`, `VICTORY_REACH_SPLIT`) stays.

use crate::module::Stage;

/// Expanded instructions up to which a module is made call-free: one compute module of the title's 2,726 cached ones
/// is above it (2026-12-23), where the driver's compile time is not measured.
const DEFAULT_BUDGET: usize = 150_000;

/// The budget: `VICTORY_GUARD_INLINE_BUDGET=<kinstr>` or the default, `None` when rolled back.
fn budget() -> Option<usize> {
    super::switch::default_on("VICTORY_GUARD_INLINE_BUDGET")
        .then(|| super::inline_budget::budget().unwrap_or(DEFAULT_BUDGET))
}

/// Makes a finished compute module call-free when it fits the budget; answers how many functions changed.
pub(crate) fn apply(stage: Stage, spirv: &mut [u8]) -> usize {
    if stage != Stage::Compute || !super::inline_auto::is_auto() {
        return 0;
    }
    let fits = budget().is_some_and(|max| super::inline_budget::expanded_raw(spirv).is_some_and(|n| n <= max));
    if !fits {
        return 0;
    }
    let pinned = super::inline_auto::pinned_by_switch(spirv);
    super::inline_auto::inline_all_but(spirv, &pinned)
}

#[cfg(test)]
#[path = "tests_call_free.rs"]
mod tests;
