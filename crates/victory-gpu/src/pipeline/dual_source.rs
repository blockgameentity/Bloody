//! Dual-source blending, per pipeline.
//!
//! The title's transmission blends (glass, `PS_Textured_Eight`, `PS_Textured`,
//! `PS_AlphaTransmission`, ptfx into the lit HDR target) name `SRC1_COLOR` /
//! `SRC1_ALPHA` destination factors in `CB_BLEND0_CONTROL`: the console's CB
//! takes the pixel shader's `mrt1` export as source 1 of target 0. The emitter
//! declares `mrt1` at `Location 1`, which in Vulkan is not source 1, so those
//! draws blended an undefined value.
//!
//! Decided here, per bind: when target 0's blend reads `SRC1_*` and the device
//! has `dualSrcBlend`, the pipeline is the *dual-source variant* -- its own
//! pipeline key ([`super::vulkan`]), its own GPL fragment-shader part
//! (`<hash>|dual`, [`super::linked`]), its own warm entry (`|dual`,
//! [`super::hot_pipelines`]) -- whose pixel module has `mrt1` at
//! `Location 0, Index 1` ([`super::dual_source_spirv`]). Pipelines whose
//! blend reads no `SRC1_*` are keyed, translated and built exactly as before.
//!
//! Without `dualSrcBlend` (or with `VICTORY_DUAL_SOURCE=0`, the A/B switch) an
//! `SRC1_*` factor is not allowed at all, so the dynamic blend equation reads
//! each as its `SRC_*` twin ([`equation`]), logged once. `SRC1_*` on targets
//! 1..7 always is: `maxFragmentDualSrcAttachments` is 1.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::dynamic::BlendEquation;

use super::draw_state::State;

/// Dual-source variants whose pixel module was rewritten.
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
/// Variants whose pixel module had no `mrt1` output to move (built unchanged).
static UNCHANGED: AtomicU64 = AtomicU64::new(0);
/// Variants whose pixel module could not be rewritten (built unchanged, logged).
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Blend equations whose `SRC1_*` factors were read as `SRC_*` (no device
/// support, the switch, or a target other than 0).
static FALLBACK: AtomicU64 = AtomicU64::new(0);

fn count(counter: &AtomicU64) -> u64 {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    counter.fetch_add(1, Ordering::Relaxed) + 1
}

/// `dual_source.*` for the counters file.
fn fields(out: &mut Vec<(String, u64)>) {
    for (name, counter) in
        [("rewritten", &REWRITTEN), ("unchanged", &UNCHANGED), ("refused", &REFUSED), ("fallback", &FALLBACK)]
    {
        out.push((format!("dual_source.{name}"), counter.load(Ordering::Relaxed)));
    }
}

/// `VICTORY_DUAL_SOURCE=0`: the fallback on a device that has the feature.
fn switched_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("VICTORY_DUAL_SOURCE").is_some_and(|v| v == "0"))
}

/// Whether `SRC1_*` factors may be used: the device enabled `dualSrcBlend` and
/// the switch is not off. Before a device is open (unit tests) only the switch
/// counts; the answer is fixed once one is.
pub(crate) fn supported() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = ON.get() {
        return *on;
    }
    let Some(queue) = crate::record::shared_if_open() else {
        return !switched_off();
    };
    let feature = queue.device().extensions.dual_src_blend;
    let on = feature && !switched_off();
    tracing::info!(
        feature,
        switched_off = switched_off(),
        "dual-source blending: SRC1_* factors {}",
        if on { "read the pixel shader's mrt1 as Location 0 Index 1" } else { "are read as SRC_* (fallback)" }
    );
    *ON.get_or_init(|| on)
}

/// Whether target 0's blend under `state` reads the second output.
pub(crate) fn reads_src1(state: &State) -> bool {
    super::dynamic::blend_of(state).is_some_and(|b| b.equation().reads_src1())
}

/// Whether a bind under `state` is the dual-source variant.
pub(crate) fn wanted(state: &State) -> bool {
    reads_src1(state) && supported()
}

/// The dynamic equation of target `at`: `SRC1_*` read as `SRC_*` where it may
/// not be used (see the module notes).
pub(crate) fn equation(at: usize, eq: BlendEquation) -> BlendEquation {
    equation_with(at, eq, supported())
}

fn equation_with(at: usize, eq: BlendEquation, supported: bool) -> BlendEquation {
    if !eq.reads_src1() || (at == 0 && supported) {
        return eq;
    }
    if count(&FALLBACK) == 1 {
        tracing::warn!(
            target_index = at,
            supported,
            equation = ?eq,
            "dual-source blending: an SRC1_* factor is read as SRC_* (no dualSrcBlend, \
             VICTORY_DUAL_SOURCE=0, or a target other than 0); counted in dual_source.fallback"
        );
    }
    eq.without_src1()
}

/// The dual-source variant of pixel shader `hash`'s module, or `None` to use
/// `spirv` as it is (no `mrt1` output, or a module the rewrite refuses).
pub(crate) fn pixel(hash: &str, spirv: &[u8]) -> Option<Vec<u8>> {
    match super::dual_source_spirv::as_dual_source(spirv) {
        Ok(Some(dual)) => {
            let n = count(&REWRITTEN);
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(hash, n, "dual-source variant: pixel shader mrt1 is Location 0 Index 1");
            }
            Some(dual)
        }
        Ok(None) => {
            let n = count(&UNCHANGED);
            if n <= 4 || n.is_power_of_two() {
                tracing::info!(hash, n, "dual-source variant: the pixel shader has no mrt0+mrt1 pair, built unchanged");
            }
            None
        }
        Err(why) => {
            let n = count(&REFUSED);
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(hash, %why, "dual-source variant: the pixel module was not rewritten, built unchanged");
            }
            None
        }
    }
}

#[cfg(test)]
#[path = "dual_source_tests.rs"]
mod tests;
