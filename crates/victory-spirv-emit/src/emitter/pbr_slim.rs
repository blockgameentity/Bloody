//! `VICTORY_PBR_SLIM=1` (default off; keyed in both shader caches): general,
//! strictly sound post-emit optimization pass targeting remaining bloat in PBR
//! pixel shaders (`VS_TiledLighting+TL_*`), ScreenProbes indirect lighting
//! computes (`CS_FinalGather_*`, `CS_ScreenProbes_TemporalResolve`), and `TAA2`.
//!
//! Combines three strictly sound, `<= +0` peak-live-dword sub-passes:
//! - [`alg`] (`pbr_slim_alg.rs`): exact `OpCompositeConstruct` zero ->
//!   `OpConstantNull`, `OpBitcast` roundtrips, same-block `OpIMul`+`OpUMulExtended`
//!   reuse, `UnpackHalf2x16(BFE/LShr(x,16)).x -> UnpackHalf2x16(x).y`,
//!   `(x + 4k) & ~3 -> (x & ~3) + 4k`, `FAbs`/`FNegate`/`Fma(-a,-b,c)` and
//!   bool/select identities.
//! - [`finite`] (`pbr_slim_finite.rs` + `pbr_slim_dom.rs`): bidirectional
//!   `f32 <-> i32/u32` sign-bit domain flow (proving octahedral normal decoding
//!   finite and eliminating `rsq == 0`), same-operand `Fma(x, x, c)` non-negativity,
//!   exact Newton-Raphson `legacy_mul(x^2, fma(-x, x, K))` elimination, redundant
//!   `FAbs(x)` removal for `lo >= 0.0`, and `v_cvt_i32_f32` `x == x` / range-clamp
//!   folding.
//! - [`gvn`] (`pbr_slim_gvn.rs`): strictly pressure-gated (`<= +0` peak live
//!   dwords via `hoist_gate::Gate`) dominator-tree GVN over pure instructions,
//!   plus `guard_coalesce::pure_dce`.

#[path = "pbr_slim_alg.rs"]
mod alg;
#[path = "pbr_slim_dom.rs"]
mod dom;
#[path = "pbr_slim_dom_int.rs"]
mod dom_int;
#[path = "pbr_slim_finite.rs"]
mod finite;
#[path = "pbr_slim_gvn.rs"]
mod gvn;

pub(crate) use self::alg::AlgStats;
pub(crate) use self::finite::FiniteStats;
#[cfg(test)]
pub(crate) use self::gvn::max_peak_dwords;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) alg: AlgStats,
    pub(crate) finite: FiniteStats,
    pub(crate) gvn_elim: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.alg.any() || self.finite.any() || self.gvn_elim > 0
    }
}

/// Whether `VICTORY_PBR_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PBR_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_PBR_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, _)) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the full `pbr_slim` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = gvn::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = alg::run(&cur) {
            total.alg.zero_vec += st.zero_vec;
            total.alg.bitcast += st.bitcast;
            total.alg.unpack_half += st.unpack_half;
            total.alg.align_add += st.align_add;
            total.alg.imul_umul += st.imul_umul;
            total.alg.float_id += st.float_id;
            total.alg.bool_sel += st.bool_sel;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = finite::run(&cur) {
            total.finite.legacy_folded += st.legacy_folded;
            total.finite.legacy_nr += st.legacy_nr;
            total.finite.legacy_half += st.legacy_half;
            total.finite.zero_test_folded += st.zero_test_folded;
            total.finite.fabs_dropped += st.fabs_dropped;
            total.finite.cmp_folded += st.cmp_folded;
            cur = next;
            changed = true;
        }
        if let Some((next, n)) = gvn::run(&cur) {
            total.gvn_elim += n;
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            cur = cleaned;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    if !total.any() && cur.len() >= bytes.len() {
        return None;
    }
    let after_peak = gvn::max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, "pbr_slim reverted: peak live dwords grew");
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_pbr_slim.rs"]
mod tests;
