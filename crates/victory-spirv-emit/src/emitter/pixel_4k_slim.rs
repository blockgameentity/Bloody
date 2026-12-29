//! `VICTORY_PIXEL_4K_SLIM=1` (default off; keyed in both shader caches):
//! strictly `NoContraction`-safe, register-pressure-gated (`after_peak <= initial_peak`)
//! post-emit optimization pass targeting the top 4K pixel shaders:
//! - `000d0757f026318b` (`TL_PS_NoDir_PBR_MATERIAL_STANDARD`)
//! - `7989d90bd6d04b9c` (`ps_light_proxy_conservative`, point + spot)
//! - `a08d5dedcc10d0b7` (`PS_DeferredPedTexturedNC`)
//! - `4768db2bb62abfb1` (`PS_DeferredPedTexturedNC` variant)
//! - `61876387383cc08a` (`PS_TexturedDeferred`)
//! - `ed39f2d03ec43980` (`TL_PS_NoDir_PBR_MATERIAL_SKIN`)
//! - `2b01576397e1cc14` (`PS_CompositeNMBNoise`)
//!
//! Sub-passes (iterated to fixed point, up to 4 rounds):
//! 1. **Cross-block `Function`-variable liveness DSE + forwarding** ([`fn_mem::run`]):
//!    arbitrary-width `Vec<u64>` backward liveness dead-store elimination, intra-block
//!    store-to-load forwarding, redundant same-value store elimination, and dead var drop.
//! 2. **Interprocedural read-only call, descriptor, image & address CSE** ([`resolve::run`]):
//!    deduplicates immutable descriptor-resolve calls (`resolve_table_bounds_root`,
//!    `resolve_table_view_root`, `ptr_check_root_reach`, `ptr_check_reach`),
//!    `UniformConstant` / `NonWritable StorageBuffer` loads, `OpAccessChain`,
//!    `OpConvertUToPtr`, `OpImage*` query/fetch/explicit-sample/gather ops (and
//!    same-block `OpImageSampleImplicitLod`), and clobber-safe read-only calls/loads.
//! 3. **Interprocedural non-negative bounds & integer folds** ([`bounds::run`]):
//!    proves `ptr_check_reach` and `resolve_table_bounds_root` struct fields non-negative,
//!    collapsing `SMax(x, 0)`, `SMax(SMax(x, 0) - k, 0)`, `UMin`, `OpSelect`,
//!    `OpCompositeExtract(OpCompositeConstruct)`, `OpBitcast`, `OpBitFieldUExtract`, and
//!    exact integer identity/comparison folds.
//! 4. **Strictly `NoContraction`-safe FP & `legacy_mul` folds** ([`fp::run`]):
//!    `NMax(NMax(x, x), y)`, `FAbs`/`FNegate` chains, `Fma(-a, -b, c)`, non-NC
//!    `Fma(a, 1.0, c) -> FAdd/FSub`, `FAbs(x) < c`, `FAbs(x) < FLT_MIN -> x == 0.0`
//!    for proven non-subnormal values, and finite non-subnormal `legacy_mul` collapse.
//! 5. **Existing `pbr_slim` & `pure_dce` passes**:
//!    runs `super::pbr_slim::run` (exact algebraic + sign-bit finiteness + pressure-gated
//!    GVN) and `super::guard_coalesce::pure_dce`.
//!
//! Global gate: reverts to input bytes if `after_peak > initial_peak`.

#[path = "pixel_4k_slim_bounds.rs"]
mod bounds;
#[path = "pixel_4k_slim_facts.rs"]
mod facts;
#[path = "pixel_4k_slim_fn.rs"]
mod fn_mem;
#[path = "pixel_4k_slim_fp.rs"]
mod fp;
#[path = "pixel_4k_slim_ir.rs"]
mod ir;
#[path = "pixel_4k_slim_lca.rs"]
mod lca;
#[path = "pixel_4k_slim_resolve.rs"]
mod resolve;

use crate::module::Stage;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) fn_stores_dead: usize,
    pub(crate) fn_loads_fwd: usize,
    pub(crate) fn_vars_dropped: usize,
    pub(crate) lca_groups: usize,
    pub(crate) lca_calls_removed: usize,
    pub(crate) call_cse: usize,
    pub(crate) load_cse: usize,
    pub(crate) addr_cse: usize,
    pub(crate) img_cse: usize,
    pub(crate) smax_folded: usize,
    pub(crate) umin_folded: usize,
    pub(crate) select_folded: usize,
    pub(crate) extract_folded: usize,
    pub(crate) bitcast_folded: usize,
    pub(crate) int_folded: usize,
    pub(crate) nmax_self: usize,
    pub(crate) fabs_elim: usize,
    pub(crate) fneg_elim: usize,
    pub(crate) fma_one: usize,
    pub(crate) fma_neg: usize,
    pub(crate) legacy_dropped: usize,
    pub(crate) pbr_gvn_elim: usize,
    pub(crate) pbr_legacy_folded: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.fn_stores_dead
            + self.fn_loads_fwd
            + self.fn_vars_dropped
            + self.lca_groups
            + self.lca_calls_removed
            + self.call_cse
            + self.load_cse
            + self.addr_cse
            + self.img_cse
            + self.smax_folded
            + self.umin_folded
            + self.select_folded
            + self.extract_folded
            + self.bitcast_folded
            + self.int_folded
            + self.nmax_self
            + self.fabs_elim
            + self.fneg_elim
            + self.fma_one
            + self.fma_neg
            + self.legacy_dropped
            + self.pbr_gvn_elim
            + self.pbr_legacy_folded
            + self.dce_rounds
            > 0
    }
}

/// Whether `VICTORY_PIXEL_4K_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PIXEL_4K_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run_with_stats`] in place for Pixel shaders when `VICTORY_PIXEL_4K_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || stage != Stage::Pixel {
        return;
    }
    if let Some((out, st)) = run_with_stats(spirv) {
        tracing::debug!(?st, "pixel_4k_slim applied");
        *spirv = out;
    }
}

/// Runs `pixel_4k_slim` on `bytes`, returning `None` if unchanged or peak live dwords grew.
#[allow(dead_code)]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs `pixel_4k_slim` on `bytes` and returns optimized bytes plus detailed [`Stats`].
pub(crate) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let accept_if_cool = |cand: Vec<u8>, cur_peak: u32| -> Option<(Vec<u8>, u32)> {
        let cand = super::guard_coalesce::pure_dce(&cand).unwrap_or(cand);
        let p = super::pbr_slim::max_peak_dwords(&cand)?;
        (p <= initial_peak.max(cur_peak)).then_some((cand, p))
    };

    let mut cur_peak = initial_peak;
    let mut lca_done = false;
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;

        if let Some((next, st)) = fn_mem::run(&cur) {
            let next = super::guard_coalesce::pure_dce(&next).unwrap_or(next);
            if let Some(p) = super::pbr_slim::max_peak_dwords(&next)
                && p <= initial_peak
            {
                total.fn_stores_dead += st.stores_dead;
                total.fn_loads_fwd += st.loads_fwd;
                total.fn_vars_dropped += st.vars_dropped;
                cur = next;
                cur_peak = p;
                changed = true;
            }
        }
        if let Some((next, st)) = bounds::run(&cur)
            && let Some((cleaned, p)) = accept_if_cool(next, cur_peak)
            && p <= initial_peak
        {
            total.smax_folded += st.smax_folded;
            total.umin_folded += st.umin_folded;
            total.select_folded += st.select_folded;
            total.extract_folded += st.extract_folded;
            total.bitcast_folded += st.bitcast_folded;
            total.int_folded += st.int_folded;
            cur = cleaned;
            cur_peak = p;
            changed = true;
        }
        if let Some((next, st)) = fp::run(&cur)
            && let Some((cleaned, p)) = accept_if_cool(next, cur_peak)
            && p <= initial_peak
        {
            total.nmax_self += st.nmax_self;
            total.fabs_elim += st.fabs_elim;
            total.fneg_elim += st.fneg_elim;
            total.fma_one += st.fma_one;
            total.fma_neg += st.fma_neg;
            total.legacy_dropped += st.legacy_dropped;
            cur = cleaned;
            cur_peak = p;
            changed = true;
        }
        if let Some((next, st)) = super::pbr_slim::run(&cur)
            && let Some((cleaned, p)) = accept_if_cool(next, cur_peak)
            && p <= initial_peak
        {
            total.pbr_gvn_elim += st.gvn_elim;
            total.pbr_legacy_folded +=
                st.finite.legacy_folded + st.finite.legacy_nr + st.finite.legacy_half;
            cur = cleaned;
            cur_peak = p;
            changed = true;
        }
        if !lca_done {
            lca_done = true;
            if let Some((next, st)) = lca::run(&cur, initial_peak)
                && let Some((cleaned, p)) = accept_if_cool(next, cur_peak)
                && p <= initial_peak
            {
                total.lca_groups += st.groups_hoisted;
                total.lca_calls_removed += st.calls_removed;
                cur = cleaned;
                cur_peak = p;
                changed = true;
            }
        }
        if let Some((next, st)) = resolve::run(&cur)
            && let Some((cleaned, p)) = accept_if_cool(next, cur_peak)
            && p <= initial_peak
        {
            total.call_cse += st.call_cse;
            total.load_cse += st.load_cse;
            total.addr_cse += st.addr_cse;
            total.img_cse += st.img_cse;
            cur = cleaned;
            cur_peak = p;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            total.dce_rounds += 1;
            cur = cleaned;
            cur_peak = super::pbr_slim::max_peak_dwords(&cur).unwrap_or(cur_peak);
            changed = true;
        }
        if !changed {
            break;
        }
    }

    if !total.any() && cur.len() >= bytes.len() {
        return None;
    }
    let after_peak = super::pbr_slim::max_peak_dwords(&cur)?;
    total.after_peak = after_peak;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, "pixel_4k_slim reverted: peak live dwords grew");
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

#[cfg(test)]
pub(super) fn diagnose_subpasses(bytes: &[u8]) -> String {
    let p0 = super::pbr_slim::max_peak_dwords(bytes).unwrap_or(0);
    let dce = |b: Vec<u8>| super::guard_coalesce::pure_dce(&b).unwrap_or(b);
    let fmt = |label: &str, r: Option<Vec<u8>>| match r {
        None => format!("{label}=none"),
        Some(b) => {
            let b = dce(b);
            let p = super::pbr_slim::max_peak_dwords(&b).unwrap_or(0);
            format!("{label}=Δbytes:{:+} peak:{p0}->{p}", b.len() as isize - bytes.len() as isize)
        }
    };
    let s_fn = fmt("fn", fn_mem::run(bytes).map(|(b, _)| b));
    let s_res = fmt("resolve", resolve::run(bytes).map(|(b, _)| b));
    let s_bnd = fmt("bounds", bounds::run(bytes).map(|(b, _)| b));
    let s_fp = fmt("fp", fp::run(bytes).map(|(b, _)| b));
    let s_pbr = fmt("pbr", super::pbr_slim::run(bytes).map(|(b, _)| b));
    let s_dce = fmt("dce", super::guard_coalesce::pure_dce(bytes));
    format!("{s_fn} | {s_res} | {s_bnd} | {s_fp} | {s_pbr} | {s_dce}")
}
