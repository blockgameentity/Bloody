//! `VICTORY_PIXEL_PBR_V2=1` (default off; `Stage::Pixel`):
//! strictly sound, O(N), `NoContraction`-safe, register-pressure-gated
//! (`after_peak <= initial_peak`) post-emit Pixel shader optimization pass
//! targeting the remaining top 4K pixel shaders after all 14 W5–W8 passes
//! (including `pixel_4k_slim`, `ftz_slim`, and `guard_slim_v3`):
//! - `2b01576397e1cc14` (`PS_CompositeNMBNoise`)
//! - `000d0757f026318b` (`TL_PS_NoDir_PBR_MATERIAL_STANDARD`)
//! - `3e15e6530c6fa914` (`PS_LinearDepthOpaque`)
//! - `570d9e402cd6dd8b` (`PS_GaussianPyramidSynthesisWithVignette`)
//! - `91a94a8293772cfa` (`PS_PropFoliageDeferredTo_GBuffer`)
//! - `ed39f2d03ec43980` (`TL_PS_NoDir_PBR_MATERIAL_SKIN`)
//! - `a08d5dedcc10d0b7` (`PS_DeferredPedTexturedNC`)
//! - `12c679537951055b` (`PS_DeferredTextured`)
//! - `61876387383cc08a` (`PS_TexturedDeferred`)
//! - `4768db2bb62abfb1` (`PS_DeferredPedTexturedNC`)
//!
//! Sub-passes (iterated to fixed point, up to 4 rounds):
//! 1. **Cross-block `Function`-var dominator forwarding + DSE** ([`mem::run`]):
//!    forwards dominating `OpStore`s into `OpLoad`s across blocks (invalidating at
//!    loop headers / clobbers), eliminates dead stores via backward bitset liveness,
//!    and removes dead `Function` variables.
//! 2. **Dominator-edge range / reach / boolean folding + dead-arm bypass** ([`dom::run`]):
//!    tracks `[lo, hi]` unsigned & signed intervals and boolean facts along CFG edges
//!    (`OpBranchConditional`), folds redundant `ptr_check_root_reach` / bounds checks,
//!    `OpSelect`, `OpLogical*`, and bypasses provably dead single-block selections.
//! 3. **Both-arms descriptor hoisting + dominator-tree CSE** ([`cse::run`]):
//!    hoists identical `UniformConstant` `OpLoad`/`OpAccessChain`/`OpImage`/
//!    `OpSampledImage` (and pure address ops) from both arms of 2-way selections,
//!    then runs dominator-tree CSE for `UniformConstant` loads, image ops,
//!    commutative `OpIAdd`, `OpConvertUToPtr`, `OpCompositeExtract`, `OpBitcast`,
//!    `OpBitwiseAnd`, and clobber-safe `PhysicalStorageBuffer` loads.
//! 4. **Safe structured same-condition selection fusion** ([`fuse::run`]):
//!    fuses adjacent 2-way selections sharing the exact same SSA condition,
//!    preserving quad-uniformity for derivative/implicit-LOD ops.
//! 5. **Strictly `NoContraction`-safe FP / `legacy_mul` / `v_cvt_u32_f32` folds** ([`fp::run`]):
//!    tracks `F32Facts` (`nonneg`, `pos_normal`, `finite`, `non_subnormal`,
//!    `in_u32_range`) including `gl_FragCoord.xy`, `FAdd(nonneg, >=FLT_MIN)`, and
//!    `Fma(x, x, >=FLT_MIN)`, folding dead zero/`FLT_MIN`/`v_cvt_u32_f32` guards,
//!    non-NC `legacy_mul`s on proven-finite-normal pairs, and exact `OpSelect` rules.
//!
//! Global gate: prunes dangling `OpDecorate NoContraction`, runs `pure_dce`, and
//! reverts to input bytes if `after_peak > initial_peak`.

#[path = "pixel_pbr_v2_alias.rs"]
mod alias;
#[path = "pixel_pbr_v2_cse.rs"]
mod cse;
#[path = "pixel_pbr_v2_dom.rs"]
mod dom;
#[path = "pixel_pbr_v2_fp.rs"]
mod fp;
#[path = "pixel_pbr_v2_fuse.rs"]
mod fuse;
#[path = "pixel_pbr_v2_ir.rs"]
mod ir;
#[path = "pixel_pbr_v2_lca.rs"]
mod lca;
#[path = "pixel_pbr_v2_licm.rs"]
mod licm;
#[path = "pixel_pbr_v2_mem.rs"]
mod mem;

use crate::module::Stage;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) mem_loads_fwd: usize,
    pub(crate) mem_stores_dead: usize,
    pub(crate) mem_vars_dropped: usize,
    pub(crate) dom_cmps_folded: usize,
    pub(crate) dom_selects_folded: usize,
    pub(crate) dom_logic_folded: usize,
    pub(crate) dom_arms_bypassed: usize,
    pub(crate) cse_both_hoisted: usize,
    pub(crate) cse_uc_loads: usize,
    pub(crate) cse_psb_loads: usize,
    pub(crate) cse_addrs: usize,
    pub(crate) cse_imgs: usize,
    pub(crate) cse_extracts: usize,
    pub(crate) cse_pure: usize,
    pub(crate) lca_hoisted: usize,
    pub(crate) lca_deduped: usize,
    pub(crate) licm_hoisted: usize,
    pub(crate) licm_loops: usize,
    pub(crate) branches_fused: usize,
    pub(crate) fp_guards_folded: usize,
    pub(crate) fp_cvt_simplified: usize,
    pub(crate) fp_legacy_dropped: usize,
    pub(crate) fp_select_folded: usize,
    pub(crate) fp_alg_folded: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.mem_loads_fwd
            + self.mem_stores_dead
            + self.mem_vars_dropped
            + self.dom_cmps_folded
            + self.dom_selects_folded
            + self.dom_logic_folded
            + self.dom_arms_bypassed
            + self.cse_both_hoisted
            + self.cse_uc_loads
            + self.cse_psb_loads
            + self.cse_addrs
            + self.cse_imgs
            + self.cse_extracts
            + self.cse_pure
            + self.lca_hoisted
            + self.lca_deduped
            + self.licm_hoisted
            + self.branches_fused
            + self.fp_guards_folded
            + self.fp_cvt_simplified
            + self.fp_legacy_dropped
            + self.fp_select_folded
            + self.fp_alg_folded
            + self.dce_rounds
            > 0
    }
}

/// Whether `VICTORY_PIXEL_PBR_V2` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PIXEL_PBR_V2").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for Pixel shaders when `VICTORY_PIXEL_PBR_V2=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || stage != Stage::Pixel {
        return;
    }
    if let Some((out, st)) = run(spirv) {
        tracing::debug!(?st, "pixel_pbr_v2 applied");
        *spirv = out;
    }
}

/// Runs `pixel_pbr_v2` on `bytes`, returning `None` if unchanged or peak live dwords grew.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let finish_cand = |cand: Vec<u8>| -> Option<(Vec<u8>, u32)> {
        let cand = super::guard_coalesce::pure_dce(&cand).unwrap_or(cand);
        let cand = ir::prune_dangling_decorations(&cand).unwrap_or(cand);
        let p = super::pbr_slim::max_peak_dwords(&cand)?;
        (p <= initial_peak).then_some((cand, p))
    };

    for _ in 0..MAX_ROUNDS {
        let mut changed = false;

        if let Some((next, st)) = mem::run(&cur)
            && let Some((cleaned, _)) = finish_cand(next)
        {
            total.mem_loads_fwd += st.loads_fwd;
            total.mem_stores_dead += st.stores_dead;
            total.mem_vars_dropped += st.vars_dropped;
            cur = cleaned;
            changed = true;
        } else if let Some((next, st)) = mem::run_no_phi(&cur)
            && let Some((cleaned, _)) = finish_cand(next)
        {
            total.mem_loads_fwd += st.loads_fwd;
            total.mem_stores_dead += st.stores_dead;
            total.mem_vars_dropped += st.vars_dropped;
            cur = cleaned;
            changed = true;
        } else if let Some((next, st)) = mem::run_gated(&cur, initial_peak)
            && let Some((cleaned, _)) = finish_cand(next)
        {
            total.mem_loads_fwd += st.loads_fwd;
            total.mem_stores_dead += st.stores_dead;
            total.mem_vars_dropped += st.vars_dropped;
            cur = cleaned;
            changed = true;
        }
        if let Some((next, st)) = dom::run(&cur)
            && let Some((cleaned, _)) = finish_cand(next)
        {
            total.dom_cmps_folded += st.cmps_folded;
            total.dom_selects_folded += st.selects_folded;
            total.dom_logic_folded += st.logic_folded;
            total.dom_arms_bypassed += st.arms_bypassed;
            cur = cleaned;
            changed = true;
        }
        let try_cse = |input: &[u8]| -> Option<(Vec<u8>, cse::CseStats)> {
            let modes = [
                cse::run,
                cse::run_desc_hoist_all_dom,
                cse::run_desc_only,
                cse::run_imm_and_same_block,
                cse::run_dom_only,
                cse::run_same_block_only,
            ];
            for f in modes {
                if let Some((next, st)) = f(input)
                    && let Some((cleaned, _)) = finish_cand(next)
                {
                    return Some((cleaned, st));
                }
            }
            None
        };
        if let Some((cleaned, st)) = try_cse(&cur) {
            total.cse_both_hoisted += st.both_hoisted;
            total.cse_uc_loads += st.uc_loads;
            total.cse_psb_loads += st.psb_loads;
            total.cse_addrs += st.addrs;
            total.cse_imgs += st.imgs;
            total.cse_extracts += st.extracts;
            total.cse_pure += st.pure;
            cur = cleaned;
            changed = true;
        }
        // Dominator-tree LCA hoisting across sibling blocks: try full LCA first,
        // then per-candidate slack-gated modes (with safety-margin fallback for
        // `SlowGate` estimates), then coarse leverage fallbacks.
        let tight_cap = initial_peak.saturating_sub(2);
        let lca_try = lca::run(&cur)
            .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            .or_else(|| {
                lca::run_gated(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                lca::run_gated_high_leverage(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                lca::run_gated_loads_and_calls(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                lca::run_gated_dominated(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                lca::run_gated(&cur, tight_cap)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                [
                    lca::run_high_leverage,
                    lca::run_loads_and_calls,
                    lca::run_dominated_only,
                    lca::run_high_dups_only,
                ]
                .into_iter()
                .find_map(|f| f(&cur).and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st))))
            });
        if let Some((cleaned, st)) = lca_try {
            total.lca_hoisted += st.hoisted;
            total.lca_deduped += st.deduped;
            cur = cleaned;
            changed = true;
        }
        // Loop-invariant code motion into unique preheaders: full first, then
        // per-op slack-gated, then high-leverage and per-loop gated fallbacks.
        let licm_try = licm::run(&cur)
            .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            .or_else(|| {
                licm::run_gated(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                licm::run_high_leverage(&cur)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            })
            .or_else(|| {
                licm::run_per_loop_gated(&cur, initial_peak)
                    .and_then(|(n, st)| finish_cand(n).map(|(c, _)| (c, st)))
            });
        if let Some((cleaned, st)) = licm_try {
            total.licm_hoisted += st.hoisted;
            total.licm_loops += st.loops_touched;
            cur = cleaned;
            changed = true;
        }
        if let Some((next, st)) = fuse::run(&cur) {
            // Immediately deduplicate hoisted/merged descriptors inside fused arms
            // before checking the register-pressure gate; keep fusion alone if CSE grows peak.
            let fused_cse = try_cse(&next);
            let chosen = match fused_cse {
                Some((cleaned, cs)) => Some((cleaned, cs)),
                None => finish_cand(next).map(|(c, _)| (c, cse::CseStats::default())),
            };
            if let Some((cleaned, cse_st)) = chosen {
                total.branches_fused += st.fused;
                total.cse_both_hoisted += cse_st.both_hoisted;
                total.cse_uc_loads += cse_st.uc_loads;
                total.cse_psb_loads += cse_st.psb_loads;
                total.cse_addrs += cse_st.addrs;
                total.cse_imgs += cse_st.imgs;
                total.cse_extracts += cse_st.extracts;
                total.cse_pure += cse_st.pure;
                cur = cleaned;
                changed = true;
            }
        }
        if let Some((next, st)) = fp::run(&cur)
            && let Some((cleaned, _)) = finish_cand(next)
        {
            total.fp_guards_folded += st.guards_folded;
            total.fp_cvt_simplified += st.cvt_simplified;
            total.fp_legacy_dropped += st.legacy_dropped;
            total.fp_select_folded += st.select_folded;
            total.fp_alg_folded += st.alg_folded;
            cur = cleaned;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            let cleaned = ir::prune_dangling_decorations(&cleaned).unwrap_or(cleaned);
            if let Some(p) = super::pbr_slim::max_peak_dwords(&cleaned)
                && p <= initial_peak
            {
                total.dce_rounds += 1;
                cur = cleaned;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if !total.any() && cur.len() >= bytes.len() {
        return None;
    }
    let cur = ir::prune_dangling_decorations(&cur).unwrap_or(cur);
    let after_peak = super::pbr_slim::max_peak_dwords(&cur)?;
    total.after_peak = after_peak;
    if after_peak > initial_peak {
        tracing::debug!(initial_peak, after_peak, "pixel_pbr_v2 reverted: peak live dwords grew");
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

#[cfg(test)]
pub(super) fn diagnose(bytes: &[u8]) -> String {
    let p0 = super::pbr_slim::max_peak_dwords(bytes).unwrap_or(0);
    let fmt = |label: &str, r: Option<Vec<u8>>| match r {
        None => format!("{label}=none"),
        Some(b) => {
            let b = super::guard_coalesce::pure_dce(&b).unwrap_or(b);
            let p = super::pbr_slim::max_peak_dwords(&b).unwrap_or(0);
            format!("{label}=ΔB:{:+} pk:{p0}->{p}", b.len() as isize - bytes.len() as isize)
        }
    };
    let s_mem = fmt("mem", mem::run(bytes).map(|(b, _)| b));
    let s_dom = fmt("dom", dom::run(bytes).map(|(b, _)| b));
    let s_cse = fmt("cse", cse::run(bytes).map(|(b, _)| b));
    let s_lca = fmt("lca", lca::run(bytes).map(|(b, _)| b));
    let s_licm = fmt("licm", licm::run(bytes).map(|(b, _)| b));
    let s_fus = fmt("fuse", fuse::run(bytes).map(|(b, _)| b));
    let s_fc = fmt(
        "fuse+cse",
        fuse::run(bytes).map(|(b, _)| cse::run(&b).map(|(c, _)| c).unwrap_or(b)),
    );
    let s_fp = fmt("fp", fp::run(bytes).map(|(b, _)| b));
    format!("{s_mem} | {s_dom} | {s_cse} | {s_lca} | {s_licm} | {s_fus} | {s_fc} | {s_fp}")
}

#[cfg(test)]
#[path = "tests_pixel_pbr_v2.rs"]
mod tests_pixel_pbr_v2;
#[cfg(test)]
#[path = "pixel_pbr_v2_tests.rs"]
mod pixel_pbr_v2_tests;
