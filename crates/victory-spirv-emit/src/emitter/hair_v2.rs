//! `VICTORY_HAIR_V2=1` (default off; `Stage::Compute`): Wave 9 Round 2
//! strictly sound, O(N), `NoContraction`-safe, pressure-gated optimization pass
//! targeting the remaining `smh_sim` hair physics + `CSGenerateHairIB` cluster:
//! - `4105abc0ddf4ac32` (`smh_sim_3:CS_SolvePerVertConstraint`, 1.39 ms/f)
//! - `41fa1c8d25e86a88` (`bvh_skinning_smh:CSGenerateHairIB`, 1.05 ms/f)
//! - `5e360aedac008997` (`smh_sim_1:CS_SolvePerVertConstraint`, 0.65 ms/f)
//! - `4411bf2b1c8762c9` (`smh_sim_3:CS_WavePerSplineConstraint_32`, 0.63 ms/f)
//! - `aae719f5892b1ff9` (`smh_sim_0:CS_CachePrevPosition`, 0.56 ms/f)
//! - `e57b21ee85a97106` (`smh_sim_1:CS_WavePerSplineConstraint_32`, 0.45 ms/f)
//! - `d62ea878bc786e1c` (`smh_sim_2:CS_WavePerSplineConstraint_32`, 0.27 ms/f)
//!
//! Sub-passes:
//! - [`fn_ssa`] (`hair_v2_fn.rs`): full dominance-frontier `mem2reg` SSA promotion
//!   for scalar `Function` variables (plus single-function scalar `Private` vars
//!   with `OpEntryPoint` cleanup) and trivial `OpPhi` pruning.
//! - [`lut`] (`hair_v2_lut.rs`): read-only `Private` constant lookup-table lowering
//!   to compact branchless `OpIEqual`/`OpSelect` chains (eliminates Local Memory
//!   `LDL` on NVIDIA for sparse/RLE arrays like `41fa1c8d`'s 4 KiB `%670`).
//! - [`bool_opt`] (`hair_v2_bool.rs`): `FUnord* -> !FOrd*` canonicalization,
//!   `Or`/`And`-over-`Select` distributive factoring, boolean absorption/identities,
//!   and dominator-tree edge-fact propagation.
//! - [`gvn`] (`hair_v2_gvn.rs`): dominator-tree pure GVN (with `NoContraction`
//!   transfer!) and loop-depth-safe pure-op / read-only-load code sinking to the
//!   LCA of uses.
//! - [`math`] (`hair_v2_math.rs`): strictly bit-exact `Bitcast` roundtrips,
//!   `FOrdEqual(x, 0)` cleanups, post-`mem2reg` `FLT_MIN` lowering on `no_subnorm`
//!   values, finite-proven `Select(a == 0, 0, Fma(a, b, 0))` elimination, integer
//!   identities, and optional loop strength reduction (`base + iv * stride`).
//!
//! `ModuleIr::rebuild` always prunes dangling `OpDecorate NoContraction` / `OpName`
//! entries and preserves structured `OpSelectionMerge`/`OpLoopMerge` exits.

use crate::module::Stage;

#[path = "hair_v2_bool.rs"]
mod bool_opt;
#[path = "hair_v2_bool_dom.rs"]
mod bool_dom;
#[path = "hair_v2_cfg.rs"]
mod cfg;
#[path = "hair_v2_desc.rs"]
mod desc;
#[path = "hair_v2_fn.rs"]
mod fn_ssa;
#[path = "hair_v2_gvn.rs"]
mod gvn;
#[path = "hair_v2_hoist.rs"]
mod hoist;
#[path = "hair_v2_inline.rs"]
mod inline_spec;
#[path = "hair_v2_ir.rs"]
mod ir;
#[path = "hair_v2_licm.rs"]
mod licm;
#[path = "hair_v2_lsr.rs"]
mod lsr;
#[path = "hair_v2_lut.rs"]
mod lut;
#[path = "hair_v2_math.rs"]
mod math;
#[path = "hair_v2_math_extra.rs"]
mod math_extra;
#[path = "hair_v2_tail_merge.rs"]
mod tail_merge;

const MAX_ROUNDS: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) fn_ssa: fn_ssa::FnStats,
    pub(crate) lut: lut::LutStats,
    pub(crate) bool_opt: bool_opt::BoolStats,
    pub(crate) gvn: gvn::GvnStats,
    pub(crate) math: math::MathStats,
    pub(crate) math_extra: math_extra::ExtraMathStats,
    pub(crate) desc: desc::DescStats,
    pub(crate) tail_merge: usize,
    pub(crate) hoist: usize,
    pub(crate) licm: usize,
    pub(crate) spec: usize,
    pub(crate) const_folds: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.fn_ssa.any()
            || self.lut.any()
            || self.bool_opt.any()
            || self.gvn.any()
            || self.math.any()
            || self.math_extra.any()
            || self.desc.any()
            || self.tail_merge > 0
            || self.hoist > 0
            || self.licm > 0
            || self.spec > 0
            || self.const_folds > 0
    }
}

/// Whether `VICTORY_HAIR_V2` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_HAIR_V2").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_HAIR_V2=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "hair_v2 applied");
        *spirv = out;
    }
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    mem2reg_mode: u8, // 0 = local fwd+dse only, 1 = 0-phi only, 2 = <=4 phis/var, 3 = all
    use_factor: bool,
    funord_mode: u8, // 0 = off, 1 = same-block, 2 = cross-block
    cross_gvn: bool,
    sink_mode: u8, // 0 = off, 1 = loads+expensive, 2 = all pure + loads
    use_lsr: bool,
    use_licm: bool,
}

/// Runs the full `hair_v2` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak (`after_peak <= initial_peak`).
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let mut best: Option<(Vec<u8>, Stats)> = None;
    for mode in mode_list() {
        if let Some(res) = run_mode(bytes, initial_peak, mode) {
            best = Some(res);
            break;
        }
    }
    let (mut cur, mut total) = best.unwrap_or_else(|| (bytes.to_vec(), Stats::default()));
    // Try independent pressure-gated passes on top of the best result (or baseline)
    // so a peak bump in mem2reg or full LICM cannot drop safe LICM/LSR/math/bool wins.
    let accept = |cur: &mut Vec<u8>, cand: Vec<u8>| -> bool {
        if cand == *cur {
            return false;
        }
        if let Some(pk) = super::rt_shadow_slim::max_peak_dwords(&cand)
            && pk <= initial_peak
        {
            *cur = cand;
            true
        } else {
            false
        }
    };
    // Run each independent pressure-gated cleanup separately (with pure_dce BEFORE
    // checking peak live dwords) so one pass's peak bump cannot discard other wins.
    let accept_clean = |cur: &mut Vec<u8>, cand: Vec<u8>| -> bool {
        let cand = super::guard_coalesce::pure_dce(&cand).unwrap_or(cand);
        if cand == *cur {
            return false;
        }
        if let Some(pk) = super::rt_shadow_slim::max_peak_dwords(&cand)
            && pk <= initial_peak
        {
            *cur = cand;
            true
        } else {
            false
        }
    };
    // Structured nested-branch isomorphic tail merge (run BEFORE math_extra so
    // `Fma(-0.0, finite, x)` leaves both inner blocks opcode-identical).
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let tm = tail_merge::run(&mut m);
        if tm > 0 && accept_clean(&mut cur, m.rebuild()) {
            total.tail_merge += tm;
            // After tail merge, try promoting scalar Function vars (now fewer phis!).
            if let Some(mut m2) = ir::ModuleIr::parse(&cur) {
                let fs = fn_ssa::run(&mut m2, None);
                if fs.any() && accept_clean(&mut cur, m2.rebuild()) {
                    total.fn_ssa.add(fs);
                }
            }
        }
    }
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let es = math_extra::run(&mut m);
        if es.any() && accept_clean(&mut cur, m.rebuild()) {
            total.math_extra.add(es);
        }
    }
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let ds = desc::run(&mut m);
        let gs = gvn::run(&mut m, true, 0);
        if (ds.any() || gs.any()) && accept_clean(&mut cur, m.rebuild()) {
            total.desc.add(ds);
            total.gvn.add(gs);
        }
    }
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let bs = bool_opt::run(&mut m, true, 2);
        if bs.any() && accept_clean(&mut cur, m.rebuild()) {
            total.bool_opt.add(bs);
        }
    }
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let ms = math::run(&mut m, false);
        if ms.any() && accept_clean(&mut cur, m.rebuild()) {
            total.math.add(ms);
        }
    }
    if let Some(folded) = super::dead_branches::fold(&cur)
        && accept_clean(&mut cur, folded)
    {
        total.const_folds += 1;
    }
    // Sibling-branch pure common-code hoisting (pressure-gated).
    let mut hoist_done = false;
    for lim in [usize::MAX, 64, 32, 16, 8] {
        if hoist_done {
            break;
        }
        if let Some(mut m) = ir::ModuleIr::parse(&cur) {
            let moved = hoist::run(&mut m, lim);
            if moved > 0 && accept_clean(&mut cur, m.rebuild()) {
                total.hoist += moved;
                hoist_done = true;
            }
        }
    }
    // Re-run pure math/desc/bool/GVN after hoisting to catch newly exposed CSE & folds.
    if hoist_done
        && let Some(mut m) = ir::ModuleIr::parse(&cur)
    {
        let es = math_extra::run(&mut m);
        let ds = desc::run(&mut m);
        let bs = bool_opt::run(&mut m, true, 2);
        let ms = math::run(&mut m, false);
        let gs = gvn::run(&mut m, true, 0);
        if (es.any() || ds.any() || bs.any() || ms.any() || gs.any())
            && accept_clean(&mut cur, m.rebuild())
        {
            total.math_extra.add(es);
            total.desc.add(ds);
            total.bool_opt.add(bs);
            total.math.add(ms);
            total.gvn.add(gs);
        }
    }
    // LICM: try full first, then progressively smaller budgets.
    let mut licm_done = false;
    for lim in [usize::MAX, 32, 16, 8, 4, 2] {
        if licm_done {
            break;
        }
        if let Some(mut m) = ir::ModuleIr::parse(&cur) {
            let const_ids: victory_spirv::det::HashSet<u32> =
                m.type_of_const.keys().copied().collect();
            let glsl_ext = m.glsl_ext;
            let mut moved = 0usize;
            for f in &mut m.funcs {
                moved += licm::run_with_limit(f, glsl_ext, &const_ids, lim);
            }
            if moved > 0 && accept_clean(&mut cur, m.rebuild()) {
                total.licm += moved;
                licm_done = true;
            }
        }
    }
    // LSR standalone.
    if let Some(mut m) = ir::ModuleIr::parse(&cur) {
        let ms = math::run(&mut m, true);
        if ms.any() && accept(&mut cur, m.rebuild()) {
            total.math.add(ms);
        }
    }
    // GVN standalone (without forcing sink_mode=2).
    for (cross, sink) in [(true, 0), (false, 0), (true, 1)] {
        if let Some(mut m) = ir::ModuleIr::parse(&cur) {
            let gs = gvn::run(&mut m, cross, sink);
            if gs.any() && accept(&mut cur, m.rebuild()) {
                total.gvn.add(gs);
                break;
            }
        }
    }
    let after_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    (cur != bytes && after_peak <= initial_peak && total.any()).then_some((cur, total))
}

fn mode_list() -> [Mode; 16] {
    [
        Mode { mem2reg_mode: 3, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: true },
        Mode { mem2reg_mode: 3, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 2, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 1, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: true },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 2, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 3, use_factor: true, funord_mode: 1, cross_gvn: true, sink_mode: 1, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 2, use_factor: true, funord_mode: 1, cross_gvn: true, sink_mode: 1, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 1, use_factor: true, funord_mode: 1, cross_gvn: true, sink_mode: 1, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 2, cross_gvn: true, sink_mode: 1, use_lsr: true, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 1, cross_gvn: true, sink_mode: 1, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 0, cross_gvn: true, sink_mode: 1, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 3, use_factor: false, funord_mode: 0, cross_gvn: false, sink_mode: 0, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: true, funord_mode: 0, cross_gvn: false, sink_mode: 0, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: false, funord_mode: 1, cross_gvn: true, sink_mode: 1, use_lsr: false, use_licm: false },
        Mode { mem2reg_mode: 0, use_factor: false, funord_mode: 0, cross_gvn: false, sink_mode: 0, use_lsr: false, use_licm: false },
    ]
}

fn run_mode(bytes: &[u8], initial_peak: u32, mode: Mode) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut total = Stats::default();
    for round in 0..MAX_ROUNDS {
        let mut m = ir::ModuleIr::parse(&cur)?;
        let mut round_changed = false;

        if round == 0 {
            let ls = lut::run(&mut m);
            if ls.any() {
                total.lut.add(ls);
                round_changed = true;
            }
            let sp = inline_spec::specialize_single_caller(&mut m);
            if sp > 0 {
                total.spec += sp;
                round_changed = true;
            }
        }
        if round == 0 {
            let fs = match mode.mem2reg_mode {
                3 => fn_ssa::run(&mut m, None),
                2 => fn_ssa::run(&mut m, Some(4)),
                1 => fn_ssa::run(&mut m, Some(0)),
                _ => fn_ssa::run_local_only(&mut m),
            };
            if fs.any() {
                total.fn_ssa.add(fs);
                round_changed = true;
            }
        }
        let es = math_extra::run(&mut m);
        if es.any() {
            total.math_extra.add(es);
            round_changed = true;
        }
        let ds = desc::run(&mut m);
        if ds.any() {
            total.desc.add(ds);
            round_changed = true;
        }
        let bs = bool_opt::run(&mut m, mode.use_factor, mode.funord_mode);
        if bs.any() {
            total.bool_opt.add(bs);
            round_changed = true;
        }
        let ms = math::run(&mut m, round == 0 && mode.use_lsr);
        if ms.any() {
            total.math.add(ms);
            round_changed = true;
        }
        if mode.use_licm {
            let const_ids: victory_spirv::det::HashSet<u32> =
                m.type_of_const.keys().copied().collect();
            let glsl_ext = m.glsl_ext;
            let mut moved = 0usize;
            for f in &mut m.funcs {
                moved += licm::run(f, glsl_ext, &const_ids);
            }
            if moved > 0 {
                total.licm += moved;
                round_changed = true;
            }
        }
        let gs = gvn::run(&mut m, mode.cross_gvn, mode.sink_mode);
        if gs.any() {
            total.gvn.add(gs);
            round_changed = true;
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
    if !total.any() {
        return None;
    }
    let after_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(
            initial_peak,
            after_peak,
            ?mode,
            "hair_v2 reverted: peak live dwords grew"
        );
        return None;
    }
    (cur != bytes).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_hair_v2.rs"]
mod tests;
#[cfg(test)]
#[path = "hair_v2_extra_tests.rs"]
mod extra_tests;
