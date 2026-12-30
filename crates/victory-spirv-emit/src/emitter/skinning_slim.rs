//! `VICTORY_SKINNING_SLIM=1` (default off; keyed in both shader caches, `Stage::Compute`):
//! targeted, strictly sound post-emit optimization pass for the `bvh_skinning*` compute
//! cluster (`fbbc5d5f` `CSComputeSkinningPedVelocity` 2.9 ms/f, `41fa1c8d`
//! `CSGenerateHairIB` 1.94 ms/f, `90ca9ea3`, `4a386dc3`, `4ef91da7`, `66061e8b`,
//! `b5cb7235`, `82bcf49e`, `b2628659`, `f4f8526f`, `d7cdf650`, `a21aa72f`).
//!
//! All sub-passes are strictly sound across wave32 and wave64, respect `NoContraction`
//! and `SignedZeroInfNanPreserve 32`, run in O(N) time using deterministic hash maps,
//! and are gated so peak live dwords never exceed the input module's peak
//! (`after_peak <= initial_peak`):
//! - [`fn_opt`] (`skinning_slim_fn.rs`): scalar `Function` variable same-block
//!   forwarding, cross-block single-reaching-def forwarding (unlocking bitcast-roundtrip
//!   descriptor indices!), diamond `OpPhi` promotion, reverse-CFG bitset liveness
//!   dead-store elimination, and write-only variable removal.
//! - [`cascade`] (`skinning_slim_cascade.rs`): collapses 16-stage bit-propagation
//!   diamond cascades (48 basic blocks -> 1 `OpBitwiseAnd` + 1 `OpIEqual`/`OpINotEqual`)
//!   and redundant duplicate loop-exit fuel checks.
//! - [`typed`] (`skinning_slim_typed.rs`): fast-paths `typed_st` for 1-component
//!   `R8_UINT`/`R16_UINT` index/vertex buffers (skipping all 4 `typed_enc` calls, the
//!   2-iteration loop, `FindILsb`, and atomics), gates `k = 1, 2, 3` on `(fmt & 3) >= k`,
//!   and dispatches `typed_enc` by `num_fmt` + `width_code == 3` (`OpSwitch`).
//! - [`wf`] (`skinning_slim_wf.rs`): hoists duplicate `OpGroupNonUniformBroadcastFirst`
//!   descriptor-resolve waterfall loops (including `OpLoad %fn_var` + `OpBitcast` index
//!   forms and path-scoped store checks!) and unwraps pure-consumer waterfall loops
//!   handling both `OP_ULE` and `OP_UGT` fuel bounds.
//! - [`math`] (`skinning_slim_math.rs`): strictly bit-exact `NMax(NMax(x, x), y)`
//!   collapse, `Bitcast` roundtrip folding, `FNegate`/`FAbs` identities, `SMax`
//!   non-negativity & `Select` pushdown, `Select`/`Logical` identities, and
//!   pressure-gated dominator-tree pure GVN (deduplicating descriptor bounds checks).

use crate::module::Stage;

#[path = "skinning_slim_cascade.rs"]
mod cascade;
#[path = "skinning_slim_dom.rs"]
mod dom;
#[path = "skinning_slim_extra.rs"]
mod extra;
#[path = "skinning_slim_fn.rs"]
mod fn_opt;
#[path = "skinning_slim_ir.rs"]
mod ir;
#[path = "skinning_slim_math.rs"]
mod math;
#[path = "skinning_slim_typed.rs"]
mod typed;
#[path = "skinning_slim_wf.rs"]
mod wf;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) cascade: cascade::CascadeStats,
    pub(crate) typed: typed::TypedStats,
    pub(crate) wf: wf::WfStats,
    pub(crate) fn_opt: fn_opt::FnStats,
    pub(crate) math: math::MathStats,
    pub(crate) extra: extra::ExtraStats,
    pub(crate) gvn: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.cascade.any()
            || self.typed.any()
            || self.wf.any()
            || self.fn_opt.any()
            || self.math.any()
            || self.extra.any()
            || self.gvn > 0
    }
}

/// Whether `VICTORY_SKINNING_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SKINNING_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_SKINNING_SLIM=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "skinning_slim applied");
        *spirv = out;
    }
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    wf_cfg: Option<wf::WfConfig>,
    use_typed_switch: bool,
    use_gvn: bool,
    use_math_push: bool,
    use_smax_cse: bool,
}

/// Runs the full `skinning_slim` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak (`after_peak <= initial_peak`).
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    // 1. Pre-pass computed ONCE: cascade collapse + fn_opt + extra folds + exact math/bitcast
    //    roundtrip fold so bitcast-wrapped Function-var descriptor indices unify before waterfall hoisting.
    let mut pre = bytes.to_vec();
    let mut pre_stats = Stats::default();
    if let Some((next, st)) = cascade::run(&pre) {
        pre_stats.cascade.add(st);
        pre = next;
    }
    if let Some((next, st)) = fn_opt::run(&pre) {
        pre_stats.fn_opt.add(st);
        pre = next;
    }
    if let Some((next, st)) = extra::run(&pre) {
        pre_stats.extra.add(st);
        pre = next;
    }
    if let Some((next, st, gn)) = math::run(&pre, false, false, false) {
        pre_stats.math.add(st);
        pre_stats.gvn += gn;
        pre = next;
    }

    let full_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0, max_span: 0 };
    let span250_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0, max_span: 250 };
    let span120_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0, max_span: 120 };
    let span60_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0, max_span: 60 };
    let span30_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0, max_span: 30 };
    let top2_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 2, max_span: 0 };
    let top1_wf =
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 1, max_span: 0 };
    let modes = [
        Mode { wf_cfg: Some(full_wf), use_typed_switch: true, use_gvn: true, use_math_push: true, use_smax_cse: true },
        Mode { wf_cfg: Some(full_wf), use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: true },
        Mode { wf_cfg: Some(full_wf), use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: false },
        Mode { wf_cfg: Some(full_wf), use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: Some(span250_wf), use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: false },
        Mode { wf_cfg: Some(span120_wf), use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: false },
        Mode { wf_cfg: Some(span60_wf), use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: false },
        Mode { wf_cfg: Some(span30_wf), use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: Some(span120_wf), use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: Some(top2_wf), use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: Some(top1_wf), use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: None, use_typed_switch: true, use_gvn: true, use_math_push: true, use_smax_cse: true },
        Mode { wf_cfg: None, use_typed_switch: true, use_gvn: false, use_math_push: true, use_smax_cse: false },
        Mode { wf_cfg: None, use_typed_switch: true, use_gvn: false, use_math_push: false, use_smax_cse: false },
        Mode { wf_cfg: None, use_typed_switch: false, use_gvn: false, use_math_push: false, use_smax_cse: false },
    ];
    for mode in modes {
        if let Some(res) = run_mode(bytes, &pre, pre_stats, initial_peak, mode) {
            return Some(res);
        }
    }
    None
}

fn run_mode(
    orig: &[u8],
    pre: &[u8],
    mut total: Stats,
    initial_peak: u32,
    mode: Mode,
) -> Option<(Vec<u8>, Stats)> {
    let mut cur = pre.to_vec();
    // 2. Waterfall descriptor-resolve hoisting & loop unwrapping.
    if let Some(cfg) = mode.wf_cfg
        && let Some((next, st)) = wf::run(&cur, cfg)
    {
        total.wf.add(st);
        cur = next;
    }
    // 3. `typed_st` fast-path (R8/R16_UINT) + `k=1..3` gating + `typed_enc` format switch.
    if let Some((next, st)) = typed::run(&cur, mode.use_typed_switch) {
        total.typed.add(st);
        cur = next;
    }
    // 4. Iterative cleanup: fn_opt + math + optional dominated GVN + pure DCE.
    for round in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = fn_opt::run(&cur) {
            total.fn_opt.add(st);
            cur = next;
            changed = true;
        }
        let do_gvn = mode.use_gvn && round == 0;
        if let Some((next, st, gn)) =
            math::run(&cur, mode.use_math_push, mode.use_smax_cse, do_gvn)
        {
            total.math.add(st);
            total.gvn += gn;
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = extra::run(&cur) {
            total.extra.add(st);
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            cur = cleaned;
            changed = true;
        }
        if let Some((w, insts, meta)) = ir::ModMeta::parse(&cur) {
            let funcs = super::guard_spv::find_functions(&insts);
            let mut dce_n = 0usize;
            let mut fn_words = Vec::with_capacity(funcs.len());
            let mut ok = true;
            for &(fs, fe) in &funcs {
                let Some(mut fb) = ir::FnBlocks::split(&w, &insts[fs..=fe]) else {
                    ok = false;
                    break;
                };
                dce_n += ir::dead_cycle_dce(&mut fb);
                fn_words.push(fb.into_words());
            }
            if ok && dce_n > 0 {
                cur = meta.finish(fn_words);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if let Some((pruned, n)) = extra::prune_dangling_decorations(&cur) {
        total.extra.dangling_dec += n;
        cur = pruned;
    }
    if !total.any() && cur.len() >= orig.len() {
        return None;
    }
    let after_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(
            initial_peak,
            after_peak,
            ?mode,
            "skinning_slim reverted: peak live dwords grew"
        );
        return None;
    }
    (cur != orig).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_skinning_slim.rs"]
mod tests;
