//! `VICTORY_BVH_SKIN_SLIM=1` (default off; keyed in both shader caches): general,
//! strictly sound post-emit optimization pass targeting the top BVH skinning compute
//! shaders (`b5cb7235` `CSComputeSkinningRigidVelocity` 2.852 ms/f, `66061e8b`
//! `CSComputeSkinningDefaultVelocity` 2.737 ms/f, `90ca9ea3`
//! `CSComputeSkinningPedBlendShapesSecMotionVelocity` 2.235 ms/f, `41fa1c8d`
//! `CSGenerateHairIB` 1.324 ms/f — 9.15 ms/frame total on RTX 4090).
//!
//! All sub-passes are strictly sound across wave32 and wave64, respect `NoContraction`,
//! and are gated so peak live dwords never exceed the input module's peak:
//! - [`cascade`] (`bvh_skin_slim_cascade.rs`): collapses 16-stage bit-propagation diamond
//!   cascades (48 basic blocks -> 1 `OpBitwiseAnd` + 1 `OpIEqual`/`OpINotEqual`) and
//!   duplicate loop-exit induction cap checks.
//! - [`wf`] (`bvh_skin_slim_wf.rs`): hoists duplicate `OpGroupNonUniformBroadcastFirst`
//!   descriptor-resolve waterfall loops sharing the exact same index/heap signature
//!   (15–61 duplicate resolves -> 1 hoisted resolve each) and unwraps pure-read waterfall
//!   loops when fuel safety is provable.
//! - [`typed`] (`bvh_skin_slim_typed.rs`): gates `typed_st`'s sequential `typed_enc`
//!   calls (`k = 1, 2, 3`) on `(fmt & 3) >= k`, skipping 75% of format conversion for
//!   1-component buffers (`CSGenerateHairIB`) and 25–50% for 2/3-component stores.
//! - [`bounds`] (`bvh_skin_slim_bounds.rs`): pushes `SMax(Select(c, x, 0) - k, 0)` to
//!   `Select(c, SMax(x - k, 0), 0)`, eliminates redundant `SMax(x, 0)` via sound
//!   `[0, 0x7FFF_FFFF]` dataflow, CSEs dominating `SMax(x - k, 0)`, and folds exact
//!   `Select`/`Bitcast`/`Logical` identities.
//! - [`fn_local`] (`bvh_skin_slim_fn.rs`): same-block `Function` scalar load forwarding,
//!   overwritten dead-store elimination, and write-only `Function` variable cleanup.

#[path = "bvh_skin_slim_bounds.rs"]
mod bounds;
#[path = "bvh_skin_slim_cascade.rs"]
mod cascade;
#[path = "bvh_skin_slim_dom.rs"]
mod dom;
#[path = "bvh_skin_slim_fn.rs"]
mod fn_local;
#[path = "bvh_skin_slim_ir.rs"]
mod ir;
#[path = "bvh_skin_slim_typed.rs"]
mod typed;
#[path = "bvh_skin_slim_wf.rs"]
mod wf;

#[allow(unused_imports)]
pub(crate) use self::bounds::BoundsStats;
#[allow(unused_imports)]
pub(crate) use self::cascade::CascadeStats;
#[allow(unused_imports)]
pub(crate) use self::fn_local::FnLocalStats;
#[allow(unused_imports)]
pub(crate) use self::typed::TypedStats;
#[allow(unused_imports)]
pub(crate) use self::wf::WfStats;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) cascade: CascadeStats,
    pub(crate) wf: WfStats,
    pub(crate) typed: TypedStats,
    pub(crate) bounds: BoundsStats,
    pub(crate) fn_local: FnLocalStats,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.cascade.any()
            || self.wf.any()
            || self.typed.any()
            || self.bounds.any()
            || self.fn_local.any()
    }
}

/// Whether `VICTORY_BVH_SKIN_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_BVH_SKIN_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_BVH_SKIN_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "bvh_skin_slim applied");
        *spirv = out;
    }
}

/// Runs the full `bvh_skin_slim` pass pipeline on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    // Run cascade once before trying waterfall configs so fallback retries do not
    // redundantly re-run cascade/typed over the entire module.
    let mut base = bytes.to_vec();
    let mut base_st = Stats::default();
    if let Some((next, st)) = cascade::run(&base) {
        base_st.cascade.add(st);
        base = next;
    }
    let configs = [
        // 1. Full: ro-heap wf hoist + pure loop unwrap + cascade + typed + bounds + fn_local.
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0 },
        // 2. Strict no-PSB-store wf hoist + unwrap.
        wf::WfConfig { strict_no_store: true, unwrap_loops: true, max_groups: 0 },
        // 3. Ro-heap wf hoist WITHOUT unwrapping loops.
        wf::WfConfig { strict_no_store: false, unwrap_loops: false, max_groups: 0 },
        // 4. Limit wf hoist to top 2 groups (keeps peak flat on giant shaders).
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 2 },
        // 5. Limit wf hoist to top 1 group.
        wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 1 },
    ];
    // Run each wf config once and skip duplicates (e.g. when wf made no change or matched
    // an earlier config's output).
    let mut prepared: Vec<(Vec<u8>, Stats)> = Vec::new();
    let mut saw_noop_wf = false;
    for cfg in configs {
        let mut cur = base.clone();
        let mut st = base_st;
        let wf_changed = if let Some((next, ws)) = wf::run(&cur, cfg) {
            st.wf.add(ws);
            cur = next;
            true
        } else {
            false
        };
        if !wf_changed {
            if saw_noop_wf {
                continue;
            }
            saw_noop_wf = true;
        } else if prepared.iter().any(|(prev, _)| *prev == cur) {
            continue;
        }
        if let Some((next, ts)) = typed::run(&cur) {
            st.typed.add(ts);
            cur = next;
        }
        prepared.push((cur, st));
    }
    if !saw_noop_wf {
        let mut cur = base;
        let mut st = base_st;
        if let Some((next, ts)) = typed::run(&cur) {
            st.typed.add(ts);
            cur = next;
        }
        prepared.push((cur, st));
    }
    for use_bounds in [true, false] {
        for (cur, st) in &prepared {
            if let Some(res) = finish_mode(bytes, cur, *st, initial_peak, use_bounds) {
                return Some(res);
            }
        }
    }
    None
}

fn finish_mode(
    orig_bytes: &[u8],
    start: &[u8],
    mut total: Stats,
    initial_peak: u32,
    use_bounds: bool,
) -> Option<(Vec<u8>, Stats)> {
    let mut cur = start.to_vec();
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = fn_local::run(&cur) {
            total.fn_local.add(st);
            cur = next;
            changed = true;
        }
        if use_bounds
            && let Some((next, st)) = bounds::run(&cur)
        {
            total.bounds.add(st);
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
    if !total.any() && cur.len() >= orig_bytes.len() {
        return None;
    }
    let after_peak = super::rt_shadow_slim::max_peak_dwords(&cur)?;
    if after_peak > initial_peak {
        tracing::debug!(
            initial_peak,
            after_peak,
            use_bounds,
            "bvh_skin_slim reverted: peak live dwords grew"
        );
        return None;
    }
    (cur != orig_bytes).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_bvh_skin_slim.rs"]
mod tests;
