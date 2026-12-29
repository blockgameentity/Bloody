//! `VICTORY_TAIL_SLIM=1` (default OFF; `Stage::Compute | Stage::Pixel | Stage::Mesh`):
//! strictly sound, O(N), `NoContraction`-safe, register-pressure-gated
//! (`after_peak <= initial_peak`) post-emit optimization pass targeting the
//! 47% `perf tail` (ranks 41+, 18.4 ms/frame across 1,804 pipelines in
//! `r200-w9-shaders-19-safe`: 72.3% compute, 14.6% mesh+pixel, 12.6% vertex+pixel).
//!
//! Sub-passes (iterated to fixed point, up to 3 rounds):
//! 1. [`mem`] (`tail_slim_mem.rs`): cross-block `Function`-var dominator
//!    store-to-load forwarding + backward bitset liveness DSE + dead variable
//!    removal, immutable `UniformConstant`/`NonWritable StorageBuffer` load CSE,
//!    clobber-safe `PhysicalStorageBuffer` load CSE, and guarded-PSB diamond CSE.
//! 2. [`fuse`] (`tail_slim_fuse.rs`): safe structured same-condition 2-way
//!    selection fusion (preserving quad-uniformity for derivative/implicit-LOD
//!    ops on `Stage::Pixel`).
//! 3. [`gvn`] (`tail_slim_gvn.rs`): O(N) scoped dominator-tree GVN (with
//!    same-block fallback if full GVN raises peak live dwords) and both-arms
//!    immutable descriptor/address hoisting.
//! 4. [`alg`] (`tail_slim_alg.rs`): exact type-safe, `NoContraction`-safe
//!    algebraic & peephole folds (`Bitcast`/`UConvert`/`SConvert`,
//!    `CompositeExtract(CompositeConstruct)`, `Select` chains/identities,
//!    `BitwiseAnd`/`BitwiseOr`/`IAdd` identities & constant reassociation,
//!    `IEqual`/`INotEqual` of bool `Select`, `FNegate`/`FAbs` exact identities).
//! 5. [`cfg`] (`tail_slim_cfg.rs`): constant-condition/same-target branch
//!    folding, trivial `OpPhi` elimination, structured-CFG-safe empty
//!    trampoline bypass, and unreachable block pruning.
//! 6. [`ir::pure_dce`]: iterative pure DCE with dangling `OpName`/`OpDecorate`
//!    stripping on [`ir::ModIr::finish`].
//!
//! Global gate: every accepted candidate must satisfy `after_peak <= initial_peak`.

#[path = "tail_slim_alg.rs"]
mod alg;
#[path = "tail_slim_cfg.rs"]
mod cfg;
#[path = "tail_slim_fuse.rs"]
mod fuse;
#[path = "tail_slim_gvn.rs"]
mod gvn;
#[path = "tail_slim_ir.rs"]
mod ir;
#[path = "tail_slim_mem.rs"]
mod mem;

use crate::module::Stage;

const MAX_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) fn_loads_fwd: usize,
    pub(crate) fn_stores_dead: usize,
    pub(crate) fn_vars_dropped: usize,
    pub(crate) imm_loads_cse: usize,
    pub(crate) psb_loads_cse: usize,
    pub(crate) guarded_psb_cse: usize,
    pub(crate) branches_fused: usize,
    pub(crate) gvn_deduped: usize,
    pub(crate) both_hoisted: usize,
    pub(crate) alg_folded: usize,
    pub(crate) branches_folded: usize,
    pub(crate) phis_folded: usize,
    pub(crate) trampolines_bypassed: usize,
    pub(crate) blocks_pruned: usize,
    pub(crate) dce_removed: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    #[allow(dead_code)]
    pub(crate) fn any(self) -> bool {
        self.fn_loads_fwd
            + self.fn_stores_dead
            + self.fn_vars_dropped
            + self.imm_loads_cse
            + self.psb_loads_cse
            + self.guarded_psb_cse
            + self.branches_fused
            + self.gvn_deduped
            + self.both_hoisted
            + self.alg_folded
            + self.branches_folded
            + self.phis_folded
            + self.trampolines_bypassed
            + self.blocks_pruned
            + self.dce_removed
            > 0
    }
}

/// Whether `VICTORY_TAIL_SLIM` is enabled (default OFF; `1|on|true` enables).
#[allow(dead_code)]
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TAIL_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute | Stage::Pixel | Stage::Mesh`
/// when `VICTORY_TAIL_SLIM=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if matches!(stage, Stage::Compute | Stage::Pixel | Stage::Mesh)
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "tail_slim applied");
        *spirv = out;
    }
}

/// Runs `tail_slim` on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed the input module's peak (`after_peak <= initial_peak`).
#[allow(dead_code)]
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut stats = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let accept = |cur: &mut Vec<u8>, cand: Vec<u8>| -> Option<u32> {
        let pk = super::rt_shadow_slim::max_peak_dwords(&cand)?;
        if pk <= initial_peak && cand != *cur {
            *cur = cand;
            Some(pk)
        } else {
            None
        }
    };

    for _round in 0..MAX_ROUNDS {
        let mut round_changed = false;

        // 1. Memory forwarding, DSE, immutable/PSB load CSE, guarded PSB CSE.
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let ms = mem::run(&mut m);
            if ms.any() {
                let dce = ir::pure_dce(&mut m);
                if let Some(pk) = accept(&mut cur, m.finish()) {
                    stats.fn_loads_fwd += ms.fn_loads_fwd;
                    stats.fn_stores_dead += ms.fn_stores_dead;
                    stats.fn_vars_dropped += ms.fn_vars_dropped;
                    stats.imm_loads_cse += ms.imm_loads_cse;
                    stats.psb_loads_cse += ms.psb_loads_cse;
                    stats.guarded_psb_cse += ms.guarded_psb_cse;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 2. Safe structured same-condition selection fusion.
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let fs = fuse::run(&mut m, false);
            if fs.fused > 0 {
                let dce = ir::pure_dce(&mut m);
                if let Some(pk) = accept(&mut cur, m.finish()) {
                    stats.branches_fused += fs.fused;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 3. Scoped dominator-tree GVN + both-arms hoisting (with local fallback).
        let mut gvn_ok = false;
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let gs = gvn::run(&mut m, false);
            if gs.any() {
                let dce = ir::pure_dce(&mut m);
                if let Some(pk) = accept(&mut cur, m.finish()) {
                    stats.gvn_deduped += gs.exprs_deduped;
                    stats.both_hoisted += gs.both_hoisted;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                    gvn_ok = true;
                }
            }
        }
        if !gvn_ok
            && let Some(mut m) = ir::ModIr::parse(&cur)
        {
            let gs = gvn::run(&mut m, true);
            if gs.any() {
                let dce = ir::pure_dce(&mut m);
                if let Some(pk) = accept(&mut cur, m.finish()) {
                    stats.gvn_deduped += gs.exprs_deduped;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 4. Exact type-safe, NoContraction-safe algebraic & peephole folds.
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let as_ = alg::run(&mut m);
            if as_.folded > 0 {
                let dce = ir::pure_dce(&mut m);
                if let Some(pk) = accept(&mut cur, m.finish()) {
                    stats.alg_folded += as_.folded;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 5. Structured-CFG simplification (trampolines, const branches, phis, DCE).
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let cs = cfg::run(&mut m);
            let dce = ir::pure_dce(&mut m);
            if (cs.any() || dce > 0)
                && let Some(pk) = accept(&mut cur, m.finish())
            {
                stats.branches_folded += cs.branches_folded;
                stats.phis_folded += cs.phis_folded;
                stats.trampolines_bypassed += cs.trampolines_bypassed;
                stats.blocks_pruned += cs.blocks_pruned;
                stats.dce_removed += dce;
                stats.after_peak = pk;
                round_changed = true;
            }
        }

        if !round_changed {
            break;
        }
    }

    (cur != bytes && stats.after_peak <= stats.initial_peak).then_some((cur, stats))
}

#[cfg(test)]
#[path = "tests_tail_slim.rs"]
mod tests;
