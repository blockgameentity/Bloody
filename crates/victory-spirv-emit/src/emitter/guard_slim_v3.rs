//! `VICTORY_GUARD_SLIM_V3=1` (default off; accepts `1|on|true`; keyed in both shader caches):
//! strictly sound, O(N), pressure-gated pointer-guard slimming pass targeting redundant checks
//! and table loads surviving `guard_coalesce`, `guard_row_share`, `guard_range_coalesce`, and
//! `ptr_guard_hoist`.
//!
//! Combines three bit-exact sub-passes (iterated up to `MAX_ROUNDS`, gated by
//! `after_peak <= initial_peak` using [`super::guard_coalesce_v2::module_peak_live`]):
//! 1. **Alias-safe dominating guard-helper call & immutable load dedup**
//!    ([`super::guard_coalesce_v2_calls`]): eliminates duplicate `resolve_table_*`,
//!    `ptr_check_*`, `NonWritable` `StorageBuffer`, and immutable `PhysicalStorageBuffer` loads.
//! 2. **GFP non-negativity, `SMax`, and `Select`-compare folding**
//!    ([`super::guard_slim_v3_nonneg`]): greatest-fixpoint `[0, i32::MAX]` tracking across
//!    `OpPhi`/`OpCompositeExtract`/`OpCompositeConstruct` eliminates redundant `SMax(nonneg, 0)`
//!    and `SMax(SMax(x, 0) - c, 0)` chains, decomposes `UGE(Select(cond, reach, 0), k > 0)` into
//!    `cond && (reach >= k)` with dominating `(reach, k)` CSE, and collapses nested `OpSelect`s
//!    when a dominating `and`/`or` already exists.
//! 3. **Dominator-tree guard-check reuse, envelope folding & `OpSelect` collapse**
//!    ([`super::guard_slim_v3_dom`]): O(N) scoped DFS reuses dominating identical comparisons
//!    and `OpLogicalAnd`/`OpLogicalOr` ops, folds constant-offset and `SMax(UMin(a, b) - W, 0)`
//!    bound implications, collapses proven-in-bounds/out-of-bounds `OpSelect`s, and folds
//!    constant branches via [`super::const_branches::fold`].
//!
//! Pure SPIR-V 1.4: portable across RTX 4090, Pascal, and Steam Deck.

use super::guard_coalesce_v2::module_peak_live;
use super::guard_coalesce_v2_calls::{CallLoadStats, run as run_calls};
use super::guard_slim_v3_dom::{DomStats, run as run_dom};
use super::guard_slim_v3_nonneg::{NonnegStats, run_sel_cmp_split, run_smax_and_nested};

const MAX_ROUNDS: usize = 4;

/// Statistics returned by [`run_with_stats`] for testing and static measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) calls: CallLoadStats,
    pub(super) nonneg: NonnegStats,
    pub(super) dom: DomStats,
    pub(super) rounds: usize,
    pub(super) rejected_pressure: bool,
}

impl Stats {
    pub(super) fn total(self) -> usize {
        self.calls.total() + self.nonneg.total() + self.dom.total()
    }
}

/// Whether `VICTORY_GUARD_SLIM_V3` is enabled (default OFF; accepts `1|on|true`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_GUARD_SLIM_V3").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_GUARD_SLIM_V3=1|on|true`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the pass on raw SPIR-V bytes; returns `None` if nothing changed or pressure grew.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Runs the pass and returns `(new_bytes, stats)` when anything changed within pressure budget.
pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = module_peak_live(bytes)?;
    let mut cur = bytes.to_vec();
    let mut stats = Stats::default();

    for _ in 0..MAX_ROUNDS {
        let mut round_changed = false;

        // Sub-pass A: alias-safe dominating guard-helper call & immutable load dedup.
        if let Some((out, cs)) = run_calls(&cur) {
            let next = super::guard_coalesce::pure_dce(&out).unwrap_or(out);
            if module_peak_live(&next).is_some_and(|p| p <= initial_peak) {
                cur = next;
                stats.calls.calls_deduped += cs.calls_deduped;
                stats.calls.psb_loads_deduped += cs.psb_loads_deduped;
                stats.calls.sb_loads_deduped += cs.sb_loads_deduped;
                round_changed = true;
            } else {
                stats.rejected_pressure = true;
            }
        }

        // Sub-pass B: GFP non-negativity `SMax` folding & nested `OpSelect` collapse.
        if let Some((out, ns)) = run_smax_and_nested(&cur) {
            let next = super::guard_coalesce::pure_dce(&out).unwrap_or(out);
            if module_peak_live(&next).is_some_and(|p| p <= initial_peak) {
                cur = next;
                stats.nonneg.smax_nonneg_folded += ns.smax_nonneg_folded;
                stats.nonneg.smax_chain_folded += ns.smax_chain_folded;
                stats.nonneg.nested_sel_folded += ns.nested_sel_folded;
                round_changed = true;
            } else {
                stats.rejected_pressure = true;
            }
        }

        // Sub-pass C: O(N) dominator-tree guard-check reuse, envelope folding & select collapse.
        if let Some((out, ds)) = run_dom(&cur) {
            let folded = super::const_branches::fold(&out).unwrap_or(out);
            let next = super::guard_coalesce::pure_dce(&folded).unwrap_or(folded);
            if module_peak_live(&next).is_some_and(|p| p <= initial_peak) {
                cur = next;
                stats.dom.checks_deduped += ds.checks_deduped;
                stats.dom.bounds_folded += ds.bounds_folded;
                stats.dom.envelope_folded += ds.envelope_folded;
                stats.dom.selects_collapsed += ds.selects_collapsed;
                round_changed = true;
            } else {
                stats.rejected_pressure = true;
            }
        }

        // Sub-pass D: `UGE(Select(cond, reach, 0), k > 0)` split & dominating CSE (gated separately
        // so a pressure bump here never rolls back sub-passes A/B/C).
        if let Some((out, ns)) = run_sel_cmp_split(&cur) {
            let next = super::guard_coalesce::pure_dce(&out).unwrap_or(out);
            if module_peak_live(&next).is_some_and(|p| p <= initial_peak) {
                cur = next;
                stats.nonneg.sel_cmp_split += ns.sel_cmp_split;
                stats.nonneg.sel_cmp_cse += ns.sel_cmp_cse;
                round_changed = true;
            } else {
                stats.rejected_pressure = true;
            }
        }

        if !round_changed {
            break;
        }
        stats.rounds += 1;
    }

    if stats.total() == 0 {
        return None;
    }
    Some((cur, stats))
}

#[cfg(test)]
#[path = "tests_guard_slim_v3.rs"]
mod tests;
