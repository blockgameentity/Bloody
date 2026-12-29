//! `VICTORY_GUARD_COALESCE_V2=1` (default off; accepts `1|on|true`; keyed in both shader caches):
//! sound, pressure-gated pointer-guard coalescing pass for tail GPU shaders.
//!
//! Combines three bit-exact sub-passes (iterated up to `MAX_ROUNDS` so deduplicating a descriptor
//! load or `resolve_table_bounds_root` call cascades into downstream flat-guard lookups):
//! 1. **Alias-safe dominating call & immutable load reuse** ([`super::guard_coalesce_v2_calls`]):
//!    reuses dominating `resolve_table_bounds_root`, `resolve_table_view_root`,
//!    `ptr_check_root_reach`, `ptr_check_reach`, `NonWritable` `StorageBuffer` root loads, and
//!    `PhysicalStorageBuffer` loads (including `v4uint` descriptor row0/row1 reads) whenever no
//!    intervening memory write, atomic, barrier, image write, or impure call lies on any path.
//! 2. **Flat-guard page-table lookup coalescing** ([`super::guard_coalesce_v2_pages`]):
//!    deduplicates dominating flat-guard page loads by exact page or provably same 64 KiB granule
//!    (`base + small_const` only when no 64 KiB crossing or wraparound is possible), enforces
//!    `guard1 => guard0` so a `0` read under a false guard is never substituted into a true guard,
//!    reuses dominating `hi32` slot extractions within the same 4 GiB granule, narrows 64-bit
//!    page-index shifts to pure 32-bit ops using existing `(lo_sel, hi_sel)` selects, and folds
//!    provably non-underflowing `SMax(SMax(x, 0) - c, 0)` chains.
//! 3. **Pressure gate**: every round verifies `after_peak <= initial_peak` using
//!    [`super::hoist_gate::Gate`] over every function; any round that raises peak live dwords is
//!    rejected cleanly.
//!
//! Pure SPIR-V 1.4: portable across RTX 4090, Pascal, and Steam Deck.

use super::guard_coalesce_v2_calls::{CallLoadStats, run as run_calls};
use super::guard_coalesce_v2_pages::{PageStats, run as run_pages};
use super::guard_spv::{build_cfg, find_functions, to_words};
use super::hoist_gate::{Gate, Widths};

const MAX_ROUNDS: usize = 4;

/// Statistics returned by [`run_with_stats`] for testing and static measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) calls: CallLoadStats,
    pub(super) pages: PageStats,
    pub(super) rounds: usize,
    pub(super) rejected_pressure: bool,
}

impl Stats {
    pub(super) fn total(self) -> usize {
        self.calls.total() + self.pages.total()
    }
}

/// Whether `VICTORY_GUARD_COALESCE_V2` is enabled (default OFF; accepts `1|on|true`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_GUARD_COALESCE_V2").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_GUARD_COALESCE_V2=1|on|true`.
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

/// Computes the maximum peak live dwords across all functions in `spv`.
pub(super) fn module_peak_live(spv: &[u8]) -> Option<u32> {
    let (w, insts) = to_words(spv)?;
    let widths = Widths::of(&w, &insts);
    let mut best = 0u32;
    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let n = cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    if cfg.reachable[v] {
                        preds[v].push(u);
                    }
                }
            }
        }
        let blocks: Vec<(u32, Vec<&[u32]>)> = cfg
            .blocks
            .iter()
            .map(|&(lbl, bs, be)| {
                let s = insts[bs + 1..be].iter().map(|i| &w[i.at..i.at + i.len]).collect();
                (lbl, s)
            })
            .collect();
        let views: Vec<(u32, _)> = blocks.iter().map(|(l, s)| (*l, s.iter().copied())).collect();
        let gate = Gate::new(&widths, &views, preds, None);
        best = best.max(gate.cap());
    }
    Some(best)
}

/// Runs the pass and returns `(new_bytes, stats)` when anything changed within pressure budget.
pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = module_peak_live(bytes)?;
    let mut cur = bytes.to_vec();
    let mut stats = Stats::default();

    for _ in 0..MAX_ROUNDS {
        let mut round_changed = false;
        let mut next = cur.clone();
        let mut rc = CallLoadStats::default();
        let mut rp = PageStats::default();

        if let Some((out, cs)) = run_calls(&next) {
            next = out;
            rc = cs;
            round_changed = true;
        }
        if let Some(dced) = super::guard_coalesce::pure_dce(&next) {
            next = dced;
        }
        if let Some((out, ps)) = run_pages(&next) {
            next = out;
            rp = ps;
            round_changed = true;
        }
        if !round_changed {
            break;
        }
        if let Some(dced) = super::guard_coalesce::pure_dce(&next) {
            next = dced;
        }
        // Only cascade `late_gvn` when we actually deduplicated a call/load/page lookup,
        // so downstream duplicate descriptor unpacks and flat-guard lookups collapse.
        if (rc.total() > 0 || rp.page_loads_coalesced > 0)
            && let Some(gvn) = super::late_gvn::run(&next)
        {
            let gvn_dced = super::guard_coalesce::pure_dce(&gvn).unwrap_or(gvn);
            if module_peak_live(&gvn_dced).is_some_and(|p| p <= initial_peak) {
                next = gvn_dced;
            }
        }
        let Some(after_peak) = module_peak_live(&next) else {
            stats.rejected_pressure = true;
            break;
        };
        if after_peak > initial_peak {
            stats.rejected_pressure = true;
            break;
        }
        cur = next;
        stats.calls.calls_deduped += rc.calls_deduped;
        stats.calls.psb_loads_deduped += rc.psb_loads_deduped;
        stats.calls.sb_loads_deduped += rc.sb_loads_deduped;
        stats.pages.page_loads_coalesced += rp.page_loads_coalesced;
        stats.pages.hi_checks_coalesced += rp.hi_checks_coalesced;
        stats.pages.idx_narrowed += rp.idx_narrowed;
        stats.pages.smax_folded += rp.smax_folded;
        stats.rounds += 1;
    }

    if stats.total() == 0 {
        return None;
    }
    Some((cur, stats))
}

#[cfg(test)]
#[path = "tests_guard_coalesce_v2.rs"]
mod tests;
