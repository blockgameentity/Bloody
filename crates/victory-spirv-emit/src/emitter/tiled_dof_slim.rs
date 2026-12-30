//! `VICTORY_TILED_DOF_SLIM=1` (default OFF; `Stage::Compute` only):
//! strictly sound, O(N), `NoContraction`-safe, register-pressure-gated
//! (`after_peak <= initial_peak`) post-emit optimization pass targeting:
//! - `#5` `9c6a0916b376a83f` (`tiled_lighting:CS_MaterialTilesInitial`, 1.065 ms/f)
//! - `#6` `993228c80de75c41` (`tiled_lighting:CS_ClusterLightsWorldSpace`, 0.986 ms/f)
//! - `#7` `8465baaa9627f51f` (`DepthOfField:CS_MainBlur`, 0.857 ms/f)
//! - `8a807bf7cf216f60` (`tiled_lighting:CS_GenerateMaterialMasks`, 0.308 ms/f)
//! - `fa264909039d99a6` (`deferred_tiled:CS_ComputeDerivedLightClusters`, 9.35 ms/disp)
//! - `e7f24940` (`CS_ClusterLightsWorldSpaceIntensityBased`)
//!
//! Sub-passes (iterated up to 4 rounds, each independently gated on
//! `after_peak <= initial_peak`):
//! 1. [`wave`] (`tiled_dof_slim_wave.rs`): dead subgroup-scope ballot/shuffle
//!    removal, same-predicate ballot CSE, De Morgan complement-ballot wave64
//!    exchange elimination, redundant barrier merge, and immutable builtin CSE.
//! 2. [`mem`] (`tiled_dof_slim_mem.rs`): immutable `UniformConstant` /
//!    `NonWritable StorageBuffer` load CSE, `may_have_psb_write`-aware PSB load
//!    CSE (crosses Workgroup-only barriers when no PSB write is reachable), and
//!    cross-block `Function`-var forwarding + backward bitset liveness DSE.
//! 3. [`gvn`] (`tiled_dof_slim_gvn.rs`): O(N) scoped dominator-tree GVN (with
//!    same-block fallback if full GVN raises peak live dwords) that preserves
//!    and transfers `NoContraction` decorations.
//! 4. [`alg`] (`tiled_dof_slim_alg.rs`): exact type-safe, `NoContraction`-safe
//!    algebraic/peephole folds and `no_subnorm`-proven `FLT_MIN` lowering.
//! 5. [`ir::pure_dce`] + dangling `OpDecorate`/`OpName` pruning in [`ir::ModIr::finish`].

#[path = "tiled_dof_slim_alg.rs"]
mod alg;
#[path = "tiled_dof_slim_gvn.rs"]
mod gvn;
#[path = "tiled_dof_slim_ir.rs"]
mod ir;
#[path = "tiled_dof_slim_mem.rs"]
mod mem;
#[path = "tiled_dof_slim_wave.rs"]
mod wave;

use crate::module::Stage;

const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) ballots_cse: usize,
    pub(crate) complement_barriers: usize,
    pub(crate) barriers_merged: usize,
    pub(crate) builtin_loads_cse: usize,
    pub(crate) imm_loads_cse: usize,
    pub(crate) psb_loads_cse: usize,
    pub(crate) fn_loads_fwd: usize,
    pub(crate) fn_stores_dead: usize,
    pub(crate) fn_vars_dropped: usize,
    pub(crate) gvn_deduped: usize,
    pub(crate) alg_folded: usize,
    pub(crate) fltmin_lowered: usize,
    pub(crate) dce_removed: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    #[allow(dead_code)]
    pub(crate) fn any(self) -> bool {
        self.ballots_cse
            + self.complement_barriers
            + self.barriers_merged
            + self.builtin_loads_cse
            + self.imm_loads_cse
            + self.psb_loads_cse
            + self.fn_loads_fwd
            + self.fn_stores_dead
            + self.fn_vars_dropped
            + self.gvn_deduped
            + self.alg_folded
            + self.fltmin_lowered
            + self.dce_removed
            > 0
    }
}

/// Whether `VICTORY_TILED_DOF_SLIM` is enabled (default OFF; `1|on|true|ON|TRUE`).
#[allow(dead_code)]
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TILED_DOF_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] for `Stage::Compute` when `VICTORY_TILED_DOF_SLIM=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: Vec<u8>) -> Vec<u8> {
    if stage != Stage::Compute || !enabled() {
        return spirv;
    }
    match run(&spirv) {
        Some((out, st)) => {
            tracing::debug!(?st, "tiled_dof_slim applied");
            out
        }
        None => spirv,
    }
}

/// Runs `tiled_dof_slim` on raw SPIR-V bytes.
/// Returns `Some((new_bytes, stats))` when strictly changed and peak live
/// dwords do not exceed `initial_peak`.
#[allow(dead_code)]
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let mut cur = bytes.to_vec();
    let mut stats = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    let accept = |#[allow(unused_variables)] label: &str, cur: &mut Vec<u8>, cand: Vec<u8>| -> Option<u32> {
        let pk = super::rt_shadow_slim::max_peak_dwords(&cand)?;
        if pk <= initial_peak && cand != *cur {
            *cur = cand;
            Some(pk)
        } else {
            #[cfg(test)]
            if std::env::var_os("TILED_DOF_TRACE").is_some() {
                eprintln!("  reject {label}: pk={pk} > initial={initial_peak} (same={})", cand == *cur);
            }
            None
        }
    };

    for _round in 0..MAX_ROUNDS {
        let mut round_changed = false;

        // 1a. Pure/dead-subgroup DCE alone (strictly <= peak).
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let dce = ir::pure_dce(&mut m);
            if dce > 0
                && let Some(pk) = accept("dce", &mut cur, ir::words_to_bytes(&m.finish()))
            {
                stats.dce_removed += dce;
                stats.after_peak = pk;
                round_changed = true;
            }
        }

        // 1b. Wave64 ballot/barrier cleanup (without builtin CSE).
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let ws = wave::run_mode(&mut m, false);
            let dce = ir::pure_dce(&mut m);
            #[cfg(test)]
            if std::env::var_os("TILED_DOF_TRACE").is_some() && (ws.any() || dce > 0) {
                eprintln!("  try wave: {ws:?} dce={dce}");
            }
            if (ws.any() || dce > 0)
                && let Some(pk) = accept("wave", &mut cur, ir::words_to_bytes(&m.finish()))
            {
                stats.ballots_cse += ws.ballots_cse;
                stats.complement_barriers += ws.complement_barriers;
                stats.barriers_merged += ws.barriers_merged;
                stats.dce_removed += dce;
                stats.after_peak = pk;
                round_changed = true;
            }
        }

        // 1c. Immutable builtin load CSE (gated separately so +1 peak cannot poison wave).
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let ws = wave::run_mode(&mut m, true);
            if ws.builtin_loads_cse > 0 {
                let dce = ir::pure_dce(&mut m);
                #[cfg(test)]
                if std::env::var_os("TILED_DOF_TRACE").is_some() {
                    eprintln!("  try builtin_cse: {ws:?} dce={dce}");
                }
                if let Some(pk) = accept("builtin_cse", &mut cur, ir::words_to_bytes(&m.finish())) {
                    stats.builtin_loads_cse += ws.builtin_loads_cse;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 2a. PSB + non-builtin imm + Function-var + GVN + DCE (captures collapsed descriptor cascades
        //     without hoisting SC_INPUT builtins across 10k-inst shaders like 993228c8).
        let mut mem_ok = false;
        for (label, do_imm, do_builtins, do_psb, do_fn, do_gvn) in [
            ("psb+imm_ro+fn+gvn", true, false, true, true, true),
            ("psb+fn+gvn", false, false, true, true, true),
            ("psb+imm_ro+gvn", true, false, true, false, true),
            ("psb+gvn", false, false, true, false, true),
            ("fn+gvn", false, false, false, true, true),
            ("psb+fn", false, false, true, true, false),
            ("fn", false, false, false, true, false),
            ("imm_ro+gvn", true, false, false, false, true),
            ("imm_all+gvn", true, true, false, false, true),
        ] {
            if mem_ok && !do_imm {
                continue;
            }
            if let Some(mut m) = ir::ModIr::parse(&cur) {
                let ms = mem::run_mode(&mut m, do_imm, do_builtins, do_psb, do_fn);
                if ms.any() {
                    let mut dce = ir::pure_dce(&mut m);
                    let gvn_extra = if do_gvn { gvn::run(&mut m, false) } else { 0 };
                    if gvn_extra > 0 {
                        dce += ir::pure_dce(&mut m);
                    }
                    #[cfg(test)]
                    if std::env::var_os("TILED_DOF_TRACE").is_some() {
                        eprintln!("  try {label}: {ms:?} gvn={gvn_extra} dce={dce}");
                    }
                    if let Some(pk) = accept(label, &mut cur, ir::words_to_bytes(&m.finish())) {
                        stats.imm_loads_cse += ms.imm_loads_cse;
                        stats.psb_loads_cse += ms.psb_loads_cse;
                        stats.fn_loads_fwd += ms.fn_loads_fwd;
                        stats.fn_stores_dead += ms.fn_stores_dead;
                        stats.fn_vars_dropped += ms.fn_vars_dropped;
                        stats.gvn_deduped += gvn_extra;
                        stats.dce_removed += dce;
                        stats.after_peak = pk;
                        round_changed = true;
                        if !do_imm {
                            mem_ok = true;
                        }
                    }
                }
            }
        }

        // 3. Scoped dominator-tree GVN (with same-block fallback if pressure grows).
        let mut gvn_ok = false;
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let n = gvn::run(&mut m, false);
            if n > 0 {
                let dce = ir::pure_dce(&mut m);
                #[cfg(test)]
                if std::env::var_os("TILED_DOF_TRACE").is_some() {
                    eprintln!("  try gvn: n={n} dce={dce}");
                }
                if let Some(pk) = accept("gvn", &mut cur, ir::words_to_bytes(&m.finish())) {
                    stats.gvn_deduped += n;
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
            let n = gvn::run(&mut m, true);
            if n > 0 {
                let dce = ir::pure_dce(&mut m);
                #[cfg(test)]
                if std::env::var_os("TILED_DOF_TRACE").is_some() {
                    eprintln!("  try gvn_local: n={n} dce={dce}");
                }
                if let Some(pk) = accept("gvn_local", &mut cur, ir::words_to_bytes(&m.finish())) {
                    stats.gvn_deduped += n;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        // 4. Exact algebraic/peephole folds + no_subnorm FLT_MIN lowering.
        if let Some(mut m) = ir::ModIr::parse(&cur) {
            let ast = alg::run(&mut m);
            if ast.any() {
                let dce = ir::pure_dce(&mut m);
                #[cfg(test)]
                if std::env::var_os("TILED_DOF_TRACE").is_some() {
                    eprintln!("  try alg: {ast:?} dce={dce}");
                }
                if let Some(pk) = accept("alg", &mut cur, ir::words_to_bytes(&m.finish())) {
                    stats.alg_folded += ast.folded;
                    stats.fltmin_lowered += ast.fltmin_lowered;
                    stats.dce_removed += dce;
                    stats.after_peak = pk;
                    round_changed = true;
                }
            }
        }

        if !round_changed {
            break;
        }
    }

    (cur != bytes && stats.after_peak <= stats.initial_peak).then_some((cur, stats))
}

#[cfg(test)]
#[path = "tests_tiled_dof_slim.rs"]
mod tests;
#[cfg(test)]
#[path = "tiled_dof_slim_verify_tests.rs"]
mod verify;
