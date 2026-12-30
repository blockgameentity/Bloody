//! `VICTORY_PROBES_SLIM=1` (default off, `Stage::Compute`): strictly sound,
//! O(N), `NoContraction`-safe, pressure-gated (`after_peak <= initial_peak`)
//! optimization pass targeting the `indirect_light_probes` compute family
//! (`c5860430` `CS_IrradianceCache_Shade`, `eed314ce` `CS_Primary_GatherCopy`,
//! `3e239f11` `CS_IrradianceCache_GatherVBuffer_WithFar`, `80229e66`, and siblings).
//!
//! Sub-passes:
//! - [`fn_opt`] (`probes_slim_fn.rs`): scalar `Function` variable same-block &
//!   single-dominating-def forwarding, reverse-CFG bitset liveness dead-store
//!   elimination across arbitrary loops and barriers, and write-only var removal.
//! - [`desc`] (`probes_slim_desc.rs`): dominated immutable `UniformConstant`
//!   descriptor load CSE, single-guard hoisting for repeated `OpImageWrite`
//!   diamonds (no `OpPhi` of opaque image handles), same-block PSB read-only load
//!   CSE, and splat `typed_st(base, off, len, fmt, v, v, v, v)` specialization.
//! - [`alg`] (`probes_slim_alg.rs`): strict IEEE-754 `no_subnorm` `FLT_MIN`
//!   lowering (`FOrdLt(FAbs(x), FLT_MIN) -> FOrdEqual(x, +0.0)`), redundant `FAbs`
//!   and `SMax(x, 0)` elimination, non-zero `ULessThan(0, nz)` folding, bit-exact
//!   scalar/vector identities, and pressure-gated dominator-tree pure GVN.
//! - [`ir::prune_dead_decorations`] (`probes_slim_ir.rs`): prunes any dangling
//!   `OpDecorate %id NoContraction` / `OpName` after deletion or folding.

use crate::module::Stage;

#[path = "probes_slim_alg.rs"]
mod alg;
#[path = "probes_slim_batch.rs"]
mod batch;
#[path = "probes_slim_branch.rs"]
mod branch;
#[path = "probes_slim_desc.rs"]
mod desc;
#[path = "probes_slim_fdiv.rs"]
mod fdiv;
#[path = "probes_slim_fn.rs"]
mod fn_opt;
#[path = "probes_slim_fold.rs"]
mod fold;
#[path = "probes_slim_ir.rs"]
mod ir;
#[path = "probes_slim_ops.rs"]
mod ops;
#[path = "probes_slim_peep.rs"]
mod peep;
#[path = "probes_slim_psb.rs"]
mod psb;
#[path = "probes_slim_spv.rs"]
mod spv;
#[path = "probes_slim_ssa.rs"]
mod ssa;
#[path = "probes_slim_st_splat.rs"]
mod st_splat;
#[path = "probes_slim_typed.rs"]
mod typed;
#[path = "probes_slim_typed_ld.rs"]
mod typed_ld;

const MAX_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) fn_opt: fn_opt::FnStats,
    pub(crate) desc: desc::DescStats,
    pub(crate) alg: alg::AlgStats,
    pub(crate) branch: branch::BranchStats,
    pub(crate) st_splat: usize,
    pub(crate) st_batch: usize,
    pub(crate) ld_outlined: usize,
    pub(crate) fdiv_guarded: usize,
    pub(crate) dce_rounds: usize,
    pub(crate) initial_peak: u32,
    pub(crate) after_peak: u32,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.fn_opt.any()
            || self.desc.any()
            || self.alg.any()
            || self.branch.any()
            || self.st_splat > 0
            || self.st_batch > 0
            || self.ld_outlined > 0
            || self.fdiv_guarded > 0
            || self.dce_rounds > 0
    }
}

/// Whether `VICTORY_PROBES_SLIM` is enabled (default off; `=1|on|true` enables).
#[allow(dead_code)]
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PROBES_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for `Stage::Compute` when `VICTORY_PROBES_SLIM=1`.
#[allow(dead_code)]
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, st)) = run(spirv)
    {
        tracing::debug!(?st, "probes_slim applied");
        *spirv = out;
    }
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    use_ssa: bool,
    use_batch: bool,
    use_desc: bool,
    use_fdiv: bool,
    gvn_mode: alg::GvnMode,
}

/// Runs `probes_slim` on raw SPIR-V bytes. Returns `Some((new_bytes, stats))`
/// when strictly changed and peak live dwords do not exceed `initial_peak`.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::rt_shadow_slim::max_peak_dwords(bytes)?;
    let modes = [
        Mode { use_ssa: true, use_batch: true, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: true, use_batch: true, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: true, use_batch: false, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: true, use_batch: false, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: true, use_batch: false, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Local },
        Mode { use_ssa: true, use_batch: false, use_desc: false, use_fdiv: false, gvn_mode: alg::GvnMode::Off },
        Mode { use_ssa: false, use_batch: true, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: false, use_batch: true, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: false, use_batch: true, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Local },
        Mode { use_ssa: false, use_batch: true, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Local },
        Mode { use_ssa: false, use_batch: false, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: false, use_batch: false, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Dom },
        Mode { use_ssa: false, use_batch: false, use_desc: true, use_fdiv: true, gvn_mode: alg::GvnMode::Local },
        Mode { use_ssa: false, use_batch: false, use_desc: true, use_fdiv: false, gvn_mode: alg::GvnMode::Off },
        Mode { use_ssa: false, use_batch: false, use_desc: false, use_fdiv: false, gvn_mode: alg::GvnMode::Off },
    ];
    for mode in modes {
        if let Some(res) = run_mode(bytes, initial_peak, mode) {
            return Some(res);
        }
    }
    None
}

fn run_mode(orig: &[u8], initial_peak: u32, mode: Mode) -> Option<(Vec<u8>, Stats)> {
    let mut cur = orig.to_vec();
    let mut total = Stats { initial_peak, after_peak: initial_peak, ..Stats::default() };

    if let Some((next, n)) = st_splat::run(&cur) {
        total.st_splat += n;
        cur = next;
    }
    if mode.use_batch
        && let Some((next, n)) = batch::run(&cur)
    {
        total.st_batch += n;
        cur = next;
    }

    for round in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some((next, st)) = fn_opt::run(&cur, mode.use_ssa) {
            total.fn_opt.add(st);
            cur = next;
            changed = true;
        }
        if mode.use_desc
            && round <= 1
            && let Some((next, st)) = desc::run(&cur)
        {
            total.desc.add(st);
            cur = next;
            changed = true;
        }
        let gvn_mode = if round == 0 { mode.gvn_mode } else { alg::GvnMode::Off };
        if let Some((next, st)) = alg::run(&cur, gvn_mode) {
            total.alg.add(st);
            cur = next;
            changed = true;
        }
        if let Some((next, st)) = branch::run(&cur) {
            total.branch.add(st);
            cur = next;
            changed = true;
        }
        if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
            total.dce_rounds += 1;
            cur = cleaned;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    if let Some((next, n)) = typed_ld::run(&cur) {
        total.ld_outlined += n;
        cur = next;
    }

    if mode.use_fdiv
        && let Some((next, n)) = fdiv::run(&cur)
    {
        total.fdiv_guarded += n;
        cur = next;
    }

    if let Some(pruned) = ir::prune_dead_decorations(&cur) {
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
            "probes_slim reverted: peak live dwords grew"
        );
        return None;
    }
    total.after_peak = after_peak;
    (cur != orig).then_some((cur, total))
}

#[cfg(test)]
#[path = "tests_probes_slim.rs"]
mod tests;

#[cfg(test)]
#[path = "probes_slim_w12_tests.rs"]
mod w12_tests;
