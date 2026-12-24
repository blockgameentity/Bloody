//! Opt-in compute SPIR-V optimizations (`VICTORY_COMPUTE_OPT=1`):
//! 1. [`super::compute_opt_lca`]: hoists repeated pure descriptor-table resolves
//!    (`roles.table`) across sibling selection / `OpSwitch` arms to their nearest
//!    common dominator when all arguments dominate that block.
//! 2. [`super::compute_opt_ssa`]: post-`mem2reg` dominator-scoped constant folding,
//!    algebraic identities, bool-int roundtrip elimination, pure value CSE (with
//!    `NoContraction` isolation and `OpSwitch` support), trivial `OpPhi` collapse,
//!    constant selection/`OpSwitch` pruning, and pure-DCE.
//! 3. [`super::compute_opt_calls`]: a second `gvn` numbering of the table helpers' calls after
//!    the SSA pass has made their argument ids equal (removes dominated repeats only).
//! 4. `inline_auto::pinned_ids`: keeps `ptr_check_search` `DontInline` for compute
//!    shaders unless `VICTORY_GUARD_SPLIT_SEARCH=0`, avoiding huge loop/helper bloat.
//!
//! Default off (`VICTORY_COMPUTE_OPT` unset or `!= "1"`), except that `VICTORY_RESOLVE_SPECULATE`
//! (default on) runs 2 and then 1 at the late step ([`apply_speculate`]). Both are keyed in both
//! `victory_shaders::emitter::KEYED` and `victory_shaders::fast_cache::PROBE_VARS`.

use victory_spirv::ops::{ExecutionModel, Op};
use victory_spirv::opt::rewrite_uses;
use victory_spirv::parse::parse;

use crate::module::Stage;

use super::gvn::Roles;

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Whether `VICTORY_COMPUTE_OPT=1` is active (or forced by a unit test).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.with(|f| f.get()) {
        return on;
    }
    std::env::var_os("VICTORY_COMPUTE_OPT").is_some_and(|v| v == "1")
}

/// Answers whether `spirv` declares a `GLCompute` entry point.
pub(crate) fn is_compute(spirv: &[u8]) -> bool {
    let Some(insts) = parse(spirv) else {
        return false;
    };
    insts.iter().any(|i| {
        i.op == Op::EntryPoint as u32
            && i.operands().first().copied() == Some(ExecutionModel::GlCompute as u32)
    })
}

#[cfg(test)]
thread_local! {
    static FORCE_SPEC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Turns `VICTORY_RESOLVE_SPECULATE` off or on for this thread (`None`: the variable). Tests.
#[cfg(test)]
pub(crate) fn force_speculate(on: Option<bool>) {
    FORCE_SPEC.with(|f| f.set(on));
}

/// `VICTORY_RESOLVE_SPECULATE` (default on since 2026-12-24, `=0` = off; keyed in both shader caches): in a
/// compute or mesh module ([`speculate_in`]) the SSA pass and the LCA hoist also run without `VICTORY_COMPUTE_OPT`, and the hoist moves
/// the guarded `_root` table resolves (`roles.speculable`) that sit in sibling arms (a uniform
/// `if (view == A) .. else ..` repeated at every store of a skinning kernel) onto a block that dominates them
/// all, although a path takes only one arm. The call is pure and range-checked inside (a table pointer under
/// 64 KiB or an offset past the table's reach gives zeros), so the extra call on a path costs one resolve
/// where its own arms repeat it at every site; lanes that diverge into the arms paid for each of them anyway.
/// With the pointer guard off (`VICTORY_PTR_CHECK=0`) nothing bounds the offset, so the switch does nothing
/// there.
pub(crate) fn speculate() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_SPEC.with(|f| f.get()) {
        return on;
    }
    std::env::var_os("VICTORY_RESOLVE_SPECULATE").is_none_or(|v| v != "0") && super::ptr_check::enabled()
}

/// Whether [`apply_speculate`] works on a module of `stage`: compute, and since 2026-12-24 mesh
/// (`VICTORY_RESOLVE_SPECULATE=compute` = compute only, as before). The title's mesh programs are its vertex
/// programs, with the skinning kernels' resolve ladders: 28 of them, run as compute on an RTX 4090, took 2.3 %
/// less time together (`1d720733` -26 %, `f847621c` -25 %, `11bde143` -7 %). Pixel programs stay out although
/// their machine code shrinks too: 15 lighting programs took the same time together (each within about 4 %), and `7989d90b` (light
/// proxies) runs 31 % more instructions in the simulator, resolves hoisted out of arms its lanes never take.
/// Vertex programs were not timed.
pub(crate) fn speculate_in(stage: Stage) -> bool {
    match stage {
        Stage::Compute => speculate(),
        Stage::Mesh => speculate() && std::env::var_os("VICTORY_RESOLVE_SPECULATE").is_none_or(|v| v != "compute"),
        Stage::Pixel | Stage::Vertex => false,
    }
}

/// Hoists duplicate `roles.table` resolves to their nearest common dominator
/// for compute modules when `VICTORY_COMPUTE_OPT=1`.
pub(crate) fn apply_lca(stage: Stage, spirv: &mut Vec<u8>, roles: &Roles) {
    if stage != Stage::Compute || !enabled() || roles.table.is_empty() {
        return;
    }
    let orig = std::mem::take(spirv);
    *spirv = super::compute_opt_lca::run(orig, roles);
}

/// The speculative LCA hoist of `VICTORY_RESOLVE_SPECULATE` ([`speculate`]), after [`apply_post`] has made
/// the arguments of repeated resolves one id (before it, every site builds its own offset chain, so no
/// two calls carry equal arguments and the hoist finds nothing). Without `VICTORY_COMPUTE_OPT` the SSA
/// pass runs here for that purpose.
pub(crate) fn apply_speculate(stage: Stage, spirv: &mut Vec<u8>, roles: &Roles) {
    if !speculate_in(stage) || roles.table.is_empty() {
        return;
    }
    if !enabled() {
        ssa_fold(spirv, false);
    }
    let orig = std::mem::take(spirv);
    *spirv = super::compute_opt_lca::run_with(orig, roles, true);
}

/// Numbers table-helper calls again once [`apply_post`] has unified their arguments
/// ([`super::compute_opt_calls`]); compute modules, `VICTORY_COMPUTE_OPT=1`.
pub(crate) fn apply_calls(stage: Stage, spirv: &mut Vec<u8>, roles: &Roles) {
    if stage != Stage::Compute || !enabled() {
        return;
    }
    let orig = std::mem::take(spirv);
    *spirv = super::compute_opt_calls::run(orig, roles);
}

/// Runs post-`mem2reg` SSA folding, CSE, constant-branch pruning, and DCE for
/// compute modules when `VICTORY_COMPUTE_OPT=1` (strictly non-growing).
pub(crate) fn apply_post(stage: Stage, spirv: &mut Vec<u8>) {
    if stage != Stage::Compute || !enabled() {
        return;
    }
    ssa_fold(spirv, true);
}

/// The SSA pass; `prune` also runs [`super::dead_branches::fold`] over its result. The default path leaves that
/// out: on an RTX 4090 it cost `CS_ReconstructRaymarch*` and `CS_ScreenProbes_Inject` 7 % (2026-12-24).
fn ssa_fold(spirv: &mut Vec<u8>, prune: bool) {
    if let Some(out) = super::compute_opt_ssa::run_with(spirv, prune)
        && out.len() <= spirv.len()
    {
        *spirv = out;
    }
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) start: usize,
    pub(super) words: usize,
    pub(super) op: u32,
}

pub(super) fn parse_spans(words: &[u32]) -> Option<Vec<Span>> {
    if words.len() < 5 {
        return None;
    }
    let mut out = Vec::with_capacity(words.len() / 3);
    let mut p = 5usize;
    while p < words.len() {
        let wc = (words[p] >> 16) as usize;
        if wc == 0 || p + wc > words.len() {
            return None;
        }
        out.push(Span { start: p, words: wc, op: words[p] & 0xffff });
        p += wc;
    }
    Some(out)
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a == usize::MAX {
        return true;
    }
    if b == usize::MAX || idom.get(b).copied().unwrap_or(usize::MAX) == usize::MAX {
        return false;
    }
    while b != a {
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    }
    true
}

pub(super) fn switch_targets(ops: &[u32], width_of_id: impl Fn(u32) -> u16) -> Vec<u32> {
    let mut out = Vec::new();
    if ops.len() < 2 {
        return out;
    }
    out.push(ops[1]);
    let lit_words = if width_of_id(ops[0]) > 32 { 2 } else { 1 };
    let mut at = 2 + lit_words;
    while at < ops.len() {
        out.push(ops[at]);
        at += lit_words + 1;
    }
    out
}

pub(super) fn visit_value_uses(op: u16, ops: &[u32], mut f: impl FnMut(u32)) -> bool {
    if u32::from(op) == Op::Switch as u32 {
        if let Some(&sel) = ops.first() {
            f(sel);
        }
        return true;
    }
    let mut tmp = ops.to_vec();
    rewrite_uses(op, &mut tmp, |id| {
        f(id);
        id
    })
}

pub(super) fn rewrite_value_uses(op: u16, ops: &mut [u32], mut f: impl FnMut(u32) -> u32) -> bool {
    if u32::from(op) == Op::Switch as u32 {
        if let Some(sel) = ops.get_mut(0) {
            *sel = f(*sel);
        }
        return true;
    }
    rewrite_uses(op, ops, f)
}
