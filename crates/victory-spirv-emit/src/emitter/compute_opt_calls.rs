//! Second value numbering of the table helpers' calls, after [`super::compute_opt_ssa`]
//! (`VICTORY_COMPUTE_OPT=1`, off by default).
//!
//! [`super::gvn`] runs first, on a module whose argument values are still *separate
//! instructions*: a skinning kernel's `resolve_table_bounds_root(60, off, 4, reach)` takes
//! `off` from its own `OpIAdd`/`OpSelect` chain at every use, so two calls of one view
//! carry two different ids and no call dominates a "different" one. The SSA pass then
//! unifies those chains (dominator-scoped CSE), but it numbers only pure *values*, never
//! calls: the module is left with identical calls (same helper, same argument ids) of which
//! an earlier one dominates the rest. Measured on `shaders.rpf` (`tests_desc_reuse`): of
//! 121 resolves in `d296ec86` 34 are such repeats after the SSA pass, of 114 in `fbbc5d5f`
//! 60 (and none before it).
//!
//! This pass runs `gvn::run` again, so a dominated repeat becomes an `OpCopyObject` of the
//! earlier call, and then the SSA pass once more (it folds the copies, and the calls fed by
//! the now-equal results become equal in turn), until nothing changes. Nothing moves and
//! nothing is speculated: a repeat is removed only where an identical call already ran on
//! every path to it. The calls numbered are the helpers `gvn::Roles` already numbers
//! (descriptor-header reads and the reach scan: `roles.table`; guarded loads only in a
//! function that writes no memory), under the same rules and the same safety argument as
//! the first run; the one observable difference is the refusal counter, which counts an
//! access once per distinct call, as after the first run.

use super::gvn::{self, Roles};

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Turns the pass off or on for this thread (`None`: with `VICTORY_COMPUTE_OPT`). Tests.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

fn wanted() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.with(|f| f.get()) {
        return on;
    }
    true
}

/// Rounds of numbering and folding: each removes the repeats the previous round exposed.
const ROUNDS: usize = 4;

/// Numbers the repeated table calls of `spirv`, never growing it.
pub(crate) fn run(spirv: Vec<u8>, roles: &Roles) -> Vec<u8> {
    if !wanted() || roles.table.is_empty() {
        return spirv;
    }
    let mut best = spirv;
    for _ in 0..ROUNDS {
        let numbered = gvn::run(best.clone(), roles);
        if numbered == best {
            break;
        }
        // The copies stay in the module if the SSA pass finds nothing to fold.
        let folded = super::compute_opt_ssa::run(&numbered).unwrap_or(numbered);
        if folded.len() > best.len() {
            break;
        }
        best = folded;
    }
    best
}
