//! Workgroup folding (`VICTORY_WG_FOLD`, default on): K small workgroups of a compute pipeline run
//! as one wider workgroup.
//!
//! A console compute program with an `8x1x1` thread group is one wave64 with 8 live lanes. On NVIDIA
//! each such block is one warp with 8 active lanes of 32, and the per-SM limit on resident blocks
//! (24 on Ada, 32 on Pascal) caps the warps in flight at a fraction of what the SM could hold
//! (`smh_sim_1:CS_SolvePerSplineConstraint` `3476ab1802095759`: 33.6 ms/frame in b13; the cause is
//! inferred from that shape, not measured). Folded into `8*K` threads (default 64 threads: two full
//! warps) the same work fills warps and the residency limit stops mattering. On RDNA2 (the Deck)
//! wave64 is native and the fold fills the wave the console program left 7/8 empty.
//!
//! The fold is a rewrite of the *finished* SPIR-V (`rewrite`), made when the pipeline is: the
//! translator, its fingerprint and every cached translation stay as they are (no re-warm). A module
//! is foldable when no invocation can see another one: no workgroup memory, barrier or subgroup op
//! (so no lane id, ballot, shuffle, `v_readlane` of a lane, DPP), no `NumWorkgroups`, no use of a
//! built-in other than `LocalInvocationId` and `WorkgroupId`. SGPRs are per-invocation variables in
//! this translation, so a value the console computes per wave (a group id) is simply each
//! invocation's own.
//!
//! The rewrite makes `LocalSize` `(x*K, y, z)`, reads `LocalInvocationId.x % x` and
//! `WorkgroupId.x * K + LocalInvocationId.x / x` where the module read the originals, and starts
//! `main` with `if (that group id >= X) return` where `X` is the dispatch's original X, a push
//! constant at offset [`X_PUSH_OFFSET`] (inside the layout's guard range, `command::POINTER_CHECK_OFFSET`).
//!
//! Direct dispatches ([`registry`]) bind the folded pipeline, push `X` and dispatch `ceil(X/K)`
//! groups. With VICTORY_WG_FOLD_INDIRECT=1 (or a comma-separated list of shader hash
//! prefixes), indirect dispatches keep their GPU-written grid and push zero. The guard reads
//! NumWorkgroups.x and surplus groups exit immediately. By default indirect dispatches use the
//! unfolded base pipeline (both are made: the base is the pipeline the title's binds name, the warm
//! books and every statistic; the folded one is its sibling). Costs: one more compute pipeline per
//! foldable shader (small ones; the unfolded one is a driver cache hit), no change to pipeline keys.
//!
//! `VICTORY_WG_FOLD=1` (or unset) folds to 64 threads, `=<n>` to `n` (>= 2); `=0` disables it.

mod registry;
mod rewrite;
#[cfg(test)]
mod tests;

pub use registry::{Binding, Bound, forget, lookup, register};

use std::sync::atomic::{AtomicU64, Ordering};

/// Where the dispatch's original X is pushed: the guard's range starts here
/// (`command::POINTER_CHECK_OFFSET`), and a folded module reads one `u32` at its start.
pub const X_PUSH_OFFSET: u32 = 128;

/// The largest module worth a second compile (bytes of SPIR-V).
pub const MAX_SPIRV_BYTES: usize = 512 * 1024;

pub(crate) fn target_from(var: Option<&str>) -> Option<u32> {
    match var.map(str::trim) {
        None | Some("") | Some("1") => Some(64),
        Some("0") => None,
        Some(n) => n.parse::<u32>().ok().filter(|n| *n >= 2),
    }
}

/// The threads a folded workgroup aims at: `VICTORY_WG_FOLD` (default `Some(64)`), `None` when `=0`.
pub fn target() -> Option<u32> {
    static T: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *T.get_or_init(|| target_from(std::env::var("VICTORY_WG_FOLD").ok().as_deref()))
}

/// Whether workgroup folding is asked for.
pub fn enabled() -> bool {
    target().is_some()
}

/// A folded module.
#[derive(Debug, Clone)]
pub struct Folded {
    pub spirv: Vec<u8>,
    /// Original workgroups per folded one.
    pub k: u32,
    /// The program's own `LocalSize`.
    pub local: [u32; 3],
}

/// Why a module is left as it is: a short fixed reason (the survey groups by it).
pub type Skip = &'static str;

/// `spirv` folded to about `threads` invocations per workgroup, or why not.
pub fn fold(spirv: &[u8], threads: u32) -> Result<Folded, Skip> {
    if spirv.len() > MAX_SPIRV_BYTES {
        return Err("module too large to compile twice");
    }
    rewrite::fold(spirv, threads, false)
}

/// Fold with a guard supporting both direct and GPU-written dispatch counts.
pub fn fold_indirect(spirv: &[u8], threads: u32) -> Result<Folded, Skip> {
    if spirv.len() > MAX_SPIRV_BYTES {
        return Err("module too large to compile twice");
    }
    rewrite::fold(spirv, threads, true)
}

/// [`fold`] at the asked-for width; `None` when off or not foldable.
pub fn folded(spirv: &[u8]) -> Option<Folded> {
    fold(spirv, target()?).ok()
}

pub(crate) static FOLDED_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT_FOLDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT_UNFOLDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIPELINES: AtomicU64 = AtomicU64::new(0);

/// The `LocalSize` of the module's entry point (the survey's column).
pub fn local_size(spirv: &[u8]) -> Option<[u32; 3]> {
    rewrite::local_size(spirv)
}

/// `wg_fold_*` for the stats file.
pub fn fields() -> Vec<(&'static str, u64)> {
    vec![
        ("wg_fold_pipelines", PIPELINES.load(Ordering::Relaxed)),
        ("wg_fold_dispatches", FOLDED_DISPATCHES.load(Ordering::Relaxed)),
        ("wg_fold_indirect_folded", INDIRECT_FOLDED.load(Ordering::Relaxed)),
        ("wg_fold_indirect_unfolded", INDIRECT_UNFOLDED.load(Ordering::Relaxed)),
    ]
}
