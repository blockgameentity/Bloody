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
//! constant at offset [`X_PUSH_OFFSET`] (declared for `COMPUTE` by `Layout::new` when enabled
//! and `maxPushConstantsSize` allows).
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
//!
//! Two more opt-in switches, both read when the folded sibling is made (runtime: no translation key, no
//! re-warm of the base pipelines; a sibling that is not in the pipeline cache compiles on the async worker):
//!
//! - `VICTORY_WG_FOLD_SUBGROUP=1`: a module with subgroup operations folds when its thread group is
//!   `[n x subgroup, 1, 1]` (the device's subgroup width, 32 on NVIDIA). A folded workgroup then holds whole
//!   original groups subgroup by subgroup, so a ballot, shuffle or `broadcastFirst` sees the same lanes as
//!   before, and a surplus group's subgroups return together. Only `Scope Subgroup` ops, `SubgroupLocalInvocationId`
//!   and `SubgroupSize` are allowed: `SubgroupId`, `NumSubgroups`, `LocalInvocationIndex`, `Workgroup`-scope group
//!   ops and barriers still refuse. (w88: the bvh_skinning velocity kernels and `WavePerSplineConstraint_32`,
//!   24.5 ms/frame of the top 40.)
//! - `VICTORY_WG_FOLD_MAX_KIB=<n>`: the module size cap (default 512 KiB).

#[cfg(test)]
mod lazy_tests;
mod registry;
mod rewrite;
#[cfg(test)]
mod tests;
mod v2;
#[cfg(test)]
mod v2_tests;

pub use registry::{
    Binding, Bound, finish_pending, forget, lookup, lookup_bound, note_direct_used, queue_pending,
    register, register_pending,
};

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

/// Where the dispatch's original X is pushed: past the 128 guaranteed bytes (`Layout::new`
/// declares a `COMPUTE` range here when `wg_fold` is enabled and `maxPushConstantsSize` allows).
pub const X_PUSH_OFFSET: u32 = 128;

/// The shader stage mask for the dispatch-X push constant (disjoint from `quad_mask`'s `FRAGMENT`).
pub const X_PUSH_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;

/// Size in bytes of the dispatch-X push constant at [`X_PUSH_OFFSET`].
pub const X_PUSH_SIZE: u32 = 4;

/// The push-constant range declared for folded compute pipelines.
pub(crate) fn push_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(X_PUSH_STAGES)
        .offset(X_PUSH_OFFSET)
        .size(X_PUSH_SIZE)
}

/// The largest module worth a second compile (bytes of SPIR-V) unless `VICTORY_WG_FOLD_MAX_KIB` says more.
pub const MAX_SPIRV_BYTES: usize = 512 * 1024;

/// Default module size cap when `VICTORY_WG_FOLD_V2=1` (covers `e93df671`, `394150c6`, `19f092b5`, `PedStandardSkinning_8/9`).
pub const MAX_SPIRV_BYTES_V2: usize = 2048 * 1024;

/// The module size cap: `VICTORY_WG_FOLD_MAX_KIB` (default 512, or 2048 under `VICTORY_WG_FOLD_V2=1`).
pub fn max_spirv_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        max_spirv_bytes_for(std::env::var("VICTORY_WG_FOLD_MAX_KIB").ok().as_deref(), v2_enabled())
    })
}

pub(crate) fn max_spirv_bytes_for(var: Option<&str>, v2: bool) -> usize {
    let default = if v2 { MAX_SPIRV_BYTES_V2 } else { MAX_SPIRV_BYTES };
    var.and_then(|v| v.trim().parse::<usize>().ok()).map_or(default, |k| k * 1024)
}

pub(crate) fn v2_from(var: Option<&str>) -> bool {
    var.is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
    })
}

/// `VICTORY_WG_FOLD_V2=1` (`1|on|true`, default off): enables flattened N-D whole-subgroup folding,
/// barrier-free `Workgroup` (LDS) slice partitioning, `LocalInvocationIndex` remapping, a 2048 KiB
/// default module cap (unless `VICTORY_WG_FOLD_MAX_KIB` overrides it), and indirect-capable folding
/// by default (unless `VICTORY_WG_FOLD_INDIRECT=0` or a prefix list overrides it).
pub fn v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| v2_from(std::env::var("VICTORY_WG_FOLD_V2").ok().as_deref()))
}

/// Whether indirect-capable folding is enabled for `hash` under the current environment.
pub fn indirect_enabled_for(hash: &str, v2: bool) -> bool {
    indirect_from(std::env::var("VICTORY_WG_FOLD_INDIRECT").ok().as_deref(), hash, v2)
}

pub(crate) fn indirect_from(var: Option<&str>, hash: &str, v2: bool) -> bool {
    match var.map(str::trim) {
        None | Some("") => v2,
        Some(s) if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") => false,
        Some(s) if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") => true,
        Some(list) => list.split(',').map(str::trim).any(|p| p.len() >= 4 && hash.starts_with(p)),
    }
}

/// `VICTORY_FOLD_LAZY_BIND=1` (default off): a bind of a pipeline that has a folded sibling is not recorded; the
/// dispatch binds whichever of the two it runs (`Bound::want`). Today every folded dispatch records the title's
/// base bind and then, with nothing between them that needs it, the sibling's: one `vkCmdBindPipeline` per
/// dispatch for a pipeline that never runs (G22 times what that costs on the card).
pub fn lazy_bind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FOLD_LAZY_BIND").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn lazy_from(var: Option<&str>) -> bool {
    var.is_none_or(|v| v.trim() != "0")
}

/// `VICTORY_WG_FOLD_LAZY` (default on, `=0` = with the base pipeline): queue the folded sibling on the first direct dispatch
/// that could use it instead of building it with the base pipeline. Until it is ready, the base
/// pipeline is bound and dispatched without waiting.
pub fn lazy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lazy_from(std::env::var("VICTORY_WG_FOLD_LAZY").ok().as_deref()))
}

/// Whether `VICTORY_WG_FOLD_SUBGROUP=1` asks for the subgroup-aware fold (default off).
pub fn subgroup_fold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| subgroup_fold_from(std::env::var("VICTORY_WG_FOLD_SUBGROUP").ok().as_deref()))
}

fn subgroup_fold_from(var: Option<&str>) -> bool {
    var == Some("1")
}

/// Which folded siblings a warm under the environment `get` builds, as one word for the identity of an index of
/// built pipelines (no space or `:`, see `cache_identity::holds`): `wg-fold=64/524288/0` is threads, size cap in
/// bytes and the subgroup fold. Effective values, so a default spelled out is the default.
pub fn warm_word(get: impl Fn(&str) -> Option<String>) -> String {
    let Some(threads) = target_from(get("VICTORY_WG_FOLD").as_deref()) else { return "wg-fold=off".to_owned() };
    let v2 = v2_from(get("VICTORY_WG_FOLD_V2").as_deref());
    let cap = max_spirv_bytes_for(get("VICTORY_WG_FOLD_MAX_KIB").as_deref(), v2);
    let subgroup = subgroup_fold_from(get("VICTORY_WG_FOLD_SUBGROUP").as_deref());
    if v2 {
        format!("wg-fold={threads}/{cap}/{}/v2", u8::from(subgroup))
    } else {
        format!("wg-fold={threads}/{cap}/{}", u8::from(subgroup))
    }
}

/// What the device allows a folded workgroup to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// `maxComputeWorkGroupSize[0]`.
    pub size_x: u32,
    /// `maxComputeWorkGroupInvocations`.
    pub invocations: u32,
    /// The width of a subgroup, 0 = unknown (no module with subgroup operations folds).
    pub subgroup: u32,
    /// `maxComputeSharedMemorySize` (bytes).
    pub shared_memory: u32,
}

impl Limits {
    /// Without a device (offline tools): the RTX 4090's.
    pub const OFFLINE: Limits = Limits { size_x: 1024, invocations: 1024, subgroup: 32, shared_memory: 49152 };

    /// From a device's own numbers.
    pub fn of(limits: &vk::PhysicalDeviceLimits, subgroup: u32) -> Limits {
        Limits {
            size_x: limits.max_compute_work_group_size[0],
            invocations: limits.max_compute_work_group_invocations,
            subgroup,
            shared_memory: limits.max_compute_shared_memory_size,
        }
    }
}

static LIMITS: parking_lot::RwLock<Limits> = parking_lot::RwLock::new(Limits::OFFLINE);

/// Called when a device is made: later folds are for it.
pub(crate) fn set_limits(limits: Limits) {
    *LIMITS.write() = limits;
}

fn limits() -> Limits {
    *LIMITS.read()
}

pub fn target_from(var: Option<&str>) -> Option<u32> {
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

/// V2 fold characteristics enabled for a folded sibling (for logging, warm keys, and counters).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FoldFeatures {
    pub v2: bool,
    pub flattened: bool,
    pub lds_partitioned: bool,
    pub local_index_remapped: bool,
    pub large_module: bool,
}

impl FoldFeatures {
    pub fn bits(self) -> u32 {
        u32::from(self.v2)
            | (u32::from(self.flattened) << 1)
            | (u32::from(self.lds_partitioned) << 2)
            | (u32::from(self.local_index_remapped) << 3)
            | (u32::from(self.large_module) << 4)
    }
}

/// A folded module.
#[derive(Debug, Clone)]
pub struct Folded {
    pub spirv: Vec<u8>,
    /// Original workgroups per folded one.
    pub k: u32,
    /// The program's own `LocalSize`.
    pub local: [u32; 3],
    /// Folded `LocalSize`.
    pub folded_local: [u32; 3],
    /// V2 features actually used by this fold.
    pub features: FoldFeatures,
}

/// Why a module is left as it is: a short fixed reason (the survey groups by it).
pub type Skip = &'static str;

/// `spirv` folded to about `threads` invocations per workgroup, or why not.
pub fn fold(spirv: &[u8], threads: u32) -> Result<Folded, Skip> {
    fold_subgroup(spirv, threads, false, 0)
}

/// Fold with a guard supporting both direct and GPU-written dispatch counts.
pub fn fold_indirect(spirv: &[u8], threads: u32) -> Result<Folded, Skip> {
    fold_subgroup(spirv, threads, true, 0)
}

/// [`fold`] (or [`fold_indirect`]) that also folds a module with subgroup operations when its
/// thread group is `[n * subgroup_size, 1, 1]`: a folded workgroup then holds whole original groups
/// subgroup by subgroup, so every subgroup op sees the lanes it saw before (`VICTORY_WG_FOLD_SUBGROUP`).
/// `subgroup_size == 0` refuses such modules (the plain fold).
pub fn fold_subgroup(spirv: &[u8], threads: u32, indirect: bool, subgroup_size: u32) -> Result<Folded, Skip> {
    if spirv.len() > max_spirv_bytes() {
        return Err("module too large to compile twice");
    }
    fold_within(spirv, threads, indirect, Limits { subgroup: subgroup_size, ..limits() })
}

/// Fold with V2 extensions (`VICTORY_WG_FOLD_V2=1`): flattened N-D whole-subgroup folding,
/// barrier-free `Workgroup` slice partitioning, and `LocalInvocationIndex` remapping.
pub fn fold_v2(spirv: &[u8], threads: u32, indirect: bool, subgroup_size: u32) -> Result<Folded, Skip> {
    fold_v2_within(spirv, threads, indirect, Limits { subgroup: subgroup_size, ..limits() })
}

/// [`fold_v2`] for explicit device `limits` (no module size cap check; callers check their cap).
pub fn fold_v2_within(spirv: &[u8], threads: u32, indirect: bool, limits: Limits) -> Result<Folded, Skip> {
    let mut f = rewrite::fold(spirv, threads, indirect, limits, true)?;
    f.features.large_module = spirv.len() > MAX_SPIRV_BYTES;
    Ok(f)
}

/// [`fold_subgroup`] for a device of `limits`.
fn fold_within(spirv: &[u8], threads: u32, indirect: bool, limits: Limits) -> Result<Folded, Skip> {
    rewrite::fold(spirv, threads, indirect, limits, false)
}

/// [`fold_v2`] or [`fold_subgroup`] according to `v2`, respecting the effective module size cap.
pub fn fold_selected(spirv: &[u8], threads: u32, indirect: bool, subgroup_size: u32, v2: bool) -> Result<Folded, Skip> {
    if spirv.len() > max_spirv_bytes() {
        return Err("module too large to compile twice");
    }
    if v2 {
        fold_v2(spirv, threads, indirect, subgroup_size)
    } else {
        fold_subgroup(spirv, threads, indirect, subgroup_size)
    }
}

/// [`fold`] at the asked-for width; `None` when off or not foldable.
pub fn folded(spirv: &[u8]) -> Option<Folded> {
    let v2 = v2_enabled();
    let subgroup = if v2 || subgroup_fold_enabled() { limits().subgroup } else { 0 };
    let indirect = if v2 { indirect_enabled_for("", true) } else { false };
    fold_selected(spirv, target()?, indirect, subgroup, v2).ok()
}

pub(crate) static FOLDED_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT_FOLDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT_UNFOLDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_PIPELINES: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_FLATTENED: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_LDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_LOCAL_INDEX: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_LARGE: AtomicU64 = AtomicU64::new(0);
pub(crate) static V2_INDIRECT_QUEUED: AtomicU64 = AtomicU64::new(0);

/// Records the V2 features used by a built folded sibling.
pub fn note_v2_features(features: FoldFeatures) {
    if !features.v2 {
        return;
    }
    V2_PIPELINES.fetch_add(1, Ordering::Relaxed);
    if features.flattened {
        V2_FLATTENED.fetch_add(1, Ordering::Relaxed);
    }
    if features.lds_partitioned {
        V2_LDS.fetch_add(1, Ordering::Relaxed);
    }
    if features.local_index_remapped {
        V2_LOCAL_INDEX.fetch_add(1, Ordering::Relaxed);
    }
    if features.large_module {
        V2_LARGE.fetch_add(1, Ordering::Relaxed);
    }
}

/// The `LocalSize` of the module's entry point (the survey's column).
pub fn local_size(spirv: &[u8]) -> Option<[u32; 3]> {
    rewrite::local_size(spirv)
}

/// `wg_fold_*` for the stats file.
pub fn fields() -> Vec<(&'static str, u64)> {
    let (made, used) = registry::counts();
    vec![
        ("wg_fold_pipelines", made),
        ("wg_fold_dispatches", FOLDED_DISPATCHES.load(Ordering::Relaxed)),
        ("wg_fold_indirect_folded", INDIRECT_FOLDED.load(Ordering::Relaxed)),
        ("wg_fold_indirect_unfolded", INDIRECT_UNFOLDED.load(Ordering::Relaxed)),
        ("wg_fold_used", used),
        ("wg_fold_never_used", made.saturating_sub(used)),
        ("wg_fold_v2_pipelines", V2_PIPELINES.load(Ordering::Relaxed)),
        ("wg_fold_v2_flattened", V2_FLATTENED.load(Ordering::Relaxed)),
        ("wg_fold_v2_lds", V2_LDS.load(Ordering::Relaxed)),
        ("wg_fold_v2_local_index", V2_LOCAL_INDEX.load(Ordering::Relaxed)),
        ("wg_fold_v2_large", V2_LARGE.load(Ordering::Relaxed)),
        ("wg_fold_v2_indirect_queued", V2_INDIRECT_QUEUED.load(Ordering::Relaxed)),
    ]
}
