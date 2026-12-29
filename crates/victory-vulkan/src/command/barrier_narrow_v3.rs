//! `VICTORY_BARRIER_NARROW_V3=1` (default OFF, runtime, no warm): sound
//! barrier narrowing, `ALL_COMMANDS` elimination, and exact-safe coalescing
//! targeting the remaining pipeline bubbles in `r200-w5-rt-all`
//! (`60/frame` barriers: `16 mixed->mixed`, `15 compute->compute`,
//! `9 graphics->mixed`, `6 mixed->graphics`, `5 ALL_COMMANDS` calls/frame).
//!
//! Composes cleanly with `VICTORY_RECORD_SLIM_V2=1` (accepts `1|on|true`,
//! case-insensitive trimmed, cached `AtomicU8`).
//!
//! Rules (every one provably sound under Vulkan Synchronization2):
//! 1. **Pure `COPY`/`RESOLVE` stage narrowing** ([`d3d12_sync_to_stage_v3`],
//!    [`guards_indirect_v3`]): drops the unconditional `COMPUTE_SHADER` bit
//!    that `enhanced.rs` OR'd onto `D3D12_BARRIER_SYNC_COPY` (`0x200`) and
//!    `RESOLVE` (`0x400`) **only** when `CLEAR_UAV` (`0x8000`) and
//!    `COMPUTE_SHADING` (`0x80`) are absent **and** the paired
//!    `D3D12_BARRIER_ACCESS` mask is strictly pure transfer access
//!    (`COPY_DEST`/`COPY_SOURCE`/`RESOLVE_DEST`/`RESOLVE_SOURCE`/`NO_ACCESS`).
//!    `COMMON` (`0`), `UNORDERED_ACCESS` (`0x10`), `SHADER_RESOURCE` (`0x80`),
//!    `CONSTANT_BUFFER` (`0x2`), `STREAM_OUTPUT` (`0x100`), `RT_AS_*`, etc.
//!    keep `COMPUTE_SHADER`. `guards_indirect_v3` keeps `DRAW_INDIRECT` /
//!    `INDIRECT_COMMAND_READ` on every `TRANSFER` write barrier (exact parity
//!    with legacy indirect guarding for copied indirect arguments).
//! 2. **`ALL_COMMANDS` elimination in `title_barrier::ledger_judge::cut`**:
//!    replaces `ALL_COMMANDS` with the exact `COL_STAGES` union of `keep` when
//!    `keep != had` and `keep & OTHER != 0` (preserving every RT/AS stage in
//!    `OTHER` while dropping unneeded graphics/transfer/compute stages).
//! 3. **Exact-safe overlapping-stage & composite-access `MemoryBarrier2` merge**
//!    ([`merge_memory_v3`]): generalizes `barrier_tight_v2`'s merge to allow
//!    shared stages whenever `strictly_scoped_access(full, union) == orig`
//!    holds on both sides (zero false edges, zero access cross-pollution), and
//!    matches composite `SHADER_READ` / `SHADER_WRITE` supersets alongside
//!    extra access bits (`SHADER_READ | SHADER_WRITE` covers
//!    `SHADER_STORAGE_READ | SHADER_STORAGE_WRITE`, etc.), followed by one
//!    post-merge subsumption pass when any merge fired.
//! 4. **Expanded `stream_opt` subsumption, `PendingBarriers` read-to-read image
//!    elision, and `BindVertexBuffers2` per-slot dedup** (`stream_opt::narrow_v3`
//!    and `stream_opt::binds`).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use crate::frame_graph::stages::{TRANSFER, expand_access, expand_stages};

static ON: AtomicU8 = AtomicU8::new(0);
static SUB_COPY: AtomicU8 = AtomicU8::new(0);
static SUB_ALL_CMD: AtomicU8 = AtomicU8::new(0);
static SUB_VB2: AtomicU8 = AtomicU8::new(0);

static COPY_STAGE_NARROWED: AtomicU64 = AtomicU64::new(0);
static COPY_INDIRECT_GUARDED: AtomicU64 = AtomicU64::new(0);
static ALL_COMMANDS_CUT: AtomicU64 = AtomicU64::new(0);
static MEM_MERGED: AtomicU64 = AtomicU64::new(0);
static MEM_SUBSUMED_POST: AtomicU64 = AtomicU64::new(0);
static STREAM_NARROWED: AtomicU64 = AtomicU64::new(0);
static VB2_DEDUPED: AtomicU64 = AtomicU64::new(0);
static PENDING_R2R_IMG_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_BARRIER_NARROW_V3` (`1|on|true`, case-insensitive; default OFF).
#[inline]
pub fn enabled_with(val: Option<&str>) -> bool {
    matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Default OFF (`VICTORY_BARRIER_NARROW_V3=1|on|true` enables; runtime, no warm).
#[inline]
pub fn enabled() -> bool {
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    let on = enabled_with(std::env::var("VICTORY_BARRIER_NARROW_V3").ok().as_deref());
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Overrides the switch in unit tests (serialized by `test_guard` where needed).
#[cfg(test)]
pub(crate) fn force(on: bool) {
    ON.store(if on { 2 } else { 1 }, Relaxed);
}

/// Parses a V3 sub-toggle (default ON when V3 is enabled; `0|off|false` disables).
#[inline]
pub(crate) fn sub_enabled_with(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[inline]
fn cached_sub(slot: &AtomicU8, name: &'static str) -> bool {
    match slot.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_sub(slot, name),
    }
}

#[cold]
fn init_sub(slot: &AtomicU8, name: &'static str) -> bool {
    let on = sub_enabled_with(std::env::var(name).ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_BARRIER_NARROW_V3_COPY=0` disables pure COPY/RESOLVE stage narrowing.
#[inline]
pub(crate) fn copy_narrow_enabled() -> bool {
    cached_sub(&SUB_COPY, "VICTORY_BARRIER_NARROW_V3_COPY")
}

/// `VICTORY_BARRIER_NARROW_V3_ALL_CMD=0` disables `ALL_COMMANDS` cutting in `ledger_judge`.
#[inline]
pub(crate) fn all_commands_cut_enabled() -> bool {
    cached_sub(&SUB_ALL_CMD, "VICTORY_BARRIER_NARROW_V3_ALL_CMD")
}

/// `VICTORY_BARRIER_NARROW_V3_VB2=0` disables `BindVertexBuffers2` per-slot dedup.
#[inline]
pub(crate) fn vb2_dedup_enabled() -> bool {
    cached_sub(&SUB_VB2, "VICTORY_BARRIER_NARROW_V3_VB2")
}

#[cfg(test)]
pub(crate) fn force_subs(copy: bool, all_cmd: bool, vb2: bool) {
    SUB_COPY.store(if copy { 2 } else { 1 }, Relaxed);
    SUB_ALL_CMD.store(if all_cmd { 2 } else { 1 }, Relaxed);
    SUB_VB2.store(if vb2 { 2 } else { 1 }, Relaxed);
}

#[inline]
pub(crate) fn note_copy_stage_narrowed() {
    COPY_STAGE_NARROWED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_copy_indirect_guarded() {
    COPY_INDIRECT_GUARDED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_all_commands_cut() {
    ALL_COMMANDS_CUT.fetch_add(1, Relaxed);
}

#[cfg(test)]
#[inline]
pub(crate) fn note_stream_narrowed() {
    STREAM_NARROWED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_vb2_deduped() {
    VB2_DEDUPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_pending_r2r_img_dropped() {
    PENDING_R2R_IMG_DROPPED.fetch_add(1, Relaxed);
}

/// D3D12 access bits that are strictly pure transfer accesses:
/// `COPY_DEST` (0x400), `COPY_SOURCE` (0x800), `RESOLVE_DEST` (0x1000),
/// `RESOLVE_SOURCE` (0x2000).
const PURE_TRANSFER_ACCESS: u32 = 0x400 | 0x800 | 0x1000 | 0x2000;

/// True iff `access` carries only pure transfer access bits (or `NO_ACCESS`
/// `0x8000_0000`). `COMMON` (`0`), `UNORDERED_ACCESS` (`0x10`),
/// `SHADER_RESOURCE` (`0x80`), `CONSTANT_BUFFER` (`0x2`), `STREAM_OUTPUT`
/// (`0x100`), `RT_AS_*`, `INDIRECT_ARGUMENT`, etc. return `false`.
#[inline]
pub(crate) fn is_pure_transfer_access(access: u32) -> bool {
    access == 0x8000_0000 || (access != 0 && (access & !PURE_TRANSFER_ACCESS) == 0)
}

/// Whether a D3D12 Enhanced Barrier batch contains `COPY` (`0x200`) or
/// `RESOLVE` (`0x400`) without `CLEAR_UAV` (`0x8000`) or `COMPUTE_SHADING`
/// (`0x80`) **and** with strictly pure transfer access on that side — the exact
/// batches where V3 may safely drop spurious `COMPUTE_SHADER` widening.
#[inline]
pub(crate) fn batch_has_narrowable_copy(barriers: &[[u32; 4]]) -> bool {
    if !copy_narrow_enabled() {
        return false;
    }
    barriers.iter().any(|&[sb, sa, ab, aa]| {
        let side = |s: u32, a: u32| {
            s & (0x200 | 0x400) != 0
                && s & (0x80 | 0x8000 | 0x1000 | 0x2000 | 0x1) == 0
                && is_pure_transfer_access(a)
        };
        side(sb, ab) || side(sa, aa)
    })
}

/// Narrowed D3D12 sync-to-stage mapping for `VICTORY_BARRIER_NARROW_V3=1`:
/// pure `COPY` (`0x200`) and `RESOLVE` (`0x400`) paired with strictly pure
/// transfer access (`COPY_DEST`/`COPY_SOURCE`/`RESOLVE_DEST`/`RESOLVE_SOURCE`/
/// `NO_ACCESS`) map to `ALL_TRANSFER` instead of `ALL_TRANSFER | COMPUTE_SHADER`.
/// Any shader/common/indirect/RT/AS access, `CLEAR_UAV` (`0x8000`),
/// `COMPUTE_SHADING` (`0x80`), `ALL_SHADING` (`0x1000`),
/// `NON_PIXEL_SHADING` (`0x2000`), RT/AS, `SPLIT`, and unknown bits keep exact
/// legacy behavior.
pub(crate) fn d3d12_sync_to_stage_v3(sync: u32, access: u32) -> S {
    let base = super::record::d3d12_sync_to_stage(sync);
    let has_copy_or_resolve = sync & (0x200 | 0x400) != 0;
    let needs_compute = sync & (0x80 | 0x1000 | 0x2000 | 0x8000) != 0;
    if has_copy_or_resolve
        && !needs_compute
        && base != S::ALL_COMMANDS
        && is_pure_transfer_access(access)
    {
        note_copy_stage_narrowed();
        return base & !S::COMPUTE_SHADER;
    }
    base
}

/// Indirect-argument guard predicate complementing [`d3d12_sync_to_stage_v3`]:
/// whenever a `COPY`/`RESOLVE` barrier carries a write (`TRANSFER_WRITE`,
/// `MEMORY_WRITE`, `SHADER_WRITE`, or `SHADER_STORAGE_WRITE`) and any consumer
/// stage is present, still guard `DRAW_INDIRECT | INDIRECT_COMMAND_READ` so
/// copied indirect argument buffers never race (matching legacy `enhanced.rs`
/// parity without reintroducing a spurious `COMPUTE_SHADER` execution barrier).
#[inline]
pub(crate) fn guards_indirect_v3(src_stage: S, dst_stage: S, src_access: A) -> bool {
    if super::indirect_exact::guards_indirect(src_stage, dst_stage, src_access) {
        return true;
    }
    let copied_write = src_stage.intersects(TRANSFER)
        && src_access.intersects(
            A::TRANSFER_WRITE | A::MEMORY_WRITE | A::SHADER_WRITE | A::SHADER_STORAGE_WRITE,
        );
    if copied_write && !dst_stage.is_empty() {
        note_copy_indirect_guarded();
        true
    } else {
        false
    }
}

const SHADER_STAGES: S = S::from_raw(
    S::COMPUTE_SHADER.as_raw()
        | S::VERTEX_SHADER.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::GEOMETRY_SHADER.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::ALL_GRAPHICS.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw(),
);

/// Strict stage-to-access filter returning `None` for `ALL_COMMANDS`,
/// unmodelled stages, or generic `MEMORY_READ` / `MEMORY_WRITE`.
fn strictly_scoped_access(stages: S, access: A) -> Option<A> {
    if stages.contains(S::ALL_COMMANDS) || access.intersects(A::MEMORY_READ | A::MEMORY_WRITE) {
        return None;
    }
    let exp = expand_stages(stages)?;
    let _ = expand_access(access)?;
    let mut out = access;
    if !exp.contains(S::DRAW_INDIRECT) {
        out &= !A::INDIRECT_COMMAND_READ;
    }
    if !exp.contains(S::INDEX_INPUT) {
        out &= !A::INDEX_READ;
    }
    if !exp.contains(S::VERTEX_ATTRIBUTE_INPUT) {
        out &= !A::VERTEX_ATTRIBUTE_READ;
    }
    if !exp.contains(S::COLOR_ATTACHMENT_OUTPUT) {
        out &= !(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
    }
    if !exp.intersects(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS) {
        out &= !(A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    }
    if !exp.intersects(TRANSFER) {
        out &= !(A::TRANSFER_READ | A::TRANSFER_WRITE);
    }
    if !exp.contains(S::FRAGMENT_SHADER) {
        out &= !A::INPUT_ATTACHMENT_READ;
    }
    if !exp.contains(S::CONDITIONAL_RENDERING_EXT) {
        out &= !A::CONDITIONAL_RENDERING_READ_EXT;
    }
    if !exp.intersects(SHADER_STAGES) {
        out &= !(A::UNIFORM_READ
            | A::SHADER_READ
            | A::SHADER_SAMPLED_READ
            | A::SHADER_STORAGE_READ
            | A::SHADER_WRITE
            | A::SHADER_STORAGE_WRITE);
    }
    if !exp.intersects(S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ACCELERATION_STRUCTURE_COPY_KHR) {
        out &= !A::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    if !exp.intersects(
        SHADER_STAGES | S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ACCELERATION_STRUCTURE_COPY_KHR,
    ) {
        out &= !A::ACCELERATION_STRUCTURE_READ_KHR;
    }
    Some(out)
}

/// Checks whether expanded `a` and `b` match exactly or one strictly covers
/// the other via Vulkan's `SHADER_READ` ⊃ `{SHADER_SAMPLED_READ,
/// SHADER_STORAGE_READ}` and `SHADER_WRITE` ⊃ `{SHADER_STORAGE_WRITE}` rules
/// (even when paired with additional access bits such as `INDIRECT_COMMAND_READ`
/// or `TRANSFER_WRITE`). Never widens via `MEMORY_READ` / `MEMORY_WRITE`.
#[inline]
pub(crate) fn covering_access_v3(a: A, b: A) -> Option<A> {
    if a == b {
        return Some(a);
    }
    if a.intersects(A::MEMORY_READ | A::MEMORY_WRITE)
        || b.intersects(A::MEMORY_READ | A::MEMORY_WRITE)
    {
        return None;
    }
    let (Some(ea), Some(eb)) = (expand_access(a), expand_access(b)) else {
        return None;
    };
    if ea == eb {
        // Prefer the more compact canonical meta flag (`SHADER_READ` / `SHADER_WRITE`).
        return Some(canonical_shader_bits(a | b));
    }
    // Check if `a` strictly covers `b` solely through `SHADER_READ` / `SHADER_WRITE`.
    if ea.contains(eb) && only_shader_meta_diff(a, ea & !eb) {
        return Some(canonical_shader_bits(a));
    }
    if eb.contains(ea) && only_shader_meta_diff(b, eb & !ea) {
        return Some(canonical_shader_bits(b));
    }
    None
}

#[inline]
fn only_shader_meta_diff(sup: A, diff: A) -> bool {
    let mut allowed = A::NONE;
    if sup.contains(A::SHADER_READ) {
        allowed |= A::SHADER_READ | A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ;
    }
    if sup.contains(A::SHADER_WRITE) {
        allowed |= A::SHADER_WRITE | A::SHADER_STORAGE_WRITE;
    }
    (diff & !allowed).is_empty()
}

#[inline]
fn canonical_shader_bits(mut a: A) -> A {
    if a.contains(A::SHADER_READ) {
        a &= !(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ);
    }
    if a.contains(A::SHADER_WRITE) {
        a &= !A::SHADER_STORAGE_WRITE;
    }
    a
}

/// Returns whether two non-`ALL_COMMANDS` `(stage, access)` sides can be
/// unioned without introducing ANY new access bit on ANY existing stage.
/// Allows arbitrary stage overlap (unlike V2's `DRAW_INDIRECT`-only rule) as
/// long as `strictly_scoped_access(full, union) == orig` holds for both sides.
#[inline]
fn can_merge_other_side_v3(sa: S, aa: A, sb: S, ab: A) -> bool {
    if sa.contains(S::ALL_COMMANDS) || sb.contains(S::ALL_COMMANDS) {
        return false;
    }
    let union = aa | ab;
    matches!(
        (
            strictly_scoped_access(sa, union),
            strictly_scoped_access(sb, union),
        ),
        (Some(fa), Some(fb)) if fa == aa && fb == ab
    )
}

#[inline]
pub(crate) fn try_merge_pair_v3(
    a: vk::MemoryBarrier2<'_>,
    b: vk::MemoryBarrier2<'_>,
) -> Option<vk::MemoryBarrier2<'static>> {
    if !a.p_next.is_null() || !b.p_next.is_null() {
        return None;
    }
    if a.src_stage_mask == b.src_stage_mask
        && let Some(src_a) = covering_access_v3(a.src_access_mask, b.src_access_mask)
        && can_merge_other_side_v3(
            a.dst_stage_mask,
            a.dst_access_mask,
            b.dst_stage_mask,
            b.dst_access_mask,
        )
    {
        return Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(a.src_stage_mask)
                .src_access_mask(src_a)
                .dst_stage_mask(a.dst_stage_mask | b.dst_stage_mask)
                .dst_access_mask(a.dst_access_mask | b.dst_access_mask),
        );
    }
    if a.dst_stage_mask == b.dst_stage_mask
        && let Some(dst_a) = covering_access_v3(a.dst_access_mask, b.dst_access_mask)
        && can_merge_other_side_v3(
            a.src_stage_mask,
            a.src_access_mask,
            b.src_stage_mask,
            b.src_access_mask,
        )
    {
        return Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(a.src_stage_mask | b.src_stage_mask)
                .src_access_mask(a.src_access_mask | b.src_access_mask)
                .dst_stage_mask(a.dst_stage_mask)
                .dst_access_mask(dst_a),
        );
    }
    None
}

/// Fast check whether `memory` may benefit from V3 exact-safe merging (so Blood's
/// V2 reducer is bypassed only when a V3 merge opportunity can exist).
#[inline]
pub(crate) fn may_merge_v3(memory: &[vk::MemoryBarrier2<'_>]) -> bool {
    if memory.len() < 2 {
        return false;
    }
    for i in 0..memory.len() {
        for j in (i + 1)..memory.len() {
            if memory[i].src_stage_mask == memory[j].src_stage_mask
                || memory[i].dst_stage_mask == memory[j].dst_stage_mask
            {
                return true;
            }
        }
    }
    false
}

/// Expanded single-witness coverage test for `MemoryBarrier2` (used in
/// post-merge subsumption and `stream_opt::narrow_v3`).
#[inline]
pub(crate) fn mem_covers_expanded(sup: (S, S, A, A), sub: (S, S, A, A)) -> bool {
    let stage_ok = |sup: S, sub: S| {
        sup.contains(sub)
            || (sup.contains(S::ALL_COMMANDS) && expand_stages(sub).is_some())
            || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
    };
    let access_ok = |sup: A, sub: A| {
        sup.contains(sub)
            || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
    };
    stage_ok(sup.0, sub.0)
        && stage_ok(sup.1, sub.1)
        && access_ok(sup.2, sub.2)
        && access_ok(sup.3, sub.3)
}

/// Exact-safe V3 memory barrier merging followed by one subsumption pass if
/// any merge fired. Returns `(merged, subsumed)`.
pub(crate) fn merge_memory_v3(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
) -> (usize, usize) {
    if memory.len() < 2 {
        return (0, 0);
    }
    let before = memory.len();
    let mut i = 0;
    while i < memory.len() {
        let mut j = i + 1;
        while j < memory.len() {
            if let Some(merged) = try_merge_pair_v3(memory[i], memory[j]) {
                memory[i] = merged;
                let _ = memory.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    let merged = before - memory.len();
    if merged != 0 {
        MEM_MERGED.fetch_add(merged as u64, Relaxed);
    }
    let mut subsumed = 0usize;
    if merged != 0 && (2..=super::barrier_tight::MAX_SUBSUME_LEN).contains(&memory.len()) {
        let mut k = 0;
        while k < memory.len() {
            let sub = memory[k];
            if sub.p_next.is_null()
                && (0..memory.len()).any(|j| {
                    j != k
                        && memory[j].p_next.is_null()
                        && mem_covers_expanded(
                            (
                                memory[j].src_stage_mask,
                                memory[j].dst_stage_mask,
                                memory[j].src_access_mask,
                                memory[j].dst_access_mask,
                            ),
                            (
                                sub.src_stage_mask,
                                sub.dst_stage_mask,
                                sub.src_access_mask,
                                sub.dst_access_mask,
                            ),
                        )
                })
            {
                let _ = memory.remove(k);
                subsumed += 1;
            } else {
                k += 1;
            }
        }
        if subsumed != 0 {
            MEM_SUBSUMED_POST.fetch_add(subsumed as u64, Relaxed);
        }
    }
    (merged, subsumed)
}

/// Stats fields exported into `gpu-stats-*.json` via `barrier_tight::fields`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    [
        ("barrier_narrow_v3_copy_stage_narrowed", &COPY_STAGE_NARROWED),
        ("barrier_narrow_v3_copy_indirect_guarded", &COPY_INDIRECT_GUARDED),
        ("barrier_narrow_v3_all_commands_cut", &ALL_COMMANDS_CUT),
        ("barrier_narrow_v3_mem_merged", &MEM_MERGED),
        ("barrier_narrow_v3_mem_subsumed_post", &MEM_SUBSUMED_POST),
        ("barrier_narrow_v3_stream_narrowed", &STREAM_NARROWED),
        ("barrier_narrow_v3_vb2_deduped", &VB2_DEDUPED),
        ("barrier_narrow_v3_pending_r2r_img_dropped", &PENDING_R2R_IMG_DROPPED),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect()
}

#[cfg(test)]
#[path = "barrier_narrow_v3_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "barrier_narrow_v3_fix_tests.rs"]
mod fix_tests;
