//! `VICTORY_BARRIER_TIGHT_V2=1` (default OFF, runtime, no warm): fixes the six
//! barrier-reduction paths that fired zero times in live GTA 6 (`r200-rt-all`).
//!
//! Root causes in `r200-rt-all` (235.3 barriers/frame):
//! 1. `barrier_tight_r2r_img_dropped = 0`: the 500,817 `same_layout` image
//!    barriers are collapsed attachment transitions carrying write bits, while
//!    the 1,229,354 `barrier_ask_read_to_read` entries are D3D12 Enhanced
//!    Barriers (`Barrier::MemoryScoped`, never `Barrier::Image`) with 91.5%
//!    (`1,125,052`) kept as `r2r_kept_zero_sync` because `SYNC_NONE` filtering
//!    was default-OFF.
//! 2. `barrier_tight_mem_merged = 0`: `merge_memory_same_side` compared raw
//!    `src_access_mask`/`dst_access_mask` bits (`SHADER_STORAGE_WRITE` from
//!    `indirect_clamp::POST` != `SHADER_WRITE` from `enhanced.rs`) and rejected
//!    pairs whose `dst_stage` overlapped on `DRAW_INDIRECT` (added to nearly
//!    every write barrier by `guards_indirect`).
//! 3. `barrier_tight_mem_subsumed = 0`: 95% of `vkCmdPipelineBarrier2` calls
//!    carried only 1 memory barrier (3.62M entries / 3.44M calls) because
//!    `PendingBarriers` flushed on every non-pure-state command (including
//!    `WriteTimestamp`).
//! 4. `barrier_tight_copy_merged = 0`: `Command::CopyMemory` never executed in
//!    `r200-rt-all`, while `CopyImageToBuffer` (6,977 readbacks) bypassed
//!    `PendingBarriers` completely.
//! 5. `barrier_tight_scoped_ranges_dropped = 0`: `VICTORY_BARRIER_RANGES` was
//!    default-OFF so `plan_for` returned `None` on every stream and
//!    `dispatch_access` never ran.
//! 6. `indirect.clamp_post_{coalesced,elided,merged} = 0` despite
//!    `clamp_post_deferred = 564,420`: `emit_pre_barrier` flushed `pending`
//!    even when `pre == None`, `take_lazy_post` fired immediately with empty
//!    `pending`/`front`, and `BeginTarget` passed `merged = false` even when
//!    `record_begin_target_prepared` merged `front` (`[POST]`) into the
//!    attachment-open barrier.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use super::Barrier;
use crate::frame_graph::stages::{TRANSFER, expand_access, expand_stages};
use crate::stream::Command;

static SYNC_NONE_DROPPED: AtomicU64 = AtomicU64::new(0);
static MEM_MERGED: AtomicU64 = AtomicU64::new(0);
static MEM_SUBSUMED: AtomicU64 = AtomicU64::new(0);
static R2R_IMG_DROPPED: AtomicU64 = AtomicU64::new(0);
static TIMESTAMP_KEPT_PENDING: AtomicU64 = AtomicU64::new(0);
static COPY_MERGED: AtomicU64 = AtomicU64::new(0);
static SCOPED_RANGES_DROPPED: AtomicU64 = AtomicU64::new(0);
static CLAMP_PRE_HELD_PENDING: AtomicU64 = AtomicU64::new(0);

/// Default ON (`VICTORY_BARRIER_TIGHT_V2=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !matches!(
        std::env::var("VICTORY_BARRIER_TIGHT_V2").ok().as_deref().map(str::trim),
        Some("0" | "off" | "false")
    );
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub fn note_sync_none_dropped(n: u64) {
    if n != 0 {
        SYNC_NONE_DROPPED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub fn note_mem_subsumed(n: usize) {
    if n != 0 {
        MEM_SUBSUMED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub(crate) fn note_mem_merged(n: usize) {
    if n != 0 {
        MEM_MERGED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub fn note_r2r_img_dropped(n: usize) {
    if n != 0 {
        R2R_IMG_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub fn note_timestamp_kept_pending() {
    TIMESTAMP_KEPT_PENDING.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_copy_merged() {
    COPY_MERGED.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_scoped_ranges_dropped(n: usize) {
    if n != 0 {
        SCOPED_RANGES_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub fn note_clamp_pre_held_pending() {
    CLAMP_PRE_HELD_PENDING.fetch_add(1, Relaxed);
}

/// Whether `command` may stay behind an unflushed `PendingBarriers` batch
/// without flushing it: pure state commands plus `WriteTimestamp` (which only
/// writes a query slot and never reads/writes title buffer or image memory).
#[inline]
pub(crate) fn is_non_flushing_state(command: &Command) -> bool {
    crate::stream_opt::is_pure_state(command) || matches!(command, Command::WriteTimestamp { .. })
}

/// Whether a pending barrier `b` has zero interaction with `indirect_clamp::gpu`
/// (which only runs a compute storage read of title args + storage write of its
/// private scratch ring). Keeping such a barrier in `pending` across a clamp
/// pass whose `pre == None` lets `clamp.POST` merge directly into it.
#[inline]
pub(crate) fn can_hold_across_clamp(b: &Barrier) -> bool {
    match *b {
        Barrier::Image { .. } => true,
        Barrier::Memory { .. } => false,
        Barrier::MemoryScoped { src_stage, dst_stage, .. } => {
            !crate::indirect_clamp::covers_clamp_read(b)
                && !src_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS)
                && !dst_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS)
        }
    }
}

/// Whether `b` is a same-layout pure read-to-read image barrier (no layout
/// change, no queue transfer, no writes on either side) that adds no memory
/// ordering between compute dispatches.
#[inline]
pub(crate) fn is_droppable_r2r_image_barrier(b: &Barrier) -> bool {
    let Barrier::Image {
        from,
        to,
        src,
        dst,
        src_access,
        dst_access,
        ..
    } = *b
    else {
        return false;
    };
    if from != to || src.is_empty() || dst.is_empty() || src_access.is_empty() || dst_access.is_empty() {
        return false;
    }
    matches!(
        (expand_access(src_access), expand_access(dst_access)),
        (Some(sa), Some(da)) if !sa.intersects(super::ALL_WRITES) && !da.intersects(super::ALL_WRITES)
    )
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

/// Strict stage-to-access filter matching `barrier_tight::strictly_scoped_access`,
/// returning `None` for `ALL_COMMANDS`, unmodelled stages, or generic
/// `MEMORY_READ` / `MEMORY_WRITE`.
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
    Some(out)
}

/// Checks whether expanded `a` and `b` represent the exact same access set
/// (or one strictly covers the other with the returned covering mask).
/// Fixes `barrier_tight`'s raw-equality bug where `SHADER_WRITE` (from
/// `enhanced.rs`) failed to match `SHADER_STORAGE_WRITE` (from
/// `indirect_clamp::POST`).
#[inline]
fn covering_access_for_merge(a: A, b: A, slim_v2: bool) -> Option<A> {
    if a == b {
        return Some(a);
    }
    let (Some(ea), Some(eb)) = (expand_access(a), expand_access(b)) else {
        return None;
    };
    if ea == eb {
        return Some(a | b);
    }
    // Allow exact-safe upgrade only when the narrower mask is a strict subset
    // of the wider mask AND the wider mask is strictly narrower than MEMORY_*
    // (or identical on the shared side).
    if ea.contains(eb) && (a == A::SHADER_WRITE && b == A::SHADER_STORAGE_WRITE) {
        return Some(a);
    }
    if eb.contains(ea) && (b == A::SHADER_WRITE && a == A::SHADER_STORAGE_WRITE) {
        return Some(b);
    }
    if slim_v2 {
        let is_sub_read = |x: A| {
            !x.is_empty()
                && (x & !(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ)).is_empty()
        };
        if a == A::SHADER_READ && is_sub_read(b) {
            super::record_slim_v2::note_mem_read_merged(1);
            return Some(a);
        }
        if b == A::SHADER_READ && is_sub_read(a) {
            super::record_slim_v2::note_mem_read_merged(1);
            return Some(b);
        }
    }
    None
}

/// Exact-safe check allowing two entries with identical expanded stages on one
/// side and disjoint (or `DRAW_INDIRECT`-only shared with `INDIRECT_COMMAND_READ`
/// on both sides) expanded stages on the other side to merge with zero false
/// edges and zero access cross-pollution.
#[inline]
fn can_merge_other_side(
    sa: S,
    aa: A,
    sb: S,
    ab: A,
) -> bool {
    if sa.contains(S::ALL_COMMANDS) || sb.contains(S::ALL_COMMANDS) {
        return false;
    }
    let (Some(ea), Some(eb)) = (expand_stages(sa), expand_stages(sb)) else {
        return false;
    };
    let shared = ea & eb;
    if !shared.is_empty() {
        // `guards_indirect` in `enhanced.rs` adds `DRAW_INDIRECT` +
        // `INDIRECT_COMMAND_READ` to nearly every write barrier. Only allow
        // overlap on `DRAW_INDIRECT` when both sides carry identical
        // `DRAW_INDIRECT`-scoped accesses (`INDIRECT_COMMAND_READ`).
        if shared != S::DRAW_INDIRECT {
            return false;
        }
        let (Some(sha), Some(shb)) = (
            strictly_scoped_access(shared, aa),
            strictly_scoped_access(shared, ab),
        ) else {
            return false;
        };
        if sha != shb || sha != A::INDIRECT_COMMAND_READ {
            return false;
        }
    }
    let only_a = ea & !eb;
    let only_b = eb & !ea;
    let union = aa | ab;
    let check_side = |full: S, only: S, orig: A| -> bool {
        if only.is_empty() {
            return true;
        }
        matches!(strictly_scoped_access(full, union), Some(f) if f == orig)
    };
    // When `shared` is `DRAW_INDIRECT`, `INDIRECT_COMMAND_READ` is already in
    // both `aa` and `ab`, so check exact non-pollution on both full sides.
    check_side(sa, only_a, aa) && check_side(sb, only_b, ab)
}

#[inline]
fn try_merge_pair(
    a: vk::MemoryBarrier2<'_>,
    b: vk::MemoryBarrier2<'_>,
    slim_v2: bool,
) -> Option<vk::MemoryBarrier2<'static>> {
    if !a.p_next.is_null() || !b.p_next.is_null() {
        return None;
    }
    // Same source stage, matching/upgradeable source access (fixes `SHADER_WRITE`
    // vs `SHADER_STORAGE_WRITE` so `indirect_clamp::POST` merges with `enhanced.rs`
    // `CS -> CS` barriers!).
    if a.src_stage_mask == b.src_stage_mask
        && let Some(src_a) = covering_access_for_merge(a.src_access_mask, b.src_access_mask, slim_v2)
        && can_merge_other_side(a.dst_stage_mask, a.dst_access_mask, b.dst_stage_mask, b.dst_access_mask)
    {
        return Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(a.src_stage_mask)
                .src_access_mask(src_a)
                .dst_stage_mask(a.dst_stage_mask | b.dst_stage_mask)
                .dst_access_mask(a.dst_access_mask | b.dst_access_mask),
        );
    }
    // Symmetric same-destination merge.
    if a.dst_stage_mask == b.dst_stage_mask
        && let Some(dst_a) = covering_access_for_merge(a.dst_access_mask, b.dst_access_mask, slim_v2)
        && can_merge_other_side(a.src_stage_mask, a.src_access_mask, b.src_stage_mask, b.src_access_mask)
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

/// V2 exact-safe same-source / same-destination `MemoryBarrier2` merge.
/// Handles:
/// - `SHADER_WRITE` vs `SHADER_STORAGE_WRITE` (`enhanced.rs` + `indirect_clamp::POST`).
/// - Under `VICTORY_RECORD_SLIM_V2=1`: `SHADER_READ` vs `SHADER_SAMPLED_READ` / `SHADER_STORAGE_READ`.
/// - Shared `DRAW_INDIRECT` stage with identical `INDIRECT_COMMAND_READ`
///   (`guards_indirect` widening across title write barriers).
///
/// Returns count merged.
pub(crate) fn merge_memory_same_side_v2(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
) -> usize {
    merge_memory_same_side_v2_with(memory, super::record_slim_v2::enabled())
}

pub(crate) fn merge_memory_same_side_v2_with(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    slim_v2: bool,
) -> usize {
    if memory.len() < 2 {
        return 0;
    }
    let before = memory.len();
    let mut i = 0;
    while i < memory.len() {
        let mut j = i + 1;
        while j < memory.len() {
            if let Some(merged) = try_merge_pair(memory[i], memory[j], slim_v2) {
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
    merged
}

/// Stats fields exported into `gpu-stats-*.json` via `barrier_tight::fields`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    [
        ("barrier_tight_v2_sync_none_dropped", &SYNC_NONE_DROPPED),
        ("barrier_tight_v2_mem_merged", &MEM_MERGED),
        ("barrier_tight_v2_mem_subsumed", &MEM_SUBSUMED),
        ("barrier_tight_v2_r2r_img_dropped", &R2R_IMG_DROPPED),
        ("barrier_tight_v2_timestamp_kept_pending", &TIMESTAMP_KEPT_PENDING),
        ("barrier_tight_v2_copy_merged", &COPY_MERGED),
        ("barrier_tight_v2_scoped_ranges_dropped", &SCOPED_RANGES_DROPPED),
        ("barrier_tight_v2_clamp_pre_held_pending", &CLAMP_PRE_HELD_PENDING),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect()
}

#[cfg(test)]
#[path = "barrier_tight_v2_tests.rs"]
mod tests;
