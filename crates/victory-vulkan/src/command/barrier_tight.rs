//! `VICTORY_BARRIER_TIGHT=1` (default OFF): additional provably-sound barrier
//! eliminations, exact-safe coalescing, and stage-scope narrowing targeting the
//! dominant costs in `gpu-stats-*.json`:
//!
//! 1. **Cross-stage same-layout pure read-to-read image barrier elision**
//!    ([`is_cross_stage_r2r_image`]): drops plain same-layout
//!    `ImageMemoryBarrier2` entries with no layout change, queue ownership
//!    transfer, or `p_next` chain when both access masks are non-empty,
//!    modelled, and pure read-only (no write bit on either side).
//! 2. **Exact-safe same-source / same-destination `MemoryBarrier2` merging and
//!    extended subsumption** ([`merge_memory_same_side`]): merges two plain
//!    `MemoryBarrier2` entries sharing identical source `(stage, access)` with
//!    disjoint expanded destination stages (or symmetrically sharing identical
//!    destination `(stage, access)` with disjoint expanded source stages) only
//!    when every access bit stays strictly scoped to its original stage mask
//!    (zero false edges, zero access cross-pollution). Also extends subsumption
//!    beyond 64 entries (up to 256) so large batches do not keep duplicates.
//! 3. **Disjoint-stage `BeginTarget` `front` barrier merging**
//!    ([`can_merge_front`]): merges hoisted title barriers (`front`) with the
//!    pass's attachment transitions into a single `vkCmdPipelineBarrier2` when
//!    no `front` barrier can observe a stage logically at or after any
//!    attachment transition's destination stage.
//! 4. **Deferred `CopyMemory` pre/post batching** (`copy_memory::record_run_into`):
//!    routes `CopyMemory`'s `pre` and `post` barriers through `PendingBarriers`
//!    so consecutive barriers around a copy run collapse into one call instead
//!    of emitting back-to-back `vkCmdPipelineBarrier2` calls.
//! 5. **Exact `TargetWriter` scopes** (`staging/submit.rs`, `detile/{serial,batch}.rs`,
//!    `image_rows.rs`): replaces `TargetWriter::ALL` (`ALL_COMMANDS`, 77% of all
//!    drain calls in `blood-v4-main`) with the actual writer stage
//!    (`TRANSFER` / `COMPUTE`).
//! 6. **Scoped compute UAV range elision** ([`is_scoped_compute_barrier`]):
//!    lets `VICTORY_BARRIER_RANGES` judge compute-only `MemoryScoped` barriers
//!    (e.g. enhanced D3D12 UAV-to-UAV barriers) rather than only generic
//!    `Barrier::Memory`.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use super::Barrier;
use crate::frame_graph::stages::{TRANSFER, expand_access, expand_stages, logically_later};
use crate::target_layout::TargetWriter;

static R2R_IMG_DROPPED: AtomicU64 = AtomicU64::new(0);
static MEM_MERGED: AtomicU64 = AtomicU64::new(0);
static MEM_SUBSUMED: AtomicU64 = AtomicU64::new(0);
static FRONT_MERGED: AtomicU64 = AtomicU64::new(0);
static COPY_MERGED: AtomicU64 = AtomicU64::new(0);
static WRITER_NARROWED: AtomicU64 = AtomicU64::new(0);
static SCOPED_RANGES_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Default ON (`VICTORY_BARRIER_TIGHT=0|off|false` disables).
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
    let on = std::env::var("VICTORY_BARRIER_TIGHT")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub fn note_r2r_img_dropped(n: usize) {
    if n != 0 {
        R2R_IMG_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub fn note_front_merged() {
    FRONT_MERGED.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_copy_merged() {
    COPY_MERGED.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_writer_narrowed() {
    WRITER_NARROWED.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_scoped_ranges_dropped(n: usize) {
    if n != 0 {
        SCOPED_RANGES_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

/// Sets `image`'s tracked layout and writer, narrowing `TargetWriter::ALL` to
/// `exact` when `VICTORY_BARRIER_TIGHT=1` is active.
#[inline]
pub(crate) fn set_image_writer(image: vk::Image, layout: vk::ImageLayout, exact: TargetWriter) {
    if enabled() {
        note_writer_narrowed();
        crate::target_layout::set_writer(image, layout, exact);
    } else {
        crate::target_layout::set(image, layout);
    }
}

/// Pure read-to-read same-layout `ImageMemoryBarrier2` check (including
/// cross-stage reads). Never drops layout transitions, queue family ownership
/// transfers, `p_next` chains, empty/execution-only masks, unmodelled access
/// bits, or any barrier carrying a write bit on either side.
#[inline]
pub(crate) fn is_cross_stage_r2r_image(img: &vk::ImageMemoryBarrier2<'_>) -> bool {
    if !img.p_next.is_null()
        || img.old_layout != img.new_layout
        || img.src_queue_family_index != img.dst_queue_family_index
        || img.src_stage_mask.is_empty()
        || img.dst_stage_mask.is_empty()
        || img.src_access_mask.is_empty()
        || img.dst_access_mask.is_empty()
    {
        return false;
    }
    matches!(
        (expand_access(img.src_access_mask), expand_access(img.dst_access_mask)),
        (Some(sa), Some(da))
            if !sa.intersects(super::ALL_WRITES) && !da.intersects(super::ALL_WRITES)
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

/// Strict stage-to-access filter: unlike `compatible_access`, returns `None`
/// for `ALL_COMMANDS`, unmodelled stages, or generic `MEMORY_READ` /
/// `MEMORY_WRITE` bits so exact-merge checks never hide cross-stage widening.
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

#[inline]
fn can_merge_same_src(a: &vk::MemoryBarrier2<'_>, b: &vk::MemoryBarrier2<'_>) -> bool {
    if !a.p_next.is_null()
        || !b.p_next.is_null()
        || a.src_stage_mask != b.src_stage_mask
        || a.src_access_mask != b.src_access_mask
        || a.dst_stage_mask.contains(S::ALL_COMMANDS)
        || b.dst_stage_mask.contains(S::ALL_COMMANDS)
    {
        return false;
    }
    let (Some(da), Some(db)) = (expand_stages(a.dst_stage_mask), expand_stages(b.dst_stage_mask))
    else {
        return false;
    };
    if da.intersects(db) {
        return false;
    }
    let union = a.dst_access_mask | b.dst_access_mask;
    matches!(
        (
            strictly_scoped_access(a.dst_stage_mask, union),
            strictly_scoped_access(b.dst_stage_mask, union),
        ),
        (Some(fa), Some(fb)) if fa == a.dst_access_mask && fb == b.dst_access_mask
    )
}

#[inline]
fn can_merge_same_dst(a: &vk::MemoryBarrier2<'_>, b: &vk::MemoryBarrier2<'_>) -> bool {
    if !a.p_next.is_null()
        || !b.p_next.is_null()
        || a.dst_stage_mask != b.dst_stage_mask
        || a.dst_access_mask != b.dst_access_mask
        || a.src_stage_mask.contains(S::ALL_COMMANDS)
        || b.src_stage_mask.contains(S::ALL_COMMANDS)
    {
        return false;
    }
    let (Some(sa), Some(sb)) = (expand_stages(a.src_stage_mask), expand_stages(b.src_stage_mask))
    else {
        return false;
    };
    if sa.intersects(sb) {
        return false;
    }
    let union = a.src_access_mask | b.src_access_mask;
    matches!(
        (
            strictly_scoped_access(a.src_stage_mask, union),
            strictly_scoped_access(b.src_stage_mask, union),
        ),
        (Some(fa), Some(fb)) if fa == a.src_access_mask && fb == b.src_access_mask
    )
}

/// Exact-safe same-source / same-destination merging of `MemoryBarrier2`
/// entries (e.g. clamp `POST` `CS -> DRAW_INDIRECT (INDIRECT_COMMAND_READ)`
/// with a title `CS -> CS (SHADER_READ | SHADER_WRITE)`). Returns count merged.
pub(crate) fn merge_memory_same_side(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
) -> usize {
    if memory.len() < 2 {
        return 0;
    }
    let before = memory.len();
    let mut i = 0;
    while i < memory.len() {
        let mut j = i + 1;
        while j < memory.len() {
            if can_merge_same_src(&memory[i], &memory[j]) {
                let dst_s = memory[i].dst_stage_mask | memory[j].dst_stage_mask;
                let dst_a = memory[i].dst_access_mask | memory[j].dst_access_mask;
                memory[i] = memory[i].dst_stage_mask(dst_s).dst_access_mask(dst_a);
                let _ = memory.remove(j);
            } else if can_merge_same_dst(&memory[i], &memory[j]) {
                let src_s = memory[i].src_stage_mask | memory[j].src_stage_mask;
                let src_a = memory[i].src_access_mask | memory[j].src_access_mask;
                memory[i] = memory[i].src_stage_mask(src_s).src_access_mask(src_a);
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

/// Extended subsumption bound under `VICTORY_BARRIER_TIGHT=1`.
pub(crate) const MAX_SUBSUME_LEN: usize = 256;

#[inline]
pub(crate) fn note_mem_subsumed(n: usize) {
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

/// Whether `BeginTarget`'s hoisted `front` barriers may be emitted in the same
/// `vkCmdPipelineBarrier2` as its attachment transitions `opens`.
///
/// Always `true` when every attachment transition has `src == NONE` (existing
/// rule). Otherwise, requires every `front` entry to be a `MemoryScoped`
/// barrier whose expanded `src_stage` is strictly disjoint from
/// `logically_later(open.dst_stage)` for every attachment transition (and
/// neither side carries `ALL_COMMANDS` or unmodelled stage bits).
pub(crate) fn can_merge_front(opens: &[Barrier], front: &[Barrier]) -> bool {
    if front.is_empty() {
        return false;
    }
    if opens
        .iter()
        .all(|b| matches!(b, Barrier::Image { src, .. } if src.is_empty()))
    {
        return true;
    }
    let mut forbidden = S::NONE;
    for b in opens {
        let Barrier::Image { src, dst, .. } = *b else {
            return false;
        };
        if src.contains(S::ALL_COMMANDS) || dst.contains(S::ALL_COMMANDS) {
            return false;
        }
        let Some(ed) = expand_stages(dst) else {
            return false;
        };
        forbidden |= logically_later(ed);
    }
    for b in front {
        let Barrier::MemoryScoped { src_stage, dst_stage, .. } = *b else {
            return false;
        };
        if src_stage.contains(S::ALL_COMMANDS) || dst_stage.contains(S::ALL_COMMANDS) {
            return false;
        }
        let Some(es) = expand_stages(src_stage) else {
            return false;
        };
        if es.intersects(forbidden) {
            return false;
        }
    }
    true
}

/// Whether `b` is a compute-only `MemoryScoped` barrier suitable for
/// disjoint-range elision by `barrier_ranges` (allows `COMPUTE_SHADER` on
/// `src_stage` and `COMPUTE_SHADER | DRAW_INDIRECT` on `dst_stage`, since
/// `Access::reads` already includes indirect dispatch argument records).
#[inline]
pub(crate) fn is_scoped_compute_barrier(b: &Barrier) -> bool {
    let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = *b else {
        return false;
    };
    if src_stage.is_empty() || dst_stage.is_empty() {
        return false;
    }
    if src_stage.contains(S::ALL_COMMANDS) || dst_stage.contains(S::ALL_COMMANDS) {
        return false;
    }
    let allowed_src = S::COMPUTE_SHADER;
    let allowed_dst = S::COMPUTE_SHADER | S::DRAW_INDIRECT;
    !src_stage.intersects(!allowed_src)
        && !dst_stage.intersects(!allowed_dst)
        && expand_stages(src_stage).is_some()
        && expand_stages(dst_stage).is_some()
        && expand_access(src_access).is_some()
        && expand_access(dst_access).is_some()
}

/// Stats fields exported into `gpu-stats-*.json` via `barrier_census::fields`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = [
        ("barrier_tight_r2r_img_dropped", &R2R_IMG_DROPPED),
        ("barrier_tight_mem_merged", &MEM_MERGED),
        ("barrier_tight_mem_subsumed", &MEM_SUBSUMED),
        ("barrier_tight_front_merged", &FRONT_MERGED),
        ("barrier_tight_copy_merged", &COPY_MERGED),
        ("barrier_tight_writer_narrowed", &WRITER_NARROWED),
        ("barrier_tight_scoped_ranges_dropped", &SCOPED_RANGES_DROPPED),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect();
    out.extend(super::barrier_tight_v2::fields());
    out.extend(super::record_slim_v2::fields());
    out.extend(super::barrier_narrow_v3::fields());
    out
}

#[cfg(test)]
#[path = "barrier_tight_tests.rs"]
mod tests;
