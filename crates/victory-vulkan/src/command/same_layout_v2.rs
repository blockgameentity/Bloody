//! `VICTORY_BARRIER_SAME_LAYOUT_V2=1` (default OFF, runtime, no warm):
//! eliminates redundant `same_layout` `ImageMemoryBarrier2` entries and
//! `image_only` `vkCmdPipelineBarrier2` calls under `VICTORY_ATTACHMENTS_GENERAL`.
//!
//! Root causes in `r200-w1-rt-clean` / `r200-w2-main` (`1.44M` `same_layout`
//! entries, `546k` `image_only` calls, only `77k` dropped / `542k` folded):
//! 1. `attach_general::rewrite` in `command/record.rs` converts
//!    `COLOR_ATTACHMENT_OPTIMAL` / `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` to
//!    `GENERAL` *after* `same_layout_images`, `dedup_same_layout_images`, and
//!    `fold_same_layout` already ran.
//! 2. `fold_same_layout` skips every single-entry batch (`images.len() < 2`),
//!    and its `is_attachment` check tests `old_layout == *_ATTACHMENT_OPTIMAL`,
//!    which is dead after `attach_general::rewrite` overwrites `old_layout` to
//!    `GENERAL`. Every 1-color + 1-depth pass close and every lone color/depth
//!    pass therefore survived as `ImageMemoryBarrier2` entries.
//! 3. `record.rs` never re-ran `dedup_same_layout_images` after rewrite, never
//!    re-ran `same_layout_images` after post-rewrite folding, and did not fold
//!    plain same-layout barriers when `attach_general::rewrite` returned `false`.
//! 4. `begin_target_barriers` always emitted an open barrier for every reused
//!    target even when `OpenPass::close_barriers()` (which already orders
//!    attachment writes to `ALL_GRAPHICS | COMPUTE_SHADER | ALL_TRANSFER` with
//!    full attachment access) had already flushed with no intervening write, or
//!    when a flushed global `MemoryBarrier2` already covered the exact scope.
//!
//! All rules here are strictly sound:
//! - Layout transitions (`old_layout != new_layout`), queue ownership transfers,
//!   and `p_next` chains are never dropped or folded.
//! - Plain same-layout attachment barriers fold into one `MemoryBarrier2`
//!   unioning their stage/access masks (restoring `reduce.rs`'s intended rule).
//! - Plain same-layout non-attachment barriers lower individually to exact
//!   `MemoryBarrier2` entries so `globals` / `reduce_memory_barriers` can merge
//!   or subsume them without cross-barrier widening.
//! - `OpenTracker` only drops a `BeginTarget` open barrier when every required
//!   `(src_stage, src_access -> dst_stage, dst_access)` dependency was already
//!   established by a flushed close barrier or flushed global memory barrier in
//!   the *same* command buffer with no intervening conflicting write.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use crate::frame_graph::stages::{expand_access, expand_stages, logically_earlier, logically_later};
pub(crate) use super::same_layout_open::OpenTracker;

static ON: AtomicU8 = AtomicU8::new(0);

static ATTACH_FOLDED: AtomicU64 = AtomicU64::new(0);
static LONE_FOLDED: AtomicU64 = AtomicU64::new(0);
static NON_ATTACH_FOLDED: AtomicU64 = AtomicU64::new(0);
static DROPPED_AFTER_REWRITE: AtomicU64 = AtomicU64::new(0);
static DEDUPED_AFTER_REWRITE: AtomicU64 = AtomicU64::new(0);
static OPEN_ELIDED: AtomicU64 = AtomicU64::new(0);
static OPEN_NARROWED_MEM: AtomicU64 = AtomicU64::new(0);
static IMAGE_ONLY_AVOIDED: AtomicU64 = AtomicU64::new(0);
static CALLS_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Default OFF (`VICTORY_BARRIER_SAME_LAYOUT_V2=1|on|true` or
/// `VICTORY_RECORD_SLIM_V2=1|on|true` enables; no warm).
#[inline]
pub fn enabled() -> bool {
    if super::record_slim_v2::enabled() {
        return true;
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    let on = std::env::var("VICTORY_BARRIER_SAME_LAYOUT_V2")
        .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Overrides the switch in unit tests (one process/state per test).
#[cfg(test)]
pub(crate) fn force(on: bool) {
    ON.store(if on { 2 } else { 1 }, Relaxed);
}

#[inline]
fn is_plain_same_layout(img: &vk::ImageMemoryBarrier2<'_>) -> bool {
    img.p_next.is_null()
        && img.old_layout == img.new_layout
        && img.src_queue_family_index == img.dst_queue_family_index
}

#[inline]
pub(super) fn is_attachment_layout(l: L) -> bool {
    matches!(
        l,
        L::COLOR_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    )
}

#[inline]
fn stage_covers(sup: S, sub: S) -> bool {
    sup.contains(sub)
        || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
}

#[inline]
fn access_covers(sup: A, sub: A) -> bool {
    sup.contains(sub)
        || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn mem_covers(
    sup_s: S,
    sup_d: S,
    sup_sa: A,
    sup_da: A,
    sub_s: S,
    sub_d: S,
    sub_sa: A,
    sub_da: A,
) -> bool {
    if sub_sa.is_empty() && sub_da.is_empty() {
        matches!(
            (expand_stages(sup_s), expand_stages(sup_d), expand_stages(sub_s), expand_stages(sub_d)),
            (Some(ms), Some(md), Some(is), Some(id))
                if logically_earlier(ms).contains(is) && logically_later(md).contains(id)
        )
    } else {
        stage_covers(sup_s, sub_s)
            && stage_covers(sup_d, sub_d)
            && access_covers(sup_sa, sub_sa)
            && access_covers(sup_da, sub_da)
    }
}

/// Runs post-`attach_general::rewrite` reduction and folding on `(memory, images)`.
/// `was_att` marks entries whose original pre-rewrite layout used an attachment
/// layout (`COLOR_ATTACHMENT_OPTIMAL` or `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`).
/// Returns `(dropped, folded, folded_all)`.
pub(super) fn fold_after_rewrite(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    images: &mut SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
    was_att: &[bool],
) -> (usize, usize, bool) {
    if images.is_empty() {
        return (0, 0, false);
    }
    let was_image_only = memory.is_empty();
    let initial_images = images.len();

    // Step 1: drop plain same-layout entries that are no-ops, R2R, or covered by `memory`,
    // keeping `att` aligned with surviving entries.
    let drop_r2r = super::record::drop_r2r_enabled();
    let tight = super::barrier_tight::enabled();
    let mut kept_images: SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]> = SmallVec::new();
    let mut kept_att: SmallVec<[bool; 4]> = SmallVec::new();
    let mut dropped = 0usize;
    for (idx, &img) in images.iter().enumerate() {
        let is_att = was_att.get(idx).copied().unwrap_or(false);
        if !is_plain_same_layout(&img) {
            kept_images.push(img);
            kept_att.push(is_att);
            continue;
        }
        if img.src_stage_mask.is_empty()
            && img.dst_stage_mask.is_empty()
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
        {
            dropped += 1;
            continue;
        }
        if img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty())
        {
            dropped += 1;
            continue;
        }
        if tight && super::barrier_tight::is_cross_stage_r2r_image(&img) {
            super::barrier_tight::note_r2r_img_dropped(1);
            if super::barrier_tight_v2::enabled() {
                super::barrier_tight_v2::note_r2r_img_dropped(1);
            }
            dropped += 1;
            continue;
        }
        if drop_r2r
            && !img.src_access_mask.is_empty()
            && !img.dst_access_mask.is_empty()
            && stage_covers(img.src_stage_mask, img.dst_stage_mask)
            && matches!(
                (expand_access(img.src_access_mask), expand_access(img.dst_access_mask)),
                (Some(sa), Some(da))
                    if !sa.intersects(super::ALL_WRITES) && !da.intersects(super::ALL_WRITES)
            )
        {
            dropped += 1;
            continue;
        }
        let covered = memory.iter().any(|m| {
            m.p_next.is_null()
                && mem_covers(
                    m.src_stage_mask,
                    m.dst_stage_mask,
                    m.src_access_mask,
                    m.dst_access_mask,
                    img.src_stage_mask,
                    img.dst_stage_mask,
                    img.src_access_mask,
                    img.dst_access_mask,
                )
        });
        if covered {
            dropped += 1;
            continue;
        }
        kept_images.push(img);
        kept_att.push(is_att);
    }
    *images = kept_images;
    if dropped > 0 {
        DROPPED_AFTER_REWRITE.fetch_add(dropped as u64, Relaxed);
    }

    // Step 2: fold all plain same-layout attachment entries (1, 2, or N — including mixed
    // color+depth) into one `MemoryBarrier2`, and lower any remaining plain same-layout
    // non-attachment entry individually with exact masks.
    let pre_mem_len = memory.len();
    let mut att_src_s = S::NONE;
    let mut att_dst_s = S::NONE;
    let mut att_src_a = A::NONE;
    let mut att_dst_a = A::NONE;
    let mut att_count = 0usize;
    let mut non_att_count = 0usize;
    let mut out_images: SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]> = SmallVec::new();

    for (idx, &img) in images.iter().enumerate() {
        if !is_plain_same_layout(&img) {
            out_images.push(img);
            continue;
        }
        let is_att = kept_att.get(idx).copied().unwrap_or(false)
            || is_attachment_layout(img.old_layout);
        if is_att {
            att_src_s |= img.src_stage_mask;
            att_dst_s |= img.dst_stage_mask;
            att_src_a |= img.src_access_mask;
            att_dst_a |= img.dst_access_mask;
            att_count += 1;
        } else {
            memory.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(img.src_stage_mask)
                    .dst_stage_mask(img.dst_stage_mask)
                    .src_access_mask(img.src_access_mask)
                    .dst_access_mask(img.dst_access_mask),
            );
            non_att_count += 1;
        }
    }
    if att_count > 0 {
        memory.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(att_src_s)
                .dst_stage_mask(att_dst_s)
                .src_access_mask(att_src_a)
                .dst_access_mask(att_dst_a),
        );
    }
    *images = out_images;

    let folded = att_count + non_att_count;
    if att_count > 0 {
        ATTACH_FOLDED.fetch_add(att_count as u64, Relaxed);
    }
    if non_att_count > 0 {
        NON_ATTACH_FOLDED.fetch_add(non_att_count as u64, Relaxed);
    }
    if initial_images == 1 && folded == 1 {
        LONE_FOLDED.fetch_add(1, Relaxed);
    }

    let folded_all = folded > 0
        && memory[pre_mem_len..].iter().any(|m| {
            m.src_stage_mask.contains(S::ALL_COMMANDS)
                && m.dst_stage_mask.contains(S::ALL_COMMANDS)
        });

    // Step 3: coalesce/subsume the resulting memory barriers and re-check remaining images.
    if !super::record_slim_v2::enabled() {
        super::reduce::globals(memory);
    }
    if memory.len() >= 2 {
        super::record::reduce_memory_barriers_pub(memory);
    }
    if !images.is_empty() {
        let extra = super::reduce::same_layout_images(memory, images);
        if extra > 0 {
            dropped += extra;
            DROPPED_AFTER_REWRITE.fetch_add(extra as u64, Relaxed);
        }
        let deduped = super::record::dedup_same_layout_images_pub(images);
        if deduped > 0 {
            dropped += deduped;
            DEDUPED_AFTER_REWRITE.fetch_add(deduped as u64, Relaxed);
        }
    }
    if was_image_only && images.is_empty() && !memory.is_empty() {
        IMAGE_ONLY_AVOIDED.fetch_add(1, Relaxed);
    }
    if memory.is_empty() && images.is_empty() {
        CALLS_DROPPED.fetch_add(1, Relaxed);
    }
    (dropped, folded, folded_all)
}

/// Single-pass `CommandBuffer::barrier` reduction, `attach_general` rewrite,
/// and folding pipeline for `VICTORY_RECORD_SLIM_V2=1`.
///
/// Eliminates the duplicate pre-rewrite image reduction/dedup/fold passes and
/// the redundant `reduce::globals` pass before `reduce_memory_barriers`, and
/// fast-paths the common 1-memory / 0-image call.
pub(super) fn slim_v2_reduce_and_fold(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    images: &mut SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> bool {
    super::record_slim_v2::note_single_pass_call();
    if images.is_empty() {
        if memory.len() == 1 {
            let m = &memory[0];
            if m.p_next.is_null() {
                let no_stages = m.src_stage_mask.is_empty() && m.dst_stage_mask.is_empty();
                let empty_access = m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
                if no_stages || (empty_access && (m.src_stage_mask.is_empty() || m.dst_stage_mask.is_empty())) {
                    memory.clear();
                    return false;
                }
            }
            super::record_slim_v2::note_mem_fast_path();
            return false;
        }
        super::record::reduce_memory_barriers_pub(memory);
        return false;
    }
    let mut was_att: SmallVec<[bool; 4]> = SmallVec::with_capacity(images.len());
    let _rewrote = super::attach_general::rewrite_tagged(images, &mut was_att);
    let (dropped, folded, folded_all) = fold_after_rewrite(memory, images, &was_att);
    if dropped > 0 {
        crate::barrier_census::note_same_layout_dropped(dropped);
    }
    if folded > 0 {
        crate::barrier_census::note_same_layout_folded(folded);
    }
    folded_all
}

/// Full post-`fold_same_layout` pipeline for `CommandBuffer::barrier` when
/// `same_layout_v2::enabled()` is `true` (otherwise falls through to the legacy
/// `attach_general::rewrite` path). Returns `folded_all_added`.
pub(super) fn rewrite_and_fold(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    images: &mut SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> bool {
    if !enabled() {
        if super::attach_general::rewrite(images) {
            let dropped = super::reduce::same_layout_images(memory, images);
            crate::barrier_census::note_same_layout_dropped(dropped);
            let folded = super::reduce::fold_same_layout(memory, images);
            crate::barrier_census::note_same_layout_folded(folded);
            super::reduce::globals(memory);
            super::record::reduce_memory_barriers_pub(memory);
        }
        return false;
    }
    let mut was_att: SmallVec<[bool; 4]> = SmallVec::with_capacity(images.len());
    let rewrote = super::attach_general::rewrite_tagged(images, &mut was_att);
    let has_plain_same = images.iter().any(is_plain_same_layout);
    if !rewrote && !has_plain_same {
        return false;
    }
    let (dropped, folded, folded_all) = fold_after_rewrite(memory, images, &was_att);
    if dropped > 0 {
        crate::barrier_census::note_same_layout_dropped(dropped);
    }
    if folded > 0 {
        crate::barrier_census::note_same_layout_folded(folded);
    }
    folded_all
}

#[inline]
pub(super) fn note_open_elided(ord: std::sync::atomic::Ordering) {
    OPEN_ELIDED.fetch_add(1, ord);
}

#[inline]
pub(super) fn note_open_narrowed_mem(ord: std::sync::atomic::Ordering) {
    OPEN_NARROWED_MEM.fetch_add(1, ord);
}

/// Stats fields exported into `gpu-stats-*.json` via `barrier_census::fields`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    [
        ("barrier_same_layout_v2_attach_folded", &ATTACH_FOLDED),
        ("barrier_same_layout_v2_lone_folded", &LONE_FOLDED),
        ("barrier_same_layout_v2_non_attach_folded", &NON_ATTACH_FOLDED),
        ("barrier_same_layout_v2_dropped_after_rewrite", &DROPPED_AFTER_REWRITE),
        ("barrier_same_layout_v2_deduped_after_rewrite", &DEDUPED_AFTER_REWRITE),
        ("barrier_same_layout_v2_open_elided", &OPEN_ELIDED),
        ("barrier_same_layout_v2_open_narrowed_mem", &OPEN_NARROWED_MEM),
        ("barrier_same_layout_v2_image_only_avoided", &IMAGE_ONLY_AVOIDED),
        ("barrier_same_layout_v2_calls_dropped", &CALLS_DROPPED),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect()
}

#[cfg(test)]
#[path = "same_layout_v2_tests.rs"]
mod tests;
