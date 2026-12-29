//! Barriers another one of the batch covers.

use super::*;

#[inline]
fn expanded_stage_covers(sup: vk::PipelineStageFlags2, sub: vk::PipelineStageFlags2) -> bool {
    use crate::frame_graph::stages::expand_stages;
    sup.contains(sub)
        || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
}

#[inline]
fn expanded_access_covers(sup: vk::AccessFlags2, sub: vk::AccessFlags2) -> bool {
    use crate::frame_graph::stages::expand_access;
    sup.contains(sub)
        || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
}

/// Drops pure no-op `MemoryBarrier2` entries, coalesces entries sharing identical
/// `(src_stage_mask, dst_stage_mask)` (including batches > 16), and drops any entry
/// covered on all four expanded masks by a single witness.
pub(super) fn reduce_memory_barriers(memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>) {
    reduce_memory_barriers_v2(
        memory,
        super::super::barrier_tight::enabled(),
        super::super::barrier_tight_v2::enabled(),
    );
}

#[cfg(test)]
pub(crate) fn reduce_memory_barriers_with(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
) {
    reduce_memory_barriers_v2(memory, tight, false);
}

pub(crate) fn reduce_memory_barriers_v2(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
) {
    let narrow_v3 = super::super::barrier_narrow_v3::enabled();
    let needs_v3 = narrow_v3 && super::super::barrier_narrow_v3::may_merge_v3(memory);
    let needs_shader_read_merge = super::super::record_slim_v2::enabled()
        && tight_v2
        && memory.len() >= 2
        && {
            use vk::AccessFlags2 as A;
            let mut has_sr = false;
            let mut has_sub = false;
            for m in memory.iter() {
                let a = m.src_access_mask | m.dst_access_mask;
                has_sr |= a.contains(A::SHADER_READ);
                has_sub |= a.intersects(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ);
            }
            has_sr && has_sub
        };
    if !needs_shader_read_merge
        && !needs_v3
        && super::super::barrier_plan_blood::reduce_memory_barriers(memory, tight, tight_v2)
    {
        return;
    }
    reduce_memory_barriers_v2_rust(memory, tight, tight_v2);
}

pub(crate) fn reduce_memory_barriers_v2_rust(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
) {
    if memory.is_empty() {
        return;
    }
    memory.retain(|m| {
        if !m.p_next.is_null() {
            return true;
        }
        let no_stages = m.src_stage_mask.is_empty() && m.dst_stage_mask.is_empty();
        let empty_src_only =
            m.src_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        let empty_dst_only =
            m.dst_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        !(no_stages || empty_src_only || empty_dst_only)
    });
    if memory.len() < 2 {
        return;
    }
    // Coalesce entries with identical (src_stage_mask, dst_stage_mask) by OR-ing
    // their access masks. Execution scope is unchanged and every pair stays covered.
    let mut i = 0;
    while i < memory.len() {
        if !memory[i].p_next.is_null() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < memory.len() {
            if memory[j].p_next.is_null()
                && memory[j].src_stage_mask == memory[i].src_stage_mask
                && memory[j].dst_stage_mask == memory[i].dst_stage_mask
            {
                let src_a = memory[i].src_access_mask | memory[j].src_access_mask;
                let dst_a = memory[i].dst_access_mask | memory[j].dst_access_mask;
                memory[i] = memory[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = memory.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    let max_subsume = if tight || tight_v2 {
        super::super::barrier_tight::MAX_SUBSUME_LEN
    } else {
        64
    };
    if (2..=max_subsume).contains(&memory.len()) {
        let mut subsumed = 0usize;
        let mut k = 0;
        while k < memory.len() {
            let sub = &memory[k];
            if sub.p_next.is_null()
                && (0..memory.len()).any(|j| {
                    j != k
                        && memory[j].p_next.is_null()
                        && expanded_stage_covers(memory[j].src_stage_mask, sub.src_stage_mask)
                        && expanded_stage_covers(memory[j].dst_stage_mask, sub.dst_stage_mask)
                        && expanded_access_covers(memory[j].src_access_mask, sub.src_access_mask)
                        && expanded_access_covers(memory[j].dst_access_mask, sub.dst_access_mask)
                })
            {
                let _ = memory.remove(k);
                subsumed += 1;
            } else {
                k += 1;
            }
        }
        if tight && subsumed > 0 {
            super::super::barrier_tight::note_mem_subsumed(subsumed);
        }
        if tight_v2 && subsumed > 0 {
            super::super::barrier_tight_v2::note_mem_subsumed(subsumed);
        }
    }
    if super::super::barrier_narrow_v3::enabled() {
        let (merged, subsumed) = super::super::barrier_narrow_v3::merge_memory_v3(memory);
        if tight_v2 && merged > 0 {
            super::super::barrier_tight_v2::note_mem_merged(merged);
        }
        if tight_v2 && subsumed > 0 {
            super::super::barrier_tight_v2::note_mem_subsumed(subsumed);
        }
    } else if tight_v2 {
        super::super::barrier_tight_v2::merge_memory_same_side_v2(memory);
    } else if tight {
        super::super::barrier_tight::merge_memory_same_side(memory);
    }
}

#[inline]
fn same_image_range(a: &vk::ImageMemoryBarrier2<'_>, b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    a.image == b.image
        && a.old_layout == b.old_layout
        && a.src_queue_family_index == b.src_queue_family_index
        && a.subresource_range.aspect_mask == b.subresource_range.aspect_mask
        && a.subresource_range.base_mip_level == b.subresource_range.base_mip_level
        && a.subresource_range.level_count == b.subresource_range.level_count
        && a.subresource_range.base_array_layer == b.subresource_range.base_array_layer
        && a.subresource_range.layer_count == b.subresource_range.layer_count
}

#[inline]
fn is_plain_same_layout(img: &vk::ImageMemoryBarrier2<'_>) -> bool {
    img.p_next.is_null()
        && img.old_layout == img.new_layout
        && img.src_queue_family_index == img.dst_queue_family_index
}

#[inline]
fn exec_stage_covers(sup: &vk::ImageMemoryBarrier2<'_>, sub: &vk::ImageMemoryBarrier2<'_>) -> bool {
    use crate::frame_graph::stages::{expand_stages, logically_earlier, logically_later};
    matches!(
        (
            expand_stages(sup.src_stage_mask),
            expand_stages(sup.dst_stage_mask),
            expand_stages(sub.src_stage_mask),
            expand_stages(sub.dst_stage_mask),
        ),
        (Some(ss), Some(sd), Some(bs), Some(bd))
            if logically_earlier(ss).contains(bs) && logically_later(sd).contains(bd)
    )
}

/// Coalesces and deduplicates redundant same-layout `ImageMemoryBarrier2` entries
/// targeting the exact same image, subresource range, layout, and queue family.
/// Also drops plain same-layout execution-only entries with an empty sync scope.
/// Returns the number of entries removed.
pub(super) fn dedup_same_layout_images(
    images: &mut smallvec::SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    if images.len() < 2 {
        if let Some(img) = images.first()
            && is_plain_same_layout(img)
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty())
        {
            images.clear();
            return 1;
        }
        return 0;
    }
    if let Some(dropped) = super::super::record_fast_blood::dedup_same_layout_images(images) {
        return dropped;
    }
    let before = images.len();
    images.retain(|img| {
        !(is_plain_same_layout(img)
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty()))
    });
    if images.len() < 2 {
        return before - images.len();
    }
    let mut i = 0;
    while i < images.len() {
        if !is_plain_same_layout(&images[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < images.len() {
            if is_plain_same_layout(&images[j])
                && same_image_range(&images[i], &images[j])
                && images[i].src_stage_mask == images[j].src_stage_mask
                && images[i].dst_stage_mask == images[j].dst_stage_mask
            {
                let src_a = images[i].src_access_mask | images[j].src_access_mask;
                let dst_a = images[i].dst_access_mask | images[j].dst_access_mask;
                images[i] = images[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = images.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    if (2..=64).contains(&images.len()) {
        let mut k = 0;
        while k < images.len() {
            let sub = &images[k];
            let sub_exec_only = sub.src_access_mask.is_empty() && sub.dst_access_mask.is_empty();
            if is_plain_same_layout(sub)
                && (0..images.len()).any(|j| {
                    j != k
                        && is_plain_same_layout(&images[j])
                        && same_image_range(&images[j], sub)
                        && if sub_exec_only {
                            exec_stage_covers(&images[j], sub)
                        } else {
                            expanded_stage_covers(images[j].src_stage_mask, sub.src_stage_mask)
                                && expanded_stage_covers(images[j].dst_stage_mask, sub.dst_stage_mask)
                                && expanded_access_covers(images[j].src_access_mask, sub.src_access_mask)
                                && expanded_access_covers(images[j].dst_access_mask, sub.dst_access_mask)
                        }
                })
            {
                let _ = images.remove(k);
            } else {
                k += 1;
            }
        }
    }
    before - images.len()
}
