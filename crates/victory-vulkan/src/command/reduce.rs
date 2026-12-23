//! Global dependencies in one vkCmdPipelineBarrier2 share a synchronization
//! point. Keep a single witness for each removed dependency. Combining masks
//! from different witnesses could lose a producer/consumer pair.

use ash::vk::MemoryBarrier2;

fn covers(a: &MemoryBarrier2<'_>, b: &MemoryBarrier2<'_>) -> bool {
    a.p_next.is_null()
        && b.p_next.is_null()
        && a.src_stage_mask.contains(b.src_stage_mask)
        && a.dst_stage_mask.contains(b.dst_stage_mask)
        && a.src_access_mask.contains(b.src_access_mask)
        && a.dst_access_mask.contains(b.dst_access_mask)
}

/// Only compare literal bits. Even aggregate stage flags need no expansion
/// for this sufficient (but deliberately incomplete) test.
pub(super) fn globals(memory: &mut smallvec::SmallVec<[MemoryBarrier2<'_>; 4]>) {
    // Bound the quadratic work for unusually large batches. The common
    // singleton and image-only cases need no comparisons or allocation.
    if !(2..=16).contains(&memory.len()) {
        return;
    }
    let mut i = 0;
    while i < memory.len() {
        if (0..memory.len()).any(|j| i != j && covers(&memory[j], &memory[i])) {
            // If the witness itself goes later, its replacement covers both
            // by transitivity. Equal entries therefore always leave one.
            let _ = memory.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Drops any `ImageMemoryBarrier2` with `old_layout == new_layout` (and no queue
/// ownership transfer or `p_next` chain) that is either a total no-op or already
/// covered by a single `MemoryBarrier2` in the same `vkCmdPipelineBarrier2` call.
/// Returns how many entries were removed.
pub(super) fn same_layout_images(
    memory: &[MemoryBarrier2<'_>],
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    use crate::frame_graph::stages::{expand_access, expand_stages};
    if images.is_empty() {
        return 0;
    }
    let stage_covers = |sup: ash::vk::PipelineStageFlags2, sub: ash::vk::PipelineStageFlags2| {
        if sup.contains(sub) {
            return true;
        }
        matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
    };
    let access_covers = |sup: ash::vk::AccessFlags2, sub: ash::vk::AccessFlags2| {
        if sup.contains(sub) {
            return true;
        }
        matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
    };
    let before = images.len();
    images.retain(|img| {
        if !img.p_next.is_null()
            || img.old_layout != img.new_layout
            || img.src_queue_family_index != img.dst_queue_family_index
        {
            return true;
        }
        if img.src_stage_mask.is_empty()
            && img.dst_stage_mask.is_empty()
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
        {
            return false;
        }
        let covered = memory.iter().any(|m| {
            m.p_next.is_null()
                && stage_covers(m.src_stage_mask, img.src_stage_mask)
                && stage_covers(m.dst_stage_mask, img.dst_stage_mask)
                && access_covers(m.src_access_mask, img.src_access_mask)
                && access_covers(m.dst_access_mask, img.dst_access_mask)
        });
        !covered
    });
    before - images.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    fn compute() -> MemoryBarrier2<'static> {
        MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_WRITE)
            .dst_access_mask(A::SHADER_READ)
    }

    #[test]
    fn duplicates_and_strict_subsets_leave_the_widest_in_either_order() {
        let base = compute();
        let wide = base.dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER);
        let widest = wide.dst_access_mask(A::SHADER_READ | A::SHADER_WRITE);
        for mut batch in [
            smallvec::smallvec![base, wide, widest, widest],
            smallvec::smallvec![widest, wide, base],
        ] {
            globals(&mut batch);
            assert_eq!(batch.len(), 1);
            assert!(covers(&batch[0], &widest));
        }
    }

    #[test]
    fn each_mask_must_be_covered_by_the_same_entry() {
        let b = compute();
        let mut batch = smallvec::smallvec![
            b,
            b.src_stage_mask(S::FRAGMENT_SHADER),
            b.dst_stage_mask(S::FRAGMENT_SHADER),
            b.src_access_mask(A::SHADER_READ),
            b.dst_access_mask(A::SHADER_WRITE),
        ];
        globals(&mut batch);
        assert_eq!(batch.len(), 5);
    }

    #[test]
    fn execution_only_dependencies_still_need_both_stages() {
        let b = compute()
            .src_access_mask(A::empty())
            .dst_access_mask(A::empty());
        let mut batch = smallvec::smallvec![b, b.dst_stage_mask(S::COPY), compute()];
        globals(&mut batch);
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().any(|e| e.dst_stage_mask == S::COPY));
        assert!(batch.iter().any(|e| covers(e, &compute())));
    }

    #[test]
    fn reduction_keeps_the_same_dependencies_after_spilling() {
        let b = compute();
        let copy = b.dst_stage_mask(S::COPY);
        let wide = b.dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER);
        let mut batch = smallvec::smallvec![b, copy, wide, b, copy, wide];
        globals(&mut batch);
        assert!(batch.spilled());
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().any(|e| covers(e, &copy)));
        assert!(batch.iter().any(|e| covers(e, &wide)));
    }

    #[test]
    fn large_batches_pass_through() {
        let mut batch = smallvec::smallvec![compute(); 17];
        globals(&mut batch);
        assert_eq!(batch.len(), 17);
    }

    #[test]
    fn same_layout_images_drop_only_noops_and_covered_entries() {
        use ash::vk::{ImageLayout as L, ImageMemoryBarrier2};
        let img = |old, new, src_s, dst_s, src_a, dst_a| {
            ImageMemoryBarrier2::default()
                .old_layout(old)
                .new_layout(new)
                .src_stage_mask(src_s)
                .dst_stage_mask(dst_s)
                .src_access_mask(src_a)
                .dst_access_mask(dst_a)
        };
        let mem = [MemoryBarrier2::default()
            .src_stage_mask(S::ALL_GRAPHICS | S::COMPUTE_SHADER)
            .dst_stage_mask(S::ALL_GRAPHICS | S::COMPUTE_SHADER)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        let noop = img(L::GENERAL, L::GENERAL, S::NONE, S::NONE, A::NONE, A::NONE);
        let covered = img(
            L::COLOR_ATTACHMENT_OPTIMAL,
            L::COLOR_ATTACHMENT_OPTIMAL,
            S::FRAGMENT_SHADER,
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            A::SHADER_READ,
        );
        let layout_change = img(
            L::COLOR_ATTACHMENT_OPTIMAL,
            L::GENERAL,
            S::FRAGMENT_SHADER,
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            A::SHADER_READ,
        );
        let uncovered_stage = img(
            L::GENERAL,
            L::GENERAL,
            S::ALL_TRANSFER,
            S::COMPUTE_SHADER,
            A::TRANSFER_WRITE,
            A::SHADER_READ,
        );
        let queue_transfer = img(
            L::GENERAL,
            L::GENERAL,
            S::COMPUTE_SHADER,
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            A::SHADER_READ,
        )
        .src_queue_family_index(0)
        .dst_queue_family_index(1);
        let marker = 0u32;
        let mut with_p_next = img(
            L::GENERAL,
            L::GENERAL,
            S::COMPUTE_SHADER,
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            A::SHADER_READ,
        );
        with_p_next.p_next = (&marker as *const u32).cast();

        let mut images = smallvec::smallvec![
            noop,
            covered,
            layout_change,
            uncovered_stage,
            queue_transfer,
            with_p_next,
        ];
        let dropped = same_layout_images(&mem, &mut images);
        assert_eq!(dropped, 2);
        assert_eq!(images.len(), 4);
    }
}
