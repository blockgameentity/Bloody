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
    if super::record_fast_blood::reduce_globals(memory) {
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
    same_layout_images_tight(
        memory,
        images,
        super::record::drop_r2r_enabled(),
        super::barrier_tight::enabled(),
    )
}

#[cfg(test)]
pub(super) fn same_layout_images_with(
    memory: &[MemoryBarrier2<'_>],
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
    drop_r2r: bool,
) -> usize {
    same_layout_images_tight(memory, images, drop_r2r, false)
}

pub(super) fn same_layout_images_tight(
    memory: &[MemoryBarrier2<'_>],
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
    drop_r2r: bool,
    tight: bool,
) -> usize {
    if let Some(dropped) = super::barrier_plan_blood::same_layout_images(memory, images, drop_r2r, tight) {
        return dropped;
    }
    same_layout_images_tight_rust(memory, images, drop_r2r, tight)
}

pub(super) fn same_layout_images_tight_rust(
    memory: &[MemoryBarrier2<'_>],
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
    drop_r2r: bool,
    tight: bool,
) -> usize {
    use crate::frame_graph::stages::{expand_access, expand_stages, logically_earlier, logically_later};
    if images.is_empty() {
        return 0;
    }
    let stage_covers = |sup: ash::vk::PipelineStageFlags2, sub: ash::vk::PipelineStageFlags2| {
        if sup.contains(sub) {
            return true;
        }
        matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
    };
    let exec_covers = |m: &MemoryBarrier2<'_>, img: &ash::vk::ImageMemoryBarrier2<'_>| {
        matches!(
            (expand_stages(m.src_stage_mask), expand_stages(m.dst_stage_mask), expand_stages(img.src_stage_mask), expand_stages(img.dst_stage_mask)),
            (Some(ms), Some(md), Some(is), Some(id))
                if logically_earlier(ms).contains(is) && logically_later(md).contains(id)
        )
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
        if tight && super::barrier_tight::is_cross_stage_r2r_image(img) {
            super::barrier_tight::note_r2r_img_dropped(1);
            if super::barrier_tight_v2::enabled() {
                super::barrier_tight_v2::note_r2r_img_dropped(1);
            }
            return false;
        }
        // Same-stage concrete read-to-read with no layout transition or queue transfer is a no-op.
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
            return false;
        }
        let exec_only = img.src_access_mask.is_empty() && img.dst_access_mask.is_empty();
        let covered = memory.iter().any(|m| {
            m.p_next.is_null()
                && if exec_only {
                    exec_covers(m, img)
                } else {
                    stage_covers(m.src_stage_mask, img.src_stage_mask)
                        && stage_covers(m.dst_stage_mask, img.dst_stage_mask)
                        && access_covers(m.src_access_mask, img.src_access_mask)
                        && access_covers(m.dst_access_mask, img.dst_access_mask)
                }
        });
        !covered
    });
    before - images.len()
}

/// Whether same-layout image barriers of one call become global ones (default on,
/// `VICTORY_BARRIER_FOLD_IMAGES=0|off|false` keeps them).
fn fold_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let off = std::env::var("VICTORY_BARRIER_FOLD_IMAGES").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
            ON.store(if off { 1 } else { 2 }, Relaxed);
            !off
        }
    }
}

/// A pass the recorder ended and began again over the same targets leaves one image barrier per
/// target that changes no layout, all with the masks of their kind (colour or depth). Such a barrier
/// is a memory dependency limited to its image: one global dependency with the same masks says all of
/// them and more. A single one stays, there is nothing to save. Returns how many went.
pub(super) fn fold_same_layout(
    memory: &mut smallvec::SmallVec<[MemoryBarrier2<'_>; 4]>,
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    if images.len() < 2 || !fold_enabled() { 0 } else { fold(memory, images) }
}

fn fold(
    memory: &mut smallvec::SmallVec<[MemoryBarrier2<'_>; 4]>,
    images: &mut smallvec::SmallVec<[ash::vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    let before = images.len();
    let plain = |i: &ash::vk::ImageMemoryBarrier2<'_>| {
        i.p_next.is_null() && i.old_layout == i.new_layout && i.src_queue_family_index == i.dst_queue_family_index
    };
    let same = |a: &ash::vk::ImageMemoryBarrier2<'_>, b: &ash::vk::ImageMemoryBarrier2<'_>| {
        a.src_stage_mask == b.src_stage_mask
            && a.dst_stage_mask == b.dst_stage_mask
            && a.src_access_mask == b.src_access_mask
            && a.dst_access_mask == b.dst_access_mask
    };
    let mut at = 0;
    while at < images.len() {
        let first = images[at];
        if !plain(&first) || !images[at + 1..].iter().any(|i| plain(i) && same(&first, i)) {
            at += 1;
            continue;
        }
        images.retain(|i| !(plain(i) && same(&first, i)));
        memory.push(
            MemoryBarrier2::default()
                .src_stage_mask(first.src_stage_mask)
                .dst_stage_mask(first.dst_stage_mask)
                .src_access_mask(first.src_access_mask)
                .dst_access_mask(first.dst_access_mask),
        );
    }
    // If 2+ same-layout attachment barriers remain with different stage/access masks (e.g. one
    // color + one depth from a reopened pass), fold them into one global MemoryBarrier2 covering
    // the union of their masks.
    let is_attachment = |i: &ash::vk::ImageMemoryBarrier2<'_>| {
        plain(i)
            && matches!(
                i.old_layout,
                ash::vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    | ash::vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            )
    };
    if images.iter().filter(|i| is_attachment(i)).count() >= 2 {
        let mut src_stage = ash::vk::PipelineStageFlags2::NONE;
        let mut dst_stage = ash::vk::PipelineStageFlags2::NONE;
        let mut src_access = ash::vk::AccessFlags2::NONE;
        let mut dst_access = ash::vk::AccessFlags2::NONE;
        images.retain(|i| {
            if is_attachment(i) {
                src_stage |= i.src_stage_mask;
                dst_stage |= i.dst_stage_mask;
                src_access |= i.src_access_mask;
                dst_access |= i.dst_access_mask;
                false
            } else {
                true
            }
        });
        memory.push(
            MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .dst_stage_mask(dst_stage)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access),
        );
    }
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

    #[test]
    fn a_reopened_pass_is_one_global_dependency_per_kind_of_target() {
        use ash::vk::{Handle, Image, ImageLayout as L, ImageMemoryBarrier2};
        let img = |n: u64, old, new, stage, access| {
            ImageMemoryBarrier2::default()
                .image(Image::from_raw(n))
                .old_layout(old)
                .new_layout(new)
                .src_stage_mask(stage)
                .dst_stage_mask(stage)
                .src_access_mask(access)
                .dst_access_mask(access)
        };
        let (c, d) = (L::COLOR_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let (out, early) = (S::COLOR_ATTACHMENT_OUTPUT, S::EARLY_FRAGMENT_TESTS);
        let mut memory = smallvec::smallvec![compute()];
        let mut images: smallvec::SmallVec<[_; 4]> = (1..=6).map(|n| img(n, c, c, out, A::COLOR_ATTACHMENT_WRITE)).collect();
        images.push(img(7, d, d, early, A::DEPTH_STENCIL_ATTACHMENT_WRITE));
        images.push(img(8, c, L::GENERAL, out, A::COLOR_ATTACHMENT_WRITE));
        assert_eq!(fold(&mut memory, &mut images), 6);
        assert_eq!(images.iter().map(|i| i.image.as_raw()).collect::<Vec<_>>(), [7, 8], "a lone one and a transition stay");
        assert_eq!(memory.len(), 2);
        assert_eq!((memory[1].src_stage_mask, memory[1].dst_stage_mask), (out, out));
        assert_eq!(memory[1].src_access_mask, A::COLOR_ATTACHMENT_WRITE);
    }

    #[test]
    fn mixed_color_and_depth_same_layout_attachments_fold_into_one_memory_barrier() {
        use ash::vk::{Handle, Image, ImageLayout as L, ImageMemoryBarrier2};
        let (c, d) = (L::COLOR_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let depth_stage = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        let color = ImageMemoryBarrier2::default()
            .image(Image::from_raw(1))
            .old_layout(c)
            .new_layout(c)
            .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
        let depth = ImageMemoryBarrier2::default()
            .image(Image::from_raw(2))
            .old_layout(d)
            .new_layout(d)
            .src_stage_mask(depth_stage)
            .dst_stage_mask(depth_stage)
            .src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        let mut memory = smallvec::SmallVec::new();
        let mut images = smallvec::smallvec![color, depth];
        assert_eq!(fold(&mut memory, &mut images), 2);
        assert!(images.is_empty());
        assert_eq!(memory.len(), 1);
        assert_eq!(memory[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT | depth_stage);
        assert_eq!(memory[0].dst_stage_mask, S::COLOR_ATTACHMENT_OUTPUT | depth_stage);
        assert_eq!(
            memory[0].src_access_mask,
            A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        );
    }

    #[test]
    fn same_layout_drops_covered_exec_only_and_same_stage_r2r() {
        use ash::vk::{ImageLayout as L, ImageMemoryBarrier2};
        let img = |src_s, dst_s, src_a, dst_a| {
            ImageMemoryBarrier2::default()
                .old_layout(L::GENERAL)
                .new_layout(L::GENERAL)
                .src_stage_mask(src_s)
                .dst_stage_mask(dst_s)
                .src_access_mask(src_a)
                .dst_access_mask(dst_a)
        };
        let mem = [MemoryBarrier2::default()
            .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(S::EARLY_FRAGMENT_TESTS)];
        let exec_covered = img(S::FRAGMENT_SHADER, S::COLOR_ATTACHMENT_OUTPUT, A::NONE, A::NONE);
        let r2r_same = img(S::FRAGMENT_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ);
        let r2r_cross = img(S::VERTEX_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ);
        let mut images = smallvec::smallvec![exec_covered, r2r_same, r2r_cross];
        let dropped = same_layout_images_with(&mem, &mut images, true);
        assert_eq!(dropped, 2);
        assert_eq!(images.len(), 1, "cross-stage r2r stays conservative");
        assert_eq!(images[0].src_stage_mask, S::VERTEX_SHADER);

        let mut images_off = smallvec::smallvec![r2r_same];
        assert_eq!(same_layout_images_with(&[], &mut images_off, false), 0);
    }
}
