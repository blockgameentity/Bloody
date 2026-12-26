use super::*;
use vk::{AccessFlags2 as A, Handle, ImageLayout as L, PipelineStageFlags2 as S};

#[test]
fn mixed_r2r_and_write_enhanced_barrier_drops_r2r_without_widening_write() {
    const SYNC_PIXEL: u32 = 0x10;
    const SYNC_RENDER_TARGET: u32 = 0x40;
    const SYNC_COMPUTE: u32 = 0x80;
    const ACC_RT: u32 = 0x8;
    const ACC_SRV: u32 = 0x80;

    let Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) =
        enhanced_memory_barrier_with(
            &[
                [SYNC_COMPUTE, SYNC_PIXEL, ACC_SRV, ACC_SRV],
                [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET, ACC_RT, ACC_RT],
            ],
            true,
        )
    else {
        panic!("expected write barrier to remain");
    };
    assert_eq!(src_stage, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(dst_stage, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(src_access, A::COLOR_ATTACHMENT_WRITE);
    assert_eq!(dst_access, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
}

#[test]
fn reduce_memory_barriers_coalesces_same_stage_and_subsumes_expanded_masks() {
    let noop = vk::MemoryBarrier2::default();
    let all = vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .dst_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE);
    let narrow_compute = vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .dst_stage_mask(S::FRAGMENT_SHADER)
        .src_access_mask(A::SHADER_WRITE)
        .dst_access_mask(A::SHADER_READ);
    let mut batch = smallvec::smallvec![noop, narrow_compute, all];
    reduce_memory_barriers(&mut batch);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].src_stage_mask, S::ALL_COMMANDS);

    // Same-stage merging works even above 16 entries.
    let mut large: smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]> = smallvec::SmallVec::new();
    for i in 0..20 {
        let src_a = if i % 2 == 0 { A::SHADER_WRITE } else { A::TRANSFER_WRITE };
        let dst_a = if i % 2 == 0 { A::SHADER_READ } else { A::INDIRECT_COMMAND_READ };
        large.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER)
                .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT)
                .src_access_mask(src_a)
                .dst_access_mask(dst_a),
        );
    }
    reduce_memory_barriers(&mut large);
    assert_eq!(large.len(), 1);
    assert_eq!(large[0].src_access_mask, A::SHADER_WRITE | A::TRANSFER_WRITE);
    assert_eq!(large[0].dst_access_mask, A::SHADER_READ | A::INDIRECT_COMMAND_READ);
}

#[test]
fn reduce_memory_barriers_preserves_visibility_and_availability_only_barriers() {
    let vis_only = vk::MemoryBarrier2::default()
        .src_stage_mask(S::NONE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_READ);
    let avail_only = vk::MemoryBarrier2::default()
        .src_stage_mask(S::COPY)
        .dst_stage_mask(S::NONE)
        .src_access_mask(A::TRANSFER_WRITE);
    let exec_empty_src = vk::MemoryBarrier2::default()
        .src_stage_mask(S::NONE)
        .dst_stage_mask(S::COMPUTE_SHADER);
    let exec_empty_dst = vk::MemoryBarrier2::default()
        .src_stage_mask(S::COPY)
        .dst_stage_mask(S::NONE);
    let mut batch = smallvec::smallvec![vis_only, avail_only, exec_empty_src, exec_empty_dst];
    reduce_memory_barriers(&mut batch);
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].dst_access_mask, A::SHADER_READ);
    assert_eq!(batch[1].src_access_mask, A::TRANSFER_WRITE);
}

#[test]
fn dedup_same_layout_images_merges_and_subsumes_only_matching_same_layout() {
    let img = vk::Image::from_raw(1);
    let other = vk::Image::from_raw(2);
    let base = |image, old, new, src_s, dst_s, src_a, dst_a| {
        vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(whole())
            .old_layout(old)
            .new_layout(new)
            .src_stage_mask(src_s)
            .dst_stage_mask(dst_s)
            .src_access_mask(src_a)
            .dst_access_mask(dst_a)
    };
    let a = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let b = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_WRITE);
    let covered = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let other_img = base(other, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let transition = base(img, L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL, S::COMPUTE_SHADER, S::COLOR_ATTACHMENT_OUTPUT, A::SHADER_WRITE, A::COLOR_ATTACHMENT_WRITE);
    let mut images = smallvec::smallvec![a, b, covered, other_img, transition];
    let dropped = dedup_same_layout_images(&mut images);
    assert_eq!(dropped, 2);
    assert_eq!(images.len(), 3);
    assert_eq!(images[0].dst_access_mask, A::SHADER_READ | A::SHADER_WRITE);
}

#[test]
fn dedup_same_layout_images_drops_empty_stage_exec_and_subsumes_exec_via_order() {
    let img = vk::Image::from_raw(9);
    let base = |src_s, dst_s, src_a, dst_a| {
        vk::ImageMemoryBarrier2::default()
            .image(img)
            .subresource_range(whole())
            .old_layout(L::GENERAL)
            .new_layout(L::GENERAL)
            .src_stage_mask(src_s)
            .dst_stage_mask(dst_s)
            .src_access_mask(src_a)
            .dst_access_mask(dst_a)
    };
    // Lone empty-stage execution-only barrier drops.
    let mut lone = smallvec::smallvec![base(S::NONE, S::COMPUTE_SHADER, A::NONE, A::NONE)];
    assert_eq!(dedup_same_layout_images(&mut lone), 1);
    assert!(lone.is_empty());

    // Execution-only barrier covered by logically earlier src and logically later dst drops.
    let wider = base(S::COLOR_ATTACHMENT_OUTPUT, S::EARLY_FRAGMENT_TESTS, A::NONE, A::NONE);
    let narrower = base(S::FRAGMENT_SHADER, S::COLOR_ATTACHMENT_OUTPUT, A::NONE, A::NONE);
    let avail_only = base(S::COPY, S::NONE, A::TRANSFER_WRITE, A::NONE);
    let mut batch = smallvec::smallvec![wider, narrower, avail_only];
    assert_eq!(dedup_same_layout_images(&mut batch), 1);
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(batch[1].src_access_mask, A::TRANSFER_WRITE);
}
