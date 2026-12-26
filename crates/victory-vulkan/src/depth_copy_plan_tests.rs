use super::*;
use ash::vk::Handle as _;

use crate::depth_copy::DepthCopyMode;

const SRC: u64 = 0xdc01;
const DST: u64 = 0xdc02;

fn copy_of(src: u64, dst: u64, src_format: vk::Format, dst_format: vk::Format) -> DepthCopy {
    DepthCopy {
        src_image: vk::Image::from_raw(src),
        src_view: vk::ImageView::from_raw(1),
        src_format,
        dst_image: vk::Image::from_raw(dst),
        dst_view: vk::ImageView::from_raw(2),
        dst_format,
        src_offset: (0, 0),
        dst_offset: (0, 0),
        extent: (64, 64),
        mode: if src_format == vk::Format::R16_UNORM { DepthCopyMode::Steps16 } else { DepthCopyMode::Float },
    }
}

/// The title's material mask: an `R16` twin into the depth plane of an image with a live stencil.
fn twin() -> DepthCopy {
    copy_of(SRC, DST, vk::Format::R16_UNORM, vk::Format::D24_UNORM_S8_UINT)
}

/// `CopyResource` of a combined depth image into a depth-only one.
fn depth() -> DepthCopy {
    copy_of(SRC, DST, vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT)
}

type Vk = vk::ImageMemoryBarrier2<'static>;

fn recorded(barriers: &[Barrier]) -> Vec<Vk> {
    barriers.iter().map(|b| b.image_barrier().expect("an image barrier")).collect()
}

fn both() -> vk::ImageAspectFlags {
    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
}

const COMPUTE: (L, TargetWriter) = (L::GENERAL, TargetWriter::COMPUTE);
const DRAWN: (L, TargetWriter) = (L::GENERAL, TargetWriter::DEPTH_STENCIL);
const NEW: (L, TargetWriter) = (L::UNDEFINED, TargetWriter::NONE);

/// Every image ends where the tracker has it (the destination in `GENERAL`), and each barrier starts from the
/// layout the one before left.
fn check_chain(plan: &Plan, src_was: L, dst_was: L) {
    let before = recorded(&plan.before);
    let after = recorded(&plan.after);
    let src_home = if src_was == L::UNDEFINED { L::GENERAL } else { src_was };
    assert_eq!((before[0].old_layout, before[0].new_layout), (src_home, plan.src_layout));
    assert_eq!((before[1].old_layout, before[1].new_layout), (dst_was, plan.dst_layout));
    assert_eq!((after[0].image, after[0].old_layout, after[0].new_layout), (before[1].image, plan.dst_layout, L::GENERAL));
    assert_eq!(after[0].subresource_range.aspect_mask, before[1].subresource_range.aspect_mask);
    if let Some(back) = after.get(1) {
        assert_eq!((back.image, back.old_layout, back.new_layout), (before[0].image, plan.src_layout, src_home));
        assert_eq!(back.subresource_range.aspect_mask, before[0].subresource_range.aspect_mask);
    } else {
        assert_eq!(plan.src_layout, L::GENERAL, "a source that left its layout goes back");
    }
}

#[test]
fn off_is_the_old_plan() {
    let p = plan(&twin(), COMPUTE, DRAWN, false, S::RAY_TRACING_SHADER_KHR);
    check_chain(&p, L::GENERAL, L::GENERAL);
    assert_eq!((p.src_layout, p.dst_layout), (L::GENERAL, L::GENERAL));
    let before = recorded(&p.before);
    assert_eq!(before[0].src_stage_mask, S::COMPUTE_SHADER);
    assert_eq!(before[0].src_access_mask, A::SHADER_WRITE);
    assert_eq!(before[1].src_stage_mask, DEPTH_TESTS);
    let after = recorded(&p.after);
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].dst_stage_mask, S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER);
    assert_eq!(
        after[0].dst_access_mask,
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::SHADER_READ | A::TRANSFER_READ
    );
}

#[test]
fn a_colour_twin_is_sampled_read_only_and_given_back_to_compute_writes() {
    let p = plan(&twin(), COMPUTE, DRAWN, true, S::NONE);
    check_chain(&p, L::GENERAL, L::GENERAL);
    assert_eq!(p.src_layout, L::SHADER_READ_ONLY_OPTIMAL);
    assert_eq!(p.dst_layout, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let after = recorded(&p.after);
    assert_eq!(after.len(), 2, "both images go back in one dependency");
    assert_eq!(after[1].src_stage_mask, S::FRAGMENT_SHADER);
    assert!(after[1].dst_stage_mask.contains(S::COMPUTE_SHADER));
    assert!(after[1].dst_access_mask.contains(A::SHADER_WRITE));
}

#[test]
fn a_depth_source_is_read_only_in_both_planes() {
    let p = plan(&depth(), DRAWN, DRAWN, true, S::NONE);
    check_chain(&p, L::GENERAL, L::GENERAL);
    assert_eq!(p.src_layout, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    let before = recorded(&p.before);
    assert_eq!(before[0].subresource_range.aspect_mask, both());
    assert_eq!(before[1].subresource_range.aspect_mask, vk::ImageAspectFlags::DEPTH);
    assert_eq!(before[1].dst_access_mask, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    assert!(recorded(&p.after)[1].dst_access_mask.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE));
}

#[test]
fn a_live_stencil_plane_is_loaded_and_waits_for_its_last_copy() {
    // `stencil_copy` wrote the stencil plane: the tracker says TRANSFER.
    let p = plan(&twin(), COMPUTE, (L::GENERAL, TargetWriter::TRANSFER), true, S::NONE);
    let before = recorded(&p.before);
    assert_eq!(p.stencil_load, vk::AttachmentLoadOp::LOAD);
    assert_eq!(before[1].old_layout, L::GENERAL, "not UNDEFINED: that would discard the stencil");
    assert_eq!(before[1].subresource_range.aspect_mask, both());
    assert!(before[1].src_stage_mask.contains(S::ALL_TRANSFER));
    assert!(before[1].src_access_mask.contains(A::TRANSFER_WRITE));
    assert!(before[1].dst_access_mask.contains(A::DEPTH_STENCIL_ATTACHMENT_READ));
}

#[test]
fn first_use_of_the_destination_starts_undefined_and_clears_the_stencil() {
    for on in [false, true] {
        let p = plan(&twin(), COMPUTE, NEW, on, S::RAY_TRACING_SHADER_KHR);
        check_chain(&p, L::GENERAL, L::UNDEFINED);
        assert_eq!(p.stencil_load, vk::AttachmentLoadOp::CLEAR);
        let before = recorded(&p.before);
        assert_eq!(before[1].src_stage_mask, S::NONE);
        assert_eq!(before[1].dst_access_mask, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    }
}

#[test]
fn an_untracked_source_is_never_discarded_and_an_untracked_depth_one_stays_general() {
    let colour = plan(&twin(), NEW, DRAWN, true, S::NONE);
    check_chain(&colour, L::UNDEFINED, L::GENERAL);
    assert_eq!(colour.src_layout, L::SHADER_READ_ONLY_OPTIMAL);
    let before = recorded(&colour.before);
    assert_eq!(before[0].old_layout, L::GENERAL);
    assert!(before[0].src_stage_mask.contains(S::ALL_COMMANDS));

    let deep = plan(&depth(), NEW, DRAWN, true, S::NONE);
    check_chain(&deep, L::UNDEFINED, L::GENERAL);
    assert_eq!(deep.src_layout, L::GENERAL);
    assert_eq!(deep.dst_layout, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    assert_eq!(deep.after.len(), 1);
}

#[test]
fn a_source_tracked_in_another_layout_goes_back_there() {
    let p = plan(&twin(), (L::SHADER_READ_ONLY_OPTIMAL, TargetWriter::TRANSFER), DRAWN, true, S::NONE);
    check_chain(&p, L::SHADER_READ_ONLY_OPTIMAL, L::GENERAL);
}

#[test]
fn a_layout_change_waits_for_earlier_copies_and_traces() {
    let trace = S::RAY_TRACING_SHADER_KHR;
    let p = plan(&depth(), DRAWN, DRAWN, true, trace);
    for b in recorded(&p.before) {
        assert!(b.src_stage_mask.contains(S::ALL_TRANSFER | trace));
    }
    for b in recorded(&p.after) {
        assert!(b.dst_stage_mask.contains(S::ALL_TRANSFER | trace));
    }
}

/// The slices of an array twin are copied one after another: the second copy's change must wait for the first's
/// change back, so the stages have to chain.
#[test]
fn consecutive_copies_chain() {
    let first = plan(&twin(), COMPUTE, DRAWN, true, S::NONE);
    let second = plan(&twin(), COMPUTE, DRAWN, true, S::NONE);
    let after = recorded(&first.after);
    let before = recorded(&second.before);
    assert!(after[1].dst_stage_mask.contains(before[0].src_stage_mask));
    assert!(after[0].dst_stage_mask.contains(S::ALL_GRAPHICS), "the depth tests are graphics stages");
    assert_eq!(after[1].new_layout, before[0].old_layout);
    assert_eq!(after[0].new_layout, before[1].old_layout);
}

/// A barrier covers mip 0 of slice 0 unless the image was widened: a copy that touches an image with more
/// subresources keeps `GENERAL` until its barriers reach all of them, and then they do.
#[test]
fn a_partial_copy_needs_barriers_over_every_subresource() {
    let (src, dst) = (vk::Image::from_raw(0xdc11), vk::Image::from_raw(0xdc12));
    let copy = copy_of(0xdc11, 0xdc12, vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT);
    assert!(eligible(&copy), "one mip and one slice each");
    crate::target_layout::note_subresources(dst, vk::Format::D32_SFLOAT, 3, 4);
    assert!(!eligible(&copy));
    crate::target_layout::widen_barriers(dst, 3, 4);
    assert!(eligible(&copy));
    let p = plan(&copy, DRAWN, DRAWN, true, S::NONE);
    for b in [recorded(&p.before)[1], recorded(&p.after)[0]] {
        let r = b.subresource_range;
        assert_eq!((r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count), (0, 3, 0, 4));
    }
    crate::target_layout::note_subresources(src, vk::Format::D32_SFLOAT_S8_UINT, 2, 1);
    assert!(!eligible(&copy), "the source counts too");
    crate::target_layout::forget(src);
    crate::target_layout::forget(dst);
    assert!(eligible(&copy), "a dead image's handle may be reused");
}

#[test]
fn a_copy_within_one_image_keeps_general() {
    assert!(!eligible(&copy_of(SRC, SRC, vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT)));
}
