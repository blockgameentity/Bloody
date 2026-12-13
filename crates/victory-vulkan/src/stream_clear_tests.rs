use std::sync::Arc;

use ash::vk;
use ash::vk::Handle;

use super::*;
use crate::clear_area::ClearArea;
use crate::stream::Stream;
use crate::stream_opt::{apply_clear_to_plan, plan_fused_clears};
use crate::target_layout::{TargetWriter, clear_attachment};

const DS: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const EXTENT: vk::Extent2D = vk::Extent2D { width: 512, height: 512 };
const LOAD: vk::AttachmentLoadOp = vk::AttachmentLoadOp::LOAD;
const CLEAR: vk::AttachmentLoadOp = vk::AttachmentLoadOp::CLEAR;

fn view(n: u64) -> vk::ImageView {
    vk::ImageView::from_raw(n)
}

fn area(v: vk::ImageView, rects: Vec<vk::Rect2D>) -> Option<Arc<ClearArea>> {
    Some(Arc::new(ClearArea { view: v, extent: EXTENT, mip: 0, layer: 0, rects }))
}

fn half() -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 256, height: 512 } }
}

fn depth_clear(image: vk::Image, a: Option<Arc<ClearArea>>) -> Command {
    Command::ClearTarget {
        image,
        format: DS,
        value: ClearValue::DepthStencil { depth: Some(1.0), stencil: Some(0) },
        area: a,
    }
}

fn depth_begin(image: vk::Image, v: vk::ImageView) -> Command {
    Command::BeginTarget { color: Vec::new(), depth: Some((image, v, DS)), extent: EXTENT, clear: [0.0; 4] }
}

#[test]
fn clear_attachment_names_the_planes_the_flags_name() {
    let both = clear_attachment(DS, ClearValue::DepthStencil { depth: Some(0.5), stencil: Some(7) }, 0).unwrap();
    assert_eq!(both.aspect_mask, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    // SAFETY: built as a depth/stencil value.
    let ds = unsafe { both.clear_value.depth_stencil };
    assert_eq!((ds.depth, ds.stencil), (0.5, 7));
    let depth_only = clear_attachment(DS, ClearValue::DepthStencil { depth: Some(1.0), stencil: None }, 0).unwrap();
    assert_eq!(depth_only.aspect_mask, vk::ImageAspectFlags::DEPTH);
    assert!(clear_attachment(DS, ClearValue::DepthStencil { depth: None, stencil: None }, 0).is_none());
    // No stencil plane on a depth-only format: a stencil-only clear is nothing.
    assert!(
        clear_attachment(vk::Format::D32_SFLOAT, ClearValue::DepthStencil { depth: None, stencil: Some(1) }, 0).is_none()
    );
    let colour = clear_attachment(vk::Format::R8G8B8A8_UNORM, ClearValue::Color([1.0, 0.0, 0.0, 1.0]), 3).unwrap();
    assert_eq!((colour.aspect_mask, colour.color_attachment), (vk::ImageAspectFlags::COLOR, 3));
}

#[test]
fn a_pass_holds_a_clear_only_of_its_own_mip_and_slice() {
    let img = vk::Image::from_raw(0x7a01);
    let open = OpenPass { depth: Some((img, DS)), depth_view: Some(view(10)), extent: EXTENT, ..Default::default() };
    let v = ClearValue::DepthStencil { depth: Some(1.0), stencil: None };
    assert!(open.holds_clear(img, None, v), "no area = the whole-image clear of old");
    assert!(open.holds_clear(img, area(view(10), vec![half()]).as_deref(), v));
    assert!(!open.holds_clear(img, area(view(11), vec![]).as_deref(), v), "another slice's view is not this pass");
    assert!(open.holds_clear(img, area(vk::ImageView::null(), vec![]).as_deref(), v), "an unknown view matches");
    let colours = OpenPass {
        color: vec![(img, vk::Format::R8G8B8A8_UNORM), (img, vk::Format::R8G8B8A8_UNORM)],
        color_views: vec![view(1), view(2)],
        extent: EXTENT,
        ..Default::default()
    };
    let c = ClearValue::Color([0.0; 4]);
    assert_eq!(colours.color_slot(img, area(view(2), vec![]).as_deref()), Some(1));
    assert_eq!(colours.color_slot(img, area(view(3), vec![]).as_deref()), None);
    assert!(colours.holds_clear(img, area(view(1), vec![]).as_deref(), c));
}

#[test]
fn begin_holds_follows_the_attachment_view() {
    let img = vk::Image::from_raw(0x7a02);
    let begin = depth_begin(img, view(20));
    let v = ClearValue::DepthStencil { depth: Some(1.0), stencil: None };
    assert!(begin_holds(&begin, img, None, v));
    assert!(begin_holds(&begin, img, area(view(20), vec![half()]).as_deref(), v));
    assert!(!begin_holds(&begin, img, area(view(21), vec![]).as_deref(), v));
    assert!(!begin_holds(&begin, vk::Image::from_raw(1), None, v));
    assert!(!begin_holds(&Command::EndRendering, img, None, v));
}

fn plan_for(cmds: &[Command], img: vk::Image, v: vk::ImageView) -> crate::stream_opt::FusedPassClears {
    plan_fused_clears(
        cmds,
        0,
        &[],
        Some((img, v, DS)),
        &[],
        Some(vk::ImageLayout::GENERAL),
        [0.0; 4],
        1.0,
        true,
    )
}

#[test]
fn only_a_whole_view_clear_becomes_the_pass_load_op() {
    let img = vk::Image::from_raw(0x7a03);
    // A whole-view clear of this pass's own view fuses into LOAD_OP_CLEAR ...
    let whole = [depth_begin(img, view(30)), depth_clear(img, area(view(30), vec![]))];
    let fused = plan_for(&whole, img, view(30));
    assert_eq!(fused.skipped_indices, vec![1]);
    assert_eq!(fused.depth.unwrap().0, CLEAR);
    // ... and so does the old clear that names no area.
    let old = [depth_begin(img, view(30)), depth_clear(img, None)];
    assert_eq!(plan_for(&old, img, view(30)).depth.unwrap().0, CLEAR);
    // A rectangle is not a load op: the pass loads and the clear stays a command.
    let tile = [depth_begin(img, view(30)), depth_clear(img, area(view(30), vec![half()]))];
    let fused = plan_for(&tile, img, view(30));
    assert!(fused.skipped_indices.is_empty());
    assert_eq!(fused.depth.unwrap().0, LOAD);
    // A clear of another slice of the same image is not this pass's attachment.
    let other = [depth_begin(img, view(30)), depth_clear(img, area(view(31), vec![]))];
    let fused = plan_for(&other, img, view(30));
    assert!(fused.skipped_indices.is_empty());
    assert_eq!(fused.depth.unwrap().0, LOAD);
    // Fusion stops at the rectangle: a whole clear behind it stays after it.
    let ordered = [
        depth_begin(img, view(30)),
        depth_clear(img, area(view(30), vec![half()])),
        depth_clear(img, area(view(30), vec![])),
    ];
    assert!(plan_for(&ordered, img, view(30)).skipped_indices.is_empty());
}

#[test]
fn apply_clear_to_plan_refuses_rectangles_and_other_views() {
    let img = vk::Image::from_raw(0x7a04);
    let cmds = [depth_begin(img, view(40))];
    let mut fused = plan_for(&cmds, img, view(40));
    let v = ClearValue::DepthStencil { depth: Some(0.0), stencil: Some(0) };
    let depth = Some((img, view(40), DS));
    assert!(!apply_clear_to_plan(&mut fused, &[], depth, img, DS, v, area(view(40), vec![half()]).as_deref()));
    assert!(!apply_clear_to_plan(&mut fused, &[], depth, img, DS, v, area(view(41), vec![]).as_deref()));
    assert_eq!(fused.depth.unwrap().0, LOAD);
    assert!(apply_clear_to_plan(&mut fused, &[], depth, img, DS, v, area(view(40), vec![]).as_deref()));
    assert_eq!(fused.depth.unwrap().0, CLEAR);
}

/// Planner and recorder agree on what a rectangle clear with no pass open
/// leaves: the image in `GENERAL`, written as depth (a pass of its own closed),
/// where a whole-view clear is a transfer write.
#[test]
fn the_layout_plan_follows_a_rectangle_clear_outside_a_pass() {
    let tile = vk::Image::from_raw(0x7a05);
    let whole = vk::Image::from_raw(0x7a06);
    crate::target_layout::forget(tile);
    crate::target_layout::forget(whole);
    let mut s0 = Stream::new();
    s0.push(depth_clear(tile, area(view(50), vec![half()])));
    s0.push(depth_clear(whole, area(view(51), vec![])));
    // The second stream's entry state is what the first left (seeded by what it touches).
    let mut s1 = Stream::new();
    for image in [tile, whole] {
        s1.push(depth_begin(image, view(60)));
        s1.push(Command::EndRendering);
    }
    let seeds = Stream::plan_layouts(&[s0, s1]);
    for image in [tile, whole] {
        assert_eq!(seeds[1].get(&image.as_raw()), Some(&vk::ImageLayout::GENERAL));
    }
    assert_eq!(seeds[1].writer(&tile.as_raw()), Some(TargetWriter::DEPTH_STENCIL));
    assert_eq!(seeds[1].writer(&whole.as_raw()), Some(TargetWriter::TRANSFER));
}

#[test]
fn barriers_widen_only_for_images_with_sub_views() {
    let plain = vk::Image::from_raw(0x7a07);
    let cube = vk::Image::from_raw(0x7a08);
    crate::target_layout::forget(plain);
    crate::target_layout::forget(cube);
    crate::target_layout::widen_barriers(plain, 1, 1);
    crate::target_layout::widen_barriers(cube, 3, 6);
    assert_eq!(crate::target_layout::barrier_extent(plain), (1, 1));
    assert_eq!(crate::target_layout::barrier_extent(cube), (3, 6));
    crate::target_layout::forget(cube);
    assert_eq!(crate::target_layout::barrier_extent(cube), (1, 1), "a dead image's handle may be reused");
}
