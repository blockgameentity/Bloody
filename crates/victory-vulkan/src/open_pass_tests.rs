//! Pass close: colour and depth/stencil both go to `GENERAL`, in the recorder
//! (`close_barriers`) and in the layout planner (`Stream::trace_layouts`).

use ash::vk;
use ash::vk::Handle;

use super::*;
use crate::command::{ALL_READS, ALL_WRITES, Barrier};
use crate::stream::{Command, Stream};
use crate::stream_opt::{PendingBarriers, begin_target_barriers};
use crate::target_layout::{LayoutMap, note_compute_dispatch, state_of, with_local_layouts};

use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};

const EXTENT: vk::Extent2D = vk::Extent2D { width: 64, height: 64 };
const DS: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;

fn assert_depth_close(b: Barrier, image: vk::Image) {
    let Barrier::Image { image: i, aspect, from, to, src, dst, src_access, dst_access } = b else {
        panic!("expected a depth image barrier, got {b:?}");
    };
    assert_eq!(i, image);
    assert_eq!(aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    assert_eq!((from, to), (L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::GENERAL));
    assert_eq!(src, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
    assert_eq!(src_access, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    assert!(!dst.contains(S::ALL_COMMANDS));
    assert!(dst.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER));
    assert!(dst_access.contains(
        A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    ));
    assert!(!dst_access.contains(A::COLOR_ATTACHMENT_WRITE));
}

#[test]
fn a_depth_only_pass_close_moves_depth_to_general() {
    let depth = vk::Image::from_raw(0x0b0e_0001);
    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        let mut open = OpenPass { color: Vec::new(), depth: Some((depth, DS)), extent: EXTENT, ..Default::default() };
        assert!(open.has_attachments());
        let closed = open.close_barriers();
        assert_eq!(closed.len(), 1, "a depth-only pass close emits its depth barrier");
        assert_depth_close(closed[0], depth);
        assert_eq!(state_of(depth), (L::GENERAL, TargetWriter::DEPTH_STENCIL));
        assert!(!open.has_attachments());
        assert!(open.close_barriers().is_empty(), "a closed pass closes nothing again");
    });
}

#[test]
fn a_colour_and_depth_pass_close_moves_both_to_general() {
    let color = vk::Image::from_raw(0x0b0e_0002);
    let depth = vk::Image::from_raw(0x0b0e_0003);
    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        let mut open =
            OpenPass { color: vec![(color, RGBA)], depth: Some((depth, vk::Format::D32_SFLOAT)), extent: EXTENT, ..Default::default() };
        let closed = open.close_barriers();
        assert_eq!(closed.len(), 2);
        assert!(matches!(
            closed[0],
            Barrier::Image {
                image,
                from: L::COLOR_ATTACHMENT_OPTIMAL,
                to: L::GENERAL,
                src: S::COLOR_ATTACHMENT_OUTPUT,
                src_access: A::COLOR_ATTACHMENT_WRITE,
                ..
            } if image == color
        ));
        let Barrier::Image { image, aspect, from, to, .. } = closed[1] else { panic!("depth barrier") };
        assert_eq!(
            (image, aspect, from, to),
            (depth, vk::ImageAspectFlags::DEPTH, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::GENERAL)
        );
        assert_eq!(state_of(color), (L::GENERAL, TargetWriter::COLOR));
        assert_eq!(state_of(depth), (L::GENERAL, TargetWriter::DEPTH_STENCIL));
        // In GENERAL a later dispatch may have touched it: the next barrier
        // waits for compute too (it did not while depth stayed in its
        // attachment layout).
        note_compute_dispatch();
        assert_eq!(state_of(depth).1, TargetWriter::DEPTH_STENCIL.union(TargetWriter::COMPUTE));
    });
}

/// Two passes on one depth with only state between them: the close's
/// `ATTACHMENT -> GENERAL` and the reopen's `GENERAL -> ATTACHMENT` collapse
/// into one `ATTACHMENT -> ATTACHMENT` barrier (no round trip).
#[test]
fn back_to_back_passes_on_one_depth_collapse_the_general_round_trip() {
    let depth = vk::Image::from_raw(0x0b0e_0004);
    let view = vk::ImageView::from_raw(0x0b0e_0100);
    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        let mut open = OpenPass { color: Vec::new(), depth: Some((depth, DS)), extent: EXTENT, ..Default::default() };
        let mut pending = PendingBarriers::default();
        let mut flushed = 0;
        pending.push_with_flusher(open.close_barriers(), |_| flushed += 1);
        let (begin, _, depth_from) = begin_target_barriers(&[], Some((depth, view, DS)));
        assert_eq!(depth_from, Some(L::GENERAL));
        pending.push_with_flusher(begin, |_| flushed += 1);
        assert_eq!(flushed, 0);
        let [Barrier::Image { from, to, src, src_access, dst, dst_access, .. }] = pending.snapshot() else {
            panic!("expected one collapsed barrier, got {:?}", pending.snapshot());
        };
        assert_eq!((*from, *to), (L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        assert_eq!(*src, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
        assert_eq!(*src_access, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        assert_eq!(*dst, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
        assert_eq!(*dst_access, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    });
}

fn begin(color: Option<vk::Image>, depth: vk::Image) -> Command {
    let view = vk::ImageView::from_raw(0x0b0e_0200);
    Command::BeginTarget {
        color: color.map(|c| (c, view, RGBA)).into_iter().collect(),
        depth: Some((depth, view, DS)),
        extent: EXTENT,
        clear: [0.0; 4],
    }
}

/// The planned snapshot agrees with what the recorder's close leaves: depth in
/// `GENERAL`, written as depth/stencil, for a depth-only pass ended by
/// `EndRendering`, one left open at the end of a stream, and one closed
/// lazily by a title barrier.
#[test]
fn trace_layouts_plans_depth_in_general_after_every_kind_of_close() {
    let d_end = vk::Image::from_raw(0x0b0e_0010);
    let d_open = vk::Image::from_raw(0x0b0e_0011);
    let d_lazy = vk::Image::from_raw(0x0b0e_0012);
    let c_lazy = vk::Image::from_raw(0x0b0e_0013);
    for image in [d_end, d_open, d_lazy, c_lazy] {
        crate::target_layout::forget(image);
    }
    let mut s0 = Stream::new();
    s0.push(begin(None, d_end));
    s0.push(Command::EndRendering);
    s0.push(begin(Some(c_lazy), d_lazy));
    s0.barrier(vec![Barrier::Memory { src_access: ALL_WRITES, dst_access: ALL_READS }]);
    s0.push(begin(None, d_open));
    let mut s1 = Stream::new();
    for image in [d_end, d_open, d_lazy] {
        s1.push(begin(None, image));
        s1.push(Command::EndRendering);
    }
    s1.push(begin(Some(c_lazy), d_lazy));
    s1.push(Command::EndRendering);
    let seeds = Stream::plan_layouts(&[s0, s1]);
    for image in [d_end, d_open, d_lazy] {
        assert_eq!(seeds[0].get(&image.as_raw()), Some(&L::UNDEFINED));
        assert_eq!(seeds[1].get(&image.as_raw()), Some(&L::GENERAL), "depth {image:?} planned in GENERAL");
        assert_eq!(seeds[1].writer(&image.as_raw()), Some(TargetWriter::DEPTH_STENCIL));
    }
    assert_eq!(seeds[1].get(&c_lazy.as_raw()), Some(&L::GENERAL));
    assert_eq!(seeds[1].writer(&c_lazy.as_raw()), Some(TargetWriter::COLOR));

    // What the recorder's close leaves for the same pass, from the same entry.
    let ((), recorded) = with_local_layouts(LayoutMap::default(), || {
        OpenPass { color: Vec::new(), depth: Some((d_end, DS)), extent: EXTENT, ..Default::default() }.close_barriers();
    });
    let planned = seeds[1].entries[&d_end.as_raw()];
    let closed = recorded.entries[&d_end.as_raw()];
    assert_eq!((planned.layout, planned.writer), (closed.layout, closed.writer));
}
