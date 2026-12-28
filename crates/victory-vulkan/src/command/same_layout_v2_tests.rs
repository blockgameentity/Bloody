//! Unit, mock-device, and happens-before tests for `VICTORY_BARRIER_SAME_LAYOUT_V2`.

use std::collections::BTreeMap;

use ash::vk::{self, AccessFlags2 as A, Handle, ImageLayout as L, PipelineStageFlags2 as S};

use super::*;
use crate::command::{Barrier, Ring, attach_general};
use crate::device::mock;
use crate::stream::{ClearValue, Command, Stream};
use crate::target_layout::{self, TargetWriter, commit_layouts, with_local_layouts};
use crate::title_barrier::hb::{self, Access, Accesses, Item, lower_barrier};

#[allow(clippy::too_many_arguments)]
fn img_bar(
    raw: u64,
    aspect: vk::ImageAspectFlags,
    from: L,
    to: L,
    src: S,
    dst: S,
    src_access: A,
    dst_access: A,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(vk::Image::from_raw(raw))
        .subresource_range(super::super::record::whole_of(aspect))
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_stage_mask(src)
        .dst_stage_mask(dst)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
}

fn color_close(raw: u64) -> vk::ImageMemoryBarrier2<'static> {
    img_bar(
        raw,
        vk::ImageAspectFlags::COLOR,
        L::COLOR_ATTACHMENT_OPTIMAL,
        L::GENERAL,
        S::COLOR_ATTACHMENT_OUTPUT,
        S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        A::COLOR_ATTACHMENT_WRITE,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    )
}

fn depth_close(raw: u64) -> vk::ImageMemoryBarrier2<'static> {
    img_bar(
        raw,
        vk::ImageAspectFlags::DEPTH,
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        L::GENERAL,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    )
}

#[test]
fn post_rewrite_folds_mixed_color_depth_and_lone_attachment_barriers() {
    let _guard = attach_general::test_guard();
    attach_general::force(true);
    force(true);

    // 1. Mixed 1-color + 1-depth pass close (previously LEFT as 2 ImageMemoryBarrier2s!).
    let mut mem = SmallVec::new();
    let mut imgs = smallvec::smallvec![color_close(1), depth_close(2)];
    let folded_all = rewrite_and_fold(&mut mem, &mut imgs);
    assert!(!folded_all);
    assert!(imgs.is_empty(), "mixed color+depth must fold to zero image barriers");
    assert_eq!(mem.len(), 1, "mixed color+depth must merge into one MemoryBarrier2");
    assert_eq!(
        mem[0].src_stage_mask,
        S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS
    );
    assert_eq!(
        mem[0].src_access_mask,
        A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    );
    assert!(mem[0].dst_stage_mask.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER));
    assert!(mem[0].dst_access_mask.contains(
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    ));

    // 2. Lone single-entry attachment barrier (previously skipped by images.len() < 2!).
    let mut mem_lone = SmallVec::new();
    let mut imgs_lone = smallvec::smallvec![depth_close(3)];
    let _ = rewrite_and_fold(&mut mem_lone, &mut imgs_lone);
    assert!(imgs_lone.is_empty(), "lone depth barrier must fold to MemoryBarrier2");
    assert_eq!(mem_lone.len(), 1);
    assert_eq!(mem_lone[0].src_stage_mask, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
    assert_eq!(mem_lone[0].src_access_mask, A::DEPTH_STENCIL_ATTACHMENT_WRITE);

    // 3. Lone non-attachment GENERAL -> GENERAL lowers with exact masks.
    let mut mem_gen = SmallVec::new();
    let mut imgs_gen = smallvec::smallvec![img_bar(
        4,
        vk::ImageAspectFlags::COLOR,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_WRITE,
        A::SHADER_READ,
    )];
    let _ = rewrite_and_fold(&mut mem_gen, &mut imgs_gen);
    assert!(imgs_gen.is_empty());
    assert_eq!(mem_gen.len(), 1);
    assert_eq!(mem_gen[0].src_stage_mask, S::COMPUTE_SHADER);
    assert_eq!(mem_gen[0].dst_stage_mask, S::FRAGMENT_SHADER);
    assert_eq!(mem_gen[0].src_access_mask, A::SHADER_WRITE);
    assert_eq!(mem_gen[0].dst_access_mask, A::SHADER_READ);
}

#[test]
fn preserves_transitions_queue_transfers_and_p_next_chains() {
    let _guard = attach_general::test_guard();
    attach_general::force(true);
    force(true);

    let undef_to_color = img_bar(
        10,
        vk::ImageAspectFlags::COLOR,
        L::UNDEFINED,
        L::COLOR_ATTACHMENT_OPTIMAL,
        S::NONE,
        S::COLOR_ATTACHMENT_OUTPUT,
        A::NONE,
        A::COLOR_ATTACHMENT_WRITE,
    );
    let q_transfer = img_bar(
        11,
        vk::ImageAspectFlags::COLOR,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        A::SHADER_READ,
    )
    .src_queue_family_index(0)
    .dst_queue_family_index(1);
    let marker = 42u32;
    let mut with_p_next = color_close(12);
    with_p_next.p_next = (&marker as *const u32).cast();

    let mut mem = SmallVec::new();
    let mut imgs = smallvec::smallvec![undef_to_color, q_transfer, with_p_next, color_close(13)];
    let _ = rewrite_and_fold(&mut mem, &mut imgs);
    assert_eq!(imgs.len(), 3, "transition, queue transfer, and p_next must stay");
    assert_eq!(imgs[0].old_layout, L::UNDEFINED);
    assert_eq!(imgs[0].new_layout, L::GENERAL);
    assert_eq!(imgs[1].image.as_raw(), 11);
    assert_eq!(imgs[2].image.as_raw(), 12);
    assert_eq!(mem.len(), 1, "only plain same-layout color_close(13) folds");
}

#[test]
fn open_tracker_elides_only_when_close_or_mem_already_flushed_without_new_writes() {
    let color = vk::Image::from_raw(0xA1);
    let other = vk::Image::from_raw(0xB2);
    let color_fmt = vk::Format::R8G8B8A8_UNORM;
    let view = vk::ImageView::from_raw(0x1001);

    let close_b = Barrier::Image {
        image: color,
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::COLOR_ATTACHMENT_OPTIMAL,
        to: L::GENERAL,
        src: S::COLOR_ATTACHMENT_OUTPUT,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    };
    let open_b = Barrier::Image {
        image: color,
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::COLOR_ATTACHMENT_OPTIMAL,
        src: S::COLOR_ATTACHMENT_OUTPUT,
        dst: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    };

    target_layout::with_local_layouts(target_layout::LayoutMap::default(), || {
        // 1. Fresh image in UNDEFINED: never elide.
        let mut tr = OpenTracker::new(true);
        tr.note_flushed(&close_b);
        let mut opens = vec![open_b];
        tr.filter_open(&mut opens);
        assert_eq!(opens.len(), 1, "UNDEFINED layout must keep barrier");

        // 2. Image in GENERAL with writer=COLOR and flushed close: elide!
        target_layout::set_writer(color, L::GENERAL, TargetWriter::COLOR);
        let mut opens = vec![open_b];
        tr.filter_open(&mut opens);
        assert!(opens.is_empty(), "flushed close with no intervening write elides open");

        // 3. Unrelated ClearTarget leaves `color` elidable; ClearTarget on `color` invalidates it.
        tr.note_command(&Command::ClearTarget {
            image: other,
            format: color_fmt,
            value: ClearValue::Color([0.0; 4]),
            area: None,
        });
        let mut opens = vec![open_b];
        tr.filter_open(&mut opens);
        assert!(opens.is_empty());

        tr.note_command(&Command::ClearTarget {
            image: color,
            format: color_fmt,
            value: ClearValue::Color([0.0; 4]),
            area: None,
        });
        let mut opens = vec![open_b];
        tr.filter_open(&mut opens);
        assert_eq!(opens.len(), 1, "clear on same image invalidates closed_att");

        // 4. Re-close, then run a compute dispatch without barrier -> writer gains COMPUTE -> must keep!
        tr.note_flushed(&close_b);
        target_layout::set_writer(color, L::GENERAL, TargetWriter::COLOR);
        target_layout::note_compute_dispatch();
        tr.note_command(&Command::Dispatch { x: 1, y: 1, z: 1 });
        let open_after_cs = Barrier::Image {
            image: color,
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::GENERAL,
            to: L::COLOR_ATTACHMENT_OPTIMAL,
            src: S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER,
            dst: S::COLOR_ATTACHMENT_OUTPUT,
            src_access: A::COLOR_ATTACHMENT_WRITE | A::SHADER_WRITE,
            dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        };
        let mut opens = vec![open_after_cs];
        tr.filter_open(&mut opens);
        assert_eq!(opens.len(), 1, "compute write after close must keep open barrier");

        // 5. Flush a covering global barrier after the dispatch -> now elidable!
        tr.note_flushed(&Barrier::MemoryScoped {
            src_stage: S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER,
            dst_stage: S::ALL_GRAPHICS,
            src_access: A::COLOR_ATTACHMENT_WRITE | A::SHADER_WRITE,
            dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        });
        let mut opens = vec![open_after_cs];
        tr.filter_open(&mut opens);
        assert!(opens.is_empty(), "flushed global barrier covering full scope elides open");

        // 6. Another compute dispatch invalidates the flushed global barrier.
        tr.note_command(&Command::Dispatch { x: 1, y: 1, z: 1 });
        let mut opens = vec![open_after_cs];
        tr.filter_open(&mut opens);
        assert_eq!(opens.len(), 1);

        // 7. Opening the target removes it from closed_att.
        tr.note_flushed(&close_b);
        target_layout::set_writer(color, L::GENERAL, TargetWriter::COLOR);
        tr.note_begin_target(&[(color, view, color_fmt)], None);
        let mut opens = vec![open_b];
        tr.filter_open(&mut opens);
        assert_eq!(opens.len(), 1);
    });
}

fn begin(color: u64, depth: Option<u64>, side: u32) -> Command {
    Command::BeginTarget {
        color: vec![(
            vk::Image::from_raw(color),
            vk::ImageView::from_raw(color + 0x10_000),
            vk::Format::R8G8B8A8_UNORM,
        )],
        depth: depth.map(|d| {
            (
                vk::Image::from_raw(d),
                vk::ImageView::from_raw(d + 0x10_000),
                vk::Format::D32_SFLOAT,
            )
        }),
        extent: vk::Extent2D { width: side, height: side },
        clear: [0.0; 4],
    }
}

fn draw() -> Command {
    Command::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }
}

fn record_mock(ring: &mut Ring, streams: &[Stream], v2: bool) -> Vec<String> {
    attach_general::force(true);
    force(v2);
    target_layout::reset();
    let seeds = Stream::plan_layouts(streams);
    let mut ends = Vec::new();
    let mut out = Vec::new();
    for (i, (stream, seed)) in streams.iter().zip(seeds).enumerate() {
        let mut buffer = vk::CommandBuffer::null();
        ring.record(i, |c| {
            buffer = c.raw();
            let (done, end) = with_local_layouts(seed, || stream.record_with(c, None));
            ends.push(end);
            done
        })
        .unwrap();
        out.extend(mock::recorded(buffer));
    }
    commit_layouts(&ends);
    out
}

#[derive(Default, Debug)]
struct RecordedStats {
    barrier_calls: usize,
    image_barriers: usize,
    same_layout_images: usize,
    image_only_calls: usize,
    same_layout_image_only_calls: usize,
    memory_barriers: usize,
}

fn parse_stats(log: &[String]) -> RecordedStats {
    let mut s = RecordedStats::default();
    let mut layouts: BTreeMap<u64, String> = BTreeMap::new();
    let mut open = false;
    for line in log {
        if line.starts_with("vkCmdBeginRendering") {
            open = true;
        } else if line.starts_with("vkCmdEndRendering") {
            open = false;
        } else if line.starts_with("vkCmdPipelineBarrier2") {
            assert!(!open, "barrier inside open dynamic render pass: {line}");
            s.barrier_calls += 1;
            let mems = line.matches("MemoryBarrier2 {").count() - line.matches("ImageMemoryBarrier2 {").count();
            let imgs = line.matches("ImageMemoryBarrier2 {").count();
            let mut call_same = 0usize;
            s.memory_barriers += mems;
            s.image_barriers += imgs;
            if imgs > 0 && mems == 0 {
                s.image_only_calls += 1;
            }
            for one in line.split("ImageMemoryBarrier2 {").skip(1) {
                let field = |name: &str| {
                    let rest = &one[one.find(name).unwrap() + name.len()..];
                    &rest[..rest.find([',', ' ', ')']).unwrap_or(rest.len())]
                };
                let (from, to) = (field("old_layout: "), field("new_layout: "));
                let raw_img = u64::from_str_radix(field(" image: ").trim_start_matches("0x"), 16).unwrap();
                let now = layouts.entry(raw_img).or_insert_with(|| "UNDEFINED".to_owned());
                assert!(from == "UNDEFINED" || from == now, "{from} != {now}: {one}");
                *now = to.to_owned();
                if from == to {
                    s.same_layout_images += 1;
                    call_same += 1;
                }
            }
            if call_same > 0 && mems == 0 {
                s.same_layout_image_only_calls += 1;
            }
        }
    }
    s
}

#[test]
fn mock_device_eliminates_all_same_layout_images_and_image_only_calls() {
    let _guard = attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), 2).unwrap();
    let mut cmds = Vec::new();
    for _ in 0..8 {
        // Mixed color + depth pass, unrelated clear, reopen same target, lone depth pass,
        // compute barrier + dispatch, reopen.
        cmds.extend([
            begin(1, Some(2), 64),
            draw(),
            Command::EndRendering,
            Command::ClearTarget {
                image: vk::Image::from_raw(3),
                format: vk::Format::R8G8B8A8_UNORM,
                value: ClearValue::Color([0.0; 4]),
                area: None,
            },
            begin(1, Some(2), 64),
            draw(),
            Command::EndRendering,
            begin(4, None, 64),
            draw(),
            Command::EndRendering,
            Command::Barrier(vec![Barrier::MemoryScoped {
                src_stage: S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                dst_stage: S::COMPUTE_SHADER,
                src_access: A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                dst_access: A::SHADER_READ | A::SHADER_WRITE,
            }]),
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ]);
    }
    let streams = [Stream::from_commands(cmds)];
    let base = parse_stats(&record_mock(&mut ring, &streams, false));
    let v2 = parse_stats(&record_mock(&mut ring, &streams, true));
    println!("mock_stats base={base:?} v2={v2:?}");

    assert!(base.same_layout_images > 0, "baseline must reproduce same_layout image barriers");
    assert!(
        base.same_layout_image_only_calls > 0,
        "baseline must reproduce same_layout image_only calls"
    );
    assert_eq!(v2.same_layout_images, 0, "v2 must eliminate every same_layout image barrier");
    assert_eq!(
        v2.same_layout_image_only_calls, 0,
        "v2 must eliminate every same_layout image_only call"
    );
    assert!(
        v2.barrier_calls < base.barrier_calls,
        "v2 should reduce total barrier calls: base={base:?} v2={v2:?}"
    );
}

#[test]
fn happens_before_holds_for_folded_same_layout_and_open_tracker() {
    let _guard = attach_general::test_guard();
    attach_general::force(true);
    force(true);

    // Build a synthetic trace of: draw(C) -> close(C,D) -> unrelated clear(Z) -> open(C,D elided) -> draw(C)
    // and verify the reduced barrier sequence implies every dependency of the unreduced sequence.
    let color = vk::Image::from_raw(1);
    let depth = vk::Image::from_raw(2);
    let c_close = Barrier::Image {
        image: color,
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::COLOR_ATTACHMENT_OPTIMAL,
        to: L::GENERAL,
        src: S::COLOR_ATTACHMENT_OUTPUT,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    };
    let d_close = Barrier::Image {
        image: depth,
        aspect: vk::ImageAspectFlags::DEPTH,
        from: L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        to: L::GENERAL,
        src: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    };
    let c_open = Barrier::Image {
        image: color,
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::COLOR_ATTACHMENT_OPTIMAL,
        src: S::COLOR_ATTACHMENT_OUTPUT,
        dst: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    };
    let d_open = Barrier::Image {
        image: depth,
        aspect: vk::ImageAspectFlags::DEPTH,
        from: L::GENERAL,
        to: L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        src: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        dst: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        src_access: A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access: A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    };

    let mut mem = SmallVec::new();
    let mut imgs = smallvec::smallvec![c_close.image_barrier().unwrap(), d_close.image_barrier().unwrap()];
    let _ = rewrite_and_fold(&mut mem, &mut imgs);
    assert!(imgs.is_empty() && mem.len() == 1);
    let folded_close = Barrier::MemoryScoped {
        src_stage: mem[0].src_stage_mask,
        dst_stage: mem[0].dst_stage_mask,
        src_access: mem[0].src_access_mask,
        dst_access: mem[0].dst_access_mask,
    };

    let mut accesses = Accesses::default();
    let w_color = Access { res: 1, write: true, stage: S::COLOR_ATTACHMENT_OUTPUT, access: A::COLOR_ATTACHMENT_WRITE };
    let r_color = Access { res: 1, write: false, stage: S::COLOR_ATTACHMENT_OUTPUT, access: A::COLOR_ATTACHMENT_READ };
    let w_depth = Access { res: 2, write: true, stage: S::LATE_FRAGMENT_TESTS, access: A::DEPTH_STENCIL_ATTACHMENT_WRITE };
    let r_depth = Access { res: 2, write: false, stage: S::EARLY_FRAGMENT_TESTS, access: A::DEPTH_STENCIL_ATTACHMENT_READ };
    let w_clear = Access { res: 3, write: true, stage: S::ALL_TRANSFER, access: A::TRANSFER_WRITE };
    accesses.insert(0, vec![w_color, w_depth]);
    accesses.insert(1, vec![w_clear]);
    accesses.insert(2, vec![r_color, r_depth]);

    let baseline = hb::Issued {
        items: vec![
            Item::Work(0),
            Item::Batch(vec![lower_barrier(&c_close), lower_barrier(&d_close)]),
            Item::Work(1),
            Item::Batch(vec![lower_barrier(&c_open), lower_barrier(&d_open)]),
            Item::Work(2),
        ],
    };
    let reduced = hb::Issued {
        items: vec![
            Item::Work(0),
            Item::Batch(vec![lower_barrier(&folded_close)]),
            Item::Work(1),
            // c_open and d_open elided by OpenTracker
            Item::Work(2),
        ],
    };
    let lost = hb::lost(&baseline, &reduced, &accesses);
    assert!(lost.is_empty(), "lost happens-before edges: {lost:?}");
}
