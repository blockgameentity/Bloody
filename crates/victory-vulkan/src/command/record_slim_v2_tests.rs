//! Deterministic unit tests for `VICTORY_RECORD_SLIM_V2`.

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::command::attach_general;
use crate::command::barrier_tight_v2::merge_memory_same_side_v2_with;
use crate::command::record::enhanced_memory_barrier_full_rust_with;
use crate::command::same_layout_v2::{OpenTracker, slim_v2_reduce_and_fold};
use crate::command::state_cache;
use crate::command::Barrier;
use crate::stream::Command;
use crate::title_barrier::later::{Later, Lowering};
use crate::title_barrier::tests_live::{SHADING, UAV, barrier as title_barrier};

#[allow(clippy::too_many_arguments)]
fn img_b(
    raw: u64,
    aspect: vk::ImageAspectFlags,
    old: L,
    new: L,
    src_s: S,
    dst_s: S,
    src_a: A,
    dst_a: A,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(vk::Image::from_raw(raw))
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1))
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(src_s)
        .dst_stage_mask(dst_s)
        .src_access_mask(src_a)
        .dst_access_mask(dst_a)
}

#[test]
fn switch_parsing_defaults_off_and_accepts_truthy_values() {
    assert!(!enabled_with(None));
    assert!(!enabled_with(Some("")));
    assert!(!enabled_with(Some("0")));
    assert!(!enabled_with(Some("off")));
    assert!(!enabled_with(Some("false")));
    assert!(!enabled_with(Some("2")));
    assert!(enabled_with(Some("1")));
    assert!(enabled_with(Some(" 1 ")));
    assert!(enabled_with(Some("on")));
    assert!(enabled_with(Some("true")));
}

#[test]
fn single_pass_folds_same_layout_attachments_and_keeps_transitions() {
    let _g = attach_general::test_guard();
    attach_general::force(true);
    force(true);

    // 1. Lone same-layout color attachment folds into 1 MemoryBarrier2.
    let mut mem: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = SmallVec::new();
    let mut imgs = smallvec![img_b(
        1,
        vk::ImageAspectFlags::COLOR,
        L::COLOR_ATTACHMENT_OPTIMAL,
        L::COLOR_ATTACHMENT_OPTIMAL,
        S::COLOR_ATTACHMENT_OUTPUT,
        S::FRAGMENT_SHADER,
        A::COLOR_ATTACHMENT_WRITE,
        A::SHADER_SAMPLED_READ,
    )];
    let _ = slim_v2_reduce_and_fold(&mut mem, &mut imgs);
    assert!(imgs.is_empty(), "lone same-layout attachment must fold");
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(mem[0].dst_stage_mask, S::FRAGMENT_SHADER);
    assert_eq!(mem[0].src_access_mask, A::COLOR_ATTACHMENT_WRITE);
    assert_eq!(mem[0].dst_access_mask, A::SHADER_SAMPLED_READ);

    // 2. Mixed color + depth + real layout transition + queue transfer.
    let mut mem2: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = SmallVec::new();
    let mut imgs2 = smallvec![
        img_b(
            10,
            vk::ImageAspectFlags::COLOR,
            L::COLOR_ATTACHMENT_OPTIMAL,
            L::COLOR_ATTACHMENT_OPTIMAL,
            S::COLOR_ATTACHMENT_OUTPUT,
            S::COMPUTE_SHADER,
            A::COLOR_ATTACHMENT_WRITE,
            A::SHADER_READ,
        ),
        img_b(
            11,
            vk::ImageAspectFlags::DEPTH,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            S::COMPUTE_SHADER,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            A::SHADER_READ,
        ),
        img_b(
            12,
            vk::ImageAspectFlags::COLOR,
            L::UNDEFINED,
            L::GENERAL,
            S::NONE,
            S::COMPUTE_SHADER,
            A::NONE,
            A::SHADER_WRITE,
        ),
        img_b(
            13,
            vk::ImageAspectFlags::COLOR,
            L::GENERAL,
            L::GENERAL,
            S::COMPUTE_SHADER,
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            A::SHADER_READ,
        )
        .src_queue_family_index(0)
        .dst_queue_family_index(1),
    ];
    let _ = slim_v2_reduce_and_fold(&mut mem2, &mut imgs2);
    assert_eq!(mem2.len(), 1, "color+depth fold into one memory barrier");
    assert_eq!(
        mem2[0].src_stage_mask,
        S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS
    );
    assert_eq!(imgs2.len(), 2, "layout transition and queue transfer must stay");
    assert_eq!(imgs2[0].image.as_raw(), 12);
    assert_eq!(imgs2[1].image.as_raw(), 13);

    // 3. Single memory barrier fast path drops empty no-op and preserves real one.
    let mut empty_mem = smallvec![vk::MemoryBarrier2::default()];
    let mut no_imgs = SmallVec::new();
    let _ = slim_v2_reduce_and_fold(&mut empty_mem, &mut no_imgs);
    assert!(empty_mem.is_empty());

    let real = vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_WRITE)
        .dst_access_mask(A::SHADER_READ);
    let mut one_mem = smallvec![real];
    let _ = slim_v2_reduce_and_fold(&mut one_mem, &mut no_imgs);
    assert_eq!(one_mem.len(), 1);
}

#[test]
fn enhanced_drops_pure_half_open_read_only_batch_but_keeps_aliased_writes() {
    const PIXEL: u32 = 0x10;
    const COMPUTE: u32 = 0x80;
    const ACC_COMMON: u32 = 0;
    const ACC_UAV: u32 = 0x10;
    const ACC_DS_READ: u32 = 0x40;
    const ACC_SRV: u32 = 0x80;
    const ACC_INDIRECT: u32 = 0x200;
    const NO_ACCESS: u32 = 0x8000_0000;

    // Two unrelated half-open pure reads: ending SRV read of A + starting SRV read of B.
    let pure_reads = [
        [PIXEL, 0, ACC_SRV, NO_ACCESS],
        [0, COMPUTE, NO_ACCESS, ACC_SRV],
    ];
    let (legacy, _) = enhanced_memory_barrier_full_rust_with(&pure_reads, true, true, false, false);
    assert!(legacy.is_some(), "legacy synthesizes cross-stage barrier");
    let (slim, _) = enhanced_memory_barrier_full_rust_with(&pure_reads, true, true, false, true);
    assert!(slim.is_none(), "slim v2 drops pure half-open read-only batch");

    // Aliased-memory handoff with a UAV write MUST stay kept!
    let aliased_write = [
        [COMPUTE, 0, ACC_UAV, NO_ACCESS],
        [0, PIXEL, NO_ACCESS, ACC_SRV],
    ];
    let (kept_uav, _) = enhanced_memory_barrier_full_rust_with(&aliased_write, true, true, false, true);
    assert!(kept_uav.is_some(), "aliased write -> read must be kept");

    // COMMON (0) is conservatively treated as a possible write and MUST stay kept.
    let with_common = [
        [COMPUTE, 0, ACC_COMMON, NO_ACCESS],
        [0, PIXEL, NO_ACCESS, ACC_SRV],
    ];
    assert!(enhanced_memory_barrier_full_rust_with(&with_common, true, true, false, true).0.is_some());

    // DS_READ (0x40) may close a depth pass and MUST stay kept.
    let with_ds_read = [
        [PIXEL, 0, ACC_DS_READ, NO_ACCESS],
        [0, COMPUTE, NO_ACCESS, ACC_SRV],
    ];
    assert!(enhanced_memory_barrier_full_rust_with(&with_ds_read, true, true, false, true).0.is_some());

    // INDIRECT_ARGUMENT (0x200) MUST stay kept.
    let with_indirect = [
        [PIXEL, 0, ACC_SRV, NO_ACCESS],
        [0, 0x800, NO_ACCESS, ACC_INDIRECT],
    ];
    assert!(enhanced_memory_barrier_full_rust_with(&with_indirect, true, true, false, true).0.is_some());
}

#[test]
fn merge_memory_same_side_v2_merges_shader_read_subsets_safely() {
    let mem = |ss, ds, sa, da| {
        vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .dst_stage_mask(ds)
            .src_access_mask(sa)
            .dst_access_mask(da)
    };
    let a = mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let b = mem(S::TRANSFER, S::FRAGMENT_SHADER, A::TRANSFER_WRITE, A::SHADER_SAMPLED_READ);
    let mut off = smallvec![a, b];
    assert_eq!(merge_memory_same_side_v2_with(&mut off, false), 0);
    assert_eq!(off.len(), 2);

    let mut on = smallvec![a, b];
    assert_eq!(merge_memory_same_side_v2_with(&mut on, true), 1);
    assert_eq!(on.len(), 1);
    assert_eq!(on[0].src_stage_mask, S::COMPUTE_SHADER | S::TRANSFER);
    assert_eq!(on[0].dst_stage_mask, S::FRAGMENT_SHADER);
    assert_eq!(on[0].dst_access_mask, A::SHADER_READ);

    // Reject cross-polluting access on non-shared side (SHADER_WRITE valid on both CS and FS).
    let cross_a = mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let cross_b = mem(S::VERTEX_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_SAMPLED_READ);
    let mut rej = smallvec![cross_a, cross_b];
    assert_eq!(merge_memory_same_side_v2_with(&mut rej, true), 0);
}

#[test]
fn barrier_keep_state_tracks_slim_v2() {
    let _g = attach_general::test_guard();
    force(true);
    assert!(state_cache::barrier_keep_state());
}

#[test]
fn open_tracker_slim_v2_keeps_16_mem_barriers() {
    let _g = attach_general::test_guard();
    attach_general::force(true);
    force(true);

    let img = vk::Image::from_raw(0x700);
    crate::target_layout::set_writer(img, L::GENERAL, crate::target_layout::TargetWriter::COMPUTE);
    let mut tracker = OpenTracker::new(true);
    tracker.note_flushed(&Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::SHADER_WRITE,
        dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    });
    // Push 10 unrelated barriers: legacy cap 8 evicts entry 0; v2 cap 16 retains it.
    for _ in 0..10 {
        tracker.note_flushed(&Barrier::MemoryScoped {
            src_stage: S::COPY,
            dst_stage: S::COMPUTE_SHADER,
            src_access: A::TRANSFER_WRITE,
            dst_access: A::SHADER_READ,
        });
    }
    let mut opens = vec![Barrier::Image {
        image: img,
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::COLOR_ATTACHMENT_OPTIMAL,
        src: S::COMPUTE_SHADER,
        dst: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::SHADER_WRITE,
        dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
    }];
    tracker.filter_open(&mut opens);
    assert!(opens.is_empty(), "16-entry flushed_mem window retains entry across 10 barriers");
}

#[test]
fn later_preserves_disjoint_stages_across_exact_image_barrier() {
    let cs_img = Barrier::Image {
        image: vk::Image::from_raw(0x900),
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::GENERAL,
        src: S::COMPUTE_SHADER,
        dst: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    };
    let cmds = [
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![title_barrier(SHADING, UAV, SHADING, UAV)]), // 1
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![title_barrier(SHADING, UAV, SHADING, UAV), cs_img]), // 3
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![title_barrier(SHADING, UAV, SHADING, UAV)]), // 5
    ];
    let mut lowering = Lowering::default();
    let legacy = Later::plan_full(&cmds, &mut lowering, |_, _| true, |_| false, false, false).unwrap();
    let slim = Later::plan_full(&cmds, &mut lowering, |_, _| true, |_| false, false, true).unwrap();

    // Legacy zeroes `live` at barrier 3 because of `cs_img`, leaving barrier 1 untrimmed.
    assert_eq!(legacy.of(1), &[0]);
    // Slim v2 clears only CS|IND for `cs_img`, so graphics columns of barrier 1 are trimmed!
    let cols1 = slim.of(1)[0];
    assert_ne!(cols1, 0, "disjoint graphics stages must be trimmed across CS-only image barrier");
    let cs_col = 1u16 << 8;
    let ind_col = 1u16 << 0;
    assert_eq!(cols1 & (cs_col | ind_col), 0, "CS and IND must stay preserved for cs_img");
}

#[test]
#[cfg(target_os = "linux")]
fn mixed_barriers_shape_drops_all_same_layout_image_entries() {
    use crate::command::Ring;
    use crate::device::mock;
    use crate::stream::Stream;
    use crate::target_layout::{LayoutMap, with_local_layouts};

    let _g = attach_general::test_guard();
    attach_general::force(true);
    let shape = crate::command::shapes::shapes()
        .into_iter()
        .find(|s| s.name == "mixed barriers")
        .unwrap();
    let stream = Stream::from_commands((shape.make)());
    let mut ring = Ring::new(mock::device(), 1).unwrap();
    mock::quiet(true);

    let field = |name: &str| {
        crate::barrier_census::fields()
            .into_iter()
            .find(|(k, _)| k == name)
            .map_or(0, |(_, v)| v)
    };

    force(false);
    crate::command::same_layout_v2::force(false);
    let img0 = field("barrier_image_entries");
    let mem0 = field("barrier_memory_entries");
    let _ = ring.record_in_place(&mut [()], &[stream.len()], &|_, (), c| {
        with_local_layouts(LayoutMap::default(), || stream.record_with(c, None)).0
    });
    let off_img = field("barrier_image_entries") - img0;
    let off_mem = field("barrier_memory_entries") - mem0;

    force(true);
    let img1 = field("barrier_image_entries");
    let mem1 = field("barrier_memory_entries");
    let _ = ring.record_in_place(&mut [()], &[stream.len()], &|_, (), c| {
        with_local_layouts(LayoutMap::default(), || stream.record_with(c, None)).0
    });
    let on_img = field("barrier_image_entries") - img1;
    let on_mem = field("barrier_memory_entries") - mem1;

    println!("MIXED_SHAPE off: mem={off_mem} img={off_img} | slim_v2: mem={on_mem} img={on_img}");
    assert!(off_img > 0, "baseline should emit same-layout image barriers");
    assert_eq!(on_img, 0, "slim_v2 must fold all same-layout attachment image barriers");
    assert!(on_mem <= off_mem + 64, "folded barriers must stay coalesced");
}
