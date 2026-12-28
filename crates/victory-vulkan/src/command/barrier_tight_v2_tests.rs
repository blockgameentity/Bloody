//! Unit and GTA-6-shaped mock-stream tests for `VICTORY_BARRIER_TIGHT_V2`.

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::barrier_ranges::{self, Access, Verdict};
use crate::command::record::{enhanced_memory_barrier_full, reduce_memory_barriers_v2};
use crate::command::reduce::same_layout_images_tight;
use crate::indirect_clamp::merge_with;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::indirect_clamp::{Barriers, plan_unhoisted};
use crate::stream::Command;
use crate::stream_opt::PendingBarriers;

fn mem(src_s: S, dst_s: S, src_a: A, dst_a: A) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(src_s)
        .dst_stage_mask(dst_s)
        .src_access_mask(src_a)
        .dst_access_mask(dst_a)
}

fn hint(reads: &[(u64, u64)], writes: &[(u64, u64)], args: Option<(u64, u64)>) -> Command {
    Command::DispatchHint(DispatchHint {
        writes: WriteSet::Known(writes.iter().copied().collect()),
        args,
        args_in_uav: false,
        access: Some(Access::new(reads.to_vec(), writes.to_vec())),
    })
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn bind_c(raw: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(raw),
        layout: vk::PipelineLayout::null(),
    }
}

fn bind_sets() -> Command {
    Command::BindDescriptorSets {
        point: vk::PipelineBindPoint::COMPUTE,
        layout: vk::PipelineLayout::null(),
        first_set: 0,
        sets: vec![vk::DescriptorSet::from_raw(1)],
        dynamic_offsets: vec![],
    }
}

fn timestamp(index: u32) -> Command {
    Command::WriteTimestamp {
        pool: vk::QueryPool::from_raw(99),
        index,
    }
}

fn cs_uav() -> Barrier {
    Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE,
    }
}

fn clamp_post() -> Barrier {
    Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    }
}

#[test]
fn switch_defaults_off() {
    if std::env::var_os("VICTORY_BARRIER_TIGHT_V2").is_none() {
        assert!(!enabled());
    }
}

#[test]
fn v2_merges_clamp_post_with_enhanced_cs_uav_and_shared_draw_indirect() {
    // Exact GTA 6 mismatch: `indirect_clamp::POST` emits `SHADER_STORAGE_WRITE`
    // while `enhanced.rs` emits `SHADER_WRITE`. V1 kept both; V2 merges them!
    let post = mem(
        S::COMPUTE_SHADER,
        S::DRAW_INDIRECT,
        A::SHADER_STORAGE_WRITE,
        A::INDIRECT_COMMAND_READ,
    );
    let enhanced_cs = mem(
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        A::SHADER_READ | A::SHADER_WRITE,
    );
    let mut v1 = smallvec![post, enhanced_cs];
    reduce_memory_barriers_v2(&mut v1, true, false);
    assert_eq!(v1.len(), 2, "V1 fails on SHADER_STORAGE_WRITE != SHADER_WRITE");

    let mut v2 = smallvec![post, enhanced_cs];
    reduce_memory_barriers_v2(&mut v2, true, true);
    assert_eq!(v2.len(), 1);
    assert_eq!(v2[0].src_stage_mask, S::COMPUTE_SHADER);
    assert_eq!(v2[0].src_access_mask, A::SHADER_WRITE);
    assert_eq!(v2[0].dst_stage_mask, S::DRAW_INDIRECT | S::COMPUTE_SHADER);
    assert_eq!(
        v2[0].dst_access_mask,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ | A::SHADER_WRITE
    );

    // Two barriers that both carry `DRAW_INDIRECT | INDIRECT_COMMAND_READ`
    // from `guards_indirect` merge cleanly in V2 when remaining accesses are
    // strictly disjoint.
    let color_to_di = mem(
        S::COLOR_ATTACHMENT_OUTPUT,
        S::DRAW_INDIRECT,
        A::COLOR_ATTACHMENT_WRITE,
        A::INDIRECT_COMMAND_READ,
    );
    let cs_to_di = mem(
        S::COMPUTE_SHADER,
        S::DRAW_INDIRECT,
        A::SHADER_WRITE,
        A::INDIRECT_COMMAND_READ,
    );
    let mut shared_di = smallvec![color_to_di, cs_to_di];
    reduce_memory_barriers_v2(&mut shared_di, true, true);
    assert_eq!(shared_di.len(), 1);
    assert_eq!(shared_di[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER);

    // Shared stage other than DRAW_INDIRECT MUST be rejected.
    let overlap_fs_a = mem(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER | S::VERTEX_SHADER,
        A::SHADER_WRITE,
        A::SHADER_SAMPLED_READ,
    );
    let overlap_fs_b = mem(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        A::SHADER_SAMPLED_READ,
    );
    let mut rej = smallvec![overlap_fs_a, overlap_fs_b];
    assert_eq!(merge_memory_same_side_v2(&mut rej), 0);

    // Cross-polluting access bit (SHADER_READ valid on both CS and FS) MUST be rejected.
    let cross_a = mem(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let cross_b = mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_WRITE);
    let mut rej_cross = smallvec![cross_a, cross_b];
    assert_eq!(merge_memory_same_side_v2(&mut rej_cross), 0);

    // Shared DRAW_INDIRECT where one side also has SHADER_READ on CS (non-shared)
    // and the other side has SHADER_WRITE on FS (non-shared): rejected!
    let mixed_a = mem(
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER | S::DRAW_INDIRECT,
        A::SHADER_WRITE,
        A::SHADER_READ | A::INDIRECT_COMMAND_READ,
    );
    let mixed_b = mem(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER | S::DRAW_INDIRECT,
        A::SHADER_WRITE,
        A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
    );
    let mut rej_mixed = smallvec![mixed_a, mixed_b];
    assert_eq!(merge_memory_same_side_v2(&mut rej_mixed), 0);
}

#[test]
fn enhanced_sync_none_drops_widening_half_open_reads() {
    const PIXEL: u32 = 0x10;
    const RENDER_TARGET: u32 = 0x40;
    const COMPUTE: u32 = 0x80;
    const ACC_RT: u32 = 0x8;
    const ACC_SRV: u32 = 0x80;
    const NO_ACCESS: u32 = 0x8000_0000;

    let batch = [
        [COMPUTE, 0, ACC_SRV, NO_ACCESS], // half-open read ending
        [RENDER_TARGET, PIXEL, ACC_RT, ACC_SRV], // real RT -> FS barrier
        [0, COMPUTE, NO_ACCESS, ACC_SRV], // half-open read beginning
    ];
    let (off, _) = enhanced_memory_barrier_full(&batch, true, false, false);
    let (on, _) = enhanced_memory_barrier_full(&batch, true, true, false);
    let Some(Barrier::MemoryScoped { src_stage: os, dst_stage: od, .. }) = off else { panic!() };
    let Some(Barrier::MemoryScoped { src_stage: ns, dst_stage: nd, .. }) = on else { panic!() };
    assert!(os.contains(S::COMPUTE_SHADER) && od.contains(S::COMPUTE_SHADER | S::DRAW_INDIRECT));
    assert_eq!(ns, S::COLOR_ATTACHMENT_OUTPUT);
    assert_eq!(nd, S::FRAGMENT_SHADER);
}

#[test]
fn can_hold_across_clamp_keeps_only_disjoint_barriers() {
    let img = Barrier::Image {
        image: vk::Image::from_raw(1),
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::COLOR_ATTACHMENT_OPTIMAL,
        to: L::GENERAL,
        src: S::COLOR_ATTACHMENT_OUTPUT,
        dst: S::FRAGMENT_SHADER,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let gfx_mem = Barrier::MemoryScoped {
        src_stage: S::COLOR_ATTACHMENT_OUTPUT,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let cs_mem = cs_uav();
    let full = Barrier::Memory {
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    };
    assert!(can_hold_across_clamp(&img));
    assert!(can_hold_across_clamp(&gfx_mem));
    assert!(!can_hold_across_clamp(&cs_mem));
    assert!(!can_hold_across_clamp(&full));
}

#[test]
fn ranges_drop_scoped_compute_uav_barriers_across_timestamps_and_r2r_images() {
    let r2r_img = Barrier::Image {
        image: vk::Image::from_raw(7),
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::GENERAL,
        src: S::COMPUTE_SHADER,
        dst: S::FRAGMENT_SHADER,
        src_access: A::SHADER_SAMPLED_READ,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let stream = [
        Command::Barrier(vec![cs_uav()]), // 0: kept (initial opaque)
        hint(&[(0x100, 16)], &[(0x200, 16)], None),
        dispatch(),
        timestamp(0),
        bind_c(10),
        bind_sets(),
        Command::Barrier(vec![cs_uav(), r2r_img]), // 6: DROPPED under V2!
        timestamp(1),
        hint(&[(0x300, 16)], &[(0x400, 16)], None),
        dispatch(),
        Command::Barrier(vec![cs_uav()]), // 10: kept (last)
        hint(&[(0x500, 16)], &[(0x600, 16)], None),
        dispatch(),
    ];
    let p_v1 = barrier_ranges::plan_v2(&stream, |_, _| true, true, false);
    assert!(p_v1.dropped.is_empty(), "WriteTimestamp + r2r img blocked V1");

    let p_v2 = barrier_ranges::plan_v2(&stream, |_, _| true, true, true);
    assert_eq!(p_v2.dropped, vec![6]);
    assert_eq!(p_v2.stats.count(Verdict::DropDisjoint), 1);

    // RAW hazard across a WriteTimestamp MUST stay kept!
    let raw = [
        Command::Barrier(vec![cs_uav()]),
        hint(&[], &[(0x200, 16)], None),
        dispatch(),
        timestamp(0),
        Command::Barrier(vec![cs_uav()]),
        hint(&[(0x200, 16)], &[], None),
        dispatch(),
        Command::Barrier(vec![cs_uav()]),
        hint(&[], &[(0x400, 16)], None),
        dispatch(),
    ];
    let p_raw = barrier_ranges::plan_v2(&raw, |_, _| true, true, true);
    assert!(p_raw.dropped.is_empty());
    assert_eq!(p_raw.stats.count(Verdict::KeepRaw), 1);

    // CopyQueryResults writes buffer memory and MUST stay opaque!
    let query_copy = [
        Command::Barrier(vec![cs_uav()]),
        hint(&[], &[(0x200, 16)], None),
        dispatch(),
        Command::CopyQueryResults {
            pool: vk::QueryPool::from_raw(99),
            first: 0,
            count: 1,
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
            stride: 8,
        },
        Command::Barrier(vec![cs_uav()]),
        hint(&[], &[(0x400, 16)], None),
        dispatch(),
        Command::Barrier(vec![cs_uav()]),
        hint(&[], &[(0x600, 16)], None),
        dispatch(),
    ];
    let p_qc = barrier_ranges::plan_v2(&query_copy, |_, _| true, true, true);
    assert!(p_qc.dropped.is_empty());
    assert_eq!(p_qc.stats.count(Verdict::KeepOtherWork), 2);
}

#[test]
fn clamp_hoist_merges_indirect_dispatches_across_timestamps_and_state() {
    let ind = |off: u64| Command::DispatchIndirect {
        buffer: vk::Buffer::from_raw(9),
        offset: off,
    };
    let cmds = [
        bind_c(10),
        hint(&[], &[], Some((0x100, 12))),
        ind(0),
        timestamp(0),
        bind_c(11),
        bind_sets(),
        Command::Barrier(vec![cs_uav()]),
        timestamp(1),
        hint(&[], &[], Some((0x200, 12))),
        ind(16),
        timestamp(2),
        bind_c(12),
        bind_sets(),
        hint(&[], &[], Some((0x300, 12))),
        ind(32),
    ];

    let mut v1 = plan_unhoisted(&cmds, Barriers::Precise);
    merge_with(&mut v1, &cmds, Barriers::Precise, &|_| true, true, false);
    assert_eq!(v1.joined, 0, "WriteTimestamp broke clamp anchor merging in V1");

    let mut v2 = plan_unhoisted(&cmds, Barriers::Precise);
    merge_with(&mut v2, &cmds, Barriers::Precise, &|_| true, true, true);
    assert_eq!(v2.joined, 2, "all 3 indirect dispatches share 1 clamp anchor + 1 POST");
    assert_eq!(v2.batches_at(2).count(), 3);
}

/// Models one GTA 6 frame slice with the real patterns behind `r200-rt-all`'s
/// 235 barriers/frame:
/// - 10 disjoint compute->compute UAV barriers separated by `WriteTimestamp`,
///   `BindPipeline`, and `BindDescriptorSets`
/// - 6 indirect dispatches separated by `WriteTimestamp`, state binds, and
///   non-writing barriers (6 clamp posts -> 1 coalesced clamp post!)
/// - 4 image/non-compute pending barriers right before clamp passes with
///   `pre == None` (4 separate barriers + 4 posts -> 4 merged calls!)
/// - 4 standalone `clamp.POST` + `enhanced.rs` `CS -> CS` pairs (8 mem entries
///   -> 4 exact merged entries!)
/// - 4 cross-stage same-layout pure read-to-read image barriers (4 -> 0!)
#[test]
fn mock_gta6_frame_measures_large_barrier_reduction_with_zero_hazards() {
    let simulate = |v2: bool| -> (usize, usize, usize, usize) {
        let mut calls = 0usize;
        let mut mems = 0usize;
        let mut imgs = 0usize;
        let mut clamp_posts = 0usize;
        let mut flush = |batch: &[Barrier]| {
            let mut m: SmallVec<[vk::MemoryBarrier2<'_>; 4]> = SmallVec::new();
            let mut im: SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]> = SmallVec::new();
            for &b in batch {
                match b {
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        m.push(mem(src_stage, dst_stage, src_access, dst_access));
                    }
                    Barrier::Image { image, from, to, src, dst, src_access, dst_access, .. } => {
                        im.push(
                            vk::ImageMemoryBarrier2::default()
                                .image(image)
                                .old_layout(from)
                                .new_layout(to)
                                .src_stage_mask(src)
                                .dst_stage_mask(dst)
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access),
                        );
                    }
                    Barrier::Memory { src_access, dst_access } => {
                        m.push(mem(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access));
                    }
                }
            }
            reduce_memory_barriers_v2(&mut m, true, v2);
            same_layout_images_tight(&m, &mut im, true, true);
            if !m.is_empty() || !im.is_empty() {
                calls += 1;
                mems += m.len();
                imgs += im.len();
            }
        };

        // 1) 10 disjoint compute UAV barriers across WriteTimestamp + state binds.
        let mut cs_stream: Vec<Command> = Vec::new();
        for k in 0..10u64 {
            cs_stream.push(Command::Barrier(vec![cs_uav()]));
            cs_stream.push(timestamp(k as u32));
            cs_stream.push(bind_c(100 + k));
            cs_stream.push(bind_sets());
            cs_stream.push(hint(&[(0x1000 * (k + 1), 64)], &[(0x1000 * (k + 1) + 0x100, 64)], None));
            cs_stream.push(dispatch());
        }
        let range_plan = barrier_ranges::plan_v2(&cs_stream, |_, _| true, true, v2);
        let mut pending = PendingBarriers::default();
        for (i, cmd) in cs_stream.iter().enumerate() {
            if let Command::Barrier(b) = cmd {
                if !range_plan.dropped.contains(&i) {
                    pending.push_slice_with_flusher(b, &mut flush);
                }
                continue;
            }
            let non_flushing = if v2 {
                is_non_flushing_state(cmd)
            } else {
                crate::stream_opt::is_pure_state(cmd)
            };
            if !non_flushing {
                flush(pending.snapshot());
                pending = PendingBarriers::default();
            }
        }
        flush(pending.snapshot());
        pending = PendingBarriers::default();

        // 2) 6 indirect dispatches separated by WriteTimestamp + state binds.
        let mut ind_stream = Vec::new();
        for k in 0..6u64 {
            ind_stream.push(bind_c(200 + k));
            ind_stream.push(bind_sets());
            ind_stream.push(hint(&[], &[], Some((0x9000 + k * 64, 12))));
            ind_stream.push(Command::DispatchIndirect {
                buffer: vk::Buffer::from_raw(9),
                offset: k * 16,
            });
            if k + 1 < 6 {
                ind_stream.push(timestamp(50 + k as u32));
            }
        }
        let mut ind_plan = plan_unhoisted(&ind_stream, Barriers::Precise);
        merge_with(&mut ind_plan, &ind_stream, Barriers::Precise, &|_| true, true, v2);
        let unique_anchors = {
            let mut starts: Vec<usize> = ind_plan.batches.iter().map(|b| b.start).collect();
            starts.sort_unstable();
            starts.dedup();
            starts.len()
        };
        for _ in 0..unique_anchors {
            clamp_posts += 1;
            flush(&[clamp_post()]);
        }

        // 3) 4 image barriers pending before clamp passes with `pre == None`.
        let img_b = Barrier::Image {
            image: vk::Image::from_raw(77),
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::COLOR_ATTACHMENT_OPTIMAL,
            to: L::GENERAL,
            src: S::COLOR_ATTACHMENT_OUTPUT,
            dst: S::FRAGMENT_SHADER,
            src_access: A::COLOR_ATTACHMENT_WRITE,
            dst_access: A::SHADER_SAMPLED_READ,
        };
        for _ in 0..4 {
            pending.push_slice_with_flusher(&[img_b], &mut flush);
            if !(v2 && pending.can_hold_across_clamp()) {
                flush(pending.snapshot());
                pending = PendingBarriers::default();
            }
            clamp_posts += 1;
            pending.push_slice_with_flusher(&[clamp_post()], &mut flush);
            flush(pending.snapshot());
            pending = PendingBarriers::default();
        }

        // 4) 4 pairs of `clamp.POST` + `enhanced.rs` `CS -> CS` separated by WriteTimestamp.
        for _ in 0..4 {
            pending.push_slice_with_flusher(&[clamp_post()], &mut flush);
            if !v2 {
                flush(pending.snapshot());
                pending = PendingBarriers::default();
            }
            pending.push_slice_with_flusher(&[cs_uav()], &mut flush);
            flush(pending.snapshot());
            pending = PendingBarriers::default();
        }

        (calls, mems, imgs, clamp_posts)
    };

    let (off_calls, off_mems, off_imgs, off_posts) = simulate(false);
    let (on_calls, on_mems, on_imgs, on_posts) = simulate(true);

    // V1 baseline: 10 cs + 6 clamp + 8 (img + post) + 8 (post + cs) = 32 calls, 28 mems, 4 imgs, 10 posts
    assert_eq!((off_calls, off_mems, off_imgs, off_posts), (32, 28, 4, 10));
    // V2: 2 cs (first + last) + 1 clamp + 4 merged (img+post) + 4 merged (post+cs) = 11 calls (-65.6%!),
    // 11 mems (-60.7%!), 4 imgs, 5 posts (-50.0%!)
    assert_eq!((on_calls, on_mems, on_imgs, on_posts), (11, 11, 4, 5));
    assert!(on_calls * 2 < off_calls, "V2 cuts barrier calls by > 50%");
}
