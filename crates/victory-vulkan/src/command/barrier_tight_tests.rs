//! Unit and mock-command-buffer tests for `VICTORY_BARRIER_TIGHT`.

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::barrier_ranges::{self, Access, Verdict};
use crate::command::record::reduce_memory_barriers_with;
use crate::command::reduce::same_layout_images_tight;
use crate::command::whole;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::Command;
use crate::stream_opt::PendingBarriers;

fn img_barrier(
    raw: u64,
    old: L,
    new: L,
    src_s: S,
    dst_s: S,
    src_a: A,
    dst_a: A,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(vk::Image::from_raw(raw))
        .subresource_range(whole())
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(src_s)
        .dst_stage_mask(dst_s)
        .src_access_mask(src_a)
        .dst_access_mask(dst_a)
}

fn mem_barrier(src_s: S, dst_s: S, src_a: A, dst_a: A) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(src_s)
        .dst_stage_mask(dst_s)
        .src_access_mask(src_a)
        .dst_access_mask(dst_a)
}

fn hint(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> Command {
    Command::DispatchHint(DispatchHint {
        writes: WriteSet::Unknown,
        args: None,
        args_in_uav: true,
        access: Some(Access::new(reads.to_vec(), writes.to_vec())),
    })
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn cs_uav_barrier() -> Command {
    Command::Barrier(vec![Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE,
    }])
}

#[test]
fn switch_defaults_on() {
    if std::env::var_os("VICTORY_BARRIER_TIGHT").is_none() {
        assert!(enabled());
    }
}

#[test]
fn cross_stage_same_layout_r2r_drops_only_pure_read_to_read() {
    // Cross-stage read-to-read (compute read -> fragment sampled read), same layout.
    let cross_r2r = img_barrier(
        1,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_SAMPLED_READ,
        A::SHADER_SAMPLED_READ,
    );
    // Must keep: write on src (RAW), write on dst (WAR), exec-only (NONE/NONE),
    // layout transition, queue transfer, p_next, unmodelled access, empty stage.
    let raw = img_barrier(
        2,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_WRITE,
        A::SHADER_READ,
    );
    let war = img_barrier(
        3,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
        A::SHADER_WRITE,
    );
    let exec_only = img_barrier(
        4,
        L::GENERAL,
        L::GENERAL,
        S::COPY,
        S::COMPUTE_SHADER,
        A::NONE,
        A::NONE,
    );
    let layout_change = img_barrier(
        5,
        L::GENERAL,
        L::COLOR_ATTACHMENT_OPTIMAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
        A::SHADER_READ,
    );
    let qfot = img_barrier(
        6,
        L::GENERAL,
        L::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
        A::SHADER_READ,
    )
    .src_queue_family_index(0)
    .dst_queue_family_index(1);
    let marker = 0u32;
    let mut with_p_next = cross_r2r;
    with_p_next.p_next = (&marker as *const u32).cast();
    let host_acc = img_barrier(
        7,
        L::GENERAL,
        L::GENERAL,
        S::HOST,
        S::FRAGMENT_SHADER,
        A::HOST_READ,
        A::SHADER_READ,
    );
    let empty_src_stage = img_barrier(
        8,
        L::GENERAL,
        L::GENERAL,
        S::NONE,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
        A::SHADER_READ,
    );

    let all = smallvec![
        cross_r2r,
        raw,
        war,
        exec_only,
        layout_change,
        qfot,
        with_p_next,
        host_acc,
        empty_src_stage,
    ];
    let mut off = all.clone();
    assert_eq!(same_layout_images_tight(&[], &mut off, true, false), 0);
    assert_eq!(off.len(), 9);

    let mut on = all;
    assert_eq!(same_layout_images_tight(&[], &mut on, true, true), 1);
    assert_eq!(on.len(), 8);
    assert!(on.iter().all(|b| b.image.as_raw() != 1 || !b.p_next.is_null()));
}

#[test]
fn same_side_memory_merge_is_exact_and_rejects_unsound_pairs() {
    // Clamp POST (CS -> DRAW_INDIRECT, INDIRECT_COMMAND_READ) +
    // title UAV barrier (CS -> CS, SHADER_READ | SHADER_WRITE).
    let post = mem_barrier(
        S::COMPUTE_SHADER,
        S::DRAW_INDIRECT,
        A::SHADER_STORAGE_WRITE,
        A::INDIRECT_COMMAND_READ,
    );
    let cs_uav = mem_barrier(
        S::COMPUTE_SHADER,
        S::COMPUTE_SHADER,
        A::SHADER_STORAGE_WRITE,
        A::SHADER_READ | A::SHADER_WRITE,
    );
    let mut off = smallvec![post, cs_uav];
    reduce_memory_barriers_with(&mut off, false);
    assert_eq!(off.len(), 2);

    let mut on = smallvec![post, cs_uav];
    reduce_memory_barriers_with(&mut on, true);
    assert_eq!(on.len(), 1);
    assert_eq!(on[0].src_stage_mask, S::COMPUTE_SHADER);
    assert_eq!(on[0].dst_stage_mask, S::DRAW_INDIRECT | S::COMPUTE_SHADER);
    assert_eq!(on[0].src_access_mask, A::SHADER_STORAGE_WRITE);
    assert_eq!(
        on[0].dst_access_mask,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ | A::SHADER_WRITE
    );

    // Symmetric same-dst merge: COLOR_ATTACHMENT_OUTPUT -> FS + CS -> FS.
    let from_color = mem_barrier(
        S::COLOR_ATTACHMENT_OUTPUT,
        S::FRAGMENT_SHADER,
        A::COLOR_ATTACHMENT_WRITE,
        A::SHADER_SAMPLED_READ,
    );
    let from_cs = mem_barrier(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_STORAGE_WRITE,
        A::SHADER_SAMPLED_READ,
    );
    let mut sym = smallvec![from_color, from_cs];
    reduce_memory_barriers_with(&mut sym, true);
    assert_eq!(sym.len(), 1);
    assert_eq!(sym[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER);
    assert_eq!(sym[0].dst_stage_mask, S::FRAGMENT_SHADER);
    assert_eq!(sym[0].src_access_mask, A::COLOR_ATTACHMENT_WRITE | A::SHADER_STORAGE_WRITE);
    assert_eq!(sym[0].dst_access_mask, A::SHADER_SAMPLED_READ);

    // Reject: overlapping dst stages (FS in both), MEMORY_READ/WRITE, ALL_COMMANDS.
    let overlap_a = mem_barrier(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER | S::VERTEX_SHADER,
        A::SHADER_STORAGE_WRITE,
        A::SHADER_SAMPLED_READ,
    );
    let overlap_b = mem_barrier(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_STORAGE_WRITE,
        A::SHADER_STORAGE_READ,
    );
    let mut rej = smallvec![overlap_a, overlap_b];
    assert_eq!(merge_memory_same_side(&mut rej), 0);

    // Shared MEMORY_WRITE on the identical src side is exact when the merged dst accesses stay disjoint.
    let shared_src_a = mem_barrier(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::MEMORY_WRITE, A::INDIRECT_COMMAND_READ);
    let shared_src_b = mem_barrier(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::MEMORY_WRITE, A::SHADER_READ);
    let mut ok_shared = smallvec![shared_src_a, shared_src_b];
    assert_eq!(merge_memory_same_side(&mut ok_shared), 1);
    assert_eq!(ok_shared[0].dst_stage_mask, S::DRAW_INDIRECT | S::COMPUTE_SHADER);
    assert_eq!(ok_shared[0].dst_access_mask, A::INDIRECT_COMMAND_READ | A::SHADER_READ);

    // Reject: generic MEMORY_READ on the merged dst side (would cross-pollute).
    let generic_dst_a = mem_barrier(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_WRITE, A::MEMORY_READ);
    let generic_dst_b = mem_barrier(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let mut rej_gen = smallvec![generic_dst_a, generic_dst_b];
    assert_eq!(merge_memory_same_side(&mut rej_gen), 0);

    let all_a = mem_barrier(S::COMPUTE_SHADER, S::ALL_COMMANDS, A::SHADER_WRITE, A::SHADER_READ);
    let all_b = mem_barrier(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_WRITE, A::INDIRECT_COMMAND_READ);
    let mut rej_all = smallvec![all_a, all_b];
    assert_eq!(merge_memory_same_side(&mut rej_all), 0);

    // Reject: cross-polluting access bit (SHADER_READ valid on both CS and FS).
    let shared_acc_a = mem_barrier(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let shared_acc_b = mem_barrier(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_WRITE);
    let mut rej_acc = smallvec![shared_acc_a, shared_acc_b];
    assert_eq!(merge_memory_same_side(&mut rej_acc), 0);
}

#[test]
fn large_memory_batch_subsumes_past_64_cap() {
    // Use 70 unique (src_stage, dst_stage) subsets of ALL_GRAPHICS/COMPUTE/TRANSFER plus one ALL_COMMANDS.
    let mut unique: SmallVec<[vk::MemoryBarrier2<'_>; 4]> = SmallVec::new();
    let stages = [
        S::VERTEX_SHADER,
        S::FRAGMENT_SHADER,
        S::COMPUTE_SHADER,
        S::COPY,
        S::EARLY_FRAGMENT_TESTS,
        S::LATE_FRAGMENT_TESTS,
        S::COLOR_ATTACHMENT_OUTPUT,
    ];
    for i in 1..71u8 {
        let mut s = S::NONE;
        for (bit, st) in stages.iter().enumerate() {
            if (i & (1 << bit)) != 0 {
                s |= *st;
            }
        }
        unique.push(mem_barrier(s, S::COMPUTE_SHADER, A::MEMORY_WRITE, A::SHADER_READ));
    }
    unique.push(mem_barrier(
        S::ALL_COMMANDS,
        S::ALL_COMMANDS,
        A::MEMORY_WRITE,
        A::MEMORY_READ | A::MEMORY_WRITE,
    ));
    let mut off = unique.clone();
    reduce_memory_barriers_with(&mut off, false);
    assert_eq!(off.len(), 71);

    let mut on = unique;
    reduce_memory_barriers_with(&mut on, true);
    assert_eq!(on.len(), 1);
    assert_eq!(on[0].src_stage_mask, S::ALL_COMMANDS);
}

#[test]
fn can_merge_front_checks_pipeline_order_disjointness() {
    let color_open = [Barrier::Image {
        image: vk::Image::from_raw(1),
        aspect: vk::ImageAspectFlags::COLOR,
        from: L::GENERAL,
        to: L::COLOR_ATTACHMENT_OPTIMAL,
        src: S::COMPUTE_SHADER,
        dst: S::COLOR_ATTACHMENT_OUTPUT,
        src_access: A::SHADER_WRITE,
        dst_access: A::COLOR_ATTACHMENT_WRITE,
    }];
    let depth_open = [Barrier::Image {
        image: vk::Image::from_raw(2),
        aspect: vk::ImageAspectFlags::DEPTH,
        from: L::GENERAL,
        to: L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        src: S::COMPUTE_SHADER,
        dst: S::EARLY_FRAGMENT_TESTS,
        src_access: A::SHADER_WRITE,
        dst_access: A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    }];
    let cs_front = [Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    }];
    let color_front = [Barrier::MemoryScoped {
        src_stage: S::COLOR_ATTACHMENT_OUTPUT,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_READ,
    }];
    let fs_front = [Barrier::MemoryScoped {
        src_stage: S::FRAGMENT_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    }];
    let all_front = [Barrier::Memory {
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    }];

    assert!(can_merge_front(&color_open, &cs_front));
    assert!(can_merge_front(&depth_open, &cs_front));
    assert!(!can_merge_front(&color_open, &color_front));
    assert!(!can_merge_front(&depth_open, &fs_front), "FRAGMENT_SHADER is logically later than EARLY_FRAGMENT_TESTS");
    assert!(!can_merge_front(&color_open, &all_front));
    assert!(!can_merge_front(&color_open, &[]));
}

#[test]
fn scoped_compute_uav_barriers_drop_when_disjoint_and_keep_hazards() {
    let disjoint = [
        cs_uav_barrier(), // kept (initial opaque)
        hint(&[(0x100, 16)], &[(0x200, 16)]),
        dispatch(),
        cs_uav_barrier(), // DROPPED under tight=true
        hint(&[(0x300, 16)], &[(0x400, 16)]),
        dispatch(),
        cs_uav_barrier(), // kept (last)
        hint(&[(0x500, 16)], &[(0x600, 16)]),
        dispatch(),
    ];
    let p_off = barrier_ranges::plan_with(&disjoint, |_, _| true, false);
    assert!(p_off.dropped.is_empty());
    let p_on = barrier_ranges::plan_with(&disjoint, |_, _| true, true);
    assert_eq!(p_on.dropped, vec![3]);
    assert_eq!(p_on.stats.count(Verdict::DropDisjoint), 1);

    // RAW hazard (dispatch 2 reads dispatch 1's write) MUST stay.
    let raw = [
        cs_uav_barrier(),
        hint(&[], &[(0x200, 16)]),
        dispatch(),
        cs_uav_barrier(),
        hint(&[(0x208, 8)], &[]),
        dispatch(),
        cs_uav_barrier(),
        hint(&[], &[(0x400, 16)]),
        dispatch(),
    ];
    let p_raw = barrier_ranges::plan_with(&raw, |_, _| true, true);
    assert!(p_raw.dropped.is_empty());
    assert_eq!(p_raw.stats.count(Verdict::KeepRaw), 1);

    // Non-compute barrier (graphics stage) is NOT judged.
    let gfx = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    };
    assert!(!is_scoped_compute_barrier(&gfx));
}

#[test]
fn mock_command_buffer_measures_barrier_reduction_preserving_hazards() {
    // Simulates one frame fragment shaped like blood-v4-main:
    //  1) Pending title CS->CS barrier followed immediately by CopyMemory pre+post
    //     and a BeginTarget transition (was 3 calls, tight merges to 2).
    //  2) Clamp POST (CS->DRAW_INDIRECT) batched with title CS->CS (was 2 mem entries,
    //     tight merges to 1 exact entry).
    //  3) Cross-stage same-layout read-only image barrier (was 1 image-only call,
    //     tight drops to 0).
    let mut call_count = 0usize;
    let mut mem_entries = 0usize;
    let mut img_entries = 0usize;
    let run_pipeline = |tight: bool| -> (usize, usize, usize) {
        let mut calls = 0usize;
        let mut mems = 0usize;
        let mut imgs = 0usize;
        let mut flush = |batch: &[Barrier]| {
            let mut m: SmallVec<[vk::MemoryBarrier2<'_>; 4]> = SmallVec::new();
            let mut im: SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]> = SmallVec::new();
            for &b in batch {
                match b {
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        m.push(mem_barrier(src_stage, dst_stage, src_access, dst_access));
                    }
                    Barrier::Image { image, from, to, src, dst, src_access, dst_access, .. } => {
                        im.push(img_barrier(image.as_raw(), from, to, src, dst, src_access, dst_access));
                    }
                    Barrier::Memory { src_access, dst_access } => {
                        m.push(mem_barrier(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access));
                    }
                }
            }
            reduce_memory_barriers_with(&mut m, tight);
            same_layout_images_tight(&m, &mut im, true, tight);
            if !m.is_empty() || !im.is_empty() {
                calls += 1;
                mems += m.len();
                imgs += im.len();
            }
        };

        let cs_uav = Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::COMPUTE_SHADER,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::SHADER_READ | A::SHADER_WRITE,
        };
        let copy_pre = Barrier::MemoryScoped {
            src_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ALL_TRANSFER,
            dst_stage: S::ALL_TRANSFER,
            src_access: A::MEMORY_WRITE,
            dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE,
        };
        let copy_post = Barrier::MemoryScoped {
            src_stage: S::ALL_TRANSFER,
            dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ALL_TRANSFER,
            src_access: A::TRANSFER_WRITE,
            dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
        };
        let clamp_post = Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::DRAW_INDIRECT,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::INDIRECT_COMMAND_READ,
        };
        let r2r_img = Barrier::Image {
            image: vk::Image::from_raw(42),
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::GENERAL,
            to: L::GENERAL,
            src: S::COMPUTE_SHADER,
            dst: S::FRAGMENT_SHADER,
            src_access: A::SHADER_SAMPLED_READ,
            dst_access: A::SHADER_SAMPLED_READ,
        };

        let mut pending = PendingBarriers::default();
        // Segment 1: title barrier + CopyMemory pre + CopyMemory post + next title barrier.
        pending.push_slice_with_flusher(&[cs_uav], &mut flush);
        if tight {
            pending.push_slice_with_flusher(&[copy_pre], &mut flush);
            flush(pending.snapshot());
            pending = PendingBarriers::default();
            pending.push_slice_with_flusher(&[copy_post], &mut flush);
        } else {
            flush(pending.snapshot());
            pending = PendingBarriers::default();
            flush(&[copy_pre]);
            flush(&[copy_post]);
        }
        pending.push_slice_with_flusher(&[cs_uav], &mut flush);
        flush(pending.snapshot());

        // Segment 2: clamp POST + title CS->CS.
        flush(&[clamp_post, cs_uav]);

        // Segment 3: cross-stage same-layout read-only image barrier.
        flush(&[r2r_img]);

        (calls, mems, imgs)
    };

    let (off_calls, off_mems, off_imgs) = run_pipeline(false);
    let (on_calls, on_mems, on_imgs) = run_pipeline(true);
    call_count += off_calls - on_calls;
    mem_entries += off_mems - on_mems;
    img_entries += off_imgs - on_imgs;
    assert_eq!((off_calls, off_mems, off_imgs), (6, 6, 1));
    assert_eq!((on_calls, on_mems, on_imgs), (3, 5, 0));
    assert_eq!((call_count, mem_entries, img_entries), (3, 1, 1));
}
