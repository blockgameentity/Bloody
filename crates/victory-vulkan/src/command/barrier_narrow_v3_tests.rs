//! Hazard-correctness, regression tests, and microbenchmarks for
//! `VICTORY_BARRIER_NARROW_V3`.

use std::time::Instant;

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::barrier_census::{self, Class};
use crate::command::attach_general;
use crate::command::record::{enhanced_memory_barrier_full, reduce_memory_barriers_v2_rust};
use crate::command::record_slim_v2;
use crate::command::Barrier;
use crate::dynamic::{DynamicState, VertexBuffer};
use crate::frame_graph::stages::{expand_access, expand_stages};
use crate::stream::Command;
use crate::stream_opt::binds::BoundBuffers;
use crate::stream_opt::narrow_v3::{
    coalesce_one_v3, memory_subsumes_v3, narrow_barriers_cow_v3,
};
use crate::stream_opt::{PendingBarriers, WorkStages};
use crate::title_barrier::ledger::Ledger;
use crate::title_barrier::ledger::Verdict as LedgerVerdict;

fn mem(ss: S, ds: S, sa: A, da: A) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(ss)
        .dst_stage_mask(ds)
        .src_access_mask(sa)
        .dst_access_mask(da)
}

fn concrete_edges(batch: &[vk::MemoryBarrier2<'_>]) -> Vec<(u64, u64, u64, u64)> {
    // Expand each barrier to concrete `(single_src_stage, single_dst_stage)` pairs
    // with stage-scoped concrete accesses so we can verify exact equivalence.
    let mut edges = std::collections::BTreeSet::new();
    for m in batch {
        let es = expand_stages(m.src_stage_mask).expect("modelled src stage");
        let ed = expand_stages(m.dst_stage_mask).expect("modelled dst stage");
        let ea = expand_access(m.src_access_mask).expect("modelled src access");
        let eb = expand_access(m.dst_access_mask).expect("modelled dst access");
        let mut s_bits = es.as_raw();
        while s_bits != 0 {
            let sb = 1u64 << s_bits.trailing_zeros();
            s_bits &= s_bits - 1;
            let sa = strictly_scoped_access(S::from_raw(sb), ea).unwrap_or(A::NONE);
            let mut d_bits = ed.as_raw();
            while d_bits != 0 {
                let db = 1u64 << d_bits.trailing_zeros();
                d_bits &= d_bits - 1;
                let da = strictly_scoped_access(S::from_raw(db), eb).unwrap_or(A::NONE);
                edges.insert((sb, db, sa.as_raw(), da.as_raw()));
            }
        }
    }
    edges.into_iter().collect()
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
    assert!(enabled_with(Some("ON")));
    assert!(enabled_with(Some("true")));
    assert!(enabled_with(Some(" True ")));
}

#[test]
fn copy_and_resolve_barriers_drop_spurious_compute_stage_and_guard_indirect() {
    let _g = attach_general::test_guard();
    let prev_v3 = enabled();
    let prev_slim = record_slim_v2::enabled();
    record_slim_v2::force(true);

    const COPY: u32 = 0x200;
    const RESOLVE: u32 = 0x400;
    const CLEAR_UAV: u32 = 0x8000;
    const CS: u32 = 0x80;
    const VS: u32 = 0x8;
    const RT: u32 = 0x100;
    const COPY_DEST: u32 = 0x400;
    const COPY_SRC: u32 = 0x800;
    const SRV: u32 = 0x80;
    const NO_ACCESS: u32 = 0x8000_0000;

    // 1. COPY -> COPY (COPY_DEST -> COPY_SRC): drops spurious COMPUTE_SHADER on
    //    both sides (src becomes pure Transfer) while keeping DRAW_INDIRECT
    //    parity on dst when `exact_indirect = false`; pure Transfer->Transfer
    //    when `exact_indirect = true`.
    force(false);
    let (old_b, _) =
        enhanced_memory_barrier_full(&[[COPY, COPY, COPY_DEST, COPY_SRC]], true, true, false);
    force(true);
    let (new_b, new_w) =
        enhanced_memory_barrier_full(&[[COPY, COPY, COPY_DEST, COPY_SRC]], true, true, false);
    let Some(Barrier::MemoryScoped { src_stage: os, dst_stage: od, .. }) = old_b else { panic!() };
    let Some(Barrier::MemoryScoped { src_stage: ns, dst_stage: nd, src_access: nsa, dst_access: nda }) = new_b else { panic!() };
    assert_eq!((barrier_census::class(os), barrier_census::class(od)), (Class::Mixed, Class::Mixed));
    assert_eq!(barrier_census::class(ns), Class::Transfer);
    assert!(!ns.contains(S::COMPUTE_SHADER));
    assert!(!nd.contains(S::COMPUTE_SHADER));
    assert!(nd.contains(S::DRAW_INDIRECT));
    assert!(nda.contains(A::INDIRECT_COMMAND_READ));
    assert_eq!(nsa, A::TRANSFER_WRITE);
    assert!(new_w);
    let (new_exact, _) =
        enhanced_memory_barrier_full(&[[COPY, COPY, COPY_DEST, COPY_SRC]], true, true, true);
    let Some(Barrier::MemoryScoped { src_stage: es, dst_stage: ed, .. }) = new_exact else { panic!() };
    assert_eq!((barrier_census::class(es), barrier_census::class(ed)), (Class::Transfer, Class::Transfer));

    // 2. RESOLVE -> VS (COPY_DEST -> SRV): keeps DRAW_INDIRECT guard for copied args,
    //    and class becomes transfer->graphics instead of mixed->graphics.
    let (res_b, widened) =
        enhanced_memory_barrier_full(&[[RESOLVE, VS, COPY_DEST, SRV]], true, true, false);
    let Some(Barrier::MemoryScoped { src_stage, dst_stage, dst_access, .. }) = res_b else { panic!() };
    assert_eq!((barrier_census::class(src_stage), barrier_census::class(dst_stage)), (Class::Transfer, Class::Graphics));
    assert!(dst_stage.contains(S::DRAW_INDIRECT));
    assert!(dst_access.contains(A::INDIRECT_COMMAND_READ));
    assert!(widened);

    // 3. With exact_indirect = true, DRAW_INDIRECT widening is omitted cleanly.
    let (res_exact, _) =
        enhanced_memory_barrier_full(&[[RESOLVE, VS, COPY_DEST, SRV]], true, true, true);
    let Some(Barrier::MemoryScoped { dst_stage: eds, .. }) = res_exact else { panic!() };
    assert!(!eds.contains(S::DRAW_INDIRECT));

    // 4. CLEAR_UAV (0x8000) and COMPUTE_SHADING (0x80) keep COMPUTE_SHADER.
    assert!(d3d12_sync_to_stage_v3(CLEAR_UAV, COPY_DEST).contains(S::COMPUTE_SHADER));
    assert!(d3d12_sync_to_stage_v3(CS, COPY_DEST).contains(S::COMPUTE_SHADER));
    assert!(d3d12_sync_to_stage_v3(COPY | CS, COPY_DEST).contains(S::COMPUTE_SHADER));

    // 5. RT / ALL / SPLIT keep ALL_COMMANDS.
    assert_eq!(d3d12_sync_to_stage_v3(RT, COPY_DEST), S::ALL_COMMANDS);
    assert_eq!(d3d12_sync_to_stage_v3(COPY | RT, COPY_DEST), S::ALL_COMMANDS);
    assert_eq!(d3d12_sync_to_stage_v3(0x1, COPY_DEST), S::ALL_COMMANDS);
    assert_eq!(d3d12_sync_to_stage_v3(0x8000_0000, COPY_DEST), S::ALL_COMMANDS);

    // 6. Composes cleanly with VICTORY_RECORD_SLIM_V2 half-open read drop.
    let (half_drop, _) =
        enhanced_memory_barrier_full(&[[0, CS, NO_ACCESS, SRV]], true, true, false);
    assert!(half_drop.is_none(), "slim_v2 half-open read drop must remain active under V3");

    force(prev_v3);
    record_slim_v2::force(prev_slim);
}

#[test]
fn merge_memory_v3_handles_overlapping_stages_and_composite_access() {
    // 1. Overlapping shared stage (FS) with identical scoped access merges cleanly.
    let a = mem(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let b = mem(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT,
        A::SHADER_WRITE,
        A::SHADER_READ | A::COLOR_ATTACHMENT_READ,
    );
    let mut batch = smallvec![a, b];
    let before = concrete_edges(&batch);
    let (merged, _) = merge_memory_v3(&mut batch);
    assert_eq!(merged, 1);
    assert_eq!(batch.len(), 1);
    assert_eq!(before, concrete_edges(&batch), "merge must preserve exact edge set");

    // 2. Composite superset access: SHADER_READ | SHADER_WRITE covers SHADER_STORAGE_READ | SHADER_STORAGE_WRITE.
    let sup = mem(
        S::COMPUTE_SHADER,
        S::DRAW_INDIRECT,
        A::SHADER_READ | A::SHADER_WRITE,
        A::INDIRECT_COMMAND_READ,
    );
    let sub = mem(
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
        A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
        A::SHADER_READ,
    );
    let mut comp = smallvec![sup, sub];
    let (merged2, _) = merge_memory_v3(&mut comp);
    assert_eq!(merged2, 1);
    assert_eq!(comp.len(), 1);
    assert_eq!(comp[0].src_access_mask, A::SHADER_READ | A::SHADER_WRITE);

    // 3. Reject cross-pollution: CS|FS SHADER_READ must NOT merge with FS SHADER_WRITE.
    let p1 = mem(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let p2 = mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_WRITE);
    let mut rej = smallvec![p1, p2];
    assert_eq!(merge_memory_v3(&mut rej), (0, 0));
    assert_eq!(rej.len(), 2);

    // 4. Reject ALL_COMMANDS, MEMORY_READ/WRITE, and non-null p_next.
    let all = mem(S::ALL_COMMANDS, S::COMPUTE_SHADER, A::MEMORY_WRITE, A::SHADER_READ);
    let mut rej_all = smallvec![all, p1];
    assert_eq!(merge_memory_v3(&mut rej_all), (0, 0));

    let tag = 0u32;
    let mut pn = a;
    pn.p_next = (&tag as *const u32).cast();
    let mut rej_pn = smallvec![pn, b];
    assert_eq!(merge_memory_v3(&mut rej_pn), (0, 0));

    // 5. Post-merge subsumption drops a third barrier newly covered by the merged pair.
    let x1 = mem(S::COMPUTE_SHADER, S::VERTEX_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let x2 = mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ);
    let x3 = mem(S::COMPUTE_SHADER, S::VERTEX_SHADER | S::FRAGMENT_SHADER, A::SHADER_STORAGE_WRITE, A::SHADER_SAMPLED_READ);
    let mut triple = smallvec![x1, x2, x3];
    let (m, s) = merge_memory_v3(&mut triple);
    assert_eq!((m, s), (1, 1));
    assert_eq!(triple.len(), 1);
}

#[test]
fn merge_memory_v3_randomized_equivalence_fuzz() {
    let stages = [
        S::COMPUTE_SHADER,
        S::VERTEX_SHADER,
        S::FRAGMENT_SHADER,
        S::DRAW_INDIRECT,
        S::COLOR_ATTACHMENT_OUTPUT,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        S::ALL_TRANSFER,
    ];
    let mut seed: u64 = 0x51a7_c0de_f00d_cafe;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let access_for = |st: S, r: u64| -> A {
        let mut a = A::NONE;
        if st.intersects(S::COMPUTE_SHADER | S::VERTEX_SHADER | S::FRAGMENT_SHADER) {
            a |= [A::SHADER_READ, A::SHADER_WRITE, A::SHADER_SAMPLED_READ, A::SHADER_STORAGE_WRITE][r as usize & 3];
        }
        if st.contains(S::DRAW_INDIRECT) && (r & 4 != 0) {
            a |= A::INDIRECT_COMMAND_READ;
        }
        if st.contains(S::COLOR_ATTACHMENT_OUTPUT) {
            a |= if r & 8 != 0 { A::COLOR_ATTACHMENT_WRITE } else { A::COLOR_ATTACHMENT_READ };
        }
        if st.intersects(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS) {
            a |= if r & 16 != 0 { A::DEPTH_STENCIL_ATTACHMENT_WRITE } else { A::DEPTH_STENCIL_ATTACHMENT_READ };
        }
        if st.contains(S::ALL_TRANSFER) {
            a |= if r & 32 != 0 { A::TRANSFER_WRITE } else { A::TRANSFER_READ };
        }
        a
    };
    for _ in 0..500 {
        let len = 2 + (next() as usize % 6);
        let mut batch: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = SmallVec::new();
        for _ in 0..len {
            let ss = stages[next() as usize % stages.len()] | stages[next() as usize % stages.len()];
            let ds = stages[next() as usize % stages.len()] | stages[next() as usize % stages.len()];
            let sa = access_for(ss, next());
            let da = access_for(ds, next());
            if !sa.is_empty() && !da.is_empty() {
                batch.push(mem(ss, ds, sa, da));
            }
        }
        if batch.len() < 2 {
            continue;
        }
        let mut v3 = batch.clone();
        // Check exact equivalence for pairs where access masks match verbatim (no SHADER_READ/WRITE upgrade).
        let mut exact_only = batch.clone();
        exact_only.retain(|m| {
            !m.src_access_mask.intersects(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_WRITE)
                && !m.dst_access_mask.intersects(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_WRITE)
        });
        if exact_only.len() >= 2 {
            let before_exact = concrete_edges(&exact_only);
            let _ = merge_memory_v3(&mut exact_only);
            assert_eq!(before_exact, concrete_edges(&exact_only), "exact V3 merge drifted edges");
        }
        // For general batches (including SHADER_READ/WRITE superset upgrades), every original edge must remain covered.
        let before_all = concrete_edges(&batch);
        let _ = merge_memory_v3(&mut v3);
        let after_all = concrete_edges(&v3);
        for (ss, ds, sa, da) in before_all {
            assert!(
                after_all.iter().any(|&(as_, ad, aa, ab)| {
                    as_ == ss && ad == ds && (aa & sa) == sa && (ab & da) == da
                }),
                "lost edge ({ss:#x}, {ds:#x}, {sa:#x}, {da:#x}) after V3 merge"
            );
        }
    }
}

#[test]
fn ledger_judge_eliminates_all_commands_when_only_other_and_compute_needed() {
    let _g = attach_general::test_guard();
    let prev_v3 = enabled();
    let full = Barrier::Memory {
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    let judge_once = |v3_on: bool| -> LedgerVerdict {
        force(v3_on);
        let mut ledger = Ledger::new(true);
        // Mark only CS + OTHER as dirty via a full barrier followed by AS work?
        // At stream start, ALL columns are virtual. First flush a GFX+XFER->ALL barrier
        // so only CS + OTHER remain un-ordered, then judge `full` with `dst` restricted to CS.
        let clear_gfx_xfer = Barrier::MemoryScoped {
            src_stage: S::ALL_GRAPHICS | S::ALL_TRANSFER,
            dst_stage: S::ALL_COMMANDS,
            src_access: A::MEMORY_WRITE,
            dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
        };
        ledger.issued(&clear_gfx_xfer);
        ledger.flush();
        // Cover every column except CS (column 8 = 1<<8) so `dst` narrows to CS only.
        let covered = ((1u16 << 12) - 1) & !(1u16 << 8);
        ledger.judge(&full, covered)
    };

    let off = judge_once(false);
    let on = judge_once(true);
    force(prev_v3);

    match off {
        LedgerVerdict::Narrow(Barrier::MemoryScoped { src_stage, dst_stage, .. }) => {
            assert!(src_stage.contains(S::ALL_COMMANDS), "legacy keeps ALL_COMMANDS when OTHER is in keep");
            assert_eq!(dst_stage, S::COMPUTE_SHADER);
        }
        other => panic!("expected legacy Narrow(ALL_COMMANDS -> CS), got {other:?}"),
    }
    match on {
        LedgerVerdict::Narrow(Barrier::MemoryScoped { src_stage, dst_stage, .. }) => {
            assert!(!src_stage.contains(S::ALL_COMMANDS), "V3 must drop ALL_COMMANDS");
            assert!(src_stage.contains(S::COMPUTE_SHADER));
            assert!(src_stage.contains(S::ACCELERATION_STRUCTURE_BUILD_KHR), "V3 must preserve RT/AS stages");
            assert!(!src_stage.contains(S::COLOR_ATTACHMENT_OUTPUT), "V3 must drop unneeded graphics stages");
            assert!(!src_stage.contains(S::ALL_TRANSFER), "V3 must drop unneeded transfer stages");
            assert_eq!(dst_stage, S::COMPUTE_SHADER);
        }
        other => panic!("expected V3 Narrow(no ALL_COMMANDS -> CS), got {other:?}"),
    }
}

#[test]
fn stream_opt_v3_subsumption_narrowing_and_pending_r2r_elision() {
    let _g = attach_general::test_guard();
    let prev_v3 = enabled();
    force(true);

    // 1. Expanded subsumption: ALL_GRAPHICS -> CS subsumes FRAGMENT_SHADER -> CS,
    //    MEMORY_READ subsumes SHADER_READ, SHADER_READ does NOT subsume UNIFORM_READ.
    let sup = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    };
    let sub = Barrier::MemoryScoped {
        src_stage: S::FRAGMENT_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    assert!(memory_subsumes_v3(&sup, &sub));

    let sr = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    };
    let uni = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::UNIFORM_READ,
    };
    assert!(!memory_subsumes_v3(&sr, &uni), "SHADER_READ must not subsume UNIFORM_READ");

    // 2. coalesce_one_v3 merges overlapping-stage barriers and drops subsumed entries.
    let mut pending_vec = Vec::new();
    coalesce_one_v3(
        &mut pending_vec,
        Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::COMPUTE_SHADER | S::FRAGMENT_SHADER,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ,
        },
    );
    coalesce_one_v3(
        &mut pending_vec,
        Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ | A::COLOR_ATTACHMENT_READ,
        },
    );
    assert_eq!(pending_vec.len(), 1);

    // 3. narrow_barriers_cow_v3 narrows ALL_COMMANDS only when `no_unmodelled_work` is true.
    let all_to_cs = [Barrier::MemoryScoped {
        src_stage: S::ALL_COMMANDS,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::SHADER_READ,
    }];
    let mut dirty = WorkStages::GRAPHICS;
    let kept = narrow_barriers_cow_v3(&all_to_cs, &mut dirty, || false, false, false);
    assert!(matches!(kept[0], Barrier::MemoryScoped { src_stage: S::ALL_COMMANDS, .. }));
    let narrowed = narrow_barriers_cow_v3(&all_to_cs, &mut dirty, || false, false, true);
    assert!(matches!(narrowed[0], Barrier::MemoryScoped { src_stage: S::ALL_GRAPHICS, dst_stage: S::COMPUTE_SHADER, .. }));

    // 4. Read-only Barrier::Memory narrows while preserving read-only dst_access.
    let ro_mem = [Barrier::Memory { src_access: A::MEMORY_WRITE, dst_access: A::MEMORY_READ }];
    let mut d2 = WorkStages::COMPUTE;
    let ro_out = narrow_barriers_cow_v3(&ro_mem, &mut d2, || false, false, true);
    match ro_out[0] {
        Barrier::MemoryScoped { src_stage, dst_access, .. } => {
            assert_eq!(src_stage, S::COMPUTE_SHADER);
            assert!(!dst_access.contains(A::SHADER_WRITE));
            assert!(dst_access.contains(A::SHADER_READ));
        }
        other => panic!("expected narrowed read-only MemoryScoped, got {other:?}"),
    }

    // 5. PendingBarriers drops plain same-layout pure read-to-read Barrier::Image without flushing.
    let img = vk::Image::from_raw(0xBEEF);
    let mut pending = PendingBarriers::default();
    let mut flushes = 0usize;
    pending.push_with_flusher(
        vec![Barrier::Image {
            image: img,
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::GENERAL,
            to: L::COLOR_ATTACHMENT_OPTIMAL,
            src: S::COMPUTE_SHADER,
            dst: S::COLOR_ATTACHMENT_OUTPUT,
            src_access: A::SHADER_WRITE,
            dst_access: A::COLOR_ATTACHMENT_WRITE,
        }],
        |_| flushes += 1,
    );
    pending.push_with_flusher(
        vec![Barrier::Image {
            image: img,
            aspect: vk::ImageAspectFlags::COLOR,
            from: L::GENERAL,
            to: L::GENERAL,
            src: S::VERTEX_SHADER,
            dst: S::FRAGMENT_SHADER,
            src_access: A::SHADER_READ,
            dst_access: A::SHADER_READ,
        }],
        |_| flushes += 1,
    );
    assert_eq!(flushes, 0, "pure r2r image barrier must not flush pending transition");
    assert_eq!(pending.snapshot().len(), 1);

    force(prev_v3);
}

#[test]
fn bind_vertex_buffers2_per_slot_dedup_under_v3() {
    let _g = attach_general::test_guard();
    let prev_v3 = enabled();
    force(true);

    let vb = |b: u64, off: u64, sz: Option<u64>, st: Option<u64>| VertexBuffer {
        buffer: vk::Buffer::from_raw(b),
        offset: off,
        size: sz,
        stride: st,
    };
    let cmd2 = |first: u32, bufs: Vec<VertexBuffer>| {
        Command::Dynamic(DynamicState::BindVertexBuffers2 { first, buffers: bufs })
    };
    let cmd1 = |first: u32, bufs: Vec<(u64, u64)>| Command::BindVertexBuffers {
        first,
        buffers: bufs.into_iter().map(|(b, o)| (vk::Buffer::from_raw(b), o)).collect(),
    };

    let mut bound = BoundBuffers::new(true);
    let b0 = cmd2(0, vec![vb(10, 0, Some(64), Some(16)), vb(20, 8, None, Some(32))]);
    assert!(!bound.redundant(&b0));
    assert!(bound.redundant(&b0), "identical BindVertexBuffers2 must be skipped");
    assert!(bound.redundant(&cmd2(1, vec![vb(20, 8, None, Some(32))])), "sub-range match");
    assert!(!bound.redundant(&cmd2(1, vec![vb(20, 8, None, Some(16))])), "stride changed");
    assert!(bound.redundant(&cmd2(0, vec![vb(10, 0, Some(64), Some(16))])), "slot 0 unaffected by slot 1 update");
    assert!(!bound.redundant(&cmd1(0, vec![(10, 0)])), "BindVertexBuffers invalidates slot 0 of vertex2");
    assert!(!bound.redundant(&cmd2(0, vec![vb(10, 0, Some(64), Some(16))])), "slot 0 must rebind after cmd1");

    force(prev_v3);
}

#[test]
fn microbench_v2_vs_v3_reduce_memory_and_sync_mapping() {
    let _g = attach_general::test_guard();
    let prev_v3 = enabled();
    let prev_slim = record_slim_v2::enabled();
    record_slim_v2::force(true);

    let template: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = smallvec![
        mem(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_STORAGE_WRITE, A::INDIRECT_COMMAND_READ),
        mem(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ),
        mem(S::COMPUTE_SHADER, S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT, A::SHADER_WRITE, A::SHADER_READ | A::COLOR_ATTACHMENT_READ),
        mem(S::COMPUTE_SHADER, S::VERTEX_SHADER, A::SHADER_READ | A::SHADER_WRITE, A::SHADER_SAMPLED_READ),
    ];
    const ITERS: usize = 50_000;

    force(false);
    let t0 = Instant::now();
    let mut kept_v2 = 0usize;
    for _ in 0..ITERS {
        let mut b = template.clone();
        reduce_memory_barriers_v2_rust(&mut b, true, true);
        kept_v2 += b.len();
    }
    let dt_v2 = t0.elapsed();

    force(true);
    let t1 = Instant::now();
    let mut kept_v3 = 0usize;
    for _ in 0..ITERS {
        let mut b = template.clone();
        reduce_memory_barriers_v2_rust(&mut b, true, true);
        kept_v3 += b.len();
    }
    let dt_v3 = t1.elapsed();

    force(prev_v3);
    record_slim_v2::force(prev_slim);

    assert!(kept_v3 < kept_v2, "V3 must reduce more memory barriers than V2 ({kept_v3} vs {kept_v2})");
    eprintln!(
        "microbench reduce_memory ({ITERS}x): V2={:?} ({:.1} ns/op, kept={kept_v2}) | V3={:?} ({:.1} ns/op, kept={kept_v3})",
        dt_v2,
        dt_v2.as_nanos() as f64 / ITERS as f64,
        dt_v3,
        dt_v3.as_nanos() as f64 / ITERS as f64,
    );
}
