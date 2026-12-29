//! Regression tests for every hazard fixed in `VICTORY_BARRIER_NARROW_V3` (W7-15).

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};

use super::*;
use crate::command::record::enhanced_memory_barrier_full;
use crate::command::{Barrier, attach_general};
use crate::dynamic::{DynamicState, VertexBuffer};
use crate::stream::Command;
use crate::stream_opt::binds::BoundBuffers;
use crate::stream_opt::narrow_v3::is_pending_droppable_r2r_image;
use crate::title_barrier::ledger::{Ledger, Verdict as LedgerVerdict};

#[test]
fn copy_resolve_with_non_transfer_access_must_keep_compute_shader() {
    let _g = attach_general::test_guard();
    let prev = enabled();
    force(true);
    force_subs(true, true, true);

    const COPY: u32 = 0x200;
    const RESOLVE: u32 = 0x400;
    const COPY_DEST: u32 = 0x400;
    const COPY_SRC: u32 = 0x800;
    const RESOLVE_DEST: u32 = 0x1000;
    const RESOLVE_SRC: u32 = 0x2000;
    const NO_ACCESS: u32 = 0x8000_0000;

    // Non-transfer accesses must NOT be treated as pure transfer or narrowed.
    for acc in [
        0x0,     // COMMON
        0x1,     // VERTEX_BUFFER
        0x2,     // CONSTANT_BUFFER
        0x4,     // INDEX_BUFFER
        0x8,     // RENDER_TARGET
        0x10,    // UNORDERED_ACCESS
        0x20,    // DEPTH_STENCIL_WRITE
        0x40,    // DEPTH_STENCIL_READ
        0x80,    // SHADER_RESOURCE
        0x100,   // STREAM_OUTPUT
        0x200,   // INDIRECT_ARGUMENT
        0x4000,  // RT_AS_READ
        0x8000,  // RT_AS_WRITE
        0x10000, // SHADING_RATE_SOURCE
        COPY_DEST | 0x10, // mixed COPY_DEST | UAV
    ] {
        assert!(!is_pure_transfer_access(acc), "access {acc:#x} is not pure transfer");
        assert!(
            d3d12_sync_to_stage_v3(COPY, acc).contains(S::COMPUTE_SHADER),
            "COPY with access {acc:#x} must keep COMPUTE_SHADER"
        );
        assert!(
            d3d12_sync_to_stage_v3(RESOLVE, acc).contains(S::COMPUTE_SHADER),
            "RESOLVE with access {acc:#x} must keep COMPUTE_SHADER"
        );
        assert!(!batch_has_narrowable_copy(&[[COPY, COPY, acc, acc]]));
    }

    // Pure transfer accesses (and NO_ACCESS) may drop COMPUTE_SHADER.
    for acc in [COPY_DEST, COPY_SRC, RESOLVE_DEST, RESOLVE_SRC, COPY_DEST | COPY_SRC, NO_ACCESS] {
        assert!(is_pure_transfer_access(acc), "access {acc:#x} should be pure transfer");
        assert!(!d3d12_sync_to_stage_v3(COPY, acc).contains(S::COMPUTE_SHADER));
        assert!(!d3d12_sync_to_stage_v3(RESOLVE, acc).contains(S::COMPUTE_SHADER));
    }

    // Enhanced barrier with COPY + UAV must keep COMPUTE_SHADER on src and guard indirect.
    let (b, _) = enhanced_memory_barrier_full(&[[COPY, COPY, 0x10, COPY_DEST]], true, true, false);
    match b {
        Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) => {
            assert!(src_stage.contains(S::COMPUTE_SHADER));
            assert!(src_access.contains(A::SHADER_WRITE));
            assert!(!dst_stage.contains(S::COMPUTE_SHADER));
            assert!(dst_stage.contains(S::DRAW_INDIRECT));
            assert!(dst_access.contains(A::INDIRECT_COMMAND_READ));
        }
        other => panic!("expected MemoryScoped, got {other:?}"),
    }

    // Sub-toggle VICTORY_BARRIER_NARROW_V3_COPY=0 disables narrowing completely.
    force_subs(false, true, true);
    assert!(!batch_has_narrowable_copy(&[[COPY, COPY, COPY_DEST, COPY_SRC]]));
    let (off_b, _) = enhanced_memory_barrier_full(&[[COPY, COPY, COPY_DEST, COPY_SRC]], true, true, false);
    match off_b {
        Some(Barrier::MemoryScoped { src_stage, dst_stage, .. }) => {
            assert!(src_stage.contains(S::COMPUTE_SHADER));
            assert!(dst_stage.contains(S::COMPUTE_SHADER));
        }
        other => panic!("expected MemoryScoped, got {other:?}"),
    }

    force_subs(true, true, true);
    force(prev);
}

#[test]
fn guards_indirect_v3_and_strict_scope_and_all_commands_coverage() {
    // 1. Transfer writes guard indirect across ANY non-empty consumer stage.
    for dst in [
        S::ALL_TRANSFER,
        S::DRAW_INDIRECT,
        S::INDEX_INPUT,
        S::VERTEX_ATTRIBUTE_INPUT,
        S::FRAGMENT_SHADER,
        S::MESH_SHADER_EXT,
        S::TASK_SHADER_EXT,
        S::RAY_TRACING_SHADER_KHR,
        S::COLOR_ATTACHMENT_OUTPUT,
    ] {
        assert!(
            guards_indirect_v3(S::ALL_TRANSFER, dst, A::TRANSFER_WRITE),
            "TRANSFER_WRITE -> {dst:?} must guard DRAW_INDIRECT"
        );
    }
    assert!(guards_indirect_v3(S::ALL_TRANSFER, S::ALL_TRANSFER, A::MEMORY_WRITE));
    assert!(guards_indirect_v3(S::ALL_TRANSFER, S::ALL_TRANSFER, A::SHADER_WRITE));
    assert!(!guards_indirect_v3(S::ALL_TRANSFER, S::NONE, A::TRANSFER_WRITE));
    assert!(!guards_indirect_v3(S::ALL_TRANSFER, S::ALL_TRANSFER, A::TRANSFER_READ));

    // 2. strictly_scoped_access strips AS read/write from non-AS stages.
    assert_eq!(
        strictly_scoped_access(
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE | A::ACCELERATION_STRUCTURE_WRITE_KHR | A::ACCELERATION_STRUCTURE_READ_KHR,
        ),
        Some(A::TRANSFER_WRITE)
    );
    assert_eq!(
        strictly_scoped_access(S::COMPUTE_SHADER, A::ACCELERATION_STRUCTURE_READ_KHR),
        Some(A::ACCELERATION_STRUCTURE_READ_KHR)
    );
    assert_eq!(
        strictly_scoped_access(S::COMPUTE_SHADER, A::ACCELERATION_STRUCTURE_WRITE_KHR),
        Some(A::NONE)
    );
    assert_eq!(
        strictly_scoped_access(S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_WRITE_KHR),
        Some(A::ACCELERATION_STRUCTURE_WRITE_KHR)
    );

    // 3. mem_covers_expanded never treats ALL_COMMANDS as covering unmodelled stages (HOST, TOP/BOTTOM).
    assert!(mem_covers_expanded(
        (S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ),
        (S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ),
    ));
    for unmodelled in [S::HOST, S::TOP_OF_PIPE, S::BOTTOM_OF_PIPE] {
        assert!(
            !mem_covers_expanded(
                (S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ),
                (unmodelled, S::COMPUTE_SHADER, A::MEMORY_WRITE, A::SHADER_READ),
            ),
            "ALL_COMMANDS must not falsely cover unmodelled src stage {unmodelled:?}"
        );
        assert!(
            !mem_covers_expanded(
                (S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ),
                (S::COMPUTE_SHADER, unmodelled, A::SHADER_WRITE, A::MEMORY_READ),
            ),
            "ALL_COMMANDS must not falsely cover unmodelled dst stage {unmodelled:?}"
        );
    }
}

#[test]
fn ledger_judge_keeps_all_commands_for_as_access_and_sub_toggle() {
    let _g = attach_general::test_guard();
    let prev = enabled();
    force(true);

    let as_barrier = Barrier::MemoryScoped {
        src_stage: S::ALL_COMMANDS,
        dst_stage: S::ALL_COMMANDS,
        src_access: A::ACCELERATION_STRUCTURE_WRITE_KHR,
        dst_access: A::ACCELERATION_STRUCTURE_READ_KHR,
    };
    let judge_with = |all_cmd: bool| -> LedgerVerdict {
        force_subs(true, all_cmd, true);
        let mut ledger = Ledger::new(true);
        let clear = Barrier::MemoryScoped {
            src_stage: S::ALL_GRAPHICS | S::ALL_TRANSFER,
            dst_stage: S::ALL_COMMANDS,
            src_access: A::MEMORY_WRITE,
            dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
        };
        ledger.issued(&clear);
        ledger.flush();
        let covered = ((1u16 << 12) - 1) & !(1u16 << 8);
        ledger.judge(&as_barrier, covered)
    };
    match judge_with(true) {
        LedgerVerdict::Narrow(Barrier::MemoryScoped { src_stage, .. }) => {
            assert!(src_stage.contains(S::ALL_COMMANDS), "explicit AS access must retain ALL_COMMANDS");
        }
        LedgerVerdict::Keep => {}
        other => panic!("unexpected verdict for AS barrier: {other:?}"),
    }

    // With VICTORY_BARRIER_NARROW_V3_ALL_CMD=0, plain Memory barrier also keeps ALL_COMMANDS.
    let full = Barrier::Memory {
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    force_subs(true, false, true);
    let mut ledger = Ledger::new(true);
    let clear = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS | S::ALL_TRANSFER,
        dst_stage: S::ALL_COMMANDS,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    ledger.issued(&clear);
    ledger.flush();
    let covered = ((1u16 << 12) - 1) & !(1u16 << 8);
    match ledger.judge(&full, covered) {
        LedgerVerdict::Narrow(Barrier::MemoryScoped { src_stage, .. }) => {
            assert!(src_stage.contains(S::ALL_COMMANDS));
        }
        other => panic!("expected ALL_COMMANDS preserved with sub-toggle off, got {other:?}"),
    }

    force_subs(true, true, true);
    force(prev);
}

#[test]
fn pending_r2r_image_and_vb2_dedup_reject_hazards() {
    let _g = attach_general::test_guard();
    let prev = enabled();
    force(true);
    force_subs(true, true, true);

    let img = vk::Image::from_raw(0xCAFE);
    let mk_img = |from: L, src: S, dst: S, sa: A, da: A| Barrier::Image {
        image: img,
        aspect: vk::ImageAspectFlags::COLOR,
        from,
        to: from,
        src,
        dst,
        src_access: sa,
        dst_access: da,
    };
    assert!(is_pending_droppable_r2r_image(&mk_img(L::GENERAL, S::VERTEX_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ)));
    assert!(!is_pending_droppable_r2r_image(&mk_img(L::UNDEFINED, S::VERTEX_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ)));
    assert!(!is_pending_droppable_r2r_image(&mk_img(L::PREINITIALIZED, S::VERTEX_SHADER, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ)));
    assert!(!is_pending_droppable_r2r_image(&mk_img(L::GENERAL, S::HOST, S::FRAGMENT_SHADER, A::SHADER_READ, A::SHADER_READ)));
    assert!(!is_pending_droppable_r2r_image(&mk_img(L::GENERAL, S::ACCELERATION_STRUCTURE_BUILD_KHR, S::FRAGMENT_SHADER, A::ACCELERATION_STRUCTURE_WRITE_KHR, A::SHADER_READ)));

    // BindVertexBuffers2 invalidated by graphics BindPipeline, VertexInput, and CopyDepthFromImage,
    // but NOT by compute BindPipeline.
    let vb = Command::Dynamic(DynamicState::BindVertexBuffers2 {
        first: 0,
        buffers: vec![VertexBuffer {
            buffer: vk::Buffer::from_raw(42),
            offset: 0,
            size: Some(128),
            stride: Some(16),
        }],
    });
    let gfx_pipe = Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: vk::Pipeline::from_raw(1),
        layout: vk::PipelineLayout::from_raw(1),
    };
    let cmp_pipe = Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(2),
        layout: vk::PipelineLayout::from_raw(2),
    };
    let vinput = Command::Dynamic(DynamicState::VertexInput {
        bindings: Vec::new(),
        attributes: Vec::new(),
    });
    let mut bound = BoundBuffers::new(true);
    assert!(!bound.redundant(&vb));
    assert!(!bound.redundant(&cmp_pipe));
    assert!(bound.redundant(&vb), "compute pipeline must not disturb vertex2");
    assert!(!bound.redundant(&gfx_pipe));
    assert!(!bound.redundant(&vb), "graphics pipeline must invalidate vertex2");
    assert!(bound.redundant(&vb));
    assert!(!bound.redundant(&vinput));
    assert!(!bound.redundant(&vb), "SetVertexInput must invalidate vertex2");

    // Sub-toggle VICTORY_BARRIER_NARROW_V3_VB2=0 disables vertex2 dedup.
    force_subs(true, true, false);
    assert!(!bound.redundant(&vb));
    assert!(!bound.redundant(&vb));

    force_subs(true, true, true);
    force(prev);
}
