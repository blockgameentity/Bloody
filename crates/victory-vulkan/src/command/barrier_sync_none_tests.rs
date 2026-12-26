//! `VICTORY_BARRIER_SYNC_NONE`, and which title barriers reach the indirect-argument read.

use super::*;
use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

const PIXEL: u32 = 0x10;
const RENDER_TARGET: u32 = 0x40;
const COMPUTE: u32 = 0x80;
const EXECUTE_INDIRECT: u32 = 0x800;

const ACC_RT: u32 = 0x8;
const ACC_UAV: u32 = 0x10;
const ACC_DS_READ: u32 = 0x40;
const ACC_SRV: u32 = 0x80;
const ACC_INDIRECT: u32 = 0x200;
const NO_ACCESS: u32 = 0x8000_0000;

/// A write barrier of its own: render target to pixel shader read.
const WRITE: [u32; 4] = [RENDER_TARGET, PIXEL, ACC_RT, ACC_SRV];
/// Last and first use of a resource that is only read.
const LAST_READ: [u32; 4] = [COMPUTE, 0, ACC_SRV, NO_ACCESS];
const FIRST_READ: [u32; 4] = [0, COMPUTE, NO_ACCESS, ACC_SRV];

fn masks(barriers: &[[u32; 4]], sync_none: bool) -> Option<(S, S, A, A)> {
    match enhanced_memory_barrier_opts(barriers, true, sync_none) {
        Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) => {
            Some((src_stage, dst_stage, src_access, dst_access))
        }
        None => None,
        other => panic!("{other:?}"),
    }
}

#[test]
fn half_open_reads_do_not_widen_a_whole_sibling() {
    let alone = masks(&[WRITE], false).unwrap();
    assert_eq!(alone, (S::COLOR_ATTACHMENT_OUTPUT, S::FRAGMENT_SHADER, A::COLOR_ATTACHMENT_WRITE, A::SHADER_READ));
    for batch in [[LAST_READ, WRITE, FIRST_READ], [WRITE, FIRST_READ, LAST_READ]] {
        assert_eq!(masks(&batch, true), Some(alone));
        // Off: both sides widen, as before.
        let (src, dst, ..) = masks(&batch, false).unwrap();
        assert!(src.contains(S::COMPUTE_SHADER) && dst.contains(S::COMPUTE_SHADER | S::DRAW_INDIRECT));
    }
}

#[test]
fn batches_that_need_the_pairing_keep_it() {
    for batch in [
        // Nothing whole beside them.
        &[LAST_READ][..],
        &[FIRST_READ],
        &[LAST_READ, FIRST_READ],
        // One resource ends in a read, another begins in a write (aliased memory), with and without a whole sibling.
        &[LAST_READ, [0, RENDER_TARGET, NO_ACCESS, ACC_RT]],
        &[LAST_READ, WRITE, [0, RENDER_TARGET, NO_ACCESS, ACC_RT]],
        // A write ends without a consumer; the first read may be its consumer.
        &[WRITE, [COMPUTE, 0, ACC_UAV, NO_ACCESS], FIRST_READ],
        // Depth reads, COMMON and a dropped read-to-read sibling do not count.
        &[WRITE, [PIXEL, 0, ACC_DS_READ, NO_ACCESS]],
        &[WRITE, [COMPUTE, 0, 0, NO_ACCESS]],
        // An acceleration structure write is no read.
        &[WRITE, [COMPUTE, 0, 0x8000, NO_ACCESS]],
        &[[COMPUTE, PIXEL, ACC_SRV, ACC_SRV], LAST_READ, FIRST_READ],
    ] {
        assert_eq!(masks(batch, true), masks(batch, false), "{batch:x?}");
    }
}

/// A title barrier for indirect arguments names `EXECUTE_INDIRECT` or `INDIRECT_ARGUMENT`; either
/// reaches `DRAW_INDIRECT` whatever wrote them and whatever shares the batch.
#[test]
fn every_barrier_for_indirect_arguments_reaches_the_argument_read() {
    const VERTEX: u32 = 0x8;
    for writer in [0x1, 0x2, PIXEL, COMPUTE, 0x200, 0x1000, 0x2000, 0x8000, 0x8000_0000] {
        for (sync_after, access_after) in [(EXECUTE_INDIRECT, ACC_INDIRECT), (VERTEX, ACC_INDIRECT | ACC_SRV), (EXECUTE_INDIRECT | VERTEX, 0)] {
            for sync_none in [false, true] {
                let args = [writer, sync_after, ACC_UAV, access_after];
                let (_, dst, _, access) = masks(&[LAST_READ, args], sync_none).unwrap();
                assert!(dst.contains(S::DRAW_INDIRECT), "{args:x?}");
                assert!(access.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ), "{args:x?}");
            }
        }
    }
}

/// A half-open entry whose `AccessAfter` carries `INDIRECT_ARGUMENT` (`0x200`) must never be
/// dropped by `VICTORY_BARRIER_SYNC_NONE`, even alongside a whole sibling.
#[test]
fn half_open_entry_with_indirect_argument_access_after_is_kept() {
    const VERTEX: u32 = 0x8;
    for batch in [
        &[WRITE, [0, COMPUTE, NO_ACCESS, ACC_INDIRECT]][..],
        &[WRITE, [0, VERTEX, NO_ACCESS, ACC_INDIRECT | ACC_SRV]],
        &[WRITE, [0, EXECUTE_INDIRECT, NO_ACCESS, ACC_INDIRECT]],
        &[LAST_READ, WRITE, [0, COMPUTE, NO_ACCESS, ACC_INDIRECT]],
    ] {
        let on = masks(batch, true).unwrap();
        let off = masks(batch, false).unwrap();
        assert_eq!(on, off, "{batch:x?}");
        assert!(on.1.contains(S::DRAW_INDIRECT), "{batch:x?}");
        assert!(on.3.contains(A::INDIRECT_COMMAND_READ), "{batch:x?}");
    }
}
