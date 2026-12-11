use super::*;
use victory_vulkan::stream::handles::{buffer, compute, graphics};

const MIB: u64 = 1 << 20;

fn scratch() -> Scratch {
    Scratch { buffer: 0x10, address: 0x7000_0000_0000, bytes: 256 * MIB, zero: 0x20, zero_bytes: MAX_GROUPS * 20 }
}

#[test]
fn the_areas_fit_do_not_overlap_and_are_aligned() {
    let _serial = crate::test_serial::lock();
    for (v, p, params) in [(64, 126, 0), (128, 128, 3), (256, 256, 9), (1, 1, 0)] {
        let layout = SlotLayout::new(v, p, params);
        for scratch_bytes in [MIB, 64 * MIB, 256 * MIB] {
            let Some(plan) = plan(layout, 1 << 20, scratch_bytes) else { continue };
            assert!(plan.cap >= 1 && u64::from(plan.cap) <= MAX_GROUPS);
            assert!(plan.end <= scratch_bytes, "{v}x{p}+{params}: {} > {scratch_bytes}", plan.end);
            assert!(plan.cmd + u64::from(plan.cap) * COMMAND_BYTES <= plan.idx);
            assert!(plan.idx + plan.index_bytes <= plan.vtx);
            assert_eq!([plan.cmd % 256, plan.idx % 256, plan.vtx % 256], [0, 0, 0]);
            assert_eq!(plan.end, plan.vtx + u64::from(plan.cap) * layout.vertex_bytes());
        }
    }
    // A slot too big for the scratch is no plan.
    assert_eq!(plan(SlotLayout::new(256, 256, 9), 4, 1024), None);
    // Fewer wanted than fit: exactly those.
    assert_eq!(plan(SlotLayout::new(64, 64, 2), 5, 64 * MIB).map(|p| p.cap), Some(5));
}

/// The address arithmetic the emitter's stores use (`mesh_compute`: vertex `i` record `k` of workgroup
/// `slot` at `vtx + (slot*max_v + i)*stride + 16k`; primitive `i` at `idx + (slot*max_p + i)*12`; command at
/// `cmd + slot*20`) and the one the draw reads back (pull VS: `base + (vertexOffset + vertex)*stride + 16k` with
/// `vertexOffset = slot*max_v`; index fetch: `bound offset + (firstIndex + 3t)*4` with `firstIndex = slot*max_p*3`)
/// land on the same bytes, all inside the plan.
#[test]
fn stores_and_reads_agree_on_every_address() {
    let _serial = crate::test_serial::lock();
    let layout = SlotLayout::new(128, 96, 3);
    let plan = plan(layout, 1000, 64 * MIB).unwrap();
    let words = slot_words(0x1000_0000, &plan);
    let word = |slot: u32| words.iter().find(|w| w.0 == slot).unwrap().1;
    let (cmd, idx, vtx) = (word(MESH_CMD_SLOT), word(MESH_INDEX_SLOT), word(MESH_VERTEX_SLOT));
    assert_eq!(word(MESH_CAP_SLOT), u64::from(plan.cap));
    let stride = layout.vertex_stride();
    let (max_v, max_p) = (u64::from(layout.max_vertices), u64::from(layout.max_primitives));
    for slot in [0u64, 1, 17, u64::from(plan.cap) - 1] {
        let vertex_offset = slot * max_v;
        let first_index = slot * max_p * 3;
        for i in [0u64, 1, max_v - 1] {
            for k in 0..u64::from(layout.vec4_per_vertex) {
                let stored = vtx + (slot * max_v + i) * stride + 16 * k;
                let read = vtx + (vertex_offset + i) * stride + 16 * k;
                assert_eq!(stored, read);
                assert!(stored + 16 <= 0x1000_0000 + plan.end);
            }
        }
        for t in [0u64, max_p - 1] {
            let stored = idx + (slot * max_p + t) * 12;
            let read = idx + (first_index + 3 * t) * 4;
            assert_eq!(stored, read);
            assert!(stored + 12 <= vtx);
        }
        assert!(cmd + slot * COMMAND_BYTES + COMMAND_BYTES <= idx);
    }
}

fn dummy(tag: u64) -> Command {
    Command::BindDescriptorSets { point: graphics(), layout: Default::default(), first_set: tag as u32, sets: vec![], dynamic_offsets: vec![] }
}

fn kinds(commands: &[Command]) -> Vec<&'static str> {
    commands
        .iter()
        .map(|c| match c {
            Command::Barrier(_) => "barrier",
            Command::CopyBuffer { .. } => "zero",
            Command::BindDescriptorSets { point, .. } if *point == compute() => "sets-c",
            Command::BindDescriptorSets { .. } => "sets",
            Command::Dispatch { .. } => "dispatch",
            Command::DispatchIndirect { .. } => "dispatch-indirect",
            Command::BindIndexBuffer { .. } => "index",
            Command::DrawIndexedIndirect { .. } => "draw",
            _ => "other",
        })
        .collect()
}

#[test]
fn a_direct_draw_is_dispatch_barrier_indirect_draw() {
    let _serial = crate::test_serial::lock();
    let plan = plan(SlotLayout::new(64, 64, 2), 6, 64 * MIB).unwrap();
    let seq = sequence(&scratch(), &plan, Work::Direct { x: 2, y: 3, z: 1 }, dummy(1), dummy(2), dummy(3), vec![dummy(4)]);
    assert_eq!(kinds(&seq), ["barrier", "other", "other", "dispatch", "barrier", "other", "index", "draw", "other"].map(|k| if k == "other" { "sets" } else { k }));
    let Command::Dispatch { x, y, z } = seq[3] else { panic!() };
    assert_eq!([x, y, z], [2, 3, 1]);
    let Command::DrawIndexedIndirect { count, offset, .. } = seq[7] else { panic!() };
    assert_eq!((count, offset), (6, plan.cmd));
    // The zeroing copy is for indirect draws only.
    assert!(!kinds(&seq).contains(&"zero"));
}

#[test]
fn an_indirect_draw_zeroes_the_commands_first_and_draws_the_cap() {
    let _serial = crate::test_serial::lock();
    let layout = SlotLayout::new(128, 128, 4);
    let plan = plan(layout, MAX_GROUPS, 64 * MIB).unwrap();
    let seq = sequence(&scratch(), &plan, Work::Indirect { buffer: 0x33, offset: 36 }, dummy(1), dummy(2), dummy(3), vec![]);
    assert_eq!(kinds(&seq), ["barrier", "zero", "barrier", "sets", "sets", "dispatch-indirect", "barrier", "sets", "index", "draw"]);
    let Command::CopyBuffer { size, dst_offset, .. } = seq[1] else { panic!() };
    assert_eq!((size, dst_offset), (u64::from(plan.cap) * COMMAND_BYTES, plan.cmd));
    let Command::DispatchIndirect { buffer: b, offset } = &seq[5] else { panic!() };
    assert_eq!((*b, *offset), (buffer(0x33), 36));
    let Command::DrawIndexedIndirect { count, .. } = seq[9] else { panic!() };
    assert_eq!(count, plan.cap);
}
