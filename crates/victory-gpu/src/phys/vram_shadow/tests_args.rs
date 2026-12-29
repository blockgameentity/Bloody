use super::*;
use victory_vulkan::stream::handles;

const HOST: u64 = 0x11;
const VRAM: u64 = 0x22;
/// The culled meshlet list of w355.
const LIST: u64 = 0x73_2d50_1c20;

fn buf(b: u64) -> handles::Buffer {
    handles::buffer(b)
}

fn notes(all: &[(Place, Range)]) -> FxHashMap<Place, Noted> {
    all.iter().map(|&(p, (address, args))| (p, Noted { address, args })).collect()
}

/// The shadow over the first 32 KiB of `LIST`, 0x20 into its buffer.
fn shadowed((a, n): Range) -> Option<Place> {
    (a >= LIST && a + n <= LIST + 32_768).then(|| (VRAM, 0x20 + a - LIST))
}

/// Every kind of indirect command, reading its arguments at `HOST + 0x100` and its count at `HOST + 0x200`.
fn every_kind() -> Vec<Command> {
    let (buffer, count_buffer) = (buf(HOST), buf(HOST));
    let (offset, count_offset, count, max_count) = (0x100, 0x200, 1, 1);
    vec![
        Command::DrawIndirect { buffer, offset, count },
        Command::DrawIndexedIndirect { buffer, offset, count },
        Command::DrawMeshTasksIndirect { buffer, offset, count },
        Command::DispatchIndirect { buffer, offset },
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
        Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
        Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count },
    ]
}

#[test]
fn the_bad_records_of_the_logs_are_the_edge_poison() {
    let b = super::super::coherence::poison_bytes(32);
    let word = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!([word(0), word(1), word(2)], [0xf2ed_e8e3, 0xe6e1_fcf7, 0xfaf5_f0eb]);
}

#[test]
fn every_indirect_command_reads_its_arguments_and_its_count_from_the_shadow() {
    let mut streams = vec![Stream::default(), Stream::from_commands(every_kind())];
    let n = notes(&[((HOST, 0x100), (LIST, 12)), ((HOST, 0x200), (LIST + 0x400, 4))]);
    let named = find(&streams, &n, false);
    assert_eq!(named.0.len(), 7 + 3);
    assert_eq!(named.repair_with(&mut streams, shadowed), 10);
    for c in streams[1].commands() {
        assert_eq!(place(c, 0), Some((VRAM, 0x20)), "{}", c.name());
        assert!(place(c, 1).is_none_or(|p| p == (VRAM, 0x420)), "{}", c.name());
    }
    assert_eq!(named.repair_with(&mut streams, shadowed), 0, "nothing left to do");
}

#[test]
fn what_no_shadow_serves_or_nobody_noted_stays() {
    let mut streams = vec![Stream::from_commands(vec![
        Command::DispatchIndirect { buffer: buf(HOST), offset: 0x100 },
        Command::DispatchIndirect { buffer: buf(HOST), offset: 0x140 },
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::DispatchIndirect { buffer: buf(HOST + 1), offset: 0x100 },
    ])];
    // The first lies in no shadow, the second was not noted, the last is another buffer.
    let n = notes(&[((HOST, 0x100), (LIST + 32_768 - 8, 12))]);
    let named = find(&streams, &n, false);
    assert_eq!(named.0.len(), 1);
    assert_eq!(named.repair_with(&mut streams, shadowed), 0);
    assert_eq!(place(&streams[0].commands()[0], 0), Some((HOST, 0x100)));
}

#[test]
fn a_repair_keeps_the_order_of_the_commands_and_the_widened_barriers() {
    let mut s = Stream::from_commands(vec![
        Command::Dispatch { x: 7, y: 1, z: 1 },
        Command::DispatchIndirect { buffer: buf(HOST), offset: 0x100 },
        Command::Dispatch { x: 8, y: 1, z: 1 },
    ]);
    s.set_widened_indirect_ordinals(vec![3, 5]);
    let mut streams = vec![s];
    let named = find(&streams, &notes(&[((HOST, 0x100), (LIST, 12))]), false);
    assert_eq!(named.repair_with(&mut streams, shadowed), 1);
    assert_eq!(streams[0].widened_indirect_ordinals(), [3, 5]);
    let c = streams[0].commands();
    assert!(matches!((&c[0], &c[2]), (Command::Dispatch { x: 7, .. }, Command::Dispatch { x: 8, .. })));
}

#[test]
fn a_submission_is_held_only_for_the_range_its_arguments_lie_in() {
    let streams = [Stream::from_commands(every_kind())];
    let named = find(&streams, &notes(&[((HOST, 0x100), (LIST + 0x40, 12))]), false);
    assert!(named.touches(LIST, LIST + 32_768) && named.touches(LIST + 0x4b, LIST + 0x100));
    assert!(!named.touches(LIST, LIST + 0x40) && !named.touches(LIST + 0x4c, LIST + 0x100));
    assert!(!Named::default().touches(0, u64::MAX));
}

/// The way through the statics: a run of dispatches in a watched range, one record of it outside.
#[test]
fn a_run_is_noted_record_by_record_while_its_range_may_move() {
    let _serial = crate::test_serial::lock();
    let at = 0x5e_0000_1c20;
    assert!(counters::enabled() && enabled(), "both are on by default");
    counters::sighted(at, 0x40, 1_000);
    note((0xabc0, 0x1000), at, 12, 0x20, 3);
    let streams = [Stream::from_commands((0..3).map(|i| Command::DispatchIndirect { buffer: buf(0xabc0), offset: 0x1000 + i * 0x20 }).collect())];
    let ranges: Vec<Range> = named(&streams).0.iter().map(|u| u.range).collect();
    assert_eq!(ranges, [(at, 12), (at + 0x20, 12)], "the third lies past the range");
    assert!(inside(at, 0x40) && !inside(at + 0x40, 0x40));
}

#[test]
fn the_index_names_what_a_walk_names() {
    let mut s = Stream::new();
    for k in 0..5 {
        s.push(Command::Dispatch { x: k, y: 1, z: 1 });
        s.extend(every_kind());
        s.push(Command::EndRendering);
    }
    let n = notes(&[((HOST, 0x100), (LIST, 12)), ((HOST, 0x200), (LIST + 0x400, 4))]);
    let walked = [Stream::default(), Stream::from_commands(s.commands().to_vec())];
    let indexed = [Stream::default(), s];
    assert!(indexed[1].index().is_some() && walked[1].index().is_none());
    assert_eq!(find(&indexed, &n, false).0, find(&walked, &n, false).0);
    assert_eq!(find(&indexed, &n, false).0.len(), 50);
}

#[test]
#[ignore = "a bench"]
fn args_walk_cost() {
    use crate::submit_walk_cost::{frame, time, unindexed};
    let indexed = frame();
    let plain = unindexed(&indexed);
    let n: FxHashMap<Place, Noted> = (0..400).map(|i| ((1 + i % 40, i / 40 * 16), Noted { address: LIST + i * 16, args: 12 })).collect();
    for _ in 0..2 {
        for (name, frame) in [("argument places, every command", &plain), ("argument places, by index", &indexed)] {
            time(name, || frame.iter().for_each(|s| drop(std::hint::black_box(find(s, &n, false)))));
        }
    }
}

fn copy_to(dst: Place, size: u64) -> Command {
    Command::CopyBuffer { src: buf(9), src_offset: 0, dst: buf(dst.0), dst_offset: dst.1, size }
}

/// A large range at `at`, looked at, with a live shadow in buffer 8 until dropped.
struct Moved(super::super::large_move::tests::Off);

fn looked_at(at: u64) -> Moved {
    let off = super::super::large_move::tests::Off::new(false);
    counters::look_at_large(at, 1 << 20);
    Moved(off)
}

impl Moved {
    fn moves(&self, at: u64) {
        *super::super::large_move::stand_in::SHADOW.lock() = Some(((at, 1 << 20), 8, 0x9900_0000));
    }
}

impl Drop for Moved {
    fn drop(&mut self) {
        let _ = &self.0;
        *super::super::large_move::stand_in::SHADOW.lock() = None;
    }
}

/// List 1 copies the whole range, list 2 a header onto the same place; then the range moves and both are issued.
#[test]
fn a_short_command_at_the_same_place_does_not_hide_a_long_one() {
    let _serial = crate::test_serial::lock();
    let at = 0x6c00_0000_0000;
    let moved = looked_at(at);
    let mut streams = [1 << 20, 4096].map(|size| {
        note_place((0xc10, 0), at, size);
        Stream::from_commands(vec![copy_to((0xc10, 0), size)])
    });
    note((0xc10, 0), at, 12, 0, 1);
    moved.moves(at);
    let named = named(&streams);
    assert!(named.touches(at + (1 << 19), at + (1 << 20)), "the seal holds the long one for its whole length");
    named.repair(&mut streams);
    for s in &streams {
        assert_eq!(place(&s.commands()[0], 1), Some((8, 0)));
    }
}

/// The buffer of a retired import goes, and the driver gives its handle to the next one; or a physical chunk shows at another title address.
#[test]
fn a_place_that_means_other_memory_now_is_not_turned_to_the_shadow() {
    let _serial = crate::test_serial::lock();
    let (at, other) = (0x6c10_0000_0000, 0x6c20_0000_0000);
    let moved = looked_at(at);
    note_place((0xc20, 0), at, 4096);
    note((0xc20, 0x2000), at + 0x2000, 12, 0x20, 2);
    // Recorded since, for memory nobody watches.
    note_place((0xc20, 0), other, 4096);
    note((0xc20, 0x2020), other + 0x2020, 12, 0, 1);
    let mut streams = [Stream::from_commands(vec![
        copy_to((0xc20, 0), 4096),
        Command::DispatchIndirect { buffer: buf(0xc20), offset: 0x2020 },
        Command::DispatchIndirect { buffer: buf(0xc20), offset: 0x2000 },
    ])];
    moved.moves(at);
    named(&streams).repair(&mut streams);
    let c = streams[0].commands();
    assert_eq!(place(&c[0], 1), Some((0xc20, 0)), "the copy went into somebody else's shadow");
    assert_eq!(place(&c[1], 0), Some((0xc20, 0x2020)));
    assert_eq!(place(&c[2], 0), Some((8, 0x2000)), "the one still meant is repaired");
}

#[test]
fn args_split_mode_does_not_seal_non_args_place_notes_and_tracks_exact_args() {
    let _serial = crate::test_serial::lock();
    split::test_reset();
    split::set_test_override(Some(true));
    let at = 0x6c30_0000_0000;
    let moved = looked_at(at);
    // Only a copy/IB place note (`args == 0`): split mode must NOT force a seal.
    note_place((0xc30, 0), at, 4096);
    assert!(!inside(at, 4096), "non-args place note must not force sealed move when split is on");
    // Now add an indirect-args note overlapping [at + 0x100, at + 0x10c).
    note((0xc30, 0x100), at + 0x100, 12, 0, 1);
    assert!(inside(at, 4096));
    assert_eq!(split::classify_range(at + 0x1000, 4096), split::Overlap::PageMateDisjoint);
    assert_eq!(split::classify_range(at + 0x100, 12), split::Overlap::ExactArgs);
    // Legacy mode still seals on any entry in NOTES.
    split::set_test_override(Some(false));
    assert!(inside(at, 4096));
    drop(moved);
    split::set_test_override(None);
    split::test_reset();
}
