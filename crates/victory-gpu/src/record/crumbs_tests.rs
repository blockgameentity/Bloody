use victory_vulkan::stream::{Command, Stream, handles};

use super::*;
use super::super::crumbs_peek::Peek;

fn bind(point: vk::PipelineBindPoint, raw: u64) -> Command {
    Command::BindPipeline { point, pipeline: handles::pipeline(raw), layout: handles::no_layout() }
}

fn label(raw: u64) -> String {
    format!("p{raw:x}")
}

/// 0 bind compute, 1 dispatch, 2 bind graphics, 3 end_rendering, 4 draw, 5 stencil ref,
/// 6 dispatch, 7 draw_indexed.
fn stream() -> Stream {
    let mut s = Stream::new();
    s.push(bind(handles::compute(), 0xc0));
    s.push(Command::Dispatch { x: 8, y: 4, z: 1 });
    s.push(bind(handles::graphics(), 0x90));
    s.push(Command::EndRendering);
    s.push(Command::Draw { vertex_count: 3, instance_count: 2, first_vertex: 0, first_instance: 0 });
    s.push(Command::SetStencilReference(1));
    s.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    s.push(Command::DrawIndexed { index_count: 36, instance_count: 1, first_index: 0, vertex_offset: 0, first_instance: 0 });
    s
}

/// Turns the markers on. Nextest runs each test in a process of its own, where nothing has read the switch yet.
fn on() {
    // SAFETY: as above; no other thread of the test reads the environment.
    unsafe { std::env::set_var("VICTORY_BREADCRUMBS", "1") };
}

#[test]
fn the_table_holds_each_tracked_command_with_its_bind_points_pipeline() {
    let _serial = crate::test_serial::lock();
    on();
    let l = list(&stream(), 7);
    assert_eq!(l.slot, 7);
    let rows: Vec<(u32, &str, u64)> = l.crumbs.iter().map(|c| (c.index, c.kind, c.pipeline)).collect();
    assert_eq!(
        rows,
        vec![(1, "dispatch", 0xc0), (3, "end_rendering", 0), (4, "draw", 0x90), (6, "dispatch", 0xc0), (7, "draw_indexed", 0x90)]
    );
    assert_eq!(l.crumbs[0].detail, Detail::Dims(8, 4, 1));
    assert_eq!(l.crumbs[2].detail, Detail::Draw(3, 2));
}

#[test]
fn the_markers_name_the_command_in_flight_and_what_never_started() {
    let _serial = crate::test_serial::lock();
    on();
    const V: u64 = 9263;
    let lists = vec![list(&stream(), 0), list(&stream(), 1), list(&stream(), 2)];
    // List 0 done; list 1 finished cmd 3, started 4 and 6 (top 7), not 7; list 2 never reached.
    let read = |slot: usize| -> Option<Slot> {
        Some(match slot {
            0 => [V as u32, V as u32, 8, 8],
            1 => [V as u32, V as u32, 7, 4],
            _ => [V as u32, 0, 0, 0],
        })
    };
    let d = decode_all(V, "graphics", &lists, &read, &label, &Peek::none());
    assert_eq!(d.in_flight, vec!["list #1 cmd 4 draw 3x2 p90", "list #1 cmd 6 dispatch 1x1x1 pc0"]);
    assert_eq!(d.last_finished, "list #1 cmd 3 end_rendering");
    assert_eq!(d.next, "list #1 cmd 7 draw_indexed 36x1 p90");
    assert_eq!(d.never, 1 + 5);
    assert_eq!(
        d.lines[0],
        "breadcrumbs value=9263 lane=graphics lists=3 entered=2 finished=7 in_flight=2 never_started=6 unarmed=0"
    );
    assert!(d.lines.contains(&"breadcrumbs list #2 slot 2: not entered (5 tracked)".to_owned()), "{:?}", d.lines);
    assert!(d.lines.contains(&"breadcrumbs list #1 slot 1: entered top=7 bottom=4 finished=2 in_flight=2 never=1".to_owned()));
}

#[test]
fn a_slot_without_words_or_armed_for_another_value_is_unarmed() {
    let _serial = crate::test_serial::lock();
    on();
    let lists = vec![list(&stream(), 0), list(&stream(), 5000)];
    let read = |slot: usize| -> Option<Slot> { (slot == 0).then_some([1, 1, 2, 2]) };
    let d = decode_all(2, "compute", &lists, &read, &label, &Peek::none());
    assert!(d.lines[0].ends_with("in_flight=0 never_started=0 unarmed=2"), "{}", d.lines[0]);
    assert!(d.lines.iter().any(|l| l.contains("in flight: none")));
    assert_eq!(d.next, "none");
}

/// 0 compute root block at ring 0x400, 1 bind compute, 2 dispatch_indirect, 3 graphics root
/// block 0x800 (a push), 4 bind graphics, 5 draw_indexed_indirect, 6 dispatch_indirect of an
/// unknown buffer.
fn indirect_stream() -> Stream {
    let mut s = Stream::new();
    s.push(Command::SetDescriptorOffsets {
        point: handles::compute(),
        layout: handles::no_layout(),
        first_set: 0,
        slots: vec![0],
        offsets: vec![0x400],
    });
    s.push(bind(handles::compute(), 0xc0));
    s.push(Command::DispatchIndirect { buffer: handles::buffer(0xb0), offset: 0x70 });
    s.push(Command::PushDescriptorBuffer {
        point: handles::graphics(),
        layout: handles::no_layout(),
        set: 0,
        binding: 0,
        buffer: handles::buffer(0x99),
        offset: 0x800,
        range: 1024,
        sampled_set: None,
        storage_set: None,
    });
    s.push(bind(handles::graphics(), 0x90));
    s.push(Command::DrawIndexedIndirect { buffer: handles::buffer(0xb0), offset: 0x10, count: 2 });
    s.push(Command::DispatchIndirect { buffer: handles::buffer(0xee), offset: 0 });
    s
}

#[test]
fn each_crumb_keeps_the_root_block_of_its_bind_point() {
    let _serial = crate::test_serial::lock();
    on();
    let l = list(&indirect_stream(), 0);
    let rows: Vec<(u32, &str, Option<u64>)> = l.crumbs.iter().map(|c| (c.index, c.kind, c.block)).collect();
    assert_eq!(
        rows,
        vec![(2, "dispatch_indirect", Some(0x400)), (5, "draw_indexed_indirect", Some(0x800)), (6, "dispatch_indirect", Some(0x400))]
    );
}

/// The in-flight lines carry the argument words the GPU is reading (`args=[x,y,z]`, the group
/// total for a dispatch) and the root block's first words; a buffer no import holds says so.
#[test]
fn in_flight_indirect_commands_show_their_argument_words_and_root_block() {
    let _serial = crate::test_serial::lock();
    on();
    use super::super::crumbs_peek::ROOT_WORDS;
    const V: u64 = 9569;
    let lists = vec![list(&indirect_stream(), 0)];
    // Everything entered (top 7), nothing finished (bottom 0).
    let read = |_: usize| -> Option<Slot> { Some([V as u32, V as u32, 7, 0]) };
    let args = |buffer: u64, offset: u64, dwords: usize| -> Result<Vec<u32>, &'static str> {
        match (buffer, offset) {
            (0xb0, 0x70) => Ok(vec![2_684_471_200, 1, 1][..dwords].to_vec()),
            (0xb0, 0x10) => Ok((1..=dwords as u32).collect()),
            _ => Err("no import holds the buffer"),
        }
    };
    let root = |offset: u64, dwords: usize| -> Option<Vec<u32>> { (offset == 0x400).then(|| (0..dwords as u32).map(|w| w + 0x10).collect()) };
    let place = |buffer: u64, offset: u64| if (buffer, offset) == (0xb0, 0x10) { " in=vram-chunk" } else { "" };
    let peek = Peek { args: &args, root: &root, place: &place };
    let d = decode_all(V, "graphics", &lists, &read, &label, &peek);
    assert_eq!(d.in_flight.len(), 3, "{:?}", d.in_flight);
    assert_eq!(
        d.in_flight[0],
        "list #0 cmd 2 dispatch_indirect args=0xb0@0x70*1 args=[2684471200,1,1] groups=2684471200 pc0 root@0x400=[0x10,0x11,0x12,0x13,0x14,0x15,0x16,0x17]"
    );
    assert_eq!(ROOT_WORDS, 8);
    // Five words per indexed record, no group total; the ring did not answer for 0x800.
    assert_eq!(d.in_flight[1], "list #0 cmd 5 draw_indexed_indirect args=0xb0@0x10*2 args=[1,2,3,4,5] in=vram-chunk p90");
    assert!(d.in_flight[2].contains("args=0xee@0x0*1 args=unreadable(no import holds the buffer) pc0 root@0x400="), "{}", d.in_flight[2]);
    assert!(d.lines.iter().any(|l| l.starts_with("breadcrumbs in flight: list #0 cmd 2 dispatch_indirect") && l.contains("args=[2684471200,1,1]")));
}

/// The live read: an import window maps (buffer, offset) to a title address, the words come
/// from this process's memory; an address that is not mapped is an error, never a fault.
#[test]
fn argument_words_are_read_from_title_memory_without_faulting() {
    use super::super::crumbs_peek::read_args;
    use crate::resource::ImportRange;
    let _serial = crate::test_serial::lock();
    on();
    let words: Box<[u32; 5]> = Box::new([7, 8, 9, 10, 11]);
    let base = words.as_ptr() as u64;
    let ranges = [
        ImportRange { base, len: 20, buffer: 0xb0, device: 0, offset: 0x100 },
        // Page zero: never mapped, so `process_vm_readv` refuses it.
        ImportRange { base: 0x40, len: 0x100, buffer: 0xb1, device: 0, offset: 0 },
    ];
    assert_eq!(read_args(&ranges, 0xb0, 0x104, 3), Ok(vec![8, 9, 10]));
    assert_eq!(read_args(&ranges, 0xb0, 0x200, 3), Err("no import holds the buffer"));
    assert_eq!(read_args(&ranges, 0xb2, 0, 3), Err("no import holds the buffer"));
    assert_eq!(read_args(&ranges, 0xb1, 0, 3), Err("title memory not readable"));
}

/// On a device with `VK_AMD_buffer_marker`: a submission's markers read back as every tracked
/// command finished. Skips without a driver or without the extension.
#[test]
fn a_finished_submission_reads_back_as_all_finished() {
    let _serial = crate::test_serial::lock();
    on();
    let mut recorder = match super::super::Recorder::open(c"victory breadcrumbs test", &[], 2) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => panic!("a machine that has Vulkan must give a queue: {e}"),
    };
    let Some(marks) = recorder.crumbs.clone() else {
        eprintln!("no VK_AMD_buffer_marker on this device (or VICTORY_BREADCRUMBS=0): skipped");
        return;
    };
    let mut s = Stream::new();
    for _ in 0..3 {
        s.push(Command::EndRendering);
    }
    let value = recorder.execute_streams(&[s.clone(), Stream::new()]).unwrap();
    recorder.wait(value).unwrap();
    let words = marks.read(0).unwrap();
    assert_eq!(words, [value as u32, value as u32, 3, 3], "tag, entered, top, bottom");
    let lists = vec![list(&s, 0), list(&Stream::new(), 1)];
    let d = decode_all(value, "graphics", &lists, &|slot| marks.read(slot), &label, &Peek::none());
    assert_eq!(d.lines[0], format!("breadcrumbs value={value} lane=graphics lists=2 entered=2 finished=3 in_flight=0 never_started=0 unarmed=0"));
    assert_eq!(d.last_finished, "list #0 cmd 2 end_rendering");
}

/// The marker cost on this device: 20k tracked commands that do nothing, recorded and run;
/// `VICTORY_BREADCRUMBS=1` against none. `--run-ignored only --no-capture`; skips without a driver.
#[test]
#[ignore = "a measurement, run by hand"]
fn marker_cost() {
    let _serial = crate::test_serial::lock();
    on();
    let Ok(Some(mut recorder)) = super::super::Recorder::open(c"victory breadcrumbs cost", &[], 2) else { return };
    let mut s = Stream::new();
    for _ in 0..20_000 {
        s.push(Command::EndRendering);
    }
    for round in 0..4 {
        let t0 = std::time::Instant::now();
        let value = recorder.execute_streams(std::slice::from_ref(&s)).unwrap();
        let t1 = std::time::Instant::now();
        recorder.wait(value).unwrap();
        let t2 = std::time::Instant::now();
        eprintln!(
            "breadcrumbs={} round {round}: record+submit {:.3} ms, submit->done {:.3} ms for 20000 commands",
            recorder.crumbs.is_some(),
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3
        );
    }
}
