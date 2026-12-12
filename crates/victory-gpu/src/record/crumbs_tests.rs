use victory_vulkan::stream::{Command, Stream, handles};

use super::*;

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

#[test]
fn the_table_holds_each_tracked_command_with_its_bind_points_pipeline() {
    let _serial = crate::test_serial::lock();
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
    let d = decode_all(V, "graphics", &lists, &read, &label);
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
    let lists = vec![list(&stream(), 0), list(&stream(), 5000)];
    let read = |slot: usize| -> Option<Slot> { (slot == 0).then_some([1, 1, 2, 2]) };
    let d = decode_all(2, "compute", &lists, &read, &label);
    assert!(d.lines[0].ends_with("in_flight=0 never_started=0 unarmed=2"), "{}", d.lines[0]);
    assert!(d.lines.iter().any(|l| l.contains("in flight: none")));
    assert_eq!(d.next, "none");
}

/// On a device with `VK_AMD_buffer_marker`: a submission's markers read back as every tracked
/// command finished. Skips without a driver or without the extension.
#[test]
fn a_finished_submission_reads_back_as_all_finished() {
    let _serial = crate::test_serial::lock();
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
    let d = decode_all(value, "graphics", &lists, &|slot| marks.read(slot), &label);
    assert_eq!(d.lines[0], format!("breadcrumbs value={value} lane=graphics lists=2 entered=2 finished=3 in_flight=0 never_started=0 unarmed=0"));
    assert_eq!(d.last_finished, "list #0 cmd 2 end_rendering");
}

/// The marker cost on this device: 20k tracked commands that do nothing, recorded and run;
/// compare with `VICTORY_BREADCRUMBS=0`. `--run-ignored only --no-capture`; skips without a driver.
#[test]
#[ignore = "a measurement, run by hand"]
fn marker_cost() {
    let _serial = crate::test_serial::lock();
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
