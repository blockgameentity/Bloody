use super::*;
use victory_vulkan::command::MultiDraw;

/// A list records what the title recorded, in order, with no device.
#[test]
fn a_list_holds_its_commands_in_order() {
    let _serial = crate::test_serial::lock();
    let mut list = List::new();
    assert!(list.is_empty());
    list.push(Command::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    list.push(Command::Dispatch {
        x: 8,
        y: 1,
        z: 1,
    });
    assert_eq!(list.len(), 2);
    assert_eq!(list.counts().get("draw"), Some(&1));
    assert_eq!(list.counts().get("dispatch"), Some(&1));
    assert_eq!(list.submitted(), 0);
}

/// A reset list is the same list with nothing in it.
#[test]
fn reset_forgets_the_commands_and_keeps_the_list() {
    let _serial = crate::test_serial::lock();
    let mut list = List::new();
    list.push(Command::EndRendering);
    list.reset();
    assert!(list.is_empty());
    assert!(list.counts().is_empty());
    list.push(Command::EndRendering);
    assert_eq!(list.len(), 1);
}

/// An empty barrier list is not a command, so a list that records none
/// stays empty. (What a *non*-empty barrier set encodes is tested where
/// the barrier is, in `victory-vulkan`; this crate has no `ash`.)
#[test]
fn an_empty_barrier_set_records_nothing() {
    let _serial = crate::test_serial::lock();
    let mut list = List::new();
    list.barrier(Vec::new());
    assert!(list.is_empty());
}

/// A multi draw is one command holding every draw it was given, which is
/// what a console command signature's concatenated arguments become.
#[test]
fn a_multi_draw_keeps_every_draw() {
    let _serial = crate::test_serial::lock();
    let mut list = List::new();
    list.push(Command::MultiDraw {
        draws: vec![
            MultiDraw {
                first_vertex: 0,
                vertex_count: 3,
            },
            MultiDraw {
                first_vertex: 3,
                vertex_count: 6,
            },
        ],
        instance_count: 1,
        first_instance: 0,
    });
    assert_eq!(list.counts().get("multi_draw"), Some(&1));
    assert_eq!(list.len(), 1);
}

/// A stream goes through the channel between the recording thread and
/// the submission, with its number, and comes out in order.
#[test]
fn a_handoff_queues_streams_in_order() {
    let _serial = crate::test_serial::lock();
    let mut handoff = Handoff::new(2);
    let first = handoff.number();
    let second = handoff.number();
    assert_eq!((first, second), (1, 2));
    assert_eq!(handoff.queued(), 0);
    assert!(handoff
        .offer(first, victory_vulkan::stream::Stream::new())
        .is_ok());
    assert!(handoff
        .offer(second, victory_vulkan::stream::Stream::new())
        .is_ok());
    assert_eq!(handoff.queued(), 2);
    // Full: the third is refused *with* the stream, so a caller can retry
    // rather than losing a frame. (A stream is not `Debug`, so this is a
    // match rather than an `expect_err`.)
    match handoff.offer(3, victory_vulkan::stream::Stream::new()) {
        Ok(()) => panic!("a full queue accepted a third stream"),
        Err(refused) => assert!(refused.commands().is_empty()),
    }
    assert_eq!(handoff.poll().map(|(n, _)| n), Some(first));
    assert_eq!(handoff.next_stream().map(|(n, _)| n), Some(second));
    assert!(handoff.poll().is_none());
}

/// Opening a queue on a machine with no Vulkan is an answer, not a
/// failure, and a machine with one gets a queue whose fence starts at 0.
#[test]
fn a_queue_opens_or_skips_cleanly() {
    let _serial = crate::test_serial::lock();
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _serial = LOCK.lock();
    let recorder = match Recorder::open(c"victory record test", &[], 2) {
        Ok(Some(recorder)) => recorder,
        Ok(None) => return, // no loader or no adapter here
        Err(e) => panic!("a machine that has Vulkan must give a queue: {e}"),
    };
    assert_eq!(recorder.slots(), 2);
    assert_eq!(recorder.completed().unwrap(), 0, "a fresh fence is at 0");
}

#[test]
fn a_recorder_grows_its_slots_past_its_initial_ring() {
    let _serial = crate::test_serial::lock();
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _serial = LOCK.lock();
    let mut recorder = match Recorder::open(c"victory grow test", &[], 2) {
        Ok(Some(recorder)) => recorder,
        Ok(None) => return, // no loader or no adapter here
        Err(e) => panic!("a machine that has Vulkan must give a queue: {e}"),
    };
    let streams = vec![
        victory_vulkan::stream::Stream::new(),
        victory_vulkan::stream::Stream::new(),
        victory_vulkan::stream::Stream::new(),
        victory_vulkan::stream::Stream::new(),
    ];
    assert_eq!(recorder.execute_streams(&streams).unwrap(), 1);
    assert_eq!(recorder.slots(), 4);
    assert_eq!(recorder.slot_values.len(), 4 * recorder.depth);
    let mut lists = vec![List::new(), List::new(), List::new(), List::new(), List::new()];
    assert_eq!(recorder.execute(&mut lists).unwrap(), 2);
    assert_eq!(recorder.slots(), 5);
    recorder.finish(2, &mut lists).unwrap();
}

#[test]
fn parallel_record_gate_checks_non_empty_streams_and_command_threshold() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::stream::{Command, Stream};
    let mut big = Stream::new();
    for _ in 0..40 {
        big.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    }
    assert!(!should_parallel_record(&[]));
    assert!(!should_parallel_record(std::slice::from_ref(&big)));
    assert!(!should_parallel_record(&[big.clone(), Stream::new()]));

    let mut small = Stream::new();
    for _ in 0..10 {
        small.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    }
    assert!(!should_parallel_record(&[small.clone(), small.clone()]));
    assert!(should_parallel_record(&[big.clone(), big]));
}

#[test]
fn init_driver_name_defaults_off_and_parses_truthy() {
    assert!(!init_driver_name_enabled(None));
    assert!(!init_driver_name_enabled(Some("")));
    assert!(!init_driver_name_enabled(Some("0")));
    assert!(!init_driver_name_enabled(Some("off")));
    assert!(init_driver_name_enabled(Some("1")));
    assert!(init_driver_name_enabled(Some(" on ")));
    assert!(init_driver_name_enabled(Some("true")));
}
