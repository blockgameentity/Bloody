use std::sync::mpsc;
use std::time::Duration;

use super::LaneOrder;

#[test]
fn lane_order_enforces_strict_fifo_without_blocking_submitting() {
    static ORDER: LaneOrder = LaneOrder::new("test");
    static SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let entered = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (tx0, rx0) = mpsc::channel();
    let (tx1, rx1) = mpsc::channel();
    let e0 = entered.clone();
    let h0 = std::thread::spawn(move || {
        let _turn = ORDER.acquire();
        tx0.send(()).unwrap();
        // Simulate slot_wait without holding SUBMITTING.
        rx1.recv().unwrap();
        let _sub = SUBMITTING.lock();
        e0.lock().push(0u32);
    });
    rx0.recv().unwrap();
    // While h0 is waiting in slot_wait, SUBMITTING must remain immediately acquirable.
    assert!(SUBMITTING.try_lock().is_some());
    let e1 = entered.clone();
    let h1 = std::thread::spawn(move || {
        let _turn = ORDER.acquire();
        let _sub = SUBMITTING.lock();
        e1.lock().push(1u32);
    });
    std::thread::sleep(Duration::from_millis(10));
    // h1 cannot overtake h0 even though SUBMITTING is uncontended.
    assert!(entered.lock().is_empty());
    tx1.send(()).unwrap();
    h0.join().unwrap();
    h1.join().unwrap();
    assert_eq!(*entered.lock(), vec![0, 1]);
}

#[test]
fn lane_order_preserves_multi_thread_fifo_across_turns() {
    static ORDER: LaneOrder = LaneOrder::new("test");
    let finished = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (first_tx, first_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let f0 = finished.clone();
    let h0 = std::thread::spawn(move || {
        let _turn = ORDER.acquire();
        first_tx.send(()).unwrap();
        release_rx.recv().unwrap();
        f0.lock().push(0u32);
    });
    first_rx.recv().unwrap();

    let mut queued = Vec::new();
    for id in 1..=4u32 {
        let (ack_tx, ack_rx) = mpsc::channel();
        let f = finished.clone();
        let h = std::thread::spawn(move || {
            ack_tx.send(()).unwrap();
            let _turn = ORDER.acquire();
            f.lock().push(id);
        });
        ack_rx.recv().unwrap();
        // Give each thread a moment to acquire its ticket sequentially in test order.
        std::thread::sleep(Duration::from_millis(5));
        queued.push(h);
    }

    release_tx.send(()).unwrap();
    h0.join().unwrap();
    for h in queued {
        h.join().unwrap();
    }
    assert_eq!(*finished.lock(), vec![0, 1, 2, 3, 4]);
}

#[test]
fn a_slow_turn_reports_holder_and_waiter_then_keeps_its_place() {
    static ORDER: LaneOrder = LaneOrder::new("test");
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (stall_tx, stall_rx) = mpsc::channel();
    let named = |name: &str| std::thread::Builder::new().name(name.into());
    let holder = named("turn-holder")
        .spawn(move || {
            let _turn = ORDER.acquire();
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
        .unwrap();
    held_rx.recv().unwrap();
    let waiter = named("turn-waiter")
        .spawn(move || {
            let turn = ORDER.acquire_reporting(Duration::from_millis(20), |s| {
                stall_tx.send(s.clone()).unwrap()
            });
            turn.ticket
        })
        .unwrap();
    let stall = stall_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        !waiter.is_finished(),
        "the report must not give up the turn's order"
    );
    release_tx.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(waiter.join().unwrap(), 1);
    assert!(stall.waited >= Duration::from_millis(20));
    assert_eq!((stall.holder_ticket, stall.waiter_ticket), (0, 1));
    assert_eq!(stall.waiter.name(), Some("turn-waiter"));
    let (held_by, _) = stall.holder.unwrap();
    assert_eq!(held_by.name(), Some("turn-holder"));
    assert_ne!(held_by.id(), stall.waiter.id());
}

#[test]
fn a_panicking_holder_or_report_does_not_strand_the_lane() {
    static ORDER: LaneOrder = LaneOrder::new("test");
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (report_tx, report_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _turn = ORDER.acquire();
        held_tx.send(()).unwrap();
        release_rx.recv().unwrap();
        panic!("holder panics with the turn");
    });
    held_rx.recv().unwrap();
    let waiter = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting(Duration::from_millis(5), |_| {
            report_tx.send(()).unwrap();
            panic!("report panics");
        });
    });
    report_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    release_tx.send(()).unwrap();
    assert!(holder.join().is_err());
    waiter.join().unwrap();
    drop(ORDER.acquire());
}

/// A turn that had to wait is a `lane_turn.<lane>` span of the critical-path trace; the turn taken at once is not.
/// Its own process under nextest, so the recorder can be switched on through the environment.
#[test]
fn a_turn_that_waits_leaves_a_lane_turn_span() {
    use victory_core::critpath::{self, event::Kind, file};
    static ORDER: LaneOrder = LaneOrder::new("test_lane");
    let path = std::env::temp_dir().join(format!("lane-turn-test-{}.bin", std::process::id()));
    // SAFETY: first thing in a single-threaded test process.
    unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
    assert!(critpath::on());
    let first = ORDER.acquire();
    let waiter = std::thread::Builder::new().name("turn-waiter".into()).spawn(|| drop(ORDER.acquire())).unwrap();
    std::thread::sleep(Duration::from_millis(30));
    drop(first);
    waiter.join().unwrap();
    critpath::flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let id = trace.families.iter().find(|(_, n)| n == "lane_turn.test_lane").map(|(i, _)| *i).expect("named");
    let by_thread = |name: &str| trace.threads.iter().find(|t| t.name == name).map_or(0, |t| t.events.iter().filter(|e| e.kind() == Some(Kind::Span) && e.b == u64::from(id)).count());
    assert_eq!(by_thread("turn-waiter"), 1);
    assert_eq!(trace.threads.iter().flat_map(|t| &t.events).filter(|e| e.b == u64::from(id)).count(), 1);
}
