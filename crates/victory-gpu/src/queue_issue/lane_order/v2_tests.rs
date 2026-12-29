//! Unit, concurrency, ordering, and contention-microbench tests for `LaneOrder` v2.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::{LaneOrder, STRIPE_COUNT};

#[test]
fn v2_enforces_strict_fifo_without_blocking_submitting() {
    static ORDER: LaneOrder = LaneOrder::new("v2_fifo");
    static SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let entered = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (tx0, rx0) = mpsc::channel();
    let (tx1, rx1) = mpsc::channel();
    let e0 = entered.clone();
    let h0 = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 64, |_| {});
        tx0.send(()).unwrap();
        rx1.recv().unwrap();
        let _sub = SUBMITTING.lock();
        e0.lock().push(0u32);
    });
    rx0.recv().unwrap();
    assert!(SUBMITTING.try_lock().is_some());
    let e1 = entered.clone();
    let h1 = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 64, |_| {});
        let _sub = SUBMITTING.lock();
        e1.lock().push(1u32);
    });
    std::thread::sleep(Duration::from_millis(10));
    assert!(entered.lock().is_empty());
    tx1.send(()).unwrap();
    h0.join().unwrap();
    h1.join().unwrap();
    assert_eq!(*entered.lock(), vec![0, 1]);
    let stats = ORDER.v2_stats();
    assert_eq!(stats.fast_acquires, 1);
    assert_eq!(stats.parks, 1);
    assert_eq!(stats.targeted_wakes, 1);
}

#[test]
fn v2_handles_more_waiters_than_stripes_in_strict_ticket_order() {
    static ORDER: LaneOrder = LaneOrder::new("v2_stripes");
    let count = STRIPE_COUNT + 6;
    let entered = Arc::new(parking_lot::Mutex::new(Vec::with_capacity(count)));
    let (release_tx, release_rx) = mpsc::channel();
    let (held_tx, held_rx) = mpsc::channel();

    let e0 = entered.clone();
    let h0 = std::thread::spawn(move || {
        let turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 32, |_| {});
        held_tx.send(()).unwrap();
        release_rx.recv().unwrap();
        e0.lock().push(turn.ticket);
    });
    held_rx.recv().unwrap();

    let mut handles = Vec::with_capacity(count - 1);
    for _ in 1..count {
        let e = entered.clone();
        let (ack_tx, ack_rx) = mpsc::channel();
        handles.push(std::thread::spawn(move || {
            ack_tx.send(()).unwrap();
            let turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 16, |_| {});
            e.lock().push(turn.ticket);
        }));
        ack_rx.recv().unwrap();
        // Wait until this waiter has claimed its ticket in order.
        let expected = ORDER.next.load(Ordering::Relaxed);
        while ORDER.waiters_atomic.load(Ordering::Acquire) < (expected.saturating_sub(1) as usize) {
            std::thread::yield_now();
        }
    }

    release_tx.send(()).unwrap();
    h0.join().unwrap();
    for h in handles {
        h.join().unwrap();
    }
    let order = entered.lock().clone();
    let expected: Vec<u64> = (0..count as u64).collect();
    assert_eq!(order, expected, "v2 must wake across colliding stripes in strict FIFO");
}

#[test]
fn v2_spin_hits_short_turns_without_parking() {
    static ORDER: LaneOrder = LaneOrder::new("v2_spin");
    let hold_flag = Arc::new(AtomicBool::new(true));
    let (ready_tx, ready_rx) = mpsc::channel();
    let flag = hold_flag.clone();
    let holder = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 256, |_| {});
        ready_tx.send(()).unwrap();
        while flag.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    });
    ready_rx.recv().unwrap();
    let (waiter_tx, waiter_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        waiter_tx.send(()).unwrap();
        let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 200_000, |_| {});
    });
    waiter_rx.recv().unwrap();
    // Ensure the waiter has claimed ticket 1 and entered the spin loop before releasing.
    while ORDER.next.load(Ordering::Acquire) < 2 {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(2));
    hold_flag.store(false, Ordering::Release);
    holder.join().unwrap();
    waiter.join().unwrap();
    let stats = ORDER.v2_stats();
    assert_eq!(stats.fast_acquires, 1);
    assert_eq!(stats.spin_hits, 1);
    assert_eq!(stats.parks, 0);
}

#[test]
fn v2_slow_turn_reports_once_and_does_not_misattribute_holder() {
    static ORDER: LaneOrder = LaneOrder::new("v2_slow");
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (stall_tx, stall_rx) = mpsc::channel();
    let holder = std::thread::Builder::new()
        .name("v2-holder".into())
        .spawn(move || {
            let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 8, |_| {});
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
        .unwrap();
    held_rx.recv().unwrap();
    let waiter = std::thread::Builder::new()
        .name("v2-waiter".into())
        .spawn(move || {
            let turn = ORDER.acquire_reporting_v2(Duration::from_millis(20), 8, |s| {
                stall_tx.send(s.clone()).unwrap();
            });
            turn.ticket
        })
        .unwrap();
    let stall = stall_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!((stall.holder_ticket, stall.waiter_ticket), (0, 1));
    assert_eq!(stall.waiter.name(), Some("v2-waiter"));
    assert!(stall.holder.is_none(), "lock-free holder must not be misattributed to waiter");
    assert!(stall.waited >= Duration::from_millis(20));
    release_tx.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(waiter.join().unwrap(), 1);
}

#[test]
fn v2_panicking_holder_or_report_never_strands_the_lane() {
    static ORDER: LaneOrder = LaneOrder::new("v2_panic");
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (report_tx, report_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting_v2(Duration::from_secs(2), 8, |_| {});
        held_tx.send(()).unwrap();
        release_rx.recv().unwrap();
        panic!("v2 holder panic");
    });
    held_rx.recv().unwrap();
    let waiter = std::thread::spawn(move || {
        let _turn = ORDER.acquire_reporting_v2(Duration::from_millis(5), 8, |_| {
            report_tx.send(()).unwrap();
            panic!("v2 report panic");
        });
    });
    report_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    release_tx.send(()).unwrap();
    assert!(holder.join().is_err());
    waiter.join().unwrap();
    drop(ORDER.acquire_reporting_v2(Duration::from_secs(2), 8, |_| {}));
}

#[test]
fn v2_high_contention_stress_preserves_order_and_never_loses_wakeups() {
    static ORDER: LaneOrder = LaneOrder::new("v2_stress");
    let threads = 4usize;
    let iters = 250usize;
    let counter = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let c = counter.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..iters {
                let turn = ORDER.acquire_reporting_v2(Duration::from_secs(5), 64, |_| {});
                // Strictly serialized: counter must equal ticket on every turn.
                let prev = c.fetch_add(1, Ordering::Relaxed);
                assert_eq!(prev, turn.ticket);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Relaxed), (threads * iters) as u64);
}

#[test]
fn microbench_lane_order_uncontended_and_contended_legacy_vs_v2() {
    fn bench_uncontended(v2: bool, iters: usize) -> Duration {
        let order = LaneOrder::new("bench_u");
        let start = Instant::now();
        for _ in 0..iters {
            let g = if v2 {
                order.acquire_reporting_v2(Duration::from_secs(5), 64, |_| {})
            } else {
                order.acquire_reporting(Duration::from_secs(5), |_| {})
            };
            std::hint::black_box(g.ticket);
        }
        start.elapsed()
    }

    fn bench_contended(v2: bool, threads: usize, iters: usize) -> Duration {
        let order = Arc::new(LaneOrder::new("bench_c"));
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let o = order.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..iters {
                    let g = if v2 {
                        o.acquire_reporting_v2(Duration::from_secs(5), 64, |_| {})
                    } else {
                        o.acquire_reporting(Duration::from_secs(5), |_| {})
                    };
                    // Simulate ~1 us of critical-section work.
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                    std::hint::black_box(g.ticket);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        start.elapsed()
    }

    let u_iters = 50_000;
    let c_threads = 4;
    let c_iters = 5_000;
    let u_legacy = bench_uncontended(false, u_iters);
    let u_v2 = bench_uncontended(true, u_iters);
    let c_legacy = bench_contended(false, c_threads, c_iters);
    let c_v2 = bench_contended(true, c_threads, c_iters);
    println!(
        "lane_order uncontended ({} iters): legacy={:.2}ms ({:.1}ns/op) v2={:.2}ms ({:.1}ns/op) | contended ({}x{}): legacy={:.2}ms ({:.1}ns/op) v2={:.2}ms ({:.1}ns/op)",
        u_iters,
        u_legacy.as_secs_f64() * 1e3,
        u_legacy.as_nanos() as f64 / u_iters as f64,
        u_v2.as_secs_f64() * 1e3,
        u_v2.as_nanos() as f64 / u_iters as f64,
        c_threads,
        c_iters,
        c_legacy.as_secs_f64() * 1e3,
        c_legacy.as_nanos() as f64 / (c_threads * c_iters) as f64,
        c_v2.as_secs_f64() * 1e3,
        c_v2.as_nanos() as f64 / (c_threads * c_iters) as f64,
    );
}
