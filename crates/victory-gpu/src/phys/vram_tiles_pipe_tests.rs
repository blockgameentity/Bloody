//! The pipeline with a fake fence: a batch is finished only after its wait returned, in order, and
//! the worker side is bounded by the depth.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;

/// A fake copy fence plus the tile's `ready` flag it must gate.
struct Fake {
    signalled: AtomicBool,
    ready: AtomicBool,
    ok: AtomicBool,
}

impl Fake {
    fn new() -> Arc<Fake> {
        Arc::new(Fake { signalled: AtomicBool::new(false), ready: AtomicBool::new(false), ok: AtomicBool::new(true) })
    }
}

fn job(f: &Arc<Fake>, order: &Arc<Mutex<Vec<(usize, bool)>>>, id: usize) -> Job {
    let (w, fin, order) = (f.clone(), f.clone(), order.clone());
    Job {
        wait: Box::new(move || {
            while !w.signalled.load(SeqCst) {
                std::thread::sleep(Duration::from_micros(100));
            }
            w.ok.load(SeqCst)
        }),
        finish: Box::new(move |ok| {
            // The copy completed (the fence signalled) before a tile may become ready.
            assert!(fin.signalled.load(SeqCst), "finish ran before the fence signalled");
            fin.ready.store(ok, SeqCst);
            order.lock().push((id, ok));
        }),
    }
}

#[test]
fn a_tile_becomes_ready_only_after_its_fence_and_in_submission_order() {
    let pipe = Pipe::spawn(4, "test-finish-a");
    let order = Arc::new(Mutex::new(Vec::new()));
    let fakes: Vec<_> = (0..3).map(|_| Fake::new()).collect();
    for (i, f) in fakes.iter().enumerate() {
        pipe.submit(job(f, &order, i));
    }
    std::thread::sleep(Duration::from_millis(20));
    assert!(fakes.iter().all(|f| !f.ready.load(SeqCst)), "nothing is ready before a fence signalled");
    // The second copy completes first: the first is still waited for, so nothing finishes out of order.
    fakes[1].signalled.store(true, SeqCst);
    std::thread::sleep(Duration::from_millis(20));
    assert!(order.lock().is_empty());
    fakes[0].signalled.store(true, SeqCst);
    fakes[2].signalled.store(true, SeqCst);
    pipe.barrier();
    assert_eq!(*order.lock(), vec![(0, true), (1, true), (2, true)]);
    assert!(fakes.iter().all(|f| f.ready.load(SeqCst)));
    assert_eq!(pipe.inflight(), 0);
}

#[test]
fn a_failed_wait_finishes_the_batch_as_failed() {
    let pipe = Pipe::spawn(2, "test-finish-b");
    let order = Arc::new(Mutex::new(Vec::new()));
    let f = Fake::new();
    f.ok.store(false, SeqCst);
    f.signalled.store(true, SeqCst);
    pipe.submit(job(&f, &order, 7));
    pipe.barrier();
    assert_eq!(*order.lock(), vec![(7, false)]);
    assert!(!f.ready.load(SeqCst));
}

#[test]
fn submit_blocks_at_the_depth_and_resumes_when_a_batch_finishes() {
    let pipe = Arc::new(Pipe::spawn(2, "test-finish-c"));
    let order = Arc::new(Mutex::new(Vec::new()));
    let fakes: Vec<_> = (0..3).map(|_| Fake::new()).collect();
    pipe.submit(job(&fakes[0], &order, 0));
    pipe.submit(job(&fakes[1], &order, 1));
    let third_in = Arc::new(AtomicUsize::new(0));
    let t = {
        let (pipe, order, f, third_in) = (pipe.clone(), order.clone(), fakes[2].clone(), third_in.clone());
        std::thread::spawn(move || {
            pipe.submit(job(&f, &order, 2));
            third_in.store(1, SeqCst);
        })
    };
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(third_in.load(SeqCst), 0, "a third batch waits while two are in flight");
    let start = Instant::now();
    fakes[0].signalled.store(true, SeqCst);
    while third_in.load(SeqCst) == 0 {
        assert!(start.elapsed() < Duration::from_secs(5), "submit never resumed");
        std::thread::sleep(Duration::from_millis(1));
    }
    for f in &fakes {
        f.signalled.store(true, SeqCst);
    }
    t.join().unwrap();
    pipe.barrier();
    assert_eq!(order.lock().iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![0, 1, 2]);
}

#[test]
fn a_barrier_with_nothing_in_flight_returns_at_once() {
    let pipe = Pipe::spawn(3, "test-finish-d");
    let t = Instant::now();
    pipe.barrier();
    assert!(t.elapsed() < Duration::from_millis(100));
}
