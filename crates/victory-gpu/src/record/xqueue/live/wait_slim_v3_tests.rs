use super::*;
use crate::record::submit2::QueueLane;
use crate::record::xqueue::model::{Callback, Ticket};
use parking_lot::Mutex;
use std::sync::OnceLock;

/// Serializes tests that observe process-global counters (`RELEASE_BATCHES`, `WORKER_BUSY`).
static GLOBAL_GUARD: Mutex<()> = Mutex::new(());

#[test]
fn parse_enabled_defaults_off_and_accepts_truthy_ascii() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("yes")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("ON")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some(" TrUe ")));
}

#[test]
fn drain_batch_single_preserves_exact_fifo_order_and_stops_at_issue() {
    let _guard = GLOBAL_GUARD.lock();
    static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();

    fn issue_cb(t: Ticket<u32>) {
        EVENTS.lock().push(format!("issue:{}", t.payload));
        LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(u64::from(t.payload)));
    }
    fn tell_cb(fence: usize, value: u64, _point: [u64; 2]) {
        EVENTS.lock().push(format!("tell:{fence:#x}={value}"));
    }

    EVENTS.lock().clear();
    let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, issue_cb, tell_cb))));
    let q1 = 0x1001;
    let f_hold = 0x2001;
    let f1 = 0x2002;
    let f2 = 0x2003;

    // Hold q1, queue [tell f1=1, tell f2=2, run 10, issue 7, tell f1=3, issue 8].
    let mut st = l.st();
    assert!(st.model.wait(q1, f_hold, 1, 0, true));
    let _ = st.model.signal(q1, f1, 1);
    let _ = st.model.signal(q1, f2, 2);
    let _ = st.model.run_after(q1, Callback::new(|_| EVENTS.lock().push("run:10".into())));
    let _ = st.model.submit(q1, QueueLane::Graphics, false, 7);
    let _ = st.model.signal(q1, f1, 3);
    let _ = st.model.submit(q1, QueueLane::Graphics, false, 8);
    assert_eq!(st.model.cpu_reached(f_hold, 1), 1);

    let b0 = RELEASE_BATCHES.load(Relaxed);
    let i0 = RELEASE_ITEMS.load(Relaxed);

    // One drain pulls [tell f1=1, tell f2=2, run:10, issue:7] and stops right at issue:7!
    let batch1 = l.drain_batch_single(&mut st);
    assert_eq!(batch1.items.len(), 4);
    assert!(batch1.has_heavy);
    assert_eq!(RELEASE_BATCHES.load(Relaxed) - b0, 1);
    assert_eq!(RELEASE_ITEMS.load(Relaxed) - i0, 4);
    drop(st);

    l.execute_batch_single(batch1);
    assert_eq!(
        *EVENTS.lock(),
        vec!["tell:0x2002=1", "tell:0x2003=2", "run:10", "issue:7"]
    );

    // Second drain picks up [tell f1=3, issue:8] after issue:7 called `issued()`.
    let mut st = l.st();
    let batch2 = l.drain_batch_single(&mut st);
    assert_eq!(batch2.items.len(), 2);
    drop(st);
    l.execute_batch_single(batch2);
    assert_eq!(
        *EVENTS.lock(),
        vec![
            "tell:0x2002=1",
            "tell:0x2003=2",
            "run:10",
            "issue:7",
            "tell:0x2002=3",
            "issue:8"
        ]
    );
}

#[test]
fn drain_batch_single_pure_tell_batch_does_not_mark_worker_busy() {
    let _guard = GLOBAL_GUARD.lock();
    static TELLS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();
    fn tell_cb(fence: usize, value: u64, _point: [u64; 2]) {
        TELLS.lock().push((fence, value));
    }

    TELLS.lock().clear();
    let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, |_| {}, tell_cb))));
    let q = 0x3001;
    let f_hold = 0x4001;
    let mut st = l.st();
    assert!(st.model.wait(q, f_hold, 1, 0, true));
    for v in 1..=10u64 {
        let _ = st.model.signal(q, 0x4100 + v as usize, v);
    }
    assert_eq!(st.model.cpu_reached(f_hold, 1), 1);

    let batch = l.drain_batch_single(&mut st);
    assert_eq!(batch.items.len(), 10);
    assert!(!batch.has_heavy);
    drop(st);
    l.execute_batch_single(batch);
    assert!(!release::WORKER_BUSY.load(Relaxed));
    assert_eq!(TELLS.lock().len(), 10);
    for (idx, &(f, v)) in TELLS.lock().iter().enumerate() {
        assert_eq!(f, 0x4101 + idx);
        assert_eq!(v, (idx + 1) as u64);
    }
}

#[test]
fn drain_batch_dual_stops_at_run_and_preserves_fence_order() {
    let _guard = GLOBAL_GUARD.lock();
    static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();

    fn tell_cb(fence: usize, value: u64, _point: [u64; 2]) {
        EVENTS.lock().push(format!("tell:{fence:#x}={value}"));
    }

    EVENTS.lock().clear();
    let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, |_| {}, tell_cb))));
    l.enable_dual_workers();
    let q = 0x5001;
    let f_hold = 0x6001;
    let mut st = l.st();
    assert!(st.model.wait(q, f_hold, 1, 0, true));
    let _ = st.model.signal(q, 0x6002, 1);
    let _ = st.model.signal(q, 0x6003, 2);
    let _ = st.model.run_after(q, Callback::new(|_| EVENTS.lock().push("run:A".into())));
    let _ = st.model.signal(q, 0x6004, 3);
    assert_eq!(st.model.cpu_reached(f_hold, 1), 1);

    let batch1 = l.drain_batch_dual(&mut st, WorkerLane::Graphics);
    assert_eq!(batch1.items.len(), 3);
    assert!(batch1.has_heavy);
    drop(st);
    l.execute_batch_dual(batch1, false);
    // `finish_run` inside `execute_batch_dual` kicks the graphics worker, so `tell:0x6004=3`
    // may be delivered either by that worker or by our explicit drain below.
    let deadline = Instant::now() + std::time::Duration::from_secs(1);
    while EVENTS.lock().len() < 4 && Instant::now() < deadline {
        let mut st = l.st();
        let batch2 = l.drain_batch_dual(&mut st, WorkerLane::Graphics);
        drop(st);
        if !batch2.items.is_empty() {
            l.execute_batch_dual(batch2, false);
        } else {
            std::thread::yield_now();
        }
    }
    assert_eq!(
        *EVENTS.lock(),
        vec!["tell:0x6002=1", "tell:0x6003=2", "run:A", "tell:0x6004=3"]
    );
}

#[test]
fn drain_batch_single_drains_cleanly_under_concurrent_contention() {
    let _guard = GLOBAL_GUARD.lock();
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();
    static GOT_BY_FENCE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static ISSUED_SEQ: Mutex<Vec<u32>> = Mutex::new(Vec::new());

    fn issue_cb(t: Ticket<u32>) {
        ISSUED_SEQ.lock().push(t.payload);
        LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(u64::from(t.payload)));
    }
    fn tell_cb(fence: usize, value: u64, _point: [u64; 2]) {
        if fence == 0x7100 {
            GOT_BY_FENCE.lock().push(value);
        }
    }

    GOT_BY_FENCE.lock().clear();
    ISSUED_SEQ.lock().clear();
    let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, issue_cb, tell_cb))));
    let q = 0x7001;
    let f_hold = 0x7002;
    let f_seq = 0x7100;
    let n = 64u64;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_w = Arc::clone(&stop);

    // Worker thread draining via `drain_batch_single` / `execute_batch_single`.
    let worker = std::thread::spawn(move || {
        while !stop_w.load(Relaxed) || ISSUED_SEQ.lock().len() < n as usize || GOT_BY_FENCE.lock().len() < n as usize {
            let mut st = l.st();
            let batch = l.drain_batch_single(&mut st);
            if batch.items.is_empty() {
                drop(st);
                std::thread::yield_now();
                continue;
            }
            drop(st);
            l.execute_batch_single(batch);
        }
    });

    // Producer interleaves hold, signals, submits, and releases.
    for i in 1..=n {
        {
            let mut st = l.st();
            let hold_val = i * 10;
            let _ = st.model.wait(q, f_hold, hold_val, 0, true);
            let _ = st.model.signal(q, f_seq, i);
            let _ = st.model.submit(q, QueueLane::Graphics, false, i as u32);
            let _ = st.model.cpu_reached(f_hold, hold_val);
            l.publish(&mut st);
        }
        if i % 8 == 0 {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
    stop.store(true, Relaxed);
    worker.join().unwrap();

    let got_f = GOT_BY_FENCE.lock().clone();
    let got_i = ISSUED_SEQ.lock().clone();
    let exp_f: Vec<u64> = (1..=n).collect();
    let exp_i: Vec<u32> = (1..=n as u32).collect();
    assert_eq!(got_f, exp_f, "signals must drain in exact FIFO fence order");
    assert_eq!(got_i, exp_i, "submissions must issue in exact FIFO order");
}

#[test]
#[ignore = "CPU microbench; run with --release -- --ignored"]
fn bench_wait_slim_v3_release_drain_batching() {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();
    fn tell_cb(_fence: usize, _value: u64, _point: [u64; 2]) {
        COUNT.fetch_add(1, Relaxed);
    }

    let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, |_| {}, tell_cb))));
    let rounds = 2_000usize;
    let signals_per_round = 16usize;
    let q = 0x9001;
    let f_hold = 0x9100;

    // 1. Per-item lock/pop/publish (baseline).
    COUNT.store(0, Relaxed);
    let t0 = Instant::now();
    for r in 0..rounds {
        {
            let mut st = l.st();
            let hold_val = (r + 1) as u64;
            assert!(st.model.wait(q, f_hold, hold_val, 0, true));
            for v in 1..=signals_per_round {
                let _ = st.model.signal(q, 0x9200 + v, v as u64);
            }
            let _ = st.model.cpu_reached(f_hold, hold_val);
        }
        loop {
            let mut st = l.st();
            let Some(n) = st.model.next() else { break };
            l.publish(&mut st);
            picked_up();
            drop(st);
            release::WORKER_BUSY.store(true, Relaxed);
            if let Next::Tell { fence, value, point } = n {
                (l.tell)(fence, value, point);
            }
            release::WORKER_BUSY.store(false, Relaxed);
        }
    }
    let base_us = t0.elapsed().as_micros();
    let expected = (rounds * signals_per_round) as u64;
    assert_eq!(COUNT.load(Relaxed), expected);

    // 2. Batched drain (VICTORY_WAIT_SLIM_V3).
    COUNT.store(0, Relaxed);
    let b0 = RELEASE_BATCHES.load(Relaxed);
    let t1 = Instant::now();
    for r in 0..rounds {
        {
            let mut st = l.st();
            let hold_val = (rounds + r + 1) as u64;
            assert!(st.model.wait(q, f_hold, hold_val, 0, true));
            for v in 1..=signals_per_round {
                let _ = st.model.signal(q, 0x9200 + v, v as u64);
            }
            let _ = st.model.cpu_reached(f_hold, hold_val);
        }
        loop {
            let mut st = l.st();
            let batch = l.drain_batch_single(&mut st);
            if batch.items.is_empty() {
                break;
            }
            drop(st);
            l.execute_batch_single(batch);
        }
    }
    let v3_us = t1.elapsed().as_micros();
    let batches = RELEASE_BATCHES.load(Relaxed) - b0;
    assert_eq!(COUNT.load(Relaxed), expected);
    println!(
        "bench_wait_slim_v3_release: {expected} tells across {rounds} rounds | base={base_us} us (locks={expected}) vs v3={v3_us} us (batches={batches}, speedup={:.2}x)",
        base_us as f64 / v3_us.max(1) as f64
    );
}
