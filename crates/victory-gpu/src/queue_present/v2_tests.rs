//! Unit, ordering, and CPU contention microbench tests for `VICTORY_PRESENT_ASYNC_V2=1`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::*;
use crate::record::QueueLane;
use crate::record::xqueue::Live;
use crate::record::xqueue::model::Ticket;

#[test]
fn choose_v2_route_defers_under_frame_dump_and_avoids_idle_waits() {
    // Strict diagnostics (framecap / isolator / fence_serial) must stay synchronous.
    assert_eq!(
        choose_v2_route(true, true, || true, || Some([0, 0])),
        PresentRoute::SyncWait { over_cap: false }
    );
    // Async present always defers.
    assert_eq!(
        choose_v2_route(false, true, || false, || Some([0, 0])),
        PresentRoute::Defer
    );
    // Even with async_present off (e.g. `VICTORY_FRAME_DUMP`), a deferrable hold/backlog defers.
    assert_eq!(
        choose_v2_route(false, false, || true, || None),
        PresentRoute::Defer
    );
    // Idle queue (not deferrable because not busy): inline with zero `xq.present()` condvar wait.
    assert_eq!(
        choose_v2_route(false, false, || false, || Some([12, 3])),
        PresentRoute::InlineIdle([12, 3])
    );
    // Busy and over_cap (not deferrable and position is None): bounded ring-safety wait.
    assert_eq!(
        choose_v2_route(false, false, || false, || None),
        PresentRoute::SyncWait { over_cap: true }
    );
}

#[test]
fn deferred_presents_run_strictly_after_held_work_with_nonblocking_caller() {
    static ISSUED: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
    static LIVE: std::sync::OnceLock<&'static Live<u64>> = std::sync::OnceLock::new();
    static NEXT_VAL: AtomicU64 = AtomicU64::new(1);

    fn issue_stub(t: Ticket<u64>) {
        // Simulate work latency while releasing the hold.
        std::thread::sleep(Duration::from_millis(8));
        ISSUED.lock().push(t.payload);
        let val = NEXT_VAL.fetch_add(1, Ordering::Relaxed);
        LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(val));
    }

    ISSUED.lock().clear();
    let xq = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, issue_stub, |_, _, _| {}))));
    let q = 0x9901;
    // Register a real label fence so `xqueue-poll` reads `Some(0)` instead of force-releasing.
    static WORD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    WORD.store(0, Ordering::SeqCst);
    let fence = crate::list::label_fence(WORD.as_ptr() as u64, false);

    // Hold the queue behind an unmet fence wait and enqueue two submissions.
    xq.wait(q, fence, 1, 0);
    assert!(xq.submit(q, QueueLane::Graphics, false, 1).is_none());
    assert!(xq.submit(q, QueueLane::Compute, false, 2).is_none());

    // Simulate `VICTORY_PRESENT_ASYNC_V2=1` with `frame_dump` active (async_present = false):
    // `present_deferrable` is true so `Present` returns immediately without blocking!
    let t0 = Instant::now();
    let route = choose_v2_route(false, false, || xq.present_deferrable(q), || xq.position(q));
    assert_eq!(route, PresentRoute::Defer);
    let seen_point = Arc::new(parking_lot::Mutex::new(None));
    let sp = seen_point.clone();
    xq.run_after(q, move |point| {
        ISSUED.lock().push(999);
        *sp.lock() = Some(point);
    });
    let call_elapsed = t0.elapsed();
    assert!(
        call_elapsed < Duration::from_millis(5),
        "deferred present must not block caller on held queue (took {call_elapsed:?})"
    );

    // Release the hold: submissions 1 and 2 must complete strictly before present 999!
    WORD.store(1, Ordering::SeqCst);
    xq.cpu_reached(fence, 1);
    let deadline = Instant::now() + Duration::from_secs(2);
    while seen_point.lock().is_none() {
        assert!(Instant::now() < deadline, "deferred present callback never ran");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*ISSUED.lock(), vec![1, 2, 999]);
    let point = seen_point.lock().expect("point recorded");
    assert!(point[0] >= 1 && point[1] >= 1, "expected [gfx, compute] >= [1, 1], got {point:?}");
}

#[test]
fn microbench_present_blocking_sync_vs_v2_defer_under_holds() {
    static NEXT_VAL: AtomicU64 = AtomicU64::new(1);
    static LIVE_SYNC: std::sync::OnceLock<&'static Live<u64>> = std::sync::OnceLock::new();
    static LIVE_V2: std::sync::OnceLock<&'static Live<u64>> = std::sync::OnceLock::new();

    fn issue_sync(t: Ticket<u64>) {
        std::thread::sleep(Duration::from_millis(4));
        let val = NEXT_VAL.fetch_add(1, Ordering::Relaxed);
        LIVE_SYNC.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(val));
    }
    fn issue_v2(t: Ticket<u64>) {
        std::thread::sleep(Duration::from_millis(4));
        let val = NEXT_VAL.fetch_add(1, Ordering::Relaxed);
        LIVE_V2.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(val));
    }

    const FRAMES: usize = 16;
    static SYNC_WORDS: [std::sync::atomic::AtomicU32; FRAMES] = [const { std::sync::atomic::AtomicU32::new(0) }; FRAMES];
    static V2_WORDS: [std::sync::atomic::AtomicU32; FRAMES] = [const { std::sync::atomic::AtomicU32::new(0) }; FRAMES];
    let xq_sync = LIVE_SYNC.get_or_init(|| Box::leak(Box::new(Live::new(true, issue_sync, |_, _, _| {}))));
    let t_sync = Instant::now();
    for (f, word) in SYNC_WORDS.iter().enumerate() {
        let q = 0x8100;
        word.store(0, Ordering::SeqCst);
        let fence = crate::list::label_fence(word.as_ptr() as u64, false);
        xq_sync.wait(q, fence, 1, 0);
        assert!(xq_sync.submit(q, QueueLane::Graphics, false, f as u64).is_none());
        word.store(1, Ordering::SeqCst);
        xq_sync.cpu_reached(fence, 1);
        let _ = xq_sync.present(q);
    }
    let sync_dur = t_sync.elapsed();

    let xq_v2 = LIVE_V2.get_or_init(|| Box::leak(Box::new(Live::new(true, issue_v2, |_, _, _| {}))));
    let done = Arc::new(AtomicU64::new(0));
    let t_v2_submit = Instant::now();
    for (f, word) in V2_WORDS.iter().enumerate() {
        let q = 0x8200;
        word.store(0, Ordering::SeqCst);
        let fence = crate::list::label_fence(word.as_ptr() as u64, false);
        xq_v2.wait(q, fence, 1, 0);
        assert!(xq_v2.submit(q, QueueLane::Graphics, false, f as u64).is_none());
        word.store(1, Ordering::SeqCst);
        xq_v2.cpu_reached(fence, 1);
        let d = done.clone();
        xq_v2.run_after(q, move |_| {
            d.fetch_add(1, Ordering::Release);
        });
    }
    let v2_caller_dur = t_v2_submit.elapsed();
    let deadline = Instant::now() + Duration::from_secs(5);
    while done.load(Ordering::Acquire) < FRAMES as u64 {
        assert!(Instant::now() < deadline, "v2 deferred presents did not drain");
        std::thread::sleep(Duration::from_millis(1));
    }
    let v2_total_dur = t_v2_submit.elapsed();

    println!(
        "present microbench ({} held frames): sync_caller={:.2}ms | v2_caller={:.2}ms (total_drain={:.2}ms) | caller_speedup={:.1}x",
        FRAMES,
        sync_dur.as_secs_f64() * 1e3,
        v2_caller_dur.as_secs_f64() * 1e3,
        v2_total_dur.as_secs_f64() * 1e3,
        sync_dur.as_secs_f64() / v2_caller_dur.as_secs_f64().max(1e-9),
    );
    assert!(
        v2_caller_dur < sync_dur / 4,
        "expected v2 caller time ({v2_caller_dur:?}) << sync caller time ({sync_dur:?})"
    );
}
