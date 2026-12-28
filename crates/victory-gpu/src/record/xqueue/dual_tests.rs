//! Unit and concurrent stress tests for `VICTORY_ASYNC_COMPUTE_FAST=1`
//! (dual `xqueue` workers + empty compute fast-forwarding).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::live::Live;
use super::model::{Callback, Model, Next, Point, Ticket, WorkerLane};
use crate::record::submit2::QueueLane::{Compute, Graphics};

fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for: {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn model_next_for_isolates_lanes_and_preserves_run_order() {
    let mut m: Model<&'static str> = Model::new();
    // Queue 1: compute work ahead of graphics.
    m.submit_deferred(1, Compute, false, "c1", 1);
    // Queue 2: graphics work behind a Run callback, then compute work.
    m.submit_deferred(2, Graphics, false, "g1", 1);
    assert!(m.run_after(2, Callback::new(|_| {})).is_none());
    m.submit_deferred(2, Compute, false, "c2_after_run", 1);

    // Compute worker skips queue 2 (front is Graphics) and takes queue 1.
    let c1 = m.next_for(WorkerLane::Compute).expect("c1");
    let Next::Issue(t_c1) = c1.next else { panic!("expected c1 issue") };
    assert_eq!((t_c1.queue, t_c1.lane, t_c1.payload), (1, Compute, "c1"));
    assert!(m.next_for(WorkerLane::Compute).is_none(), "q2 starts with graphics");

    // Graphics worker takes queue 2 even while queue 1 compute is issuing.
    let g1 = m.next_for(WorkerLane::Graphics).expect("g1");
    let Next::Issue(t_g1) = g1.next else { panic!("expected g1 issue") };
    assert_eq!((t_g1.queue, t_g1.lane, t_g1.payload), (2, Graphics, "g1"));
    m.issued(t_g1.queue, t_g1.lane, t_g1.epoch, t_g1.waits, Some(1));

    // Next on queue 2 is `Run`: Compute must NOT take it or skip past it.
    assert!(m.next_for(WorkerLane::Compute).is_none());
    let run = m.next_for(WorkerLane::Graphics).expect("run");
    let Next::Run(cb, pos) = run.next else { panic!("expected Run") };
    assert_eq!(pos, [1, 0]);
    assert_eq!(run.run_queue, Some(2));
    // While Run is executing (`q.issuing == true`), Compute MUST NOT pop c2_after_run!
    assert!(m.next_for(WorkerLane::Compute).is_none(), "compute overtook in-flight Run");
    cb.call(pos);
    m.finish_run(2);

    // Now Compute can pick up c2_after_run.
    let c2 = m.next_for(WorkerLane::Compute).expect("c2_after_run");
    let Next::Issue(t_c2) = c2.next else { panic!("expected c2 issue") };
    assert_eq!((t_c2.queue, t_c2.lane, t_c2.payload), (2, Compute, "c2_after_run"));
    m.issued(t_c1.queue, t_c1.lane, t_c1.epoch, t_c1.waits, Some(1));
    m.issued(t_c2.queue, t_c2.lane, t_c2.epoch, t_c2.waits, Some(2));
    assert_eq!(m.unissued(), (0, 0));
}

#[test]
fn empty_compute_fast_forward_avoids_fake_cross_lane_wait() {
    let mut m: Model<&'static str> = Model::new();
    let label = (1usize << 63) | 0x2000;
    m.set_precise(true);

    // 1. Graphics queue 1 submits g1 = 1.
    m.submit_deferred(1, Graphics, false, "g1", 1);
    let Next::Issue(t_g1) = m.next_for(WorkerLane::Graphics).unwrap().next else { panic!() };
    m.issued(1, Graphics, t_g1.epoch, t_g1.waits, Some(1));
    m.label_issued(label, 1, [1, 0]);

    // 2. Compute queue 2 waits on label 1 (joins [1, 0]), then has an empty compute
    //    submission that fast-forwards (`issued(..., None)`) without creating c1.
    m.wait(2, label, 1, 0, true);
    m.submit_deferred(2, Compute, false, "empty_c", 1);
    let Next::Issue(t_ec) = m.next_for(WorkerLane::Compute).unwrap().next else { panic!() };
    let q2_pos = m.queue_pos(2);
    let point = [q2_pos[0].max(t_ec.waits[0]), q2_pos[1].max(t_ec.waits[1])];
    assert_eq!(point, [1, 0]);
    m.issued(2, Compute, t_ec.epoch, t_ec.waits, None);
    let reply = (1usize << 63) | 0x3000;
    m.label_issued(reply, 1, point);

    // 3. Graphics queue 1 waits on reply 1 and submits g2: NO compute wait needed!
    m.wait(1, reply, 1, 0, true);
    m.submit_deferred(1, Graphics, false, "g2", 1);
    let Next::Issue(t_g2) = m.next_for(WorkerLane::Graphics).unwrap().next else { panic!() };
    assert_eq!(t_g2.waits[1], 0, "no fake empty-compute cross-lane wait");
    assert_eq!(m.lane_issued(Compute), 0, "no empty compute submission was issued");
    m.issued(1, Graphics, t_g2.epoch, t_g2.waits, Some(2));
}

#[test]
fn empty_compute_fast_forward_keeps_real_compute_dependency() {
    let mut m: Model<&'static str> = Model::new();
    let label = (1usize << 63) | 0x4000;
    m.set_precise(true);

    // Queue 2 runs real compute c1 = 1, then an empty compute segment.
    m.submit_deferred(2, Compute, false, "real_c1", 1);
    let Next::Issue(t_c1) = m.next_for(WorkerLane::Compute).unwrap().next else { panic!() };
    m.issued(2, Compute, t_c1.epoch, t_c1.waits, Some(1));

    m.submit_deferred(2, Compute, false, "empty_c", 1);
    let Next::Issue(t_ec) = m.next_for(WorkerLane::Compute).unwrap().next else { panic!() };
    let q2_pos = m.queue_pos(2);
    let point = [q2_pos[0].max(t_ec.waits[0]), q2_pos[1].max(t_ec.waits[1])];
    assert_eq!(point, [0, 1]);
    m.issued(2, Compute, t_ec.epoch, t_ec.waits, None);
    m.label_issued(label, 1, point);

    // Graphics waits on label 1: MUST still wait for real_c1 (compute = 1)!
    m.wait(1, label, 1, 0, true);
    m.submit_deferred(1, Graphics, false, "g1", 1);
    let Next::Issue(t_g1) = m.next_for(WorkerLane::Graphics).unwrap().next else { panic!() };
    assert_eq!(t_g1.waits[1], 1, "real compute dependency preserved");
    m.issued(1, Graphics, t_g1.epoch, t_g1.waits, Some(1));
}

#[test]
fn dual_workers_never_starve_graphics_behind_slow_compute_or_compute_behind_present() {
    static BLOCK_COMPUTE: AtomicBool = AtomicBool::new(true);
    static COMPUTE_ENTERED: AtomicBool = AtomicBool::new(false);
    static GFX_DONE: AtomicU64 = AtomicU64::new(0);
    static CMP_DONE: AtomicU64 = AtomicU64::new(0);
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();

    fn issue(t: Ticket<u32>) {
        let l = *LIVE.get().unwrap();
        if t.lane == Compute {
            if t.payload == 1 {
                COMPUTE_ENTERED.store(true, Ordering::Release);
                wait_until("release compute block", || !BLOCK_COMPUTE.load(Ordering::Acquire));
            }
            let v = CMP_DONE.fetch_add(1, Ordering::AcqRel) + 1;
            l.issued(t.queue, t.lane, t.epoch, t.waits, Some(v));
        } else {
            let v = GFX_DONE.fetch_add(1, Ordering::AcqRel) + 1;
            l.issued(t.queue, t.lane, t.epoch, t.waits, Some(v));
        }
    }

    let l: &'static Live<u32> = LIVE.get_or_init(|| {
        let live = Box::leak(Box::new(Live::new(true, issue, |_, _, _| {})));
        live.enable_dual_workers();
        live
    });

    // Queue 11 holds Compute submit 1 behind dummy_fence so the compute worker executes it.
    let mut dummy_fence = 0x9000usize;
    l.wait(11, dummy_fence, 1, 0);
    l.submit(11, Compute, false, 1);
    l.cpu_reached(dummy_fence, 1);
    wait_until("compute worker entered blocked submit", || COMPUTE_ENTERED.load(Ordering::Acquire));

    // While compute worker is COMPLETELY blocked, submit 10 graphics tickets on queue 12 (held briefly so worker runs them).
    dummy_fence += 8;
    let before_g = GFX_DONE.load(Ordering::Acquire);
    l.wait(12, dummy_fence, 1, 0);
    for i in 0..10 {
        l.submit(12, Graphics, false, i);
    }
    l.cpu_reached(dummy_fence, 1);
    wait_until("all 10 graphics ran while compute stayed blocked", || {
        GFX_DONE.load(Ordering::Acquire) >= before_g + 10
    });

    // Now unblock compute and verify reverse direction: Present (`run_after`) blocked on queue 13
    // does NOT stop compute submissions on queue 14 from executing.
    BLOCK_COMPUTE.store(false, Ordering::Release);
    wait_until("compute caught up", || CMP_DONE.load(Ordering::Acquire) >= 1);

    let block_present = std::sync::Arc::new(AtomicBool::new(true));
    let present_entered = std::sync::Arc::new(AtomicBool::new(false));
    let bp = std::sync::Arc::clone(&block_present);
    let pe = std::sync::Arc::clone(&present_entered);
    dummy_fence += 8;
    l.wait(13, dummy_fence, 1, 0);
    l.run_after(13, move |_| {
        pe.store(true, Ordering::Release);
        wait_until("release present block", || !bp.load(Ordering::Acquire));
    });
    l.cpu_reached(dummy_fence, 1);
    wait_until("graphics worker entered blocked present", || present_entered.load(Ordering::Acquire));

    dummy_fence += 8;
    let before_c = CMP_DONE.load(Ordering::Acquire);
    l.wait(14, dummy_fence, 1, 0);
    for i in 10..20 {
        l.submit(14, Compute, false, i);
    }
    l.cpu_reached(dummy_fence, 1);
    wait_until("all 10 compute ran while present stayed blocked", || {
        CMP_DONE.load(Ordering::Acquire) >= before_c + 10
    });

    block_present.store(false, Ordering::Release);
    wait_until("drained", || l.unissued() == (0, 0));
}

#[test]
fn dual_workers_stress_interleaved_cross_lane_fences_zero_deadlock_exact_order() {
    #[derive(Default)]
    struct Trace {
        next_lane: [u64; 2],
        per_queue: HashMap<usize, Vec<u32>>,
        issued_count: usize,
        violations: Vec<String>,
        wait_edges: Vec<(usize, u32, Point)>,
    }

    static TRACE: OnceLock<Mutex<Trace>> = OnceLock::new();
    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();

    fn issue(t: Ticket<u32>) {
        let l = *LIVE.get().unwrap();
        let tr = TRACE.get().unwrap();
        // Record value and verify every wait names an ALREADY issued submission.
        let value = {
            let mut g = tr.lock();
            for lane_idx in 0..2 {
                let issued_so_far = g.next_lane[lane_idx];
                if t.waits[lane_idx] > issued_so_far {
                    g.violations.push(format!(
                        "ticket q={} seq={} waited on lane {} val {} > issued {}",
                        t.queue, t.payload, lane_idx, t.waits[lane_idx], issued_so_far
                    ));
                }
            }
            let prev = g.per_queue.get(&t.queue).and_then(|v| v.last().copied());
            if let Some(prev) = prev
                && t.payload <= prev
            {
                g.violations.push(format!(
                    "queue {} out of order: {} after {}",
                    t.queue, t.payload, prev
                ));
            }
            g.per_queue.entry(t.queue).or_default().push(t.payload);
            g.wait_edges.push((t.queue, t.payload, t.waits));
            let idx = t.lane.index();
            g.next_lane[idx] += 1;
            g.issued_count += 1;
            g.next_lane[idx]
        };
        if t.payload % 7 == 0 {
            std::thread::yield_now();
        }
        l.issued(t.queue, t.lane, t.epoch, t.waits, Some(value));
    }

    fn tell(fence: usize, value: u64, _point: Point) {
        let l = *LIVE.get().unwrap();
        l.cpu_reached(fence, value);
    }

    let _ = TRACE.set(Mutex::new(Trace::default()));
    let l: &'static Live<u32> = LIVE.get_or_init(|| {
        let live = Box::leak(Box::new(Live::new(true, issue, tell)));
        live.enable_dual_workers();
        live
    });

    // Interleave 4 queues (2 graphics-heavy, 2 compute-heavy) with ping-pong Wait-before-Signal.
    const ROUNDS: u32 = 120;
    let mut seq = [0u32; 4];
    let mut fence_base = 0x10_000usize;
    let mut total_expected = 0usize;

    for r in 0..ROUNDS {
        let qg = 1 + (r as usize % 2);
        let qc = 3 + (r as usize % 2);
        let f_g_to_c = fence_base;
        let f_c_to_g = fence_base + 8;
        fence_base += 16;

        // Deliberately submit Wait-before-Signal on alternating rounds!
        if r % 2 == 0 {
            l.wait(qc, f_g_to_c, 1, 0);
            seq[qc - 1] += 1;
            if let Some(t) = l.submit(qc, Compute, false, seq[qc - 1]) {
                issue(t);
            }
            total_expected += 1;
            let _ = l.signal(qc, f_c_to_g, 1);

            seq[qg - 1] += 1;
            if let Some(t) = l.submit(qg, Graphics, false, seq[qg - 1]) {
                issue(t);
            }
            total_expected += 1;
            let told = l.signal(qg, f_g_to_c, 1);
            if let super::model::Told::Now { point } = told {
                tell(f_g_to_c, 1, point);
            }

            l.wait(qg, f_c_to_g, 1, 0);
            seq[qg - 1] += 1;
            if let Some(t) = l.submit(qg, Graphics, false, seq[qg - 1]) {
                issue(t);
            }
            total_expected += 1;
        } else {
            seq[qg - 1] += 1;
            if let Some(t) = l.submit(qg, Graphics, false, seq[qg - 1]) {
                issue(t);
            }
            total_expected += 1;
            let told = l.signal(qg, f_g_to_c, 1);
            if let super::model::Told::Now { point } = told {
                tell(f_g_to_c, 1, point);
            }
            l.wait(qc, f_g_to_c, 1, 0);
            seq[qc - 1] += 1;
            if let Some(t) = l.submit(qc, Compute, false, seq[qc - 1]) {
                issue(t);
            }
            total_expected += 1;
            let _ = l.signal(qc, f_c_to_g, 1);
            // Insert a Run callback on the graphics queue before the final submit.
            l.run_after(qg, |_| {});
            l.wait(qg, f_c_to_g, 1, 0);
            seq[qg - 1] += 1;
            if let Some(t) = l.submit(qg, Graphics, false, seq[qg - 1]) {
                issue(t);
            }
            total_expected += 1;
        }
    }

    wait_until("all stress submissions issued", || {
        TRACE.get().unwrap().lock().issued_count == total_expected
    });
    let g = TRACE.get().unwrap().lock();
    assert!(g.violations.is_empty(), "ordering violations: {:?}", g.violations);
    assert_eq!(l.unissued(), (0, 0));
    assert!(l.position(1).is_some());
    assert!(l.position(2).is_some());
    assert!(l.position(3).is_some());
    assert!(l.position(4).is_some());
}
