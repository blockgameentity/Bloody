//! Deterministic unit tests and tail-latency stress benchmarks for `VICTORY_FENCE_WAKE_V2`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::engine::{Due, Engine, Gpu, TellBatch};
use super::wake_v2::{
    ShardedInFlight, WaitOutcome, WakeHub, coalesce_fence_dues, compute_need_hitting_set,
    parse_flag,
};
use crate::queue::Written;

fn due(fence: usize, value: u64, graphics: u64, compute: u64) -> Due {
    Due { fence, value, graphics, compute, writes: Vec::new(), pushed_ns: 0 }
}

fn write_due(at: u64, v: u64, graphics: u64, compute: u64) -> Due {
    Due { fence: 0, value: 0, graphics, compute, writes: vec![(at, Written::Value(v), 4)], pushed_ns: 0 }
}

#[test]
fn flag_parser_defaults_off_and_accepts_1_on_true() {
    assert!(parse_flag("1"));
    assert!(parse_flag(" 1 "));
    assert!(parse_flag("on"));
    assert!(parse_flag("ON"));
    assert!(parse_flag("true"));
    assert!(parse_flag("True"));
    for off in ["", "0", "off", "false", "no", "2", "maybe"] {
        assert!(!parse_flag(off), "unexpectedly enabled for {off:?}");
    }
}

#[test]
fn hitting_set_avoids_redundant_two_lane_arms_and_is_complete() {
    assert_eq!(compute_need_hitting_set([10, 5], &[], 0), ([10, 5], 0));
    assert_eq!(compute_need_hitting_set([0, 0], &[], 1), ([0, 0], 0));
    assert_eq!(compute_need_hitting_set([10, 0], &[(12, 7)], 1), ([10, 0], 1));
    assert_eq!(compute_need_hitting_set([0, 5], &[(99, 8)], 0), ([0, 5], 1));
    assert_eq!(compute_need_hitting_set([0, 0], &[(10, 20), (14, 15)], 0), ([10, 0], 1));
    assert_eq!(compute_need_hitting_set([0, 0], &[(10, 20), (14, 15)], 1), ([0, 15], 1));
    assert_eq!(compute_need_hitting_set([10, 0], &[(12, 9), (8, 12)], 1), ([10, 12], 2));
}

#[test]
fn coalesce_fence_dues_keeps_max_per_fence_and_preserves_writes_in_order() {
    let input = vec![
        due(1, 10, 1, 0),
        due(2, 5, 0, 2),
        due(1, 12, 3, 0),
        due(1, 11, 2, 1),
        write_due(0x1000, 77, 4, 0),
        write_due(0x1000, 88, 5, 0),
        due(2, 9, 0, 6),
    ];
    let (out, coalesced) = coalesce_fence_dues(input);
    assert_eq!(coalesced, 3);
    assert_eq!(out.len(), 4);
    assert_eq!((out[0].fence, out[0].value, out[0].graphics, out[0].compute), (1, 12, 3, 1));
    assert_eq!((out[1].fence, out[1].value, out[1].compute), (2, 9, 6));
    assert_eq!(out[2].writes.len(), 1);
    assert_eq!(out[3].writes.len(), 1);
    assert!(matches!(out[2].writes[0].1, Written::Value(77)));
    assert!(matches!(out[3].writes[0].1, Written::Value(88)));
}

#[test]
fn sharded_in_flight_preserves_duplicates_and_order() {
    let map = ShardedInFlight::new();
    let a = 0x73_0000_1000u64;
    let b = 0x73_0000_1040u64;
    map.note(&[(a, Written::Value(10), 4), (a, Written::Value(10), 4), (b, Written::Value(42), 8)]);
    assert_eq!(map.get_raw(a), Some((10, false)));
    assert_eq!(map.get_raw(b), Some((42, true)));
    map.pop_landed(&[(a, 10), (b, 42)]);
    assert_eq!(map.get_raw(a), Some((10, false)));
    assert_eq!(map.get_raw(b), None);
    map.pop_landed(&[(a, 10)]);
    assert_eq!(map.get_raw(a), None);
}

#[test]
fn wake_hub_zero_missed_wakes_under_concurrent_stress() {
    let hub = Arc::new(WakeHub::new());
    let n_iters = 500u64;
    let n_addrs = 4usize;
    let vals: Arc<Vec<AtomicU64>> = Arc::new((0..n_addrs).map(|_| AtomicU64::new(0)).collect());
    let missed = Arc::new(AtomicU64::new(0));

    let waiters: Vec<_> = (0..n_addrs)
        .map(|i| {
            let hub = Arc::clone(&hub);
            let vals = Arc::clone(&vals);
            let missed = Arc::clone(&missed);
            let addr = 0x72_0000_0000u64 + (i as u64) * 64;
            std::thread::spawn(move || {
                for target in 1..=n_iters {
                    let out = hub.wait_until_met(addr, Duration::from_secs(2), || {
                        vals[i].load(Ordering::Acquire) >= target
                    });
                    if out != WaitOutcome::Met {
                        missed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
        })
        .collect();

    let producers: Vec<_> = (0..n_addrs)
        .map(|i| {
            let hub = Arc::clone(&hub);
            let vals = Arc::clone(&vals);
            let addr = 0x72_0000_0000u64 + (i as u64) * 64;
            std::thread::spawn(move || {
                for target in 1..=n_iters {
                    vals[i].store(target, Ordering::Release);
                    hub.notify_addr(addr);
                    if target & 7 == 0 {
                        std::thread::yield_now();
                    }
                }
            })
        })
        .collect();

    for t in waiters.into_iter().chain(producers) {
        t.join().unwrap();
    }
    assert_eq!(missed.load(Ordering::Relaxed), 0, "missed wakes detected");
}

#[test]
fn value_wait_wait_until_met_wakes_immediately_on_notify() {
    let label = Box::new(0u64);
    let addr = &*label as *const u64 as u64;
    let wait = crate::list::ValueWait::for_test(addr, 7, 9, true);
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        // SAFETY: `label` outlives the joined thread.
        unsafe { (addr as *mut u64).write(9) };
        super::wake_v2::hub().notify_addr(addr);
    });
    let began = Instant::now();
    assert!(wait.wait_until_met(Duration::from_secs(2)));
    assert!(began.elapsed() < Duration::from_millis(500));
    t.join().unwrap();
}

struct SimV2 {
    done: [u64; 2],
    wake: u64,
    times: [Vec<Instant>; 2],
}

struct SimGpuV2 {
    s: Mutex<SimV2>,
    cv: Condvar,
}

impl SimGpuV2 {
    fn new() -> Arc<SimGpuV2> {
        let now = Instant::now();
        Arc::new(SimGpuV2 {
            s: Mutex::new(SimV2 { done: [0; 2], wake: 0, times: [vec![now], vec![now]] }),
            cv: Condvar::new(),
        })
    }

    fn advance(&self, lane: usize, to: u64) {
        let mut s = self.s.lock();
        while s.done[lane] < to {
            s.done[lane] += 1;
            let at = Instant::now();
            s.times[lane].push(at);
        }
        drop(s);
        self.cv.notify_all();
    }
}

impl Gpu for Arc<SimGpuV2> {
    fn completed(&self) -> [u64; 2] {
        self.s.lock().done
    }

    fn wait_any(&self, need: [u64; 2], wake_target: u64, limit: Duration) -> Result<(), ()> {
        let deadline = Instant::now() + limit;
        let mut s = self.s.lock();
        loop {
            if (need[0] != 0 && s.done[0] >= need[0])
                || (need[1] != 0 && s.done[1] >= need[1])
                || s.wake >= wake_target
            {
                return Ok(());
            }
            if self.cv.wait_until(&mut s, deadline).timed_out() {
                return Ok(());
            }
        }
    }

    fn wake(&self, value: u64) {
        let mut s = self.s.lock();
        s.wake = value;
        drop(s);
        self.cv.notify_all();
    }
}

#[test]
fn engine_wake_v2_hitting_set_completes_all_dues_without_early_or_missed_tells() {
    let gpu = SimGpuV2::new();
    let told = Arc::new(Mutex::new(Vec::<(usize, u64)>::new()));
    let early = Arc::new(AtomicU64::new(0));
    let tell_batch: TellBatch = {
        let (gpu, told, early) = (Arc::clone(&gpu), Arc::clone(&told), Arc::clone(&early));
        Box::new(move |batch: Vec<Due>| {
            let (batch, _) = coalesce_fence_dues(batch);
            let done = gpu.s.lock().done;
            let mut t = told.lock();
            for d in batch {
                if done[0] < d.graphics || done[1] < d.compute {
                    early.fetch_add(1, Ordering::Relaxed);
                }
                t.push((d.fence, d.value));
            }
        })
    };
    let engine: &'static Engine<Arc<SimGpuV2>> = Box::leak(Box::new(Engine::with_options(
        Arc::clone(&gpu),
        true,
        true,
        true,
        Box::new(|_| {}),
        Some(tell_batch),
    )));
    std::thread::spawn(move || engine.run());

    engine.push(due(1, 1, 5, 5));
    engine.push(due(1, 2, 6, 6));
    engine.push(due(2, 1, 7, 7));
    std::thread::sleep(Duration::from_millis(10));
    gpu.advance(0, 10);
    std::thread::sleep(Duration::from_millis(20));
    assert!(told.lock().is_empty(), "must not tell while compute is still behind");
    gpu.advance(1, 7);

    let deadline = Instant::now() + Duration::from_secs(2);
    while told.lock().len() < 2 {
        assert!(Instant::now() < deadline, "missed wake: {:?}", *told.lock());
        std::thread::sleep(Duration::from_micros(200));
    }
    assert_eq!(early.load(Ordering::Relaxed), 0);
    let out = told.lock().clone();
    assert!(out.contains(&(1, 2)), "fence 1 must coalesce to value 2: {out:?}");
    assert!(out.contains(&(2, 1)), "fence 2 missing: {out:?}");
}

/// Tail-latency stress benchmark comparing legacy OOO vs `VICTORY_FENCE_WAKE_V2` on two-lane
/// workloads, printing p50/p99/max wake latency, scan count, and GPU wakes.
/// `cargo nextest run -p victory-gpu bench_wake_v2_tail_latency --run-ignored all --no-capture`.
#[test]
#[ignore = "latency bench"]
fn bench_wake_v2_tail_latency() {
    for (label, step_us, v2) in [
        ("compute 6x slower", [250u64, 1500], false),
        ("compute 6x slower", [250, 1500], true),
        ("balanced", [250, 400], false),
        ("balanced", [250, 400], true),
    ] {
        let gpu = SimGpuV2::new();
        let told = Arc::new(Mutex::new(Vec::<(usize, u64, Instant)>::new()));
        let early = Arc::new(AtomicU64::new(0));
        let engine: &'static Engine<Arc<SimGpuV2>> = if v2 {
            let (gpu2, told2, early2) = (Arc::clone(&gpu), Arc::clone(&told), Arc::clone(&early));
            let tb: TellBatch = Box::new(move |batch: Vec<Due>| {
                let done = gpu2.s.lock().done;
                let now = Instant::now();
                let mut t = told2.lock();
                for d in batch {
                    if done[0] < d.graphics || done[1] < d.compute {
                        early2.fetch_add(1, Ordering::Relaxed);
                    }
                    t.push((d.fence, d.value, now));
                }
            });
            Box::leak(Box::new(Engine::with_options(
                Arc::clone(&gpu),
                true,
                true,
                true,
                Box::new(|_| {}),
                Some(tb),
            )))
        } else {
            let (gpu2, told2, early2) = (Arc::clone(&gpu), Arc::clone(&told), Arc::clone(&early));
            Box::leak(Box::new(Engine::with_options(
                Arc::clone(&gpu),
                true,
                true,
                false,
                Box::new(move |d: Due| {
                    let done = gpu2.s.lock().done;
                    if done[0] < d.graphics || done[1] < d.compute {
                        early2.fetch_add(1, Ordering::Relaxed);
                    }
                    told2.lock().push((d.fence, d.value, Instant::now()));
                }),
                None,
            )))
        };
        std::thread::spawn(move || engine.run());

        let start = Instant::now();
        let total = Duration::from_millis(800);
        let steps = step_us.map(Duration::from_micros);
        let gpu_m = Arc::clone(&gpu);
        let mover = std::thread::spawn(move || {
            let mut next = [start + steps[0], start + steps[1]];
            let mut n = [0u64; 2];
            while next[0].min(next[1]) < start + total {
                let lane = usize::from(next[1] < next[0]);
                let at = next[lane];
                while Instant::now() < at {
                    std::hint::spin_loop();
                }
                n[lane] += 1;
                gpu_m.advance(lane, n[lane]);
                next[lane] += steps[lane];
            }
        });

        let mut pushed = Vec::new();
        let mut fence = 1usize;
        while start.elapsed() < total - Duration::from_millis(30) {
            let t = start.elapsed();
            let ahead = [
                (t.as_micros() as u64 / step_us[0]) + 2,
                (t.as_micros() as u64 / step_us[1]) + 2,
            ];
            engine.push(due(fence, 1, ahead[0], ahead[1]));
            pushed.push((fence, Instant::now(), ahead));
            fence += 1;
            std::thread::sleep(Duration::from_micros(200));
        }
        mover.join().unwrap();
        let top = pushed.iter().fold([0u64; 2], |m, p| [m[0].max(p.2[0]), m[1].max(p.2[1])]);
        gpu.advance(0, top[0]);
        gpu.advance(1, top[1]);
        let n = pushed.len();
        let deadline = Instant::now() + Duration::from_secs(5);
        while told.lock().len() < n {
            assert!(Instant::now() < deadline, "missed wake: {}/{}", told.lock().len(), n);
            std::thread::sleep(Duration::from_micros(200));
        }
        let s = gpu.s.lock();
        let mut lat: Vec<f64> = told
            .lock()
            .iter()
            .map(|&(f, _, at)| {
                let (_, pushed_at, [g, c]) = pushed[f - 1];
                let passed = s.times[0][g as usize].max(s.times[1][c as usize]);
                at.saturating_duration_since(passed.max(pushed_at)).as_secs_f64() * 1000.0
            })
            .collect();
        lat.sort_by(|a, b| a.total_cmp(b));
        let mean = lat.iter().sum::<f64>() / lat.len() as f64;
        let scans = engine.timing.scans.load(Ordering::Relaxed);
        let wakes_gpu = engine.timing.wakes_gpu.load(Ordering::Relaxed);
        println!(
            "wake_v2 bench [{label}] ({}): n={n} early={} mean={mean:.3}ms p50={:.3}ms p99={:.3}ms max={:.3}ms scans={scans} wakes_gpu={wakes_gpu}",
            if v2 { "v2" } else { "legacy" },
            early.load(Ordering::Relaxed),
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100],
            lat[lat.len() - 1],
        );
    }
}

/// Tail-latency benchmark for `WakeHub::wait_until_met` vs a `yield_now()` (`Sleep(0)`-style) loop.
/// `cargo nextest run -p victory-gpu bench_wake_hub_vs_yield --run-ignored all --no-capture`.
#[test]
#[ignore = "latency bench"]
fn bench_wake_hub_vs_yield() {
    let n = 500usize;
    let hub = Arc::new(WakeHub::new());
    let addr = 0x72_0010_0000u64;

    for use_hub in [false, true] {
        let val = Arc::new(AtomicU64::new(0));
        let published_at = Arc::new(Mutex::new(Instant::now()));
        let stop = Arc::new(AtomicBool::new(false));
        let (hub_p, val_p, pub_p, stop_p) = (
            Arc::clone(&hub),
            Arc::clone(&val),
            Arc::clone(&published_at),
            Arc::clone(&stop),
        );
        let producer = std::thread::spawn(move || {
            for i in 1..=n as u64 {
                std::thread::sleep(Duration::from_micros(300));
                *pub_p.lock() = Instant::now();
                val_p.store(i, Ordering::Release);
                hub_p.notify_addr(addr);
            }
            stop_p.store(true, Ordering::Release);
        });
        let mut lats = Vec::with_capacity(n);
        let mut yields = 0u64;
        for i in 1..=n as u64 {
            if use_hub {
                let out = hub.wait_until_met(addr, Duration::from_secs(2), || {
                    val.load(Ordering::Acquire) >= i
                });
                assert_eq!(out, WaitOutcome::Met);
            } else {
                while val.load(Ordering::Acquire) < i {
                    yields += 1;
                    std::thread::yield_now();
                }
            }
            lats.push(published_at.lock().elapsed().as_secs_f64() * 1000.0);
        }
        producer.join().unwrap();
        assert!(stop.load(Ordering::Acquire));
        lats.sort_by(|a, b| a.total_cmp(b));
        let mean = lats.iter().sum::<f64>() / lats.len() as f64;
        println!(
            "wait bench ({}): n={n} missed=0 yields={yields} mean={mean:.3}ms p50={:.3}ms p99={:.3}ms max={:.3}ms",
            if use_hub { "WakeHub" } else { "yield_now" },
            lats[n / 2],
            lats[n * 99 / 100],
            lats[n - 1],
        );
    }
}
