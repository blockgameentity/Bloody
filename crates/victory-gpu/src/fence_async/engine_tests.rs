//! The fence-async worker on simulated timelines: order rules, no early tell, wake protocol, and
//! (`--run-ignored`) a latency bench of the FIFO against telling each due at its own point.

use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::engine::{Due, Engine, Gpu};
use crate::queue::Written;

struct Sim {
    done: [u64; 2],
    wake: u64,
    lost: bool,
    /// When each lane reached each value (index = value), for the bench.
    times: [Vec<Instant>; 2],
}

/// Two simulated timelines and a wake counter behind one lock and condvar.
struct SimGpu {
    s: Mutex<Sim>,
    cv: Condvar,
}

impl SimGpu {
    fn new() -> Arc<SimGpu> {
        let now = Instant::now();
        Arc::new(SimGpu { s: Mutex::new(Sim { done: [0; 2], wake: 0, lost: false, times: [vec![now], vec![now]] }), cv: Condvar::new() })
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

    fn lose(&self) {
        self.s.lock().lost = true;
        self.cv.notify_all();
    }
}

impl Gpu for Arc<SimGpu> {
    fn completed(&self) -> [u64; 2] {
        let s = self.s.lock();
        if s.lost { [u64::MAX; 2] } else { s.done }
    }

    fn wait_any(&self, need: [u64; 2], wake_target: u64, limit: Duration) -> Result<(), ()> {
        let deadline = Instant::now() + limit;
        let mut s = self.s.lock();
        loop {
            if s.lost {
                return Err(());
            }
            if (need[0] != 0 && s.done[0] >= need[0]) || (need[1] != 0 && s.done[1] >= need[1]) || s.wake >= wake_target {
                return Ok(());
            }
            if self.cv.wait_until(&mut s, deadline).timed_out() {
                return Ok(());
            }
        }
    }

    fn wake(&self, value: u64) {
        let mut s = self.s.lock();
        assert!(value > s.wake, "the wake counter must only go up: {value} after {}", s.wake);
        s.wake = value;
        drop(s);
        self.cv.notify_all();
    }
}

type Told = Arc<Mutex<Vec<(usize, u64, Instant)>>>;

/// A running engine on a simulated GPU; `told` lists `(fence, value, when)` in the order told.
struct Rig {
    engine: &'static Engine<Arc<SimGpu>>,
    gpu: Arc<SimGpu>,
    told: Told,
    /// Dues told before the GPU reached their point.
    early: Arc<Mutex<Vec<(usize, u64)>>>,
}

fn rig(ooo: bool) -> Rig {
    let gpu = SimGpu::new();
    let told: Told = Arc::default();
    let early: Arc<Mutex<Vec<(usize, u64)>>> = Arc::default();
    let tell = {
        let (told, early, gpu) = (Arc::clone(&told), Arc::clone(&early), Arc::clone(&gpu));
        Box::new(move |due: Due| {
            // At the moment of telling: the GPU must be past the due's points.
            let done = { let s = gpu.s.lock(); if s.lost { [u64::MAX; 2] } else { s.done } };
            if done[0] < due.graphics || done[1] < due.compute {
                early.lock().push((due.fence, due.value));
            }
            for &(at, what, bytes) in &due.writes {
                what.write(at as *mut u8, bytes);
            }
            told.lock().push((due.fence, due.value, Instant::now()));
        })
    };
    let engine: &'static Engine<Arc<SimGpu>> = Box::leak(Box::new(Engine::new(Arc::clone(&gpu), ooo, tell)));
    std::thread::spawn(move || engine.run());
    Rig { engine, gpu, told, early }
}

fn due(fence: usize, value: u64, graphics: u64, compute: u64) -> Due {
    Due { fence, value, graphics, compute, writes: Vec::new(), pushed_ns: 0 }
}

fn write_due(at: u64, v: u64, graphics: u64, compute: u64) -> Due {
    Due { fence: 0, value: 0, graphics, compute, writes: vec![(at, Written::Value(v), 4)], pushed_ns: 0 }
}

impl Rig {
    fn wait_told(&self, n: usize) {
        let until = Instant::now() + Duration::from_secs(5);
        while self.told.lock().len() < n {
            assert!(Instant::now() < until, "only {} of {n} told", self.told.lock().len());
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    fn order(&self) -> Vec<(usize, u64)> {
        self.told.lock().iter().map(|&(f, v, _)| (f, v)).collect()
    }

    fn settle(&self) {
        std::thread::sleep(Duration::from_millis(60));
    }
}

#[test]
fn a_due_whose_point_passed_is_told_ahead_of_an_unfinished_earlier_one() {
    let r = rig(true);
    r.engine.push(due(1, 1, 5, 0));
    r.engine.push(due(2, 1, 0, 3));
    r.settle();
    assert!(r.order().is_empty());
    r.gpu.advance(1, 3);
    r.wait_told(1);
    r.settle();
    assert_eq!(r.order(), vec![(2, 1)], "the compute due is told while the graphics one still waits");
    r.gpu.advance(0, 5);
    r.wait_told(2);
    assert_eq!(r.order(), vec![(2, 1), (1, 1)]);
    assert!(r.early.lock().is_empty());
    assert_eq!(r.engine.timing.ooo_n.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn the_fifo_switch_keeps_the_old_order() {
    let r = rig(false);
    r.engine.push(due(1, 1, 5, 0));
    r.engine.push(due(2, 1, 0, 3));
    r.gpu.advance(1, 3);
    r.settle();
    assert!(r.order().is_empty(), "behind the unfinished graphics due");
    r.gpu.advance(0, 5);
    r.wait_told(2);
    assert_eq!(r.order(), vec![(1, 1), (2, 1)]);
}

#[test]
fn dues_of_one_fence_are_told_in_push_order_whichever_point_passes_first() {
    let r = rig(true);
    r.engine.push(due(7, 1, 5, 0));
    r.engine.push(due(7, 2, 0, 3));
    r.engine.push(due(8, 1, 0, 3));
    r.gpu.advance(1, 3);
    r.wait_told(1);
    r.settle();
    assert_eq!(r.order(), vec![(8, 1)], "value 2 of fence 7 waits for value 1");
    r.gpu.advance(0, 5);
    r.wait_told(3);
    assert_eq!(r.order(), vec![(8, 1), (7, 1), (7, 2)]);
    assert!(r.early.lock().is_empty());
}

#[test]
fn label_writes_to_the_same_bytes_keep_their_order_and_other_labels_do_not_wait() {
    let r = rig(true);
    let words: [std::sync::atomic::AtomicU32; 3] = Default::default();
    let base = words.as_ptr() as u64;
    let read = || words.each_ref().map(|w| w.load(std::sync::atomic::Ordering::SeqCst));
    r.engine.push(write_due(base, 1, 5, 0));
    r.engine.push(write_due(base, 2, 0, 3)); // same word: behind the first
    r.engine.push(write_due(base + 8, 9, 0, 3)); // another word: free
    r.gpu.advance(1, 3);
    r.settle();
    r.wait_told(1);
    assert_eq!(read(), [0, 0, 9], "only the independent label landed");
    r.gpu.advance(0, 5);
    r.wait_told(3);
    assert_eq!(read(), [2, 0, 9], "the older write landed first, the newer one last");
    assert!(r.early.lock().is_empty());
}

#[test]
fn at_once_is_refused_only_behind_an_earlier_due_it_must_follow() {
    let r = rig(true);
    r.engine.push(due(1, 1, 9, 0));
    assert!(!r.engine.at_once_ok(1, &[]), "same fence");
    assert!(r.engine.at_once_ok(2, &[]), "another fence");
    let w = [(0x1000u64, Written::Value(1), 4usize)];
    assert!(r.engine.at_once_ok(0, &w));
    r.engine.push(write_due(0x1000, 1, 9, 0));
    assert!(!r.engine.at_once_ok(0, &w));
    assert!(!r.engine.at_once_ok(0, &[(0x1002, Written::Value(1), 4)]), "overlapping bytes");
    assert!(r.engine.at_once_ok(0, &[(0x1004, Written::Value(1), 4)]), "the next word");
    let fifo = rig(false);
    fifo.engine.push(due(1, 1, 9, 0));
    assert!(!fifo.engine.at_once_ok(2, &[]), "FIFO: nothing past a waiting due");
}

#[test]
fn a_push_wakes_a_worker_that_is_waiting_on_the_gpu() {
    let r = rig(true);
    r.engine.push(due(1, 1, 100, 0)); // the worker now waits for graphics 100
    r.settle();
    let began = Instant::now();
    r.engine.push(due(2, 1, 0, 0)); // already complete
    r.wait_told(1);
    assert!(began.elapsed() < Duration::from_millis(500), "told {:?} after the push", began.elapsed());
    assert_eq!(r.order(), vec![(2, 1)]);
    assert!(r.engine.timing.wakes_push.load(std::sync::atomic::Ordering::Relaxed) >= 1);
}

#[test]
fn a_lost_device_tells_everything_that_waits() {
    let r = rig(true);
    r.engine.push(due(1, 1, 50, 0));
    r.engine.push(due(2, 1, 0, 50));
    r.settle();
    r.gpu.lose();
    r.wait_told(2);
    assert_eq!(r.engine.outstanding(), 0);
}

/// Two threads push dues with points drawn from what two lanes have issued while a third advances
/// the lanes at random: nothing is told before its point, a fence's values come out in push order,
/// everything is told.
#[test]
fn nothing_is_told_early_and_a_fence_stays_in_order_under_a_random_load() {
    for ooo in [true, false] {
        let r = rig(ooo);
        let n_per = 600u64;
        let issued = Arc::new([std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]);
        let pushers: Vec<_> = (0..2usize)
            .map(|t| {
                let (engine, issued) = (r.engine, Arc::clone(&issued));
                std::thread::spawn(move || {
                    let mut x = 0x9e3779b97f4a7c15u64 ^ (t as u64 + 1);
                    for v in 1..=n_per {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let lane = (x & 1) as usize;
                        let inc_g = u64::from(lane == 0 && x >> 8 & 3 != 0);
                        let inc_c = u64::from(lane == 1 && x >> 8 & 3 != 0);
                        let g = issued[0].fetch_add(inc_g, std::sync::atomic::Ordering::SeqCst) + inc_g;
                        let c = issued[1].fetch_add(inc_c, std::sync::atomic::Ordering::SeqCst) + inc_c;
                        let (pg, pc) = match x >> 12 & 3 { 0 => (g, 0), 1 => (0, c), _ => (g, c) };
                        // Fence `t + 1`, values 1..: pushed in value order by this thread.
                        engine.push(due(t + 1, v, pg, pc));
                    }
                })
            })
            .collect();
        let gpu = Arc::clone(&r.gpu);
        let issued2 = Arc::clone(&issued);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = Arc::clone(&stop);
        let mover = std::thread::spawn(move || {
            while !stop2.load(std::sync::atomic::Ordering::SeqCst) {
                let i = [issued2[0].load(std::sync::atomic::Ordering::SeqCst), issued2[1].load(std::sync::atomic::Ordering::SeqCst)];
                let done = gpu.s.lock().done;
                for lane in 0..2 {
                    // Leave the GPU some distance behind, so dues really wait.
                    if done[lane] < i[lane] {
                        gpu.advance(lane, done[lane] + 1 + (i[lane] - done[lane]) / 4);
                    }
                }
                std::thread::sleep(Duration::from_micros(300));
            }
        });
        for p in pushers {
            p.join().unwrap();
        }
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        mover.join().unwrap();
        let final_g = issued[0].load(std::sync::atomic::Ordering::SeqCst);
        let final_c = issued[1].load(std::sync::atomic::Ordering::SeqCst);
        r.gpu.advance(0, final_g);
        r.gpu.advance(1, final_c);
        r.wait_told(2 * n_per as usize);
        assert!(r.early.lock().is_empty(), "ooo={ooo}: told before the GPU reached the point: {:?}", r.early.lock());
        for fence in [1usize, 2] {
            let seen: Vec<u64> = r.order().into_iter().filter(|&(f, _)| f == fence).map(|(_, v)| v).collect();
            assert_eq!(seen, (1..=n_per).collect::<Vec<_>>(), "ooo={ooo}: fence {fence} out of order");
        }
    }
}

/// What the FIFO costs: two lanes that finish at their own pace (graphics every 400 us, compute every
/// 650 us), dues that name one lane or both, pushed as submissions are issued 2 steps ahead. The
/// delay is told-at minus the instant the due's last point passed (or its push, if later).
/// `cargo nextest run -p victory-gpu bench_tell_latency --run-ignored all --no-capture`.
#[test]
#[ignore = "latency bench"]
fn bench_tell_latency() {
    for (name, step_us, ooo) in [("balanced", [400u64, 650], false), ("balanced", [400, 650], true), ("compute 6x slower", [500, 3000], false), ("compute 6x slower", [500, 3000], true)] {
        let r = rig(ooo);
        let gpu = Arc::clone(&r.gpu);
        let steps = step_us.map(Duration::from_micros);
        let start = Instant::now();
        let total = Duration::from_millis(1500);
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
                gpu.advance(lane, n[lane]);
                next[lane] += steps[lane];
            }
        });
        let mut pushed: Vec<(usize, Instant, [u64; 2])> = Vec::new();
        let mut x = 0x2545f4914f6cdd1du64;
        let mut fence = 1usize;
        while start.elapsed() < total - Duration::from_millis(50) {
            let t = start.elapsed();
            let ahead = [(t.as_micros() as u64 / step_us[0]) + 2, (t.as_micros() as u64 / step_us[1]) + 2];
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let (g, c) = match x & 3 { 0 => (ahead[0], 0), 1 => (0, ahead[1]), _ => (ahead[0], ahead[1]) };
            r.engine.push(due(fence, 1, g, c));
            pushed.push((fence, Instant::now(), [g, c]));
            fence += 1;
            std::thread::sleep(Duration::from_micros(250));
        }
        mover.join().unwrap();
        let top = pushed.iter().fold([0u64; 2], |m, p| [m[0].max(p.2[0]), m[1].max(p.2[1])]);
        r.gpu.advance(0, top[0]);
        r.gpu.advance(1, top[1]);
        let n = pushed.len();
        r.wait_told(n);
        let s = r.gpu.s.lock();
        let told = r.told.lock();
        let mut delays: Vec<f64> = told
            .iter()
            .map(|&(f, _, at)| {
                let (_, pushed_at, [g, c]) = pushed[f - 1];
                let passed = [(g, 0usize), (c, 1usize)].into_iter().filter(|&(v, _)| v != 0).map(|(v, l)| s.times[l][v as usize]).max().unwrap_or(pushed_at);
                at.saturating_duration_since(passed.max(pushed_at)).as_secs_f64() * 1000.0
            })
            .collect();
        delays.sort_by(|a, b| a.total_cmp(b));
        let mean = delays.iter().sum::<f64>() / delays.len() as f64;
        println!(
            "tell latency [{name}] ({}): {n} dues, mean {mean:.3} ms, p50 {:.3}, p99 {:.3}, max {:.3} ms",
            if ooo { "own point" } else { "FIFO" },
            delays[delays.len() / 2],
            delays[delays.len() * 99 / 100],
            delays[delays.len() - 1]
        );
    }
}

#[test]
fn should_wake_push_skips_only_when_waiting_need_blocks_the_new_due() {
    use super::engine::should_wake_push;
    // FIFO never needs a push wake while waiting on an older head.
    assert!(!should_wake_push(false, [10, 0], &due(1, 1, 1, 0)));
    assert!(!should_wake_push(false, [10, 5], &due(1, 1, 0, 0)));
    // OOO: already complete or strictly earlier on every waited-on lane wakes.
    assert!(should_wake_push(true, [10, 0], &due(1, 1, 0, 0)));
    assert!(should_wake_push(true, [10, 0], &due(1, 1, 9, 0)));
    assert!(should_wake_push(true, [10, 0], &due(1, 1, 0, 5)));
    assert!(should_wake_push(true, [10, 5], &due(1, 1, 9, 4)));
    // OOO: blocked by any waited-on lane skips the wake.
    assert!(!should_wake_push(true, [10, 0], &due(1, 1, 10, 0)));
    assert!(!should_wake_push(true, [10, 0], &due(1, 1, 12, 50)));
    assert!(!should_wake_push(true, [10, 5], &due(1, 1, 1, 5)));
    assert!(!should_wake_push(true, [10, 5], &due(1, 1, 10, 2)));
}

#[test]
fn smart_wake_skips_redundant_push_wakes_and_still_wakes_earlier_dues() {
    let gpu = SimGpu::new();
    let told: Told = Arc::default();
    let early: Arc<Mutex<Vec<(usize, u64)>>> = Arc::default();
    let tell = {
        let (told, early, gpu) = (Arc::clone(&told), Arc::clone(&early), Arc::clone(&gpu));
        Box::new(move |d: Due| {
            let done = gpu.s.lock().done;
            if done[0] < d.graphics || done[1] < d.compute {
                early.lock().push((d.fence, d.value));
            }
            told.lock().push((d.fence, d.value, Instant::now()));
        })
    };
    let engine: &'static Engine<Arc<SimGpu>> = Box::leak(Box::new(Engine::with_smart_wake(Arc::clone(&gpu), true, true, tell)));
    std::thread::spawn(move || engine.run());
    let wait_waiting = || {
        let until = Instant::now() + Duration::from_secs(2);
        while !engine.is_waiting() && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
        assert!(engine.is_waiting(), "worker never entered wait_any");
    };
    // Park the worker waiting for graphics=10.
    engine.push(due(1, 1, 10, 0));
    wait_waiting();
    // Pushes at >=10 must skip waking the worker.
    engine.push(due(2, 1, 10, 0));
    engine.push(due(3, 1, 15, 3));
    std::thread::sleep(Duration::from_millis(10));
    assert!(engine.timing.wakes_skipped.load(std::sync::atomic::Ordering::Relaxed) >= 2);
    assert_eq!(engine.timing.wakes_push.load(std::sync::atomic::Ordering::Relaxed), 0);
    // An earlier due (graphics=4) wakes immediately and is told once graphics hits 4.
    engine.push(due(4, 1, 4, 0));
    std::thread::sleep(Duration::from_millis(10));
    assert!(engine.timing.wakes_push.load(std::sync::atomic::Ordering::Relaxed) >= 1);
    gpu.advance(0, 4);
    let until = Instant::now() + Duration::from_secs(2);
    while told.lock().len() < 1 {
        assert!(Instant::now() < until, "earlier due was not told promptly");
        std::thread::sleep(Duration::from_micros(200));
    }
    assert_eq!(told.lock()[0].0, 4);
    gpu.advance(0, 15);
    gpu.advance(1, 3);
    while told.lock().len() < 4 {
        assert!(Instant::now() < until, "remaining dues were not told");
        std::thread::sleep(Duration::from_micros(200));
    }
    assert!(early.lock().is_empty());
}
