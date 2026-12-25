//! Work-stealing worker pool, wake policy, and counters for [`super::defer`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*, fence};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::queue::{DrainReason, Queue};
use super::super::This;

/// How long an idle worker spins checking the global queued count before parking.
const SPIN: Duration = Duration::from_micros(40);

pub(super) static DEFERRED: crate::sharded::Sharded = crate::sharded::Sharded::new();
pub(super) static WORKER_RUN: AtomicU64 = AtomicU64::new(0);
pub(super) static CALLER_RUN: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAINS_WAITED: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAIN_US: AtomicU64 = AtomicU64::new(0);
pub(super) static CLOSE_DEFERRED: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMIT_WAITS: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMIT_PARALLEL_LISTS: AtomicU64 = AtomicU64::new(0);
pub(super) static STEALS: AtomicU64 = AtomicU64::new(0);

static DRAIN_BY: [AtomicU64; DrainReason::COUNT] = [const { AtomicU64::new(0) }; DrainReason::COUNT];
static DRAIN_US_BY: [AtomicU64; DrainReason::COUNT] = [const { AtomicU64::new(0) }; DrainReason::COUNT];
static CALLER_RUN_BY: [AtomicU64; DrainReason::COUNT] = [const { AtomicU64::new(0) }; DrainReason::COUNT];

pub(super) fn record_reason(reason: DrainReason, ran: usize, us: u64) {
    let i = reason as usize;
    DRAIN_BY[i].fetch_add(1, Relaxed);
    DRAIN_US_BY[i].fetch_add(us, Relaxed);
    if ran > 0 {
        CALLER_RUN_BY[i].fetch_add(ran as u64, Relaxed);
    }
}

struct WorkerSlot {
    deque: Mutex<VecDeque<Arc<Queue>>>,
    thread: OnceLock<std::thread::Thread>,
    parked: AtomicBool,
}

pub(super) struct Pool {
    workers: Box<[WorkerSlot]>,
    queued_lists: AtomicUsize,
    sleepers: AtomicUsize,
    wake_hint: AtomicUsize,
}

impl Pool {
    #[inline]
    fn home_of(&self, list: This) -> usize {
        ((list as usize).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % self.workers.len()
    }

    pub(super) fn enqueue(&self, q: Arc<Queue>) {
        let home = self.home_of(q.list());
        self.workers[home].deque.lock().push_back(q);
        self.queued_lists.fetch_add(1, SeqCst);
        if self.sleepers.load(SeqCst) > 0 {
            self.wake_home_or_any(home);
        }
    }

    fn wake_home_or_any(&self, home: usize) {
        let n = self.workers.len();
        if self.try_unpark(home) {
            return;
        }
        let from = self.wake_hint.fetch_add(1, Relaxed);
        for k in 0..n {
            if self.try_unpark((from + k) % n) {
                return;
            }
        }
    }

    #[inline]
    fn try_unpark(&self, idx: usize) -> bool {
        let w = &self.workers[idx];
        if w.parked.swap(false, SeqCst) {
            self.sleepers.fetch_sub(1, SeqCst);
            if let Some(t) = w.thread.get() {
                t.unpark();
            }
            true
        } else {
            false
        }
    }

    fn pop_or_steal(&self, me: usize) -> Option<Arc<Queue>> {
        if let Some(q) = self.workers[me].deque.lock().pop_front() {
            self.queued_lists.fetch_sub(1, Relaxed);
            return Some(q);
        }
        let n = self.workers.len();
        for k in 1..n {
            let idx = (me + k) % n;
            if let Some(mut g) = self.workers[idx].deque.try_lock()
                && let Some(q) = g.pop_back()
            {
                self.queued_lists.fetch_sub(1, Relaxed);
                STEALS.fetch_add(1, Relaxed);
                return Some(q);
            }
        }
        None
    }

    fn work(&'static self, me: usize) {
        set_affinity();
        let slot = &self.workers[me];
        loop {
            if let Some(q) = self.pop_or_steal(me) {
                loop {
                    if q.is_dead() {
                        q.clear_scheduled();
                        break;
                    }
                    let (ran, acquired) = q.run_pending(false);
                    if ran > 0 {
                        WORKER_RUN.fetch_add(ran as u64, Relaxed);
                    }
                    if !acquired {
                        q.clear_scheduled();
                        fence(SeqCst);
                        if q.has_pending() && !q.is_running() && !q.is_dead() && q.try_mark_scheduled() {
                            continue;
                        }
                        break;
                    }
                    if q.has_pending() {
                        if self.queued_lists.load(Relaxed) > 0 {
                            // Yield to other queued lists and re-enqueue so siblings can steal.
                            self.workers[me].deque.lock().push_back(Arc::clone(&q));
                            self.queued_lists.fetch_add(1, SeqCst);
                            if self.sleepers.load(SeqCst) > 0 {
                                self.wake_home_or_any(me);
                            }
                            break;
                        }
                        continue;
                    }
                    q.clear_scheduled();
                    fence(SeqCst);
                    if q.has_pending() && !q.is_dead() && q.try_mark_scheduled() {
                        continue;
                    }
                    break;
                }
                continue;
            }
            let waiting = Instant::now();
            while self.queued_lists.load(Relaxed) == 0 && waiting.elapsed() < SPIN {
                std::hint::spin_loop();
            }
            if self.queued_lists.load(Relaxed) != 0 {
                continue;
            }
            self.sleepers.fetch_add(1, SeqCst);
            slot.parked.store(true, SeqCst);
            if self.queued_lists.load(SeqCst) == 0 {
                std::thread::park();
            }
            if slot.parked.swap(false, SeqCst) {
                self.sleepers.fetch_sub(1, SeqCst);
            }
        }
    }
}

pub(super) fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        crate::counters::register_provider(fields);
        let n = workers().max(1);
        let p: &'static Pool = Box::leak(Box::new(Pool {
            workers: (0..n)
                .map(|_| WorkerSlot {
                    deque: Mutex::new(VecDeque::new()),
                    thread: OnceLock::new(),
                    parked: AtomicBool::new(false),
                })
                .collect(),
            queued_lists: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            wake_hint: AtomicUsize::new(0),
        }));
        for i in 0..n {
            let h = std::thread::Builder::new()
                .name(format!("rec-defer-{i}"))
                .spawn(move || p.work(i))
                .expect("spawn rec-defer");
            let _ = p.workers[i].thread.set(h.thread().clone());
        }
        p
    })
}

/// CPU affinity for workers: `VICTORY_DEFER_CPUS=e|p|all` (default `all`: unpinned from the title's
/// P-core mask so workers can use all cores).
fn set_affinity() {
    #[cfg(target_os = "linux")]
    {
        let topo = victory_core::topology::host();
        let mode = std::env::var("VICTORY_DEFER_CPUS").unwrap_or_default();
        let cpus: Vec<usize> = match mode.trim() {
            "e" | "E" if !topo.e_cores.is_empty() => topo.e_cores.clone(),
            "p" | "P" if !topo.p_cores.is_empty() => topo.p_cores.clone(),
            _ => topo.p_cores.iter().chain(&topo.e_cores).copied().collect(),
        };
        if cpus.is_empty() {
            return;
        }
        // SAFETY: a zeroed `cpu_set_t` is empty.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for cpu in cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                // SAFETY: index is inside the set.
                unsafe { libc::CPU_SET(cpu, &mut set) };
            }
        }
        // SAFETY: `pid = 0` is the calling thread.
        unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) };
    }
}

/// Workers: `VICTORY_DEFER_WORKERS`, else 6 on >= 24 CPUs, 4 on 16..=23, 2 on 8..=15, 0 below 8.
pub(super) fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("VICTORY_DEFER_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            return n.min(16);
        }
        let topo = victory_core::topology::host();
        let mut cpus = topo.p_cores.len() + topo.e_cores.len();
        if cpus == 0 {
            cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        }
        match cpus {
            24.. => 6,
            16.. => 4,
            8.. => 2,
            _ => 0,
        }
    })
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("defer.deferred".into(), DEFERRED.get()));
    for (name, v) in [
        ("worker_run", &WORKER_RUN),
        ("caller_run", &CALLER_RUN),
        ("drains", &DRAINS_WAITED),
        ("drain_us", &DRAIN_US),
        ("close_deferred", &CLOSE_DEFERRED),
        ("submit_waits", &SUBMIT_WAITS),
        ("submit_parallel_lists", &SUBMIT_PARALLEL_LISTS),
        ("steals", &STEALS),
    ] {
        out.push((format!("defer.{name}"), v.load(Relaxed)));
    }
    for (i, name) in DrainReason::NAMES.iter().enumerate() {
        out.push((format!("defer.drain_by.{name}"), DRAIN_BY[i].load(Relaxed)));
        out.push((format!("defer.drain_us_by.{name}"), DRAIN_US_BY[i].load(Relaxed)));
        out.push((format!("defer.caller_run_by.{name}"), CALLER_RUN_BY[i].load(Relaxed)));
    }
}
