//! Shared kernel of the Rust rivals: the mixing step, the checksum fold, the clocks and the
//! nearest-rank percentile, identical to the Blood, Go and C copies, plus the fork-join pool the
//! `std` flavor uses where the `rt` flavor uses Rayon or Tokio tasks.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

/// splitmix64 finalizer: every workload's unit of CPU work and of checksum folding.
#[inline]
pub fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e3779b97f4a7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// `steps` sequentially dependent mixing steps: no closed form, no vector form.
#[inline]
pub fn spin(seed: u64, steps: u64) -> u64 {
    let mut x = seed;
    for i in 0..steps {
        x = mix(x ^ i);
    }
    x
}

#[inline]
pub fn fold(acc: u64, v: u64) -> u64 {
    mix(acc ^ v)
}

pub fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// `struct timespec` on the 64-bit Linux and macOS targets this suite builds for.
#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

/// `CLOCK_PROCESS_CPUTIME_ID`: 2 on Linux, 12 on Darwin.
const CPU_CLOCK: i32 = if cfg!(target_os = "linux") { 2 } else { 12 };

/// CPU time every thread of this process has used so far, user and system.
pub fn cpu_ns() -> u64 {
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: `ts` is a live, correctly laid out `struct timespec` for the call to fill.
    let rc = unsafe { clock_gettime(CPU_CLOCK, &mut ts) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_PROCESS_CPUTIME_ID)");
    ts.sec as u64 * 1_000_000_000 + ts.nsec as u64
}

/// Where a measured region began, in monotonic and process CPU time.
pub struct Region {
    pub wall: u64,
    pub cpu: u64,
    setup: u64,
}

/// How long a region took. `setup` is the part spent building the scheduler, 0 without one.
pub struct Took {
    pub wall: u64,
    pub cpu: u64,
    pub setup: u64,
}

impl Region {
    pub fn begin() -> Region {
        let cpu = cpu_ns();
        Region {
            wall: now_ns(),
            cpu,
            setup: 0,
        }
    }

    /// The pool or runtime now exists: the time since `begin` is its setup.
    pub fn built(&mut self) {
        self.setup = now_ns() - self.wall;
    }

    pub fn end(&self) -> Took {
        let wall = now_ns() - self.wall;
        Took {
            wall,
            cpu: cpu_ns() - self.cpu,
            setup: self.setup,
        }
    }
}

impl Took {
    pub fn fields(&self) -> String {
        format!(
            "setup_ns={} elapsed_ns={} cpu_ns={}",
            self.setup, self.wall, self.cpu
        )
    }
}

#[cfg(feature = "rt")]
pub fn tokio_runtime(threads: usize) -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .enable_time()
        .build()
        .unwrap()
}

/// Nearest-rank percentile of an ascending slice.
pub fn pct(sorted: &[u64], p: u64) -> u64 {
    sorted[((sorted.len() as u64 * p + 99) / 100 - 1) as usize]
}

/// A commutative digest of values that arrive in scheduler order.
#[derive(Clone, Copy, Default)]
pub struct Tally {
    pub sum: u64,
    pub xor: u64,
    pub count: u64,
}

impl Tally {
    pub fn add(&mut self, v: u64) {
        self.sum = self.sum.wrapping_add(v);
        self.xor ^= mix(v);
        self.count += 1;
    }

    pub fn merge(&mut self, o: Tally) {
        self.sum = self.sum.wrapping_add(o.sum);
        self.xor ^= o.xor;
        self.count += o.count;
    }

    pub fn checksum(&self) -> u64 {
        mix(self.sum ^ mix(self.xor ^ self.count))
    }
}

#[derive(Clone, Copy, Default)]
pub struct Msg {
    pub a: u64,
    pub b: u64,
}

/// Where a pool job leaves its result.
#[derive(Default)]
pub struct Slot {
    done: AtomicBool,
    value: AtomicU64,
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    stopping: bool,
}

/// The `std` flavor's fork-join pool: one locked LIFO queue, `threads - 1` workers, and a
/// `join` that runs queued jobs on the waiting thread instead of blocking it.
pub struct Pool {
    queue: Mutex<Queue>,
    wake: Condvar,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Pool {
    pub fn start(threads: usize) -> Arc<Pool> {
        let pool = Arc::new(Pool {
            queue: Mutex::default(),
            wake: Condvar::new(),
            workers: Mutex::default(),
        });
        let workers = (1..threads).map(|_| {
            let pool = pool.clone();
            std::thread::Builder::new()
                .stack_size(8 << 20)
                .spawn(move || pool.work())
                .unwrap()
        });
        *pool.workers.lock().unwrap() = workers.collect();
        pool
    }

    fn work(&self) {
        let mut queue = self.queue.lock().unwrap();
        loop {
            if let Some(job) = queue.jobs.pop_back() {
                drop(queue);
                job();
                queue = self.queue.lock().unwrap();
            } else if queue.stopping {
                return;
            } else {
                queue = self.wake.wait(queue).unwrap();
            }
        }
    }

    pub fn fork(&self, f: impl FnOnce() -> u64 + Send + 'static) -> Arc<Slot> {
        let slot = Arc::new(Slot::default());
        let out = slot.clone();
        let job: Job = Box::new(move || {
            out.value.store(f(), Ordering::Relaxed);
            out.done.store(true, Ordering::Release);
        });
        self.queue.lock().unwrap().jobs.push_back(job);
        self.wake.notify_one();
        slot
    }

    pub fn join(&self, slot: &Slot) -> u64 {
        while !slot.done.load(Ordering::Acquire) {
            let job = self.queue.lock().unwrap().jobs.pop_back();
            match job {
                Some(job) => job(),
                None => std::thread::yield_now(),
            }
        }
        slot.value.load(Ordering::Relaxed)
    }

    /// Stops and joins the workers. The flag changes under the queue lock, so no worker can
    /// read it clear and then sleep through the wake.
    pub fn stop(&self) {
        self.queue.lock().unwrap().stopping = true;
        self.wake.notify_all();
        for worker in self.workers.lock().unwrap().drain(..) {
            worker.join().unwrap();
        }
    }
}
