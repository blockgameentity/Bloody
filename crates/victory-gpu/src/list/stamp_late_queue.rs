//! One ring of tables a recording thread, one helper a ring (`stamp_late`).
//!
//! `tail` is the owner's, `done` belongs to whoever holds `claim`: the helper, or a thread that waits and rather runs the
//! tables itself. A table counts as done when its stamp is finished, so one number answers a wait.
//!
//! The helper spins [`SPIN`] on an empty ring, then parks. A push wakes it only once [`WAKE`] tables wait (a futex call is
//! 2..5 us, as much as a stamp), the list's `Close` with any; what is left somebody who waits stamps.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_core::ab::live;

use super::Why;

#[path = "stamp_late_hitch.rs"]
pub(in crate::list) mod hitch;
#[path = "stamp_late_order.rs"]
pub(in crate::list) mod order;

use crate::padded::Padded;

/// Threads that get a ring; the title records on five.
pub(in crate::list) const MOST: usize = 16;
/// Tables a ring holds: a helper further behind than this costs the submission more than it saves here.
pub(in crate::list) const CAP: u64 = 512;
/// Jobs a ring remembers, the finished ones for `order::join`.
const LOG: u64 = 2048;
/// Bench, 4 / 8 / 16: joins 0.9 / 1.6 / 2.4 ms a frame, a set 0.55 / 0.35 / 0.2 us, process CPU least at 16.
const WAKE: u64 = 8;
/// Longer is waste: at the live rate a thread sets a table every ~35 us, so 30 us kept five helpers spinning all frame.
const SPIN: Duration = Duration::from_micros(2);
/// A waiting thread spins this long on a table somebody else is at, then gives its CPU away between looks.
const WAIT_SPIN: Duration = Duration::from_micros(50);
/// No generation (`Option<u64>` in one word; generations have 29 bits).
const NO_GEN: u64 = u64::MAX;

struct Job {
    table: AtomicU64,
    noted: AtomicU64,
    /// `order::now` at the set.
    time: AtomicU64,
    /// The A/B switches the thread had latched at the set.
    view: live::Packed,
    /// [`STAMPED`], or why the next join has to see to it.
    left: AtomicU8,
}

const STAMPED: u8 = 0;
/// The title had filled it again.
const REFILLED: u8 = 1;
const PANICKED: u8 = 2;

pub(super) struct Ring {
    /// Tables queued so far. Written by the owner.
    tail: Padded<AtomicU64>,
    /// Tables stamped so far. Written under `claim`.
    done: Padded<AtomicU64>,
    parked: Padded<AtomicBool>,
    claim: Padded<Mutex<()>>,
    /// A live thread pushes here.
    owned: AtomicBool,
    helper: OnceLock<std::thread::Thread>,
    wakes: AtomicU64,
    // Written under `claim`.
    conflicts: AtomicU64,
    panicked: AtomicU64,
    behind_most: AtomicU64,
    helper_ns: AtomicU64,
    /// The helper's CPU time in all, as it last parked.
    helper_cpu_ns: AtomicU64,
    jobs: Box<[Job]>,
}

static RINGS: [OnceLock<&'static Ring>; MOST] = [const { OnceLock::new() }; MOST];
/// Rings made (each `RINGS` slot below it is set or about to be).
static MADE: AtomicUsize = AtomicUsize::new(0);

fn rings() -> impl Iterator<Item = &'static Ring> {
    RINGS[..MADE.load(Acquire).min(MOST)].iter().filter_map(|r| r.get().copied())
}

pub(super) enum Refused {
    Full,
    Threads,
}

/// The thread's ring; given back when the thread ends.
struct Mine {
    ring: &'static Ring,
    /// `done` as last read: the owner asks again only when the ring looks full.
    seen: Cell<u64>,
}

impl Drop for Mine {
    fn drop(&mut self) {
        self.ring.owned.store(false, Release);
    }
}

enum Seat {
    Unasked,
    /// Every ring was taken.
    None,
    Ring(Mine),
}

thread_local! {
    static MINE: RefCell<Seat> = const { RefCell::new(Seat::Unasked) };
    /// This thread is inside the queued stamp of a table set then; 0 = in none.
    static RUNNING: Cell<u64> = const { Cell::new(0) };
}

impl Ring {
    fn new() -> Ring {
        Ring {
            tail: Padded(AtomicU64::new(0)),
            done: Padded(AtomicU64::new(0)),
            parked: Padded(AtomicBool::new(false)),
            claim: Padded(Mutex::new(())),
            owned: AtomicBool::new(true),
            helper: OnceLock::new(),
            wakes: AtomicU64::new(0),
            conflicts: AtomicU64::new(0),
            panicked: AtomicU64::new(0),
            behind_most: AtomicU64::new(0),
            helper_ns: AtomicU64::new(0),
            helper_cpu_ns: AtomicU64::new(0),
            jobs: (0..LOG).map(|_| Job { table: AtomicU64::new(0), noted: AtomicU64::new(0), time: AtomicU64::new(0), view: live::Packed::new(), left: AtomicU8::new(STAMPED) }).collect(),
        }
    }

    fn at(&self, n: u64) -> &Job {
        &self.jobs[(n % LOG) as usize]
    }

    /// Runs the oldest table when it is below `upto`. The caller holds `claim`.
    fn run_one(&self, upto: u64) -> bool {
        let n = self.done.0.load(Relaxed);
        if n >= upto {
            return false;
        }
        let job = self.at(n);
        let (table, noted) = (job.table.load(Relaxed), job.noted.load(Relaxed));
        let ran = under(job, || std::panic::catch_unwind(|| super::run(table, (noted != NO_GEN).then_some(noted))));
        let (left, count) = match ran {
            Ok(true) => (STAMPED, None),
            Ok(false) => (REFILLED, Some(&self.conflicts)),
            // The hook said so; a wait must not hang on it.
            Err(_) => (PANICKED, Some(&self.panicked)),
        };
        job.left.store(left, Relaxed);
        if let Some(count) = count {
            add(count, 1);
            order::left_over();
        }
        self.done.0.store(n + 1, Release);
        if super::hitch_free() {
            fence(SeqCst);
            hitch::notify_settle();
        }
        true
    }

    /// Until everything below `upto` is stamped; the tables this thread ran.
    fn finish(&self, upto: u64) -> u64 {
        let mut ran = 0;
        let mut since: Option<Instant> = None;
        while self.done.0.load(Acquire) < upto {
            if let Some(_claim) = self.claim.0.try_lock() {
                while self.run_one(upto) {
                    ran += 1;
                }
                continue;
            }
            if since.get_or_insert_with(Instant::now).elapsed() < WAIT_SPIN {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        ran
    }

    /// Tables queued and not done. `done` first: it never passes a `tail` read later.
    fn open(&self) -> u64 {
        let done = self.done.0.load(Acquire);
        self.tail.0.load(Acquire) - done
    }

    /// Wakes a parked helper that has `least` tables to do.
    fn wake(&self, least: u64) {
        // Against the helper's `parked` store and its second look at `tail`.
        fence(SeqCst);
        if self.parked.0.load(Relaxed)
            && self.open() >= least
            && self.parked.0.swap(false, SeqCst)
            && let Some(helper) = self.helper.get()
        {
            add(&self.wakes, 1);
            helper.unpark();
        }
    }

    fn help(&self, my_idx: usize) {
        loop {
            let mut idle: Option<Instant> = None;
            loop {
                let hf = super::hitch_free();
                if !held() {
                    if self.open() != 0 && let Some(claim) = self.claim.0.try_lock() {
                        let started = Instant::now();
                        let done = self.done.0.load(Relaxed);
                        let tail = self.tail.0.load(Acquire);
                        if tail - done > self.behind_most.load(Relaxed) {
                            self.behind_most.store(tail - done, Relaxed);
                        }
                        self.fetch(done + 1, tail);
                        if hf {
                            self.run_chunk(tail, hitch::HF_CHUNK);
                        } else {
                            self.run_one(tail);
                        }
                        drop(claim);
                        if hf {
                            fence(SeqCst);
                            hitch::notify_settle();
                        }
                        add(&self.helper_ns, started.elapsed().as_nanos() as u64);
                        idle = None;
                        continue;
                    }
                    if hf && let Some(stolen_ns) = self.steal_from_others(my_idx) {
                        add(&self.helper_ns, stolen_ns);
                        idle = None;
                        continue;
                    }
                }
                let spin_limit = if hf { hitch::HF_SPIN } else { SPIN };
                if idle.get_or_insert_with(Instant::now).elapsed() > spin_limit {
                    break;
                }
                std::hint::spin_loop();
            }
            self.helper_cpu_ns.store(thread_cpu_ns(), Relaxed);
            self.parked.0.store(true, SeqCst);
            fence(SeqCst);
            let wake_at = if super::hitch_free() { hitch::HF_WAKE } else { WAKE };
            if self.open() >= wake_at && !held() {
                self.parked.0.store(false, Relaxed);
                continue;
            }
            while self.parked.0.load(Acquire) {
                std::thread::park();
            }
        }
    }

    /// Asks for the lines of table `n`, which the recording thread's core has just written.
    #[inline]
    fn fetch(&self, n: u64, tail: u64) {
        #[cfg(target_arch = "x86_64")]
        if n < tail {
            let table = self.at(n).table.load(Relaxed);
            for line in 0..6u64 {
                // SAFETY: a prefetch reads nothing the program can see and faults on no address.
                unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>((table + line * 64) as *const i8) };
            }
        }
    }
}

/// Runs a stamp of `job` as its thread would have at the set: the same switches, and its place in the order.
fn under<R>(job: &Job, stamp: impl FnOnce() -> R) -> R {
    struct Back(u64);
    impl Drop for Back {
        fn drop(&mut self) {
            RUNNING.set(self.0);
        }
    }
    let _back = Back(RUNNING.replace(job.time.load(Relaxed).max(1)));
    live::with(job.view.load(), stamp)
}

/// This thread's CPU time; 0 where there is no such clock.
fn thread_cpu_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a clock read into a local.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }
    #[cfg(not(target_os = "linux"))]
    0
}

/// Adds to a counter only one thread writes at a time.
#[inline]
fn add(c: &AtomicU64, n: u64) {
    c.store(c.load(Relaxed) + n, Relaxed);
}

/// Tests: the helpers take nothing.
#[cfg(test)]
pub(in crate::list) static HOLD: AtomicBool = AtomicBool::new(false);

#[inline]
fn held() -> bool {
    #[cfg(test)]
    return HOLD.load(SeqCst);
    #[cfg(not(test))]
    false
}

/// A ring no thread owns, or a new one with its helper.
#[cold]
fn seat() -> Seat {
    static MAKING: Mutex<()> = Mutex::new(());
    let _making = MAKING.lock();
    for ring in rings() {
        // Its last owner's tables come before ours.
        if !ring.owned.swap(true, SeqCst) {
            return Seat::Ring(Mine { ring, seen: Cell::new(ring.done.0.load(Acquire)) });
        }
    }
    let n = MADE.load(Relaxed);
    if n >= MOST {
        return Seat::None;
    }
    crate::counters::register_provider(super::fields);
    let ring: &'static Ring = Box::leak(Box::new(Ring::new()));
    let made = std::thread::Builder::new().name(format!("stamp-late-{n}")).spawn(move || {
        // A thread starts with its maker's CPUs, for a recording thread the P cores.
        #[cfg(test)]
        if let Some(cpus) = CPUS.lock().get(n) {
            pin(cpus);
        }
        if e_cores() {
            victory_core::topology::pin_background_worker();
        }
        ring.help(n);
    });
    let Ok(made) = made else { return Seat::None };
    let _ = ring.helper.set(made.thread().clone());
    let _ = RINGS[n].set(ring);
    MADE.store(n + 1, Release);
    Seat::Ring(Mine { ring, seen: Cell::new(0) })
}

/// `VICTORY_STAMP_LATE_CPUS`: `e` (default) or `p`, the recording threads' own CPUs.
fn e_cores() -> bool {
    #[cfg(test)]
    if !CPUS.lock().is_empty() {
        return false;
    }
    !std::env::var("VICTORY_STAMP_LATE_CPUS").is_ok_and(|v| v.trim() == "p")
}

#[cfg(test)]
pub(in crate::list) fn pin(cpus: &[u32]) {
    let _ = cpus;
    #[cfg(target_os = "linux")]
    // SAFETY: a CPU mask of this thread, from a local.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        cpus.iter().for_each(|&c| libc::CPU_SET(c as usize, &mut set));
        assert_eq!(libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set), 0);
    }
}

/// Tests (bench): the number of this thread's ring, taken now if it has none.
#[cfg(test)]
pub(in crate::list) fn my_ring() -> usize {
    MINE.with_borrow_mut(|s| {
        if matches!(s, Seat::Unasked) {
            *s = seat();
        }
        let Seat::Ring(mine) = s else { panic!("no ring is free") };
        rings().position(|r| std::ptr::eq(r, mine.ring)).unwrap()
    })
}

/// Tests (bench): the CPUs of the helper of each ring; empty = as a run has them.
#[cfg(test)]
pub(in crate::list) static CPUS: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());

/// Whether any thread ever queued a table: until then every wait is this one load.
#[inline]
pub(super) fn any() -> bool {
    MADE.load(Relaxed) != 0
}

/// Whether a table waits or is being stamped.
pub(super) fn pending() -> bool {
    rings().any(|r| r.done.0.load(Acquire) < r.tail.0.load(Acquire))
}

pub(super) fn push(table: u64, noted: Option<u64>) -> Result<(), Refused> {
    MINE.with_borrow_mut(|seat_| {
        if matches!(seat_, Seat::Unasked) {
            *seat_ = seat();
        }
        let Seat::Ring(mine) = seat_ else { return Err(Refused::Threads) };
        let ring = mine.ring;
        let tail = ring.tail.0.load(Relaxed);
        if tail - mine.seen.get() >= CAP {
            // Acquire: the runner has read the job this push writes over.
            mine.seen.set(ring.done.0.load(Acquire));
            if tail - mine.seen.get() >= CAP {
                return Err(Refused::Full);
            }
        }
        let job = ring.at(tail);
        job.table.store(table, Relaxed);
        job.noted.store(noted.unwrap_or(NO_GEN), Relaxed);
        job.time.store(order::now(), Relaxed);
        job.view.store(live::current());
        ring.tail.0.store(tail + 1, Release);
        ring.wake(if super::hitch_free() { hitch::HF_WAKE } else { WAKE });
        Ok(())
    })
}

/// The thread closed a list: a submission is near.
pub(super) fn wake_own() {
    if let Some(ring) = MINE.with_borrow(|s| if let Seat::Ring(m) = s { Some(m.ring) } else { None }) {
        ring.wake(1);
    }
}

pub(super) fn settle_all(why: Why) {
    let mut open = smallvec::SmallVec::<[(&'static Ring, u64); MOST]>::new();
    for ring in rings() {
        let tail = ring.tail.0.load(Acquire);
        if ring.done.0.load(Acquire) < tail {
            open.push((ring, tail));
        }
    }
    if !open.is_empty() {
        if super::hitch_free() {
            hitch::wait_hitch_free(why, &mut open);
        } else {
            wait(why, &open);
        }
    }
}

fn wait(why: Why, open: &[(&'static Ring, u64)]) {
    // A stamp never waits for the queue it is in.
    if RUNNING.get() != 0 {
        return;
    }
    let started = Instant::now();
    let ran: u64 = open.iter().map(|&(ring, upto)| ring.finish(upto)).sum();
    let [calls, us] = &super::WAITS[why as usize];
    calls.fetch_add(1, Relaxed);
    us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    super::HELPED.fetch_add(ran, Relaxed);
}

/// The rings' counters, added up.
pub(super) fn totals() -> [(&'static str, u64); 10] {
    let sum = |f: fn(&Ring) -> &AtomicU64| rings().map(|r| f(r).load(Relaxed)).sum::<u64>();
    [
        ("queued", sum(|r| &r.tail.0)),
        ("conflict_refilled", sum(|r| &r.conflicts)),
        ("panicked", sum(|r| &r.panicked)),
        ("wakes", sum(|r| &r.wakes)),
        ("helper_us", sum(|r| &r.helper_ns) / 1000),
        ("helper_cpu_us", sum(|r| &r.helper_cpu_ns) / 1000),
        ("threads", rings().count() as u64),
        ("behind_most", rings().map(|r| r.behind_most.load(Relaxed)).max().unwrap_or(0)),
        ("stolen", hitch::STOLEN.load(Relaxed)),
        ("settle_parks", hitch::SETTLE_PARKS.load(Relaxed)),
    ]
}
