//! One ring of tables a recording thread, one helper a ring (`stamp_late`).
//!
//! `tail` is the owner's, `done` belongs to whoever holds `claim`: the helper, or a thread that waits and rather runs the
//! tables itself. A table counts as done when its stamp is finished, so one number answers a wait.
//!
//! The helper spins [`SPIN`] on an empty ring, then parks. A push wakes it only once [`WAKE`] tables wait (a futex call is
//! 2..5 us, as much as a stamp); fewer stay until the next push or until somebody waits for them and stamps them.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Why;
use crate::padded::Padded;

/// Threads that get a ring; the title records on five.
pub(in crate::list) const MOST: usize = 16;
/// Tables a ring holds: a helper further behind than this costs the submission more than it saves here.
pub(in crate::list) const CAP: u64 = 512;
const WAKE: u64 = 4;
const SPIN: Duration = Duration::from_micros(30);
/// A waiting thread spins this long on a table somebody else is at, then gives its CPU away between looks.
const WAIT_SPIN: Duration = Duration::from_micros(50);
/// No generation (`Option<u64>` in one word; generations have 29 bits).
const NO_GEN: u64 = u64::MAX;

struct Job {
    table: AtomicU64,
    noted: AtomicU64,
}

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
    /// This thread is inside a queued stamp.
    static RUNNING: Cell<bool> = const { Cell::new(false) };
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
            jobs: (0..CAP).map(|_| Job { table: AtomicU64::new(0), noted: AtomicU64::new(0) }).collect(),
        }
    }

    fn at(&self, n: u64) -> &Job {
        &self.jobs[(n % CAP) as usize]
    }

    /// Runs the oldest table when it is below `upto`. The caller holds `claim`.
    fn run_one(&self, upto: u64) -> bool {
        let n = self.done.0.load(Relaxed);
        if n >= upto {
            return false;
        }
        let job = self.at(n);
        let (table, noted) = (job.table.load(Relaxed), job.noted.load(Relaxed));
        RUNNING.set(true);
        let ran = std::panic::catch_unwind(|| super::run(table, (noted != NO_GEN).then_some(noted)));
        RUNNING.set(false);
        match ran {
            Ok(true) => {}
            Ok(false) => add(&self.conflicts, 1),
            // Said by the panic hook; a wait must not hang on it.
            Err(_) => add(&self.panicked, 1),
        }
        self.done.0.store(n + 1, Release);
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

    fn wake(&self) {
        // Against the helper's `parked` store and its second look at `tail`.
        fence(SeqCst);
        if self.parked.0.load(Relaxed)
            && self.tail.0.load(Relaxed) - self.done.0.load(Relaxed) >= WAKE
            && self.parked.0.swap(false, SeqCst)
            && let Some(helper) = self.helper.get()
        {
            add(&self.wakes, 1);
            helper.unpark();
        }
    }

    fn help(&self) {
        loop {
            let mut idle: Option<Instant> = None;
            loop {
                let (tail, done) = (self.tail.0.load(Acquire), self.done.0.load(Relaxed));
                if !held() && tail != done && let Some(_claim) = self.claim.0.try_lock() {
                    let started = Instant::now();
                    if tail - done > self.behind_most.load(Relaxed) {
                        self.behind_most.store(tail - done, Relaxed);
                    }
                    self.fetch(done + 1, tail);
                    self.run_one(tail);
                    add(&self.helper_ns, started.elapsed().as_nanos() as u64);
                    idle = None;
                    continue;
                }
                if idle.get_or_insert_with(Instant::now).elapsed() > SPIN {
                    break;
                }
                std::hint::spin_loop();
            }
            self.parked.0.store(true, SeqCst);
            fence(SeqCst);
            if self.tail.0.load(Relaxed) - self.done.0.load(Relaxed) >= WAKE && !held() {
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
        if e_cores() {
            victory_core::topology::pin_background_worker();
        }
        ring.help();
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
    if let n @ (0 | 1) = E_CORES.load(SeqCst) {
        return n == 1;
    }
    !std::env::var("VICTORY_STAMP_LATE_CPUS").is_ok_and(|v| v.trim() == "p")
}

/// Tests (bench): 0 = P cores, 1 = E cores, for helpers made from now on.
#[cfg(test)]
pub(in crate::list) static E_CORES: AtomicUsize = AtomicUsize::new(2);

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
        ring.tail.0.store(tail + 1, Release);
        ring.wake();
        Ok(())
    })
}

/// Stamps what this thread still has queued.
pub(super) fn settle_own() {
    let ring = MINE.with_borrow(|s| if let Seat::Ring(m) = s { Some(m.ring) } else { None });
    if let Some(ring) = ring {
        let tail = ring.tail.0.load(Relaxed);
        if ring.done.0.load(Acquire) < tail {
            wait(Why::Own, &[(ring, tail)]);
        }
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
        wait(why, &open);
    }
}

fn wait(why: Why, open: &[(&'static Ring, u64)]) {
    // A stamp never waits for the queue it is in.
    if RUNNING.get() {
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
pub(super) fn totals() -> [(&'static str, u64); 7] {
    let sum = |f: fn(&Ring) -> &AtomicU64| rings().map(|r| f(r).load(Relaxed)).sum::<u64>();
    [
        ("queued", sum(|r| &r.tail.0)),
        ("conflict_refilled", sum(|r| &r.conflicts)),
        ("panicked", sum(|r| &r.panicked)),
        ("wakes", sum(|r| &r.wakes)),
        ("helper_us", sum(|r| &r.helper_ns) / 1000),
        ("threads", rings().count() as u64),
        ("behind_most", rings().map(|r| r.behind_most.load(Relaxed)).max().unwrap_or(0)),
    ]
}
