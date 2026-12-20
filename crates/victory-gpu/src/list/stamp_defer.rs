//! Root-table stamping off the title's job threads (`VICTORY_STAMP_DEFER=1`, off by default).
//!
//! w148: the five Subrender job threads (`guest-23..27`) record command lists and spend ~12 ms a frame each in
//! `table_stamp`, the largest single hook; the GPU idles ~35 ms a frame waiting for their next burst. A table the
//! shared cache ([`super::table_shared`]) already holds is answered on the job thread (a lock-free lookup); only a
//! *miss* is stamped, and that is what moves here: the job thread notes `(table, frame, what the lookup learned)` in
//! the queue of the worker the table hashes to and goes on recording.
//!
//! **What reads a stamp, and when.** The stamp is words in the table's own memory (`+12..+32` of each record slot)
//! and the texture slots / imports behind them. The only reader is the GPU, at execution. On the recording thread
//! nothing reads a table's stamp words: `taint::on_dispatch`, `roots_of`, `walk` and `device_words` read the *records*
//! (`descriptor::view`, `+0..+12`, written by our create/copy hooks) and the table's *address* (-> device address by the
//! import tables), `execute_indirect` resolves its arguments through records and imports, `refresh_compute_roots` notes
//! its tables again after demoting tiles. The diagnostics that do read stamped words (`desc_trace`, the frame dump,
//! `VICTORY_CAPTURE`, `VICTORY_STAMP_VERIFY`, `VICTORY_TABLE_MIRROR`, which copies the tables at publish) turn the deferral off ([`enabled`]).
//!
//! **Ordering.** Every note takes a ticket under its shard's lock, so tickets rise along a shard's queue.
//! [`join`] (called first thing in `queue::submit_to_vulkan`, on the title's thread, before streams are read or
//! anything is recorded or issued, and so before a held or `VICTORY_SUBMIT_ASYNC` submission is queued) reads the
//! newest ticket and waits until no shard has a queued or running job at or below it. A table is stamped by one
//! worker (the shard is a hash of its address), so two notes of one table run in order and the last one starts after
//! the last note: a note made after a tile demotion (`refresh_compute_roots`) stamps the demoted state. A stamp reads
//! the table as it is when it runs, so a table the title rewrote and bound again is stamped from its final bytes; one
//! rewritten and not bound again is stamped too (inline it was left as the title wrote it): only more complete.
//! A job that panics is counted and does not hold a join.
//!
//! The wait is bounded by `VICTORY_STAMP_DEFER_JOIN_MS` (default 3000): past it the joining thread takes the
//! queued jobs at or below its ticket and stamps them itself (`join_stolen`); a job already running is waited for.
//! Counters: `stamp_defer.*` in `counters-*.json`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;

use super::table_shared::{self, Miss};

/// Whether misses are stamped on the pool (`VICTORY_STAMP_DEFER=1`; `=0` or unset: on the recording thread).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_STAMP_DEFER").is_ok_and(|v| v.trim() == "1")
            && table_shared::enabled()
            && !reads_stamps()
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides [`enabled`] on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Diagnostics that read a table's stamp words on the recording thread, right after the bind.
fn reads_stamps() -> bool {
    crate::desc_trace::enabled()
        || crate::frame_dump::active()
        || super::table_mirror::active()
        || ["VICTORY_CAPTURE", "VICTORY_STAMP_VERIFY"].iter().any(|v| std::env::var_os(v).is_some())
}

struct Job {
    table: u64,
    frame: u64,
    miss: Miss,
    ticket: u64,
}

/// A shard's queued jobs and the tables they are for: a table is queued once (a second note of it, before its job
/// is taken, is the same stamp: the job reads the table when it runs).
#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    tables: FxHashSet<u64>,
}

impl Queue {
    fn pop(&mut self) -> Option<Job> {
        let j = self.jobs.pop_front()?;
        self.tables.remove(&j.table);
        Some(j)
    }
    fn front_ticket(&self) -> Option<u64> {
        self.jobs.front().map(|j| j.ticket)
    }
}

struct Shard {
    q: Mutex<Queue>,
    /// Ticket of the job this shard's worker runs, `u64::MAX` when idle. Set under the queue lock.
    running: AtomicU64,
    sleeping: AtomicBool,
    thread: OnceLock<std::thread::Thread>,
}

pub(super) struct Pool {
    shards: Box<[Shard]>,
    ticket: AtomicU64,
    waiters: AtomicU32,
    done: (Mutex<()>, Condvar),
    stop: AtomicBool,
    /// Tickets of jobs a joining thread took off a queue and is stamping (read last by [`Pool::busy_upto`]).
    stealing: Mutex<Vec<u64>>,
}

/// Queued jobs a shard holds before a note is stamped inline instead.
const QUEUE_MOST: usize = 8192;

static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static RUN: AtomicU64 = AtomicU64::new(0);
static RUN_NS: AtomicU64 = AtomicU64::new(0);
static DEDUPED: AtomicU64 = AtomicU64::new(0);
static INLINE_FULL: AtomicU64 = AtomicU64::new(0);
static PANICKED: AtomicU64 = AtomicU64::new(0);
static JOINS: AtomicU64 = AtomicU64::new(0);
static JOIN_WAITS: AtomicU64 = AtomicU64::new(0);
static JOIN_WAIT_US: AtomicU64 = AtomicU64::new(0);
static JOIN_STOLEN: AtomicU64 = AtomicU64::new(0);

/// Tests: workers take no job while set / stop on the job they took while `STALL` is set.
#[cfg(test)]
pub(super) static GATE: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) static STALL: AtomicBool = AtomicBool::new(false);
/// Tests: the join bound in ms (`0`: the configured one).
#[cfg(test)]
pub(super) static JOIN_BOUND_MS: AtomicU64 = AtomicU64::new(0);

/// Tests: the pool counters.
#[cfg(test)]
pub(super) struct Counts {
    pub(super) submitted: u64,
    pub(super) deduped: u64,
    pub(super) stolen: u64,
}

#[cfg(test)]
pub(super) fn run_ns() -> u64 {
    RUN_NS.load(SeqCst)
}

#[cfg(test)]
pub(super) fn counts() -> Counts {
    Counts { submitted: SUBMITTED.load(SeqCst), deduped: DEDUPED.load(SeqCst), stolen: JOIN_STOLEN.load(SeqCst) }
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("submitted", &SUBMITTED),
        ("run", &RUN),
        ("run_us", &RUN_NS),
        ("deduped", &DEDUPED),
        ("inline_full", &INLINE_FULL),
        ("panicked", &PANICKED),
        ("joins", &JOINS),
        ("join_waits", &JOIN_WAITS),
        ("join_wait_us", &JOIN_WAIT_US),
        ("join_stolen", &JOIN_STOLEN),
    ] {
        // `run_us` holds nanoseconds until here.
        let n = if name == "run_us" { v.load(SeqCst) / 1000 } else { v.load(SeqCst) };
        out.push((format!("stamp_defer.{name}"), n));
    }
}

fn threads() -> usize {
    std::env::var("VICTORY_STAMP_DEFER_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or_else(|| (std::thread::available_parallelism().map_or(8, |n| n.get()) / 6).clamp(2, 6), |n| n.clamp(1, 16))
}

fn join_bound() -> Duration {
    #[cfg(test)]
    if JOIN_BOUND_MS.load(SeqCst) != 0 {
        return Duration::from_millis(JOIN_BOUND_MS.load(SeqCst));
    }
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_STAMP_DEFER_JOIN_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3000)
    }))
}

impl Pool {
    /// A pool of `n` shards; `spawn` starts the workers (tests drive a pool without them).
    pub(super) fn new(n: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            shards: (0..n)
                .map(|_| Shard {
                    q: Mutex::new(Queue::default()),
                    running: AtomicU64::new(u64::MAX),
                    sleeping: AtomicBool::new(false),
                    thread: OnceLock::new(),
                })
                .collect(),
            ticket: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            done: (Mutex::new(()), Condvar::new()),
            stop: AtomicBool::new(false),
            stealing: Mutex::new(Vec::new()),
        }));
        for i in 0..n {
            let spawned = std::thread::Builder::new().name(format!("stamp-defer-{i}")).spawn(move || pool.work(i));
            if let Ok(h) = spawned {
                let _ = pool.shards[i].thread.set(h.thread().clone());
            }
        }
        pool
    }

    fn shard_of(&self, table: u64) -> usize {
        let x = (table >> 5) ^ (table >> 21);
        (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % self.shards.len()
    }

    /// Queues the stamp of `table`; `false` when its shard is full (the caller stamps it).
    pub(super) fn submit(&self, table: u64, frame: u64, miss: Miss) -> Result<(), Miss> {
        let s = &self.shards[self.shard_of(table)];
        {
            let mut q = s.q.lock();
            if q.tables.contains(&table) {
                DEDUPED.fetch_add(1, SeqCst);
                return Ok(());
            }
            if q.jobs.len() >= QUEUE_MOST {
                return Err(miss);
            }
            // The ticket is taken under the lock: a joiner that read it and then asks for the lock finds this job.
            let ticket = self.ticket.fetch_add(1, SeqCst) + 1;
            q.tables.insert(table);
            q.jobs.push_back(Job { table, frame, miss, ticket });
        }
        SUBMITTED.fetch_add(1, SeqCst);
        if s.sleeping.load(SeqCst)
            && let Some(t) = s.thread.get()
        {
            t.unpark();
        }
        Ok(())
    }

    fn work(&self, i: usize) {
        let s = &self.shards[i];
        while !self.stop.load(SeqCst) {
            #[cfg(test)]
            if GATE.load(SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let job = {
                let mut q = s.q.lock();
                let job = q.pop();
                if let Some(j) = &job {
                    s.running.store(j.ticket, SeqCst);
                }
                job
            };
            match job {
                Some(j) => {
                    #[cfg(test)]
                    while STALL.load(SeqCst) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    self.execute(j);
                    s.running.store(u64::MAX, SeqCst);
                    self.finished();
                }
                None => {
                    s.sleeping.store(true, SeqCst);
                    // A job pushed between the empty pop and the flag sees `sleeping` or is seen here.
                    if s.q.lock().jobs.is_empty() {
                        std::thread::park_timeout(Duration::from_millis(5));
                    }
                    s.sleeping.store(false, SeqCst);
                }
            }
        }
    }

    fn execute(&self, j: Job) {
        let t = Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| table_shared::stamp_miss(j.table, j.frame, j.miss.late())));
        if r.is_err() {
            PANICKED.fetch_add(1, SeqCst);
        }
        RUN.fetch_add(1, SeqCst);
        RUN_NS.fetch_add(t.elapsed().as_nanos() as u64, SeqCst);
    }

    /// Ends the workers (tests).
    #[cfg(test)]
    pub(super) fn stop(&self) {
        self.stop.store(true, SeqCst);
        for s in &self.shards {
            if let Some(t) = s.thread.get() {
                t.unpark();
            }
        }
    }

    fn finished(&self) {
        if self.waiters.load(SeqCst) != 0 {
            let _g = self.done.0.lock();
            self.done.1.notify_all();
        }
    }

    /// Whether a job at or below `ticket` is queued or running.
    fn busy_upto(&self, ticket: u64) -> bool {
        let queued = self.shards.iter().any(|s| {
            let q = s.q.lock();
            q.front_ticket().is_some_and(|t| t <= ticket) || s.running.load(SeqCst) <= ticket
        });
        // Last: a job moves from a queue to this list under the queue lock, never the other way before it is done.
        queued || self.stealing.lock().iter().any(|&t| t <= ticket)
    }

    /// Waits until every note made before this call is stamped.
    pub(super) fn join(&self) {
        let ticket = self.ticket.load(SeqCst);
        if ticket == 0 {
            return;
        }
        JOINS.fetch_add(1, SeqCst);
        if !self.busy_upto(ticket) {
            return;
        }
        JOIN_WAITS.fetch_add(1, SeqCst);
        let start = Instant::now();
        let mut stole = false;
        loop {
            if !self.busy_upto(ticket) {
                break;
            }
            if !stole && start.elapsed() >= join_bound() {
                stole = true;
                self.steal(ticket);
                continue;
            }
            self.waiters.fetch_add(1, SeqCst);
            let mut g = self.done.0.lock();
            if self.busy_upto(ticket) {
                // A timed wait, so a wake that raced the check costs 200 us.
                self.done.1.wait_for(&mut g, Duration::from_micros(200));
            }
            self.waiters.fetch_sub(1, SeqCst);
        }
        JOIN_WAIT_US.fetch_add(start.elapsed().as_micros() as u64, SeqCst);
    }

    /// The queued jobs at or below `ticket`, stamped by this thread.
    fn steal(&self, ticket: u64) {
        for s in &self.shards {
            loop {
                let job = {
                    let mut q = s.q.lock();
                    let job = if q.front_ticket().is_some_and(|t| t <= ticket) { q.pop() } else { None };
                    if let Some(j) = &job {
                        self.stealing.lock().push(j.ticket);
                    }
                    job
                };
                let Some(j) = job else { break };
                JOIN_STOLEN.fetch_add(1, SeqCst);
                let t = j.ticket;
                self.execute(j);
                self.stealing.lock().retain(|&x| x != t);
            }
        }
    }
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        crate::counters::register_provider(fields);
        Pool::new(threads())
    })
}

/// Queues the stamp of a table whose lookup missed, or stamps it here when the queue is full.
pub(super) fn submit(table: u64, frame: u64, miss: Miss) {
    if let Err(miss) = pool().submit(table, frame, miss) {
        INLINE_FULL.fetch_add(1, SeqCst);
        table_shared::stamp_miss(table, frame, miss);
    }
}

/// Waits until every table noted before this call is stamped (`queue::submit_to_vulkan`, first thing).
#[inline]
pub(crate) fn join() {
    // Nothing was ever noted: no pool, no cost.
    if let Some(p) = POOL.get() {
        p.join();
    }
}

/// [`table_shared::ensure`] for a root table the title bound: the miss path on the pool when deferral is on.
pub(crate) fn ensure(table: u64) {
    if enabled() {
        table_shared::ensure_deferred(table);
    } else {
        table_shared::ensure(table);
    }
}
