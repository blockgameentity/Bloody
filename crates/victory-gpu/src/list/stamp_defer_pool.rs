//! The pool behind [`super`] (`VICTORY_STAMP_DEFER=1`): sharded queues, worker claims, joins that help.
//!
//! w195: a deferred job cost 20.9 us live (2.1 us in the bench) and 4,011 joins waited 15.4 s on the title's submit
//! thread. Read from that run: the pool was made on a guest job thread and its workers inherited the guest pin (the P
//! cores, 16 logical CPUs: the hyperthread siblings of the threads on the frame's critical path), and the pool size was
//! read from `available_parallelism` *of that pinned thread* (2 workers for ~0.5 tables a microsecond of production);
//! each table was bound to one worker, so one slow job (texture making inside a whole stamp, a preempted worker) held
//! every table behind it, and a join waited 3 s before it took a job itself.
//!
//! **Shards and claims.** A table hashes to one of [`SHARDS`] queues (far more than workers). A worker (or a joining
//! thread) *claims* a shard, runs its jobs in note order, and lets go; one runner per shard keeps the jobs of one
//! table in note order, and a slow job holds back 1/64 of the tables, not 1/workers. **Joins** read two atomics per
//! shard (`front`: the oldest queued ticket, `running`: the ticket being run) and never lock; a joining thread claims
//! the shards that hold jobs it waits for and stamps them itself (`VICTORY_STAMP_DEFER_HELP=0`: only after
//! `VICTORY_STAMP_DEFER_JOIN_MS`, as before).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;

use super::table_shared::{self, Miss};
use super::{DEDUPED, JOINS, JOIN_STOLEN, JOIN_WAITS, JOIN_WAIT_US, PANICKED, RUN, RUN_NS, SUBMITTED};

/// Queues; a table's is `hash(address) % SHARDS`.
pub(in crate::list) const SHARDS: usize = 64;
/// Queued jobs, over all shards, before a note is stamped inline instead.
const QUEUE_MOST: u64 = 16384;
/// Jobs a worker runs on a claimed shard before it looks at the others.
const BATCH: usize = 32;
/// How long an idle worker spins (checking the queued count) before it parks: production comes in bursts ~10 us apart.
const SPIN: Duration = Duration::from_micros(40);

struct Job {
    table: u64,
    frame: u64,
    miss: Miss,
    ticket: u64,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    /// Tables with a queued job: a second note of one, before its job is taken, is the same stamp.
    tables: FxHashSet<u64>,
}

struct Shard {
    q: Mutex<Queue>,
    /// Ticket of the oldest queued job; `0` while a push to an empty queue is in flight; `u64::MAX` when empty. Written
    /// under the queue lock, read without it.
    front: AtomicU64,
    /// Ticket of the job being run, `u64::MAX` when none. Stored before `front` moves past the job.
    running: AtomicU64,
    /// A runner (worker or joining thread) owns the shard.
    claim: AtomicBool,
}

struct Worker {
    thread: OnceLock<std::thread::Thread>,
    parked: AtomicBool,
}

pub(in crate::list) struct Pool {
    shards: Box<[Shard]>,
    workers: Box<[Worker]>,
    ticket: AtomicU64,
    /// Jobs queued (counted under their shard's lock).
    queued: AtomicU64,
    /// Workers parked.
    sleepers: AtomicU32,
    wake_at: AtomicUsize,
    waiters: AtomicU32,
    done: (Mutex<()>, Condvar),
    stop: AtomicBool,
}

impl Pool {
    /// A pool of `n` workers over [`SHARDS`] queues; tests drive a pool without workers through [`Pool::empty`].
    pub(in crate::list) fn new(n: usize) -> &'static Pool {
        let pool = Self::empty(n);
        for i in 0..n {
            let spawned = std::thread::Builder::new().name(format!("stamp-defer-{i}")).spawn(move || pool.work(i));
            if let Ok(h) = spawned {
                let _ = pool.workers[i].thread.set(h.thread().clone());
            }
        }
        pool
    }

    /// A pool whose workers are not started.
    pub(in crate::list) fn empty(n: usize) -> &'static Pool {
        Box::leak(Box::new(Pool {
            shards: (0..SHARDS)
                .map(|_| Shard {
                    q: Mutex::new(Queue::default()),
                    front: AtomicU64::new(u64::MAX),
                    running: AtomicU64::new(u64::MAX),
                    claim: AtomicBool::new(false),
                })
                .collect(),
            workers: (0..n).map(|_| Worker { thread: OnceLock::new(), parked: AtomicBool::new(false) }).collect(),
            ticket: AtomicU64::new(0),
            queued: AtomicU64::new(0),
            sleepers: AtomicU32::new(0),
            wake_at: AtomicUsize::new(0),
            waiters: AtomicU32::new(0),
            done: (Mutex::new(()), Condvar::new()),
            stop: AtomicBool::new(false),
        }))
    }

    pub(in crate::list) fn shard_of(&self, table: u64) -> usize {
        let x = (table >> 5) ^ (table >> 21);
        (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % SHARDS
    }

    /// The newest ticket handed out: every job noted so far has one at or below it.
    pub(in crate::list) fn ticket(&self) -> u64 {
        self.ticket.load(SeqCst)
    }

    /// Queues the stamp of `table`; `Err` when the queues are full (the caller stamps it).
    pub(in crate::list) fn submit(&self, table: u64, frame: u64, miss: Miss) -> Result<(), Miss> {
        let s = &self.shards[self.shard_of(table)];
        {
            let mut q = s.q.lock();
            if q.tables.contains(&table) {
                DEDUPED.fetch_add(1, SeqCst);
                return Ok(());
            }
            if self.queued.load(SeqCst) >= QUEUE_MOST {
                return Err(miss);
            }
            let first = q.jobs.is_empty();
            if first {
                // A joiner that read a ticket at or above this job's must not find the shard idle before `front` says so.
                s.front.store(0, SeqCst);
            }
            let ticket = self.ticket.fetch_add(1, SeqCst) + 1;
            q.tables.insert(table);
            q.jobs.push_back(Job { table, frame, miss, ticket });
            if first {
                s.front.store(ticket, SeqCst);
            }
            self.queued.fetch_add(1, SeqCst);
        }
        SUBMITTED.fetch_add(1, SeqCst);
        self.wake_one();
        Ok(())
    }

    fn wake_one(&self) {
        if self.sleepers.load(SeqCst) == 0 {
            return;
        }
        let n = self.workers.len();
        let from = self.wake_at.fetch_add(1, SeqCst);
        for k in 0..n {
            let w = &self.workers[(from + k) % n];
            if w.parked.swap(false, SeqCst) {
                self.sleepers.fetch_sub(1, SeqCst);
                if let Some(t) = w.thread.get() {
                    t.unpark();
                }
                return;
            }
        }
    }

    /// Pops the next job of a claimed shard whose ticket is at most `limit`.
    fn pop(&self, s: &Shard, limit: u64) -> Option<Job> {
        let mut q = s.q.lock();
        if q.jobs.front().is_none_or(|j| j.ticket > limit) {
            return None;
        }
        let j = q.jobs.pop_front()?;
        q.tables.remove(&j.table);
        // `running` first, then `front`: a reader that sees the job gone from the queue sees it running.
        s.running.store(j.ticket, SeqCst);
        s.front.store(q.jobs.front().map_or(u64::MAX, |n| n.ticket), SeqCst);
        self.queued.fetch_sub(1, SeqCst);
        Some(j)
    }

    /// Runs up to `max` jobs (ticket at most `limit`) of a shard this thread has claimed; returns how many.
    fn run_shard(&self, s: &Shard, limit: u64, max: usize, stolen: bool) -> usize {
        let mut n = 0;
        while n < max {
            let Some(j) = self.pop(s, limit) else { break };
            #[cfg(test)]
            while !stolen && super::STALL.load(SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if stolen {
                JOIN_STOLEN.fetch_add(1, SeqCst);
            }
            self.execute(j);
            s.running.store(u64::MAX, SeqCst);
            self.finished();
            n += 1;
        }
        n
    }

    fn work(&self, i: usize) {
        super::pin_worker();
        crate::list::stamp_witness::mark_pool_worker();
        let n = self.shards.len();
        let mut at = i * n / self.workers.len().max(1);
        while !self.stop.load(SeqCst) {
            #[cfg(test)]
            if super::GATE.load(SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let mut ran = 0;
            if self.queued.load(SeqCst) != 0 {
                for k in 0..n {
                    let s = &self.shards[(at + k) % n];
                    if s.front.load(SeqCst) == u64::MAX || s.claim.compare_exchange(false, true, SeqCst, SeqCst).is_err() {
                        continue;
                    }
                    ran = self.run_shard(s, u64::MAX, BATCH, false);
                    s.claim.store(false, SeqCst);
                    if ran != 0 {
                        at = (at + k + 1) % n;
                        break;
                    }
                }
            }
            if ran == 0 {
                self.idle(i);
            }
        }
    }

    /// Spins a little, then parks until a note wakes the worker (or 5 ms pass).
    fn idle(&self, i: usize) {
        let t0 = Instant::now();
        let mut k = 0u32;
        while self.queued.load(SeqCst) == 0 && !self.stop.load(SeqCst) {
            std::hint::spin_loop();
            k += 1;
            if k % 64 == 0 && t0.elapsed() >= SPIN {
                break;
            }
        }
        if self.queued.load(SeqCst) != 0 {
            return;
        }
        let w = &self.workers[i];
        w.parked.store(true, SeqCst);
        self.sleepers.fetch_add(1, SeqCst);
        if self.queued.load(SeqCst) == 0 && !self.stop.load(SeqCst) {
            std::thread::park_timeout(Duration::from_millis(5));
        }
        // Whoever clears the flag gives the sleeper count back (a note that woke this worker has).
        if w.parked.swap(false, SeqCst) {
            self.sleepers.fetch_sub(1, SeqCst);
        }
    }

    fn execute(&self, j: Job) {
        #[cfg(test)]
        super::before_job();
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
    pub(in crate::list) fn stop(&self) {
        self.stop.store(true, SeqCst);
        for w in &self.workers {
            if let Some(t) = w.thread.get() {
                t.unpark();
            }
        }
    }

    /// The shard whose job runs now (tests).
    #[cfg(test)]
    pub(in crate::list) fn running_shard(&self) -> Option<usize> {
        self.shards.iter().position(|s| s.running.load(SeqCst) != u64::MAX)
    }

    fn finished(&self) {
        if self.waiters.load(SeqCst) != 0 {
            let _g = self.done.0.lock();
            self.done.1.notify_all();
        }
    }

    /// Whether a job at or below `ticket` is queued or running. No locks: `front` then `running` per shard (a job leaves
    /// the queue only after `running` says so).
    fn busy_upto(&self, ticket: u64) -> bool {
        self.shards.iter().any(|s| s.front.load(SeqCst) <= ticket || s.running.load(SeqCst) <= ticket)
    }

    /// Waits until every job at or below `ticket` is stamped, taking queued ones itself when `help` (or past `bound`).
    pub(in crate::list) fn join_upto(&self, ticket: u64, help: bool, bound: Duration) {
        if ticket == 0 {
            return;
        }
        JOINS.fetch_add(1, SeqCst);
        if !self.busy_upto(ticket) {
            return;
        }
        JOIN_WAITS.fetch_add(1, SeqCst);
        let start = Instant::now();
        loop {
            if !self.busy_upto(ticket) {
                break;
            }
            if help || start.elapsed() >= bound {
                self.help(ticket);
                if !self.busy_upto(ticket) {
                    break;
                }
            }
            // What is left runs on workers (or sits in a shard a worker holds): a short spin, then a timed wait.
            let spin_until = Instant::now() + Duration::from_micros(15);
            while Instant::now() < spin_until && self.busy_upto(ticket) {
                std::hint::spin_loop();
            }
            if !self.busy_upto(ticket) {
                break;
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

    /// The queued jobs at or below `ticket` of every shard nobody has claimed, stamped by this thread.
    fn help(&self, ticket: u64) {
        for s in self.shards.iter() {
            if s.front.load(SeqCst) > ticket || s.claim.compare_exchange(false, true, SeqCst, SeqCst).is_err() {
                continue;
            }
            self.run_shard(s, ticket, usize::MAX, true);
            s.claim.store(false, SeqCst);
        }
    }
}

#[cfg(test)]
impl Pool {
    /// Waits for every note made so far, as [`super::join`] does (tests).
    pub(in crate::list) fn join(&self) {
        self.join_upto(self.ticket(), super::help_now(), super::join_bound());
    }

    /// Waits for the jobs at or below `ticket`, as [`super::join_upto`] does (tests).
    pub(in crate::list) fn join_to(&self, ticket: u64) {
        self.join_upto(ticket, super::help_now(), super::join_bound());
    }
}
