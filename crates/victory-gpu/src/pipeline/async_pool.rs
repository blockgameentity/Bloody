//! The worker threads of each compile lane (`super::async_make`), and the
//! lane borrowing that lets an idle worker of one lane run a cheap job queued
//! on another lane whose workers are all stuck (`super::lane_borrow`).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::async_make::{
    ACTIVE_COMPILERS, COMPUTE_HOLD, FOREGROUND_ACTIVE, Lane, foreground_busy, graphics_busy,
    is_foreground, p99_exceeds_budget, set_idle_priority,
};
use super::async_queue::{Job, Queue};
use super::lane_borrow;

pub(super) struct Pool {
    pub(super) queue: Mutex<Queue>,
    pub(super) ready: Condvar,
}

static POOLS: [OnceLock<&'static Pool>; 10] = [const { OnceLock::new() }; 10];

/// `lane`'s pool, its workers started on first use.
pub(super) fn pool(lane: Lane) -> &'static Pool {
    POOLS[lane.index()].get_or_init(|| start(lane))
}

/// `lane`'s pool when its workers were started.
pub(super) fn existing(lane: Lane) -> Option<&'static Pool> {
    POOLS[lane.index()].get().copied()
}

#[inline]
fn low_latency_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_low_latency(&ON),
    }
}

#[cold]
fn init_low_latency(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_LOW_LATENCY").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

pub(super) fn background_should_wait(low_latency: bool) -> bool {
    foreground_busy() || (low_latency && p99_exceeds_budget())
}

fn maybe_pace_compile(lane: Lane) {
    let low_latency = low_latency_enabled();
    if lane == Lane::Background {
        // Always defer GPL LTO relinks whenever any foreground graphics or
        // compute lane has active or queued work so background LTO never
        // steals CPU, `big_compile_lock()`, or compiler IR RAM from unbuilt
        // foreground pipelines.
        while background_should_wait(low_latency) {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    } else if lane == Lane::Warm {
        // SCHED_IDLE already keeps it off busy cores; waiting on the compute
        // queue or the frame-time p99 (both stay high for minutes in a world
        // load) stalled the warm entirely. `warm_book_blocking` paces per item.
        while graphics_busy() {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
}

struct ActiveGuard {
    fg: bool,
}

impl ActiveGuard {
    fn enter(fg: bool) -> Self {
        if fg {
            FOREGROUND_ACTIVE.fetch_add(1, Ordering::Relaxed);
        }
        ACTIVE_COMPILERS.fetch_add(1, Ordering::Relaxed);
        Self { fg }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if self.fg {
            FOREGROUND_ACTIVE.fetch_sub(1, Ordering::Relaxed);
        }
        ACTIVE_COMPILERS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A cheap job queued on a lane whose workers are all stuck, for an idle
/// worker of `lane` (`super::lane_borrow`).
fn borrow(lane: Lane) -> Option<Job> {
    let now = lane_borrow::now_ms();
    for donor in lane_borrow::donors_for(lane) {
        let Some(pool) = existing(donor) else {
            continue;
        };
        let stuck = lane_borrow::stuck_for(donor, now);
        let mut queue = pool.queue.lock();
        if stuck.is_none() && !lane_borrow::backlogged(queue.cheap_len(), lane_borrow::backlog_threshold()) {
            continue;
        }
        let stuck_ms = stuck.unwrap_or(0);
        let Some(job) = queue.pop_cheap() else {
            continue;
        };
        drop(queue);
        lane_borrow::borrowed(lane, donor, stuck_ms);
        return Some(job);
    }
    None
}

/// Wakes the idle workers of the lanes that may borrow from `donor`, whose queue just backed up
/// (`lane_borrow::should_nudge`): they look at once instead of at their next poll.
pub(super) fn nudge_borrowers(donor: Lane) {
    for lane in lane_borrow::nudge_targets(donor) {
        if let Some(pool) = existing(lane) {
            pool.ready.notify_one();
        }
    }
}

fn start(lane: Lane) -> &'static Pool {
    let compute_lane = matches!(lane, Lane::Compute | Lane::BigCompute | Lane::GiantCompute);
    // Compute lanes hold ~1000 primed pipelines nobody has bound yet: a bind
    // waiting goes first (`Queue::bound_first`).
    let queue = if compute_lane {
        Queue::compute(super::async_queue::deferred_last())
    } else {
        Queue::default()
    };
    let pool: &'static Pool = Box::leak(Box::new(Pool {
        queue: Mutex::new(queue),
        ready: Condvar::new(),
    }));
    let track_fg = is_foreground(lane);
    let permits = lane == Lane::GiantCompute && super::giant_permit::pop_reserving();
    let workers = lane.workers();
    lane_borrow::board(lane, workers);
    super::known_hot::preload();
    let borrows = lane_borrow::enabled() && lane_borrow::is_borrower(lane);
    for n in 0..workers {
        let _ = std::thread::Builder::new()
            .name(format!("{}-{n}", lane.name()))
            .spawn(move || {
                if matches!(lane, Lane::Warm | Lane::Background) {
                    // Idle work stays on the E-cores (`VICTORY_WARM_CPUS=e`), not on the P-core
                    // SMT siblings of the title's threads that `compile_boost` hands out.
                    victory_core::topology::pin_idle_worker();
                    set_idle_priority();
                } else {
                    victory_core::topology::pin_compile_worker();
                }
                let mut borrowed_last = false;
                loop {
                    let job = {
                        let mut queue = pool.queue.lock();
                        loop {
                            // A backlog is drained without the idle poll between jobs.
                            if borrowed_last
                                && borrows
                                && queue.len() == 0
                                && let Some(job) = MutexGuard::unlocked(&mut queue, || borrow(lane))
                            {
                                break (job, None);
                            }
                            borrowed_last = false;
                            if compute_lane && COMPUTE_HOLD.load(Ordering::Acquire) > 0 {
                                pool.ready
                                    .wait_for(&mut queue, std::time::Duration::from_millis(50));
                                continue;
                            }
                            if permits {
                                match queue.pop_reserving(super::giant_permit::try_acquire_for) {
                                    Some((job, permit)) => break (job, permit),
                                    // Only permit jobs queued and none free: look again soon.
                                    None if queue.len() > 0 => {
                                        pool.ready.wait_for(
                                            &mut queue,
                                            std::time::Duration::from_millis(250),
                                        );
                                        continue;
                                    }
                                    None => {}
                                }
                            } else if let Some(job) = queue.pop() {
                                break (job, None);
                            }
                            if !borrows {
                                pool.ready.wait(&mut queue);
                                continue;
                            }
                            // Idle: look at the other lanes now and then (`lane_borrow`).
                            // A wake with nothing queued here is a nudge from a backed-up
                            // lane (`nudge_borrowers`) as much as a timeout: look either way.
                            pool.ready.wait_for(&mut queue, lane_borrow::poll());
                            if queue.len() == 0
                                && let Some(job) = MutexGuard::unlocked(&mut queue, || borrow(lane))
                            {
                                borrowed_last = true;
                                break (job, None);
                            }
                        }
                    };
                    let (job, permit) = job;
                    if let Some(permit) = permit {
                        super::giant_permit::reserve(permit);
                    }
                    maybe_pace_compile(lane);
                    let _active = ActiveGuard::enter(track_fg);
                    let _busy = lane_borrow::Busy::enter(lane, n);
                    // A pipeline build must finish its own slot even when it panics.
                    // Run the completion outside the unwind so a worker survives and
                    // queued pipelines are not stranded behind a permanently empty slot.
                    let mut job = Some(job);
                    let complete = AssertUnwindSafe(|| job.take().expect("pipeline job")());
                    let _ = catch_unwind(complete).inspect_err(|_| {
                        tracing::warn!("an asynchronous pipeline build panicked");
                    });
                    debug_assert!(job.is_none());
                    super::giant_permit::release_reserved();
                }
            });
    }
    pool
}
