//! `VICTORY_COMPUTE_BIND_WAIT_MS=<ms>` (default 400, 0 = never, at most 2000): a title bind of a compute pipeline that is not made yet
//! waits for it on the recording thread instead of recording no pipeline.
//!
//! A dispatch recorded with no pipeline is lost. A draw or dispatch that every frame repeats recovers a frame later; one the title makes
//! once does not. w288: `CS_ComputeBlendshapeMappings` runs once per head; it had been cold-evicted, its reload took 7 ms, that one
//! dispatch was dropped and the head kept an all-ones map for the rest of the scene (the "slab" heads). `CS_InitSimBuffer` (hair) is
//! another such program. On the console a pipeline that exists can be used.
//!
//! The thread is one of the title's job threads, and a hang watchdog (`+0x23cf683`, 30 s) is on the other side. Hence the bounds: a
//! pipeline that outlived the limit once is not waited for again, and once [`BUDGET`] went into waits that failed (a cold cache:
//! real compiles of seconds each) no bind waits any more. With a warm cache every reload fits (w288: 65 compute waits, 7-376 ms).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

const DEFAULT_MS: u64 = 400;
const MOST_MS: u64 = 2_000;
/// Time all waits of a run may lose to pipelines that did not come in time.
const BUDGET: Duration = Duration::from_secs(4);

/// Leaf wakeup signal shared by all `bind_wait` waiters; `WAITERS` skips locking when nobody waits.
struct ReadySignal {
    lock: Mutex<()>,
    cv: Condvar,
    waiters: AtomicUsize,
}

static READY: ReadySignal = ReadySignal {
    lock: Mutex::new(()),
    cv: Condvar::new(),
    waiters: AtomicUsize::new(0),
};

struct WaiterGuard;

impl WaiterGuard {
    #[inline]
    fn enter() -> Self {
        READY.waiters.fetch_add(1, SeqCst);
        Self
    }
}

impl Drop for WaiterGuard {
    #[inline]
    fn drop(&mut self) {
        READY.waiters.fetch_sub(1, Relaxed);
    }
}

/// Wakes any thread blocked in [`wait`], [`wait_drawn`], or [`wait_baked`].
/// Must be called after publishing the slot's finished/stopped state with `Release` ordering.
#[inline]
pub(super) fn notify_ready() {
    fence(SeqCst);
    if READY.waiters.load(SeqCst) == 0 {
        return;
    }
    let _guard = READY.lock.lock();
    READY.cv.notify_all();
}

/// Whether a draw with these programs is one the title makes once: `*_BakeDecorations*` and `PS_DecorationBlend_*` paint badges, name plates
/// and tattoos into a character's textures (w290: five late pipelines of it, 1-14 ms each, one bind each). Such a graphics bind waits as a
/// compute bind does, and its submission waits again ([`wait_baked`]).
pub(super) fn drawn_once<'a>(hashes: impl Iterator<Item = &'a str>) -> bool {
    crate::list::bake::among(hashes).is_some()
}

/// The switch.
pub(crate) fn limit() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        crate::counters::register_provider(fields);
        parse(std::env::var("VICTORY_COMPUTE_BIND_WAIT_MS").ok().as_deref())
    }))
}

fn parse(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_MS).min(MOST_MS)
}

/// What the waits of a run came to.
#[derive(Default)]
pub(super) struct Tally {
    made: AtomicU64,
    made_us: AtomicU64,
    late: AtomicU64,
    late_us: AtomicU64,
    longest_us: AtomicU64,
}

impl Tally {
    const fn new() -> Tally {
        Tally {
            made: AtomicU64::new(0),
            made_us: AtomicU64::new(0),
            late: AtomicU64::new(0),
            late_us: AtomicU64::new(0),
            longest_us: AtomicU64::new(0),
        }
    }
}

static TALLY: Tally = Tally::new();
/// Of submissions for draws made once: a cold cache's graphics compiles do not use the compute binds' budget up.
static DRAWN: Tally = Tally::new();
/// Of submissions for the bakes known by name: neither a bind that waited in vain nor the other draws' waits end theirs.
static BAKED: Tally = Tally::new();

fn fields(out: &mut Vec<(String, u64)>) {
    for (of, t) in [("compute_bind_wait", &TALLY), ("once_draw_wait", &DRAWN), ("bake_draw_wait", &BAKED)] {
        for (name, v) in [("made", &t.made), ("made_us", &t.made_us), ("late", &t.late), ("late_us", &t.late_us), ("longest_us", &t.longest_us)] {
            out.push((format!("{of}.{name}"), v.load(Relaxed)));
        }
    }
}

/// Waits until `ready` or `limit`; whether it became ready. `late` = the pipeline's own "outlived a wait" flag.
pub(super) fn wait(hash: &str, limit: Duration, late: &AtomicBool, ready: impl Fn() -> bool) -> bool {
    wait_in(&TALLY, hash, limit, late, ready)
}

/// [`wait`] of a submission, for a draw made once (`once_draw`).
pub(super) fn wait_drawn(hash: &str, limit: Duration, late: &AtomicBool, ready: impl Fn() -> bool) -> bool {
    wait_in(&DRAWN, hash, limit, late, ready)
}

/// [`wait`] of a submission, for a bake: whatever its bind waited before.
pub(super) fn wait_baked(hash: &str, limit: Duration, ready: impl Fn() -> bool) -> bool {
    wait_in(&BAKED, hash, limit, &AtomicBool::new(false), ready)
}

fn wait_in(tally: &Tally, hash: &str, limit: Duration, late: &AtomicBool, ready: impl Fn() -> bool) -> bool {
    if limit.is_zero() || late.load(Acquire) || tally.late_us.load(Relaxed) >= BUDGET.as_micros() as u64 {
        return ready();
    }
    let began = Instant::now();
    let mut done = ready();
    if !done {
        let deadline = began + limit;
        let mut guard = READY.lock.lock();
        let _waiter = WaiterGuard::enter();
        loop {
            done = ready();
            if done || late.load(Acquire) {
                break;
            }
            if READY.cv.wait_until(&mut guard, deadline).timed_out() {
                done = ready();
                break;
            }
        }
    }
    let us = began.elapsed().as_micros() as u64;
    let (count, total) = if done { (&tally.made, &tally.made_us) } else { (&tally.late, &tally.late_us) };
    let n = count.fetch_add(1, Relaxed) + 1;
    total.fetch_add(us, Relaxed);
    tally.longest_us.fetch_max(us, Relaxed);
    if !done {
        late.store(true, Release);
        notify_ready();
    }
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(hash, made = done, us, n, "a bind waited for its pipeline");
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_has_a_default_and_a_cap() {
        assert_eq!(parse(None), DEFAULT_MS);
        assert_eq!(parse(Some("junk")), DEFAULT_MS);
        assert_eq!(parse(Some(" 0 ")), 0);
        assert_eq!(parse(Some("99999")), MOST_MS);
    }

    #[test]
    fn a_bake_waits_at_its_submission_although_its_bind_waited_in_vain() {
        let _serial = crate::test_serial::lock();
        let (late, ready) = (AtomicBool::new(true), std::sync::Arc::new(AtomicBool::new(false)));
        let r = std::sync::Arc::clone(&ready);
        DRAWN.late_us.store(BUDGET.as_micros() as u64, Relaxed);
        assert!(!wait_drawn("aa", Duration::from_secs(5), &late, || ready.load(Acquire)), "the old wait answers at once");
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            r.store(true, Release);
            notify_ready();
        });
        assert!(wait_baked("aa", Duration::from_secs(5), || ready.load(Acquire)));
        t.join().unwrap();
        DRAWN.late_us.store(0, Relaxed);
    }

    #[test]
    fn a_pipeline_that_arrives_is_waited_for() {
        let (t, late, ready) = (Tally::default(), AtomicBool::new(false), std::sync::Arc::new(AtomicBool::new(false)));
        let r = std::sync::Arc::clone(&ready);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            r.store(true, Release);
            notify_ready();
        });
        let began = Instant::now();
        assert!(wait_in(&t, "aa", Duration::from_secs(5), &late, || ready.load(Acquire)));
        assert!(began.elapsed() < Duration::from_secs(2), "condvar wakeup must beat timeout");
        worker.join().unwrap();
        assert_eq!((t.made.load(Relaxed), t.late.load(Relaxed), late.load(Relaxed)), (1, 0, false));
    }

    #[test]
    fn notify_ready_wakes_waiter_without_polling_delay() {
        let (t, late, ready) = (Tally::default(), AtomicBool::new(false), std::sync::Arc::new(AtomicBool::new(false)));
        let r = std::sync::Arc::clone(&ready);
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s = std::sync::Arc::clone(&started);
        let worker = std::thread::spawn(move || {
            while !s.load(Acquire) || READY.waiters.load(Relaxed) == 0 {
                std::thread::yield_now();
            }
            r.store(true, Release);
            notify_ready();
        });
        let began = Instant::now();
        let ok = wait_in(&t, "aa", Duration::from_secs(5), &late, || {
            started.store(true, Release);
            ready.load(Acquire)
        });
        assert!(ok, "waiter must observe notified ready state");
        assert!(began.elapsed() < Duration::from_secs(2), "must wake promptly on notify_ready");
        worker.join().unwrap();
    }

    #[test]
    fn one_that_does_not_is_waited_for_once() {
        let (t, late) = (Tally::default(), AtomicBool::new(false));
        let began = Instant::now();
        assert!(!wait_in(&t, "aa", Duration::from_millis(5), &late, || false));
        assert!(began.elapsed() >= Duration::from_millis(5));
        assert!(late.load(Relaxed));
        assert!(!wait_in(&t, "aa", Duration::from_secs(60), &late, || false), "answers at once");
        assert_eq!(t.late.load(Relaxed), 1);
    }

    #[test]
    fn a_cold_cache_uses_the_budget_up_and_then_nothing_waits() {
        let t = Tally::default();
        t.late_us.store(BUDGET.as_micros() as u64, Relaxed);
        assert!(!wait_in(&t, "aa", Duration::from_secs(60), &AtomicBool::new(false), || false));
        assert_eq!(t.late.load(Relaxed), 0);
        assert!(!wait_in(&Tally::default(), "aa", Duration::ZERO, &AtomicBool::new(false), || false));
    }
}
