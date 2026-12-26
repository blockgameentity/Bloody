//! The poll of held fences: a title may move a fence or a label by writing its memory, which no call
//! tells us about, so while a queue is held its fences are read.
//!
//! w195: 3,418 of 6,679 holds ended by the 1 ms poll, and the poll ran on the release worker, which
//! is also the thread that issues the backlog: while it sat in a submission's slot wait (12.8 ms/frame,
//! up to tens of ms) no hold was read at all, so a hold that ended meanwhile was noticed only after the
//! submission it waited behind was issued. `VICTORY_XQUEUE_POLL_THREAD` (default on, `=0` = the worker
//! polls, 1 ms) moves the poll to its own thread (`xqueue-poll`) at `VICTORY_XQUEUE_POLL_US` (default
//! 250 us): a hold is read every 250 us whatever the worker is doing, and the worker is woken the
//! moment one ends.

use super::*;

/// `VICTORY_XQUEUE_POLL_THREAD` (default on).
#[inline]
pub(super) fn thread_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_thread_on(&ON),
    }
}

#[cold]
fn init_thread_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_XQUEUE_POLL_THREAD").is_ok_and(|v| v.trim() == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_XQUEUE_POLL_US` (default 250, 20..=5000): the poller's period.
#[inline]
pub(super) fn period() -> Duration {
    static US: AtomicU64 = AtomicU64::new(0);
    let us = US.load(Relaxed);
    Duration::from_micros(if us != 0 { us } else { init_period(&US) })
}

#[cold]
fn init_period(slot: &AtomicU64) -> u64 {
    let us = std::env::var("VICTORY_XQUEUE_POLL_US")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(250, |v| v.clamp(20, 5000));
    slot.store(us, Relaxed);
    us
}

impl<P: Send + 'static> Live<P> {
    /// Starts the poll thread (once), with [`thread_on`].
    pub(super) fn start_poller(&'static self) {
        self.poller_started.call_once(|| {
            let spawned = std::thread::Builder::new().name("xqueue-poll".into()).spawn(move || self.poller(period()));
            if let Err(why) = spawned {
                tracing::error!(%why, "xqueue: no poll thread; held fences are not read");
            }
        });
    }

    /// The poll thread: parked while nothing is held; while a queue is held, reads every held fence
    /// each `every` and wakes the release worker when a hold ended.
    fn poller(&'static self, every: Duration) {
        let mut st = self.st();
        loop {
            if !st.model.has_holds() {
                let shrink = st.model.shrink_enabled();
                st.clocks.idle(shrink);
                st.poll_waiters += 1;
                self.poll_wake.wait(&mut st);
                st.poll_waiters -= 1;
                continue;
            }
            MutexGuard::unlocked(&mut st, || std::thread::sleep(every));
            if !st.model.has_holds() {
                continue;
            }
            let before = HOLDING.load(Relaxed);
            let space_may_open = self.poll(&mut st);
            if space_may_open && st.space_waiters > 0 {
                self.space.notify_all();
            }
            let fast = fast_wake_on();
            let should_wake = if fast {
                st.model.has_ready() && st.wake_waiters > 0
            } else {
                HOLDING.load(Relaxed) < before
            };
            if should_wake {
                self.wake.notify_one();
            }
        }
    }

    /// Reads every held fence (outside the lock) and ends the holds it can.
    /// Answers whether a hold was force-released (possibly freeing waiting state).
    pub(super) fn poll(&self, st: &mut MutexGuard<'_, State<P>>) -> bool {
        let holds: smallvec::SmallVec<[_; 8]> =
            st.model.holds().into_iter().map(|(q, f, v)| (q, f, v, st.model.hold_id(q))).collect();
        let read_at = Instant::now();
        let read: smallvec::SmallVec<[hold_clock::Read; 8]> = MutexGuard::unlocked(st, || {
            holds
                .into_iter()
                .map(|(queue, fence, value, hold)| {
                    let now = crate::list::label_value(fence).or_else(|| crate::fence::value_if_live(fence));
                    hold_clock::Read { queue, fence, value, hold, now }
                })
                .collect()
        });
        let judge = hold_clock::Judge {
            read_at,
            now: Instant::now(),
            limit: hold_limit(),
            per_hold: hold_clock::per_hold_on(),
            precise: self.precise,
        };
        let forced = st.settle(&read, judge);
        self.publish(st);
        forced
    }
}
