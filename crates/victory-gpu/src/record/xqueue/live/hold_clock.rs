//! How old a hold is: the clock behind the hold limit (`VICTORY_QUEUE_HOLD_MAX_MS`).
//!
//! The age used to be kept per *queue* and dropped only when a poll found the queue not held. A title queue
//! waits several times a frame, so a hold that ended and the next one that began between two polls shared one
//! age: a run of short holds added up to 2 s and the hold open at that moment was ended without its fence,
//! out of order (w316..w325: 3-21 a run, frames presented all the while). Now every hold has a clock of its
//! own, told apart by the model's hold number ([`Model::hold_id`]; a fence and value alone could repeat).
//! `VICTORY_QUEUE_HOLD_CLOCK=0` = the old age per queue.
//!
//! Two more things the poll must not do, both after a poll that was itself late: end a hold that is not the
//! one it read (the fences are read without the lock), and judge a hold by a value read before the limit.
//!
//! Counters: `xqueue.hold_timeout_real` (one hold outlived the limit, ended) and `xqueue.hold_timeout_false`
//! (the old age passed the limit though the queue moved on: left alone, or ended with `=0`).

use super::*;

static TIMEOUT_REAL: AtomicU64 = AtomicU64::new(0);
static TIMEOUT_FALSE: AtomicU64 = AtomicU64::new(0);
/// The longest a poll took to read the held fences and get the lock back (a late poll).
static POLL_READ_MAX_US: AtomicU64 = AtomicU64::new(0);

const SHRINK_CAP: usize = 64;
const KEEP: usize = 8;

/// `VICTORY_QUEUE_HOLD_CLOCK` (default on, `=0` = one age per queue).
#[inline]
pub(super) fn per_hold_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_default_on(&ON, "VICTORY_QUEUE_HOLD_CLOCK"),
    }
}

pub(super) fn counts() -> [(&'static str, u64); 3] {
    [
        ("hold_timeout_real", TIMEOUT_REAL.load(Relaxed)),
        ("hold_timeout_false", TIMEOUT_FALSE.load(Relaxed)),
        ("poll_read_max_us", POLL_READ_MAX_US.load(Relaxed)),
    ]
}

#[derive(Clone, Copy)]
struct Clock {
    /// Since when polls have found the queue held, whatever by (the old age).
    queue: Instant,
    /// The hold seen last and when it was first seen.
    hold: Option<(u64, Instant)>,
}

/// The clocks of the held queues.
#[derive(Default)]
pub(super) struct Clocks(FxHashMap<QueueId, Clock>);

impl Clocks {
    /// `queue` is held by hold number `hold` (`None`: busy, no hold of its own yet) at `now`: starts the
    /// clocks that are not running. Answers since when the queue and this hold are held.
    pub(super) fn see(&mut self, queue: QueueId, hold: Option<u64>, now: Instant) -> (Instant, Instant) {
        let c = self.0.entry(queue).or_insert(Clock { queue: now, hold: None });
        if let Some(id) = hold
            && c.hold.is_none_or(|(was, _)| was != id)
        {
            c.hold = Some((id, now));
        }
        (c.queue, c.hold.map_or(now, |h| h.1))
    }

    fn restart_queue(&mut self, queue: QueueId, now: Instant) {
        if let Some(c) = self.0.get_mut(&queue) {
            c.queue = now;
        }
    }

    pub(super) fn forget(&mut self, queue: QueueId) {
        self.0.remove(&queue);
    }

    /// Nothing is held.
    pub(super) fn idle(&mut self, shrink: bool) {
        self.0.clear();
        if shrink && self.0.capacity() > SHRINK_CAP {
            self.0.shrink_to(KEEP);
        }
    }
}

/// A hold and what its fence held when it was read (`None`: the fence is gone).
pub(super) struct Read {
    pub queue: QueueId,
    pub fence: FenceId,
    pub value: u64,
    /// The model's number of the hold.
    pub hold: Option<u64>,
    pub now: Option<u64>,
}

/// When a poll read and judged, and by what.
#[derive(Clone, Copy)]
pub(super) struct Judge {
    /// Before the first fence was read.
    pub read_at: Instant,
    /// With the lock back.
    pub now: Instant,
    pub limit: Duration,
    /// `VICTORY_QUEUE_HOLD_CLOCK`.
    pub per_hold: bool,
    /// `VICTORY_LABEL_POINTS`.
    pub precise: bool,
}

impl<P> State<P> {
    /// Ends the holds the values `read` meet, those whose fence is gone and those past the limit.
    /// Answers whether one was ended without its fence.
    pub(super) fn settle(&mut self, read: &[Read], j: Judge) -> bool {
        POLL_READ_MAX_US.fetch_max(j.now.saturating_duration_since(j.read_at).as_micros() as u64, Relaxed);
        let mut forced = false;
        for r in read {
            // The hold may have ended, and another begun, while the fences were read.
            let held = self.model.hold_id(r.queue);
            let same = held.is_some() && held == r.hold;
            let (queue_since, hold_since) = self.clocks.see(r.queue, held, j.now);
            let queue_age = j.now.saturating_duration_since(queue_since);
            let age = if j.per_hold { j.now.saturating_duration_since(hold_since) } else { queue_age };
            MAX_HOLD_US.fetch_max(age.as_micros() as u64, Relaxed);
            let Some(cur) = r.now else {
                if same || !j.per_hold {
                    forced |= self.model.force_release(r.queue);
                    tracing::warn!(fence = r.fence, value = r.value, "xqueue: a held queue's fence was released; the hold ends");
                }
                continue;
            };
            if cur >= r.value {
                if !(j.precise && labels::unattributed(r.fence)) && self.model.cpu_reached(r.fence, cur) > 0 {
                    POLL_RESOLVED.fetch_add(1, Relaxed);
                    POLL_AGE_US.fetch_add(age.as_micros() as u64, Relaxed);
                    released_now();
                }
                continue;
            }
            let past = |since: Instant, at: Instant| at.saturating_duration_since(since) > j.limit;
            // Nothing moved this queue for the limit, or it moved on and only the old age says otherwise.
            let outlived = same && past(hold_since, j.now);
            let old = held.is_some() && past(queue_since, j.now);
            if old && !outlived {
                TIMEOUT_FALSE.fetch_add(1, Relaxed);
                // Counted once: the old rule ended the hold here and began a new age.
                self.clocks.restart_queue(r.queue, j.now);
            }
            // A value read before the limit may be out of date by now: the next poll reads it again.
            let end = if j.per_hold { outlived && past(hold_since, j.read_at) } else { old };
            if end {
                TIMEOUT_REAL.fetch_add(u64::from(outlived), Relaxed);
                forced |= self.model.force_release(r.queue);
                tracing::warn!(
                    fence = r.fence, value = r.value, now = cur, held_ms = age.as_millis() as u64, real = outlived,
                    "xqueue: a hold outlived its limit; the queue runs on out of order"
                );
            }
        }
        let State { model, clocks, .. } = self;
        clocks.0.retain(|&q, _| model.is_held(q));
        forced
    }
}

#[cfg(test)]
#[path = "hold_clock_tests.rs"]
mod tests;
