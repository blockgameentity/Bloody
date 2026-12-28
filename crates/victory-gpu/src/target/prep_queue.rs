//! The queue between the title's descriptor calls and the `tex-prep-N` workers, and who wakes whom.
//!
//! A worker looks at a slot in well under a microsecond and the title writes the next one some ten microseconds
//! later, so the workers slept between nearly every two writes and each write paid a futex wake: 0.6 % of the
//! running samples of the job threads in w400, about 40 % of the descriptor hooks' whole time. With
//! `VICTORY_TEX_PREP_LINGER` (default on, `=0` = a wake a write; runtime, flippable) a worker that finds the queue
//! empty holds the *watch* for [`LINGER`] more: it looks again every [`LOOK_EVERY`] by itself, and a write that finds
//! a watch held only queues. What is queued, its order and that each slot is looked at once are as before; a slot is
//! picked up at most [`LOOK_EVERY`] later.
//!
//! No slot is left lying: the watch is taken and given up under the queue's lock, and its holder looks at the queue
//! again before it gives it up to sleep. Before anything slow (making an image) it hands the watch over
//! ([`Queue::hand_over`]), so the other worker goes on meanwhile and writes wake again if there is none.
//!
//! Past `cap` the oldest slots are dropped: their textures are made at the first stamp, on the title's thread. With
//! `VICTORY_TEX_PREP_SMOOTH=1` ([`Queue::put_all`]) they are set aside instead, each once however often it was
//! written, and looked at when nothing newer waits. So the queue is bounded by the slots of the heap, not by a number.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;

/// How long after the last slot a worker keeps the watch: longer than a frame, so a running scene never lets go.
const LINGER: Duration = Duration::from_millis(100);
/// How often the watch looks. A publish comes at most every 2 ms (`heap_roots`).
const LOOK_EVERY: Duration = Duration::from_micros(250);

/// Descriptor slots to look at, newest last, at most `cap` (the oldest go, or are set aside).
#[derive(Default)]
pub(super) struct Slots {
    order: VecDeque<u64>,
    cap: usize,
    /// Set aside, newest last, each once.
    aside: Vec<u64>,
    is_aside: Option<FxHashSet<u64>>,
}

impl Slots {
    pub(super) const fn new(cap: usize) -> Slots {
        Slots { order: VecDeque::new(), cap, aside: Vec::new(), is_aside: None }
    }

    /// Queues `slot`; answers how many old ones were dropped for it, or set aside (`keep`).
    pub(super) fn push(&mut self, slot: u64, keep: bool) -> u64 {
        if self.order.back() == Some(&slot) {
            return 0;
        }
        self.order.push_back(slot);
        let mut dropped = 0;
        while self.order.len() > self.cap {
            let old = self.order.pop_front();
            if let Some(old) = old.filter(|_| keep)
                && self.is_aside.get_or_insert_default().insert(old)
            {
                self.aside.push(old);
            }
            dropped += 1;
        }
        dropped
    }

    /// The newest slot: the descriptor most likely to be stamped next.
    pub(super) fn pop(&mut self) -> Option<u64> {
        self.order.pop_back().or_else(|| {
            let slot = self.aside.pop()?;
            self.is_aside.as_mut()?.remove(&slot);
            Some(slot)
        })
    }

    fn len(&self) -> usize {
        self.order.len() + self.aside.len()
    }
}

struct State {
    slots: Slots,
    /// A worker holds the watch: it looks at the queue again without being woken.
    watched: bool,
}

pub(super) struct Queue {
    state: Mutex<State>,
    wake: Condvar,
}

/// What a worker keeps between two slots; gives the watch back when dropped (a worker that panics).
pub(super) struct Worker<'a> {
    queue: &'a Queue,
    watching: bool,
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        self.queue.hand_over(self);
    }
}

impl Queue {
    pub(super) const fn new(cap: usize) -> Queue {
        Queue { state: Mutex::new(State { slots: Slots::new(cap), watched: false }), wake: Condvar::new() }
    }

    pub(super) fn worker(&self) -> Worker<'_> {
        Worker { queue: self, watching: false }
    }

    pub(super) fn len(&self) -> usize {
        self.state.lock().slots.len()
    }

    /// Queues `slots`; how many old ones were dropped, and whether nobody will look without a [`Self::wake`].
    pub(super) fn put(&self, slots: &[u64]) -> (u64, bool) {
        self.put_with(slots, false)
    }

    /// [`Self::put`] that loses none: how many old ones were set aside.
    pub(super) fn put_all(&self, slots: &[u64]) -> (u64, bool) {
        self.put_with(slots, true)
    }

    fn put_with(&self, slots: &[u64], keep: bool) -> (u64, bool) {
        let mut state = self.state.lock();
        let gone = slots.iter().map(|&slot| state.slots.push(slot, keep)).sum();
        (gone, !state.watched)
    }

    pub(super) fn wake(&self) {
        self.wake.notify_one();
    }

    /// The newest slot, waiting for one. `linger` is asked at every look (the switch may be flipped).
    pub(super) fn take(&self, me: &mut Worker<'_>, linger: impl Fn() -> bool) -> u64 {
        let mut state = self.state.lock();
        let mut idle_since = None;
        loop {
            let lingers = linger();
            let may_watch = lingers && (me.watching || !state.watched);
            if let Some(slot) = state.slots.pop() {
                if may_watch {
                    (state.watched, me.watching) = (true, true);
                }
                return slot;
            }
            if may_watch && idle_since.get_or_insert_with(Instant::now).elapsed() < LINGER {
                (state.watched, me.watching) = (true, true);
                self.wake.wait_for(&mut state, LOOK_EVERY);
                continue;
            }
            if me.watching {
                (state.watched, me.watching) = (false, false);
            }
            self.wake.wait(&mut state);
            idle_since = None;
        }
    }

    /// `me` is about to be busy for long: another worker, or the next write's wake, takes over.
    pub(super) fn hand_over(&self, me: &mut Worker<'_>) {
        if !me.watching {
            return;
        }
        let mut state = self.state.lock();
        (state.watched, me.watching) = (false, false);
        let left = state.slots.len() != 0;
        drop(state);
        if left {
            self.wake();
        }
    }

    #[cfg(test)]
    pub(super) fn watched(&self) -> bool {
        self.state.lock().watched
    }
}

#[cfg(test)]
#[path = "prep_queue_tests.rs"]
mod tests;
