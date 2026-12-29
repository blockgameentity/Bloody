//! Flat combining for detile submissions (`VICTORY_DETILE_BATCH=1`). Device-free.
//!
//! Workers record their own command buffers, then call [`Combiner::submit`]
//! with the finished item. The first caller to find no leader becomes it,
//! takes everything queued, submits the lot as one batch under one new
//! timeline value and hands that value to every member; the others sleep until
//! their batch was *submitted* (not completed: the GPU's own queue order then
//! covers the texture, exactly as the one-submit-per-texture path did).
//! Leadership ends when the leader's own item is done, so one worker is never
//! stuck serving the others forever.
//!
//! A failed batch fails each of its members (they fall back to the CPU path and
//! never wait on the value, which is not consumed). `shutdown` fails what is
//! queued and everything after.

use std::collections::{HashMap, VecDeque};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use super::fast;

const DEFAULT_COALESCE_US: u64 = 50;
const COALESCE_TARGET: usize = 24;

static ACTIVE_PRODUCERS: AtomicUsize = AtomicUsize::new(0);

/// `VICTORY_DETILE_COALESCE_US` (default 50, 0 = no dwell / immediate submit, clamped to 0..=5000).
#[inline]
fn coalesce_window() -> Duration {
    static US: AtomicU64 = AtomicU64::new(u64::MAX);
    let cached = US.load(Relaxed);
    let us = if cached != u64::MAX {
        cached
    } else {
        init_coalesce_us(&US)
    };
    Duration::from_micros(us)
}

#[cold]
fn init_coalesce_us(slot: &AtomicU64) -> u64 {
    let us = coalesce_us_with(std::env::var("VICTORY_DETILE_COALESCE_US").ok().as_deref());
    slot.store(us, Relaxed);
    us
}

fn coalesce_us_with(val: Option<&str>) -> u64 {
    match val.map(str::trim) {
        Some("0" | "off" | "false") => 0,
        Some(v) => v.parse::<u64>().map_or(DEFAULT_COALESCE_US, |n| n.min(5000)),
        None => DEFAULT_COALESCE_US,
    }
}

/// Marks the calling thread as an active detile producer so the combiner briefly
/// coalesces submissions across concurrent `tex-make` workers (0 us dwell when <= 1).
pub struct ProducerGuard(());

impl ProducerGuard {
    pub fn enter() -> Self {
        ACTIVE_PRODUCERS.fetch_add(1, Relaxed);
        Self(())
    }
}

impl Drop for ProducerGuard {
    fn drop(&mut self) {
        ACTIVE_PRODUCERS.fetch_sub(1, Relaxed);
    }
}

/// What the leader calls to submit one batch signalling `value`.
pub(super) trait Submitter<I> {
    fn submit(&self, items: &[I], value: u64) -> Result<(), String>;
}

struct State<I> {
    // Each non-empty submit_many appends its items to `queue` and its
    // `(ticket, item_count)` span to `spans` under the lock, preserving exact
    // FIFO order whether drained wholly (legacy) or capped (`VICTORY_PUBLISH_DETILE_FAST`).
    queue: Vec<I>,
    spans: VecDeque<(u64, usize)>,
    leader: bool,
    collecting: bool,
    done: HashMap<u64, Result<u64, String>>,
    next_ticket: u64,
    next_value: u64,
    shutdown: bool,
}

pub(super) struct Combiner<I> {
    st: Mutex<State<I>>,
    cv: Condvar,
    batches: AtomicU64,
    items: AtomicU64,
}

impl<I> Combiner<I> {
    pub(super) fn new() -> Self {
        Combiner {
            st: Mutex::new(State {
                queue: Vec::new(),
                spans: VecDeque::new(),
                leader: false,
                collecting: false,
                done: HashMap::new(),
                next_ticket: 0,
                next_value: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
            batches: AtomicU64::new(0),
            items: AtomicU64::new(0),
        }
    }

    /// `(batches submitted, items in them)`.
    #[allow(dead_code)]
    pub(super) fn stats(&self) -> (u64, u64) {
        (self.batches.load(Relaxed), self.items.load(Relaxed))
    }

    /// Continues the value sequence above `floor` (a timeline already used).
    #[allow(dead_code)] // for a timeline recreated above old values; tested
    pub(super) fn start_values_above(&self, floor: u64) {
        let mut g = self.st.lock();
        g.next_value = g.next_value.max(floor);
    }

    /// Fails everything queued and every later `submit`.
    #[allow(dead_code)] // the process ends with its workers; tested
    pub(super) fn shutdown(&self) {
        let mut g = self.st.lock();
        g.shutdown = true;
        g.queue.clear();
        let spans = std::mem::take(&mut g.spans);
        for (t, _) in spans {
            g.done.insert(t, Err("detile combiner shut down".to_owned()));
        }
        self.cv.notify_all();
    }

    /// Queues `item`, returns the timeline value its batch signals.
    pub(super) fn submit<S: Submitter<I>>(&self, sub: &S, item: I) -> Result<u64, String> {
        let cap = fast::enabled().then_some(fast::FAST_MAX_COMBINE_ITEMS);
        self.submit_many_capped(sub, std::iter::once(item), cap)
    }

    /// Queues all `items` atomically into one queue pass, coalescing briefly
    /// when multiple workers are active, and returns the signalled timeline value.
    #[allow(dead_code)]
    pub(super) fn submit_many<S: Submitter<I>>(
        &self,
        sub: &S,
        items: impl IntoIterator<Item = I>,
    ) -> Result<u64, String> {
        let cap = fast::enabled().then_some(fast::FAST_MAX_COMBINE_ITEMS);
        self.submit_many_capped(sub, items, cap)
    }

    /// Like [`Self::submit_many`] with an explicit per-`submit` item cap (`None` = drain all).
    pub(super) fn submit_many_capped<S: Submitter<I>>(
        &self,
        sub: &S,
        items: impl IntoIterator<Item = I>,
        cap: Option<usize>,
    ) -> Result<u64, String> {
        let mut iter = items.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(0);
        }
        let mut g = self.st.lock();
        if g.shutdown {
            return Err("detile combiner shut down".to_owned());
        }
        let ticket = g.next_ticket;
        g.next_ticket += 1;
        let before = g.queue.len();
        g.queue.extend(iter);
        let added = g.queue.len() - before;
        g.spans.push_back((ticket, added));
        let wake_target = cap.map_or(COALESCE_TARGET, |c| c.min(COALESCE_TARGET));
        if g.queue.len() >= wake_target && (g.collecting || g.leader) {
            self.cv.notify_all();
        }
        loop {
            if let Some(r) = g.done.remove(&ticket) {
                return r;
            }
            if g.leader || g.collecting {
                self.cv.wait(&mut g);
                continue;
            }
            let window = coalesce_window();
            if !window.is_zero()
                && ACTIVE_PRODUCERS.load(Relaxed) > 1
                && g.queue.len() < wake_target
                && !g.shutdown
            {
                g.collecting = true;
                let deadline = std::time::Instant::now() + window;
                while !g.shutdown && g.queue.len() < wake_target {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    self.cv.wait_for(&mut g, rem);
                }
                g.collecting = false;
                if g.shutdown {
                    g.done.remove(&ticket);
                    self.cv.notify_all();
                    return Err("detile combiner shut down".to_owned());
                }
            }
            g.leader = true;
            while !g.done.contains_key(&ticket) {
                let (mut batch_items, tickets, capped_more) = take_batch(&mut g, cap);
                if batch_items.is_empty() {
                    break;
                }
                if capped_more {
                    fast::record_flush_capped();
                }
                let value = g.next_value + 1;
                let res = parking_lot::MutexGuard::unlocked(&mut g, || {
                    std::panic::catch_unwind(AssertUnwindSafe(|| sub.submit(&batch_items, value)))
                        .unwrap_or_else(|_| Err("detile batch submit panicked".to_owned()))
                });
                if res.is_ok() {
                    g.next_value = value;
                    self.batches.fetch_add(1, Relaxed);
                    self.items.fetch_add(batch_items.len() as u64, Relaxed);
                }
                if g.queue.is_empty() {
                    batch_items.clear();
                    g.queue = batch_items;
                }
                for t in tickets {
                    g.done.insert(t, res.clone().map(|()| value));
                }
                self.cv.notify_all();
            }
            g.leader = false;
            // Hand leadership to a sleeper if work is still queued.
            self.cv.notify_all();
        }
    }
}

/// Takes either the whole queue (`cap == None`) or a FIFO prefix of complete
/// ticket spans holding at most `max_items` items (always at least one span).
fn take_batch<I>(g: &mut State<I>, cap: Option<usize>) -> (Vec<I>, Vec<u64>, bool) {
    let Some(max_items) = cap.filter(|&c| c > 0 && g.queue.len() > c) else {
        let items = std::mem::take(&mut g.queue);
        let tickets = g.spans.drain(..).map(|(t, _)| t).collect();
        return (items, tickets, false);
    };
    let mut take_items = 0usize;
    let mut tickets = Vec::new();
    while let Some(&(t, n)) = g.spans.front() {
        if !tickets.is_empty() && take_items + n > max_items {
            break;
        }
        g.spans.pop_front();
        tickets.push(t);
        take_items += n;
    }
    let items: Vec<I> = g.queue.drain(..take_items).collect();
    let capped_more = !g.queue.is_empty();
    (items, tickets, capped_more)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Default)]
    struct Fake {
        log: Mutex<Vec<(Vec<u32>, u64)>>,
        fail_on: Mutex<Option<u32>>,
        panic_on: Option<u32>,
        gate: Option<std::sync::Barrier>,
    }

    impl Submitter<u32> for Fake {
        fn submit(&self, items: &[u32], value: u64) -> Result<(), String> {
            if let Some(g) = &self.gate {
                g.wait();
            }
            if self.panic_on.is_some_and(|p| items.contains(&p)) {
                panic!("boom");
            }
            if let Some(f) = *self.fail_on.lock()
                && items.contains(&f)
            {
                return Err("rejected".to_owned());
            }
            self.log.lock().push((items.to_vec(), value));
            Ok(())
        }
    }

    #[test]
    fn lone_submit_is_its_own_batch_with_increasing_values() {
        let c = Combiner::new();
        let f = Fake::default();
        assert_eq!(c.submit(&f, 1), Ok(1));
        assert_eq!(c.submit(&f, 2), Ok(2));
        assert_eq!(c.stats(), (2, 2));
        assert_eq!(*f.log.lock(), vec![(vec![1], 1), (vec![2], 2)]);
    }

    #[test]
    fn concurrent_items_share_batches_and_every_item_is_submitted_once() {
        let c = Arc::new(Combiner::new());
        let f = Arc::new(Fake::default());
        let n = 32u32;
        let hs: Vec<_> = (0..n)
            .map(|i| {
                let (c, f) = (c.clone(), f.clone());
                std::thread::spawn(move || (i, c.submit(&*f, i).unwrap()))
            })
            .collect();
        let res: Vec<(u32, u64)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let log = f.log.lock();
        assert!(log.windows(2).all(|w| w[0].1 < w[1].1), "values increase");
        let mut seen = 0;
        for (items, value) in log.iter() {
            for i in items {
                seen += 1;
                assert_eq!(res.iter().find(|r| r.0 == *i).unwrap().1, *value);
            }
        }
        assert_eq!(seen, n);
        assert_eq!(c.stats().1, u64::from(n));
    }

    #[test]
    fn items_queued_during_a_submit_ride_together_in_the_next_batch() {
        let c = Arc::new(Combiner::new());
        let f = Arc::new(Fake {
            gate: Some(std::sync::Barrier::new(2)),
            ..Default::default()
        });
        let (c1, f1) = (c.clone(), f.clone());
        let leader = std::thread::spawn(move || c1.submit(&*f1, 0));
        // The leader has taken its item and sits in submit (at the gate).
        loop {
            let g = c.st.lock();
            if g.leader && g.queue.is_empty() {
                break;
            }
            drop(g);
            std::thread::yield_now();
        }
        let followers: Vec<_> = (1..=3)
            .map(|i| {
                let (c, f) = (c.clone(), f.clone());
                std::thread::spawn(move || c.submit(&*f, i))
            })
            .collect();
        while c.st.lock().queue.len() < 3 {
            std::thread::yield_now();
        }
        f.gate.as_ref().unwrap().wait(); // release the first batch
        assert_eq!(leader.join().unwrap(), Ok(1));
        // A follower now leads the next batch, which waits at the gate.
        f.gate.as_ref().unwrap().wait();
        for h in followers {
            assert_eq!(h.join().unwrap(), Ok(2));
        }
        let log = f.log.lock();
        assert_eq!(log[0], (vec![0], 1));
        let mut second = log[1].0.clone();
        second.sort_unstable();
        assert_eq!((second, log[1].1), (vec![1, 2, 3], 2));
    }

    #[test]
    fn a_failed_batch_fails_its_members_and_does_not_consume_the_value() {
        let c = Combiner::new();
        let f = Fake::default();
        *f.fail_on.lock() = Some(7);
        assert_eq!(c.submit(&f, 7), Err("rejected".to_owned()));
        *f.fail_on.lock() = None;
        assert_eq!(c.submit(&f, 8), Ok(1), "the failed batch used no value");
        assert_eq!(c.stats(), (1, 1));
    }

    #[test]
    fn a_panicking_submitter_is_an_error_and_leadership_is_released() {
        let c = Combiner::new();
        let f = Fake {
            panic_on: Some(5),
            ..Default::default()
        };
        assert!(c.submit(&f, 5).unwrap_err().contains("panicked"));
        assert_eq!(c.submit(&f, 6), Ok(1));
    }

    #[test]
    fn shutdown_fails_new_submits() {
        let c = Combiner::new();
        let f = Fake::default();
        assert_eq!(c.submit(&f, 1), Ok(1));
        c.shutdown();
        assert!(c.submit(&f, 2).is_err());
    }

    #[test]
    fn values_continue_above_a_used_timeline() {
        let c = Combiner::new();
        c.start_values_above(10);
        assert_eq!(c.submit(&Fake::default(), 1), Ok(11));
    }

    #[test]
    fn one_ticket_per_caller_even_after_failure_and_empty_submissions() {
        let c = Combiner::new();
        let f = Fake::default();
        assert_eq!(c.submit_many(&f, []), Ok(0));
        *f.fail_on.lock() = Some(7);
        assert!(c.submit_many(&f, [1, 7, 9]).is_err());
        assert_eq!(c.submit_many(&f, [10, 11, 12, 13]), Ok(1));
        assert_eq!(c.stats(), (1, 4));
        let g = c.st.lock();
        assert_eq!(g.next_ticket, 2);
        assert!(g.done.is_empty() && g.queue.is_empty() && g.spans.is_empty());
        assert!(g.queue.capacity() >= 4);
    }

    #[test]
    fn submit_many_combines_items_into_one_batch() {
        let c = Combiner::new();
        let f = Fake::default();
        assert_eq!(c.submit_many(&f, Vec::<u32>::new()), Ok(0));
        assert_eq!(c.submit_many(&f, [10, 20, 30]), Ok(1));
        assert_eq!(c.stats(), (1, 3));
        assert_eq!(*f.log.lock(), vec![(vec![10, 20, 30], 1)]);
    }

    #[test]
    fn coalesce_us_parses_default_zero_and_clamps() {
        assert_eq!(coalesce_us_with(None), DEFAULT_COALESCE_US);
        assert_eq!(coalesce_us_with(Some("0")), 0);
        assert_eq!(coalesce_us_with(Some(" off ")), 0);
        assert_eq!(coalesce_us_with(Some("false")), 0);
        assert_eq!(coalesce_us_with(Some("200")), 200);
        assert_eq!(coalesce_us_with(Some("99999")), 5000);
        assert_eq!(coalesce_us_with(Some("bogus")), DEFAULT_COALESCE_US);
    }

    #[test]
    fn capped_combiner_limits_each_submit_and_preserves_fifo_values() {
        let c = Arc::new(Combiner::new());
        let f = Arc::new(Fake {
            gate: Some(std::sync::Barrier::new(2)),
            ..Default::default()
        });
        let before_capped = fast::stats().detile_flushes_capped;
        // Start a leader held inside batch #1.
        let (c0, f0) = (c.clone(), f.clone());
        let leader = std::thread::spawn(move || c0.submit_many_capped(&*f0, [0u32], Some(4)));
        loop {
            let g = c.st.lock();
            if g.leader && g.queue.is_empty() {
                break;
            }
            drop(g);
            std::thread::yield_now();
        }
        // Queue 11 items (3 + 3 + 3 + 2) while the leader is submitting batch #1.
        let mut followers = Vec::new();
        for (start, len) in [(1u32, 3usize), (4, 3), (7, 3), (10, 2)] {
            let (cf, ff) = (c.clone(), f.clone());
            let items: Vec<u32> = (start..start + len as u32).collect();
            followers.push((
                items.clone(),
                std::thread::spawn(move || cf.submit_many_capped(&*ff, items, Some(4))),
            ));
            while c.st.lock().spans.len() < followers.len() {
                std::thread::yield_now();
            }
        }
        // Release batch #1: [0] -> value 1.
        f.gate.as_ref().unwrap().wait();
        assert_eq!(leader.join().unwrap(), Ok(1));
        // With cap=4, 11 items split cleanly into [1..4] (len 3, val 2),
        // [4..7] (len 3, val 3), [7..10] (len 3, val 4), [10..12] (len 2, val 5).
        for _ in 0..4 {
            f.gate.as_ref().unwrap().wait();
        }
        let mut vals = Vec::new();
        for (items, h) in followers {
            vals.push((items, h.join().unwrap().unwrap()));
        }
        assert_eq!(vals.iter().map(|v| v.1).collect::<Vec<_>>(), vec![2, 3, 4, 5]);
        let log = f.log.lock();
        assert!(log.iter().all(|(items, _)| items.len() <= 4), "cap=4 violated: {log:?}");
        assert!(log.windows(2).all(|w| w[0].1 < w[1].1), "timeline values strictly increase");
        assert!(fast::stats().detile_flushes_capped > before_capped);
        let flattened: Vec<u32> = log.iter().flat_map(|(items, _)| items.iter().copied()).collect();
        assert_eq!(flattened, (0..12u32).collect::<Vec<_>>());
    }

    #[test]
    fn capped_combiner_never_deadlocks_on_oversized_single_span() {
        let c = Combiner::new();
        let f = Fake::default();
        assert_eq!(c.submit_many_capped(&f, [1, 2, 3, 4, 5, 6], Some(2)), Ok(1));
        assert_eq!(*f.log.lock(), vec![(vec![1, 2, 3, 4, 5, 6], 1)]);
    }

    #[test]
    fn uncapped_combiner_preserves_legacy_drain_all_behavior() {
        let c = Arc::new(Combiner::new());
        let f = Arc::new(Fake {
            gate: Some(std::sync::Barrier::new(2)),
            ..Default::default()
        });
        let (c0, f0) = (c.clone(), f.clone());
        let leader = std::thread::spawn(move || c0.submit_many_capped(&*f0, [0u32], None));
        loop {
            let g = c.st.lock();
            if g.leader && g.queue.is_empty() {
                break;
            }
            drop(g);
            std::thread::yield_now();
        }
        let mut hs = Vec::new();
        for i in 1..=12u32 {
            let (cf, ff) = (c.clone(), f.clone());
            hs.push(std::thread::spawn(move || cf.submit_many_capped(&*ff, [i], None)));
        }
        while c.st.lock().queue.len() < 12 {
            std::thread::yield_now();
        }
        f.gate.as_ref().unwrap().wait(); // release [0]
        assert_eq!(leader.join().unwrap(), Ok(1));
        f.gate.as_ref().unwrap().wait(); // release all 12 in one legacy batch
        for h in hs {
            assert_eq!(h.join().unwrap(), Ok(2));
        }
        let log = f.log.lock();
        assert_eq!(log.len(), 2);
        assert_eq!(log[1].0.len(), 12);
    }

    #[test]
    fn capped_combiner_handles_failure_without_consuming_timeline_value() {
        let c = Arc::new(Combiner::new());
        let f = Arc::new(Fake {
            gate: Some(std::sync::Barrier::new(2)),
            ..Default::default()
        });
        *f.fail_on.lock() = Some(1);
        let (c0, f0) = (c.clone(), f.clone());
        let t0 = std::thread::spawn(move || c0.submit_many_capped(&*f0, [1u32, 2], Some(2)));
        loop {
            let g = c.st.lock();
            if g.leader && g.queue.is_empty() {
                break;
            }
            drop(g);
            std::thread::yield_now();
        }
        let (c1, f1) = (c.clone(), f.clone());
        let t1 = std::thread::spawn(move || c1.submit_many_capped(&*f1, [3u32, 4], Some(2)));
        while c.st.lock().spans.is_empty() {
            std::thread::yield_now();
        }
        f.gate.as_ref().unwrap().wait();
        assert_eq!(t0.join().unwrap(), Err("rejected".to_owned()));
        f.gate.as_ref().unwrap().wait();
        assert_eq!(t1.join().unwrap(), Ok(1));
    }
}
