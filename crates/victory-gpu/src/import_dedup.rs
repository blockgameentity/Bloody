//! Single-flight coordinator for concurrent host/physical memory imports.
//!
//! Eliminates duplicate `vkAllocateMemory(ImportMemoryHostPointerInfoEXT)` and
//! `mmap` storms when multiple threads (`list`, `tex-make`, `async_make`,
//! `heap-scan`, `gpu_detile`) simultaneously fault on addresses in the same
//! 64 MiB VMA or 256 MiB physical chunk.

use rustc_hash::FxHashMap as HashMap;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// Joiners that gave up on a leader.
static JOIN_EXPIRED: AtomicU64 = AtomicU64::new(0);

/// How many joins ran past [`join_bound`] so far.
pub(crate) fn join_expired() -> u64 {
    JOIN_EXPIRED.load(Ordering::Relaxed)
}

/// How long a joiner waits for the leader of an import (default 100 ms: a 256 MiB
/// import is ~52 ms); `VICTORY_IMPORT_JOIN_MS=0` = unbounded (the old behaviour).
fn join_bound() -> Option<Duration> {
    static MS: OnceLock<u64> = OnceLock::new();
    match *MS.get_or_init(|| std::env::var("VICTORY_IMPORT_JOIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100)) {
        0 => None,
        ms => Some(Duration::from_millis(ms)),
    }
}

struct Slot<V> {
    state: Mutex<Option<Option<V>>>,
    done: Condvar,
}

impl<V: Clone> Slot<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
            done: Condvar::new(),
        }
    }

    /// Waits for the leader up to [`join_bound`]; past it the answer is `None`
    /// (every caller treats a joined `None` as "not served here", and tries
    /// again or falls back), so a leader stuck in the driver never parks a
    /// title thread. `VICTORY_IMPORT_JOIN_MS=0` waits without bound.
    fn wait(&self) -> Option<V> {
        let mut guard = self.state.lock();
        if let Some(ref res) = *guard {
            return res.clone();
        }
        let bound = join_bound();
        let deadline = bound.map(|b| Instant::now() + b);
        let mut _crit = None;
        loop {
            if let Some(ref res) = *guard {
                return res.clone();
            }
            _crit.get_or_insert_with(|| crate::critspan::WAIT_IMPORT_JOIN.span());
            match deadline {
                None => self.done.wait(&mut guard),
                Some(d) => {
                    if self.done.wait_until(&mut guard, d).timed_out() && guard.is_none() {
                        let n = JOIN_EXPIRED.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            tracing::warn!(n, bound_ms = bound.map_or(0, |b| b.as_millis() as u64), "an import leader was still at it past the join bound: the joiner goes on without it");
                        }
                        return None;
                    }
                }
            }
        }
    }

    fn complete(&self, value: Option<V>) {
        let mut guard = self.state.lock();
        *guard = Some(value);
        self.done.notify_all();
    }
}

/// Active in-flight single-flight map keyed by `K`.
pub(crate) struct SingleFlight<K: Copy + Eq + Hash, V: Clone> {
    active: Mutex<HashMap<K, Arc<Slot<V>>>>,
}

pub(crate) enum Flight<'a, K: Copy + Eq + Hash, V: Clone> {
    Leader(LeaderGuard<'a, K, V>),
    Joined(Option<V>),
}

pub(crate) struct LeaderGuard<'a, K: Copy + Eq + Hash, V: Clone> {
    owner: &'a SingleFlight<K, V>,
    key: K,
    slot: Arc<Slot<V>>,
    completed: bool,
}

impl<'a, K: Copy + Eq + Hash, V: Clone> LeaderGuard<'a, K, V> {
    pub(crate) fn finish(mut self, value: Option<V>) {
        self.owner.active.lock().remove(&self.key);
        self.slot.complete(value);
        self.completed = true;
    }
}

impl<K: Copy + Eq + Hash, V: Clone> Drop for LeaderGuard<'_, K, V> {
    fn drop(&mut self) {
        if !self.completed {
            self.owner.active.lock().remove(&self.key);
            self.slot.complete(None);
        }
    }
}

impl<K: Copy + Eq + Hash, V: Clone> SingleFlight<K, V> {
    pub(crate) fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::default()),
        }
    }

    /// Claims leadership for `key`, or waits for an existing in-flight leader
    /// with the exact same `key`.
    pub(crate) fn acquire_key(&self, key: K) -> Flight<'_, K, V> {
        let existing = {
            let mut map = self.active.lock();
            if let Some(slot) = map.get(&key) {
                Ok(Arc::clone(slot))
            } else {
                let slot = Arc::new(Slot::new());
                map.insert(key, Arc::clone(&slot));
                Err(slot)
            }
        };
        match existing {
            Ok(slot) => Flight::Joined(slot.wait()),
            Err(slot) => Flight::Leader(LeaderGuard {
                owner: self,
                key,
                slot,
                completed: false,
            }),
        }
    }
}

impl<V: Clone> SingleFlight<(u64, u64), V> {
    /// Claims leadership for `(base, span)`, or joins any active in-flight
    /// range `(b, s)` overlapping `[base .. base + span)` or covering `address`.
    pub(crate) fn acquire_range(&self, address: u64, key: (u64, u64)) -> Flight<'_, (u64, u64), V> {
        let (req_lo, req_len) = key;
        let req_hi = req_lo.saturating_add(req_len);
        let existing = {
            let mut map = self.active.lock();
            if let Some(slot) = map.get(&key) {
                Ok(Arc::clone(slot))
            } else if let Some((_, slot)) = map.iter().find(|&((b, s), _)| {
                let b_hi = b.saturating_add(*s);
                (address >= *b && address < b_hi) || (req_lo < b_hi && req_hi > *b)
            }) {
                Ok(Arc::clone(slot))
            } else {
                let slot = Arc::new(Slot::new());
                map.insert(key, Arc::clone(&slot));
                Err(slot)
            }
        };
        match existing {
            Ok(slot) => Flight::Joined(slot.wait()),
            Err(slot) => Flight::Leader(LeaderGuard {
                owner: self,
                key,
                slot,
                completed: false,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    #[test]
    fn concurrent_range_callers_share_one_leader_import() {
        let _serial = crate::test_serial::lock();
        // A joiner that waits out the other threads' start must not give up: no join bound here.
        // SAFETY: nextest runs each test in its own process; set before the switch is first read.
        unsafe { std::env::set_var("VICTORY_IMPORT_JOIN_MS", "0") };
        let sf = Arc::new(SingleFlight::<(u64, u64), u64>::new());
        let leaders = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for tid in 0..8u64 {
            let sf = Arc::clone(&sf);
            let leaders = Arc::clone(&leaders);
            handles.push(std::thread::spawn(move || {
                let addr = 0x1_0000_0000 + tid * 4096;
                match sf.acquire_range(addr, (0x1_0000_0000, 64 << 20)) {
                    Flight::Leader(g) => {
                        leaders.fetch_add(1, Ordering::Relaxed);
                        // Fly until the other seven have joined (each holds the slot): a caller that a
                        // loaded machine starts after the flight ended would rightly lead one of its own.
                        while Arc::strong_count(&g.slot) < 9 {
                            std::thread::yield_now();
                        }
                        g.finish(Some(0xDEAD_BEEF));
                        Some(0xDEAD_BEEF)
                    }
                    Flight::Joined(res) => res,
                }
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(leaders.load(Ordering::Relaxed), 1);
        assert!(results.iter().all(|&r| r == Some(0xDEAD_BEEF)));
    }

    /// A leader that never finishes (a driver call that does not return) parks a joiner for
    /// the join bound only, and the joiner gets `None` (b19: the title's 30 s watchdog).
    #[test]
    fn a_joiner_gives_up_on_a_stuck_leader_within_the_bound() {
        let _serial = crate::test_serial::lock();
        let sf = SingleFlight::<(u64, u64), u64>::new();
        let key = (0x3000_0000, 0x10_0000);
        let Flight::Leader(_stuck) = sf.acquire_key(key) else { panic!("expected leader") };
        let before = join_expired();
        let t = Instant::now();
        let Flight::Joined(res) = sf.acquire_key(key) else { panic!("expected a joiner") };
        let took = t.elapsed();
        assert_eq!(res, None);
        assert!(took >= Duration::from_millis(90) && took < Duration::from_millis(1500), "{took:?}");
        assert!(join_expired() > before);
    }

    #[test]
    fn dropped_leader_guard_wakes_waiters_with_none_and_clears_slot() {
        let _serial = crate::test_serial::lock();
        let sf = Arc::new(SingleFlight::<(u64, u64), u64>::new());
        let key = (0x2000_0000, 0x10_0000);
        let Flight::Leader(guard) = sf.acquire_key(key) else {
            panic!("expected leader");
        };
        let sf2 = Arc::clone(&sf);
        let waiter = std::thread::spawn(move || match sf2.acquire_key(key) {
            Flight::Joined(res) => res,
            Flight::Leader(_) => panic!("expected waiter to join active key"),
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        drop(guard);
        assert_eq!(waiter.join().unwrap(), None);
        // Key is cleaned up, so a fresh caller becomes leader cleanly.
        match sf.acquire_key(key) {
            Flight::Leader(g) => g.finish(Some(42)),
            Flight::Joined(_) => panic!("expected fresh leader"),
        }
    }
}
