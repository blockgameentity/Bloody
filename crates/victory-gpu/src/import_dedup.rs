//! Single-flight coordinator for concurrent host/physical memory imports.
//!
//! Eliminates duplicate `vkAllocateMemory(ImportMemoryHostPointerInfoEXT)` and
//! `mmap` storms when multiple threads (`list`, `tex-make`, `async_make`,
//! `heap-scan`, `gpu_detile`) simultaneously fault on addresses in the same
//! 64 MiB VMA or 256 MiB physical chunk.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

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

    fn wait(&self) -> Option<V> {
        let mut guard = self.state.lock();
        loop {
            if let Some(ref res) = *guard {
                return res.clone();
            }
            self.done.wait(&mut guard);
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
            active: Mutex::new(HashMap::new()),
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
    use std::sync::{Arc, Barrier};

    use super::*;

    #[test]
    fn concurrent_range_callers_share_one_leader_import() {
        let _serial = crate::test_serial::lock();
        let sf = Arc::new(SingleFlight::<(u64, u64), u64>::new());
        let leaders = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for tid in 0..8u64 {
            let sf = Arc::clone(&sf);
            let leaders = Arc::clone(&leaders);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let addr = 0x1_0000_0000 + tid * 4096;
                match sf.acquire_range(addr, (0x1_0000_0000, 64 << 20)) {
                    Flight::Leader(g) => {
                        leaders.fetch_add(1, Ordering::Relaxed);
                        std::thread::sleep(std::time::Duration::from_millis(15));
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
