//! Lock-wait and call-duration counters for the texture-making path (`victory-gpu`'s `counters`
//! reads [`fields`]; `lock.<name>.*` and `dur.<name>.*` in `counters-*.json`).
//!
//! b17 (2026-12-13): five `tex-make` workers spent ~188 ms/frame each in `bind_placed` and ~30 ms
//! of CPU: ~85 % blocked, in no timer. This says where: [`Stat::lock`] is one `try_lock` when the
//! lock is free (no clock, no counter write) and counts only a real wait; [`Stat::time`] times one
//! driver call (count, sum, max, calls over 1 ms) for the `image_create` tail: `vkCreateImage`,
//! `vkAllocateMemory` of a block or dedicated image, the bind.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Mutex, MutexGuard};

/// Counters of one lock or one timed call.
pub struct Stat {
    kind: &'static str,
    name: &'static str,
    n: AtomicU64,
    ns: AtomicU64,
    max_ns: AtomicU64,
    over_1ms: AtomicU64,
    listed: AtomicBool,
}

static LISTED: Mutex<Vec<&'static Stat>> = Mutex::new(Vec::new());

/// Appends every listed stat as `(name, value)`.
pub fn fields(out: &mut Vec<(String, u64)>) {
    for s in LISTED.lock().iter() {
        let (k, n) = (s.kind, s.name);
        out.push((format!("{k}.{n}.n"), s.n.load(Relaxed)));
        out.push((format!("{k}.{n}.us"), s.ns.load(Relaxed) / 1000));
        out.push((format!("{k}.{n}.max_us"), s.max_ns.load(Relaxed) / 1000));
        out.push((format!("{k}.{n}.over_1ms"), s.over_1ms.load(Relaxed)));
    }
}

impl Stat {
    /// A lock's wait counters (`lock.<name>.*`).
    pub const fn lock_named(name: &'static str) -> Stat {
        Stat::new("lock", name)
    }

    /// A timed call's counters (`dur.<name>.*`).
    pub const fn dur_named(name: &'static str) -> Stat {
        Stat::new("dur", name)
    }

    const fn new(kind: &'static str, name: &'static str) -> Stat {
        Stat {
            kind,
            name,
            n: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
            over_1ms: AtomicU64::new(0),
            listed: AtomicBool::new(false),
        }
    }

    /// Adds one sample of `ns` nanoseconds.
    pub fn add(&'static self, ns: u64) {
        if !self.listed.swap(true, Relaxed) {
            LISTED.lock().push(self);
        }
        self.n.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
        if ns >= 1_000_000 {
            self.over_1ms.fetch_add(1, Relaxed);
        }
    }

    /// `m.lock()`, counting the wait when another thread held it.
    #[inline]
    pub fn lock<'a, T>(&'static self, m: &'a Mutex<T>) -> MutexGuard<'a, T> {
        if let Some(g) = m.try_lock() {
            return g;
        }
        let started = Instant::now();
        let g = m.lock();
        self.add(started.elapsed().as_nanos() as u64);
        g
    }

    /// A guard that adds the time to its drop as one sample.
    #[inline]
    pub fn time(&'static self) -> Timed {
        Timed { stat: self, began: Instant::now() }
    }
}

/// See [`Stat::time`].
pub struct Timed {
    stat: &'static Stat,
    began: Instant,
}

impl Drop for Timed {
    fn drop(&mut self) {
        self.stat.add(self.began.elapsed().as_nanos() as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_free_lock_counts_nothing_and_a_held_one_counts_its_wait() {
        static FREE: Stat = Stat::lock_named("test_free");
        static BUSY: Stat = Stat::lock_named("test_busy");
        let m = Mutex::new(());
        drop(FREE.lock(&m));
        assert_eq!(FREE.n.load(Relaxed), 0);
        let held = m.lock();
        std::thread::scope(|s| {
            let t = s.spawn(|| drop(BUSY.lock(&m)));
            std::thread::sleep(std::time::Duration::from_millis(30));
            drop(held);
            t.join().unwrap();
        });
        assert_eq!(BUSY.n.load(Relaxed), 1);
        assert!(BUSY.ns.load(Relaxed) >= 20_000_000);
        let mut out = Vec::new();
        fields(&mut out);
        assert!(out.iter().any(|(k, v)| k == "lock.test_busy.n" && *v == 1));
        assert!(!out.iter().any(|(k, _)| k == "lock.test_free.n"));
    }

    #[test]
    fn a_timed_call_counts_calls_over_a_millisecond() {
        static D: Stat = Stat::dur_named("test_dur");
        drop(D.time());
        {
            let _t = D.time();
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        assert_eq!(D.n.load(Relaxed), 2);
        assert_eq!(D.over_1ms.load(Relaxed), 1);
    }
}
