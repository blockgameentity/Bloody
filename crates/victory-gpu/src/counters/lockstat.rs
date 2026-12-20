//! Contended-lock counters: how often a lock on the stamping path was taken while another thread
//! held it, and for how long (`lock.<name>.{waits,wait_us,max_us}` in `counters-*.json`).
//!
//! b15 (2026-12-13): `table_stamp` summed 122 s over five job threads while the nested `stamp`
//! timer held 31 s, and nothing said where the rest went (the global `DIRTY` mutex, asked by 59M
//! memoised stamps, was the candidate). A lock taken at once costs one `try_lock` and no counter
//! write; only a wait reads the clock and touches the (per-lock) counters.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Wait counters of one lock (or of several taken the same way).
pub struct LockStat {
    name: &'static str,
    waits: AtomicU64,
    ns: AtomicU64,
    max_ns: AtomicU64,
    listed: AtomicBool,
    /// The critical-path trace's span family for a wait on this lock (`lock.<name>`).
    fam: crate::critspan::Fam,
}

static LISTED: Mutex<Vec<&'static LockStat>> = Mutex::new(Vec::new());

fn fields(out: &mut Vec<(String, u64)>) {
    for s in LISTED.lock().iter() {
        out.push((format!("lock.{}.waits", s.name), s.waits.load(Relaxed)));
        out.push((format!("lock.{}.wait_us", s.name), s.ns.load(Relaxed) / 1000));
        out.push((format!("lock.{}.max_us", s.name), s.max_ns.load(Relaxed) / 1000));
    }
}

impl LockStat {
    pub const fn new(name: &'static str) -> LockStat {
        LockStat { name, waits: AtomicU64::new(0), ns: AtomicU64::new(0), max_ns: AtomicU64::new(0), listed: AtomicBool::new(false), fam: crate::critspan::Fam::prefixed("lock.", name) }
    }

    #[cold]
    fn waited(&'static self, started: Instant) {
        let ns = started.elapsed().as_nanos() as u64;
        if !self.listed.swap(true, Relaxed) {
            super::register_provider(fields);
            LISTED.lock().push(self);
        }
        self.waits.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
    }

    /// `m.lock()`, counting the wait when another thread held it.
    #[inline]
    pub fn lock<'a, T>(&'static self, m: &'a Mutex<T>) -> MutexGuard<'a, T> {
        if let Some(g) = m.try_lock() {
            return g;
        }
        let _crit = self.fam.span();
        let started = Instant::now();
        let g = m.lock();
        self.waited(started);
        g
    }

    /// `l.read()`, counting the wait.
    #[inline]
    pub fn read<'a, T>(&'static self, l: &'a RwLock<T>) -> RwLockReadGuard<'a, T> {
        if let Some(g) = l.try_read() {
            return g;
        }
        let _crit = self.fam.span();
        let started = Instant::now();
        let g = l.read();
        self.waited(started);
        g
    }

    /// `l.write()`, counting the wait.
    #[inline]
    pub fn write<'a, T>(&'static self, l: &'a RwLock<T>) -> RwLockWriteGuard<'a, T> {
        if let Some(g) = l.try_write() {
            return g;
        }
        let _crit = self.fam.span();
        let started = Instant::now();
        let g = l.write();
        self.waited(started);
        g
    }
}
