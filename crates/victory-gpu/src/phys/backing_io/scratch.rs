//! The buffers backing bytes are read into, kept for the next read.
//!
//! Each thread used to keep four, whatever their size up to 16 MiB. Every thread that ever promoted tiles so holds the
//! runs of its last batches for good: 112-118 MiB in w361 (`heap-sample`, 34-42 blocks), and 16 more on `vram-shadow`.
//!
//! `VICTORY_SCRATCH_POOL=1` (runtime, off, no warm; part of `VICTORY_HOST_SLIM=1`): a thread keeps only buffers of up to
//! 256 KiB; bigger ones go to one pool of all threads, at most `VICTORY_SCRATCH_POOL_MIB` (default 32) in total, the
//! longest unused dropped first. The bytes read are the same; only which buffer they land in differs.
//!
//! Counters (either way): `phys.scratch.held_bytes` (kept idle now, what the switch cuts), `.held_peak_bytes`, `.made`
//! (buffers that had to be allocated or grown), `.made_bytes`, `.taken`, `.pool`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::SCRATCH_MAX;

/// Buffers a thread keeps for the next read (a batch holds one per run of tiles).
const KEEP: usize = 4;
/// With the pool on, the biggest buffer a thread keeps for itself: below this the pool's lock is not worth taking.
const OWN_MAX: usize = 256 << 10;
/// Buffers the pool looks through at most.
const POOL_MOST: usize = 64;

static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_PEAK: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump.
pub(crate) fn fields() -> [(&'static str, u64); 6] {
    [
        ("scratch.held_bytes", HELD.load(Relaxed)),
        ("scratch.held_peak_bytes", HELD_PEAK.load(Relaxed)),
        ("scratch.made", MADE.load(Relaxed)),
        ("scratch.made_bytes", MADE_BYTES.load(Relaxed)),
        ("scratch.taken", TAKEN.load(Relaxed)),
        ("scratch.pool", u64::from(pool().is_some())),
    ]
}

fn note_kept(bytes: usize) {
    let now = HELD.fetch_add(bytes as u64, Relaxed) + bytes as u64;
    HELD_PEAK.fetch_max(now, Relaxed);
}

fn note_gone(bytes: usize) {
    HELD.fetch_sub(bytes as u64, Relaxed);
}

/// Idle buffers of one thread; the count of held bytes falls when the thread ends.
#[derive(Default)]
struct Own(Vec<Vec<u8>>);

impl Drop for Own {
    fn drop(&mut self) {
        note_gone(self.0.iter().map(Vec::capacity).sum());
    }
}

thread_local! {
    /// A buffer is out of the stack while a closure or a batch holds it, so a nested read takes another one.
    static OWN: RefCell<Own> = RefCell::default();
}

/// Idle big buffers of all threads, the longest unused first.
pub(super) struct Pool {
    idle: Mutex<(VecDeque<Vec<u8>>, usize)>,
    most: usize,
}

impl Pool {
    pub(super) fn new(most: usize) -> Self {
        Self { idle: Mutex::default(), most }
    }

    /// The smallest idle buffer that holds `n` bytes.
    fn take(&self, n: usize) -> Option<Vec<u8>> {
        let mut g = self.idle.lock();
        let best = (0..g.0.len()).filter(|&i| g.0[i].capacity() >= n).min_by_key(|&i| g.0[i].capacity())?;
        let v = g.0.remove(best)?;
        g.1 -= v.capacity();
        drop(g);
        note_gone(v.capacity());
        Some(v)
    }

    fn give(&self, v: Vec<u8>) {
        let cap = v.capacity();
        if cap > self.most {
            return;
        }
        // Freed after the lock is let go.
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut g = self.idle.lock();
        while g.1 + cap > self.most || g.0.len() >= POOL_MOST {
            let Some(old) = g.0.pop_front() else { break };
            g.1 -= old.capacity();
            out.push(old);
        }
        g.1 += cap;
        g.0.push_back(v);
        drop(g);
        note_kept(cap);
        note_gone(out.iter().map(Vec::capacity).sum());
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> usize {
        self.idle.lock().1
    }
}

fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let on = std::env::var("VICTORY_SCRATCH_POOL")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
        on.then(|| {
            let mib = std::env::var("VICTORY_SCRATCH_POOL_MIB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(32);
            Pool::new(mib.min(1024) << 20)
        })
    })
    .as_ref()
}

/// An empty buffer for [`super::fill_buf`] of `n` bytes: a kept one, or a new one.
pub(crate) fn take_buf(n: usize) -> Vec<u8> {
    take_from(pool(), n)
}

pub(super) fn take_from(pool: Option<&Pool>, n: usize) -> Vec<u8> {
    TAKEN.fetch_add(1, Relaxed);
    let kept = match pool {
        Some(p) if n > OWN_MAX => p.take(n),
        _ => OWN.with(|s| s.borrow_mut().0.pop()).inspect(|v| note_gone(v.capacity())),
    };
    let mut v = kept.unwrap_or_default();
    v.clear();
    if v.capacity() < n {
        MADE.fetch_add(1, Relaxed);
        MADE_BYTES.fetch_add(n as u64, Relaxed);
        if pool.is_some() {
            // Not grown: growing copies the old block's bytes, which nobody reads.
            v = Vec::with_capacity(n);
        }
    }
    v
}

/// Gives a buffer back for the next [`take_buf`] (dropped when there is no room or it is a lot bigger than a batch needs).
pub(crate) fn give_buf(v: Vec<u8>) {
    give_to(pool(), v);
}

pub(super) fn give_to(pool: Option<&Pool>, v: Vec<u8>) {
    let cap = v.capacity();
    if cap == 0 || cap as u64 > SCRATCH_MAX {
        return;
    }
    if let Some(p) = pool.filter(|_| cap > OWN_MAX) {
        return p.give(v);
    }
    OWN.with(|s| {
        let mut s = s.borrow_mut();
        if s.0.len() < KEEP {
            note_kept(cap);
            s.0.push(v);
        }
    });
}

#[cfg(test)]
pub(super) fn own_held() -> (usize, usize) {
    OWN.with(|s| (s.borrow().0.len(), s.borrow().0.iter().map(Vec::capacity).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn without_the_pool_a_thread_keeps_four_buffers_of_any_size() {
        let _serial = crate::test_serial::lock();
        std::thread::spawn(|| {
            for _ in 0..10 {
                give_to(None, Vec::with_capacity(8 * MIB));
            }
            assert_eq!(own_held(), (KEEP, 32 * MIB));
            give_to(None, Vec::with_capacity(SCRATCH_MAX as usize + 1));
            assert_eq!(own_held().0, KEEP);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_pool_bounds_what_all_threads_keep_together() {
        let _serial = crate::test_serial::lock();
        let pool = Pool::new(32 * MIB);
        let before = HELD.load(Relaxed);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..20 {
                        let held: Vec<_> = (0..4).map(|_| take_from(Some(&pool), 3 * MIB)).collect();
                        assert!(held.iter().all(|v| v.is_empty() && v.capacity() >= 3 * MIB));
                        held.into_iter().for_each(|v| give_to(Some(&pool), v));
                        assert!(pool.held() <= 32 * MIB);
                    }
                    assert_eq!(own_held(), (0, 0), "nothing big stays with the thread");
                });
            }
        });
        assert!((12 * MIB..=30 * MIB).contains(&pool.held()), "one thread's four at least, ten at most");
        assert_eq!(HELD.load(Relaxed) - before, pool.held() as u64, "the counter says what is kept");
    }

    #[test]
    fn the_pool_takes_the_best_fit_and_drops_the_longest_unused() {
        let _serial = crate::test_serial::lock();
        let pool = Pool::new(12 * MIB);
        for n in [8, 1, 3] {
            give_to(Some(&pool), Vec::with_capacity(n * MIB));
        }
        let got = take_from(Some(&pool), 2 * MIB);
        assert_eq!(got.capacity(), 3 * MIB, "not the 8 MiB one");
        give_to(Some(&pool), got);
        give_to(Some(&pool), Vec::with_capacity(2 * MIB));
        assert_eq!(pool.held(), 6 * MIB, "the 8 MiB buffer was the oldest");
        // Small reads never reach the pool.
        let small = take_from(Some(&pool), 4096);
        assert_eq!(small.capacity(), 4096);
        give_to(Some(&pool), small);
        assert_eq!(pool.held(), 6 * MIB);
        // More than the pool may hold is dropped.
        give_to(Some(&pool), Vec::with_capacity(13 * MIB));
        assert_eq!(pool.held(), 6 * MIB);
    }
}
