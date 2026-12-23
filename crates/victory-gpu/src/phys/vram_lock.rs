//! The VRAM pool book's lock: hold-time telemetry per call site, and the published (lock-free)
//! copies of what readers ask.
//!
//! b14 saw 1-1.9 s stalls on every thread at once (`readable`, `import_vulkan`, `gpu_detile`,
//! `stamp`, `publish`) while their p50 was 0: one mutex held across slow work. The holders were
//! the snapshot of a CPU read (`Chunk::snapshot` waits for *all issued GPU work*, once per fault,
//! 1,999 times in the run), chunk making (VRAM allocation, zero fill, data upload) and demotions.
//! With `VICTORY_VRAM_BOOK_SPLIT` (default on; `=0` keeps the old single-lock behaviour) the book's
//! lock covers bookkeeping only, readers use [`Published`], and the slow work waits on a chunk's
//! own marker (`vram_ready`) or gate. Counters: `phys.vram.book_hold_us.<site>.{sum,max}`,
//! `book_wait_us.<site>.max`, `book_calls.<site>`, so a run says which holder was long.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use arc_swap::ArcSwap;
use parking_lot::MutexGuard;
use victory_devmem::vram::{Book, Key, readable_end_in};

use super::vram::BOOK;
use super::vram_host::Chunk;

#[derive(Clone, Copy, Debug)]
pub(super) enum Site {
    Make,
    Fault,
    Remap,
    Tick,
    Place,
    Readable,
    Written,
    Owns,
}

pub(super) const SITE_NAMES: [&str; 8] = ["make", "fault", "remap", "tick", "place", "readable", "written", "owns"];
static HOLD_SUM: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static HOLD_MAX: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static WAIT_MAX: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `VICTORY_VRAM_BOOK_SPLIT=0`: the old behaviour (every slow step under the book's lock).
pub(super) fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_BOOK_SPLIT").map_or(true, |v| v != "0"))
}

/// The book's guard, timing itself (wait for the lock and hold) under a call-site name.
pub(super) struct Held {
    guard: MutexGuard<'static, Book<Arc<Chunk>>>,
    site: Site,
    since: Instant,
}

pub(super) fn lock(site: Site) -> Held {
    let t0 = Instant::now();
    let guard = BOOK.lock();
    let since = Instant::now();
    WAIT_MAX[site as usize].fetch_max(since.duration_since(t0).as_micros() as u64, Relaxed);
    Held { guard, site, since }
}

impl Held {
    /// The rest of this hold counts under `site` (the old path takes one lock and learns later
    /// what it is doing).
    pub(super) fn as_site(&mut self, site: Site) {
        self.site = site;
    }
}

impl Deref for Held {
    type Target = Book<Arc<Chunk>>;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let us = self.since.elapsed().as_micros() as u64;
        let i = self.site as usize;
        CALLS[i].fetch_add(1, Relaxed);
        HOLD_SUM[i].fetch_add(us, Relaxed);
        HOLD_MAX[i].fetch_max(us, Relaxed);
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (i, n) in SITE_NAMES.iter().enumerate() {
        out.push((format!("vram.book_hold_us.{n}.sum"), HOLD_SUM[i].load(Relaxed)));
        out.push((format!("vram.book_hold_us.{n}.max"), HOLD_MAX[i].load(Relaxed)));
        out.push((format!("vram.book_wait_us.{n}.max"), WAIT_MAX[i].load(Relaxed)));
        out.push((format!("vram.book_calls.{n}"), CALLS[i].load(Relaxed)));
    }
}

/// Copies of the book that readers use without its lock. Every writer publishes while it still
/// holds the lock, so the last publisher is the last mutator (no lost update); a protected view is
/// published *before* it is protected, so a reader never misses a view that can fault.
pub(super) struct Published<C> {
    ranges: ArcSwap<Vec<(u64, u64)>>,
    eytz: ArcSwap<(u64, victory_blood::range_scan::EytzRanges)>,
    seq: std::sync::atomic::AtomicU64,
    chunks: ArcSwap<Vec<(Key, u64, C)>>,
}

impl<C: Clone> Published<C> {
    pub(super) fn new() -> Self {
        Published {
            ranges: ArcSwap::from_pointee(Vec::new()),
            eytz: ArcSwap::from_pointee((u64::MAX, victory_blood::range_scan::EytzRanges::default())),
            seq: std::sync::atomic::AtomicU64::new(0),
            chunks: ArcSwap::from_pointee(Vec::new()),
        }
    }

    /// Call with the book's lock held, after a change to its views or chunks.
    pub(super) fn publish(&self, book: &Book<C>) {
        let ranges = book.owner_ranges();
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Release).wrapping_add(1);
        if crate::resource::range_blood::enabled() {
            let spans = ranges.iter().map(|&(s, l)| (s, s + l)).collect();
            self.eytz.store(Arc::new((seq, victory_blood::range_scan::EytzRanges::from_spans(spans))));
        }
        self.ranges.store(Arc::new(ranges));
        self.chunks.store(Arc::new(book.chunk_list()));
    }

    /// [`Book::readable_end`] without the lock.
    pub(super) fn readable_end(&self, va: u64, end: u64) -> u64 {
        if crate::resource::range_blood::enabled() {
            let seq = self.seq.load(std::sync::atomic::Ordering::Acquire);
            let snap = self.eytz.load();
            if snap.0 == seq {
                let g0 = va / victory_devmem::GRANULE * victory_devmem::GRANULE;
                if let Some(inside_end) = snap.1.readable_one(g0) {
                    return inside_end.min(end);
                }
                if g0 >= end {
                    return end;
                }
                let capped = snap.1.cap_one(g0, end);
                return if capped < end { capped.max(va) } else { end };
            }
        }
        readable_end_in(&self.ranges.load(), va, end)
    }

    /// [`Book::owns_any`] without the lock.
    pub(super) fn owns_any(&self, start: u64, len: u64) -> bool {
        let lo = start / victory_devmem::GRANULE * victory_devmem::GRANULE;
        let hi = start.saturating_add(len);
        let r = self.ranges.load();
        let i = r.partition_point(|&(s, l)| s + l <= lo);
        r.get(i).is_some_and(|&(s, _)| s < hi)
    }

    /// [`Book::chunk_for`] without the lock: `(key, len, chunk)` holding byte `offset` of `backing`.
    pub(super) fn chunk_for(&self, backing: u64, offset: u64) -> Option<(Key, u64, C)> {
        let list = self.chunks.load();
        let i = list.partition_point(|(k, _, _)| *k <= (backing, offset));
        let (k, len, c) = list.get(i.checked_sub(1)?)?;
        (k.0 == backing && offset < k.1 + len).then(|| (*k, *len, c.clone()))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use parking_lot::Mutex;

    use super::*;

    const G: u64 = 64 << 10;

    fn book_with(keys: &[(u64, u64)]) -> Book<u32> {
        let mut b: Book<u32> = Book::default();
        for (i, &(backing, start)) in keys.iter().enumerate() {
            b.insert((backing, start), i as u32, 4 * G);
            let base = 0x20_0000_0000 + i as u64 * 16 * G;
            b.add_views((backing, start), &[(base, 2 * G)]);
        }
        b
    }

    /// Readers of the published copies answer as the book does and are not delayed by a thread that
    /// holds the book's lock for a long make.
    #[test]
    fn readers_do_not_wait_for_a_long_make() {
        let book = Arc::new(Mutex::new(book_with(&[(1, 0), (1, 8 * G), (2, 0)])));
        let publ = Arc::new(Published::<u32>::new());
        publ.publish(&book.lock());
        let (b2, started) = (book.clone(), Arc::new(AtomicU64::new(0)));
        let s2 = started.clone();
        let maker = std::thread::spawn(move || {
            let _held = b2.lock();
            s2.store(1, Relaxed);
            std::thread::sleep(Duration::from_millis(400));
        });
        while started.load(Relaxed) == 0 {
            std::thread::yield_now();
        }
        let t0 = Instant::now();
        let base = 0x20_0000_0000u64;
        for _ in 0..200 {
            assert_eq!(publ.readable_end(base, base + 8 * G), base + 2 * G, "stops at the end of the view stretch");
            assert_eq!(publ.readable_end(base - G, base + 8 * G), base, "stops at the first view");
            assert!(publ.owns_any(base + G, 10) && !publ.owns_any(base + 5 * G, G));
            assert_eq!(publ.chunk_for(1, 9 * G).map(|c| c.0), Some((1, 8 * G)));
            assert!(publ.chunk_for(1, 12 * G).is_none() && publ.chunk_for(3, 0).is_none());
        }
        assert!(t0.elapsed() < Duration::from_millis(150), "readers waited {:?}", t0.elapsed());
        maker.join().unwrap();
    }

    /// Writers that publish under the lock leave the published copy equal to the book: no update is
    /// lost whatever the interleaving.
    #[test]
    fn concurrent_publishers_lose_no_update() {
        let book = Arc::new(Mutex::new(Book::<u32>::default()));
        let publ = Arc::new(Published::<u32>::new());
        let ts: Vec<_> = (0..8u64)
            .map(|t| {
                let (book, publ) = (book.clone(), publ.clone());
                std::thread::spawn(move || {
                    for i in 0..50u64 {
                        let key = (t, i * 8 * G);
                        let mut b = book.lock();
                        b.insert(key, (t * 100 + i) as u32, 4 * G);
                        b.add_views(key, &[(0x30_0000_0000 + (t * 64 + i) * 4 * G, G)]);
                        publ.publish(&b);
                    }
                })
            })
            .collect();
        for t in ts {
            t.join().unwrap();
        }
        let b = book.lock();
        assert_eq!(b.len(), 400);
        for (key, len, c) in b.chunk_list() {
            let (k, l, got) = publ.chunk_for(key.0, key.1 + len - 1).expect("published");
            assert_eq!((k, l, got), (key, len, c));
        }
        let base = 0x30_0000_0000u64;
        for n in (0..8u64).flat_map(|t| (0..50u64).map(move |i| t * 64 + i)) {
            assert!(publ.owns_any(base + n * 4 * G, G), "view {n} missing");
        }
    }
}
