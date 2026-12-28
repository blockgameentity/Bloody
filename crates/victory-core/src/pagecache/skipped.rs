//! Reads whose cache drop was skipped, dropped once memory gets short (`VICTORY_DROP_SKIPPED`, runtime, on, `=0` = old, no
//! warm; part of `VICTORY_HOST_SLIM=1`).
//!
//! [`super::drop_range_pressed`] leaves a range in the page cache while there is room, and nothing came back for it: in
//! w406 the first 30,022 reads of the title's packs stayed for good, about 3.5 GiB at 20-40 s and still 1.3 GiB at 90 s,
//! beside the same data in title memory. The kernel then had to reclaim it while the title allocated. w365, which
//! skipped nothing, held about none.
//!
//! Here a skipped range is written down (16 bytes, one open file per pack). The `cache-late` thread looks every
//! [`LOOK`] and, once the rule that made the skip says "drop", drops them all, at most [`STEP`] a call with a pause
//! between. With room to spare nothing changes: the cache stays and serves reads made again.
//!
//! Counters `pagecache.skipped.*`: `held_bytes` (written down, not dropped yet; ranges read twice count twice until they
//! are merged), `held_peak_bytes`, `noted_bytes`, `dropped_bytes` (after merging), `refused_bytes` (book full), `drains`,
//! `drain_max_us`.

use std::collections::HashMap;
use std::fs::File;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// How often the thread asks whether memory is short.
const LOOK: Duration = Duration::from_millis(250);
/// The most one advise call covers, and the rest after each such amount.
const STEP: u64 = 64 << 20;
const PAUSE: Duration = Duration::from_millis(2);
/// Files held open: one descriptor each, well under a 1024 descriptor limit.
const MAX_FILES: usize = 128;
/// Ranges held: 1 MiB of memory.
const MAX_RANGES: usize = 1 << 16;
/// Under `VICTORY_HOST_TRIM_V2=1`, cap deferred read-once pack page-cache retention at 256 MiB
/// so pages are gently advised out in [`STEP`] chunks *before* kernel direct reclaim hits.
const CAP_BYTES_V2: u64 = 256 << 20;

struct Kept {
    file: File,
    ranges: Vec<(u64, u64)>,
}

#[derive(Default)]
struct State {
    /// By (device, inode): the open file keeps the inode from being given to another.
    files: HashMap<(u64, u64), Kept>,
    ranges: usize,
    bytes: u64,
}

#[derive(Default)]
pub(super) struct Book {
    state: Mutex<State>,
    held_peak: AtomicU64,
    noted: AtomicU64,
    dropped: AtomicU64,
    refused: AtomicU64,
    drains: AtomicU64,
    cap_drains: AtomicU64,
    drain_max_us: AtomicU64,
}

/// Sorts `ranges` and joins those that overlap or touch.
fn merge(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, kept| {
        let joins = next.0 <= kept.1;
        if joins {
            kept.1 = kept.1.max(next.1);
        }
        joins
    });
}

fn sum(ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|(a, b)| b - a).sum()
}

impl State {
    /// Joins what can be joined, so the book holds each byte once.
    fn compact(&mut self) {
        (self.ranges, self.bytes) = (0, 0);
        for kept in self.files.values_mut() {
            merge(&mut kept.ranges);
            self.ranges += kept.ranges.len();
            self.bytes += sum(&kept.ranges);
        }
    }

    /// `false` = no room, or the file could not be told apart or duplicated.
    fn add(&mut self, file: &File, start: u64, end: u64, most: usize) -> bool {
        let Some(key) = file_key(file) else { return false };
        if self.ranges >= most {
            self.compact();
            // Compacting again for a handful of free places would cost a sort a read.
            if self.ranges > most / 2 {
                return false;
            }
        }
        if !self.files.contains_key(&key) {
            if self.files.len() >= MAX_FILES {
                return false;
            }
            let Ok(file) = file.try_clone() else { return false };
            self.files.insert(key, Kept { file, ranges: Vec::new() });
        }
        let Some(kept) = self.files.get_mut(&key) else { return false };
        match kept.ranges.last_mut() {
            // Packs are mostly read forwards.
            Some(last) if last.1 == start => last.1 = end,
            _ => {
                kept.ranges.push((start, end));
                self.ranges += 1;
            }
        }
        self.bytes += end - start;
        true
    }
}

fn file_key(file: &File) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        file.metadata().ok().map(|m| (m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        None
    }
}

impl Book {
    pub(super) fn note(&self, file: &File, start: u64, len: u64) {
        self.note_up_to(file, start, len, MAX_RANGES);
    }

    fn note_up_to(&self, file: &File, start: u64, len: u64, most: usize) {
        let Some(end) = start.checked_add(len).filter(|&end| end > start) else { return };
        let mut s = self.state.lock();
        if s.add(file, start, end, most) {
            self.noted.fetch_add(len, Relaxed);
            self.held_peak.fetch_max(s.bytes, Relaxed);
        } else {
            self.refused.fetch_add(len, Relaxed);
        }
    }

    /// Hands every range written down to `drop_range(file, offset, len)`, pausing `pause` after each [`STEP`].
    /// The book is free for new ranges meanwhile.
    fn drain(&self, drop_range: impl Fn(&File, u64, u64), pause: Duration) {
        let mut taken = std::mem::take(&mut *self.state.lock());
        if taken.files.is_empty() {
            return;
        }
        let began = Instant::now();
        taken.compact();
        let mut since_pause = 0;
        for kept in taken.files.values() {
            for &(mut at, end) in &kept.ranges {
                while at < end {
                    let n = (end - at).min(STEP);
                    drop_range(&kept.file, at, n);
                    at += n;
                    since_pause += n;
                    if since_pause >= STEP {
                        since_pause = 0;
                        std::thread::sleep(pause);
                    }
                }
            }
        }
        self.dropped.fetch_add(taken.bytes, Relaxed);
        self.drains.fetch_add(1, Relaxed);
        self.drain_max_us.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    }

    fn should_drain(&self, pressed: bool, cap_bytes: Option<u64>) -> (bool, bool) {
        let s = self.state.lock();
        if s.ranges == 0 {
            return (false, false);
        }
        if pressed {
            return (true, false);
        }
        let over_cap = cap_bytes.is_some_and(|cap| s.bytes >= cap);
        (over_cap, over_cap)
    }

    fn run(&self) {
        let cap_bytes = crate::slim::host_trim_v2().then_some(CAP_BYTES_V2);
        loop {
            std::thread::sleep(LOOK);
            let (drain, by_cap) = self.should_drain(super::pressed_now(), cap_bytes);
            if drain {
                if by_cap {
                    self.cap_drains.fetch_add(1, Relaxed);
                }
                self.drain(super::drop_range, PAUSE);
            }
        }
    }
}

static BOOK: OnceLock<Option<&'static Book>> = OnceLock::new();

/// The book with its thread running, or `None`: skipped ranges are forgotten, as before.
#[inline]
pub(super) fn book() -> Option<&'static Book> {
    *BOOK.get_or_init(|| {
        let wanted = cfg!(all(unix, target_env = "gnu")) && super::enabled() && crate::slim::wanted("VICTORY_DROP_SKIPPED");
        if !wanted {
            return None;
        }
        let book: &'static Book = Box::leak(Box::default());
        std::thread::Builder::new().name("cache-late".into()).spawn(|| book.run()).is_ok().then_some(book)
    })
}

/// `pagecache.skipped.*`, only once a range was skipped with the switch on.
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let Some(Some(book)) = BOOK.get() else { return };
    let held = book.state.lock().bytes;
    out.push(("pagecache.skipped.held_bytes".to_owned(), held));
    for (name, value) in [
        ("held_peak_bytes", &book.held_peak),
        ("noted_bytes", &book.noted),
        ("dropped_bytes", &book.dropped),
        ("refused_bytes", &book.refused),
        ("drains", &book.drains),
        ("cap_drains", &book.cap_drains),
        ("drain_max_us", &book.drain_max_us),
    ] {
        out.push((format!("pagecache.skipped.{name}"), value.load(Relaxed)));
    }
}

#[cfg(all(test, unix))]
#[path = "skipped_tests.rs"]
mod tests;
