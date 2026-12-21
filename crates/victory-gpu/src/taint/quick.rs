//! A lock-free "nothing here" answer for the taint book (`VICTORY_TAINT_QUICK`, default on, `=0` = every call takes the book lock).
//!
//! `taint::skip_indirect` and `skip_draw` run in the `ExecuteIndirect` hook of every job thread, ~3,900 calls a frame
//! (w218: 3.84 M indirect calls in 123 s). Each took the one global `Mutex<Book>` (up to three times: `hit`, `wild_hit`,
//! `extra_hit`, then `any_for_draws` again for the draw kinds), five threads on one lock whose holders also run the dispatch hook's
//! `dropped_info` / `add_extra` / `top_drops`. The lock had no wait timer, and a parked waiter is a `__futex_wait` the critical-path
//! trace could not name. Almost every answer is "nothing": the book holds the frame's tainted ranges and the writes of the
//! policy-skipped dispatches, a few hundred ranges, and an indirect call asks about one argument slot.
//!
//! The book keeps this summary next to its lists: for the frame it describes, a bit per page of every range it was given (three page
//! sizes, 64 KiB / 4 MiB / 256 MiB, a range in the first size that covers it in under 64 pages), a flag for a frame-wide taint and one for
//! a range too big for every size. A query that shares no page with any range, and meets no flag, is answered "nothing" without the lock.
//! The summary may say "maybe" for a range that is gone (a `clear` shrinks a tainted range; its bits stay) or one whose page hashes
//! onto another's bit: the caller then asks the book as before. It never says "nothing" for a range the book holds:
//! [`Quick::note`] sets the bits (under the book lock, before it returns) of every range the book keeps.
//!
//! Frames. The summary describes the frame of its last [`Quick::reset`]; a query for any other frame is "nothing": the book would
//! roll to the queried frame, which clears it (a frame it has not met yet holds nothing; an older one is a thread that lags a frame
//! and gets the same empty answer from a book already on the newer frame).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

/// A range this size or larger (in pages of a level) is held by the next level; past the last it is "huge".
const MAX_PAGES: u64 = 64;
const SHIFTS: [u32; 3] = [16, 22, 28];
const BITS: [u32; 3] = [19, 16, 14];

struct Level {
    words: Box<[AtomicU64]>,
    held: AtomicU32,
}

pub(crate) struct Quick {
    frame: AtomicU64,
    /// Resets so far: a memo of "already noted" is good only under the epoch it was made in (`super::drop_fast`).
    epoch: AtomicU64,
    levels: [Level; 3],
    /// A range bigger than the last level can hold: every query is "maybe" until the next frame.
    huge: AtomicBool,
    /// `add_wild`: every indirect mesh / dispatch of the frame is suspect.
    wild: AtomicBool,
    /// The frame holds tainted ranges or policy writes (what `any_for_draws` answers).
    draws: AtomicBool,
}

fn slot(page: u64, bits: u32) -> (usize, u64) {
    let h = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits);
    ((h >> 6) as usize, 1u64 << (h & 63))
}

fn pages(start: u64, len: u64, shift: u32) -> (u64, u64) {
    let end = start.saturating_add(len.max(1));
    (start >> shift, (end - 1) >> shift)
}

/// Whether the quick path is on (`VICTORY_TAINT_QUICK=0` = off).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAINT_QUICK").is_none_or(|v| v != "0"))
}

impl Quick {
    pub(crate) fn new() -> Self {
        let level = |bits: u32| Level { words: (0..1usize << (bits - 6)).map(|_| AtomicU64::new(0)).collect(), held: AtomicU32::new(0) };
        Self {
            frame: AtomicU64::new(u64::MAX),
            epoch: AtomicU64::new(0),
            levels: [level(BITS[0]), level(BITS[1]), level(BITS[2])],
            huge: AtomicBool::new(false),
            wild: AtomicBool::new(false),
            draws: AtomicBool::new(false),
        }
    }

    /// The book rolled to `frame`: forget the last one's ranges.
    pub(crate) fn reset(&self, frame: u64) {
        for l in &self.levels {
            if l.held.swap(0, Relaxed) != 0 {
                for w in l.words.iter() {
                    w.store(0, Relaxed);
                }
            }
        }
        self.huge.store(false, Relaxed);
        self.wild.store(false, Relaxed);
        self.draws.store(false, Relaxed);
        self.epoch.fetch_add(1, Relaxed);
        self.frame.store(frame, Release);
    }

    /// The book kept `ranges` (`start`, `len`); `draws`: a draw could read them (taint or a policy skip's writes).
    pub(crate) fn note(&self, ranges: &[(u64, u64)], draws: bool) {
        let tbs = super::drop_fast::on(super::drop_fast::QUICK);
        for &(start, len) in ranges {
            match (0..SHIFTS.len()).find(|&l| {
                let p = pages(start, len, SHIFTS[l]);
                p.1 - p.0 < MAX_PAGES
            }) {
                Some(l) => {
                    let (lo, hi) = pages(start, len, SHIFTS[l]);
                    for page in lo..=hi {
                        let (w, m) = slot(page, BITS[l]);
                        // A bit already set leaves its line shared (`VICTORY_TAINT_DROP_FAST`).
                        if !tbs || self.levels[l].words[w].load(Relaxed) & m == 0 {
                            self.levels[l].words[w].fetch_or(m, Relaxed);
                        }
                    }
                    if !tbs || self.levels[l].held.load(Relaxed) == 0 {
                        self.levels[l].held.fetch_add(1, Relaxed);
                    }
                }
                None => self.huge.store(true, Relaxed),
            }
        }
        if draws && !ranges.is_empty() {
            self.draws.store(true, Relaxed);
        }
    }

    /// How many times the summary was reset (read under the book lock to be exact).
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Acquire)
    }

    /// The frame the summary describes.
    pub(crate) fn frame(&self) -> u64 {
        self.frame.load(Acquire)
    }

    pub(crate) fn note_wild(&self) {
        self.wild.store(true, Relaxed);
    }

    /// Whether the book is certain to hold nothing for an indirect call of `kind` over `spans` in `frame`
    /// (`hit`, `wild_hit` and `extra_hit` would all answer `None`).
    pub(crate) fn nothing(&self, frame: u64, kind: u32, spans: &[(u64, u64)]) -> bool {
        if self.frame.load(Acquire) != frame {
            return true;
        }
        if self.huge.load(Relaxed) || (self.wild.load(Relaxed) && matches!(kind, 2 | 10 | 105)) {
            return false;
        }
        for (l, level) in self.levels.iter().enumerate() {
            if level.held.load(Relaxed) == 0 {
                continue;
            }
            for &(start, len) in spans {
                let (lo, hi) = pages(start, len, SHIFTS[l]);
                if hi - lo >= MAX_PAGES {
                    return false;
                }
                for page in lo..=hi {
                    let (w, m) = slot(page, BITS[l]);
                    if level.words[w].load(Relaxed) & m != 0 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether the book is certain to hold nothing a draw could read in `frame` (`any_for_draws` would answer `false`).
    pub(crate) fn no_draws(&self, frame: u64) -> bool {
        self.frame.load(Acquire) != frame || !self.draws.load(Relaxed)
    }
}
