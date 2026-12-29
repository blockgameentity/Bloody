//! `VICTORY_VRAM_SHADOW_STEADY=1` (off by default: a list recorded before a move can keep the old address, and a CPU read-back can see old bytes): every range under 256 KiB that the GPU writes at the same address in
//! nearly every frame is served from VRAM, whatever program writes it.
//!
//! **The cost (w305, per-kernel marks).** 375 distinct ranges are written by compute programs in a run and ~120 of them never left
//! system memory: lists of indirect arguments of 0.7..16 KiB, because their 64 KiB page holds arguments (`vram_tiles_args.rs`) or cools, and
//! because `counters.rs` lets only ranges of at most 1 KiB of a list of programs move. A scattered write over PCIe costs ~55 ns
//! however small it is: `CS_ClearShaderBins` writes 726 records of 12 bytes into two such lists and takes 45 us, eight times a frame, for
//! what is 2 us of work. The indirect clamp and the command processor read the same lists over PCIe afterwards.
//!
//! **What tells a GPU-only range from one the CPU reads back.** The title's readback buffers are rings: `CS_CopyWindFieldToCpuReadableResource`,
//! `CS_BatchReadback`, `CS_GatherDensity*ForReadBack` and the terrain feedback write two or three adjacent ranges in turn, each every second or third
//! frame. A GPU-only range is written in every frame. So: written in at least 9 of 10 frames over [`WINDOW`] frames, and never by
//! a program of [`READ_BACK`]. (The CPU would see bytes at most one tick old, not garbage: `refresh.rs`.)
//!
//! **Why it is off, and what is repaired** (2026-12-26). (1) Ranges with trapped pages moved without a look at the lists on their way: those wrote the
//! host copy, poison and all, and `0x737d2838a0+28800` went home for it in w309, w314 and w323. They are watched now ([`watched`]). (2) A list issued
//! between the copy and the publish of a move lost its writes: `seal.rs` (`VICTORY_SHADOW_SEAL=all` for these). (3) It admits programs nobody looked
//! at, so a CPU reader not in [`READ_BACK`] sees bytes a tick old. That is why the default names the writers instead: `wide.rs`.
//!
//! Coherence is that of the shadows as they are: up to [`SMALL_MAX`] a small one (nothing trapped, compared and refreshed once a tick), above
//! it, and from 16 KiB where four whole pages fit, one that traps its pages. A range the CPU stores into goes home and is banned
//! (`bans.rs`); besides, each try here waits four times as long as the last.
//!
//! Counters `vram_shadow.steady.{seen,looking,made,refused,unsteady,full,read_back}`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};

use parking_lot::Mutex;

use super::MIN_PAGES;
use super::plan::Plan;

/// The longest range that gets a small (untrapped) shadow here.
pub(crate) const SMALL_MAX: u64 = 32 << 10;
/// The shortest one worth trapped pages.
const TRAP_MIN: u64 = MIN_PAGES * super::plan::PAGE;
/// Small shadows alive at once with this on.
pub(super) const SMALL_CAP: usize = 384;
/// Frames a range is watched before it is called steady.
const WINDOW: u64 = 90;
/// A range not written for this many frames is not steady, however it did before.
const FORGET: u64 = 8;
const BOOK_MOST: usize = 8192;
const RETRY_MS: u64 = 4_000;
const RETRY_MOST_MS: u64 = 256_000;

/// Programs whose output the CPU reads (the title's own names say so), by hash prefix, sorted.
const READ_BACK: [&str; 15] = [
    "065f7f6b", "3610e7a9", "368deae4", "4af2ea47", "6128837e", "73d5ba05", "79f51a47", "7a2a499d", "93d593c3", "9de9cd34", "c4dc0041", "d9653f9c",
    "dfb050ff", "e5ce2980", "f6a183dd",
];

fn env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_SHADOW_STEADY").is_some_and(|v| v == "1") && super::counters::enabled())
}

pub(super) fn enabled() -> bool {
    env_enabled() || (super::knobs::promote_v4::steady_any_enabled() && super::counters::enabled())
}

/// Strict trapped steady plan for V4 opt-in (`VICTORY_PROMOTE_V4_STEADY_TRAPPED=1`):
/// requires `>= MIN_PAGES` whole pages, 4 KiB page-aligned start/end (zero sub-page edges),
/// and `< counters::LONGEST` so `watched(start, len)` always covers it via `watches_medium`.
pub(super) fn strict_trapped_plan(start: u64, len: u64) -> Option<Plan> {
    if len < TRAP_MIN || len >= super::counters::LONGEST {
        return None;
    }
    let p = Plan::of(start, len, len, super::min_bytes(), MIN_PAGES).ok()?;
    p.edges().is_empty().then_some(p)
}

/// Whether `steady.rs` allows `[start, start + len)` under the active mode.
/// Under `VICTORY_PROMOTE_V4=1` alone, steady promotion is OFF; trapped steady ranges require
/// `VICTORY_PROMOTE_V4_STEADY_TRAPPED=1` (with strict alignment + `< LONGEST` invariants),
/// and small untrapped steady ranges require `VICTORY_PROMOTE_V4_STEADY_SMALL=1`.
pub(super) fn v4_allows_range(start: u64, len: u64) -> bool {
    if env_enabled() {
        return true;
    }
    if !super::knobs::promote_v4::enabled() {
        return false;
    }
    if super::knobs::promote_v4::steady_small_enabled() && plan(start, len).is_some_and(|p| p.is_small()) {
        return true;
    }
    super::knobs::promote_v4::steady_trapped_enabled() && strict_trapped_plan(start, len).is_some()
}

#[inline]
fn window_frames() -> u64 {
    if super::knobs::promote_v4::enabled() { super::knobs::promote_v4::STEADY_WINDOW } else { WINDOW }
}

#[inline]
fn book_most() -> usize {
    if super::knobs::promote_v4::enabled() { super::knobs::promote_v4::STEADY_BOOK_MOST } else { BOOK_MOST }
}

pub(super) fn reads_back(hash: &str) -> bool {
    hash.get(..8).is_some_and(|h| READ_BACK.binary_search(&h).is_ok())
}

/// Read-only peek of `BOOK` for diagnostics: returns `Some((steady, read_back))` if tracked.
pub(super) fn status(start: u64, len: u64) -> Option<(bool, bool)> {
    BOOK.lock().get(&(start, len)).map(|s| (s.steady, s.read_back))
}

/// The plan of `[start, start + len)`: small, or with trapped pages where enough of them fit.
pub(super) fn plan(start: u64, len: u64) -> Option<Plan> {
    if len >= TRAP_MIN
        && let Ok(p) = Plan::of(start, len, len, super::min_bytes(), MIN_PAGES)
    {
        return Some(p);
    }
    Plan::small(start, len, 4, SMALL_MAX).ok()
}

/// Whether the range moves only after its lists were looked at: a small one always, one with trapped pages unless `VICTORY_SHADOW_MEDIUM_WATCH=0`.
pub(super) fn watched(start: u64, len: u64) -> bool {
    plan(start, len).is_some_and(|p| p.is_small()) || super::counters::watches_medium(len)
}

#[derive(Clone, Copy, Debug)]
struct Seen {
    /// The frames of the running window, and how many of them wrote the range.
    first: u64,
    last: u64,
    hits: u64,
    steady: bool,
    /// Some program that writes it is a [`READ_BACK`] one: never.
    read_back: bool,
    /// The recorded tables are looked at for it (`counters::sighted`).
    looking: bool,
    tries: u32,
    not_before: u64,
}

impl Seen {
    fn new(frame: u64) -> Seen {
        Seen { first: frame, last: frame, hits: 1, steady: false, read_back: false, looking: false, tries: 0, not_before: 0 }
    }

    fn hit(&mut self, frame: u64) {
        if frame <= self.last {
            return;
        }
        if frame - self.last > FORGET {
            (self.first, self.hits, self.steady) = (frame, 0, false);
        }
        self.last = frame;
        self.hits += 1;
        let span = frame - self.first + 1;
        let window = window_frames();
        if span >= window {
            self.steady = self.hits * 10 >= span * 9;
            if self.steady && super::knobs::promote_v4::enabled() && window < WINDOW {
                super::knobs::promote_v4::note_steady_fast_window();
            }
            if !self.steady {
                UNSTEADY.fetch_add(1, Relaxed);
            }
            (self.first, self.hits) = (frame, 1);
        }
    }

    fn ripe(&self, frame: u64, now: u64) -> bool {
        self.steady && !self.read_back && now >= self.not_before && frame.saturating_sub(self.last) <= FORGET
    }

    fn tried(&mut self, now: u64) {
        self.not_before = now + RETRY_MS.saturating_mul(4u64.saturating_pow(self.tries)).min(RETRY_MOST_MS);
        self.tries += 1;
        self.looking = false;
    }
}

static BOOK: LazyLock<Mutex<HashMap<(u64, u64), Seen>>> = LazyLock::new(Default::default);
/// The frame [`make_room`] last ran in.
static SWEPT: AtomicU64 = AtomicU64::new(u64::MAX);
static FULL: AtomicU64 = AtomicU64::new(0);
static LOOKING: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNSTEADY: AtomicU64 = AtomicU64::new(0);

/// A dispatch recorded in `frame` writes `ranges`; `read_back`: by a program of [`READ_BACK`].
pub(super) fn note(ranges: &[(u64, u64)], frame: u64, read_back: bool) {
    let mut book = BOOK.lock();
    let cap = book_most();
    for &(start, len) in ranges {
        if !v4_allows_range(start, len) {
            super::knobs::promote_v4::note_steady_small_skipped();
            continue;
        }
        if let Some(s) = book.get_mut(&(start, len)) {
            s.hit(frame);
            s.read_back |= read_back;
            continue;
        }
        if book.len() >= cap {
            if SWEPT.swap(frame, Relaxed) != frame {
                make_room(&mut book, frame);
            }
            if book.len() >= cap {
                FULL.fetch_add(1, Relaxed);
                continue;
            }
        }
        let mut s = Seen::new(frame);
        s.read_back = read_back;
        book.insert((start, len), s);
    }
}

/// The title's arenas give a new address every frame (w308: they filled a book of 2,048 ranges, and nothing new was looked at after that):
/// what is not written any more goes, but for a range that was tried (its next try is far off for a reason).
fn make_room(book: &mut HashMap<(u64, u64), Seen>, frame: u64) {
    book.retain(|_, s| frame.saturating_sub(s.last) <= FORGET || s.tries > 0 && frame.saturating_sub(s.last) <= 64 * WINDOW);
}

/// The ranges to shadow now (the worker's tick). A small one is first watched until every list on its way was looked at.
pub(super) fn ripe(frame: u64) -> Vec<(u64, u64)> {
    if !enabled() {
        return Vec::new();
    }
    let now = super::bans::now_ms();
    let due: Vec<(u64, u64)> = BOOK.lock().iter().filter(|(_, s)| s.ripe(frame, now)).map(|(k, _)| *k).collect();
    let mut out = Vec::new();
    for (start, len) in due {
        if super::serves(start, len) {
            continue;
        }
        if !v4_allows_range(start, len) {
            super::knobs::promote_v4::note_steady_small_skipped();
            continue;
        }
        let small = plan(start, len).is_some_and(|p| p.is_small());
        if !small && !env_enabled() {
            let Some(p) = strict_trapped_plan(start, len) else {
                continue;
            };
            if super::standing::would_block(&p) || super::screen::would_ban(start, len, false) || super::tiled::stays(&p) {
                continue;
            }
        }
        if watched(start, len) {
            let first = BOOK.lock().get_mut(&(start, len)).is_some_and(|s| !std::mem::replace(&mut s.looking, true));
            if first {
                if small && super::standing::in_arena(start, len) {
                    tried(start, len, false);
                    continue;
                }
                LOOKING.fetch_add(1, Relaxed);
                super::counters::sighted(start, len, super::delay_ms());
            }
            if !super::counters::may_move(start, len) {
                super::counters::still_waiting(start, len);
                continue;
            }
        }
        if !small && super::knobs::promote_v4::enabled() {
            super::knobs::promote_v4::note_steady_trapped_admitted();
        }
        out.push((start, len));
    }
    out
}

/// A shadow was tried for the range.
pub(super) fn tried(start: u64, len: u64, made: bool) {
    if let Some(s) = BOOK.lock().get_mut(&(start, len)) {
        s.tried(super::bans::now_ms());
    }
    (if made { &MADE } else { &REFUSED }).fetch_add(1, Relaxed);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let (seen, read_back) = {
        let b = BOOK.lock();
        (b.len() as u64, b.values().filter(|s| s.read_back).count() as u64)
    };
    let c = |v: &AtomicU64| v.load(Relaxed);
    for (n, v) in [("seen", seen), ("read_back", read_back), ("looking", c(&LOOKING)), ("made", c(&MADE)), ("refused", c(&REFUSED)), ("unsteady", c(&UNSTEADY)), ("full", c(&FULL))] {
        out.push((format!("vram_shadow.steady.{n}"), v));
    }
}

#[cfg(test)]
pub(super) struct TestSeen(Seen);

#[cfg(test)]
pub(super) fn test_seen(frame: u64) -> TestSeen {
    TestSeen(Seen::new(frame))
}

#[cfg(test)]
impl TestSeen {
    pub(super) fn hit(&mut self, frame: u64) {
        self.0.hit(frame);
    }

    pub(super) fn is_steady_for_test(&self) -> bool {
        self.0.steady
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(frames: impl Iterator<Item = u64>) -> Seen {
        let mut it = frames;
        let mut s = Seen::new(it.next().unwrap());
        it.for_each(|f| s.hit(f));
        s
    }

    #[test]
    fn a_range_written_every_frame_is_steady_after_the_window() {
        assert!(!run(10..10 + WINDOW - 1).ripe(98, 0));
        let s = run(10..10 + WINDOW);
        assert!(s.ripe(100, 0));
        assert!(!s.ripe(100 + 2 * FORGET, 0), "not written any more");
        assert!(run((10..200).filter(|f| f % 20 != 0)).steady, "one frame in twenty may miss");
    }

    #[test]
    fn a_readback_ring_never_is() {
        for turns in 2..=3 {
            assert!(!run((0..2000).filter(|f| f % turns == 0)).steady, "one of {turns} buffers");
        }
        let mut s = run(0..500);
        s.read_back = true;
        assert!(!s.ripe(499, 0));
        assert!(reads_back("93d593c376500fca") && !reads_back("40c2f6963109560f"));
        assert!(READ_BACK.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn a_pause_starts_the_count_again_and_the_same_frame_counts_once() {
        let mut s = run(0..WINDOW);
        assert!(s.steady);
        s.hit(WINDOW + 50);
        assert!(!s.steady && s.hits == 1);
        s.hit(WINDOW + 50);
        s.hit(WINDOW + 49);
        assert_eq!(s.hits, 1);
    }

    #[test]
    fn a_full_book_drops_what_is_not_written_any_more() {
        let mut book: HashMap<_, _> = (0..100u64).map(|i| ((i * 64, 32), run(i..=i))).collect();
        let mut tried = run(0..WINDOW);
        tried.tried(0);
        book.insert((1 << 20, 4096), tried);
        make_room(&mut book, 99);
        assert_eq!(book.len(), FORGET as usize + 2, "the last frames and the tried one");
        assert!(book.contains_key(&(1 << 20, 4096)));
    }

    #[test]
    fn each_try_waits_four_times_longer() {
        let mut s = run(0..WINDOW);
        let mut waits = Vec::new();
        for _ in 0..6 {
            s.tried(1000);
            waits.push(s.not_before - 1000);
        }
        assert_eq!(waits, [4_000, 16_000, 64_000, 256_000, 256_000, 256_000]);
        assert!(!s.ripe(WINDOW, 1000) && s.ripe(WINDOW, 257_000));
    }

    #[test]
    fn a_range_traps_pages_only_where_four_fit() {
        let small = |s, l| plan(s, l).map(|p| p.is_small());
        assert_eq!(small(0x7383f47ec0, 11_616), Some(true));
        assert_eq!(small(0x737768c000, 8_192), Some(true));
        assert_eq!(small(0x7377688000, 16_384), Some(false), "aligned: four whole pages");
        assert_eq!(small(0x7344aee200, 16_384), Some(true), "three whole pages");
        assert_eq!(small(0x734d403c00, 245_520), Some(false));
        assert_eq!(small(0x7340e40800, 32_768), Some(false));
    }
}
