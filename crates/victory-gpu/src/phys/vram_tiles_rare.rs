//! A page the GPU wrote *once* stays where it is until that write has run (`VICTORY_VRAM_TILES_RARE_WRITES`, default on, `=0` = off).
//!
//! **The hole.** Which copy of a page a dispatch writes (host import or VRAM tile) is decided when it is recorded; the promoter copies the
//! host bytes whenever it likes. A write recorded against the host and run after that copy is in the host page only, and every later reader
//! gets the tile (`vram_tiles_coherent`). For data written every frame that is one bad frame. For data written once it is for good:
//! `ped_standard_head_cs:CS_ComputeBlendshapeMappings` runs once a head and its map is read every frame after (w286: four maps, all written
//! while their page was host memory, one of the pages a tile 2.5 s later). A lost map is the intermittent cop's head drawn as a slab.
//!
//! **The rule.** A range counts as rarely written when no dispatch or copy wrote it in the last [`STREAK`] frames. Such a write holds the pages it
//! touches on the host for [`QUIET`] frames (a command recorded then has run), and a promotion whose copy was under way is taken back before it
//! is published (until then every address answer was the host's). Ranges written frame after frame hold nothing, so hot pages become tiles as
//! before; that is what the broad gate (`VICTORY_VRAM_TILES_COHERENT`) cost. A page that gets a new range every frame (a ring) is held for
//! [`HOLD_MOST`] frames, then no more until it had a gap.
//!
//! **The way back** (`VICTORY_VRAM_TILES_RARE_KEEP`, default on, `=0` = the tile goes home). A write recorded against a *tile* is lost as well when a
//! CPU touch of the same 64 KiB sends the tile home before the write is submitted: w427 lost the head map at `0x7342e64bc0` so, and the head was
//! broken for the whole run. While a rare write holds the page the tile stays: a CPU read gets a snapshot, a CPU write goes the way of a seam
//! page (`vram_tiles_seam.rs`: its bytes go up before the next submission, nothing around them).
//!
//! Not covered: the few microseconds between a dispatch's address answer and its note here, draws, root UAVs of unknown length, and
//! tiles that go home for another reason than a CPU touch (a remap, a mixed view, the budget).

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;

/// Frames after which a recorded command has run.
pub(super) const QUIET: u64 = 8;
/// A range written again within this many frames is written "frame after frame".
pub(super) const STREAK: u64 = 64;
/// Most frames in a row a page is held.
pub(super) const HOLD_MOST: u64 = 120;
/// A thread tells the shared book about a range it sees every frame this often (well inside [`STREAK`]).
const REFRESH: u64 = 16;
/// Longer ranges are arenas or windows, not one kernel's output.
const LEN_MOST: u64 = 64 * GRANULE;
const SHARDS: usize = 16;
const MEMO: usize = 1024;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::written::allowed() && std::env::var_os("VICTORY_VRAM_TILES_RARE_WRITES").is_none_or(|v| v != "0"))
}

/// First and last frame of a page's current run of rare writes.
#[derive(Clone, Copy)]
struct Hold {
    first: u64,
    last: u64,
}

#[derive(Default)]
struct Shard {
    /// `(start, len)` -> the last frame it was written, as far as told.
    ranges: FxHashMap<(u64, u64), u64>,
    pages: FxHashMap<u64, Hold>,
}

pub(super) struct Book {
    shards: [Mutex<Shard>; SHARDS],
    any: AtomicBool,
}

fn shard_of(page: u64) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 60) as usize & (SHARDS - 1)
}

impl Book {
    pub(super) fn new() -> Self {
        Self { shards: std::array::from_fn(|_| Mutex::default()), any: AtomicBool::new(false) }
    }

    /// `[start, start + len)` is written by a command recorded in `frame`. Whether that was a rare write.
    pub(super) fn write(&self, start: u64, len: u64, frame: u64) -> bool {
        if len == 0 || len > LEN_MOST {
            return false;
        }
        let (lo, hi) = (start / GRANULE, (start + (len - 1)) / GRANULE);
        {
            let mut s = self.shards[shard_of(lo)].lock();
            if s.ranges.len() > 1 << 14 {
                s.ranges.retain(|_, f| *f + STREAK >= frame);
            }
            let before = s.ranges.insert((start, len), frame);
            if let Some(f) = before {
                if f > frame {
                    s.ranges.insert((start, len), f);
                }
                if f + STREAK >= frame {
                    return false;
                }
            }
        }
        for page in lo..=hi {
            let mut s = self.shards[shard_of(page)].lock();
            if s.pages.len() > 1 << 14 {
                s.pages.retain(|_, h| h.last + QUIET > frame);
            }
            let h = s.pages.entry(page).or_insert(Hold { first: frame, last: frame });
            if h.last + QUIET <= frame {
                h.first = frame;
            }
            h.last = h.last.max(frame);
        }
        self.any.store(true, Release);
        true
    }

    /// Whether the page at `va` must not change its copy in `now`.
    pub(super) fn held(&self, va: u64, now: u64) -> bool {
        if !self.any.load(Acquire) {
            return false;
        }
        let page = va / GRANULE;
        self.shards[shard_of(page)].lock().pages.get(&page).is_some_and(|h| h.last + QUIET > now && h.first + HOLD_MOST > now)
    }
}

/// What a thread remembers of the write lists it told the book: key, last frame seen, last frame told.
struct Memo(Vec<(u64, u64, u64)>);

impl Memo {
    /// Whether the book must hear of this list now.
    fn tell(&mut self, key: u64, frame: u64) -> bool {
        if self.0.is_empty() {
            self.0.resize(MEMO, (0, 0, 0));
        }
        let e = &mut self.0[(key >> 8) as usize % MEMO];
        if e.0 == key && e.2 + REFRESH > frame {
            e.1 = frame;
            return false;
        }
        *e = (key, frame, frame);
        true
    }
}

fn book() -> &'static Book {
    static B: OnceLock<Book> = OnceLock::new();
    B.get_or_init(|| {
        crate::counters::register_provider(|out| {
            for (name, n) in [("rare", &RARE), ("held", &HELD), ("taken_back", &TAKEN_BACK), ("sent_home", &SENT_HOME), ("kept", &KEPT)] {
                out.push((format!("vram_tiles.rare_writes.{name}"), n.load(Relaxed)));
            }
        });
        Book::new()
    })
}

static RARE: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static TAKEN_BACK: AtomicU64 = AtomicU64::new(0);
static SENT_HOME: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);

/// A dispatch or buffer copy being recorded writes these ranges.
pub(crate) fn note(ranges: &[(u64, u64)]) {
    if ranges.is_empty() || !enabled() {
        return;
    }
    thread_local!(static SEEN: RefCell<Memo> = const { RefCell::new(Memo(Vec::new())) });
    let frame = crate::frame::current();
    let key = super::super::note_repeat::Repeat::key(ranges);
    if !SEEN.with(|m| m.borrow_mut().tell(key, frame)) {
        return;
    }
    let rare = ranges.iter().filter(|r| book().write(r.0, r.1, frame)).count();
    if rare != 0 {
        RARE.fetch_add(rare as u64, Relaxed);
    }
}

/// Whether the promoter must leave the page at `va` where it is for now.
pub(super) fn holds(va: u64) -> bool {
    let held = enabled() && book().held(va, crate::frame::current());
    if held {
        HELD.fetch_add(1, Relaxed);
    }
    held
}

/// [`holds`] for a tile whose copy is made and which nobody has been told of yet: `true` takes it back.
pub(super) fn take_back(vas: impl IntoIterator<Item = u64>) -> bool {
    let back = vas.into_iter().any(holds);
    if back {
        TAKEN_BACK.fetch_add(1, Relaxed);
    }
    back
}

/// Whether a CPU touch must leave the tile at these addresses where it is: a rare write recorded against it may not have run.
pub(super) fn keeps(vas: impl IntoIterator<Item = u64>) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| enabled() && std::env::var_os("VICTORY_VRAM_TILES_RARE_KEEP").is_none_or(|v| v != "0")) {
        return false;
    }
    let now = crate::frame::current();
    vas.into_iter().any(|va| book().held(va, now))
}

/// A CPU write to such a tile took the seam way.
pub(super) fn kept() {
    KEPT.fetch_add(1, Relaxed);
}

/// A CPU touch sends the tile at `va` home. A rare write that still holds the page was recorded against the tile (nothing promotes a held page):
/// if it has not been submitted it is lost. Counted only (`vram_tiles.rare_writes.sent_home`).
pub(super) fn sent_home(va: u64) {
    if enabled() && book().held(va, crate::frame::current()) {
        let n = SENT_HOME.fetch_add(1, Relaxed);
        if n < 16 {
            tracing::warn!(page = format_args!("{:#x}", va & !(GRANULE - 1)), n, "vram_tiles: a tile a dispatch wrote once in the last frames goes back to host memory");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = GRANULE;

    #[test]
    fn a_first_write_holds_its_pages_until_it_has_run() {
        let b = Book::new();
        assert!(!b.held(10 * P, 100));
        assert!(b.write(10 * P + 0x5930, 26_744, 100));
        for f in 100..100 + QUIET {
            assert!(b.held(10 * P, f) && b.held(10 * P + 77, f), "frame {f}");
        }
        assert!(!b.held(10 * P, 100 + QUIET));
        assert!(!b.held(11 * P, 100) && !b.held(9 * P, 100));
        assert!(b.write(20 * P + P - 4, 8, 100));
        assert!(b.held(20 * P, 101) && b.held(21 * P, 101), "both pages of a range across an edge");
    }

    #[test]
    fn a_range_written_every_frame_holds_its_page_only_at_first() {
        let b = Book::new();
        for f in 0..500 {
            assert_eq!(b.write(P, 256, f), f == 0);
            assert_eq!(b.held(P, f), f < QUIET, "frame {f}");
        }
        assert!(!b.write(P, 256, 499 + STREAK));
        assert!(b.write(P, 256, 499 + 2 * STREAK + 1), "after a gap it is rare again");
    }

    #[test]
    fn a_one_time_write_beside_a_hot_range_still_holds_the_page() {
        let b = Book::new();
        for f in 0..50 {
            b.write(P, 256, f);
        }
        assert!(!b.held(P, 49));
        assert!(b.write(P + 0x1000, 64, 50));
        b.write(P, 256, 50);
        assert!(b.held(P, 50 + QUIET - 1) && !b.held(P, 50 + QUIET));
    }

    #[test]
    fn a_page_with_a_new_range_every_frame_is_not_held_for_ever() {
        let b = Book::new();
        for f in 0..1000 {
            b.write(P + f * 8, 8, f);
            assert_eq!(b.held(P, f), f < HOLD_MOST, "frame {f}");
        }
        assert!(b.write(P + 0x9000, 8, 1000 + QUIET));
        assert!(b.held(P, 1000 + QUIET), "a gap starts it again");
    }

    #[test]
    fn a_thread_tells_the_book_often_enough_for_a_streak() {
        assert!(REFRESH + QUIET < STREAK);
        let (b, mut m) = (Book::new(), Memo(Vec::new()));
        let mut rare = 0;
        for f in 1000..2000 {
            if m.tell(0x1234_5601, f) && b.write(P, 64, f) {
                rare += 1;
            }
        }
        assert_eq!(rare, 1);
        assert!(Memo(Vec::new()).tell(0x1234_5601, 2000));
        assert!(!b.write(P, 64, 2000), "another thread takes the list over: still a streak");
    }

    /// w427: the map's write is recorded against the tile, the CPU writes elsewhere in the page, then the write runs.
    #[test]
    fn a_cpu_write_beside_a_recorded_one_time_write_loses_neither() {
        use super::super::seam_model::SeamPage;
        let (map, cpu) = (0x4bc0..0x4bc0 + 6828, 0x100..0x140);
        // The tile and the host page after the clear and a snapshot.
        let mut vram = vec![0u8; P as usize];
        vram[map.clone()].fill(0xff);
        let mut host = vram.clone();
        let mut page = SeamPage::default();
        assert!(page.begin_write(&host));
        host[cpu.clone()].fill(7);
        // Before the submission: only the CPU's bytes go up.
        for (a, b) in page.deltas(&host) {
            vram[a..b].copy_from_slice(&host[a..b]);
        }
        page.synced();
        vram[map.clone()].fill(3);
        assert!(vram[map.clone()].iter().all(|&b| b == 3) && vram[cpu.clone()].iter().all(|&b| b == 7));
        // Sent home instead, every reader has the host page, and the write went to the slot.
        assert!(host[map].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn long_and_empty_ranges_hold_nothing() {
        let b = Book::new();
        assert!(!b.write(P, 0, 5) && !b.write(P, LEN_MOST + 1, 5));
        assert!(!b.held(P, 5));
    }
}
