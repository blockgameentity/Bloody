//! One copy per page for work that is recorded but not executed (`VICTORY_VRAM_TILES_COHERENT`,
//! `VICTORY_VRAM_TILES_CHECK`).
//!
//! **The hazard.** A page of title memory has two copies once it is promoted: the host import and
//! the VRAM tile (sparse window). Which one a command names is decided when it is *recorded*
//! (`stamp_device_address`, `root_device_address`, `device_span_for`), from the published tile
//! map. The title records frame N+1 while frame N executes, the promoter publishes whenever it
//! likes, and the tile is a snapshot of the host bytes at upload time. So a producer recorded
//! before a page was promoted writes the host copy while a consumer recorded after it reads the
//! tile (a snapshot from before that write): an indirect-argument buffer is read as zeros and the
//! dispatch does no work (TraceRays `7de70a3e` 15.5 ms -> 0.5 ms with byte-identical SPIR-V). The
//! mirror case is a demotion: tile bytes are read back, a producer recorded earlier still writes
//! the window. A page the GPU only reads has the same bytes behind both addresses, so only pages
//! a GPU command writes (`written` marks) can lose work.
//!
//! **The gate** (`VICTORY_VRAM_TILES_COHERENT=1`, needs `GPU_WRITTEN=1`; off by default). Every
//! resolution that answers a *host* address for a marked page notes it here with the frame. The
//! promoter does not turn such a page into a tile while a host reference is fresher than
//! `VICTORY_VRAM_TILES_COHERENT_QUIET` frames (default 8, more than the frames in flight: a
//! command recorded then has executed). Pages the GPU writes and that are in use every frame stay
//! on the host (coherent, as under `GPU_WRITTEN=0`); pages that go quiet become tiles. A tile that
//! exists answers every later resolution, so nothing flips under a recorded command except by the
//! forced paths (CPU write fault, mixed-view demotion, eviction), which note a host reference of
//! their own range (`note_forced_host`) so the page does not come straight back.
//!
//! **The check** (`VICTORY_VRAM_TILES_CHECK=1`, debug): a ledger of the copy each page last
//! resolved to. A page resolved to the other copy within `FLIGHT` frames is a *split brain*:
//! `vram_tiles.split_brain` (all), `.split_brain_flip` (the tile map was published in between: the
//! race above) and `.split_brain_steady` (no publish in between: two address paths disagree on one
//! page, e.g. a whole-buffer view that stayed on the host and a 12-byte argument read that found
//! its page tiled). The first few are logged with the addresses.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;

/// Frames a command recorded under one resolution can still be unexecuted.
const FLIGHT: u64 = 3;
/// Spans longer than this many pages are kept as ranges, not marked page by page.
const PAGE_MARKS_MOST: u64 = 64;
/// Big host-referenced ranges kept at most.
const BIG_MOST: usize = 256;
const SHARDS: usize = 16;
const LOG_FIRST: u64 = 24;

/// Which copy a resolution named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Host,
    Tile,
}

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_VRAM_TILES_COHERENT=1`: the promotion gate.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VRAM_TILES_COHERENT"))
}

/// Whether dispatches must classify the pages they write (the gate needs it; so does the check, to
/// tell a split of a written page from a harmless one).
pub(crate) fn wants_marks() -> bool {
    enabled() || check_on()
}

fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VRAM_TILES_CHECK"))
}

/// Frames a host reference keeps a written page on the host.
fn quiet() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VRAM_TILES_COHERENT_QUIET")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8)
    })
}

/// Whether resolutions must be reported here (gate or check on, tiles live). One relaxed load
/// when both are off.
#[inline]
pub(crate) fn observing() -> bool {
    static ANY: OnceLock<bool> = OnceLock::new();
    (*ANY.get_or_init(|| enabled() || check_on())) && super::enabled()
}

/// Host references: the frame each page, or each big range, was last answered from the host.
pub(super) struct Refs {
    pages: [Mutex<FxHashMap<u64, u64>>; SHARDS],
    big: Mutex<Vec<(u64, u64, u64)>>,
}

impl Refs {
    pub(super) fn new() -> Self {
        Self { pages: std::array::from_fn(|_| Mutex::new(FxHashMap::default())), big: Mutex::new(Vec::new()) }
    }

    fn shard(&self, page: u64) -> &Mutex<FxHashMap<u64, u64>> {
        &self.pages[(page as usize) & (SHARDS - 1)]
    }

    /// `[lo, hi)` was answered from the host at `frame`.
    pub(super) fn mark(&self, lo: u64, hi: u64, frame: u64) {
        if hi <= lo {
            return;
        }
        let (first, last) = (lo / GRANULE, (hi - 1) / GRANULE);
        if last - first < PAGE_MARKS_MOST {
            for p in first..=last {
                let mut m = self.shard(p).lock();
                let e = m.entry(p).or_insert(frame);
                *e = (*e).max(frame);
            }
            return;
        }
        let (lo, hi) = (first * GRANULE, (last + 1) * GRANULE);
        let mut big = self.big.lock();
        if let Some(e) = big.iter_mut().find(|e| e.0 == lo && e.1 == hi) {
            e.2 = e.2.max(frame);
            return;
        }
        if big.len() >= BIG_MOST {
            // The stalest goes: a long-idle range answers "quiet" soon anyway.
            if let Some(at) = big.iter().enumerate().min_by_key(|(_, e)| e.2).map(|(i, _)| i) {
                big.swap_remove(at);
            }
        }
        big.push((lo, hi, frame));
    }

    /// The newest host reference of the page at `va`, if any.
    pub(super) fn last(&self, va: u64) -> Option<u64> {
        let page = va / GRANULE;
        let a = self.shard(page).lock().get(&page).copied();
        let (lo, hi) = (page * GRANULE, (page + 1) * GRANULE);
        let b = self.big.lock().iter().filter(|e| e.0 < hi && e.1 > lo).map(|e| e.2).max();
        a.max(b)
    }

    /// Whether the page at `va` was answered from the host within `quiet` frames of `now`.
    pub(super) fn hot(&self, va: u64, now: u64, quiet: u64) -> bool {
        self.last(va).is_some_and(|f| f.saturating_add(quiet) > now)
    }

    /// Forgets references older than `quiet` frames (bounded memory).
    pub(super) fn sweep(&self, now: u64, quiet: u64) {
        for s in &self.pages {
            s.lock().retain(|_, f| f.saturating_add(quiet) > now);
        }
        self.big.lock().retain(|e| e.2.saturating_add(quiet) > now);
    }
}

static REFS: OnceLock<Refs> = OnceLock::new();
fn refs() -> &'static Refs {
    REFS.get_or_init(Refs::new)
}

static NOTED: AtomicU64 = AtomicU64::new(0);
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
static SPLIT: AtomicU64 = AtomicU64::new(0);
static SPLIT_FLIP: AtomicU64 = AtomicU64::new(0);
static SPLIT_STEADY: AtomicU64 = AtomicU64::new(0);
static SPLIT_WRITTEN: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);

/// Last answers of this thread (a range is looked at once a frame per thread).
#[derive(Clone, Copy, Default)]
struct Seen {
    lo: u64,
    hi: u64,
    frame: u64,
    tile: bool,
}

const SEEN_SLOTS: usize = 16;
thread_local! {
    static SEEN: std::cell::RefCell<([Seen; SEEN_SLOTS], usize)> =
        const { std::cell::RefCell::new(([Seen { lo: 0, hi: 0, frame: 0, tile: false }; SEEN_SLOTS], 0)) };
}

/// A resolution answered a device address `dev` for the title range `[address, address + len)`.
/// `dev` is what a descriptor or root slot is about to hold.
pub(crate) fn observe_stamp(address: u64, len: u64, dev: u64) {
    if dev < 0x10000 || dev == address {
        return;
    }
    let copy = if super::is_window_bda(dev) { Side::Tile } else { Side::Host };
    observe(address, len.max(1), copy);
}

/// A resolution answered `buffer` (a vertex, index or argument bind).
pub(crate) fn observe_span(address: u64, len: u64, buffer: u64) {
    let tile = window_buffer().is_some_and(|b| b == buffer);
    observe(address, len.max(1), if tile { Side::Tile } else { Side::Host });
}

fn window_buffer() -> Option<u64> {
    static B: OnceLock<u64> = OnceLock::new();
    if let Some(&b) = B.get() {
        return Some(b);
    }
    let q = crate::record::shared()?;
    let (buf, _, _, _) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    Some(*B.get_or_init(|| buf))
}

fn observe(address: u64, len: u64, copy: Side) {
    let frame = crate::frame::current();
    let hi = address.saturating_add(len);
    let repeat = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        let (slots, next) = &mut *s;
        if slots.iter().any(|e| e.frame == frame && e.lo == address && e.hi == hi && e.tile == (copy == Side::Tile)) {
            return true;
        }
        slots[*next % SEEN_SLOTS] = Seen { lo: address, hi, frame, tile: copy == Side::Tile };
        *next = next.wrapping_add(1);
        false
    });
    if repeat {
        return;
    }
    if copy == Side::Host && enabled() {
        NOTED.fetch_add(1, Relaxed);
        refs().mark(address, hi, frame);
    }
    if check_on() {
        check(address, hi, copy, frame);
    }
}

/// A forced path (mixed-view demotion, CPU write) made `[start, start + len)` host memory: it
/// counts as a host reference, so the promoter leaves it alone for a while.
pub(crate) fn note_forced_host(start: u64, len: u64) {
    if enabled() && len != 0 {
        FORCED.fetch_add(1, Relaxed);
        refs().mark(start, start.saturating_add(len), crate::frame::current());
    }
}

/// Whether the promoter must leave the page at `va` on the host for now: the GPU writes it and
/// something recorded within `quiet()` frames named its host copy.
pub(super) fn defer_new(va: u64) -> bool {
    if !enabled() || !super::written::allowed() || !super::written::marked(va) {
        return false;
    }
    let now = crate::frame::current();
    let hot = refs().hot(va, now, quiet());
    if hot {
        DEFERRED.fetch_add(1, Relaxed);
    }
    hot
}

/// [`defer_new`] for any alias of a page.
pub(super) fn any_defer(vas: &[u64]) -> bool {
    vas.iter().any(|&va| defer_new(va))
}

/// Drops stale references (the promoter's tick).
pub(super) fn sweep() {
    if enabled() {
        refs().sweep(crate::frame::current(), quiet().saturating_mul(4));
    }
}

/// What each page last resolved to: `(tile, frame, tile-map generation)`.
type Ledger = Mutex<FxHashMap<u64, (bool, u64, u64)>>;
static LEDGER: OnceLock<Ledger> = OnceLock::new();

/// The pages a check looks at of one span: all of a short one, the ends of a long one.
fn check_pages(lo: u64, hi: u64) -> Vec<u64> {
    let (first, last) = (lo / GRANULE, (hi.max(lo + 1) - 1) / GRANULE);
    if last - first < PAGE_MARKS_MOST {
        (first..=last).collect()
    } else {
        let k = PAGE_MARKS_MOST / 2;
        (first..first + k).chain(last + 1 - k..=last).collect()
    }
}

/// A page last resolved as `prev` (tile?, frame, tile-map generation) now resolves as `tile` at
/// `frame`: `Some(published_between)` when the two answers differ within the frames in flight.
fn split(prev: Option<(bool, u64, u64)>, tile: bool, frame: u64, gen_now: u64) -> Option<bool> {
    let (was_tile, was_frame, was_gen) = prev?;
    (was_tile != tile && was_frame + FLIGHT >= frame).then_some(was_gen != gen_now)
}

fn check(lo: u64, hi: u64, copy: Side, frame: u64) {
    CHECKED.fetch_add(1, Relaxed);
    let tile = copy == Side::Tile;
    let gen_now = super::generation();
    let mut ledger = LEDGER.get_or_init(|| Mutex::new(FxHashMap::default())).lock();
    if ledger.len() > 1 << 20 {
        ledger.retain(|_, v| v.1 + FLIGHT >= frame);
    }
    for page in check_pages(lo, hi) {
        let prev = ledger.insert(page, (tile, frame, gen_now));
        let Some(flip) = split(prev, tile, frame, gen_now) else { continue };
        let (was_tile, was_frame) = prev.map_or((false, 0), |p| (p.0, p.1));
        let n = SPLIT.fetch_add(1, Relaxed);
        if flip { &SPLIT_FLIP } else { &SPLIT_STEADY }.fetch_add(1, Relaxed);
        let written = super::written::marked(page * GRANULE);
        if written {
            SPLIT_WRITTEN.fetch_add(1, Relaxed);
        }
        if n < LOG_FIRST {
            tracing::warn!(
                page = format_args!("{:#x}", page * GRANULE),
                span = format_args!("{lo:#x}..{hi:#x}"),
                was = if was_tile { "tile" } else { "host" },
                now = if tile { "tile" } else { "host" },
                was_frame,
                frame,
                published_between = flip,
                written,
                "vram_tiles: split brain, one page resolved to both copies within the frames in flight"
            );
        }
    }
}

pub(super) fn push_stats(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("coherent.host_refs", &NOTED),
        ("coherent.deferred", &DEFERRED),
        ("coherent.forced_host", &FORCED),
        ("split_brain", &SPLIT),
        ("split_brain_flip", &SPLIT_FLIP),
        ("split_brain_steady", &SPLIT_STEADY),
        ("split_brain_written", &SPLIT_WRITTEN),
        ("check.resolutions", &CHECKED),
    ] {
        out.push((format!("vram_tiles.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_coherent_model.rs"]
mod model;
