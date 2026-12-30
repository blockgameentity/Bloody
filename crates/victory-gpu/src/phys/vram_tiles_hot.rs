//! Hot-first promotion for `vram_tiles` (`VICTORY_VRAM_PROMOTE_HOT=1`, off by default).
//!
//! **Why (w134 plain, `placement rt`: host PCIe read 439 MB / write 235 MB a frame, 396 / 226 of it
//! `not_promoted`).** Nothing refuses those bytes: with `VICTORY_HOLE_PROBE=1` (w131 side 2) `not_promoted` fell
//! 258 -> 2.3 MB read and 162 -> 1.1 MB written a frame. They wait for the `vram-promote` worker, which made 23k
//! tiles in ~65 s (`upload_seek_us` 59.0 s of `upload_wall_us` 62.6 s: `lseek(SEEK_HOLE)` walks every populated page
//! after the data, `vram_hole_scan`). The slow walk was also the only thing that ordered or limited promotion: with
//! the probe the worker promotes everything the title stamps (63k tiles, 4.2 GB uploaded, 30k of them demoted
//! again: 9.7k by CPU write faults, 19k as collateral of mixed views) and, with a VRAM budget as small as a 6 GB
//! card's, would evict hot tiles for cold ones.
//!
//! **What this does.** Promotion is made deliberate instead of accidental:
//! * the worker drains pending ranges as pieces of one promote window (8 MiB), **hottest first**: the heat of a
//!   window is how often the placement census saw a view in it read or written from host memory
//!   (`note_host_view`, called by `placement::classify` for a `not_promoted` view), halved every
//!   `VICTORY_VRAM_PROMOTE_HEAT_HALF_LIFE` frames (default 512);
//! * a drain takes at most `VICTORY_VRAM_PROMOTE_DRAIN_TILES` (default 512 = 32 MiB) of 64 KiB tiles, hot pieces
//!   first, so a hot buffer is not queued behind a cold 500 MiB heap range and a drain stays short;
//! * **cold** pieces (never seen by the census) are metered: `VICTORY_VRAM_PROMOTE_COLD_TILES_S` tiles a second
//!   (default 512 ~ the plain run's measured rate, 32 MiB/s; `0` = unmetered), and none once the live tiles fill
//!   `VICTORY_VRAM_PROMOTE_COLD_FILL_PCT` (default 75) of the tile budget, so on a 6 GB card the budget stays for
//!   views the GPU really reads; a cold piece the meter holds back stays pending (it is asked again anyway);
//! * with it on the hole test is the `SEEK_DATA` probe (`vram_hole_scan::enabled`, unless `VICTORY_HOLE_PROBE=0`).
//!
//! **Fixes from w135 (side 2 lost fps, `docs/status/w135-promote-hot-loss-2026-12-19.md`)**, each with its own switch:
//! * hot only: cold pieces (no sighting) are dropped from the queue instead of metered (`VICTORY_VRAM_PROMOTE_COLD=1` = the
//!   metered w135 behaviour): 77 % of the tiles w135 took were cold and no census frame ever saw a view read them;
//! * pieces are cut from the start of a pending range at `VICTORY_VRAM_PROMOTE_PIECE_MIB` (default 64; `8` = the old
//!   window cut), so a view is not promoted half by one drain (a half-tiled view is `mixed`);
//! * a CPU fault or a texture-maker demotion quarantines its 1 MiB windows (`vram_tiles_hot_quarantine.rs`).
//!
//! Since 2026-12-24 the default is `vram_tiles_hot_order.rs` (`VICTORY_PROMOTE_ORDER`): the same heat orders the drains, nothing is dropped.
//!
//! Needs the census (`VICTORY_PLACEMENT_STATS` not `0`): without it nothing would ever be hot. Counters
//! `vram_tiles.hot.*`; `vram_tiles.demoted_by.*` splits the demotions by cause (the churn the probe brought).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;

pub(crate) use super::promote::{AskState, ask_state};
use super::PROMOTE_WINDOW;
use super::demote::DemotePolicy;

#[path = "vram_tiles_hot_quarantine.rs"]
pub(super) mod quarantine;
#[path = "vram_tiles_hot_order.rs"]
pub(super) mod order;
#[path = "vram_tiles_hot_quiet.rs"]
pub(super) mod quiet;

/// Most windows a single census sighting touches (a 512 MiB view marks the first 64 windows).
const NOTE_WINDOWS_MAX: u64 = 64;
/// Heat entries kept at most; past it the cold half is swept.
const BOOK_MAX: usize = 1 << 16;

fn var_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let v = std::env::var("VICTORY_VRAM_PROMOTE_HOT").is_ok_and(|v| v.trim() == "1") && crate::placement::census_enabled();
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

/// Whether promotion is hot-first (`VICTORY_VRAM_PROMOTE_HOT=1`, needs the placement census).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[derive(Clone, Copy)]
struct Config {
    drain_tiles: u64,
    cold_per_s: u64,
    cold_fill_pct: u64,
    half_life: u64,
    /// Cold pieces are metered into tiles (`VICTORY_VRAM_PROMOTE_COLD=1`); off, they are dropped from the queue.
    cold_metered: bool,
    /// Longest piece a drain cuts a pending range into, in bytes (at least one window).
    piece: u64,
}

fn config() -> Config {
    static C: OnceLock<Config> = OnceLock::new();
    *C.get_or_init(|| Config {
        drain_tiles: var_u64("VICTORY_VRAM_PROMOTE_DRAIN_TILES", 512).max(1),
        cold_per_s: var_u64("VICTORY_VRAM_PROMOTE_COLD_TILES_S", 512),
        cold_fill_pct: var_u64("VICTORY_VRAM_PROMOTE_COLD_FILL_PCT", 75).min(100),
        half_life: var_u64("VICTORY_VRAM_PROMOTE_HEAT_HALF_LIFE", 512).max(1),
        cold_metered: var_u64("VICTORY_VRAM_PROMOTE_COLD", 0) != 0,
        piece: (var_u64("VICTORY_VRAM_PROMOTE_PIECE_MIB", 64).max(1) << 20).max(PROMOTE_WINDOW),
    })
}

/// Heat of the 8 MiB windows: sightings and the frame of the last one.
#[derive(Default)]
struct Book {
    heat: FxHashMap<u64, (u32, u64)>,
}

fn window_of(address: u64) -> u64 {
    address / PROMOTE_WINDOW
}

/// `score` halved once per `half_life` frames that passed since `then`.
fn decayed(score: u32, then: u64, now: u64, half_life: u64) -> u32 {
    let halvings = now.saturating_sub(then) / half_life;
    if halvings >= 32 { 0 } else { score >> halvings }
}

impl Book {
    fn note(&mut self, address: u64, len: u64, now: u64, half_life: u64) {
        self.note_masked(address, len, now, half_life, 0);
    }

    fn note_masked(&mut self, address: u64, len: u64, now: u64, half_life: u64, suppressed_mask: u64) {
        if self.heat.len() >= BOOK_MAX {
            self.heat.retain(|_, v| decayed(v.0, v.1, now, half_life) > 1);
            if self.heat.len() >= BOOK_MAX {
                self.heat.clear();
            }
        }
        let first = window_of(address);
        let last = window_of(address.saturating_add(len.max(1) - 1));
        for (i, w) in (first..=last.min(first + NOTE_WINDOWS_MAX - 1)).enumerate() {
            if (suppressed_mask & (1u64 << i)) != 0 {
                continue;
            }
            let e = self.heat.entry(w).or_insert((0, now));
            e.0 = decayed(e.0, e.1, now, half_life).saturating_add(1);
            e.1 = now;
        }
    }

    fn of_window(&self, w: u64, now: u64, half_life: u64) -> u32 {
        self.heat.get(&w).map_or(0, |&(s, t)| decayed(s, t, now, half_life))
    }

    /// The heat of `[lo, hi)`: its hottest window (a piece is as hot as the hottest view in it).
    fn of_range(&self, lo: u64, hi: u64, now: u64, half_life: u64) -> u32 {
        let last = window_of(hi.saturating_sub(1).max(lo));
        (window_of(lo)..=last.min(window_of(lo) + NOTE_WINDOWS_MAX - 1)).map(|w| self.of_window(w, now, half_life)).max().unwrap_or(0)
    }
}

static BOOK: Mutex<Option<Book>> = Mutex::new(None);
static NOTES: AtomicU64 = AtomicU64::new(0);

/// The census saw a view `[address, address + len)` read or written from host memory although nothing
/// prevents a tile: its windows get hotter.
pub(crate) fn note_host_view(address: u64, len: u64) {
    if len == 0 || !(enabled() || order::enabled()) {
        return;
    }
    NOTES.fetch_add(1, Relaxed);
    if quiet::enabled() {
        // Check taint outside `BOOK.lock()` to keep lock hold minimal and strictly acyclic.
        let mask = quiet::suppressed_window_mask(address, len);
        let first = window_of(address);
        let count = (window_of(address.saturating_add(len.max(1) - 1)) - first + 1).min(NOTE_WINDOWS_MAX);
        let all_suppressed = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
        if (mask & all_suppressed) != all_suppressed {
            BOOK.lock()
                .get_or_insert_with(Book::default)
                .note_masked(address, len, crate::frame::current(), config().half_life, mask);
        }
        quiet::maybe_reask_quiet(address, len);
        return;
    }
    BOOK.lock().get_or_insert_with(Book::default).note(address, len, crate::frame::current(), config().half_life);
}

/// One piece of the pending queue: at most `VICTORY_VRAM_PROMOTE_PIECE_MIB` (one promote window with `=8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub lo: u64,
    pub hi: u64,
    pub heat: u32,
}

impl Piece {
    fn tiles(&self) -> u64 {
        (self.hi - self.lo).div_ceil(GRANULE)
    }
}

/// `[lo, hi)` cut into pieces of at most `piece` bytes (a multiple of the promote window). `piece == PROMOTE_WINDOW`
/// is the old cut at window boundaries. A larger piece starts at `lo`, the start of a requested view, so a view that
/// fits a piece is not promoted half by one drain and half by the next (a half-tiled view is `mixed`: `keep_whole`
/// completes it on the stamping thread or demotes it again).
pub(super) fn cut_at(lo: u64, hi: u64, piece: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = lo;
    while at < hi {
        let end = if piece == PROMOTE_WINDOW { (at / piece + 1) * piece } else { at.saturating_add(piece) }.min(hi);
        out.push((at, end));
        at = end;
    }
    out
}

/// [`cut_at`] with the configured piece size.
pub(super) fn windows(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    cut_at(lo, hi, config().piece)
}

/// What a drain takes, and what stays pending.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Plan {
    pub take: Vec<Piece>,
    pub keep: Vec<Piece>,
    pub cold_taken_tiles: u64,
}

/// Chooses at most `cap` tiles of `pieces`: hot ones by descending heat (ties by address), then cold ones by
/// address while `cold_allowed` tiles last (the piece that crosses the limit is still taken, so a meter smaller than a
/// window never starves cold pieces). At least one hot piece is always taken (a piece may exceed `cap`).
pub(super) fn plan(mut pieces: Vec<Piece>, cap: u64, cold_allowed: u64) -> Plan {
    pieces.sort_by(|a, b| b.heat.cmp(&a.heat).then(a.lo.cmp(&b.lo)));
    let mut p = Plan::default();
    let (mut taken, mut cold_left) = (0u64, cold_allowed);
    for piece in pieces {
        let t = piece.tiles();
        let room = taken == 0 || taken + t <= cap;
        let ok = if piece.heat > 0 { room } else { room && cold_left > 0 };
        if ok {
            taken += t;
            if piece.heat == 0 {
                cold_left = cold_left.saturating_sub(t);
                p.cold_taken_tiles += t;
            }
            p.take.push(piece);
        } else {
            p.keep.push(piece);
        }
    }
    p
}

/// Hot-only promotion: the cold pieces a plan kept leave the queue (returns their tiles). Nothing the census saw a
/// view read or write from host memory lives there, so a tile would save no PCIe byte and only risk a CPU fault or a
/// texture-maker demotion; a stamp that asks for them again puts them back, and a sighting heats them first.
pub(super) fn drop_cold(p: &mut Plan) -> u64 {
    let tiles = p.keep.iter().filter(|x| x.heat == 0).map(Piece::tiles).sum();
    p.keep.retain(|x| x.heat != 0);
    tiles
}

/// Cold-promotion meter: tokens (tiles) refill at `cold_per_s`, at most `BURST_S` seconds' worth.
struct Meter {
    tokens: f64,
    at: Instant,
}

const BURST_S: f64 = 4.0;
static METER: Mutex<Option<Meter>> = Mutex::new(None);

/// Cold tiles that may be promoted now: the meter's tokens, none past the fill limit.
fn cold_allowed(cfg: Config) -> u64 {
    let budget_tiles = (super::tiles_budget() / GRANULE).max(1);
    let live = super::LIVE.load(Relaxed);
    if live * 100 >= budget_tiles * cfg.cold_fill_pct {
        FILL_GATED.fetch_add(1, Relaxed);
        return 0;
    }
    if cfg.cold_per_s == 0 {
        return u64::MAX;
    }
    let now = Instant::now();
    let mut g = METER.lock();
    let m = g.get_or_insert(Meter { tokens: cfg.cold_per_s as f64, at: now });
    let cap = cfg.cold_per_s as f64 * BURST_S;
    m.tokens = (m.tokens + now.saturating_duration_since(m.at).as_secs_f64() * cfg.cold_per_s as f64).min(cap);
    m.at = now;
    m.tokens as u64
}

fn spend_cold(cfg: Config, tiles: u64) {
    if tiles != 0 && cfg.cold_per_s != 0 && let Some(m) = METER.lock().as_mut() {
        m.tokens = (m.tokens - tiles as f64).max(0.0);
    }
}

static DRAINS: AtomicU64 = AtomicU64::new(0);
static EMPTY_DRAINS: AtomicU64 = AtomicU64::new(0);
static TAKEN_HOT: AtomicU64 = AtomicU64::new(0);
static TAKEN_COLD: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static DROPPED_COLD: AtomicU64 = AtomicU64::new(0);
static FILL_GATED: AtomicU64 = AtomicU64::new(0);

/// The queue's `pick`: pieces (address order) -> `(taken in order, kept)` as ranges.
pub(super) fn pick(ranges: Vec<(u64, u64)>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let cfg = config();
    let now = crate::frame::current();
    let pieces: Vec<Piece> = {
        let g = BOOK.lock();
        let book = g.as_ref();
        ranges
            .into_iter()
            .map(|(lo, hi)| Piece { lo, hi, heat: book.map_or(0, |b| b.of_range(lo, hi, now, cfg.half_life)) })
            .collect()
    };
    let mut p = plan(pieces, cfg.drain_tiles, if cfg.cold_metered { cold_allowed(cfg) } else { 0 });
    spend_cold(cfg, p.cold_taken_tiles);
    if !cfg.cold_metered {
        DROPPED_COLD.fetch_add(drop_cold(&mut p), Relaxed);
    }
    DRAINS.fetch_add(1, Relaxed);
    if p.take.is_empty() {
        EMPTY_DRAINS.fetch_add(1, Relaxed);
    }
    let cold = p.take.iter().filter(|x| x.heat == 0).map(Piece::tiles).sum::<u64>();
    TAKEN_COLD.fetch_add(cold, Relaxed);
    TAKEN_HOT.fetch_add(p.take.iter().map(Piece::tiles).sum::<u64>() - cold, Relaxed);
    KEPT.fetch_add(p.keep.iter().map(Piece::tiles).sum::<u64>(), Relaxed);
    (p.take.iter().map(|x| (x.lo, x.hi)).collect(), p.keep.iter().map(|x| (x.lo, x.hi)).collect())
}

/// Demotions by cause (one slot per [`DemotePolicy`]).
pub(super) static DEMOTED_BY: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const DEMOTED_NAMES: [&str; 8] = ["no_ban", "written", "mark_host", "fault", "mixed", "mixed_hold", "texture", "host_viewed"];

/// Tiles demoted because the CPU touched them: each stopped a thread of the title in the fault service.
pub(super) fn fault_demotions() -> u64 {
    DEMOTED_BY[DemotePolicy::FaultCooldown.slot()].load(Relaxed)
}

pub(super) fn note_demote(policy: DemotePolicy, aliases: &[u64]) {
    DEMOTED_BY[policy.slot()].fetch_add(1, Relaxed);
    quarantine::note(policy, aliases);
    quiet::note_demote(policy, aliases);
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("notes", NOTES.load(Relaxed)),
        ("drains", DRAINS.load(Relaxed)),
        ("drains_empty", EMPTY_DRAINS.load(Relaxed)),
        ("taken_hot_tiles", TAKEN_HOT.load(Relaxed)),
        ("taken_cold_tiles", TAKEN_COLD.load(Relaxed)),
        ("kept_tiles", KEPT.load(Relaxed)),
        ("dropped_cold_tiles", DROPPED_COLD.load(Relaxed)),
        ("cold_fill_gated", FILL_GATED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.hot.{name}"), v));
    }
    for (name, cell) in DEMOTED_NAMES.iter().zip(&DEMOTED_BY) {
        out.push((format!("vram_tiles.demoted_by.{name}"), cell.load(Relaxed)));
    }
    quarantine::push(out);
    order::push(out);
    quiet::push(out);
}

#[cfg(test)]
#[path = "vram_tiles_hot_tests.rs"]
mod tests;
