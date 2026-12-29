//! What one drain of the `vram-promote` worker takes (`VICTORY_PROMOTE_ORDER`, default on, `=0` = the whole queue in address order).
//!
//! **Why (w240).** 17 drains made all of the worker's 50.5k tiles: ~6.6 s each, because a drain took *everything* that was pending. A range
//! stood `in_flight` that long (55 MB read and 36 MB written a frame), a range asked for meanwhile waited for the drain to end before its own
//! began, and the descriptors of a tile made in a drain's first second were stamped again only at its end (the retire of the drain's ranges).
//! Within the drain the order was the address: a view the GPU read every frame waited behind whatever lay below it.
//!
//! **Now** a drain is short and takes what the GPU reads from host memory first. Heat is what `vram_tiles_hot` already books (sightings of the
//! placement census per 8 MiB window); a pending range is cut where hot and cold windows meet, so a sighted view, which heats every window it
//! touches, is never cut there. Unlike `VICTORY_VRAM_PROMOTE_HOT=1` (which still replaces this when set) nothing is dropped, no quarantine
//! comes with it and cold pieces keep their old price (`vram_tiles_govern`):
//! * hot pieces, hottest first, up to [`HOT_TILES`];
//! * cold pieces, up to [`COLD_TILES`], when nothing is hot and in every [`COLD_TURN`]th drain, so that they are never starved. They are taken in
//!   a sweep over the addresses that goes on where the last one stopped;
//! * a drain that ran longer than [`DRAIN_MAX`] gives the pieces it has not begun back to the queue.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::{BOOK, GRANULE, PROMOTE_WINDOW, Piece, config, cut_at};

/// Hot tiles a drain takes (one piece may be more): 32 MiB, ~0.25 s at the lowest price.
const HOT_TILES: u64 = 512;
/// Cold tiles a drain takes: 16 MiB, ~0.5 s at the old price.
const COLD_TILES: u64 = 256;
const DRAIN_MAX: Duration = Duration::from_millis(250);

pub(in super::super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROMOTE_ORDER").map_or(true, |v| v.trim() != "0"))
}

/// Whether a drain that began `busy` ago should give back what it has not begun.
pub(in super::super) fn overdue(busy: Duration) -> bool {
    busy >= DRAIN_MAX
}

/// `[lo, hi)` cut where a window with heat meets one without, each part with the heat of its hottest window.
fn runs(lo: u64, hi: u64, heat_of: &impl Fn(u64) -> u32, mut each: impl FnMut(Piece)) {
    let mut cur: Option<Piece> = None;
    for (a, b) in cut_at(lo, hi, PROMOTE_WINDOW) {
        let heat = heat_of(a / PROMOTE_WINDOW);
        match cur.as_mut() {
            Some(p) if (p.heat > 0) == (heat > 0) => {
                p.hi = b;
                p.heat = p.heat.max(heat);
            }
            _ => {
                if let Some(p) = cur.replace(Piece { lo: a, hi: b, heat }) {
                    each(p);
                }
            }
        }
    }
    if let Some(p) = cur {
        each(p);
    }
}

#[derive(Debug, Default)]
pub(in super::super) struct Selection {
    /// Parts of the pending ranges, disjoint, in the order to walk them.
    pub take: Vec<Piece>,
    /// Where the next cold sweep goes on.
    pub cursor: u64,
    pub hot_backlog: u64,
    pub cold_backlog: u64,
}

/// Chooses a drain from the pending ranges (disjoint, ascending). Something is always taken from a queue that holds something.
/// `piece`: the longest hot piece; `cold_turn`: cold pieces come along even though there are hot ones.
pub(in super::super) fn select(
    pending: impl Iterator<Item = (u64, u64)>, heat_of: impl Fn(u64) -> u32, piece: u64, cursor: u64, cold_turn: bool,
) -> Selection {
    select_with_budget(pending, heat_of, piece, cursor, cold_turn, COLD_TILES)
}

/// [`select`] with an explicit cold-tile drain budget (used when `VICTORY_TILES_DYNAMIC_CAP` scales
/// cold-tile throughput while slabs have room).
pub(in super::super) fn select_with_budget(
    pending: impl Iterator<Item = (u64, u64)>,
    heat_of: impl Fn(u64) -> u32,
    piece: u64,
    cursor: u64,
    cold_turn: bool,
    cold_tiles: u64,
) -> Selection {
    select_with_policy(pending, heat_of, piece, cursor, cold_turn, cold_tiles, |_, _| false)
}

/// [`select_with_budget`] with a taint predicate so clean pure-read hot pieces sort ahead of
/// windows that recently suffered `mixed_hold`, CPU `fault`, or `texture` demotions.
pub(in super::super) fn select_with_policy(
    pending: impl Iterator<Item = (u64, u64)>,
    heat_of: impl Fn(u64) -> u32,
    piece: u64,
    cursor: u64,
    cold_turn: bool,
    cold_tiles: u64,
    is_tainted: impl Fn(u64, u64) -> bool,
) -> Selection {
    let (mut hot, mut cold) = (Vec::new(), Vec::new());
    let mut s = Selection { cursor, ..Selection::default() };
    for (lo, hi) in pending {
        runs(lo, hi, &heat_of, |p| {
            if p.heat > 0 {
                s.hot_backlog += p.tiles();
                hot.extend(
                    cut_at(p.lo, p.hi, piece)
                        .into_iter()
                        .map(|(lo, hi)| (Piece { lo, hi, heat: p.heat }, is_tainted(lo, hi))),
                );
            } else {
                s.cold_backlog += p.tiles();
                cold.push(p);
            }
        });
    }
    hot.sort_unstable_by(|&(a, ta), &(b, tb)| ta.cmp(&tb).then(b.heat.cmp(&a.heat)).then(a.lo.cmp(&b.lo)));
    let mut taken = 0;
    for (p, _) in hot {
        if taken == 0 || taken + p.tiles() <= HOT_TILES {
            taken += p.tiles();
            s.take.push(p);
        }
    }
    if s.take.is_empty() || cold_turn {
        sweep(&cold, &mut s, cold_tiles.max(1));
    }
    s
}

/// Adds cold pieces from the cursor on (then from the lowest address) up to `cold_tiles`.
fn sweep(cold: &[Piece], s: &mut Selection, cold_tiles: u64) {
    let cursor = s.cursor;
    let from = cold.partition_point(|p| p.hi <= cursor);
    let ahead = cold[from..].iter().map(|p| Piece { lo: p.lo.max(cursor), ..*p });
    // The part of the first piece ahead that lies below the cursor belongs to the next sweep, with everything before it.
    let behind = cold[..(from + 1).min(cold.len())].iter().map(|p| Piece { hi: p.hi.min(cursor), ..*p });
    let mut taken = 0;
    for p in ahead.chain(behind).filter(|p| p.lo < p.hi) {
        let hi = p.hi.min(p.lo + cold_tiles * GRANULE);
        let p = Piece { hi, ..p };
        if taken != 0 && taken + p.tiles() > cold_tiles {
            break;
        }
        taken += p.tiles();
        s.cursor = hi;
        s.take.push(p);
    }
}

static DRAINS: AtomicU64 = AtomicU64::new(0);
static HOT_TAKEN: AtomicU64 = AtomicU64::new(0);
static COLD_TAKEN: AtomicU64 = AtomicU64::new(0);
static GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
static CURSOR: AtomicU64 = AtomicU64::new(0);
static HOT_BACKLOG: AtomicU64 = AtomicU64::new(0);
static HOT_BACKLOG_MAX: AtomicU64 = AtomicU64::new(0);
static COLD_BACKLOG: AtomicU64 = AtomicU64::new(0);
static COLD_BACKLOG_MAX: AtomicU64 = AtomicU64::new(0);
static PICK_MAX_US: AtomicU64 = AtomicU64::new(0);
static DRAIN_MAX_US: AtomicU64 = AtomicU64::new(0);

/// The queue's choice for the next drain (called under the queue's lock, by the worker alone).
pub(in super::super) fn pick(pending: &BTreeMap<u64, u64>) -> Vec<Piece> {
    let t = Instant::now();
    let (cfg, now) = (config(), crate::frame::current());
    let (cold_tiles, cold_turn) = super::super::promote::slab_cap::drain_budget();
    let turn = DRAINS.fetch_add(1, Relaxed) % cold_turn == cold_turn - 1;
    let s = {
        let g = BOOK.lock();
        let heat_of = |w| g.as_ref().map_or(0, |b| b.of_window(w, now, cfg.half_life));
        if super::quiet::enabled() {
            let max_piece = cfg.piece.min(super::quiet::MAX_HOT_PIECE_BYTES);
            select_with_policy(
                pending.iter().map(|(&lo, &hi)| (lo, hi)),
                heat_of,
                max_piece,
                CURSOR.load(Relaxed),
                turn,
                cold_tiles,
                super::quiet::is_window_tainted,
            )
        } else {
            select_with_budget(pending.iter().map(|(&lo, &hi)| (lo, hi)), heat_of, cfg.piece, CURSOR.load(Relaxed), turn, cold_tiles)
        }
    };
    CURSOR.store(s.cursor, Relaxed);
    let hot = s.take.iter().filter(|p| p.heat > 0).map(Piece::tiles).sum::<u64>();
    HOT_TAKEN.fetch_add(hot, Relaxed);
    COLD_TAKEN.fetch_add(s.take.iter().map(Piece::tiles).sum::<u64>() - hot, Relaxed);
    HOT_BACKLOG.store(s.hot_backlog, Relaxed);
    HOT_BACKLOG_MAX.fetch_max(s.hot_backlog, Relaxed);
    COLD_BACKLOG.store(s.cold_backlog, Relaxed);
    COLD_BACKLOG_MAX.fetch_max(s.cold_backlog, Relaxed);
    PICK_MAX_US.fetch_max(t.elapsed().as_micros() as u64, Relaxed);
    s.take
}

/// A drain ended after `busy`; `back` = the pieces it gave back.
pub(in super::super) fn note_drain(busy: Duration, back: &[(u64, u64)]) {
    DRAIN_MAX_US.fetch_max(busy.as_micros() as u64, Relaxed);
    GIVEN_BACK.fetch_add(back.iter().map(|&(_, n)| n.div_ceil(GRANULE)).sum::<u64>(), Relaxed);
}

/// `vram_tiles.order.*`: tiles here are 64 KiB granules of the ranges asked for, holes and refused pages included.
pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("drains", DRAINS.load(Relaxed)),
        ("taken_hot_tiles", HOT_TAKEN.load(Relaxed)),
        ("taken_cold_tiles", COLD_TAKEN.load(Relaxed)),
        ("given_back_tiles", GIVEN_BACK.load(Relaxed)),
        ("backlog_hot_tiles", HOT_BACKLOG.load(Relaxed)),
        ("backlog_hot_tiles_max", HOT_BACKLOG_MAX.load(Relaxed)),
        ("backlog_cold_tiles", COLD_BACKLOG.load(Relaxed)),
        ("backlog_cold_tiles_max", COLD_BACKLOG_MAX.load(Relaxed)),
        ("pick_max_us", PICK_MAX_US.load(Relaxed)),
        ("drain_max_us", DRAIN_MAX_US.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.order.{name}"), v));
    }
}
