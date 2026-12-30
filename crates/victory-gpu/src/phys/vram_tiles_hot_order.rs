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

/// `[lo, hi)` cut where a window with heat meets one without (and, when `split_taint` is set,
/// where taint changes between adjacent hot 8 MiB windows so clean hot windows stay prioritized).
fn runs_with_taint(
    lo: u64,
    hi: u64,
    heat_of: &impl Fn(u64) -> u32,
    taint_of: Option<&impl Fn(u64, u64) -> bool>,
    mut each: impl FnMut(Piece, bool),
) {
    let mut cur: Option<(Piece, bool)> = None;
    for (a, b) in cut_at(lo, hi, PROMOTE_WINDOW) {
        let heat = heat_of(a / PROMOTE_WINDOW);
        let tainted = if heat > 0 { taint_of.is_some_and(|f| f(a, b)) } else { false };
        match cur.as_mut() {
            Some((p, pt)) if (p.heat > 0) == (heat > 0) && *pt == tainted => {
                p.hi = b;
                p.heat = p.heat.max(heat);
            }
            _ => {
                if let Some((p, pt)) = cur.replace((Piece { lo: a, hi: b, heat }, tainted)) {
                    each(p, pt);
                }
            }
        }
    }
    if let Some((p, pt)) = cur {
        each(p, pt);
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

/// Tuning options for [`select_with_options`].
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct SelectOpts {
    pub hot_budget: u64,
    pub cold_piece_tiles: u64,
    pub split_taint_runs: bool,
    pub defer_cold_for_clean_hot: bool,
    pub cold_starve_guard_tiles: u64,
}

impl Default for SelectOpts {
    fn default() -> Self {
        Self {
            hot_budget: HOT_TILES,
            cold_piece_tiles: u64::MAX,
            split_taint_runs: false,
            defer_cold_for_clean_hot: false,
            cold_starve_guard_tiles: COLD_TILES,
        }
    }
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
    select_with_options(
        pending,
        heat_of,
        piece,
        cursor,
        cold_turn,
        cold_tiles,
        SelectOpts::default(),
        is_tainted,
    )
}

/// Full selection with configurable hot budget, interruptible cold chunking, taint-run splitting,
/// and clean-hot-backlog protection on `cold_turn` drains.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn select_with_options(
    pending: impl Iterator<Item = (u64, u64)>,
    heat_of: impl Fn(u64) -> u32,
    piece: u64,
    cursor: u64,
    cold_turn: bool,
    cold_tiles: u64,
    opts: SelectOpts,
    is_tainted: impl Fn(u64, u64) -> bool,
) -> Selection {
    let (mut hot, mut cold) = (Vec::new(), Vec::new());
    let mut s = Selection { cursor, ..Selection::default() };
    let taint_split = opts.split_taint_runs.then_some(&is_tainted);
    for (lo, hi) in pending {
        runs_with_taint(lo, hi, &heat_of, taint_split, |p, _run_tainted| {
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
    let (mut taken, mut clean_hot_left) = (0u64, 0u64);
    for (p, tainted) in hot {
        if taken == 0 || taken + p.tiles() <= opts.hot_budget.max(1) {
            taken += p.tiles();
            s.take.push(p);
        } else if !tainted {
            clean_hot_left += p.tiles();
        }
    }
    if s.take.is_empty() || cold_turn {
        let budget = if opts.defer_cold_for_clean_hot && !s.take.is_empty() && clean_hot_left > 0 {
            COLD_TURN_DEFERRED.fetch_add(1, Relaxed);
            cold_tiles.min(opts.cold_starve_guard_tiles).max(1)
        } else {
            cold_tiles.max(1)
        };
        sweep(&cold, &mut s, budget, opts.cold_piece_tiles.max(1));
    }
    s
}

/// Adds cold pieces from the cursor on (then from the lowest address) up to `cold_tiles`,
/// splitting each individual piece to at most `piece_cap_tiles` so `overdue(DRAIN_MAX)` can yield
/// cleanly between cold chunks instead of blocking for 2+ seconds inside one 64 MiB piece.
fn sweep(cold: &[Piece], s: &mut Selection, cold_tiles: u64, piece_cap_tiles: u64) {
    let cursor = s.cursor;
    let from = cold.partition_point(|p| p.hi <= cursor);
    let ahead = cold[from..].iter().map(|p| Piece { lo: p.lo.max(cursor), ..*p });
    // The part of the first piece ahead that lies below the cursor belongs to the next sweep, with everything before it.
    let behind = cold[..(from + 1).min(cold.len())].iter().map(|p| Piece { hi: p.hi.min(cursor), ..*p });
    let mut taken = 0u64;
    let chunking = piece_cap_tiles < cold_tiles;
    for p in ahead.chain(behind).filter(|p| p.lo < p.hi) {
        let mut at = p.lo;
        let stop = p.hi.min(p.lo.saturating_add(cold_tiles.saturating_mul(GRANULE)));
        while at < stop {
            let chunk_tiles = if chunking {
                let left = cold_tiles.saturating_sub(taken);
                if left == 0 {
                    return;
                }
                left.min(piece_cap_tiles)
            } else {
                cold_tiles
            };
            let hi = stop.min(at.saturating_add(chunk_tiles.saturating_mul(GRANULE)));
            let chunk = Piece { lo: at, hi, heat: p.heat };
            let ct = chunk.tiles();
            if taken != 0 && taken + ct > cold_tiles {
                return;
            }
            if chunking && hi < p.hi {
                COLD_PIECES_SPLIT.fetch_add(1, Relaxed);
            }
            taken += ct;
            s.cursor = hi;
            s.take.push(chunk);
            at = hi;
        }
    }
}

static DRAINS: AtomicU64 = AtomicU64::new(0);
static HOT_TAKEN: AtomicU64 = AtomicU64::new(0);
static COLD_TAKEN: AtomicU64 = AtomicU64::new(0);
static COLD_PIECES_SPLIT: AtomicU64 = AtomicU64::new(0);
static COLD_TURN_DEFERRED: AtomicU64 = AtomicU64::new(0);
static GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
static CURSOR: AtomicU64 = AtomicU64::new(0);
static HOT_BACKLOG: AtomicU64 = AtomicU64::new(0);
static HOT_BACKLOG_MAX: AtomicU64 = AtomicU64::new(0);
static COLD_BACKLOG: AtomicU64 = AtomicU64::new(0);
static COLD_BACKLOG_MAX: AtomicU64 = AtomicU64::new(0);
static PICK_MAX_US: AtomicU64 = AtomicU64::new(0);
static DRAIN_MAX_US: AtomicU64 = AtomicU64::new(0);

/// Current `(hot_backlog_tiles, cold_backlog_tiles)` snapshot (relaxed, lock-free).
#[inline]
pub(in super::super) fn backlog_tiles() -> (u64, u64) {
    (HOT_BACKLOG.load(Relaxed), COLD_BACKLOG.load(Relaxed))
}

#[cfg(test)]
pub(in super::super) fn set_test_backlog_tiles(hot: u64, cold: u64) {
    HOT_BACKLOG.store(hot, Relaxed);
    COLD_BACKLOG.store(cold, Relaxed);
}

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
            let opts = SelectOpts {
                hot_budget: super::quiet::HOT_DRAIN_TILES_V2,
                cold_piece_tiles: super::quiet::MAX_COLD_PIECE_BYTES / GRANULE,
                split_taint_runs: true,
                defer_cold_for_clean_hot: true,
                cold_starve_guard_tiles: super::quiet::COLD_STARVE_GUARD_TILES,
            };
            select_with_options(
                pending.iter().map(|(&lo, &hi)| (lo, hi)),
                heat_of,
                max_piece,
                CURSOR.load(Relaxed),
                turn,
                cold_tiles,
                opts,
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
        ("cold_pieces_split", COLD_PIECES_SPLIT.load(Relaxed)),
        ("cold_turn_deferred", COLD_TURN_DEFERRED.load(Relaxed)),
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
