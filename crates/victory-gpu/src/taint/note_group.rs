//! One memo for all the notes of a dispatch (`VICTORY_CH_NOTE_GROUP`, default on, `=0` = every note asks its own memo).
//!
//! A dispatch tells the shadow book about three lists of ranges and the tile book about four. Each of those calls had a memo of its own: a
//! hash of the same ranges, a probe of 64 slots a thread shares among all its dispatches, and for the shadows a walk that asks the program under
//! a lock and three name lists whenever a list holds a small range. Here the dispatch has one entry: its lists and its bound program are the key, and
//! the two halves of the answer ("the shadow notes do nothing", "the tile notes do nothing") are each good for the state they were learned in:
//!
//! * the shadow half: the published shadows, the skinning ring, and (only when a range is a candidate or is being counted) the frame and
//!   the clears of this thread's `SEEN`. See `vram_shadow::quiet` for why that is all of it;
//! * the tile half: an even tile generation under which every range was marked and shown to hold no tile, the rule of `written`'s own memo.
//!
//! What is not behind the memo and runs for every dispatch: `keep_ring_host` (it reads the tables), the named programs, the rare-write book
//! (it wants to hear of a list every few frames) and the witness. A half that counted, marked, proposed or demoted anything is not learned.
//!
//! Counters `note_group.{shadow_hit,shadow_miss,tiles_hit,tiles_miss}`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::phys::note_repeat::Repeat;
use crate::phys::vram_shadow::quiet::{Quiet, State, program_word};

/// The lists of one dispatch, in the order the notes are made.
pub(crate) struct Lists<'a> {
    pub(crate) uav: &'a [(u64, u64)],
    pub(crate) raw_full: &'a [(u64, u64)],
    pub(crate) placed: &'a [(u64, u64)],
    pub(crate) extra: &'a [(u64, u64)],
}

const SLOTS: usize = 512;
/// No such publication number / tile generation: that half is not known.
const UNKNOWN: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Entry {
    /// The three lists the shadows and the tiles both hear of, and the program (0: empty).
    key: u64,
    /// The shadow state (`pubs` [`UNKNOWN`]: not known) and, unless `always`, the frame of it.
    pubs: u64,
    ring: u64,
    always: bool,
    frame: u64,
    clears: u64,
    /// The key of `raw_full`, which only the tiles hear of, and the tile generation.
    raw: u64,
    tiles: u64,
}

const EMPTY: Entry = Entry { key: 0, pubs: UNKNOWN, ring: 0, always: false, frame: 0, clears: 0, raw: 0, tiles: UNKNOWN };

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    static MEMO: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
    static TALLY: [Cell<u32>; 4] = const { [const { Cell::new(0) }; 4] };
}

fn count(i: usize) {
    TALLY.with(|t| {
        let n = t[i].get() + 1;
        t[i].set(if n < 256 { n } else { 0 });
        if n >= 256 {
            COUNTS[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in ["shadow_hit", "shadow_miss", "tiles_hit", "tiles_miss"].iter().zip(&COUNTS) {
        out.push((format!("note_group.{n}"), v.load(Relaxed)));
    }
}

/// What is known of a dispatch before its notes are made.
pub(super) struct Asked {
    key: u64,
    raw: u64,
    before: State,
    tiles: u64,
    pub(super) shadow: bool,
    pub(super) tile: bool,
}

fn key_of(l: &Lists, program: u64) -> u64 {
    Repeat::key(&[(Repeat::key(l.uav), Repeat::key(l.placed)), (Repeat::key(l.extra), program)])
}

#[inline]
fn slot(key: u64) -> usize {
    (key >> 20) as usize % SLOTS
}

/// Looks the dispatch up. `program` is the word of the program bound on its list ([`program_word`]).
pub(super) fn ask(l: &Lists, program: u64, shadows: bool, tracking: bool) -> Asked {
    let (key, raw) = (key_of(l, program), Repeat::key(l.raw_full));
    let before = State::now();
    let tiles = crate::phys::vram_tiles::generation();
    let e = MEMO.with_borrow(|m| m.get(slot(key)).copied()).filter(|e| e.key == key).unwrap_or(EMPTY);
    let shadow = shadows
        && e.pubs == before.pubs
        && e.ring == before.ring
        && (e.always || e.frame == before.frame && e.clears == before.clears);
    // An odd generation is never stored.
    let tile = tracking && e.tiles == tiles && e.raw == raw;
    if shadows {
        count(usize::from(!shadow));
    }
    if tracking {
        count(2 + usize::from(!tile));
    }
    Asked { key, raw, before, tiles, shadow, tile }
}

/// Keeps what the notes that were made said: `quiet` of the shadow notes, `settled` of the tile notes (`None`: not made).
pub(super) fn learn(a: &Asked, quiet: Option<Quiet>, settled: Option<bool>) {
    if quiet.is_none() && settled.is_none() {
        return;
    }
    let after = State::now();
    let shadow = quiet.filter(|q| *q != Quiet::No && a.before.settled && a.before == after);
    let tile = settled == Some(true) && a.tiles & 1 == 0 && crate::phys::vram_tiles::generation() == a.tiles;
    if shadow.is_none() && !tile {
        return;
    }
    MEMO.with_borrow_mut(|m| {
        if m.is_empty() {
            m.resize(SLOTS, EMPTY);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
        }
        let e = &mut m[slot(a.key)];
        if e.key != a.key {
            *e = Entry { key: a.key, ..EMPTY };
        }
        if let Some(q) = shadow {
            (e.pubs, e.ring, e.always, e.frame, e.clears) = (after.pubs, after.ring, q == Quiet::Always, after.frame, after.clears);
        }
        if tile {
            (e.raw, e.tiles) = (a.raw, a.tiles);
        }
    });
}

/// The word of the program bound on `list` (0: none known), without a clone of its name.
pub(super) fn bound_word(list: usize) -> u64 {
    crate::indirect_audit::with_compute_shader(list, |h, _| program_word(h)).unwrap_or(0)
}
