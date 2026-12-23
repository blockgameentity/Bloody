//! `VICTORY_WINDOW_RESTORE`: a window cut out of a big host import is put back when it goes home, not re-pinned.
//!
//! w217 (`docs/status/reimports-r2-2026-12-20.md`): `import.reimport.span_grow.span_grow` 6.48 GB in 36 imports. All 36 are the
//! same range, `0xf4700000..4 GiB` (185 MB: the resource heap and the 182 MB instance buffer), and the log shows the order every time:
//! `shadow-verdict ... created` (a 512 KB VRAM shadow inside the instance buffer, `devmem_publish` cuts its window out of the
//! import: head, window, tail), `a view straddles a shadow; the shadow goes home` (`check_view`), `a shadow went home`
//! (`devmem_retract` removes the window: a **hole**), and 6 ms later `imported contiguous buffer span across VMAs span=0xb900000`:
//! the view over head + hole + tail is not one device range, so `import_span_in` pins the whole union again to fill 512 KB.
//!
//! The head and the tail still name the old import's memory (`import_heal`, `overlay::insert` key it at each surviving start), and the
//! pages under the window are the same pages unless a remap changed them (`retire_imports` retires the window then). So when the
//! window goes home, the part of it that was a range of that import is entered again with the mapping it had before the cut:
//! `(buffer, device, into)` shifted to the window, device-contiguous with its surviving neighbour by construction. No
//! `vkAllocateMemory`, no pin, nothing under `mmap_lock`.
//!
//! Safety rules, each one tested:
//! - the record dies at the first remap overlapping the window (`invalidate`, from `retire_imports`): the pages are other pages then;
//! - only a gap of the table is filled (a view that already imported over it keeps its import), never an existing range;
//! - a piece is restored only next to a surviving range of the same buffer with the matching device address (head or tail), so a
//!   window that swallowed a whole import restores nothing (its memory may be freed);
//! - only windows cut out of an import of at least `VICTORY_WINDOW_RESTORE_MIN_MIB` (4): a small import is cheaper to pin again
//!   than to keep a record for;
//! - the table is taken with `try_write` only: a busy table is the old behaviour (a hole).
//!
//! `VICTORY_WINDOW_RESTORE=0` = off. Counters `import.restore.*`. Not a translator switch (no warm).

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::overlay::{self, Map, Moved};

type Value = (u64, u64, u64);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_WINDOW_RESTORE").is_some_and(|v| v == "0"))
}

fn min_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_RESTORE_MIN_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64) << 20
    })
}

/// What a window replaced: the ranges of the table it covered, clipped to it, with the mapping each had at the window's start.
pub(super) struct Cut {
    pub lo: u64,
    pub hi: u64,
    pub pieces: Vec<(Range<u64>, Value)>,
}

const MAX_CUTS: usize = 64;
static CUTS: parking_lot::Mutex<Vec<Cut>> = parking_lot::Mutex::new(Vec::new());
static LEN: AtomicUsize = AtomicUsize::new(0);

static RECORDED: AtomicU64 = AtomicU64::new(0);
static RESTORED: AtomicU64 = AtomicU64::new(0);
static RESTORED_BYTES: AtomicU64 = AtomicU64::new(0);
static NOTHING: AtomicU64 = AtomicU64::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| {
            for (n, v) in [
                ("recorded", &RECORDED),
                ("restored", &RESTORED),
                ("restored_bytes", &RESTORED_BYTES),
                ("nothing_to_restore", &NOTHING),
                ("invalidated", &INVALIDATED),
                ("skipped_busy", &BUSY),
            ] {
                out.push((format!("import.restore.{n}"), v.load(Relaxed)));
            }
        })
    });
}

/// Pure: the pieces of `all` over `lo..hi`, as a [`Cut`], when one of the ranges they belong to is `min` bytes or more.
pub(super) fn capture_from(all: &Map, lo: u64, hi: u64, min: u64) -> Option<Cut> {
    let mut big = false;
    let pieces: Vec<(Range<u64>, Value)> = all
        .overlapping(&(lo..hi))
        .map(|(r, &(b, d, into))| {
            big |= r.end - r.start >= min;
            let (a, e) = (r.start.max(lo), r.end.min(hi));
            (a..e, (b, d + (a - r.start), into + (a - r.start)))
        })
        .collect();
    (big && !pieces.is_empty()).then_some(Cut { lo, hi, pieces })
}

/// Called by `devmem_publish` under the table's write lock, before the window goes in.
pub(super) fn capture(all: &Map, lo: u64, hi: u64) {
    if !on() || hi <= lo {
        return;
    }
    let Some(cut) = capture_from(all, lo, hi, min_bytes()) else { return };
    register();
    RECORDED.fetch_add(1, Relaxed);
    let mut cuts = CUTS.lock();
    cuts.retain(|c| !(c.lo == lo && c.hi == hi));
    if cuts.len() >= MAX_CUTS {
        cuts.remove(0);
    }
    cuts.push(cut);
    LEN.store(cuts.len(), Relaxed);
}

/// A remap changed the pages of `start..end`: every record that overlaps it is stale.
pub(super) fn invalidate(start: u64, end: u64) {
    if LEN.load(Relaxed) == 0 {
        return;
    }
    let mut cuts = CUTS.lock();
    let before = cuts.len();
    cuts.retain(|c| !(c.lo < end && c.hi > start));
    INVALIDATED.fetch_add((before - cuts.len()) as u64, Relaxed);
    LEN.store(cuts.len(), Relaxed);
}

/// The record of the window `lo..hi`, removed.
pub(super) fn take(lo: u64, hi: u64) -> Option<Cut> {
    if LEN.load(Relaxed) == 0 {
        return None;
    }
    let mut cuts = CUTS.lock();
    let i = cuts.iter().position(|c| c.lo == lo && c.hi == hi)?;
    let cut = cuts.remove(i);
    LEN.store(cuts.len(), Relaxed);
    Some(cut)
}

pub(super) fn busy() {
    register();
    BUSY.fetch_add(1, Relaxed);
}

/// Enters the gaps of the table over the window again, with the mapping the cut recorded, next to a surviving range of the same
/// memory. `held` is keyed at the new range's start with the owner of that neighbour. Answers the bytes restored and the
/// ranges whose device address changed (for `overlay::report`).
pub(super) fn apply<H: Clone>(all: &mut Map, held: &mut overlay::Keyed<H>, cut: &Cut) -> (u64, Vec<Moved>) {
    let gaps = overlay::uncovered(all.overlapping(&(cut.lo..cut.hi)).map(|(r, _)| r.clone()), cut.lo, cut.hi);
    let mut bytes = 0;
    let mut moved = Vec::new();
    for (ga, gb) in gaps {
        for (r, (buffer, device, into)) in &cut.pieces {
            let (a, b) = (r.start.max(ga), r.end.min(gb));
            if a >= b {
                continue;
            }
            let (device, into) = (device + (a - r.start), into + (a - r.start));
            // The neighbour that proves the memory is still there: the range ending at `a`, or the one starting at `b`.
            let head = a.checked_sub(1).and_then(|p| all.get_key_value(&p)).filter(|(n, v)| n.end == a && v.0 == *buffer && v.1 + (a - n.start) == device);
            let tail = all.get_key_value(&b).filter(|(n, v)| n.start == b && v.0 == *buffer && v.1 == device + (b - a));
            let Some(owner_key) = head.or(tail).map(|(n, _)| n.start) else { continue };
            let owner = held.get(&owner_key).cloned();
            super::import_heal::mark_split(*buffer);
            all.insert(a..b, (*buffer, device, into));
            if let Some(h) = owner {
                held.entry(a).or_insert(h);
            }
            moved.push((a, b, true));
            bytes += b - a;
        }
    }
    (bytes, moved)
}

/// Counts what a restore did.
pub(super) fn done(bytes: u64) {
    register();
    if bytes > 0 {
        RESTORED.fetch_add(1, Relaxed);
        RESTORED_BYTES.fetch_add(bytes, Relaxed);
    } else {
        NOTHING.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
#[path = "window_restore_tests.rs"]
mod tests;
