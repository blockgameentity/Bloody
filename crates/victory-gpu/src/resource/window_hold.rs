//! `VICTORY_SHADOW_WINDOW_HOLD` (default on, `=0` = off): a host import never leaves a live device-local window displaced.
//!
//! `register_import` and `hold_chunk` enter a host range over whatever the table holds, live shadow windows included. The
//! 250 ms tick (`phys/vram_shadow/window.rs`) puts such a window back, but until then every stamp over it answers the host
//! copy. w305: 61 dispatches in ~50 ms, `993228c8` among them; the kernel wrote one dword per 32-byte element into the
//! *host* copy, the next tick found 128 changed runs in the two edges and sent the shadow home with a ban. Whether an import
//! falls between a creation and the frame's stamps is luck, and so was the shadow (0.02 or 0.95 ms a frame). The writes to
//! the interior were lost without a trace: only the edges are compared.
//!
//! So the windows are kept in a book beside the table, and an import that covers some of them enters them again *before it
//! drops the table's write lock*: no reader ever sees the host address there. The table afterwards is the one the tick's
//! `devmem_republish` leaves, only without the time in between.
//!
//! Rules, each one tested:
//! - a window is in the book from its publish (under the table's write lock) until its retract is *asked for* (before the
//!   table is waited for): a retract that is deferred behind a reader is never undone by an import;
//! - a remap that takes the window's range out of the table takes it out of the book;
//! - the import's memory stays keyed at each part that is left of it, as for any window cut into an import;
//! - an import that lies under windows completely is left as it was before this rule: nothing of it would remain, and its
//!   caller binds its buffer;
//! - a window is held at most `VICTORY_SHADOW_WINDOW_HOLD_MAX` (64) times: a view that asks for the host range again at every
//!   bind would otherwise pin memory at every bind. Past it the tick's repair is all there is, as before.
//!
//! Counters `vram_shadow.window.hold.*`. Not a translator switch (no warm).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::overlay::{self, Map, Moved};
use super::window_check::{Window, state_in};

type Value = (u64, u64, u64);

const MAX_HOLDS: u32 = 64;

#[derive(Clone, Copy, Debug)]
struct Entry {
    lo: u64,
    hi: u64,
    value: Value,
    holds: u32,
}

/// A window an import is about to cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    lo: u64,
    hi: u64,
    value: Value,
    /// The table answered the window for all of it before the import: nothing stamped from it goes stale.
    whole: bool,
}

/// The live windows. A handful to a few hundred, so a plain list.
#[derive(Default)]
struct Book(Vec<Entry>);

impl Book {
    fn enter(&mut self, lo: u64, hi: u64, value: Value) {
        // The same window again (the tick's repair) keeps its count, or the bound would never be reached.
        let holds = self
            .0
            .iter()
            .find(|e| (e.lo, e.hi, e.value) == (lo, hi, value))
            .map_or(0, |e| e.holds);
        self.gone(lo, hi);
        self.0.push(Entry {
            lo,
            hi,
            value,
            holds,
        });
    }

    /// A window that loses any part is not held any more.
    fn gone(&mut self, lo: u64, hi: u64) {
        self.0.retain(|e| e.hi <= lo || e.lo >= hi);
    }

    /// The windows to enter again after an import of `lo..hi`, sorted, and how many were past `max`.
    fn over(&mut self, all: &Map, lo: u64, hi: u64, max: u32) -> (Vec<Kept>, u64) {
        let mut found: Vec<&mut Entry> = self
            .0
            .iter_mut()
            .filter(|e| e.lo < hi && e.hi > lo)
            .collect();
        found.sort_unstable_by_key(|e| e.lo);
        let asked = found.len();
        found.retain(|e| e.holds < max);
        let capped = (asked - found.len()) as u64;
        if overlay::uncovered(found.iter().map(|e| e.lo..e.hi), lo, hi).is_empty() {
            return (Vec::new(), capped);
        }
        let kept = found
            .into_iter()
            .map(|e| {
                e.holds += 1;
                let whole = state_in(all, e.lo, e.hi - e.lo, e.value.0, e.value.1) == Window::Whole;
                Kept {
                    lo: e.lo,
                    hi: e.hi,
                    value: e.value,
                    whole,
                }
            })
            .collect();
        (kept, capped)
    }
}

/// Lock order: the import table, then the book. Nothing is called with the book held, and it reads no title memory, so a
/// fault service may take it.
static BOOK: parking_lot::Mutex<Book> = parking_lot::Mutex::new(Book(Vec::new()));
static LEN: AtomicUsize = AtomicUsize::new(0);

static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_BYTES: AtomicU64 = AtomicU64::new(0);
static WAS_DISPLACED: AtomicU64 = AtomicU64::new(0);
static CAPPED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests: the switch, on this thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_WINDOW_HOLD").is_none_or(|v| v != "0"))
}

fn max_holds() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_SHADOW_WINDOW_HOLD_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(MAX_HOLDS)
    })
}

/// A window goes into the table (under its write lock).
pub(super) fn entered(lo: u64, hi: u64, value: Value) {
    if !on() || hi <= lo {
        return;
    }
    let mut book = BOOK.lock();
    book.enter(lo, hi, value);
    LEN.store(book.0.len(), Relaxed);
}

/// The windows over `lo..hi` are on their way out: call *before* the table is waited for.
pub(super) fn gone(lo: u64, hi: u64) {
    // No early exit on `LEN`: a retract must not miss a publish it cannot see yet.
    if !on() {
        return;
    }
    let mut book = BOOK.lock();
    book.gone(lo, hi);
    LEN.store(book.0.len(), Relaxed);
}

/// The live windows an import of `lo..hi` is about to cover; call under the table's write lock, before the import goes in.
pub(super) fn over(all: &Map, lo: u64, hi: u64) -> Vec<Kept> {
    if LEN.load(Relaxed) == 0 || !on() {
        return Vec::new();
    }
    let (kept, capped) = BOOK.lock().over(all, lo, hi, max_holds());
    CAPPED.fetch_add(capped, Relaxed);
    HELD.fetch_add(kept.len() as u64, Relaxed);
    HELD_BYTES.fetch_add(
        kept.iter().map(|k| k.hi.min(hi) - k.lo.max(lo)).sum(),
        Relaxed,
    );
    WAS_DISPLACED.fetch_add(kept.iter().filter(|k| !k.whole).count() as u64, Relaxed);
    kept
}

/// Enters `kept` over the import that has just gone in, under the same write lock. Answers the ranges whose device address
/// changed for a reader (only those of windows that were displaced before) and the memory nothing names any more.
pub(super) fn reenter<H: Clone>(
    all: &mut Map,
    held: &mut overlay::Keyed<H>,
    kept: &[Kept],
) -> (Vec<Moved>, Vec<H>) {
    let (mut moved, mut orphans) = (Vec::new(), Vec::new());
    for k in kept {
        super::import_heal::note_cut(all, k.lo, k.hi);
        let (m, o) = overlay::insert(all, Some(&mut *held), k.lo, k.hi, k.value);
        if !k.whole {
            moved.extend(m);
        }
        orphans.extend(o);
    }
    (moved, orphans)
}

/// `moved` without the parts under windows that answered before the import and answer after it.
pub(super) fn spared(moved: Vec<Moved>, kept: &[Kept]) -> Vec<Moved> {
    if !kept.iter().any(|k| k.whole) {
        return moved;
    }
    let mut out = Vec::with_capacity(moved.len());
    for (lo, hi, gap) in moved {
        let over = kept
            .iter()
            .filter(|k| k.whole && k.lo < hi && k.hi > lo)
            .map(|k| k.lo..k.hi);
        out.extend(
            overlay::uncovered(over, lo, hi)
                .into_iter()
                .map(|(a, b)| (a, b, gap)),
        );
    }
    out
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("held", &HELD),
        ("held_bytes", &HELD_BYTES),
        ("was_displaced", &WAS_DISPLACED),
        ("capped", &CAPPED),
    ] {
        out.push((format!("vram_shadow.window.hold.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "window_hold_tests.rs"]
mod tests;
