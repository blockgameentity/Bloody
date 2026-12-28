//! `VICTORY_VRAM_TILES_SEAM_ADAPT=1` (default off; only with `VICTORY_VRAM_TILES_SEAM_WT=1`, turns `_SEAM_FAST` and `_SEAM_HOLD` on):
//! a seam page the CPU keeps faulting on goes home, the others stay in VRAM.
//!
//! **The storm (r200-seam-fast).** 26,142 `seam_dirty` answers (28.3 s) for 347 marks. A page the GPU may write is closed at every
//! submission, and the CPU's next access to it is a trap: a GPU wait, a readback, two `mprotect`s. Staying open is only sound where the
//! GPU cannot write the page (63 hits), and nothing says when it has *not* written one: the ledger of declared writes
//! (`vram_tiles_wait.rs`) misses undeclared writers, and a page left open answers a CPU read of GPU bytes with old ones, with no fault.
//! Guest reads were a second loop: the second read of a page demoted its tile, but the mark cancels the cooldown, so it was
//! promoted again at once (`demoted_by.fault` 7.2k -> 14.1k).
//!
//! **The rule.** Every trapped CPU access to a seam page (write or guest read, stale retries too: each costs its thread a GPU wait) is one
//! charge in the page's bucket, and [`LEAK`] frames take one out. The mean of that run was 75 faults a page, which a count over a short window
//! need not ever see. Past the burst (`VICTORY_VRAM_TILES_SEAM_WT_BUDGET`, 6 when unset) the page **yields**: it loses its mark, is
//! demoted by the ordinary path (the readback merges what the CPU wrote) and is held off the tiles and off the seam mode for
//! [`HOLD`] frames, doubled each time it comes back as bad, up to [`HOLD_MOST`]. Until then guest reads are snapshots, not demotions.
//!
//! **What it costs.** A view must be one run in VRAM, so *every view over a held page* goes to the host whole, not just the page. Read
//! `seam_adapt.held_view_bytes` for that loss, and `top16_charges` of `charges` for how few pages make the storm.
//!
//! A page a recorded one-time write names (`vram_tiles_rare.rs`) is never charged and never yields.
//!
//! Lock order: tile gate -> `REG` -> `BOOK` (innermost).

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

/// Frames that take one charge out of a page's bucket.
pub(super) const LEAK: u64 = 240;
/// The first hold of a page that yielded, and the longest.
pub(super) const HOLD: u64 = 240;
pub(super) const HOLD_MOST: u64 = 3840;
/// Charges a page may have at once when `VICTORY_VRAM_TILES_SEAM_WT_BUDGET` is not set.
pub(super) const BURST: u32 = 6;
const PAGES_MOST: usize = 16_384;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::enabled() && std::env::var_os("VICTORY_VRAM_TILES_SEAM_ADAPT").is_some_and(|v| v == "1"))
}

fn burst() -> u32 {
    match super::fault_budget() {
        0 => BURST,
        n => n,
    }
}

#[derive(Default)]
struct Page {
    /// Charges in the bucket, and the frame up to which the leak was taken out.
    charge: u32,
    at: u64,
    /// Yields in a row, and the frame the last hold ends.
    yields: u32,
    until: u64,
    /// All charges ever, for the counters.
    total: u64,
}

impl Page {
    fn hold(&self) -> u64 {
        HOLD.saturating_mul(1 << self.yields.min(16)).min(HOLD_MOST)
    }
}

#[derive(Default)]
pub(super) struct Book {
    pages: BTreeMap<PageKey, Page>,
}

impl Book {
    pub(super) const fn new() -> Self {
        Self { pages: BTreeMap::new() }
    }

    /// One trapped access to `key` at `now`. `Some(frame)`: too many, the page is off the seam mode until then.
    pub(super) fn charge(&mut self, key: PageKey, now: u64, burst: u32) -> Option<u64> {
        if self.pages.len() >= PAGES_MOST && !self.pages.contains_key(&key) {
            self.pages.retain(|_, p| now < p.until.max(p.at).saturating_add(HOLD_MOST));
        }
        let p = self.pages.entry(key).or_insert_with(|| Page { at: now, ..Page::default() });
        let leaked = now.saturating_sub(p.at) / LEAK;
        if leaked >= u64::from(p.charge) {
            (p.charge, p.at) = (0, now.max(p.at));
        } else {
            p.charge -= leaked as u32;
            p.at += leaked * LEAK;
        }
        p.charge += 1;
        p.total += 1;
        if p.charge <= burst {
            return None;
        }
        // Good for four times as long as it would be held next: what it did before is forgotten.
        if now.saturating_sub(p.until) >= p.hold().saturating_mul(4) {
            p.yields = 0;
        }
        p.until = now.saturating_add(p.hold());
        p.yields = p.yields.saturating_add(1);
        p.charge = 0;
        Some(p.until)
    }

    /// The frame `key`'s hold ends (`None`: not held at `now`).
    pub(super) fn held_until(&self, key: PageKey, now: u64) -> Option<u64> {
        self.pages.get(&key).map(|p| p.until).filter(|&u| now < u)
    }

    /// Pages ever charged (as far as the book still holds them) and the charges of the 16 worst.
    fn worst(&self) -> (u64, u64) {
        let mut n: Vec<u64> = self.pages.values().map(|p| p.total).collect();
        n.sort_unstable_by(|a, b| b.cmp(a));
        (n.len() as u64, n.iter().take(16).sum())
    }
}

/// A trapped CPU access to the seam tile `key`. `true` = the page yields: its mark is gone and the caller demotes it.
/// A page without a mark (another thread's fault took it while this one waited for the gate) goes home too.
pub(super) fn trapped_in<T>(book: &mut Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64, burst: u32) -> bool {
    if !reg.is_seam(key) {
        return true;
    }
    let Some(until) = book.charge(key, now, burst) else { return false };
    reg.unmark_seam(key);
    if YIELDS.fetch_add(1, Relaxed) < 32 {
        let va = reg.get(key).and_then(|e| e.aliases.iter().next().copied()).unwrap_or(0);
        tracing::info!(address = format_args!("{va:#x}"), backing = key.0, page = key.1, frame = now, until, "a seam page the CPU keeps faulting on goes home");
    }
    true
}

/// `key` was demoted, by whatever: a page that yielded cools until its hold ends, as the CPU's doing.
pub(super) fn demoted_in<T>(book: &Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64) {
    if let Some(until) = book.held_until(key, now) {
        reg.hold_pages(&[key], until);
        reg.mark_cpu_struck(key);
    }
}

static BOOK: Mutex<Book> = Mutex::new(Book::new());
static CHARGES: AtomicU64 = AtomicU64::new(0);
static READ_CHARGES: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);
static HELD_VIEWS: AtomicU64 = AtomicU64::new(0);
static HELD_VIEW_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn trapped<T>(reg: &mut TileRegistry<T>, key: PageKey, read: bool) -> bool {
    CHARGES.fetch_add(1, Relaxed);
    READ_CHARGES.fetch_add(u64::from(read), Relaxed);
    trapped_in(&mut BOOK.lock(), reg, key, crate::frame::current(), burst())
}

pub(super) fn demoted<T>(reg: &mut TileRegistry<T>, key: PageKey) {
    demoted_in(&BOOK.lock(), reg, key, crate::frame::current());
}

/// Whether one of `keys`, which the view of `len` bytes needs marked, is held.
pub(super) fn holds(keys: impl IntoIterator<Item = PageKey>, len: u64, now: u64) -> bool {
    let book = BOOK.lock();
    let held = keys.into_iter().any(|k| book.held_until(k, now).is_some());
    if held {
        HELD_VIEWS.fetch_add(1, Relaxed);
        HELD_VIEW_BYTES.fetch_add(len, Relaxed);
    }
    held
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let (pages, top16) = BOOK.lock().worst();
    for (n, v) in [
        ("on", u64::from(enabled())), ("charges", CHARGES.load(Relaxed)), ("read_charges", READ_CHARGES.load(Relaxed)),
        ("yields", YIELDS.load(Relaxed)), ("pages", pages), ("top16_charges", top16),
        ("held_views", HELD_VIEWS.load(Relaxed)), ("held_view_bytes", HELD_VIEW_BYTES.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.seam_adapt.{n}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_seam_adapt_tests.rs"]
mod tests;
