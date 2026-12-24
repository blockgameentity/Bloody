//! View leases on the mixed-view quarantine (`VICTORY_QUARANTINE_LEASE`, frames, default 64; `=0` = every hold runs to its planned end).
//!
//! **Why (w241 against w240).** Faster promotion moved 200 MB a frame from `not_promoted` to `cooling` and `banned` instead of taking it off
//! PCIe: the GPU read 353 MB a frame from the host, 341 before. The cooling is our own. Quarantines held 37k pages (2.48 GB), the CPU had
//! touched 0.12 GB. Of 1,876 fallback demotions 1,287 were *collateral*: a view was mixed only because a page of it was held for another view.
//! And w237 held 910 views for 600 frames or more of which 153 ever came back: a hold outlives the view it was made for, and every other
//! view over its pages pays.
//!
//! **The rule.** A hold belongs to the views it was made for, and lasts while one of them is in use:
//! * [`Leases::admit`] books each view that fell back, with its pages. [`Leases::touch`] renews its lease when it is stamped again
//!   (`keep_whole`) and when the placement census finds the GPU reading it from the host (one frame in 16, `uncovered_reason_at`);
//! * a view not seen for a lease is *dropped*: pages held for no other view go back to the cooldown they would have without the quarantine
//!   (a CPU strike runs its time and is remembered). A dropped view that comes back inside its planned hold doubles its lease (to 16x):
//!   an unlucky guess costs one more fallback, four times at most;
//! * a collateral view is held while one of its pages is blocked: by a page's own cooldown, or by a view that is. Its root gone, so is it;
//! * a view in use whose hold is about to end while a page of it stays blocked (a longer hold of a neighbour, a ban, an excluded page) is
//!   held on. Its other pages would be promoted only to be taken back at its next stamp;
//! * a fallback takes the *known, used* views that share a page with it along in the same demotion (`VICTORY_QUARANTINE_JOIN=0` = off).
//!   Each would be mixed at its next stamp and make a fallback of its own: a stall, a protection pass and a publish.
//!
//! What the GPU reads does not change: held pages are host pages, promoted pages are uploaded as ever. A view is named by the 64 KiB pages it
//! spans. Bounded: [`SLOTS`] views (direct-mapped; a view that loses its slot is held as without leases), [`MAX_VIEW_PAGES`] and
//! [`MAX_PAGES`]. `touch` is one load while nothing is booked, one probe otherwise.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

use super::backoff::GRID_FRAMES;

pub(super) const SLOTS: usize = 2048;
/// A view of more pages (256 MiB) is not leased.
const MAX_VIEW_PAGES: usize = 4096;
/// Pages remembered over all views.
const MAX_PAGES: usize = 1 << 17;
/// A lease doubles this often.
const MAX_SHIFT: u32 = 4;
/// Frames an unused view whose hold is over stays known.
const HISTORY: u64 = 4096;
/// Rounds of the reachability walks: a chain of views longer than this ends early (that view is held as without leases).
const MAX_ROUNDS: usize = 64;

static DROPPED: AtomicU64 = AtomicU64::new(0);
static UNROOTED: AtomicU64 = AtomicU64::new(0);
static RELEASED_PAGES: AtomicU64 = AtomicU64::new(0);
static CAME_BACK: AtomicU64 = AtomicU64::new(0);
static EXTENDED: AtomicU64 = AtomicU64::new(0);
static JOINED_VIEWS: AtomicU64 = AtomicU64::new(0);
static JOINED_PAGES: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static SWEEP_US: AtomicU64 = AtomicU64::new(0);
static SWEEP_MAX_US: AtomicU64 = AtomicU64::new(0);

/// Frames of a first lease; 0 = off.
pub(super) fn frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_QUARANTINE_LEASE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64))
}

pub(super) fn join_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_QUARANTINE_JOIN").map_or(true, |v| v.trim() != "0"))
}

struct View {
    id: u64,
    /// Its 64 KiB pages, as addresses (`[lo, hi)`) and as backing pages.
    lo: u64,
    hi: u64,
    keys: Vec<PageKey>,
    /// When its pages' hold ends, or would have ended if it was dropped.
    until: u64,
    /// When its own reason ends (0: held for another view's sake only).
    own: u64,
    dropped: bool,
    shift: u32,
}

impl View {
    fn held(&self, now: u64) -> bool {
        !self.dropped && self.until > now
    }
}

struct Seat {
    id: AtomicU64,
    seen: AtomicU64,
}

/// What a sweep did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Swept {
    pub dropped: usize,
    pub unrooted: usize,
    pub extended: usize,
    /// Pages a promoter may take again.
    pub freed: usize,
}

struct Book {
    views: Vec<Option<View>>,
    pages: usize,
    last_sweep: u64,
}

pub(super) struct Leases {
    seats: [Seat; SLOTS],
    len: AtomicUsize,
    book: Mutex<Book>,
}

pub(super) static LEASES: Leases = Leases::new();

fn pages_of(start: u64, len: u64) -> (u64, u64) {
    (start & !(GRANULE - 1), start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1))
}

fn id_of(lo: u64, hi: u64) -> u64 {
    ((lo / GRANULE).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hi / GRANULE).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).rotate_left(29) | 1
}

fn slot_of(id: u64) -> usize {
    (id >> 24) as usize % SLOTS
}

impl Leases {
    pub(super) const fn new() -> Self {
        Self {
            seats: [const { Seat { id: AtomicU64::new(0), seen: AtomicU64::new(0) } }; SLOTS],
            len: AtomicUsize::new(0),
            book: Mutex::new(Book { views: Vec::new(), pages: 0, last_sweep: 0 }),
        }
    }

    /// The view `[start, start + len)` is in use at `now`.
    #[inline]
    pub(super) fn touch(&self, start: u64, len: u64, now: u64) {
        if self.len.load(Relaxed) == 0 || len == 0 {
            return;
        }
        let (lo, hi) = pages_of(start, len);
        let id = id_of(lo, hi);
        let seat = &self.seats[slot_of(id)];
        if seat.id.load(Relaxed) == id && seat.seen.load(Relaxed) != now {
            seat.seen.store(now, Relaxed);
        }
    }

    fn in_use(&self, v: &View, now: u64, lease: u64) -> bool {
        now.saturating_sub(self.seats[slot_of(v.id)].seen.load(Relaxed)) <= lease << v.shift
    }

    /// Books the fallback of `[start, start + len)` (pages `keys`, held until `until`; `root`: for a reason of its own, not for another
    /// view's sake). Returns the pages of the used views to demote and hold with it (`join`).
    pub(super) fn admit(
        &self, start: u64, len: u64, keys: &[PageKey], until: u64, root: bool, now: u64, (lease, join): (u64, bool),
    ) -> Vec<PageKey> {
        let (lo, hi) = pages_of(start, len);
        let id = id_of(lo, hi);
        let slot = slot_of(id);
        let mut book = self.book.lock();
        if book.views.is_empty() {
            book.views.resize_with(SLOTS, || None);
        }
        let old = book.views[slot].take();
        if let Some(v) = &old {
            book.pages -= v.keys.len();
            self.len.fetch_sub(1, Relaxed);
        }
        let mut shift = 0;
        match old {
            Some(v) if v.id == id => {
                let early = v.dropped && now < v.until;
                CAME_BACK.fetch_add(u64::from(early), Relaxed);
                shift = (v.shift + u32::from(early)).min(MAX_SHIFT);
            }
            Some(_) => _ = EVICTED.fetch_add(1, Relaxed),
            None => {}
        }
        let mut extra = Vec::new();
        if keys.len() <= MAX_VIEW_PAGES && book.pages + keys.len() <= MAX_PAGES {
            if join {
                extra = self.join(&mut book, keys, until, now, lease);
            }
            book.pages += keys.len();
            let own = if root { until } else { 0 };
            book.views[slot] = Some(View { id, lo, hi, keys: keys.to_vec(), until, own, dropped: false, shift });
            self.seats[slot].id.store(id, Relaxed);
            self.seats[slot].seen.store(now, Relaxed);
            self.len.fetch_add(1, Relaxed);
        } else {
            self.seats[slot].id.store(0, Relaxed);
        }
        extra
    }

    /// The pages of every used view reachable from `keys` over shared pages and not held as long; those views are held until `until`.
    fn join(&self, book: &mut Book, keys: &[PageKey], until: u64, now: u64, lease: u64) -> Vec<PageKey> {
        let mut set: FxHashSet<PageKey> = keys.iter().copied().collect();
        let mut extra = Vec::new();
        for _ in 0..MAX_ROUNDS {
            let mut grew = false;
            for v in book.views.iter_mut().flatten() {
                if v.held(now) && v.until >= until || !self.in_use(v, now, lease) || !v.keys.iter().any(|k| set.contains(k)) {
                    continue;
                }
                if set.len() + v.keys.len() > MAX_VIEW_PAGES {
                    continue;
                }
                // Mixed by this fallback, for this fallback's sake: no reason of its own unless one still runs.
                if !v.held(now) {
                    v.own = 0;
                }
                (v.until, v.dropped) = (until, false);
                extra.extend(v.keys.iter().copied().filter(|&k| set.insert(k)));
                JOINED_VIEWS.fetch_add(1, Relaxed);
                grew = true;
            }
            if !grew {
                break;
            }
        }
        JOINED_PAGES.fetch_add(extra.len() as u64, Relaxed);
        extra
    }

    /// Drops the views nobody uses, holds on the used ones that would be mixed again at once, and releases pages held for nobody. Runs in the
    /// tick, before the ended holds are swept. `key_of`: the page an address shows now.
    pub(super) fn sweep<T>(
        &self, reg: &mut TileRegistry<T>, now: u64, lease: u64, max_pages: usize, key_of: impl Fn(u64) -> Option<PageKey>,
    ) -> Swept {
        let mut out = Swept::default();
        if self.len.load(Relaxed) == 0 {
            return out;
        }
        let mut book = self.book.lock();
        let book = &mut *book;
        // Holds that end before the sweep after next are looked at now.
        let step = now.saturating_sub(std::mem::replace(&mut book.last_sweep, now)).min(1024);
        let near = now.saturating_add((2 * step).max(GRID_FRAMES));
        let renewed = near.saturating_add(4 * GRID_FRAMES).checked_next_multiple_of(GRID_FRAMES).unwrap_or(u64::MAX);
        let (mut gone, mut ending) = (Vec::new(), false);
        for slot in 0..book.views.len() {
            let Some(v) = &mut book.views[slot] else { continue };
            let idle = now.saturating_sub(self.seats[slot].seen.load(Relaxed));
            if v.held(now) {
                if !self.in_use(v, now, lease) {
                    v.dropped = true;
                    out.dropped += 1;
                    gone.push(slot);
                } else if v.until <= near {
                    if never_whole(reg, v, &key_of) {
                        v.own = renewed;
                    }
                    ending = true;
                }
            } else if v.until <= now && idle > HISTORY {
                book.pages -= v.keys.len();
                book.views[slot] = None;
                self.seats[slot].id.store(0, Relaxed);
                self.len.fetch_sub(1, Relaxed);
            }
        }
        if gone.is_empty() && !ending {
            return out;
        }
        self.settle(reg, book, now, near, max_pages, &mut gone, &mut out);
        out
    }

    /// Works out how long each used view's pages are needed (`need`), holds views on, drops the unrooted and releases.
    #[allow(clippy::too_many_arguments)]
    fn settle<T>(
        &self, reg: &mut TileRegistry<T>, book: &mut Book, now: u64, near: u64, max_pages: usize, gone: &mut Vec<usize>, out: &mut Swept,
    ) {
        // How long a view is blocked: by its own reason or a page's own cooldown to begin with, then by what it shares pages with.
        let mut need: FxHashMap<PageKey, u64> = FxHashMap::default();
        let mut open: Vec<(usize, u64)> = Vec::new();
        for (slot, v) in book.views.iter().enumerate() {
            let Some(v) = v.as_ref().filter(|v| v.held(now)) else { continue };
            let pages = v.keys.iter().map(|&k| reg.own_cooldown(k, now)).filter(|&u| u != u64::MAX).max().unwrap_or(0);
            open.push((slot, v.own.max(pages)));
        }
        for &(slot, blocked) in open.iter().filter(|o| o.1 > now) {
            raise(&mut need, &book.views[slot].as_ref().unwrap().keys, blocked);
        }
        for _ in 0..MAX_ROUNDS {
            let mut grew = false;
            for (slot, blocked) in &mut open {
                let keys = &book.views[*slot].as_ref().unwrap().keys;
                let most = keys.iter().filter_map(|k| need.get(k)).copied().max().unwrap_or(0);
                if most > *blocked {
                    *blocked = most;
                    raise(&mut need, keys, most);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        for &(slot, blocked) in &open {
            let v = book.views[slot].as_mut().unwrap();
            if blocked <= now {
                v.dropped = true;
                out.unrooted += 1;
                gone.push(slot);
            } else if v.until <= near && blocked > v.until {
                v.until = blocked;
                reg.quarantine_pages(&v.keys, blocked, now, now, max_pages);
                out.extended += 1;
            } else if blocked < v.until {
                // It was held on for a neighbour that is gone: back to what still blocks it.
                v.until = blocked;
                gone.push(slot);
            }
        }
        // `need` has every view still held, so a page goes only as far as the last of them allows.
        for &slot in gone.iter() {
            for &k in &book.views[slot].as_ref().unwrap().keys {
                out.freed += usize::from(reg.shorten_quarantine(k, need.get(&k).copied().unwrap_or(0), now));
            }
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.len.load(Relaxed)
    }
}

fn raise(need: &mut FxHashMap<PageKey, u64>, keys: &[PageKey], until: u64) {
    for &k in keys {
        let e = need.entry(k).or_insert(0);
        *e = (*e).max(until);
    }
}

/// A page of the view can be no tile however long we wait: banned, excluded, or nothing the tiles can take behind it.
fn never_whole<T>(reg: &TileRegistry<T>, v: &View, key_of: &impl Fn(u64) -> Option<PageKey>) -> bool {
    (v.lo / GRANULE..v.hi / GRANULE).any(|g| {
        let va = g * GRANULE;
        reg.owner(va).is_none() && (reg.is_va_excluded(va) || key_of(va).is_none_or(|k| reg.is_host(k)))
    })
}

/// [`Leases::sweep`] over the live books; `true`: a page may be promoted again.
pub(super) fn sweep(reg: &mut super::reglock::Registry, now: u64, max_pages: usize) -> bool {
    if frames() == 0 {
        return false;
    }
    let clock = std::time::Instant::now();
    let s = LEASES.sweep(reg, now, frames(), max_pages, super::mixedq::key_at);
    let us = clock.elapsed().as_micros() as u64;
    SWEEP_US.fetch_add(us, Relaxed);
    SWEEP_MAX_US.fetch_max(us, Relaxed);
    DROPPED.fetch_add(s.dropped as u64, Relaxed);
    UNROOTED.fetch_add(s.unrooted as u64, Relaxed);
    EXTENDED.fetch_add(s.extended as u64, Relaxed);
    RELEASED_PAGES.fetch_add(s.freed as u64, Relaxed);
    s.freed != 0
}

/// The view is stamped or read now (`keep_whole`, the placement census).
#[inline]
pub(super) fn touch(start: u64, len: u64) {
    if LEASES.len.load(Relaxed) != 0 {
        LEASES.touch(start, len, crate::frame::current());
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("frames", frames()),
        ("views", LEASES.len.load(Relaxed) as u64),
        ("dropped", DROPPED.load(Relaxed)),
        ("unrooted", UNROOTED.load(Relaxed)),
        ("released_pages", RELEASED_PAGES.load(Relaxed)),
        ("came_back", CAME_BACK.load(Relaxed)),
        ("extended", EXTENDED.load(Relaxed)),
        ("joined_views", JOINED_VIEWS.load(Relaxed)),
        ("joined_pages", JOINED_PAGES.load(Relaxed)),
        ("evicted", EVICTED.load(Relaxed)),
        ("sweep_us", SWEEP_US.load(Relaxed)),
        ("sweep_max_us", SWEEP_MAX_US.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.lease.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_lease_tests.rs"]
mod tests;
