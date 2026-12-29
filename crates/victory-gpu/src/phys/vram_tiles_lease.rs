//! View leases on the mixed-view quarantine (`VICTORY_QUARANTINE_LEASE`, frames, default 180; `=0` = every hold runs to its planned end).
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
//! **The first lease (2026-12-24, w242).** 64 frames dropped 335 views, of which 169 came back inside their hold: each a fallback (7.4 ms) that a
//! longer look would have saved. A view the GPU reads in place is seen by the census once in 16 frames at best, and one stamped once and
//! reused is seen only then. Now 180, doubled at each relapse (360, 720, .. 2880): `returning_views_*` in the model.
//!
//! **What a sweep costs (`vram_tiles_lease_sweep.rs`).** It held `REG` for up to 7.4 ms (w242). It now works on views, not pages, and does what is
//! left per page in steps of [`sweep::STEP_PAGES`], each its own `REG` scope.
//!
//! What the GPU reads does not change: held pages are host pages, promoted pages are uploaded as ever. A view is named by the 64 KiB pages it
//! spans. Bounded: [`SLOTS`] views (two to a place; a view that loses its slot is held as without leases), [`MAX_VIEW_PAGES`] and
//! [`MAX_PAGES`]. `touch` is one load while nothing is booked, one probe otherwise.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

#[path = "cooling_lease_v3.rs"]
pub(super) mod cooling_lease_v3;
#[path = "vram_tiles_lease_sweep.rs"]
mod sweep;
pub(super) use sweep::tick;

pub(super) const SLOTS: usize = 4096;
/// A view of more pages (256 MiB) is not leased.
const MAX_VIEW_PAGES: usize = 4096;
/// Pages remembered over all views.
const MAX_PAGES: usize = 1 << 17;
/// A lease doubles this often.
const MAX_SHIFT: u32 = 4;
/// Frames an unused view whose hold is over stays known.
const HISTORY: u64 = 4096;

static DROPPED: AtomicU64 = AtomicU64::new(0);
static UNROOTED: AtomicU64 = AtomicU64::new(0);
static RELEASED_PAGES: AtomicU64 = AtomicU64::new(0);
static CAME_BACK: AtomicU64 = AtomicU64::new(0);
static EXTENDED: AtomicU64 = AtomicU64::new(0);
static JOINED_VIEWS: AtomicU64 = AtomicU64::new(0);
static JOINED_PAGES: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);

/// Frames of a first lease; 0 = off.
pub(super) fn frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    let base = *N.get_or_init(|| std::env::var("VICTORY_QUARANTINE_LEASE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(180));
    super::async_demote::lease_frames(base)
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
    keys: Arc<[PageKey]>,
    /// The booked views that share a page with it.
    next_to: SmallVec<[u16; 6]>,
    /// When its pages' hold ends, or would have ended if it was dropped.
    until: u64,
    /// When its own reason ends (0: held for another view's sake only).
    own: u64,
    dropped: bool,
    shift: u32,
    /// The latest end of a cooldown of its pages' own, over the first `looked` of them. It cannot move while they are held: no tile, no
    /// fault, no strike.
    cools: u64,
    looked: usize,
    /// The latest end of a CPU touch's own cooldown among them, and whether one can never be a tile (the class counters).
    struck: u64,
    hard: bool,
    /// How many of its pages were asked whether they can ever be tiles, near the end of its hold.
    asked: usize,
    /// When the last reason for its hold ends, a neighbour's included, by the last settling.
    blocked: u64,
    /// Frame when this view's current hold episode started (anchored cap for `cooling_lease_v3`).
    admitted_at: u64,
    /// Initial planned end frame at admission (never grows via extension).
    initial_until: u64,
    /// Lease extensions already granted during this hold episode.
    ext_count: u16,
    /// True if admitted as a genuine root fallback (`root == true`), not a collateral/joined view.
    root_owned: bool,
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

struct Book {
    views: Vec<Option<View>>,
    /// The views over each page.
    index: FxHashMap<PageKey, SmallVec<[u16; 4]>>,
    pages: usize,
    sweep: sweep::State,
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

/// The first of the two slots of `id`.
fn pair_of(id: u64) -> usize {
    (id >> 24) as usize % SLOTS & !1
}

impl Book {
    const fn new() -> Self {
        Self {
            views: Vec::new(),
            index: FxHashMap::with_hasher(rustc_hash::FxBuildHasher),
            pages: 0,
            sweep: sweep::State { frame: 0, near: 0, renewed: 0, work: VecDeque::new() },
        }
    }

    fn insert(&mut self, slot: usize, mut v: View) {
        for &k in v.keys.iter() {
            let over = self.index.entry(k).or_default();
            for &o in over.iter() {
                if !v.next_to.contains(&o) {
                    self.views[usize::from(o)].as_mut().unwrap().next_to.push(slot as u16);
                    v.next_to.push(o);
                }
            }
            over.push(slot as u16);
        }
        self.pages += v.keys.len();
        self.views[slot] = Some(v);
    }

    fn remove(&mut self, slot: usize) -> Option<View> {
        let v = self.views[slot].take()?;
        for k in v.keys.iter() {
            let over = self.index.get_mut(k).unwrap();
            over.retain(|o| usize::from(*o) != slot);
            if over.is_empty() {
                self.index.remove(k);
            }
        }
        for &o in &v.next_to {
            self.views[usize::from(o)].as_mut().unwrap().next_to.retain(|n| usize::from(*n) != slot);
        }
        self.pages -= v.keys.len();
        Some(v)
    }
}

impl Leases {
    pub(super) const fn new() -> Self {
        Self {
            seats: [const { Seat { id: AtomicU64::new(0), seen: AtomicU64::new(0) } }; SLOTS],
            len: AtomicUsize::new(0),
            book: Mutex::new(Book::new()),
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
        let at = pair_of(id);
        for seat in &self.seats[at..at + 2] {
            if seat.id.load(Relaxed) == id && seat.seen.load(Relaxed) != now {
                seat.seen.store(now, Relaxed);
            }
        }
    }

    fn in_use(&self, slot: usize, v: &View, now: u64, lease: u64) -> bool {
        now.saturating_sub(self.seats[slot].seen.load(Relaxed)) <= lease << v.shift
    }

    /// The slot of `id`: its own, else a free one of its two, else that of the view that is not held, or was seen longer ago.
    fn slot_for(&self, book: &Book, id: u64, now: u64) -> usize {
        let at = pair_of(id);
        let age = |s: usize| match &book.views[s] {
            Some(v) if v.id == id => (0, 0),
            None => (1, 0),
            Some(v) => (2 + u8::from(v.held(now)), self.seats[s].seen.load(Relaxed)),
        };
        if age(at + 1) < age(at) { at + 1 } else { at }
    }

    /// Books the fallback of `[start, start + len)` (pages `keys`, held until `until`; `root`: for a reason of its own, not for another
    /// view's sake). Returns the pages of the used views to demote and hold with it (`join`).
    pub(super) fn admit(
        &self, start: u64, len: u64, keys: &[PageKey], until: u64, root: bool, now: u64, (lease, join): (u64, bool),
    ) -> Vec<PageKey> {
        let (lo, hi) = pages_of(start, len);
        let id = id_of(lo, hi);
        let mut book = self.book.lock();
        let book = &mut *book;
        if book.views.is_empty() {
            book.views.resize_with(SLOTS, || None);
        }
        let slot = self.slot_for(book, id, now);
        let old = book.remove(slot);
        self.len.fetch_sub(usize::from(old.is_some()), Relaxed);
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
        let until = if cooling_lease_v3::enabled() && !root {
            cooling_lease_v3::cap_collateral_admit(until, now)
        } else {
            until
        };
        let mut extra = Vec::new();
        if keys.len() <= MAX_VIEW_PAGES && book.pages + keys.len() <= MAX_PAGES {
            if join {
                if cooling_lease_v3::enabled() {
                    if !root || cooling_lease_v3::MAX_JOIN_PAGES == 0 {
                        cooling_lease_v3::note_join_skipped();
                    } else {
                        extra = self.join(book, keys, until, now, lease);
                    }
                } else {
                    extra = self.join(book, keys, until, now, lease);
                }
            }
            let own = if root { until } else { 0 };
            book.insert(slot, View {
                id,
                lo,
                hi,
                keys: keys.into(),
                next_to: SmallVec::new(),
                until,
                own,
                dropped: false,
                shift,
                cools: 0,
                looked: 0,
                struck: 0,
                hard: false,
                asked: 0,
                blocked: until,
                admitted_at: now,
                initial_until: until,
                ext_count: 0,
                root_owned: root,
            });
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
        let max_join = if crate::phys::pool_promote::cooling_slim_v2::enabled() {
            crate::phys::pool_promote::cooling_slim_v2::MAX_JOIN_PAGES
        } else {
            usize::MAX
        };
        let mut set: FxHashSet<PageKey> = keys.iter().copied().collect();
        let mut extra = Vec::new();
        let mut met: FxHashSet<u16> = FxHashSet::default();
        let mut walk: VecDeque<u16> = VecDeque::new();
        for k in keys {
            walk.extend(book.index.get(k).into_iter().flatten().filter(|&&s| met.insert(s)));
        }
        while let Some(slot) = walk.pop_front() {
            if extra.len() >= max_join {
                crate::phys::pool_promote::cooling_slim_v2::note_join_capped();
                break;
            }
            let slot = usize::from(slot);
            let v = book.views[slot].as_mut().unwrap();
            if v.held(now) && v.until >= until || !self.in_use(slot, v, now, lease) || set.len() + v.keys.len() > MAX_VIEW_PAGES {
                continue;
            }
            // Mixed by this fallback, for this fallback's sake: no reason of its own unless one still runs.
            if !v.held(now) {
                v.own = 0;
            }
            (v.until, v.dropped, v.blocked) = (until, false, until);
            (v.cools, v.looked, v.asked, v.struck, v.hard) = (0, 0, 0, 0, false);
            extra.extend(v.keys.iter().copied().filter(|&k| set.insert(k)));
            if max_join == usize::MAX {
                walk.extend(v.next_to.iter().filter(|&&s| met.insert(s)));
            }
            JOINED_VIEWS.fetch_add(1, Relaxed);
        }
        JOINED_PAGES.fetch_add(extra.len() as u64, Relaxed);
        extra
    }

    /// Up to `most` page addresses of held views, from a place that moves with `now` (the write probe samples them).
    pub(super) fn held_pages(&self, now: u64, most: usize) -> Vec<u64> {
        let book = self.book.lock();
        let n = book.views.len();
        let from = now as usize % n.max(1);
        let held = (0..n).filter_map(|i| book.views[(from + i) % n].as_ref().filter(|v| v.held(now)));
        held.flat_map(|v| (v.lo..v.hi).step_by(GRANULE as usize).skip(now as usize % 4).step_by(3)).take(most).collect()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.len.load(Relaxed)
    }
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
    ]
    .into_iter()
    .chain(sweep::counts())
    {
        out.push((format!("vram_tiles.lease.{name}"), v));
    }
    cooling_lease_v3::counts(out);
}

#[cfg(test)]
#[path = "vram_tiles_lease_tests.rs"]
mod tests;
