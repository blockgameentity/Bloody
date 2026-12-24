//! The sweep of the view leases: drops the views nobody uses, holds on the used ones that would be mixed again at once, and gives pages held for
//! nobody back to the promoter.
//!
//! **Cost (w242: `lease.sweep_max_us` 7,439 under `REG`).** Whenever one hold ended it asked the registry for the cooldown of every page of every held
//! view (three tree lookups each, 37k pages) and carried the answers over shared pages in rounds. Neither is needed:
//! * a view is blocked by its own reason, by a cooldown of a page's own, or by a view it shares a page with that is. So **all views of a connected
//!   group are blocked until the same frame**, the latest of the group's: a walk over views and their neighbours ([`super::View::next_to`],
//!   kept when a view is booked), no pages;
//! * a page's own cooldown cannot move while the page is held (no tile, so no fault and no strike), so it is looked up once a hold;
//! * what remains per page (that look-up, holding on, giving back) is cut into steps of [`STEP_PAGES`] pages. Each step is a `REG` scope of its own
//!   and [`tick`] leaves the lock alone in between. The state between two steps is whole: a page waiting in [`State::work`] is only held a few
//!   steps longer, and what a page is still needed for is asked when its turn comes, so views booked in between count.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::backoff::GRID_FRAMES;
use super::*;
use victory_devmem::vram_tiles::TileRegistry;

/// Registry pages looked at or changed in one `REG` scope.
pub(super) const STEP_PAGES: usize = 384;
/// Steps of one tick (1 s): 98k pages, more than the quarantine holds.
const MAX_STEPS: usize = 256;

static SWEEP_US: AtomicU64 = AtomicU64::new(0);
/// The longest `REG` scope of a step.
static SWEEP_MAX_US: AtomicU64 = AtomicU64::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);
static UNFINISHED: AtomicU64 = AtomicU64::new(0);

/// What a sweep did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Swept {
    pub dropped: usize,
    pub unrooted: usize,
    pub extended: usize,
    /// Pages a promoter may take again.
    pub freed: usize,
}

/// Pages to hold until a frame, or (`None`) only as long as the views still held need them; `.2` of them are done.
type Work = (Arc<[PageKey]>, Option<u64>, usize);

/// Where the sweep of `frame` is.
pub(super) struct State {
    pub(super) frame: u64,
    /// Holds that end by then are looked at now: the sweep after next would come too late.
    pub(super) near: u64,
    /// How long a view that can never be whole is held on.
    pub(super) renewed: u64,
    pub(super) work: VecDeque<Work>,
}

impl State {
    fn begin(&mut self, now: u64) {
        if self.frame == now {
            return;
        }
        let step = now.saturating_sub(std::mem::replace(&mut self.frame, now)).min(1024);
        self.near = now.saturating_add((2 * step).max(GRID_FRAMES));
        self.renewed = self.near.saturating_add(4 * GRID_FRAMES).checked_next_multiple_of(GRID_FRAMES).unwrap_or(u64::MAX);
    }
}

impl Leases {
    /// One step of the sweep at `now`; `true`: there is more to do. `key_of`: the page an address shows now.
    pub(super) fn step<T>(
        &self, reg: &mut TileRegistry<T>, now: u64, lease: u64, max_pages: usize, key_of: &impl Fn(u64) -> Option<PageKey>, out: &mut Swept,
    ) -> bool {
        if self.len.load(Relaxed) == 0 && self.book.lock().sweep.work.is_empty() {
            return false;
        }
        let mut book = self.book.lock();
        let book = &mut *book;
        book.sweep.begin(now);
        let mut left = STEP_PAGES;
        let mut settle = false;
        for slot in 0..book.views.len() {
            let Some(v) = &mut book.views[slot] else { continue };
            if v.held(now) {
                if !self.in_use(slot, v, now, lease) {
                    v.dropped = true;
                    book.sweep.work.push_back((v.keys.clone(), None, 0));
                    out.dropped += 1;
                    settle = true;
                } else {
                    settle |= v.until <= book.sweep.near;
                }
            } else if v.until <= now && now.saturating_sub(self.seats[slot].seen.load(Relaxed)) > HISTORY && left != 0 {
                left = left.saturating_sub(v.keys.len());
                book.remove(slot);
                self.seats[slot].id.store(0, Relaxed);
                self.len.fetch_sub(1, Relaxed);
            }
        }
        if !look(reg, book, now, key_of, &mut left) {
            return true;
        }
        if settle {
            settle_groups(book, now, out);
        }
        out.freed += drain(reg, book, now, max_pages, left);
        !book.sweep.work.is_empty() || left == 0
    }

    /// The whole sweep in one go.
    #[cfg(test)]
    pub(super) fn sweep<T>(
        &self, reg: &mut TileRegistry<T>, now: u64, lease: u64, max_pages: usize, key_of: impl Fn(u64) -> Option<PageKey>,
    ) -> Swept {
        let mut out = Swept::default();
        while self.step(reg, now, lease, max_pages, &key_of, &mut out) {}
        out
    }
}

/// Looks up what the held views need to be settled: their pages' own cooldowns, and near the end of a hold whether the view can ever be
/// whole. `false`: the step's pages are used up.
fn look<T>(
    reg: &TileRegistry<T>, book: &mut Book, now: u64, key_of: &impl Fn(u64) -> Option<PageKey>, left: &mut usize,
) -> bool {
    let (near, renewed) = (book.sweep.near, book.sweep.renewed);
    for v in book.views.iter_mut().flatten().filter(|v| v.held(now)) {
        let part = &v.keys[v.looked..v.keys.len().min(v.looked + *left)];
        v.cools = part.iter().map(|&k| reg.own_cooldown(k, now)).filter(|&u| u != u64::MAX).fold(v.cools, u64::max);
        (v.looked, *left) = (v.looked + part.len(), *left - part.len());
        if v.looked != v.keys.len() {
            return false;
        }
        let pages = ((v.hi - v.lo) / GRANULE) as usize;
        while v.until <= near && v.asked < pages {
            if *left == 0 {
                return false;
            }
            let va = v.lo + v.asked as u64 * GRANULE;
            v.asked += 1;
            *left -= 1;
            // Banned, excluded, or nothing the tiles can take behind it.
            if reg.owner(va).is_none() && (reg.is_va_excluded(va) || key_of(va).is_none_or(|k| reg.is_host(k))) {
                (v.own, v.asked) = (renewed, pages);
            }
        }
    }
    true
}

/// Works out until when each group of views is blocked, holds views on, and drops or shortens the ones held for a neighbour that is gone.
fn settle_groups(book: &mut Book, now: u64, out: &mut Swept) {
    let held = |book: &Book, s: usize| book.views[s].as_ref().is_some_and(|v| v.held(now));
    let mut met = vec![false; book.views.len()];
    let mut group: Vec<u16> = Vec::new();
    for first in 0..book.views.len() {
        if met[first] || !held(book, first) {
            continue;
        }
        met[first] = true;
        group.clear();
        group.push(first as u16);
        let (mut blocked, mut at) = (0, 0);
        while let Some(&s) = group.get(at) {
            at += 1;
            let v = book.views[usize::from(s)].as_ref().unwrap();
            blocked = blocked.max(v.own).max(v.cools);
            for &n in &v.next_to {
                let n = usize::from(n);
                if !met[n] && held(book, n) {
                    met[n] = true;
                    group.push(n as u16);
                }
            }
        }
        for &s in &group {
            let near = book.sweep.near;
            let v = book.views[usize::from(s)].as_mut().unwrap();
            v.blocked = blocked;
            if blocked <= now {
                v.dropped = true;
                out.unrooted += 1;
                book.sweep.work.push_back((v.keys.clone(), None, 0));
            } else if v.until <= near && blocked > v.until {
                (v.until, v.asked) = (blocked, 0);
                out.extended += 1;
                book.sweep.work.push_back((v.keys.clone(), Some(blocked), 0));
            } else if blocked < v.until {
                // It was held on for a neighbour that is gone: back to what still blocks it.
                v.until = blocked;
                book.sweep.work.push_back((v.keys.clone(), None, 0));
            }
        }
    }
}

/// Does `left` pages of the queued work; returns the pages freed.
fn drain<T>(reg: &mut TileRegistry<T>, book: &mut Book, now: u64, max_pages: usize, mut left: usize) -> usize {
    let mut freed = 0;
    while left != 0
        && let Some((keys, hold, done)) = book.sweep.work.front_mut()
    {
        let part = &keys[*done..keys.len().min(*done + left)];
        left -= part.len();
        *done += part.len();
        match *hold {
            Some(until) => _ = reg.quarantine_pages(part, until, now, now, max_pages),
            None => {
                for k in part {
                    let over = book.index.get(k).into_iter().flatten();
                    let need = over.filter_map(|&s| book.views[usize::from(s)].as_ref().filter(|v| v.held(now)));
                    let need = need.map(|v| v.blocked.min(v.until)).max().unwrap_or(0);
                    freed += usize::from(reg.shorten_quarantine(*k, need, now));
                }
            }
        }
        if *done == keys.len() {
            book.sweep.work.pop_front();
        }
    }
    freed
}

/// The sweep over the live books, before the tick ends the holds that are over; `true`: a page may be promoted again.
pub(in super::super) fn tick(now: u64, max_pages: usize) -> bool {
    if frames() == 0 {
        return false;
    }
    let mut out = Swept::default();
    for n in 0..MAX_STEPS {
        let (more, us) = {
            let mut reg = super::super::REG.lock_for(super::super::remap_fast::Inflight::None);
            let clock = std::time::Instant::now();
            let more = LEASES.step(&mut reg, now, frames(), max_pages, &super::super::mixedq::key_at, &mut out);
            (more, clock.elapsed().as_micros() as u64)
        };
        SWEEP_US.fetch_add(us, Relaxed);
        SWEEP_MAX_US.fetch_max(us, Relaxed);
        STEPS.fetch_add(1, Relaxed);
        if !more {
            break;
        }
        UNFINISHED.fetch_add(u64::from(n + 1 == MAX_STEPS), Relaxed);
        // The lock is not fair: let the threads that wait for it in.
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
    DROPPED.fetch_add(out.dropped as u64, Relaxed);
    UNROOTED.fetch_add(out.unrooted as u64, Relaxed);
    EXTENDED.fetch_add(out.extended as u64, Relaxed);
    RELEASED_PAGES.fetch_add(out.freed as u64, Relaxed);
    out.freed != 0
}

pub(super) fn counts() -> [(&'static str, u64); 4] {
    [
        ("sweep_us", SWEEP_US.load(Relaxed)),
        ("sweep_max_us", SWEEP_MAX_US.load(Relaxed)),
        ("sweep_steps", STEPS.load(Relaxed)),
        ("sweep_unfinished", UNFINISHED.load(Relaxed)),
    ]
}
