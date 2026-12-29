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
static HELD_PAGE_S: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What a sweep did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Swept {
    pub dropped: usize,
    pub unrooted: usize,
    pub extended: usize,
    /// Pages a promoter may take again.
    pub freed: usize,
}

/// Action queued for a view's pages in [`drain`].
#[derive(Clone, Copy, Debug)]
pub(super) enum WorkKind {
    /// Extend quarantine on all pages (legacy behavior).
    ExtendAll(u64),
    /// `cooling_lease_v3`: extend quarantine only on pages with a live strike or own cooldown;
    /// clean collateral pages are never re-quarantined.
    ExtendFaultedOnly(u64),
    /// Shorten/release pages to what still-held views need.
    Release,
}

/// Pages queued for [`drain`]; `.2` of them are done.
type Work = (Arc<[PageKey]>, WorkKind, usize);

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
                    book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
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
        for &k in part {
            if reg.is_host(k) {
                v.hard = true;
            } else if reg.is_struck_at(k, now) {
                v.struck = v.struck.max(reg.own_cooldown(k, now));
            }
        }
        v.cools = part.iter().map(|&k| reg.own_cooldown(k, now)).filter(|&u| u != u64::MAX).fold(v.cools, u64::max);
        (v.looked, *left) = (v.looked + part.len(), *left - part.len());
        if v.looked != v.keys.len() {
            return false;
        }
        let pages = ((v.hi - v.lo) / GRANULE) as usize;
        if cooling_lease_v3::enabled() && !v.root_owned {
            // Never let a collateral view promote itself into an infinite hard root during `look`.
            v.asked = pages;
            continue;
        }
        while v.until <= near && v.asked < pages {
            if *left == 0 {
                return false;
            }
            let va = v.lo + v.asked as u64 * GRANULE;
            v.asked += 1;
            *left -= 1;
            // Banned, excluded, or nothing the tiles can take behind it.
            if reg.owner(va).is_none() && (reg.is_va_excluded(va) || key_of(va).is_none_or(|k| reg.is_host(k))) {
                if cooling_lease_v3::enabled() {
                    if let Some(capped) = cooling_lease_v3::cap_hard_renew(v.root_owned, v.admitted_at, v.own, v.ext_count, renewed) {
                        (v.own, v.asked, v.hard) = (capped, pages, true);
                    } else {
                        (v.asked, v.hard) = (pages, true);
                    }
                } else {
                    (v.own, v.asked, v.hard) = (renewed, pages, true);
                }
            }
        }
    }
    true
}

/// The pages of the held views by what still justifies the hold of their group: a page that can never be a tile, else a CPU touch
/// whose own cooldown still runs, else nothing but our planned holds (`held_page_s.{hard,cpu,plan}`, summed once a second).
fn justified(book: &Book, now: u64) -> [u64; 3] {
    let held = |s: usize| book.views[s].as_ref().filter(|v| v.held(now));
    let mut met = vec![false; book.views.len()];
    let (mut out, mut group) = ([0; 3], Vec::new());
    for first in 0..book.views.len() {
        if met[first] || held(first).is_none() {
            continue;
        }
        met[first] = true;
        group.clear();
        group.push(first);
        let (mut hard, mut struck, mut pages, mut at) = (false, 0, 0, 0);
        while let Some(v) = group.get(at).and_then(|&s| held(s)) {
            at += 1;
            (hard, struck, pages) = (hard || v.hard, struck.max(v.struck), pages + v.keys.len() as u64);
            for &n in &v.next_to {
                let n = usize::from(n);
                if !met[n] && held(n).is_some() {
                    met[n] = true;
                    group.push(n);
                }
            }
        }
        out[if hard { 0 } else if struck > now { 1 } else { 2 }] += pages;
    }
    out
}

/// Works out until when each group of views is blocked, holds views on, and drops or shortens the ones held for a neighbour that is gone.
fn settle_groups(book: &mut Book, now: u64, out: &mut Swept) {
    if cooling_lease_v3::enabled() {
        settle_v3(book, now, out);
        return;
    }
    if crate::phys::pool_promote::cooling_slim_v2::enabled() {
        settle_direct(book, now, out);
        return;
    }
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
                book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
            } else if v.until <= near && blocked > v.until {
                (v.until, v.asked) = (blocked, 0);
                out.extended += 1;
                book.sweep.work.push_back((v.keys.clone(), WorkKind::ExtendAll(blocked), 0));
            } else if blocked < v.until {
                // It was held on for a neighbour that is gone: back to what still blocks it.
                v.until = blocked;
                book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
            }
        }
    }
}

/// `VICTORY_COOLING_SLIM_V2=1` settling: each view depends only on itself and its direct (1-hop)
/// overlapping neighbours instead of the entire transitive connected component, and collateral
/// extensions are capped to `COLLATERAL_CAP_FRAMES` unless the view's own pages are still struck.
fn settle_direct(book: &mut Book, now: u64, out: &mut Swept) {
    let near = book.sweep.near;
    let coll_cap = now.saturating_add(crate::phys::pool_promote::cooling_slim_v2::COLLATERAL_CAP_FRAMES);
    let targets: Vec<u64> = (0..book.views.len())
        .map(|s| {
            let Some(v) = book.views[s].as_ref().filter(|v| v.held(now)) else {
                return 0;
            };
            let mut b = v.own.max(v.cools);
            for &n in &v.next_to {
                if let Some(nv) = book.views[usize::from(n)].as_ref().filter(|v| v.held(now)) {
                    b = b.max(nv.own).max(nv.cools);
                }
            }
            if v.own == 0 && v.cools <= now && b > coll_cap {
                b = coll_cap;
                crate::phys::pool_promote::cooling_slim_v2::note_lease_ext_capped();
            }
            b
        })
        .collect();
    crate::phys::pool_promote::cooling_slim_v2::note_direct_settle();
    for (s, &blocked) in targets.iter().enumerate() {
        let Some(v) = book.views[s].as_mut().filter(|v| v.held(now)) else {
            continue;
        };
        v.blocked = blocked;
        if blocked <= now {
            v.dropped = true;
            out.unrooted += 1;
            book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
        } else if v.until <= near && blocked > v.until {
            (v.until, v.asked) = (blocked, 0);
            out.extended += 1;
            book.sweep.work.push_back((v.keys.clone(), WorkKind::ExtendAll(blocked), 0));
        } else if blocked < v.until {
            v.until = blocked;
            book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
        }
    }
}

/// `VICTORY_COOLING_LEASE_V3=1` settling: non-sliding anchored caps, immediate exit for clean
/// collateral views once their faulted root settles, and faulted-only extensions.
fn settle_v3(book: &mut Book, now: u64, out: &mut Swept) {
    let near = book.sweep.near;
    let decisions: Vec<(cooling_lease_v3::SettleDecision, cooling_lease_v3::SettleNotes)> = (0..book.views.len())
        .map(|s| {
            let Some(v) = book.views[s].as_ref().filter(|v| v.held(now)) else {
                return (cooling_lease_v3::SettleDecision::Keep { blocked: 0 }, cooling_lease_v3::SettleNotes::default());
            };
            let mut neigh_root_block = 0u64;
            for &n in &v.next_to {
                if let Some(nv) = book.views[usize::from(n)].as_ref().filter(|v| v.held(now) && v.root_owned) {
                    neigh_root_block = neigh_root_block.max(nv.own).max(nv.cools);
                }
            }
            cooling_lease_v3::decide_settle(cooling_lease_v3::ViewInput {
                now,
                near,
                admitted_at: v.admitted_at,
                initial_until: v.initial_until,
                until: v.until,
                own: v.own,
                cools: v.cools,
                struck: v.struck,
                hard: v.hard,
                root_owned: v.root_owned,
                ext_count: v.ext_count,
                neigh_root_block,
            })
        })
        .collect();
    cooling_lease_v3::note_settle();
    for (s, (decision, notes)) in decisions.into_iter().enumerate() {
        let Some(v) = book.views[s].as_mut().filter(|v| v.held(now)) else {
            continue;
        };
        cooling_lease_v3::record_settle_notes(notes);
        match decision {
            cooling_lease_v3::SettleDecision::Keep { blocked } => {
                v.blocked = blocked;
            }
            cooling_lease_v3::SettleDecision::Shorten { new_until } => {
                v.blocked = new_until;
                v.until = new_until;
                book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
            }
            cooling_lease_v3::SettleDecision::ExtendFaulted { new_until } => {
                v.blocked = new_until;
                v.until = new_until;
                v.asked = 0;
                v.ext_count = v.ext_count.saturating_add(1);
                out.extended += 1;
                book.sweep.work.push_back((v.keys.clone(), WorkKind::ExtendFaultedOnly(new_until), 0));
            }
            cooling_lease_v3::SettleDecision::Drop { .. } => {
                v.blocked = 0;
                v.dropped = true;
                out.unrooted += 1;
                book.sweep.work.push_back((v.keys.clone(), WorkKind::Release, 0));
            }
        }
    }
}

/// Does `left` pages of the queued work; returns the pages freed.
fn drain<T>(reg: &mut TileRegistry<T>, book: &mut Book, now: u64, max_pages: usize, mut left: usize) -> usize {
    let v3 = cooling_lease_v3::enabled();
    let mut freed = 0;
    while left != 0
        && let Some((keys, kind, done)) = book.sweep.work.front_mut()
    {
        let part = &keys[*done..keys.len().min(*done + left)];
        left -= part.len();
        *done += part.len();
        match *kind {
            WorkKind::ExtendAll(until) => _ = reg.quarantine_pages(part, until, now, now, max_pages),
            WorkKind::ExtendFaultedOnly(until) => {
                for &k in part {
                    if reg.is_host(k) {
                        cooling_lease_v3::note_faulted_ext_kept();
                        continue;
                    }
                    if reg.is_struck_at(k, now) || reg.own_cooldown(k, now) > now {
                        _ = reg.quarantine_pages(&[k], until, now, now, max_pages);
                        cooling_lease_v3::note_faulted_ext_kept();
                    } else {
                        cooling_lease_v3::note_clean_ext_skipped();
                    }
                }
            }
            WorkKind::Release => {
                for k in part {
                    let own_faulted = v3 && (reg.is_host(*k) || reg.is_struck_at(*k, now) || reg.own_cooldown(*k, now) > now);
                    let over = book.index.get(k).into_iter().flatten();
                    let need = over.filter_map(|&s| {
                        let v = book.views[usize::from(s)].as_ref().filter(|v| v.held(now))?;
                        if v3 && !own_faulted && !v.root_owned {
                            return None;
                        }
                        Some(v.blocked.min(v.until))
                    });
                    let need = need.max().unwrap_or(0);
                    if reg.shorten_quarantine(*k, need, now) {
                        freed += 1;
                        if v3 && !own_faulted {
                            cooling_lease_v3::note_collateral_pages_freed(1);
                        }
                    }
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
    for (cell, n) in HELD_PAGE_S.iter().zip(justified(&LEASES.book.lock(), now)) {
        cell.fetch_add(n, Relaxed);
    }
    DROPPED.fetch_add(out.dropped as u64, Relaxed);
    UNROOTED.fetch_add(out.unrooted as u64, Relaxed);
    EXTENDED.fetch_add(out.extended as u64, Relaxed);
    RELEASED_PAGES.fetch_add(out.freed as u64, Relaxed);
    let probe_freed = if crate::phys::pool_promote::cooling_slim_v2::enabled() {
        let held_vas = LEASES.held_pages(now, 256);
        crate::phys::pool_promote::cooling_slim_v2::probe_and_release(
            now,
            &held_vas,
            super::super::mixedq::key_at,
            |cands| {
                let reg = super::super::REG.lock_for(super::super::remap_fast::Inflight::None);
                cands
                    .iter()
                    .copied()
                    .filter(|&(k, _)| crate::phys::pool_promote::cooling_slim_v2::may_probe_release(&reg, k, now))
                    .collect()
            },
            |keys| {
                let mut reg = super::super::REG.lock_for(super::super::remap_fast::Inflight::None);
                let mut n = 0u64;
                for &k in keys {
                    if crate::phys::pool_promote::cooling_slim_v2::may_probe_release(&reg, k, now)
                        && reg.shorten_quarantine(k, 0, now)
                    {
                        n += 1;
                    }
                }
                n
            },
        )
    } else {
        false
    };
    out.freed != 0 || probe_freed
}

pub(super) fn counts() -> [(&'static str, u64); 7] {
    [
        ("held_page_s.hard", HELD_PAGE_S[0].load(Relaxed)),
        ("held_page_s.cpu", HELD_PAGE_S[1].load(Relaxed)),
        ("held_page_s.plan", HELD_PAGE_S[2].load(Relaxed)),
        ("sweep_us", SWEEP_US.load(Relaxed)),
        ("sweep_max_us", SWEEP_MAX_US.load(Relaxed)),
        ("sweep_steps", STEPS.load(Relaxed)),
        ("sweep_unfinished", UNFINISHED.load(Relaxed)),
    ]
}
