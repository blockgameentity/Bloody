//! Page aliases on non-Windows hosts: the physical pages shown at one range
//! of title memory, shown at another as well.
//!
//! The title streams textures into pages of a pool it mapped itself
//! (DirectStorage `PAGE_DESTINATION` reads), then has the GPU map those pages
//! into its tiled heap with `CopyPageMappingsBatchX` (`victory_gpu`'s queue),
//! which is where its texture views point. That call reaches a page mapper,
//! and only Windows registered one: on Linux it answered `E_INVALIDARG`, the
//! heap kept the zeros it was reserved with, and every streamed UI image
//! (the minimap preview, the arrow icons) sampled as transparent.
//!
//! The mapper needs the one thing the page table does not have: which page
//! is shown at an address. [`Books`] is that, run by run (and the other way,
//! for a DirectStorage write into a page), kept by every map
//! and unmap in `portable_pages.rs` and by [`map_alias`] itself.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use ahash::AHashMap;

use super::pages::{PAGE, PageSlice};

/// A run of consecutive pages of one backing, shown from its key on.
struct Run {
    first: PageSlice,
    pages: usize,
}

/// How a range relates to the pages a map would show there ([`relation`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Relation {
    Same,
    Other,
    Nothing,
}

/// Which physical page is shown where, both ways.
#[derive(Default)]
struct Books {
    /// Every mapped run of physical pages, by the address it starts at.
    views: BTreeMap<usize, Run>,
    /// Every address a page is shown at, by `(backing, index)`: what a
    /// DirectStorage write into a page asks ([`shown_ranges`]).
    shown: AHashMap<(usize, usize), Vec<usize>>,
}

/// The books, behind a reader-writer lock so concurrent DirectStorage workers
/// calling [`shown_ranges`] never contend with each other.
static BOOKS: std::sync::OnceLock<parking_lot::RwLock<Books>> = std::sync::OnceLock::new();

fn books_lock() -> &'static parking_lot::RwLock<Books> {
    BOOKS.get_or_init(|| {
        victory_gpu::counters::register_provider(census);
        victory_gpu::set_title_memory_runs(run_lookup);
        victory_gpu::set_title_memory_next_run(next_run_lookup);
        victory_gpu::set_title_memory_range_alone(range_alone_lookup);
        victory_gpu::set_title_memory_views(views_lookup);
        victory_gpu::set_title_memory_backing_views(backing_views_lookup);
        // The fault hook of `VICTORY_DEVMEM`: Linux registers it here; Windows has its own
        // (`victory_windows::devtrap`, owned with `victory-devmem`).
        #[cfg(target_os = "linux")]
        victory_loader::linux::devtrap::set_ctx(victory_gpu::devmem_fault_ctx);
        #[cfg(target_os = "linux")]
        victory_gpu::set_title_image_lookup(|pc| {
            let base = victory_loader::linux::seh::image_base(pc as usize)?;
            Some((base as u64, victory_loader::linux::seh::image_name(base).unwrap_or_default()))
        });
        parking_lot::RwLock::new(Books::default())
    })
}

fn books() -> parking_lot::RwLockWriteGuard<'static, Books> {
    books_lock().write()
}

fn books_read() -> parking_lot::RwLockReadGuard<'static, Books> {
    books_lock().read()
}

/// `VICTORY_DEVMEM`: every address that shows the pages of `[va, va + len)`, as ranges.
fn views_lookup(va: u64, len: u64) -> Vec<(u64, u64)> {
    let g = books_read();
    let mut addrs: Vec<usize> = Vec::new();
    let mut at = va as usize;
    let end = (va + len) as usize;
    while at < end {
        if let Some((&s, run)) = g.views.range(..=at).next_back()
            && at < s + run.pages * PAGE {
                let page = (Arc::as_ptr(&run.first.backing) as usize, run.first.index + (at - s) / PAGE);
                if let Some(list) = g.shown.get(&page) {
                    addrs.extend_from_slice(list);
                }
            }
        at += PAGE;
    }
    drop(g);
    page_ranges(addrs)
}

/// `VICTORY_VRAM_POOL`: every address that shows a page of `backing` (its `PhysRun::backing`) in
/// bytes `[offset, offset + len)` of it, as `(address, len, backing offset)` ranges (joined only
/// where both the address and the backing offset continue).
fn backing_views_lookup(backing: u64, offset: u64, len: u64) -> Vec<(u64, u64, u64)> {
    let views = books_read().backing_views(backing, offset, len);
    view_ranges(views)
}

/// `(address, page index)` pairs, sorted and joined into `(address, len, backing offset)` ranges.
fn view_ranges(mut views: Vec<(usize, usize)>) -> Vec<(u64, u64, u64)> {
    views.sort_unstable();
    views.dedup();
    let mut out: Vec<(u64, u64, u64)> = Vec::new();
    let page = PAGE as u64;
    for (a, i) in views {
        let (a, off) = (a as u64, (i * PAGE) as u64);
        match out.last_mut() {
            Some((s, l, o)) if *s + *l == a && *o + *l == off => *l += page,
            _ => out.push((a, page, off)),
        }
    }
    out
}

/// Page addresses, sorted, deduplicated and joined into ranges.
fn page_ranges(mut addrs: Vec<usize>) -> Vec<(u64, u64)> {
    addrs.sort_unstable();
    addrs.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for a in addrs {
        match out.last_mut() {
            Some((s, l)) if *s + *l == a as u64 => *l += PAGE as u64,
            _ => out.push((a as u64, PAGE as u64)),
        }
    }
    out
}

/// The GPU side's question: which pages does this title address show?
pub(super) fn run_lookup(address: u64) -> Option<victory_gpu::PhysRun> {
    books_read().run_at(address as usize)
}

/// The GPU side asks where the next run starts after a hole, so its walk crosses the hole in one
/// ask (`victory-gpu`'s `vram_tiles_walk`): the first view starting after `address`.
fn next_run_lookup(address: u64) -> Option<u64> {
    let after = (address as usize).checked_add(1)?;
    books_read().views.range(after..).next().map(|(&start, _)| start as u64)
}

/// Zero-allocation single-lock predicate: whether every 64 KiB page covering `[va, va + len)`
/// is mapped and shown exclusively at that address (`None` = unknown or hole, `Some(false)` =
/// aliased).
fn range_alone_lookup(va: u64, len: u64) -> Option<bool> {
    books_read().range_alone(va, len)
}

fn key(slice: &PageSlice) -> (usize, usize) {
    (Arc::as_ptr(&slice.backing) as usize, slice.index)
}

impl Books {
    /// Every address a page of `backing` in bytes `[offset, offset + len)` is shown at, with the
    /// page's index in the backing.
    fn backing_views(&self, backing: u64, offset: u64, len: u64) -> Vec<(usize, usize)> {
        let mut views: Vec<(usize, usize)> = Vec::new();
        for index in offset as usize / PAGE..(offset + len).div_ceil(PAGE as u64) as usize {
            if let Some(list) = self.shown.get(&(backing as usize, index)) {
                views.extend(list.iter().map(|&a| (a, index)));
            }
        }
        views
    }

    /// Adds a run, both ways.
    fn insert(&mut self, start: usize, first: &PageSlice, pages: usize) {
        victory_gpu::counters::memory::mapped(start as u64, (pages * PAGE) as u64);
        for k in 0..pages {
            let page = (Arc::as_ptr(&first.backing) as usize, first.index + k);
            let shown = self.shown.entry(page).or_default();
            if let Some(&other) = shown.first() {
                // A page already shown elsewhere: an alias, counted by the class of both.
                victory_gpu::counters::memory::aliased(
                    (start + k * PAGE) as u64,
                    other as u64,
                    PAGE as u64,
                );
            }
            shown.push(start + k * PAGE);
        }
        // Join the neighbours this map continues (same backing, next pages), so a region
        // the title maps page by page (`XMemMapPhysicalPagesScatter`) is one run, not
        // thousands: `run_at` walked every adjacent view under the read lock and the
        // tile paths ask once per page (`w36-tiles5`: every heap-scan thread parked here).
        let (mut start, mut first, mut pages) = (start, first.clone(), pages);
        if let Some((&p, prev)) = self.views.range(..start).next_back()
            && p + prev.pages * PAGE == start
            && Arc::ptr_eq(&prev.first.backing, &first.backing)
            && prev.first.index + prev.pages == first.index
        {
            let prev = self.views.remove(&p).expect("just found");
            (start, first, pages) = (p, prev.first, prev.pages + pages);
        }
        let end = start + pages * PAGE;
        if let Some(next) = self.views.get(&end)
            && Arc::ptr_eq(&next.first.backing, &first.backing)
            && next.first.index == first.index + pages
        {
            pages += self.views.remove(&end).expect("just found").pages;
        }
        self.views.insert(start, Run { first, pages });
    }

    /// Cuts `[start, start + len)` out of the runs, keeping what is either
    /// side; only the pages cut leave [`Books::shown`]. Returns whether any
    /// physical page overlapped `[start, start + len)`.
    fn forget(&mut self, start: usize, len: usize) -> bool {
        // Whatever is mapped over the range next is readable memory (or a hole
        // said again by the caller after this).
        super::readable::backed(start, len);
        let end = start + len;
        // Fast path: when nothing overlaps `[start, end)` (the common case for
        // fresh mappings), skip allocating `hit`.
        match self.views.range(..end).next_back() {
            Some((&s, run)) if s + run.pages * PAGE > start => {}
            _ => return false,
        }
        let hit: Vec<usize> = self
            .views
            .range(..end)
            .rev()
            .take_while(|&(&s, run)| s + run.pages * PAGE > start || s >= start)
            .filter(|&(&s, run)| s + run.pages * PAGE > start)
            .map(|(&s, _)| s)
            .collect();
        for s in hit {
            let Some(run) = self.views.remove(&s) else {
                continue;
            };
            let run_end = s + run.pages * PAGE;
            for at in (s.max(start)..run_end.min(end)).step_by(PAGE) {
                let page = (
                    Arc::as_ptr(&run.first.backing) as usize,
                    run.first.index + (at - s) / PAGE,
                );
                if let Some(list) = self.shown.get_mut(&page) {
                    list.retain(|&a| a != at);
                    if list.is_empty() {
                        self.shown.remove(&page);
                    }
                }
            }
            if s < start {
                let pages = (start - s) / PAGE;
                self.views.insert(
                    s,
                    Run {
                        first: run.first.clone(),
                        pages,
                    },
                );
            }
            if run_end > end {
                let skip = (end - s) / PAGE;
                let first = PageSlice {
                    backing: Arc::clone(&run.first.backing),
                    index: run.first.index + skip,
                };
                self.views.insert(
                    end,
                    Run {
                        first,
                        pages: run.pages - skip,
                    },
                );
            }
        }
        true
    }

    /// The run of consecutive pages of one backing that shows `address`, grown over
    /// neighbouring views that continue it (two maps of adjacent pages are one run
    /// to the GPU side, which imports whole runs).
    fn run_at(&self, address: usize) -> Option<victory_gpu::PhysRun> {
        let (&s, run) = self.views.range(..=address).next_back()?;
        if address >= s + run.pages * PAGE {
            return None;
        }
        let (mut start, mut first, mut pages) = (s, run.first.clone(), run.pages);
        let same = |a: &PageSlice, b: &PageSlice| Arc::ptr_eq(&a.backing, &b.backing);
        // Forwards: the next view starts where this one ends, with the next page.
        while let Some(next) = self.views.get(&(start + pages * PAGE)) {
            if !same(&first, &next.first) || next.first.index != first.index + pages {
                break;
            }
            pages += next.pages;
        }
        // Backwards: a view that ends where this one starts, one page run before.
        while let Some((&p, prev)) = self.views.range(..start).next_back() {
            if p + prev.pages * PAGE != start
                || !same(&prev.first, &first)
                || prev.first.index + prev.pages != first.index
            {
                break;
            }
            (start, first, pages) = (p, prev.first.clone(), pages + prev.pages);
        }
        let keep: Arc<dyn std::any::Any + Send + Sync> = first.backing.clone();
        Some(victory_gpu::PhysRun {
            va: start as u64,
            offset: (first.index * PAGE) as u64,
            len: (pages * PAGE) as u64,
            backing: Arc::as_ptr(&first.backing) as u64,
            fd: first.backing.id(),
            size: first.backing.size as u64,
            keep,
        })
    }

    /// The page shown at `address`, if it is a physical page.
    fn slice_at(&self, address: usize) -> Option<PageSlice> {
        let (&s, run) = self.views.range(..=address).next_back()?;
        let k = (address - s) / PAGE;
        (k < run.pages).then(|| PageSlice {
            backing: Arc::clone(&run.first.backing),
            index: run.first.index + k,
        })
    }

    /// How `pages` pages of `first`'s backing from `first.index` relate to what `[start, ...)` shows
    /// now: the same pages, something else (any page there, or a part of the range), nothing.
    /// Runs are disjoint and a map joins the runs it continues, so a range that shows exactly these
    /// pages lies inside one run; a range the runs show in two pieces reads as `Other` (a skip missed,
    /// never a wrong one).
    fn relation(&self, start: usize, first: &PageSlice, pages: usize) -> Relation {
        let end = start + pages * PAGE;
        let Some((&s, run)) = self.views.range(..end).next_back() else { return Relation::Nothing };
        if s + run.pages * PAGE <= start {
            return Relation::Nothing;
        }
        let same = s <= start
            && end <= s + run.pages * PAGE
            && Arc::ptr_eq(&run.first.backing, &first.backing)
            && run.first.index + (start - s) / PAGE == first.index;
        if same { Relation::Same } else { Relation::Other }
    }

    /// Whether every 64 KiB page covering `[va, va + len)` is mapped in `views` and shown
    /// exclusively at its own virtual address (`shown[page] == [addr]`). Checks run by run with
    /// zero allocations and no synthetic fallback: returns `Some(true)` only when full coverage
    /// and exclusivity hold, `Some(false)` on the first aliased page (`shown.len() > 1`), and
    /// `None` on empty length, overflow, unaligned run, hole, or inconsistent `shown` entry.
    fn range_alone(&self, va: u64, len: u64) -> Option<bool> {
        if len == 0 {
            return None;
        }
        let raw_end = va.checked_add(len)?;
        let page = PAGE as u64;
        let start = usize::try_from(va & !(page - 1)).ok()?;
        let end = usize::try_from(raw_end.checked_next_multiple_of(page)?).ok()?;
        let (&first_s, _) = self.views.range(..=start).next_back()?;
        let mut at = start;
        for (&s, run) in self.views.range(first_s..end) {
            let run_end = s.checked_add(run.pages.checked_mul(PAGE)?)?;
            if run_end <= at {
                continue;
            }
            if s > at || (at - s) % PAGE != 0 {
                return None;
            }
            let stop = run_end.min(end);
            let backing = Arc::as_ptr(&run.first.backing) as usize;
            let first_k = (at - s) / PAGE;
            let last_k = (stop - s) / PAGE;
            for k in first_k..last_k {
                let expected = s.checked_add(k.checked_mul(PAGE)?)?;
                let page_key = (backing, run.first.index.checked_add(k)?);
                match self.shown.get(&page_key).map(Vec::as_slice) {
                    Some(&[only]) if only == expected => {}
                    Some(list) if list.len() > 1 => return Some(false),
                    _ => return None,
                }
            }
            at = stop;
            if at >= end {
                return Some(true);
            }
        }
        None
    }
}

/// Notes that `pages` pages from `first` on are now shown at `start`, and
/// tells the GPU side the range's pages changed.
pub(super) fn record(start: usize, first: &PageSlice, pages: usize) {
    {
        let mut books = books();
        books.forget(start, pages * PAGE);
        books.insert(start, first, pages);
    }
    victory_gpu::remap::memory_remapped(start as u64, (pages * PAGE) as u64);
}

/// Batched version of [`record`] for `XMemMapPhysicalPagesScatter`: takes the
/// books lock once across all scattered pages. `unchanged[i]` (may be shorter than `addrs`): the
/// map of entry `i` was skipped because the range showed exactly that page already
/// (`map_runs::show`): the books and the GPU side keep what they have.
pub(super) fn record_scatter(addrs: &[*mut c_void], slices: &[Option<PageSlice>], unchanged: &[bool]) {
    let same = |i: usize| unchanged.get(i).copied().unwrap_or(false);
    {
        let mut books = books();
        for (i, (&addr, slice)) in addrs.iter().zip(slices).enumerate() {
            if addr.is_null() || same(i) {
                continue;
            }
            let start = addr as usize;
            books.forget(start, PAGE);
            if let Some(s) = slice {
                books.insert(start, s, 1);
            }
        }
    }
    for (i, &addr) in addrs.iter().enumerate() {
        if !addr.is_null() && !same(i) {
            victory_gpu::remap::memory_remapped(addr as u64, PAGE as u64);
        }
    }
}

/// What the books say `[start, start + pages * PAGE)` shows relative to `first`'s pages.
pub(super) fn relation(start: usize, first: &PageSlice, pages: usize) -> Relation {
    books_read().relation(start, first, pages)
}

/// Whether the books show any physical page in `[start, start + len)`.
pub(super) fn shows_any(start: usize, len: usize) -> bool {
    let b = books_read();
    b.views.range(..start + len).next_back().is_some_and(|(&s, run)| s + run.pages * PAGE > start)
}

#[cfg(test)]
thread_local! {
    static TEST_FORGET_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, target_os = "linux"))]
pub(super) fn thread_forget_calls() -> u64 {
    TEST_FORGET_CALLS.get()
}

/// Notes that nothing physical is shown at `[start, start + len)` any more.
/// Returns whether any physical page overlapped `[start, start + len)`.
pub(super) fn forget(start: usize, len: usize) -> bool {
    #[cfg(test)]
    TEST_FORGET_CALLS.with(|c| c.set(c.get() + 1));
    let was_shown = books().forget(start, len);
    victory_gpu::remap::memory_remapped(start as u64, len as u64);
    was_shown
}

/// The physical pages shown at title range `[start, start + len)`, one per 64 KiB page; `None`
/// when any page there is not physical.
pub(super) fn slices_for(start: usize, len: usize) -> Option<Vec<PageSlice>> {
    let b = books_read();
    (start / PAGE..(start + len).div_ceil(PAGE)).map(|p| b.slice_at(p * PAGE)).collect()
}

/// Collects every virtual address where `slices` are shown under a single
/// shared read lock and coalesces contiguous 64 KiB pages into `(base, len)`
/// ranges so `dstorage` workers never contend on a global mutex.
pub(super) fn shown_ranges(slices: &[PageSlice]) -> Vec<(usize, usize)> {
    let guard = books_read();
    let mut addrs: Vec<usize> = Vec::new();
    for slice in slices {
        if let Some(list) = guard.shown.get(&key(slice)) {
            addrs.extend_from_slice(list);
        }
    }
    drop(guard);
    if addrs.is_empty() {
        return Vec::new();
    }
    addrs.sort_unstable();
    addrs.dedup();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut run_start = addrs[0];
    let mut run_len = PAGE;
    for &a in &addrs[1..] {
        if a == run_start + run_len {
            run_len += PAGE;
        } else {
            out.push((run_start, run_len));
            run_start = a;
            run_len = PAGE;
        }
    }
    out.push((run_start, run_len));
    out
}

#[path = "alias_map.rs"]
pub(super) mod alias_map;
pub use alias_map::{map_alias, map_aliases};
#[cfg(all(test, target_os = "linux"))]
pub(super) use alias_map::{alias_locked, alias_runs, alias_runs_unordered};

/// The pages shown now, for the counters dump: distinct physical pages by the
/// class of their first view, how many are shown more than once, the extra
/// views, and pages whose views are not all in one class.
fn census(out: &mut Vec<(String, u64)>) {
    use victory_gpu::counters::memory::{CLASS_NAMES, CLASSES, classify};
    // The title's `clzero` loops and SSE4a ops emulated and replaced (loader counters; Linux).
    #[cfg(target_os = "linux")]
    {
        victory_loader::linux::emulate_clzero::fields(out);
        victory_loader::linux::emulate_sse4a::fields(out);
    }
    let mut pages = [0u64; CLASSES];
    let (mut aliased, mut extra, mut mixed) = ([0u64; CLASSES], [0u64; CLASSES], [0u64; CLASSES]);
    let books = books();
    for list in books.shown.values() {
        let Some(&first) = list.first() else { continue };
        let c = classify(first as u64);
        pages[c.index()] += 1;
        if list.len() > 1 {
            aliased[c.index()] += 1;
            extra[c.index()] += list.len() as u64 - 1;
            if list.iter().any(|&a| classify(a as u64) != c) {
                mixed[c.index()] += 1;
            }
        }
    }
    drop(books);
    for (i, name) in CLASS_NAMES.iter().enumerate() {
        out.push((format!("phys.shown.{name}.bytes"), pages[i] * PAGE as u64));
        out.push((format!("phys.aliased.{name}.pages"), aliased[i]));
        out.push((format!("phys.aliased.{name}.extra_views"), extra[i]));
        out.push((format!("phys.aliased.{name}.mixed_class_pages"), mixed[i]));
    }
}

/// The parts of `[start, end)` that show physical pages, as `(address, len)`, each widened to the
/// whole 64 KiB pages of its view (a decommit takes every page it touches) and joined where they
/// continue: what a `MEM_DECOMMIT` of the range unmaps.
#[cfg(target_os = "linux")]
pub(super) fn shown_spans(start: usize, end: usize) -> Vec<(usize, usize)> {
    let books = books_read();
    let from = books.views.range(..=start).next_back().map_or(start, |(&s, _)| s);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (&s, run) in books.views.range(from..end) {
        let run_end = s + run.pages * PAGE;
        if run_end <= start {
            continue;
        }
        let lo = s + start.saturating_sub(s) / PAGE * PAGE;
        let hi = s + ((end - s).div_ceil(PAGE) * PAGE).min(run.pages * PAGE);
        match out.last_mut() {
            Some((at, len)) if *at + *len == lo => *len += hi - lo,
            _ => out.push((lo, hi - lo)),
        }
    }
    out
}

#[cfg(test)]
#[path = "portable_alias_tests.rs"]
mod tests;
