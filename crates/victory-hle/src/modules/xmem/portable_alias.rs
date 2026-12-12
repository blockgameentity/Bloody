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
use parking_lot::Mutex;

use super::pages::{PAGE, PageSlice};

/// A run of consecutive pages of one backing, shown from its key on.
struct Run {
    first: PageSlice,
    pages: usize,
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
        if let Some((&s, run)) = g.views.range(..=at).next_back() {
            if at < s + run.pages * PAGE {
                let page = (Arc::as_ptr(&run.first.backing) as usize, run.first.index + (at - s) / PAGE);
                if let Some(list) = g.shown.get(&page) {
                    addrs.extend_from_slice(list);
                }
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
        self.views.insert(
            start,
            Run {
                first: first.clone(),
                pages,
            },
        );
    }

    /// Cuts `[start, start + len)` out of the runs, keeping what is either
    /// side; only the pages cut leave [`Books::shown`].
    fn forget(&mut self, start: usize, len: usize) {
        // Whatever is mapped over the range next is readable memory (or a hole
        // said again by the caller after this).
        super::readable::backed(start, len);
        let end = start + len;
        // Fast path: when nothing overlaps `[start, end)` (the common case for
        // fresh mappings), skip allocating `hit`.
        match self.views.range(..end).next_back() {
            Some((&s, run)) if s + run.pages * PAGE > start => {}
            _ => return,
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
/// books lock once across all scattered pages.
pub(super) fn record_scatter(addrs: &[*mut c_void], slices: &[Option<PageSlice>]) {
    {
        let mut books = books();
        for (&addr, slice) in addrs.iter().zip(slices) {
            if addr.is_null() {
                continue;
            }
            let start = addr as usize;
            books.forget(start, PAGE);
            if let Some(s) = slice {
                books.insert(start, s, 1);
            }
        }
    }
    for &addr in addrs {
        if !addr.is_null() {
            victory_gpu::remap::memory_remapped(addr as u64, PAGE as u64);
        }
    }
}

/// Notes that nothing physical is shown at `[start, start + len)` any more.
pub(super) fn forget(start: usize, len: usize) {
    books().forget(start, len);
    victory_gpu::remap::memory_remapped(start as u64, len as u64);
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

/// Maps the physical pages shown at `[from, from + len)` at `to` as well, in
/// place of what `to` shows; `from` 0 unmaps (zeros, still readable: a
/// reservation here is read-write so the GPU can import it). False when an
/// address is not page-aligned or a source page is not physical memory (the
/// pages that are, are mapped all the same, as on Windows).
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let ok = alias(to as usize, from as usize, len as usize);
    // Outside the books' lock: the GPU side takes its own.
    victory_gpu::remap::memory_remapped(to, len);
    ok
}

fn alias(to: usize, from: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if to % PAGE != 0 || from % PAGE != 0 || len % PAGE != 0 {
        return false;
    }
    let mut books = books();
    if from == 0 {
        books.forget(to, len);
        return zeros(to, len);
    }
    // Every source page first: the source may overlap the destination.
    let slices: Vec<Option<PageSlice>> = (0..len / PAGE)
        .map(|k| books.slice_at(from + k * PAGE))
        .collect();
    books.forget(to, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let at = to + k * PAGE;
        let Some(first) = &slices[k] else {
            ok = false;
            zeros(at, PAGE);
            k += 1;
            continue;
        };
        let mut run = 1;
        while let Some(Some(next)) = slices.get(k + run) {
            if !Arc::ptr_eq(&next.backing, &first.backing) || next.index != first.index + run {
                break;
            }
            run += 1;
        }
        if !super::host::map_shared(at, run * PAGE, &first.backing, first.index * PAGE) {
            ok = false;
        } else {
            books.insert(at, first, run);
        }
        k += run;
    }
    ok
}
/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    ranges
        .iter()
        .fold(true, |ok, &(to, from, len)| map_alias(to, from, len) & ok)
}

/// Fresh zero pages at `[at, at + len)`.
fn zeros(at: usize, len: usize) -> bool {
    super::host::map_zero(at, len)
}

/// The pages shown now, for the counters dump: distinct physical pages by the
/// class of their first view, how many are shown more than once, the extra
/// views, and pages whose views are not all in one class.
fn census(out: &mut Vec<(String, u64)>) {
    use victory_gpu::counters::memory::{CLASS_NAMES, CLASSES, classify};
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

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(index: usize, backing: &Arc<super::super::pages::Backing>) -> PageSlice {
        PageSlice {
            backing: Arc::clone(backing),
            index,
        }
    }

    /// `VICTORY_VRAM_POOL` protects every view of a page it serves from VRAM: asked by backing
    /// offset, the books answer each alias, wherever it is shown.
    #[test]
    fn every_alias_of_a_backing_page_is_found_by_its_offset() {
        let backing = super::super::pages::test_backing();
        let id = Arc::as_ptr(&backing) as u64;
        let mut books = Books::default();
        books.insert(0x10_0000, &slice(4, &backing), 8);
        books.insert(0x80_0000, &slice(9, &backing), 1);
        let page = PAGE as u64;
        let views = view_ranges(books.backing_views(id, 9 * page, page));
        assert_eq!(views, vec![(0x10_0000 + 5 * page, page, 9 * page), (0x80_0000, page, 9 * page)]);
        // Pages 4..=6: one range of the first run; a page shown nowhere adds nothing.
        assert_eq!(view_ranges(books.backing_views(id, 2 * page, 5 * page)), vec![(0x10_0000, 3 * page, 4 * page)]);
        // Adjacent addresses whose backing offsets do not continue stay two ranges.
        books.insert(0x80_0000 + PAGE, &slice(2, &backing), 1);
        let split = view_ranges(books.backing_views(id, 0, 16 * page));
        assert!(split.contains(&(0x80_0000, page, 9 * page)) && split.contains(&(0x80_0000 + page, page, 2 * page)), "{split:x?}");
        books.forget(0x80_0000, PAGE);
        assert_eq!(view_ranges(books.backing_views(id, 9 * page, page)), vec![(0x10_0000 + 5 * page, page, 9 * page)]);
    }

    /// Cutting a hole in a run keeps both sides, each with the right pages,
    /// and a page is found where it is shown and nowhere it was cut from.
    #[test]
    fn a_forgotten_range_splits_the_run_around_it() {
        let backing = super::super::pages::test_backing();
        let mut books = Books::default();
        books.insert(0x10_0000, &slice(4, &backing), 8);
        books.insert(0x80_0000, &slice(9, &backing), 1);
        books.forget(0x10_0000 + 2 * PAGE, 3 * PAGE);
        assert_eq!(books.slice_at(0x10_0000 + PAGE).map(|s| s.index), Some(5));
        assert!(books.slice_at(0x10_0000 + 3 * PAGE).is_none(), "the hole");
        assert_eq!(
            books.slice_at(0x10_0000 + 5 * PAGE).map(|s| s.index),
            Some(9)
        );
        assert_eq!(
            books.slice_at(0x10_0000 + 7 * PAGE).map(|s| s.index),
            Some(11)
        );
        assert!(
            books.slice_at(0x10_0000 + 8 * PAGE).is_none(),
            "past the run"
        );
        let at = |i| {
            books
                .shown
                .get(&key(&slice(i, &backing)))
                .cloned()
                .unwrap_or_default()
        };
        assert_eq!(at(9), vec![0x10_0000 + 5 * PAGE, 0x80_0000], "shown twice");
        assert!(at(7).is_empty(), "page 7 was in the hole");
    }

    /// A page shown at a second address is counted as a second view, by the
    /// classes of the two addresses.
    #[test]
    fn a_second_view_of_a_page_is_counted_by_class() {
        use victory_gpu::counters::memory::{released, reserved};
        let backing = super::super::pages::test_backing();
        let (wc, cached) = (0x7500_0000_0000u64, 0x7500_1000_0000u64);
        reserved(wc, 0x10_0000, 0x400, 0);
        reserved(cached, 0x10_0000, 0x4, 0);
        let mut books = Books::default();
        books.insert(wc as usize, &slice(2, &backing), 2);
        books.insert(cached as usize, &slice(2, &backing), 1);
        let fields = victory_gpu::counters::fields();
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert_eq!(get("alias.cached_over_wc.maps"), Some(1));
        assert_eq!(get("alias.cached_over_wc.bytes"), Some(PAGE as u64));
        assert_eq!(
            get("alias.wc_over_wc.maps"),
            None,
            "first views are not second ones"
        );
        assert!(get("mem.mapped.wc.bytes").unwrap() >= 2 * PAGE as u64);
        released(wc);
        released(cached);
    }

    /// The run the GPU side imports: views that continue each other (the next
    /// page of the same backing at the next address) are one run, in both
    /// directions; a gap, another backing or a page out of order ends it.
    #[test]
    fn a_run_grows_over_views_that_continue_it() {
        let backing = super::super::pages::test_backing();
        let other = super::super::pages::test_backing();
        let mut books = Books::default();
        let base = 0x40_0000;
        books.insert(base, &slice(2, &backing), 3);
        books.insert(base + 3 * PAGE, &slice(5, &backing), 2); // continues
        books.insert(base - 2 * PAGE, &slice(0, &backing), 2); // continues backwards
        books.insert(base + 5 * PAGE, &slice(9, &backing), 1); // a page out of order
        books.insert(base + 6 * PAGE, &slice(0, &other), 1); // another backing
        books.insert(base + 8 * PAGE, &slice(10, &backing), 1); // after a gap
        let run = books.run_at(base + 4 * PAGE).expect("shown");
        assert_eq!(
            (run.va as usize, run.offset as usize, run.len as usize),
            (base - 2 * PAGE, 0, 7 * PAGE)
        );
        assert_eq!(run.size as usize, 16 * PAGE);
        assert_eq!(run.backing, Arc::as_ptr(&backing) as u64);
        // Any address of the run gives the same run.
        let again = books.run_at(base - 2 * PAGE).unwrap();
        assert_eq!(
            (again.va, again.offset, again.len),
            (run.va, run.offset, run.len)
        );
        let lone = books.run_at(base + 5 * PAGE + 7).unwrap();
        assert_eq!(
            (lone.va as usize, lone.offset as usize, lone.len as usize),
            (base + 5 * PAGE, 9 * PAGE, PAGE)
        );
        assert_ne!(books.run_at(base + 6 * PAGE).unwrap().backing, run.backing);
        assert!(books.run_at(base + 7 * PAGE).is_none(), "the gap");
        assert!(books.run_at(base - 3 * PAGE).is_none(), "before everything");
    }
}
