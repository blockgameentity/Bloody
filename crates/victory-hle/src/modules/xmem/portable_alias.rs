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
//! is shown at an address. [`VIEWS`] is that, run by run, kept by every map
//! and unmap in `portable_pages.rs` and by [`map_alias`] itself.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use parking_lot::Mutex;

use super::pages::{PAGE, PageSlice};

/// A run of consecutive pages of one backing, shown from its key on.
struct Run {
    first: PageSlice,
    pages: usize,
}

/// Every mapped run of physical pages, by the address it starts at.
static VIEWS: Mutex<BTreeMap<usize, Run>> = Mutex::new(BTreeMap::new());

/// Notes that `pages` pages from `first` on are now shown at `start`.
pub(super) fn record(start: usize, first: &PageSlice, pages: usize) {
    let mut views = VIEWS.lock();
    forget_in(&mut views, start, pages * PAGE);
    views.insert(start, Run { first: first.clone(), pages });
}

/// Notes that nothing physical is shown at `[start, start + len)` any more.
pub(super) fn forget(start: usize, len: usize) {
    forget_in(&mut VIEWS.lock(), start, len);
}

/// Cuts `[start, start + len)` out of the runs, keeping what is either side.
fn forget_in(views: &mut BTreeMap<usize, Run>, start: usize, len: usize) {
    let end = start + len;
    let hit: Vec<usize> = views
        .range(..end)
        .rev()
        .take_while(|&(&s, run)| s + run.pages * PAGE > start || s >= start)
        .filter(|&(&s, run)| s + run.pages * PAGE > start)
        .map(|(&s, _)| s)
        .collect();
    for s in hit {
        let Some(run) = views.remove(&s) else {
            continue;
        };
        let run_end = s + run.pages * PAGE;
        if s < start {
            let pages = (start - s) / PAGE;
            views.insert(s, Run { first: run.first.clone(), pages });
        }
        if run_end > end {
            let skip = (end - s) / PAGE;
            let first = PageSlice {
                backing: Arc::clone(&run.first.backing),
                index: run.first.index + skip,
            };
            views.insert(end, Run { first, pages: run.pages - skip });
        }
    }
}

/// The page shown at `address`, if it is a physical page.
fn slice_at(views: &BTreeMap<usize, Run>, address: usize) -> Option<PageSlice> {
    let (&s, run) = views.range(..=address).next_back()?;
    let k = (address - s) / PAGE;
    (k < run.pages).then(|| PageSlice {
        backing: Arc::clone(&run.first.backing),
        index: run.first.index + k,
    })
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well, in
/// place of what `to` shows; `from` 0 unmaps (zeros, still readable: a
/// reservation here is read-write so the GPU can import it). False when an
/// address is not page-aligned or a source page is not physical memory (the
/// pages that are, are mapped all the same, as on Windows).
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    if len == 0 {
        return true;
    }
    if to % PAGE != 0 || from % PAGE != 0 || len % PAGE != 0 {
        return false;
    }
    let mut views = VIEWS.lock();
    if from == 0 {
        forget_in(&mut views, to, len);
        return zeros(to, len);
    }
    // Every source page first: the source may overlap the destination.
    let slices: Vec<Option<PageSlice>> =
        (0..len / PAGE).map(|k| slice_at(&views, from + k * PAGE)).collect();
    forget_in(&mut views, to, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let at = to + k * PAGE;
        let Some(first) = &slices[k] else {
            ok = false;
            ok &= zeros(at, PAGE);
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
        // SAFETY: a fixed shared mapping of an owned memfd over title
        // address space this module's caller names as the destination.
        let mapped = unsafe {
            libc::mmap(
                at as *mut c_void,
                run * PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                first.backing.fd,
                (first.index * PAGE) as libc::off_t,
            )
        };
        if mapped == libc::MAP_FAILED {
            ok = false;
        } else {
            views.insert(at, Run { first: first.clone(), pages: run });
        }
        k += run;
    }
    ok
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    ranges.iter().fold(true, |ok, &(to, from, len)| map_alias(to, from, len) & ok)
}

/// Fresh zero pages at `[at, at + len)`.
fn zeros(at: usize, len: usize) -> bool {
    // SAFETY: a fixed anonymous mapping over title address space.
    let mapped = unsafe {
        libc::mmap(
            at as *mut c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    mapped != libc::MAP_FAILED
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(index: usize, backing: &Arc<super::super::pages::Backing>) -> PageSlice {
        PageSlice { backing: Arc::clone(backing), index }
    }

    /// Cutting a hole in a run keeps both sides, each with the right pages.
    #[test]
    fn a_forgotten_range_splits_the_run_around_it() {
        let backing = super::super::pages::test_backing();
        let mut views = BTreeMap::new();
        views.insert(0x10_0000, Run { first: slice(4, &backing), pages: 8 });
        forget_in(&mut views, 0x10_0000 + 2 * PAGE, 3 * PAGE);
        assert_eq!(slice_at(&views, 0x10_0000 + PAGE).map(|s| s.index), Some(5));
        assert!(slice_at(&views, 0x10_0000 + 3 * PAGE).is_none(), "the hole");
        assert_eq!(slice_at(&views, 0x10_0000 + 5 * PAGE).map(|s| s.index), Some(9));
        assert_eq!(slice_at(&views, 0x10_0000 + 7 * PAGE).map(|s| s.index), Some(11));
        assert!(slice_at(&views, 0x10_0000 + 8 * PAGE).is_none(), "past the run");
    }
}
