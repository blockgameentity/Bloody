//! `decommit`'s tests: what reads zero afterwards, what keeps its bytes, and which pages went
//! back to the kernel (`mincore`: a page given back is not resident until touched again; a pinned
//! one zeroed in place still is).

use super::super::super::{
    MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, XMemAllocatePhysicalPages, XMemFreePhysicalPages,
    XMemMapPhysicalPages, XMemVirtualAlloc, XMemVirtualFree, write_physical,
};
use super::*;

const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE: usize = HOST_PAGE;
/// A physical page.
const PHYS: usize = 64 << 10;

/// `pages` host pages, committed and filled with `fill` (so every one is resident).
fn arena(pages: usize, fill: u8) -> *mut u8 {
    // SAFETY: a fresh reservation, released by the test.
    let base = unsafe {
        XMemVirtualAlloc(
            std::ptr::null_mut(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: the whole of it is mapped read-write.
    unsafe { std::ptr::write_bytes(base, fill, pages * PAGE) };
    base
}

fn release(base: *mut u8) {
    // SAFETY: a mapping this module made.
    assert_eq!(unsafe { XMemVirtualFree(base.cast(), 0, MEM_RELEASE) }, 1);
}

fn byte(at: *mut u8) -> u8 {
    // SAFETY: the tests read only inside their own mappings, which stay readable.
    unsafe { at.read_volatile() }
}

/// Whether the page at `at` is resident. Ask before reading it: a read of a page given back maps
/// the zero page, which counts as resident.
fn resident(at: *mut u8) -> bool {
    let mut v = 0u8;
    // SAFETY: one page-aligned page of a live mapping, one result byte.
    let r = unsafe { libc::mincore(at.cast(), PAGE, &mut v) };
    assert_eq!(r, 0);
    v & 1 != 0
}

/// A decommit takes every page its range touches (Windows rounds outward), only those, and a
/// commit there afterwards answers the page and reads zero; committing a page that was never
/// decommitted keeps its bytes; size 0 from the base takes the whole allocation.
#[test]
fn a_decommit_takes_every_page_it_touches_and_a_commit_there_reads_zero() {
    let base = arena(4, 0xAA);
    // SAFETY: all inside the 4-page arena.
    unsafe {
        assert_eq!(XMemVirtualFree(base.add(PAGE + 100).cast(), 10, MEM_DECOMMIT), 1);
        assert_eq!(byte(base.add(PAGE - 1)), 0xAA, "the page before");
        assert_eq!(byte(base.add(PAGE)), 0, "the page touched, from its start");
        assert_eq!(byte(base.add(2 * PAGE - 1)), 0, "to its end");
        assert_eq!(byte(base.add(2 * PAGE)), 0xAA, "the page after");
        let at = XMemVirtualAlloc(base.add(PAGE + 100).cast(), 10, MEM_COMMIT, 0, PAGE_READWRITE);
        assert_eq!(at.cast::<u8>(), base.add(PAGE), "the page, as Windows rounds it");
        assert_eq!(byte(base.add(PAGE + 100)), 0);
        base.add(PAGE + 100).write(0x55);
        assert_eq!(byte(base.add(PAGE + 100)), 0x55, "committed again: writable");
        let kept = XMemVirtualAlloc(base.add(2 * PAGE).cast(), PAGE, MEM_COMMIT, 0, PAGE_READWRITE);
        assert_eq!(kept.cast::<u8>(), base.add(2 * PAGE));
        assert_eq!(byte(base.add(2 * PAGE)), 0xAA, "a committed page keeps its bytes");
        assert_eq!(XMemVirtualFree(base.cast(), 0, MEM_DECOMMIT), 1);
        for k in 0..4 {
            assert_eq!(byte(base.add(k * PAGE)), 0, "page {k}");
        }
    }
    release(base);
}

/// What a decommit covers: the pages touched, clipped to the allocation; nothing for an address
/// this module did not map. A commit not wholly inside one allocation is not taken in place.
#[test]
fn spans_are_whole_pages_inside_the_allocation() {
    let base = arena(4, 0);
    let a = base as usize;
    assert_eq!(span(a + PAGE + 100, 10), Some((a + PAGE, a + 2 * PAGE)));
    assert_eq!(span(a + 3 * PAGE, 10 * PAGE), Some((a + 3 * PAGE, a + 4 * PAGE)), "clipped");
    assert_eq!(span(a + 2 * PAGE, usize::MAX), Some((a + 2 * PAGE, a + 4 * PAGE)), "no overflow");
    assert_eq!(span(a, 0), Some((a, a + 4 * PAGE)), "size 0: the rest of the allocation");
    assert_eq!(commit_in_place(a + 3 * PAGE, 2 * PAGE, PAGE_READWRITE), None, "past its end");
    release(base);
    assert_eq!(span(a + PAGE, PAGE), None, "released");
    assert_eq!(commit_in_place(a, PAGE, PAGE_READWRITE), None, "released");
}

#[test]
fn outside_is_what_no_span_covers() {
    assert_eq!(outside(0, 100, &[(10, 10), (50, 60)]), vec![(0, 10), (20, 30)]);
    assert_eq!(outside(50, 100, &[(0, 60)]), vec![(60, 40)], "a span from before the range");
    assert!(outside(10, 20, &[(0, 100)]).is_empty());
    assert_eq!(outside(0, 30, &[]), vec![(0, 30)]);
}

/// A page an import pins is zeroed where it is (still resident: the GPU keeps reading the same
/// page, and now it holds zeros); the pages beside it are given back (no longer resident).
#[test]
fn pinned_pages_are_zeroed_in_place_and_the_rest_is_given_back() {
    let base = arena(4, 0xAA);
    let a = base as usize;
    let pinned = |at: usize, len: usize| {
        assert_eq!((at, len), (a + PAGE, 3 * PAGE), "asked about the whole anonymous run");
        vec![(a + 2 * PAGE, PAGE)]
    };
    let tally = decommit_with(a + PAGE, a + 4 * PAGE, &pinned);
    assert_eq!(tally, Tally { physical: 0, zeroed: PAGE, dropped: 2 * PAGE });
    // SAFETY: inside the arena.
    unsafe {
        assert!(resident(base.add(2 * PAGE)), "zeroed in place");
        assert!(!resident(base.add(PAGE)), "given back");
        assert!(!resident(base.add(3 * PAGE)), "given back");
        for k in 1..4 {
            assert_eq!(byte(base.add(k * PAGE)), 0, "page {k}");
            assert_eq!(byte(base.add(k * PAGE + PAGE - 1)), 0, "page {k}");
        }
        assert_eq!(byte(base), 0xAA, "outside the range");
    }
    release(base);
}

/// A pinned page the title made read-only cannot be zeroed in place without a fault: it is given
/// back instead (the GPU side retires the import), and reads zero and takes writes again.
#[test]
fn pinned_pages_a_write_would_fault_on_are_given_back() {
    let base = arena(2, 0xAA);
    let a = base as usize;
    // SAFETY: the second page of the arena.
    assert_eq!(unsafe { libc::mprotect(base.add(PAGE).cast(), PAGE, libc::PROT_READ) }, 0);
    let tally = decommit_with(a + PAGE, a + 2 * PAGE, &|_, _| vec![(a + PAGE, PAGE)]);
    assert_eq!(tally, Tally { physical: 0, zeroed: 0, dropped: PAGE });
    // SAFETY: inside the arena, read-write again.
    unsafe {
        assert_eq!(byte(base.add(PAGE)), 0);
        base.add(PAGE).write(1);
        assert_eq!(byte(base), 0xAA);
    }
    release(base);
}

/// A decommit over a view of physical pages unmaps the whole 64 KiB page it touches (the books
/// forget it) and leaves the pages' bytes alone: another alias of the same page still shows them,
/// as does the next page of the view; the anonymous page beside it is not touched.
#[test]
fn a_decommit_unmaps_physical_views_and_keeps_the_pages() {
    let mut count: usize = 2;
    let mut pages = [0usize; 2];
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
    assert!(write_physical(&pages, 0, &vec![0xAAu8; 2 * PHYS]));
    let reserve = |len: usize| {
        // SAFETY: a fresh reservation (mapped read-write), released below.
        let at = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), len, MEM_RESERVE, 0, PAGE_READWRITE) };
        assert!(!at.is_null());
        at.cast::<u8>()
    };
    let (base, other) = (reserve(4 * PHYS), reserve(PHYS));
    // SAFETY: page-aligned ranges inside the reservations above.
    unsafe {
        assert_eq!(XMemMapPhysicalPages(base.add(PHYS).cast(), 2, pages.as_ptr()).cast::<u8>(), base.add(PHYS));
        assert_eq!(XMemMapPhysicalPages(other.cast(), 1, pages.as_ptr()).cast::<u8>(), other);
        base.write(0x11);
        assert_eq!(byte(base.add(PHYS)), 0xAA);
        assert_eq!(XMemVirtualFree(base.add(PHYS + 8 * PAGE).cast(), PAGE, MEM_DECOMMIT), 1);
        assert_eq!(byte(base.add(PHYS)), 0, "the whole physical page of the view, from its start");
        assert_eq!(byte(base.add(2 * PHYS - 1)), 0, "to its end");
        assert_eq!(byte(base.add(2 * PHYS)), 0xAA, "the view's next page");
        assert_eq!(byte(other), 0xAA, "the same physical page, shown elsewhere");
        assert_eq!(byte(base), 0x11, "the anonymous page before the view");
    }
    let (b, o) = (base as usize, other as usize);
    assert!(alias::slices_for(b + PHYS, PHYS).is_none(), "the books forgot the view");
    assert!(alias::slices_for(b + 2 * PHYS, PHYS).is_some());
    assert!(alias::slices_for(o, PHYS).is_some());
    assert!(write_physical(&pages, 0, &[0x22]), "the page is still allocated");
    assert_eq!(byte(other), 0x22);
    assert_eq!(byte(base.wrapping_add(PHYS)), 0, "and no longer shown at the decommitted view");
    for at in [base, other] {
        // SAFETY: mappings this module made: unmap every view, then release.
        assert_eq!(unsafe { XMemVirtualFree(at.cast(), 0, MEM_DECOMMIT) }, 1);
        release(at);
    }
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
}
