//! `portable_alias`'s tests: the page books, both ways.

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

/// A region mapped page by page (scatter) is one run in the books, so `run_at` answers it
/// from one view; a page remapped out of the middle splits it again, both sides intact.
#[test]
fn pages_mapped_one_by_one_join_into_one_run() {
    let backing = super::super::pages::test_backing();
    let mut books = Books::default();
    // Out of order, as scatter lists may be: 0..64 then the middle fills last.
    for k in (0..64).filter(|k| k % 7 != 3) {
        books.insert(0x100_0000 + k * PAGE, &slice(10 + k, &backing), 1);
    }
    for k in (0..64).filter(|k| k % 7 == 3) {
        books.insert(0x100_0000 + k * PAGE, &slice(10 + k, &backing), 1);
    }
    assert_eq!(books.views.len(), 1, "one run");
    let run = books.run_at(0x100_0000 + 40 * PAGE).expect("run");
    assert_eq!((run.va, run.offset, run.len), (0x100_0000, (10 * PAGE) as u64, (64 * PAGE) as u64));
    // A page of another backing offset next to the run does not join it.
    books.insert(0x100_0000 + 64 * PAGE, &slice(500, &backing), 1);
    assert_eq!(books.views.len(), 2);
    // Scatter remaps one page in the middle: forget, then insert a foreign page.
    books.forget(0x100_0000 + 20 * PAGE, PAGE);
    books.insert(0x100_0000 + 20 * PAGE, &slice(900, &backing), 1);
    assert_eq!(books.slice_at(0x100_0000 + 19 * PAGE).map(|s| s.index), Some(29));
    assert_eq!(books.slice_at(0x100_0000 + 20 * PAGE).map(|s| s.index), Some(900));
    assert_eq!(books.slice_at(0x100_0000 + 21 * PAGE).map(|s| s.index), Some(31));
    assert_eq!(books.run_at(0x100_0000 + 30 * PAGE).map(|r| r.len), Some((43 * PAGE) as u64));
    // Putting the right page back joins all three again.
    books.forget(0x100_0000 + 20 * PAGE, PAGE);
    books.insert(0x100_0000 + 20 * PAGE, &slice(30, &backing), 1);
    assert_eq!(books.run_at(0x100_0000).map(|r| r.len), Some((64 * PAGE) as u64));
    assert_eq!(books.views.len(), 2);
}
