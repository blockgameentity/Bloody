//! Review tests for `alias_map` (`CopyPageMappings` without the books' lock over `mmap`): what two
//! threads mapping one destination leave, and that a protection set behind the books' back is undone.

use std::sync::Barrier;

use super::*;

const ROUNDS: usize = 20_000;
const DEST: usize = 20;

/// Each backing page holds a tag of its own, so memory says which page the kernel shows.
fn tagged() -> World {
    let w = World::new();
    for (i, page) in [(0usize, 0usize), (1, 1)] {
        new_show(&w, page, 0, i, 1);
        w.write(page, 0, 100 + i as u64);
    }
    w
}

/// The tag the books say `DEST` shows, and the tag the memory there holds.
fn books_and_memory(w: &World) -> (u64, u64) {
    let books = alias::slices_for(w.at(DEST), PAGE).map_or(0, |s| 100 + s[0].index as u64);
    (books, w.read(DEST, 0))
}

/// Rounds in which the books and the kernel disagree about `DEST` after two concurrent maps of it.
fn disagreements(map: fn(usize, usize, usize) -> bool, second_from_zero: bool) -> usize {
    let w = tagged();
    let (go, done) = (Barrier::new(3), Barrier::new(3));
    let dest = w.at(DEST);
    let froms = [w.at(0), if second_from_zero { 0 } else { w.at(1) }];
    let mut bad = 0;
    std::thread::scope(|s| {
        for from in froms {
            let (go, done) = (&go, &done);
            s.spawn(move || {
                for round in 0..ROUNDS {
                    go.wait();
                    // A short, varying offset so the two calls overlap at different points.
                    for _ in 0..(round * 37 + from / PAGE) % 400 {
                        std::hint::spin_loop();
                    }
                    map(dest, from, PAGE);
                    done.wait();
                }
            });
        }
        for _ in 0..ROUNDS {
            go.wait();
            done.wait();
            let (books, memory) = books_and_memory(&w);
            bad += usize::from(books != memory);
        }
    });
    bad
}

#[test]
fn locked_path_two_maps_of_one_destination_agree() {
    assert_eq!(disagreements(alias::alias_locked, false), 0, "two maps");
    assert_eq!(disagreements(alias::alias_locked, true), 0, "a map and an unmap");
}

#[test]
fn runs_path_two_maps_of_one_destination_agree() {
    let (maps, unmap) = (disagreements(alias::alias_runs, false), disagreements(alias::alias_runs, true));
    assert_eq!((maps, unmap), (0, 0), "rounds of {ROUNDS} where books and kernel disagree (two maps, map vs unmap)");
}

/// A tile or the device-memory trap protects a destination and the title maps the same pages again:
/// the skip must not be taken.
#[test]
fn a_repeated_map_over_a_protected_destination_maps_again() {
    for prot in [libc::PROT_NONE, libc::PROT_READ] {
        let w = tagged();
        assert!(alias::alias_runs(w.at(DEST), w.at(0), PAGE));
        // SAFETY: the test's own page.
        assert_eq!(unsafe { libc::mprotect(w.at(DEST) as *mut _, PAGE, prot) }, 0);
        assert!(alias::alias_runs(w.at(DEST), w.at(0), PAGE));
        w.write(DEST, 8, 5);
        assert_eq!((w.read(DEST, 0), w.read(0, 8)), (100, 5), "prot {prot}");
        assert_eq!(books_and_memory(&w), (100, 100));
    }
}
