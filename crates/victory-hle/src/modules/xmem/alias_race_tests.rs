//! Threads mapping and unmapping overlapping ranges through every writer of the title's mappings
//! (`CopyPageMappings`, `XMemMapPhysicalPages` and its scatter form): after each round the memory at
//! every page holds what the books say is shown there.

use std::sync::Barrier;

use super::super::super::pages;
use super::*;

const ROUNDS: usize = 4_000;
const THREADS: usize = 4;
/// Pages the threads write: a window of the arena, small so that their ranges overlap.
const FIRST: usize = 8;
const WINDOW: usize = 8;

fn tag(backing: usize, index: usize) -> u64 {
    (1 + backing as u64) << 32 | (1 + index as u64)
}

/// A world whose backing pages each hold their own tag, and whose first pages show some of them.
fn world() -> World {
    let w = World::new();
    for b in 0..NB {
        for i in 0..BACKING_PAGES {
            new_show(&w, 0, b, i, 1);
            w.write(0, 0, tag(b, i));
        }
    }
    for p in 0..FIRST {
        new_show(&w, p, p % NB, p, 1);
    }
    w
}

/// One write of the window, by one of the four ways.
fn op(w: &World, rng: &mut Rng) {
    let run = 1 + rng.below(4);
    let page = FIRST + rng.below(WINDOW - run + 1);
    let len = run * PAGE;
    // A source: a page that is never written, or one the others are writing.
    let from = w.at(if rng.below(2) == 0 { rng.below(FIRST - run + 1) } else { FIRST + rng.below(WINDOW - run + 1) });
    let slices = |rng: &mut Rng| -> Vec<Option<PageSlice>> {
        let (b, i) = (rng.below(NB), rng.below(BACKING_PAGES - 4));
        (0..run).map(|k| (rng.below(5) != 0).then(|| w.slice(b, i + k))).collect()
    };
    match rng.below(5) {
        0 => {
            alias::alias_runs(w.at(page), from, len);
        }
        1 => {
            alias::alias_runs(w.at(page), 0, len);
        }
        2 => {
            alias::alias_locked(w.at(page), from, len);
        }
        3 => pages::map_contiguous_runs(w.at(page), &slices(rng)),
        _ => {
            let mut addrs: Vec<*mut c_void> = (0..run).map(|k| w.at(page + k) as *mut c_void).collect();
            addrs.reverse();
            pages::map_scattered(&addrs, &slices(rng));
        }
    }
}

#[test]
fn overlapping_writers_leave_books_and_kernel_agreeing() {
    let w = world();
    let (go, done) = (Barrier::new(THREADS + 1), Barrier::new(THREADS + 1));
    let mut bad = Vec::new();
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let (w, go, done) = (&w, &go, &done);
            s.spawn(move || {
                let mut rng = Rng(0x2545_F491_4F6C_DD1D ^ (t as u64 + 1) << 40);
                for _ in 0..ROUNDS {
                    go.wait();
                    for _ in 0..3 {
                        op(w, &mut rng);
                    }
                    done.wait();
                }
            });
        }
        for round in 0..ROUNDS {
            go.wait();
            done.wait();
            for p in 0..FIRST + WINDOW {
                let books = alias::slices_for(w.at(p), PAGE).map_or(0, |s| {
                    let b = w.backings.iter().position(|x| Arc::ptr_eq(x, &s[0].backing)).unwrap();
                    tag(b, s[0].index)
                });
                // Not a panic here: the writers would wait at the barrier for ever.
                if books != w.read(p, 0) {
                    bad.push((round, p, books, w.read(p, 0)));
                }
            }
        }
    });
    assert!(bad.is_empty(), "{} disagreements (round, page, books, memory), first {:?}", bad.len(), &bad[..bad.len().min(4)]);
}
