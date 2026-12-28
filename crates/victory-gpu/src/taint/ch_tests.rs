//! The cuts of the compute hook chain (`compute_hooks`: `VICTORY_CH_*`) leave the state the old chain leaves.

use std::sync::atomic::Ordering::Relaxed;

use super::book::{Book, Bound};
use super::chain_bench::{ALL, set};
use super::drop_fast_tests::{Rng, counters, drops, probe};
use super::hook_bench::{BOUND, fill};
use super::*;
use crate::compute_hooks::Switch;

/// Tables of 16, 20 (slots past 16), 12 and 6 slots.
const SHAPE2: &[usize] = &[16, 20, 12, 6];

#[derive(Debug, PartialEq)]
struct Out {
    /// `dispatch_writes` of every hook, in order: what the hint of that dispatch is given.
    writes: Vec<Option<Vec<(u64, u64)>>>,
    /// The book and its summary after each frame.
    frames: Vec<Vec<String>>,
    counters: [u64; 3],
    drops: Vec<(String, u64)>,
    /// The tile book: marked pages, and its mark / skip / demote counters.
    tiles: (Vec<u64>, [u64; 3]),
}

/// One scripted run with exactly the switches `on` on, in a thread of its own (the memos are per thread).
fn script(on: Vec<&'static Switch>, buffers: Vec<usize>) -> Out {
    std::thread::spawn(move || {
        set(&on);
        BOUND.store(0, Relaxed);
        crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
        crate::phys::vram_tiles::written::test_state(true);
        for _ in 0..10 {
            crate::frame::test_advance();
        }
        let extra = &buffers[8..];
        let spans: Vec<(u64, u64)> = buffers.iter().filter_map(|&b| buffer_of(b)).collect();
        let lists: Vec<usize> = (0..6).map(|i| 0x7b_0000 + i * 0x10).collect();
        for (i, &list) in lists.iter().enumerate() {
            fill(list, SHAPE2, i as u64, &buffers[i % 3..8]);
            // A UAV past slot 16 of the 20-slot table that no other slot names: only the walk past 16 finds it.
            if let Some(&(_, table)) = crate::list::roots::parameters_in(list as crate::object::This, true).get(1) {
                crate::descriptor::test_record(table + 16 * 32, crate::descriptor::View::Unordered(extra[i], 0, None));
            }
            let (hash, bound) = match i {
                0 | 1 => ("2506e7c55e535e91", Bound::Policy("binary shaders off")),
                2 => ("8961485a51d21f55", Bound::Pending),
                3 => ("cc155dd9f54e09fe", Bound::Policy("ray tracing off")),
                _ => ("3ae8718a13806677", Bound::Ready),
            };
            book_lock().set_pipeline(list, hash, bound);
        }
        // The title tells the slot counts of the tables of the even lists, every frame (the others: no count).
        let told = |lists: &[usize]| {
            for &list in lists.iter().step_by(2) {
                for (i, (_, table)) in crate::list::roots::parameters_in(list as crate::object::This, true).into_iter().enumerate() {
                    let layout = [0u16, 0, 0, 0, SHAPE2[i % SHAPE2.len()] as u16, 0, 0, 0];
                    crate::list::table_fill_note(0, layout.as_ptr() as u64, table);
                }
            }
        };
        let c0 = counters();
        let (mut writes, mut frames) = (Vec::new(), Vec::new());
        let mut rng = Rng(0x5eed_00c1);
        for _ in 0..4 {
            told(&lists);
            for _ in 0..300 {
                let list = lists[rng.below(lists.len() as u64) as usize];
                crate::compute_hooks::run(list, rng.below(2) == 0);
                writes.push(dispatch_writes(list));
            }
            frames.push(probe(crate::frame::current(), &spans));
            crate::frame::test_advance();
        }
        let c1 = counters();
        let out = Out {
            writes,
            frames,
            counters: [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]],
            drops: drops().into_iter().collect(),
            tiles: crate::phys::vram_tiles::written::test_state(false),
        };
        for &list in &lists {
            crate::list::roots::clear_list(list as crate::object::This);
        }
        out
    })
    .join()
    .unwrap()
}

#[test]
fn every_cut_leaves_the_book_the_tiles_and_the_hint_the_old_chain_leaves() {
    let _serial = crate::test_serial::lock();
    let buffers: Vec<usize> = (0..14).map(|k| crate::resource::test_buffer(if k < 8 { 0x1000 * (k + 1) } else { 0x20000 + 0x1000 * k }) as usize).collect();
    let old = script(vec![], buffers.clone());
    assert!(old.counters.iter().all(|&c| c > 0), "the script drops dispatches: {:?}", old.counters);
    assert!(old.writes.iter().flatten().any(|w| !w.is_empty()), "dispatches write buffers");
    assert!(!old.tiles.0.is_empty(), "the tile book marked pages");
    assert!(old.frames.iter().flatten().any(|l| l.contains("extra=Some(Policy)")), "policy writes are noted");
    let mut variants: Vec<Vec<&'static Switch>> = ALL.iter().map(|s| vec![*s]).collect();
    variants.push(ALL.to_vec());
    for on in variants {
        let names: Vec<&str> = on.iter().map(|s| s.name()).collect();
        let new = script(on, buffers.clone());
        assert_eq!(old.writes, new.writes, "what the hint is given, {names:?}");
        for (f, (a, b)) in old.frames.iter().zip(&new.frames).enumerate() {
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x, y, "book and summary, frame {f}, {names:?}");
            }
        }
        assert_eq!(old.counters, new.counters, "counters, {names:?}");
        assert_eq!(old.drops, new.drops, "drop counts, {names:?}");
        assert_eq!(old.tiles, new.tiles, "tile book, {names:?}");
    }
    for s in ALL {
        s.force(None);
    }
    BOUND.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

/// A note of no range changes no tile book: the pages, the counters and what a later note does are what they were.
#[test]
fn a_tile_note_of_no_range_changes_nothing() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    std::thread::spawn(|| {
        let r = [(0x7c_0000_0000u64, 0x30000u64)];
        let before = crate::phys::vram_tiles::written::test_state(true);
        assert_eq!(crate::phys::vram_tiles::written::note(&[]), 0);
        assert_eq!(crate::phys::vram_tiles::written::test_state(false), before);
        let first = crate::phys::vram_tiles::written::note(&r);
        let marked = crate::phys::vram_tiles::written::test_state(false);
        assert_eq!(crate::phys::vram_tiles::written::note(&[]), 0);
        assert_eq!(crate::phys::vram_tiles::written::test_state(false), marked);
        assert_eq!(crate::phys::vram_tiles::written::note(&r), 0, "known ranges note nothing, empty note or not");
        let _ = first;
    })
    .join()
    .unwrap();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

/// The book's maps answer the same under either hasher, and a switch flipped later does not change a map made before.
#[test]
fn the_book_answers_the_same_under_either_hasher() {
    let _serial = crate::test_serial::lock();
    let run = |fx: bool| {
        crate::compute_hooks::BOOK_FX.force(Some(fx));
        let mut b = Book::default();
        crate::compute_hooks::BOOK_FX.force(Some(!fx)); // flipped after the book was made
        let mut seen = Vec::new();
        for i in 0..200usize {
            let list = 0x9000 + (i % 37) * 0x10;
            let (hash, bound) = match i % 4 {
                0 => ("2506e7c55e535e91", Bound::Policy("binary shaders off")),
                1 => ("8961485a51d21f55", Bound::Pending),
                2 => ("cc155dd9f54e09fe", Bound::Ready),
                _ => ("3ae8718a13806677", Bound::Policy("ray tracing off")),
            };
            b.set_pipeline(list, hash, bound);
            if i % 5 == 0 {
                b.set_accumulating(list);
            }
            seen.push(format!("{:?} {} {:?}", b.drop_facts(list).map(|o| o.map(|f| (f.args_producer, f.policy))), b.clears(list), b.label_of(list)));
        }
        (seen, b.top_drops(100))
    };
    let (sip, fx) = (run(false), run(true));
    crate::compute_hooks::BOOK_FX.force(None);
    assert_eq!(sip, fx);
    assert!(!fx.1.is_empty());
}

fn fields(r: &Roots) -> (Vec<(u64, u64)>, Vec<(u64, u64)>, Vec<(u64, u64)>, Vec<(u64, u64)>, Vec<(u64, u64)>, usize, Vec<(u64, u64)>) {
    let mut tables = r.tables.clone();
    tables.sort_unstable();
    (r.uav.clone(), r.raw.clone(), r.raw_inputs.clone(), r.raw_full.clone(), r.uav_placed.clone(), r.uav_other, tables)
}

/// A walk result given back and used again holds what the next walk finds and nothing of the one before.
#[test]
fn a_recycled_walk_result_holds_only_the_next_walk() {
    let _serial = crate::test_serial::lock();
    let buffers: Vec<usize> = (0..8).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let shapes: [&[usize]; 4] = [&[16, 16, 12, 6], &[3], &[10, 4], &[16, 1, 1, 9, 2]];
    let lists: Vec<usize> = (0..shapes.len()).map(|i| 0x7d_0000 + i * 0x10).collect();
    for (i, &list) in lists.iter().enumerate() {
        fill(list, shapes[i], i as u64, &buffers);
    }
    crate::compute_hooks::ROOTS_POOL.force(Some(false));
    let want: Vec<_> = lists.iter().map(|&l| fields(&walk::roots_of(l, true))).collect();
    crate::compute_hooks::ROOTS_POOL.force(Some(true));
    let mut rng = Rng(0x7001);
    for _ in 0..200 {
        let i = rng.below(lists.len() as u64) as usize;
        let got = walk::roots_of(lists[i], true);
        assert_eq!(fields(&got), want[i], "list {i}");
        assert!(!got.uav.is_empty() || got.uav_other > 0 || !got.tables.is_empty());
        walk::pool_give(got);
    }
    crate::compute_hooks::ROOTS_POOL.force(None);
    for &list in &lists {
        crate::list::roots::clear_list(list as crate::object::This);
    }
}
