//! `taint::note_group`: the notes behind the one memo leave the books the notes without it leave.

use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::compute_hooks::{LIST_HOOKS_V2, NOTE_GROUP};
use crate::phys::vram_tiles::{self, written};
use crate::taint::note_group::Lists;
use crate::taint::notes::tell;

/// Programs of every kind the notes tell apart: unlisted, a small-range one, a wide one, a read-back one, the scratch writer.
const PROGRAMS: [&str; 6] =
    ["0000000000000001", "151fe94a551b2bbe", "1436802b00000000", "065f7f6b00000000", "fa26490900000000", "d840c79500000000"];
/// Lengths on every side of the limits: counters, wide, medium, large, past the longest.
const LENGTHS: [u64; 10] = [16, 64, 1024, 2048, 3072, 16 << 10, 20 << 10, 300 << 10, 6 << 20, 65 << 20];
/// The ranges of an arm lie this far from those of the others.
const ARM: u64 = 1 << 36;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Everything the notes write, with the addresses of the arm made relative.
#[derive(Debug, PartialEq, Default)]
struct Books {
    cands: Vec<(u64, u64, u32, bool)>,
    marks: Vec<usize>,
    refused: Vec<usize>,
    pages: Vec<u64>,
    tiles: [u64; 3],
    unshadowed: u64,
    /// What the tile notes asked to send home since the last look.
    asked: Vec<(u64, u64)>,
}

fn books(base: u64, ranges: &[(u64, u64)], unshadowed: u64) -> Books {
    let inside = |a: u64| a >= base && a < base + ARM;
    let mut cands: Vec<_> =
        CANDS.lock().seen.iter().filter(|(k, _)| inside(k.0)).map(|(k, c)| (k.0 - base, k.1, c.hits, c.wide)).collect();
    cands.sort_unstable();
    let of = |f: &dyn Fn(u64, u64) -> bool| ranges.iter().enumerate().filter(|(_, r)| f(r.0, r.1)).map(|(i, _)| i).collect();
    let (pages, tiles) = written::test_state(false);
    let granule = victory_devmem::GRANULE;
    Books {
        cands,
        marks: of(&scratch::is_marked),
        refused: of(&wide::refused),
        pages: pages.into_iter().filter(|p| inside(p * granule)).map(|p| p - base / granule).collect(),
        tiles,
        unshadowed: written::ring::test_unshadowed() - unshadowed,
        asked: std::mem::take(&mut *written::TEST_ASKED.lock()).into_iter().map(|(s, l)| (s - base, l)).collect(),
    }
}

/// Which memo the shadow notes of a side ask.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Single,
    Group,
    /// `VICTORY_LIST_HOOKS_V2`.
    V2,
}

/// One scripted run in a thread of its own (the memos are per thread); the books after every step that may have changed them.
fn script(side: Side, arm: u64, seed: u64) -> Vec<Books> {
    std::thread::spawn(move || {
        NOTE_GROUP.force(Some(side == Side::Group));
        LIST_HOOKS_V2.force(Some(side == Side::V2));
        // The bounded books of the process start empty: a full one refuses every range, on whichever side it fills.
        written::test_state(true);
        written::ring::test_reset();
        wide::test_reset();
        scratch::test_reset();
        *CANDS.lock() = Default::default();
        written::TEST_ASKED.lock().clear();
        vram_tiles::test_protect(&[]);
        {
            let _reg = REG.lock();
            publish(Snapshot::default());
        }
        let base = 0x10_0000_0000_0000 / 0x100 + arm * ARM;
        let mut rng = Rng(seed);
        let ranges: Vec<(u64, u64)> =
            (0..36).map(|i| (base + i * (128 << 20) + rng.below(4096) * 16, LENGTHS[i as usize % LENGTHS.len()])).collect();
        // A dispatch is one of a few contents, so that they repeat; each takes some ranges into each of its four lists.
        let mut contents: Vec<[Vec<(u64, u64)>; 4]> = (0..14)
            .map(|_| std::array::from_fn(|_| (0..rng.below(4)).map(|_| ranges[rng.below(36) as usize]).collect()))
            .collect();
        // And some differ only in the list the shadows do not hear of.
        for i in 0..6 {
            let mut c = contents[i].clone();
            c[1] = vec![ranges[rng.below(36) as usize]];
            contents.push(c);
        }
        let lists: Vec<usize> = (0..4).map(|i| 0x5c4b_0000 + arm as usize * 0x1000 + i * 0x10).collect();
        let unshadowed = written::ring::test_unshadowed();
        let mut out = Vec::new();
        for step in 0..6000 {
            match rng.below(100) {
                0..3 => crate::frame::test_advance(),
                3..7 => {
                    let p = PROGRAMS[rng.below(6) as usize];
                    crate::indirect_audit::note_compute_pipeline(lists[rng.below(4) as usize], p, true);
                }
                7 => {
                    // A shadow comes, or all go.
                    let _reg = REG.lock();
                    let (s, l) = ranges[rng.below(36) as usize];
                    let now = PUBLISHED.load().as_ref().clone();
                    let made = plan::Plan::of(s, l, 4096, 1 << 30, 1).ok().and_then(|p| now.with(p, step + 1).ok());
                    publish(made.filter(|_| now.len() < 6).unwrap_or_default());
                }
                8 => {
                    // Other tiles are live: none, or those at the start of a few ranges.
                    let mut p: Vec<u64> = (0..rng.below(4)).map(|_| ranges[rng.below(36) as usize].0 & !(victory_devmem::GRANULE - 1)).collect();
                    p.sort_unstable();
                    p.dedup();
                    vram_tiles::test_protect(&p);
                }
                11 if rng.below(4) == 0 => {
                    // The worker took the candidates, and this thread's `SEEN` was full.
                    *CANDS.lock() = Default::default();
                    notes::test_clear_seen();
                }
                9 if rng.below(12) == 0 => {
                    let (s, l) = ranges[rng.below(36) as usize];
                    written::ring::note(s, l.min(4096));
                }
                10 if rng.below(12) == 0 => {
                    let (s, _) = ranges[rng.below(36) as usize];
                    wide::broke(s);
                }
                _ => {
                    let c = &contents[rng.below(20) as usize];
                    let l = Lists { uav: &c[0], raw_full: &c[1], placed: &c[2], extra: &c[3] };
                    tell(lists[rng.below(4) as usize], &l, true, true);
                }
            }
            if step % 7 == 0 {
                out.push(books(base, &ranges, unshadowed));
            }
        }
        NOTE_GROUP.force(None);
        LIST_HOOKS_V2.force(None);
        out
    })
    .join()
    .unwrap()
}

#[test]
fn one_memo_for_all_notes_leaves_the_books_the_single_memos_leave() {
    let _serial = crate::test_serial::lock();
    let cfg = range_cfg();
    if !counters::enabled() || cfg.steady || !cfg.hits_by_frame || !scratch::enabled() {
        return; // switches of the environment
    }
    written::TEST_TRACKING.store(true, Relaxed);
    life::TEST_NO_TICKS.store(true, Relaxed);
    let mut total = Books::default();
    let mut asked_again = 0;
    for seed in 1..=6u64 {
        let old = script(Side::Single, seed * 4, seed * 0x9e37_79b9);
        let again = script(Side::Single, seed * 4 + 1, seed * 0x9e37_79b9);
        assert!(old == again, "seed {seed}: the script itself does not repeat, so it cannot compare the two sides");
        for (side, arm) in [(Side::Group, 2), (Side::V2, 3)] {
            let new = script(side, seed * 4 + arm, seed * 0x9e37_79b9);
            for (i, (a, b)) in old.iter().zip(&new).enumerate() {
                assert_eq!(a, b, "seed {seed}, after step {}", i * 7);
            }
        }
        // Marking a range for the first time asks too; many more asks than ranges are of live tiles.
        let asked: usize = old.iter().map(|b| b.asked.len()).sum();
        // Of the whole run: a step that takes all candidates may come last.
        total.cands.extend(old.iter().flat_map(|b| b.cands.iter().filter(|c| c.2 > 3 || c.3)));
        let last = old.into_iter().last().unwrap();
        total.marks.extend(last.marks);
        total.refused.extend(last.refused);
        total.pages.extend(last.pages);
        total.unshadowed += last.unshadowed;
        asked_again += asked;
    }
    {
        let _reg = REG.lock();
        publish(Snapshot::default());
    }
    written::TEST_TRACKING.store(false, Relaxed);
    life::TEST_NO_TICKS.store(false, Relaxed);
    vram_tiles::test_protect(&[]);
    // The script reached every book.
    assert!(asked_again > 6 * 200, "{asked_again}");
    assert!(total.cands.iter().any(|c| c.2 > 3) && total.cands.iter().any(|c| c.3), "{:?}", total.cands);
    assert!(!total.marks.is_empty() && !total.refused.is_empty() && !total.pages.is_empty() && total.unshadowed > 0);
}
