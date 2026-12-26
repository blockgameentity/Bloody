//! The memo answers what the four tables answer, whatever changes between two questions.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use super::*;
use crate::compute_hooks::END_MEMO;
use crate::phys::{vram_shadow, vram_tiles};

const LO: u64 = 0x21_0000_0000;
/// Three arenas, the last two adjacent.
const ARENAS: [(u64, u64); 3] = [(LO, LO + (32 << 20)), (LO + (48 << 20), LO + (64 << 20)), (LO + (64 << 20), LO + (96 << 20))];

static HOLES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static HOLES_GEN: AtomicU64 = AtomicU64::new(1);
/// The arenas' generation, and how far the last one reaches now.
static MAPS_GEN: AtomicU64 = AtomicU64::new(1);
static LAST_END: AtomicU64 = AtomicU64::new(ARENAS[2].1);

/// The tables of this process are the test's own (nextest: one process a test).
fn set_up() {
    crate::resource::range_blood::set_test_enabled(Some(true));
    crate::maps::set_title_memory_readable(|_| crate::maps::Probe::Unreadable);
    crate::maps::set_title_memory_readable_snapshots(
        || MAPS_GEN.load(Relaxed),
        || (MAPS_GEN.load(Relaxed), vec![ARENAS[0], (ARENAS[1].0, LAST_END.load(Relaxed))]),
        || HOLES_GEN.load(Relaxed),
        || (HOLES_GEN.load(Relaxed), HOLES.lock().clone()),
    );
    vram_tiles::test_set_enabled(true);
}

fn next(r: &mut u64, n: u64) -> u64 {
    *r ^= *r << 13;
    *r ^= *r >> 7;
    *r ^= *r << 17;
    *r % n
}

#[test]
fn the_memo_answers_what_the_tables_answer_through_every_change() {
    let _serial = crate::test_serial::lock();
    set_up();
    END_MEMO.force(Some(true));
    let mut r = 0x1234_5678_9abc_def1u64;
    let (mut hits, mut short, mut none, mut shadows) = (0, 0, 0, 0);
    let mut recent = [LO; 8];
    for step in 0..60_000usize {
        match next(&mut r, 200) {
            0 => {
                let mut h: Vec<(u64, u64)> = (0..next(&mut r, 4)).map(|_| LO + next(&mut r, 96 << 4) * 0x1_0000).map(|a| (a, a + 0x1_0000)).collect();
                h.sort_unstable();
                h.dedup();
                *HOLES.lock() = h;
                HOLES_GEN.fetch_add(1, Relaxed);
            }
            1 => {
                let mut p: Vec<u64> = (0..next(&mut r, 6)).map(|_| LO + next(&mut r, (96 << 20) / GRANULE) * GRANULE).collect();
                p.sort_unstable();
                p.dedup();
                vram_tiles::test_protect(&p);
            }
            3 => {
                LAST_END.store(ARENAS[2].1 - next(&mut r, 3) * (8 << 20), Relaxed);
                MAPS_GEN.fetch_add(1, Relaxed);
            }
            2 if shadows < 6 => {
                // Each in a megabyte of its own: shadows never overlap.
                vram_shadow::publish_for_test(LO + (shadows * 13 + 5) * (1 << 20) + 0x1230, 300 << 10);
                shadows += 1;
            }
            _ => {}
        }
        let a = if next(&mut r, 3) == 0 { LO + next(&mut r, (100 << 20) / 32) * 32 } else { recent[next(&mut r, 8) as usize] + next(&mut r, 64) * 32 };
        recent[step % 8] = a;
        if State::now().is_some_and(|s| MEMO.get().get(s, a).is_some()) {
            hits += 1;
        }
        let want = crate::resource::readable_end(a);
        assert_eq!(end(a), want, "step {step}, address {a:#x}");
        // And once more, answered from what was just learned.
        assert_eq!(end(a), want, "step {step}, address {a:#x}, again");
        match want {
            None => none += 1,
            Some(e) if ARENAS.iter().all(|r| r.1 != e) => short += 1,
            _ => {}
        }
    }
    END_MEMO.force(None);
    assert!(hits > 10_000 && short > 1_000 && none > 100 && shadows == 6, "{hits} {short} {none} {shadows}");
}

#[test]
#[ignore = "timing: CPU ns for the five tables of a dispatch, the memo off and on"]
fn bench_end_memo() {
    let _serial = crate::test_serial::lock();
    set_up();
    // As live: thousands of protected tiles, most of them beside the tables.
    let tiles: Vec<u64> = (0..12_000).map(|i| LO + (1 << 32) + i * 2 * GRANULE).chain([LO + (31 << 20)]).collect();
    vram_tiles::test_protect(&tiles);
    let mut ns = [Vec::new(), Vec::new()];
    for round in 0..61 {
        for side in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            END_MEMO.force(Some(side == 1));
            let t = std::time::Instant::now();
            for n in 0..4000u64 {
                for i in 0..5 {
                    let at = if i == 4 { ARENAS[1].0 } else { LO };
                    std::hint::black_box(end(std::hint::black_box(at + (n * 5 + i) * 512)));
                }
            }
            if round != 0 {
                ns[side].push(t.elapsed().as_nanos() as f64 / 4000.0);
            }
        }
    }
    END_MEMO.force(None);
    for v in &mut ns {
        v.sort_by(f64::total_cmp);
    }
    println!("five tables: old best {:.0} median {:.0}, new best {:.0} median {:.0} ns", ns[0][0], ns[0][30], ns[1][0], ns[1][30]);
}
