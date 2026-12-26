//! `VICTORY_CH_NOTE_GROUP` off against on: the notes of a dispatch alone, in one process, the sides in turn, in CPU time of the thread.
//!
//! `cargo nextest run -p victory-gpu --release --lib --run-ignored only bench_note_group --no-capture`

use std::sync::atomic::Ordering::Relaxed;

use super::note_group::Lists;
use super::notes::tell;
use crate::compute_hooks::NOTE_GROUP;

fn cpu_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is a valid place for the answer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// `contents` different dispatches of three table UAVs, one placed and one past slot 16; `small`: one of them is a counter.
fn dispatches(base: u64, contents: u64, small: bool) -> Vec<[Vec<(u64, u64)>; 3]> {
    (0..contents)
        .map(|c| {
            let r = |i: u64, len: u64| (base + (c * 8 + i) * (1 << 20), len);
            [vec![r(0, 40 << 10), r(1, 100 << 10), r(2, if small { 64 } else { 48 << 10 })], vec![r(3, 60 << 10)], vec![r(4, 36 << 10)]]
        })
        .collect()
}

/// CPU nanoseconds a dispatch of each side, median of the rounds; the tile map moves every `move_every` dispatches (0: never).
fn sides(contents: u64, small: bool, move_every: u32, at: u64) -> [f64; 2] {
    std::thread::spawn(move || {
        let work: Vec<_> = (0..2).map(|s| dispatches(0x20_0000_0000 + (at * 2 + s) * (1 << 36), contents, small)).collect();
        let list = 0x5c4c_0000 + at as usize * 0x10;
        crate::indirect_audit::note_compute_pipeline(list, "00000000000000ab", true);
        let mut ns = [Vec::new(), Vec::new()];
        for round in 0..41 {
            for side in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                NOTE_GROUP.force(Some(side == 1));
                let t = cpu_ns();
                const N: u32 = 6000;
                for n in 0..N {
                    if move_every != 0 && n % move_every == 0 {
                        crate::phys::vram_tiles::test_begin_publish();
                        crate::phys::vram_tiles::test_end_publish();
                    }
                    if n % 1500 == 0 {
                        crate::frame::test_advance();
                    }
                    let d = &work[side][n as usize % work[side].len()];
                    std::hint::black_box(tell(list, &Lists { uav: &d[0], raw_full: &[], placed: &d[1], extra: &d[2] }, true, true));
                }
                if round != 0 {
                    ns[side].push((cpu_ns() - t) as f64 / f64::from(N));
                }
            }
        }
        NOTE_GROUP.force(None);
        ns.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        })
    })
    .join()
    .unwrap()
}

#[test]
#[ignore = "timing: CPU ns per dispatch, one memo for the notes off and on"]
fn bench_note_group() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    let mut at = 0;
    for (small, what) in [(false, "large ranges"), (true, "one counter")] {
        for (contents, moves) in [(1, 0), (30, 0), (300, 0), (300, 300), (4000, 0)] {
            let [old, new] = sides(contents, small, moves, at);
            at += 1;
            println!("{what:12} {contents:5} contents, tile map moves every {moves:4}: old {old:6.0}  new {new:6.0} ns  x{:.2}", old / new);
        }
    }
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}
