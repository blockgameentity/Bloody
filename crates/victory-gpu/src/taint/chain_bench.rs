//! The whole compute hook chain (`compute_hooks::run`: audit, devmem, taint, placement, skin) on a realistic dispatch, 1 and 5
//! threads: a root table of ~10 views and a small second table, 4 UAVs between them (`hook_bench::fill` makes every 4th slot a UAV).
//!
//! `VICTORY_CH_PHASES=all cargo nextest run -p victory-gpu --release --run-ignored only bench_chain_phases --no-capture`
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_chain --no-capture`

use std::sync::atomic::Ordering::Relaxed;

use super::hook_bench::{BOUND, Mix, QUIET, run};

/// A dispatch of the live shape: 10 slots (3 UAV) and 4 slots (1 UAV).
pub(super) const REAL: &[usize] = &[10, 4];

/// Moves the frame every 2 ms while `f` runs (the title: ~75 ms; a thread makes ~270 drops a frame, so this under-hits: conservative).
pub(super) fn with_ticker<R>(f: impl FnOnce() -> R) -> R {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ticker = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(2));
                crate::frame::test_advance();
            }
        })
    };
    let out = f();
    stop.store(true, Relaxed);
    ticker.join().unwrap();
    out
}

thread_local!(static CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

/// The title tells a table's slot count at each fill, every frame: here every 32 calls of a thread (the count stays good for 4 frames).
fn renote(list: usize) {
    if CALLS.with(|c| { c.set(c.get().wrapping_add(1)); c.get() % 32 != 1 }) {
        return;
    }
    static LAYOUTS: [[u16; 8]; 2] = [[0, 0, 0, 0, REAL[0] as u16, 0, 0, 0], [0, 0, 0, 0, REAL[1] as u16, 0, 0, 0]];
    for (i, (_, table)) in crate::list::roots::parameters_in(list as crate::object::This, true).into_iter().enumerate() {
        crate::list::table_fill_note(0, LAYOUTS[i % 2].as_ptr() as u64, table);
    }
}

fn chain(list: usize) {
    renote(list);
    crate::compute_hooks::run(list, false);
}

fn chain_direct(list: usize) {
    renote(list);
    crate::compute_hooks::run(list, true);
}

#[test]
#[ignore = "timing: the compute hook chain by phase (set VICTORY_CH_PHASES=all)"]
fn bench_chain_phases() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    QUIET.store(true, Relaxed);
    with_ticker(|| {
        for (cuts, bound, what) in [(false, 1, "old policy-skipped"), (true, 1, "new policy-skipped"), (false, 0, "old ready"), (true, 0, "new ready")] {
            set(if cuts { &ALL } else { &[] });
            for threads in [1usize, 5] {
                BOUND.store(bound, Relaxed);
                let before = crate::compute_phase::snapshot();
                let ns = run("", threads, Mix::Hit, REAL, chain_direct);
                let after = crate::compute_phase::snapshot();
                println!("[{what}] {threads} thr: {ns:.0} ns/hook (wall, worst thread)");
                for ((name, s0, c0), (_, s1, c1)) in before.iter().zip(&after) {
                    if c1 > c0 {
                        println!("    {name:12} {:7.0} ns/call  ({} calls)", (s1 - s0) as f64 / (c1 - c0) as f64, c1 - c0);
                    }
                }
            }
        }
    });
    for s in ALL {
        s.force(None);
    }
    BOUND.store(0, Relaxed);
    QUIET.store(false, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

#[test]
#[ignore = "timing: ns per whole hook chain, best of interleaved rounds"]
fn bench_chain() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    QUIET.store(true, Relaxed);
    with_ticker(|| {
        for (bound, what) in [(1, "policy-skipped"), (0, "ready")] {
            BOUND.store(bound, Relaxed);
            for threads in [1usize, 5] {
                let mut ns = Vec::new();
                for _ in 0..9 {
                    ns.push(run("", threads, Mix::Hit, REAL, chain));
                }
                ns.sort_by(f64::total_cmp);
                println!("[{what}] compute hook chain {threads} thr  best {:6.0}  median {:6.0} ns/call", ns[0], ns[4]);
            }
        }
    });
    BOUND.store(0, Relaxed);
    QUIET.store(false, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

use crate::compute_hooks::{BOOK_FX, BOOK_LEAN, END_MEMO, EXTRA_COUNT_FIRST, NOTE_GROUP, PARAMS_ONCE, ROOTS_POOL, SKIP_EMPTY, Switch};

pub(super) const ALL: [&Switch; 8] = [&SKIP_EMPTY, &EXTRA_COUNT_FIRST, &ROOTS_POOL, &BOOK_FX, &BOOK_LEAN, &PARAMS_ONCE, &NOTE_GROUP, &END_MEMO];

/// Forces exactly the switches in `on`, and gives the global book new maps (a map keeps the hasher it was made with).
pub(super) fn set(on: &[&Switch]) {
    for s in ALL {
        s.force(Some(on.iter().any(|o| std::ptr::eq(*o, s))));
    }
    super::binds::global().reset();
    *super::book_lock() = super::global_book();
}

#[test]
#[ignore = "timing: ns per hook chain, every cut off / alone / all on, best of interleaved rounds"]
fn bench_chain_cuts() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    QUIET.store(true, Relaxed);
    let variants: Vec<(&str, Vec<&Switch>)> = vec![
        ("old (all off)", vec![]),
        ("skip_empty", vec![&SKIP_EMPTY]),
        ("extra_count_first", vec![&EXTRA_COUNT_FIRST]),
        ("roots_pool", vec![&ROOTS_POOL]),
        ("book_fx", vec![&BOOK_FX]),
        ("book_lean", vec![&BOOK_LEAN]),
        ("params_once", vec![&PARAMS_ONCE]),
        ("all on", ALL.to_vec()),
    ];
    const ROUNDS: usize = 9;
    with_ticker(|| {
        for (bound, what) in [(1, "policy-skipped"), (0, "ready")] {
            BOUND.store(bound, Relaxed);
            for threads in [1usize, 5] {
                for (mix, label) in [(Mix::Hit, "hit"), (Mix::Rotate, "rotate8")] {
                    let mut ns = vec![Vec::new(); variants.len()];
                    for _ in 0..ROUNDS {
                        for (i, (_, on)) in variants.iter().enumerate() {
                            set(on);
                            ns[i].push(run("", threads, mix, REAL, chain));
                        }
                    }
                    for (i, (name, _)) in variants.iter().enumerate() {
                        ns[i].sort_by(f64::total_cmp);
                        println!("[{what} {label}] {threads} thr {name:20} best {:6.0}  median {:6.0} ns/call", ns[i][0], ns[i][ROUNDS / 2]);
                    }
                }
            }
        }
    });
    for s in ALL {
        s.force(None);
    }
    BOUND.store(0, Relaxed);
    QUIET.store(false, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}
