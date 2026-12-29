//! Where the dispatch hook of the `ExecuteIndirect` path spends its time (`t.ei.compute_hooks`), pieces and whole, with and
//! without the table walk memo and the note repeat memo.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_on_dispatch_hook --no-capture`
//!
//! The tables live in one leaked arena the readable probe answers for (as the title's XMem arenas do live: no `/proc/self/maps`).

use std::sync::atomic::AtomicU64;

use super::*;
use crate::descriptor::{View, test_record};

static ARENA_LO: AtomicU64 = AtomicU64::new(0);
static ARENA_HI: AtomicU64 = AtomicU64::new(0);
static ARENA_AT: AtomicU64 = AtomicU64::new(0);
/// 0 = lists bind nothing, 1 = a compute pipeline skipped by policy, 2 = one still compiling (dispatches dropped).
pub(super) static BOUND: AtomicU64 = AtomicU64::new(0);
/// Set while a bench takes its own rounds: `run` prints nothing.
pub(super) static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn probe(a: u64) -> crate::maps::Probe {
    let hi = ARENA_HI.load(Relaxed);
    if a >= ARENA_LO.load(Relaxed) && a < hi { crate::maps::Probe::Readable(hi) } else { crate::maps::Probe::Unknown }
}

/// One 64 MiB arena for every table of every thread; registers the probe once.
fn arena_alloc(bytes: u64) -> u64 {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        #[cfg(unix)]
        let mem: &'static mut [u8] = {
            // Below 2^40 where the title's own heap is, so `table_fill`'s count words (40-bit tables) can name these tables.
            // SAFETY: an anonymous private mapping at a hint; the kernel picks another place when the hint is taken.
            let at = unsafe { libc::mmap(0x40_0000_0000usize as *mut _, 64 << 20, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
            if at == libc::MAP_FAILED {
                Box::leak(vec![0u8; 64 << 20].into_boxed_slice())
            } else {
                // SAFETY: 64 MiB just mapped, never unmapped.
                unsafe { std::slice::from_raw_parts_mut(at.cast(), 64 << 20) }
            }
        };
        #[cfg(not(unix))]
        let mem: &'static mut [u8] = Box::leak(vec![0u8; 64 << 20].into_boxed_slice());
        let lo = (mem.as_mut_ptr() as u64 + 4095) & !4095;
        ARENA_LO.store(lo, Relaxed);
        ARENA_AT.store(lo, Relaxed);
        ARENA_HI.store(lo + (60 << 20), Relaxed);
        crate::maps::set_title_memory_readable(probe);
    });
    ARENA_AT.fetch_add((bytes + 63) & !31, Relaxed)
}

/// `generation` rewrites the constant records so every value of it is a different table content.
pub(super) fn fill(list: usize, sizes: &[usize], generation: u64, buffers: &[usize]) -> Vec<u64> {
    let mut bases = Vec::new();
    for (root, &slots) in sizes.iter().enumerate() {
        let base = arena_alloc((slots as u64 + 2) * 32 + 64) + 31 & !31;
        for i in 0..slots {
            let at = base + i as u64 * 32;
            let b = buffers[(i + root) % buffers.len()];
            match i % 4 {
                0 => test_record(at, View::Unordered(b, 0, None)),
                1 | 2 => test_record(at, View::Shader(b, None)),
                _ => test_record(at, View::Constant(0x6000_0000 + (i as u64 + generation * 64) * 256, 256)),
            }
        }
        // A word that is no record ends a walk past slot 16, as the table's end does live (the arena is readable far past it).
        // SAFETY: inside the arena, two slots past `slots` were allocated.
        unsafe { ((base + slots as u64 * 32) as *mut [u32; 3]).write_unaligned([0xdead_beef, 1, 2]) };
        crate::list::roots::set_for(list as crate::object::This, true, root as u32, base, true);
        bases.push(base);
    }
    bases
}

/// Calls of `f` per thread, the variants of the tables each call sees, in what order.
#[derive(Clone, Copy)]
pub(super) enum Mix {
    /// One table content: every call repeats the last.
    Hit,
    /// Eight contents in turn.
    Rotate,
    /// 4096 contents in turn: past what a thread's memo holds.
    Fresh,
}

pub(super) fn variants(mix: Mix) -> u64 {
    match mix {
        Mix::Hit => 1,
        Mix::Rotate => 8,
        Mix::Fresh => 4096,
    }
}

pub(super) fn run(name: &str, threads: usize, mix: Mix, sizes: &'static [usize], f: fn(usize)) -> f64 {
    const N: u32 = 50_000;
    ARENA_AT.store(ARENA_LO.load(Relaxed).max(1), Relaxed); // the previous run's tables are gone
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            std::thread::spawn(move || {
                let buffers: Vec<_> = (0..8).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
                // One list per table content: a call picks the list, so no call pays for switching tables.
                let lists: Vec<usize> = (0..variants(mix) as usize).map(|g| 0x10_0000 + (i * 5000 + g) * 0x10).collect();
                for (g, &list) in lists.iter().enumerate() {
                    fill(list, sizes, g as u64 + i as u64 * 10_000, &buffers);
                    if BOUND.load(Relaxed) != 0 {
                        let how = if BOUND.load(Relaxed) == 1 { Bound::Policy("binary shaders off") } else { Bound::Pending };
                        book_lock().set_pipeline(list, "2506e7c55e535e91", how);
                    }
                }
                for n in 0..2000 {
                    f(lists[n % lists.len()]);
                }
                let t = std::time::Instant::now();
                for n in 0..N as usize {
                    f(lists[n % lists.len()]);
                }
                let d = t.elapsed();
                crate::compute_phase::flush_local();
                for &list in &lists {
                    crate::list::roots::clear_list(list as crate::object::This);
                }
                d
            })
        })
        .collect();
    let worst = handles.into_iter().map(|t| t.join().unwrap()).max().unwrap();
    let ns = worst.as_nanos() as f64 / f64::from(N);
    if !QUIET.load(Relaxed) {
        println!("{name:50} {threads} thr {ns:8.0} ns/hook");
    }
    ns
}

pub(super) const SHAPE: &[usize] = &[16, 16, 12, 6];

#[test]
#[ignore = "timing: prints ns per dispatch hook, old and new"]
fn bench_on_dispatch_hook() {
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    for threads in [1usize, 5] {
        for (mix, label) in [(Mix::Hit, "hit"), (Mix::Rotate, "rotate8"), (Mix::Fresh, "fresh4096")] {
            for (walk, repeat, what) in [(2, 2, "old (walk memo off, note repeat off)"), (1, 2, "walk memo"), (2, 1, "note repeat"), (1, 1, "new (both)")] {
                walk_memo::FORCE.store(walk, Relaxed);
                crate::phys::note_repeat::FORCE.store(repeat, Relaxed);
                run(&format!("[{label}] on_dispatch, {what}"), threads, mix, SHAPE, |l| on_dispatch(l));
            }
        }
        walk_memo::FORCE.store(0, Relaxed);
        crate::phys::note_repeat::FORCE.store(0, Relaxed);
        run("[hit] parameters_in", threads, Mix::Hit, SHAPE, |l| {
            std::hint::black_box(crate::list::roots::parameters_in(l as crate::object::This, true));
        });
        run("[hit] book block (dropped_info, any, clears)", threads, Mix::Hit, SHAPE, |l| {
            let mut b = book_lock();
            std::hint::black_box((b.dropped_info(l).is_some(), b.any(1), b.clears(l)));
        });
    }
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

#[test]
#[ignore = "timing: prints ns per piece of one table walk"]
fn bench_walk_pieces() {
    let _serial = crate::test_serial::lock();
    for threads in [1usize, 5] {
        run("readable_end x4 (probe)", threads, Mix::Hit, SHAPE, |l| {
            for (_, a) in crate::list::roots::parameters_in(l as crate::object::This, true) {
                std::hint::black_box(crate::resource::readable_end(a));
            }
        });
        run("record_at x(16*4)", threads, Mix::Hit, SHAPE, |l| {
            for (_, a) in crate::list::roots::parameters_in(l as crate::object::This, true) {
                for i in 0..16u64 {
                    std::hint::black_box(crate::descriptor::record_at(a + i * 32));
                }
            }
        });
        run("resolve_records x4", threads, Mix::Hit, SHAPE, |l| {
            let mut slim = smallvec::SmallVec::new();
            for (_, a) in crate::list::roots::parameters_in(l as crate::object::This, true) {
                let mut words: smallvec::SmallVec<[[u32; 3]; 16]> = smallvec::SmallVec::new();
                for i in 0..16u64 {
                    words.extend(crate::descriptor::record_at(a + i * 32));
                }
                crate::descriptor::batch_memo::resolve_records(&words, &mut slim, |_| [None, None]);
            }
        });
        for (walk, what) in [(2, "memo off"), (1, "memo on")] {
            walk_memo::FORCE.store(walk, Relaxed);
            run(&format!("roots_of, {what}"), threads, Mix::Hit, SHAPE, |l| {
                std::hint::black_box(walk::roots_of(l, true));
            });
        }
        walk_memo::FORCE.store(0, Relaxed);
        run("extra_compute_uavs", threads, Mix::Hit, SHAPE, |l| {
            std::hint::black_box(walk::extra_compute_uavs(l));
        });
    }
}

#[test]
#[ignore = "timing: prints ns per dispatch hook of a dispatch the policy skips (live: 1.1 M of the 1.4 M indirect dispatches)"]
fn bench_on_dispatch_policy_drop() {
    use super::drop_fast::{BATCH, FORCE, MEMO, MERGE, QUICK};
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    BOUND.store(1, Relaxed);
    // The title's frame changes every ~75 ms and a thread makes ~1,300 drops in one: a ticker moves the frame every 2 ms here.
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
    QUIET.store(true, Relaxed);
    const PARTS: [(u32, &str); 5] = [
        (0, "old"),
        (MERGE, "merge"),
        (MERGE | MEMO, "merge+memo"),
        (MERGE | MEMO | BATCH, "merge+memo+batch"),
        (MERGE | MEMO | BATCH | QUICK, "all"),
    ];
    // The machine is shared (load 30 on a 28-thread box): variants alternate over ROUNDS rounds, the table shows the fastest and the median.
    const ROUNDS: usize = 9;
    for threads in [1usize, 5] {
        for (mix, label) in [(Mix::Hit, "hit"), (Mix::Rotate, "rotate8")] {
            let mut ns = vec![Vec::new(); PARTS.len()];
            for _ in 0..ROUNDS {
                for (i, (parts, _)) in PARTS.iter().enumerate() {
                    FORCE.store(0x100 | u64::from(*parts), Relaxed);
                    ns[i].push(run("", threads, mix, SHAPE, |l| on_dispatch(l)));
                }
            }
            for (i, (_, what)) in PARTS.iter().enumerate() {
                ns[i].sort_by(f64::total_cmp);
                println!("[{label}] on_dispatch, policy-skipped, {what:18} {threads} thr  best {:6.0}  median {:6.0} ns/hook", ns[i][0], ns[i][ROUNDS / 2]);
            }
        }
    }
    QUIET.store(false, Relaxed);
    FORCE.store(0, Relaxed);
    stop.store(true, Relaxed);
    ticker.join().unwrap();
    BOUND.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}
