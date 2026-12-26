//! What a root table costs apart from its slots: the same refilled tables with 1, 4 and 12 slots (one new constant
//! view each, the rest copies of stamped heap records, as in `table_slot_bench`), through `table_shared::ensure`.
//! The slope is the per-slot cost, the intercept the per-table one (lookup, readable end, count, generations,
//! entry store, digests).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_table_fixed --no-capture`

use super::bench::{COLD_MIB, HEAP, Rng, Slots, TEXTURES, cool};
use super::contention_bench::world;
use crate::descriptor::View;
use crate::resource::retire_imports;

const TABLES: usize = 3_000;
const FRAMES: usize = 4;

/// ns per table of the frames after the first (the slowest 1 % left out).
pub(super) fn run(heap: &Slots, page: &Slots, cb: u64, len: usize, skip: bool) -> f64 {
    super::super::table_slots::TEST_ON.with(|t| t.set(Some(skip)));
    super::super::table_shared::TEST_REFILL.with(|t| t.set(Some(false)));
    super::TEST_ON.with(|t| t.set(Some(true)));
    super::clear();
    super::super::table_store::clear();
    super::super::table_slots::clear();
    super::super::table_fill::clear();
    // SAFETY: the page is `PAGE` slots of 32 bytes the bench owns.
    unsafe { std::ptr::write_bytes(page.at(0) as *mut u8, 0, super::bench::PAGE * 32) };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let from: Vec<Vec<usize>> = (0..TABLES)
        .map(|_| (0..len).map(|_| if rng.below(10) < 8 { rng.below(2_000) as usize } else { rng.below(HEAP as u64) as usize }).collect())
        .collect();
    let mut each = Vec::new();
    let mut counter = 0u64;
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        for (t, srcs) in from.iter().enumerate() {
            cool();
            let table = page.at(t * 16);
            for (k, &s) in srcs.iter().enumerate() {
                if k == 0 {
                    counter += 1;
                    crate::descriptor::test_record(page.at(t * 16 + k), View::Constant(cb + (counter % (200 * 1024)) * 256, 256));
                } else if frame == 0 {
                    // SAFETY: two 32-byte slots of the bench's own buffers.
                    unsafe { std::ptr::copy_nonoverlapping(heap.at(s) as *const u8, page.at(t * 16 + k) as *mut u8, 32) };
                }
            }
            super::super::table_fill::note_count(table, len as u64);
            let at = std::time::Instant::now();
            std::hint::black_box(super::super::table_shared::ensure(table));
            if frame > 0 {
                each.push(at.elapsed());
            }
        }
    }
    each.sort_unstable();
    let kept = &each[..each.len() - each.len() / 100];
    kept.iter().sum::<std::time::Duration>().as_nanos() as f64 / kept.len() as f64
}

#[test]
#[ignore = "timing: ns per refilled root table by slots a table"]
fn bench_table_fixed() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(super::bench::PAGE + 16, 0x7a_0000_0000);
    for (mib, name) in [(0usize, "warm"), (4, "cold 4 MiB")] {
        COLD_MIB.with(|c| c.set(mib));
        for len in [1usize, 4, 12] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(run(&heap, &page, cb, len, false));
            }
            println!("{name}: {len:>2} slots a table: {best:>6.0} ns/table");
        }
    }
    COLD_MIB.with(|c| c.set(0));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

/// The same tables inside the title's heap, as they are in a run: what the fill told against asking where the memory ends.
/// (The question goes to `/proc/self/maps` snapshots here; a run's XMem books answer it in ~75 ns, w238.)
#[test]
#[ignore = "timing: ns per refilled root table, readable end asked against known"]
fn bench_table_readable() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(super::bench::PAGE + 16, 0x7a_0000_0000);
    let _range = super::super::heap_roots::tests::TestRangeGuard::new(page.at(0), page.at(super::bench::PAGE));
    let mut best = [f64::MAX; 2];
    for _ in 0..6 {
        for (k, on) in [false, true].into_iter().enumerate() {
            super::super::table_fill::TEST_READABLE.with(|t| t.set(Some(on)));
            best[k] = best[k].min(run(&heap, &page, cb, 6, false));
        }
    }
    super::super::table_fill::TEST_READABLE.with(|t| t.set(None));
    println!("6 slots a table: asked {:.0} ns/table, known {:.0}", best[0], best[1]);
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

/// ns per call of each piece of a table's miss path, one thread, the tables of the bench (warm).
#[test]
#[ignore = "timing: ns per call of the pieces of a table's fixed cost"]
fn bench_table_pieces() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(super::bench::PAGE + 16, 0x7a_0000_0000);
    // Leaves the tables stamped and noted.
    run(&heap, &page, cb, 12, true);
    const N: usize = 3_000;
    let tables: Vec<u64> = (0..N).map(|t| page.at(t * 16)).collect();
    let each = |name: &str, f: &mut dyn FnMut(u64)| {
        for &t in &tables {
            f(t);
        }
        let start = std::time::Instant::now();
        for _ in 0..20 {
            for &t in &tables {
                f(t);
            }
        }
        println!("{name:34} {:7.1} ns/call", start.elapsed().as_nanos() as f64 / (20 * N) as f64);
    };
    each("fill_gen_at", &mut |t| { std::hint::black_box(super::super::table_fill::fill_gen_at(t)); });
    each("count_at", &mut |t| { std::hint::black_box(super::super::table_fill::count_at(t)); });
    each("write_gen_for (12 slots)", &mut |t| { std::hint::black_box(super::super::table_cache::write_gen_for(t, 12 * 32)); });
    each("max_slots_at (readable_end)", &mut |t| { std::hint::black_box(super::super::table_cache::max_slots_at(t)); });
    each("xxh3 of 12 slots", &mut |t| {
        // SAFETY: 12 slots of the bench's page.
        std::hint::black_box(xxhash_rust::xxh3::xxh3_64(unsafe { std::slice::from_raw_parts(t as *const u8, 12 * 32) }));
    });
    each("table_slots::digests (12)", &mut |t| { std::hint::black_box(super::super::table_slots::digests(t, 12)); });
    each("digests + put + take", &mut |t| {
        let d = super::super::table_slots::digests(t, 12);
        super::super::table_slots::put(t, 7, d);
        std::hint::black_box(super::super::table_slots::take(t, 7, 12));
    });
    each("table_store get_with_fill", &mut |t| { std::hint::black_box(super::super::table_store::get_with_fill(t).map(|e| e.1)); });
    each("counters::time(TableStamp)", &mut |_| { let _t = crate::counters::time(crate::counters::Stage::TableStamp); });
    each("Instant::now x2", &mut |_| { std::hint::black_box((std::time::Instant::now(), std::time::Instant::now())); });
    each("meaning_untouched", &mut |t| { std::hint::black_box(super::super::table_cache::meaning_untouched(t, 384, super::super::table_cache::meaning_generation())); });
    each("frame::current", &mut |_| { std::hint::black_box(crate::frame::current()); });
    each("witness::Scan::begin", &mut |_| { std::hint::black_box(super::super::stamp_witness::Scan::begin().on()); });
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

/// ns per dispatch of a recording shaped like w207's: a compute bind (dead for 3 in 10, as `taint.dropped_by_policy`),
/// then 3 root tables of 12 slots (one new constant view each, the rest copies of stamped heap records).
/// `owed` on stamps a dead dispatch's tables at no set (a live bind pays what is still named).
fn dispatches(heap: &Slots, page: &Slots, cb: u64, owed: bool) -> f64 {
    use crate::list::roots::owed::{FORCE, set_compute_state};
    super::super::table_slots::TEST_ON.with(|t| t.set(Some(true)));
    super::super::table_shared::TEST_REFILL.with(|t| t.set(Some(false)));
    super::TEST_ON.with(|t| t.set(Some(true)));
    super::clear();
    super::super::table_store::clear();
    super::super::table_slots::clear();
    super::super::table_fill::clear();
    crate::list::table_shared::test_on(true);
    FORCE.store(if owed { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the page is `PAGE` slots of 32 bytes the bench owns.
    unsafe { std::ptr::write_bytes(page.at(0) as *mut u8, 0, super::bench::PAGE * 32) };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let len = 12usize;
    let from: Vec<Vec<usize>> = (0..TABLES)
        .map(|_| (0..len).map(|_| if rng.below(10) < 8 { rng.below(2_000) as usize } else { rng.below(HEAP as u64) as usize }).collect())
        .collect();
    let list = 0x0b17_beef_0000usize as crate::object::This;
    let (mut total, mut counted, mut counter) = (std::time::Duration::ZERO, 0usize, 0u64);
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        crate::list::roots::clear_list(list);
        for (t, srcs) in from.iter().enumerate() {
            for (k, &s) in srcs.iter().enumerate() {
                if k == 0 {
                    counter += 1;
                    crate::descriptor::test_record(page.at(t * 16 + k), View::Constant(cb + (counter % (200 * 1024)) * 256, 256));
                } else if frame == 0 {
                    // SAFETY: two 32-byte slots of the bench's own buffers.
                    unsafe { std::ptr::copy_nonoverlapping(heap.at(s) as *const u8, page.at(t * 16 + k) as *mut u8, 32) };
                }
            }
            super::super::table_fill::note_count(page.at(t * 16), len as u64);
        }
        for d in 0..TABLES / 3 {
            cool();
            let start = std::time::Instant::now();
            set_compute_state(list, d % 10 < 3);
            for k in 0..3 {
                crate::list::roots::set_for(list, true, k as u32, page.at((3 * d + k) * 16), true);
            }
            // The dispatch's flush: owed tables a live dispatch reads are stamped here.
            crate::list::roots::owed::pay_for(list);
            if frame > 0 {
                total += start.elapsed();
                counted += 1;
            }
        }
    }
    FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
    crate::list::table_shared::test_on(false);
    total.as_nanos() as f64 / counted as f64
}

#[test]
#[ignore = "timing: ns per dispatch of binds and root tables with and without owed tables"]
fn bench_owed_tables() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(super::bench::PAGE + 16, 0x7a_0000_0000);
    for (mib, name) in [(0usize, "warm"), (4, "cold 4 MiB")] {
        COLD_MIB.with(|c| c.set(mib));
        // The best of 10 alternating rounds a side: the machine this runs on is shared (load 30-50).
        let mut sums = [f64::MAX; 2];
        for round in 0..10 {
            for side in [round % 2, 1 - round % 2] {
                sums[side] = sums[side].min(dispatches(&heap, &page, cb, side == 1));
            }
        }
        println!("owed counts {:?}", crate::list::roots::owed::counts());
        println!("{name}: ns per dispatch (3 tables of 12, 3 in 10 dispatches dead): owed off {:.0}, on {:.0} (best of 10)", sums[0], sums[1]);
    }
    COLD_MIB.with(|c| c.set(0));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

/// The same refilled tables through the whole of `table_shared::ensure`, stamps included, with their entries in the big array and
/// in the array of filled tables (`VICTORY_TABLE_RECENT`), taking turns in one process.
#[test]
#[ignore = "timing: ns per refilled root table, VICTORY_TABLE_RECENT off against on"]
fn bench_table_ensure_recent() {
    use super::super::table_store::recent::TEST_ON;
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(super::bench::PAGE + 16, 0x7a_0000_0000);
    for (mib, name) in [(0usize, "warm"), (4, "cold 4 MiB")] {
        COLD_MIB.with(|c| c.set(mib));
        for len in [1usize, 12] {
            let mut ns: [Vec<f64>; 2] = Default::default();
            for round in 0..9 {
                for turn in 0..2 {
                    let side = (round + turn) % 2;
                    TEST_ON.with(|t| t.set(Some(side == 1)));
                    ns[side].push(run(&heap, &page, cb, len, false));
                }
            }
            let [off, on] = ns.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            println!("{name}: {len:>2} slots a table: off {off:>6.0} -> on {on:>6.0} ns/table (median of 9)");
        }
    }
    TEST_ON.with(|t| t.set(None));
    COLD_MIB.with(|c| c.set(0));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}
