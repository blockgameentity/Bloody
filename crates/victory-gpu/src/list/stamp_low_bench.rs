//! ns per table of 8 slots with `VICTORY_LOW_STAMP` off and on, in one binary, sides alternating: a table of low views only
//! and one of four low views and four views of resource objects; each bind a table the title filled anew. As in
//! w361 an import elsewhere moves once in 28 tables of a thread. `COLD` MiB of other memory are read before each table.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_low_stamp --no-capture`

use super::tests::switches_off;
use super::*;
use crate::descriptor::View;
use crate::list::stamp_cbv::placed_tests::{buffer_res, buffer_view};
use crate::list::{table_cache, table_shared};
use crate::resource::{hold_import, retire_imports};

const LO: u64 = 0xf470_0000;
const HI: u64 = 1 << 32;
const HIGH: u64 = 0x00c0_0000_0000;
const SLOTS: u64 = 8;
const MOVE_EVERY: usize = 28;

fn cool(cold: &[u64]) {
    let mut sum = 0u64;
    for line in cold.chunks(8) {
        sum = sum.wrapping_add(line[0]);
    }
    std::hint::black_box(sum);
}

/// The views of table `n`: new addresses in the arena, as the title's rings give them.
fn fill(table: u64, n: u64, objects: &[usize]) {
    let low = if objects.is_empty() { SLOTS } else { SLOTS / 2 };
    for i in 0..SLOTS {
        let addr = LO + (n * SLOTS + i) * 256 % (HI - LO - 0x1_0000);
        let view = match i {
            i if i >= low => View::Shader(objects[(n * 7 + i) as usize % objects.len()], None),
            i if i % 3 == 0 => View::Constant(addr, 256),
            i => View::Placed(i % 4 == 1, buffer_res(1 << 16), buffer_view(i % 4 == 1, addr, 0, 64, 16, false)),
        };
        crate::descriptor::test_record(table + i * 32, view);
    }
}

/// The mean ns of a table without the slowest 1 %.
fn run(low: bool, tables: usize, objects: &[usize], cold: &[u64], start: u64) -> f64 {
    TEST_ON.with(|t| t.set(Some(low)));
    let mem = vec![[0u64; 4]; tables * SLOTS as usize + 1];
    let at = |n: usize| ((mem.as_ptr() as u64 + 31) & !31) + n as u64 * SLOTS * 32;
    for n in 0..tables {
        fill(at(n), start + n as u64, objects);
    }
    table_shared::set_recording_for_test(false);
    let mut ns = Vec::with_capacity(tables);
    for n in 0..tables {
        if n % MOVE_EVERY == 0 {
            hold_import(HIGH + n as u64 % 64 * 0x1_0000, 0x1_0000, 75, 0xd100_0000_0000 + (start + n as u64) * 0x1_0000);
        }
        cool(cold);
        let t = std::time::Instant::now();
        std::hint::black_box(table_cache::stamp_table_with_fill(at(n), SLOTS, true, None));
        ns.push(t.elapsed().as_nanos() as f64);
    }
    ns.sort_unstable_by(f64::total_cmp);
    ns.truncate(tables - tables / 100);
    ns.iter().sum::<f64>() / ns.len() as f64
}

#[test]
#[ignore = "timing: ns per root table of 8 slots, the low pass off and on"]
fn bench_low_stamp() {
    let _serial = crate::test_serial::lock();
    retire_imports(LO, HI);
    hold_import(LO, HI - LO, 61, 0x7b40_0000);
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    let objects: Vec<usize> = (0..256).map(|_| crate::resource::test_buffer(4096) as usize).collect();
    for (name, objects) in [("8 low", &[][..]), ("4 low + 4 objects", &objects[..])] {
        for (mib, tables, reps) in [(0usize, 20_000usize, 9u64), (4, 1500, 6), (48, 150, 6)] {
            let cold = vec![1u64; mib << 17];
            let mut sides = [Vec::new(), Vec::new()];
            for r in 0..reps {
                for side in if r % 2 == 0 { [0, 1] } else { [1, 0] } {
                    sides[side].push(run(side == 1, tables, objects, &cold, (r * 2 + side as u64) * tables as u64));
                }
            }
            let [off, on] = sides.map(|mut s: Vec<f64>| {
                s.sort_unstable_by(f64::total_cmp);
                s[s.len() / 2]
            });
            println!("{name}, {mib} MiB cold: off {off:.0} ns, on {on:.0} ns a table (x{:.2}, {:+.0} ns)", off / on, on - off);
        }
    }
    parts();
    let t = std::time::Instant::now();
    for _ in 0..10_000 {
        std::hint::black_box(low_arena::pieces());
    }
    println!("reading the pieces again: {:.0} ns", t.elapsed().as_nanos() as f64 / 1e4);
    retire_imports(LO, HI);
    retire_imports(HIGH, HIGH + (8 << 20));
    switches_off();
}

/// What of the walk a vector kernel could take over: warm tables of 8 low views, bound new (decode, notes, writes), bound
/// again (decode, notes, compare) and only decoded and mapped.
fn parts() {
    TEST_ON.with(|t| t.set(Some(true)));
    const TABLES: usize = 64;
    let mem = vec![[0u64; 4]; TABLES * SLOTS as usize + 1];
    let at = |n: usize| ((mem.as_ptr() as u64 + 31) & !31) + n as u64 * SLOTS * 32;
    let pieces = low_arena::pieces();
    let mut best = [f64::MAX; 3];
    for r in 0..2000u64 {
        for n in 0..TABLES {
            fill(at(n), r * TABLES as u64 + n as u64, &[]);
        }
        for ns in &mut best[..2] {
            let t = std::time::Instant::now();
            for n in 0..TABLES {
                std::hint::black_box(low_pass(at(n), SLOTS as usize));
            }
            *ns = ns.min(t.elapsed().as_nanos() as f64 / TABLES as f64);
        }
        let t = std::time::Instant::now();
        for n in 0..TABLES {
            for i in 0..SLOTS as usize {
                let words = words_of(at(n), i);
                let lean = match words[2] >> 30 {
                    1 => crate::descriptor::constant_view(words).map(|(buf, size)| (buf, size)),
                    _ => placed_low(words, false).map(|(buf, size, ..)| (buf, size)),
                };
                std::hint::black_box(lean.and_then(|(buf, size)| pieces.device(buf, size)));
            }
        }
        best[2] = best[2].min(t.elapsed().as_nanos() as f64 / TABLES as f64);
    }
    println!("the walk over 8 low views, best: new {:.0} ns, bound again {:.0} ns, decode and map alone {:.0} ns", best[0], best[1], best[2]);
}

/// `VICTORY_LOW_KEYS_FAST` and `VICTORY_STAMP_WRITE_BATCH`, each off and on, sides alternating: tables of 8 low views
/// bound new while the table cache records their keys.
#[test]
#[ignore = "timing: ns per recorded root table of 8 low slots"]
fn bench_low_stamp_fast() {
    let _serial = crate::test_serial::lock();
    retire_imports(LO, HI);
    hold_import(LO, HI - LO, 61, 0x7b40_0000);
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    const TABLES: usize = 4000;
    let mem = vec![[0u64; 4]; TABLES * SLOTS as usize + 1];
    let at = |n: usize| ((mem.as_ptr() as u64 + 31) & !31) + n as u64 * SLOTS * 32;
    let names = ["both off", "keys fast", "write batch", "both on"];
    let mut ns = [const { Vec::new() }; 4];
    for r in 0..12u64 {
        for k in 0..4 {
            let side = if r % 2 == 0 { k } else { 3 - k };
            TEST_KEYS_FAST.with(|t| t.set(Some(side & 1 != 0)));
            crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(Some(side & 2 != 0)));
            for n in 0..TABLES {
                fill(at(n), (r * 4 + k as u64) * TABLES as u64 + n as u64, &[]);
            }
            let mut spent = std::time::Duration::ZERO;
            for n in 0..TABLES {
                table_shared::set_recording_for_test(true);
                let t = std::time::Instant::now();
                std::hint::black_box(table_cache::stamp_table_with_fill(at(n), SLOTS, true, None));
                spent += t.elapsed();
                table_shared::set_recording_for_test(false);
            }
            ns[side].push(spent.as_nanos() as f64 / TABLES as f64);
        }
    }
    for (name, v) in names.iter().zip(&mut ns) {
        v.sort_unstable_by(f64::total_cmp);
        println!("{name}: {:.0} ns a table (median of 12)", v[v.len() / 2]);
    }
    TEST_KEYS_FAST.with(|t| t.set(None));
    crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(None));
    retire_imports(LO, HI);
    switches_off();
}

/// A/B `VICTORY_STAMP_FAST` off vs on (with `VICTORY_LOW_KEYS_FAST` and `VICTORY_STAMP_WRITE_BATCH`
/// both ON, matching `main`) on 8-low tables and 12-slot interleaved mixed tables.
#[test]
#[ignore = "timing: ns per recorded root table, VICTORY_STAMP_FAST off vs on"]
fn bench_stamp_fast() {
    let _serial = crate::test_serial::lock();
    retire_imports(LO, HI);
    hold_import(LO, HI - LO, 61, 0x7b40_0000);
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    TEST_KEYS_FAST.with(|t| t.set(Some(true)));
    crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(Some(true)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    let objects: Vec<usize> = (0..16).map(|_| crate::resource::test_buffer(4096) as usize).collect();

    const TABLES: usize = 4000;
    const MIX: usize = 12;
    let fill_mix = |table: u64, n: u64| {
        for i in 0..MIX {
            let addr = LO + (n * MIX as u64 + i as u64) * 256 % (HI - LO - 0x1_0000);
            let view = if matches!(i, 0 | 5 | 10 | 11) {
                View::Shader(objects[(n as usize * 7 + i) % objects.len()], None)
            } else if i % 3 == 0 {
                View::Constant(addr, 256)
            } else {
                View::Placed(false, buffer_res(1 << 16), buffer_view(false, addr, 0, 64, 16, false))
            };
            crate::descriptor::test_record(table + i as u64 * 32, view);
        }
    };

    for (label, slots, mixed) in [("8 low (recorded)", SLOTS as usize, false), ("12 interleaved (4 obj + 8 low, recorded)", MIX, true)] {
        let mem = vec![[0u64; 4]; TABLES * slots + 1];
        let at = |n: usize| ((mem.as_ptr() as u64 + 31) & !31) + n as u64 * slots as u64 * 32;
        if mixed {
            // Warm memo entries for the object records before timing.
            for n in 0..64 {
                fill_mix(at(n), n as u64);
                table_shared::set_recording_for_test(true);
                std::hint::black_box(table_cache::stamp_table_with_fill(at(n), slots as u64, true, None));
                table_shared::set_recording_for_test(false);
            }
        }
        let mut ns = [Vec::new(), Vec::new()];
        for r in 0..15u64 {
            for k in 0..2 {
                let side = if r % 2 == 0 { k } else { 1 - k };
                TEST_STAMP_FAST.with(|t| t.set(Some(side == 1)));
                for n in 0..TABLES {
                    if mixed {
                        fill_mix(at(n), (r * 2 + k as u64) * TABLES as u64 + n as u64);
                    } else {
                        fill(at(n), (r * 2 + k as u64) * TABLES as u64 + n as u64, &[]);
                    }
                }
                let mut spent = std::time::Duration::ZERO;
                for n in 0..TABLES {
                    table_shared::set_recording_for_test(true);
                    let t = std::time::Instant::now();
                    std::hint::black_box(table_cache::stamp_table_with_fill(at(n), slots as u64, true, None));
                    spent += t.elapsed();
                    table_shared::set_recording_for_test(false);
                }
                ns[side].push(spent.as_nanos() as f64 / TABLES as f64);
            }
        }
        let [off, on] = ns.map(|mut v: Vec<f64>| {
            v.sort_unstable_by(f64::total_cmp);
            v[v.len() / 2]
        });
        println!("{label}: off {off:.0} ns, on {on:.0} ns (x{:.2}, {:+.0} ns)", off / on, on - off);
    }
    TEST_STAMP_FAST.with(|t| t.set(None));
    TEST_KEYS_FAST.with(|t| t.set(None));
    crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(None));
    retire_imports(LO, HI);
    switches_off();
}
