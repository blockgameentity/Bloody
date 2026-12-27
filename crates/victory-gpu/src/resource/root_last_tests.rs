use std::cell::Cell;

use super::*;
use crate::resource::import_cache::{
    FORCE_ENABLED, NO_TILES_TAG, ROOT_FAST, resolve_roots_into, root_device_address,
};
use crate::resource::{self, hold_import, retire_imports};

thread_local! {
    /// `Some(on)` stands for `VICTORY_BLOOD_ROOT_SCAN` on this thread.
    pub(super) static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Runs `f` the Blood way and the Rust way, each from empty ranges (the table is behind after the Rust way).
fn both_ways(f: impl Fn(bool)) {
    for on in [true, false] {
        FORCE.with(|c| c.set(Some(on)));
        with(|r| *r = RootLast::EMPTY);
        f(on);
    }
    with(|r| *r = RootLast::EMPTY);
    FORCE.with(|c| c.set(None));
}

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Ranges of one set of tables at one generation: no two that are in force overlap, as in the title's.
#[test]
fn the_scan_finds_what_the_walk_finds_through_inserts_and_generations() {
    FORCE.with(|c| c.set(Some(true)));
    let mut x = 0x9e37_79b9_7f4a_7c15;
    let (mut hits, mut misses) = (0, 0);
    for _ in 0..200 {
        let mut scan = Box::new(RootLast::EMPTY);
        let mut walk = [Last::EMPTY; ROOT_RANGES];
        for _ in 0..200 {
            let now = Now {
                tiles_on: next(&mut x) % 4 != 0,
                tiles_ro: next(&mut x) % 4 == 0,
                tiles_even: next(&mut x) % 8 != 0,
                tiles_gen: 4 + 2 * (next(&mut x) % 2),
                mirrors_gen: next(&mut x) % 8 / 7,
                imports_gen: next(&mut x) % 8 / 7,
            };
            if next(&mut x) % 3 == 0 {
                let at = next(&mut x) % 24;
                let tile = at % 3 == 0;
                let tag = if now.tiles_on {
                    now.tiles_gen
                } else {
                    NO_TILES_TAG
                };
                scan.insert(Last {
                    mirrors_gen: now.mirrors_gen,
                    imports_gen: now.imports_gen,
                    tiles_tag: if tile { now.tiles_gen | TILE_TAG } else { tag },
                    start: at << 16,
                    end: (at << 16) + 0x8000 * (1 + next(&mut x) % 2),
                    device: 0xd100_0000_0000 + (at << 20),
                });
                walk = scan.entries;
            }
            let addresses: Vec<u64> = (0..next(&mut x) % 17)
                .map(|_| {
                    (next(&mut x) % 24 << 16)
                        + [0, 1, 0x7fff, 0x8000, 0xffff][(next(&mut x) % 5) as usize]
                })
                .collect();
            let want: Vec<_> = addresses
                .iter()
                .map(|&a| find_in_turn(&mut walk, 0, a, &now).map(|(_, t, d)| (t, d)))
                .collect();
            for (&a, w) in addresses.iter().zip(&want) {
                assert_eq!(
                    scan.find(0, a, &now).map(|(_, t, d)| (t, d)),
                    *w,
                    "{a:#x} {now:?}"
                );
            }
            let mut devices = [0; RUN];
            let (found, tiles) = scan.find_run(&addresses, &now, &mut devices);
            assert_eq!(found, want.iter().take_while(|w| w.is_some()).count());
            for i in 0..found {
                assert_eq!(want[i], Some((tiles >> i & 1 != 0, devices[i])));
            }
            hits += found;
            misses += usize::from(found < addresses.len());
        }
    }
    FORCE.with(|c| c.set(None));
    assert!(hits > 1000 && misses > 1000, "{hits} {misses}");
}

/// More addresses than one scan takes, an excluded or unknown one in the middle: same words in the same order.
#[test]
fn a_long_flush_with_misses_is_answered_in_order() {
    let _serial = crate::test_serial::lock();
    let prev_no_import = resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let prev_force = FORCE_ENABLED.swap(1, Ordering::SeqCst);
    // Real memory: the first publish of a slot looks at the bytes there.
    let mem = vec![0u64; (36 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    for i in 0..12 {
        hold_import(
            base + i * 0x20_0000,
            0x10_0000,
            300 + i,
            0xe100_0000_0000 + i * 0x20_0000,
        );
    }
    let addrs: Vec<(u32, u64)> = (0..50u32)
        .map(|i| {
            (
                i % 64,
                base + u64::from(i * 7 % 13) * 0x20_0000 + u64::from(i) * 0x100,
            )
        })
        .collect();
    let want: Vec<(u32, u64)> = addrs
        .iter()
        .map(|&(s, a)| (s, resource::device_address_of(a)))
        .collect();
    both_ways(|on| {
        for _ in 0..3 {
            let mut out = smallvec::SmallVec::new();
            ROOT_FAST.with(|c| c.set(0));
            resolve_roots_into(&addrs, |a| a, &mut out);
            assert_eq!(out.as_slice(), want.as_slice(), "Blood {on}");
        }
        // The thirteenth stretch holds no import: those miss each time, all others are kept.
        let unknown = addrs
            .iter()
            .filter(|(_, a)| *a >= base + 12 * 0x20_0000)
            .count();
        assert_eq!(
            ROOT_FAST.with(Cell::get) as usize,
            addrs.len() - unknown,
            "Blood {on}"
        );
        assert_eq!(root_device_address(addrs[1].1), (true, want[1].1));
    });
    for i in 0..12 {
        retire_imports(base + i * 0x20_0000, base + i * 0x20_0000 + 0x10_0000);
    }
    FORCE_ENABLED.store(prev_force, Ordering::SeqCst);
    resource::NO_IMPORT_TEST.with(|n| n.set(prev_no_import));
}

/// ns a flush through `resolve_roots_into`, both ways, over the ranges a draw uses in turn. `--release`, alone.
#[test]
#[ignore = "a bench"]
fn bench_flush() {
    let _serial = crate::test_serial::lock();
    resource::NO_IMPORT_TEST.with(|n| n.set(true));
    // Real memory: the first publish of a slot looks at the bytes there.
    let mem = vec![0u64; (36 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    for i in 0..16 {
        hold_import(
            base + i * 0x20_0000,
            0x10_0000,
            400 + i,
            0xe200_0000_0000 + i * 0x20_0000,
        );
    }
    println!(
        "ns a flush, fastest (median) of 101 turns\n{:<24}{:>18}{:>18}",
        "", "Blood", "Rust"
    );
    for used in [1u64, 2, 4, 8, 14] {
        for flush in [2usize, 4, 8, 16, 32] {
            let mut x = 0x9e37_79b9_7f4a_7c15;
            let addrs: Vec<(u32, u64)> = (0..4096)
                .map(|i| {
                    (
                        (i % 32) as u32,
                        base + (next(&mut x) % used) * 0x20_0000 + (next(&mut x) & 0xf_ff00),
                    )
                })
                .collect();
            let cells = Cell::new([(0.0, 0.0); 2]);
            both_ways(|on| {
                let mut times: Vec<f64> = (0..101)
                    .map(|_| {
                        let begun = std::time::Instant::now();
                        for f in addrs.chunks_exact(flush) {
                            let mut out = smallvec::SmallVec::new();
                            resolve_roots_into(std::hint::black_box(f), |a| a, &mut out);
                            std::hint::black_box(&out);
                        }
                        begun.elapsed().as_nanos() as f64 / (addrs.len() / flush) as f64
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                let mut c = cells.get();
                c[usize::from(!on)] = (times[0], times[50]);
                cells.set(c);
            });
            let [b, r] = cells.get().map(|(f, m)| format!("{f:.1} ({m:.1})"));
            println!(
                "{:<24}{b:>18}{r:>18}{:>8.2}x",
                format!("{used} ranges, {flush} roots"),
                cells.get()[1].1 / cells.get()[0].1
            );
        }
    }
    for i in 0..16 {
        retire_imports(base + i * 0x20_0000, base + i * 0x20_0000 + 0x10_0000);
    }
    resource::NO_IMPORT_TEST.with(|n| n.set(false));
}

#[test]
fn resolve_roots_into_holds_14_ranges_and_matches_single_and_disabled() {
    let _serial = crate::test_serial::lock();
    let prev_no_import = resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let prev_force = FORCE_ENABLED.swap(1, Ordering::SeqCst);
    let mem = vec![0u64; (30 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    let count = 14usize;
    let mut addrs = Vec::with_capacity(count);
    let mut expected = Vec::with_capacity(count);
    for i in 0..count {
        let lo = base + (i as u64) * 0x20_0000;
        let dev = 0xe100_0000_0000u64 + (i as u64) * 0x20_0000;
        hold_import(lo, 0x10_0000, 100 + i as u64, dev);
        addrs.push((i as u32, lo + 0x100));
        expected.push((i as u32, dev + 0x100));
    }

    both_ways(|_| {
        let mut expected = expected.clone();
        // First call populates all 14 entries in the widened 16-entry the thread's ranges.
        let mut out = smallvec::SmallVec::new();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());

        // Second call must hit the thread's ranges for every single one of the 14 distinct allocations.
        ROOT_FAST.with(|c| c.set(0));
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        assert_eq!(
            ROOT_FAST.with(Cell::get),
            count as u64,
            "all 14 distinct ranges stay hot in the thread's ranges"
        );

        // Disabled mode (`VICTORY_IMPORT_CACHE=0`) yields identical outputs with 0 fast hits.
        FORCE_ENABLED.store(2, Ordering::SeqCst);
        ROOT_FAST.with(|c| c.set(0));
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        assert_eq!(ROOT_FAST.with(Cell::get), 0);

        // Re-enable and invalidate import 5 by moving it to a new device address.
        FORCE_ENABLED.store(1, Ordering::SeqCst);
        let lo5 = base + 5 * 0x20_0000;
        let new_dev5 = 0xe900_0000_0000u64;
        retire_imports(lo5, lo5 + 0x10_0000);
        hold_import(lo5, 0x10_0000, 200, new_dev5);
        expected[5] = (5, new_dev5 + 0x100);
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());

        // Mirror generation bump invalidates cached host entries.
        let mirror_dev = 0xec00_0000_0000u64;
        resource::MIRRORS
            .write()
            .insert(lo5..lo5 + 0x10_0000, (999, mirror_dev));
        resource::MIRRORS_GEN.fetch_add(1, Ordering::Release);
        expected[5] = (5, mirror_dev + 0x100);
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        resource::MIRRORS.write().remove(lo5..lo5 + 0x10_0000);
        resource::MIRRORS_GEN.fetch_add(1, Ordering::Release);

        // `content_of` indirection is honored before lookup.
        let alias = 0x7000_0000_0000u64;
        let real = base + 0x100;
        out.clear();
        resolve_roots_into(
            &[(7, alias)],
            |a| if a == alias { real } else { a },
            &mut out,
        );
        assert_eq!(out.as_slice(), &[(7, expected[0].1)]);

        retire_imports(lo5, lo5 + 0x10_0000);
        hold_import(lo5, 0x10_0000, 105, 0xe100_0000_0000 + 5 * 0x20_0000);
    });

    // Clean up.
    for i in 0..count {
        let lo = base + (i as u64) * 0x20_0000;
        retire_imports(lo, lo + 0x10_0000);
    }
    FORCE_ENABLED.store(prev_force, Ordering::SeqCst);
    resource::NO_IMPORT_TEST.with(|n| n.set(prev_no_import));
    drop(mem);
}

#[test]
fn root_last_validates_tile_and_mirror_generations_and_transposes_on_hit() {
    both_ways(|on| {
        let mut r = Box::new(RootLast::EMPTY);
        let now = |tiles_on, tiles_ro, tiles_even, tiles_gen, mirrors_gen, imports_gen| Now {
            tiles_on,
            tiles_ro,
            tiles_even,
            tiles_gen,
            mirrors_gen,
            imports_gen,
        };
        r.insert(Last {
            mirrors_gen: 3,
            imports_gen: 7,
            tiles_tag: 4,
            start: 0x1000,
            end: 0x2000,
            device: 0xA000,
        });
        r.insert(Last {
            mirrors_gen: 3,
            imports_gen: 7,
            tiles_tag: 4 | TILE_TAG,
            start: 0x3000,
            end: 0x4000,
            device: 0xB000,
        });

        // Tile hit when tiles_on && !tiles_ro && even matching gen; the Rust way moves entry 1 to 0.
        assert_eq!(
            r.find(0, 0x3100, &now(true, false, true, 4, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            Some((true, 0xB100))
        );
        assert!(on || r.entry(0).is_tile());

        // Tile entry rejected on odd gen, mismatched gen, or tiles_ro.
        assert_eq!(
            r.find(0, 0x3100, &now(true, false, false, 5, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            None
        );
        assert_eq!(
            r.find(0, 0x3100, &now(true, false, true, 6, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            None
        );
        assert_eq!(
            r.find(0, 0x3100, &now(true, true, true, 4, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            None
        );

        // Host entry rejected on mirrors_gen, imports_gen, or tiles_gen mismatch (when !tiles_ro && tiles_on).
        assert_eq!(
            r.find(0, 0x1100, &now(true, false, true, 4, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            Some((false, 0xA100))
        );
        assert_eq!(
            r.find(0, 0x1100, &now(true, false, true, 4, 4, 7))
                .map(|(_, tile, device)| (tile, device)),
            None
        );
        assert_eq!(
            r.find(0, 0x1100, &now(true, false, true, 4, 3, 8))
                .map(|(_, tile, device)| (tile, device)),
            None
        );
        assert_eq!(
            r.find(0, 0x1100, &now(true, false, true, 6, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            None
        );
        // With tiles_ro, host entry ignores tiles_gen.
        assert_eq!(
            r.find(0, 0x1100, &now(true, true, false, 99, 3, 7))
                .map(|(_, tile, device)| (tile, device)),
            Some((false, 0xA100))
        );
    });
}
