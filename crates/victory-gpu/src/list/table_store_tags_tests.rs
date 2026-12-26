//! The tag probe against the four-way scan: same answers, same slots, whole entries under contention.

use std::sync::atomic::AtomicBool;

use super::store_tests::{assert_whole, entry_of};
use super::*;

thread_local! {
    /// Tests: overrides `VICTORY_TABLE_STORE_AHEAD` on this thread. [`clear`] the store after a change.
    pub(super) static TEST_AHEAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: this thread uses only the first sets of the store, so a few tables evict each other (0 = all).
    pub(super) static TEST_SETS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Sets both overrides and empties the store; `(None, 0)` = as the environment says.
pub(in crate::list) fn test_mode(ahead: Option<bool>, sets: usize) {
    TEST_AHEAD.with(|t| t.set(ahead));
    TEST_SETS.with(|t| t.set(sets));
    clear();
}

pub(in crate::list) fn test_evicted() -> u64 {
    EVICTED.get()
}

/// A put that picks its way as the probe without ages does.
fn put_slot(arr: &[Slot], table: u64, e: &Entry, fill_gen: u64, tagged: bool) {
    put_slot_aged(arr, table, e, fill_gen, tagged, false);
}

/// Every way's tag says what its slot holds (only true while nobody writes).
fn assert_tags_agree(arr: &[Slot]) {
    for (i, s) in arr.iter().enumerate() {
        let table = s.table.load(Relaxed);
        let want = if table == 0 { tags::EMPTY } else { tags::of(table) };
        assert_eq!(tag_at(arr, i).load(Relaxed), want, "slot {i} holds {table:#x}");
        assert_eq!(s.seq.load(Relaxed) & 1, 0, "slot {i} left locked");
    }
}

/// Two tables of one set with the same tag, neither equal to the other.
fn aliases(arr: &[Slot]) -> [u64; 2] {
    let first = 0x7600_0000_0020;
    let other = (1u64..)
        .map(|k| first + k * 0x20)
        .find(|&t| set_in(arr, t) == set_in(arr, first) && tags::of(t) == tags::of(first))
        .unwrap();
    [first, other]
}

/// One random run of puts, look-ups, refreshes, drops (fresh and stale) and spills on a tagged and a plain array:
/// each step answers alike and both end with the same tables in the same ways at the same sequences.
#[test]
fn tagged_and_plain_stores_do_the_same() {
    let _serial = crate::test_serial::lock();
    let (plain, tagged) = (zeroed_slots(64), zeroed_slots(64));
    let mut tables: Vec<u64> = (0..160u64).map(|k| 0x7f00_0000_0020 + k * 0x340).collect();
    tables.extend(aliases(&plain));
    let mut homes: Vec<(u64, usize, u32)> = Vec::new();
    let mut x = 0x1234_5678_9abc_def1u64;
    let mut hits = 0;
    for step in 1..=60_000u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let t = tables[(x >> 20) as usize % tables.len()];
        match x % 8 {
            0..=2 => {
                let (e, fg) = entry_of(t, step, (x >> 40) as usize % (INLINE_TEX + 1));
                put_slot(&plain, t, &e, fg, false);
                put_slot(&tagged, t, &e, fg, true);
            }
            3 => {
                forget_slots(&plain, t, false);
                forget_slots(&tagged, t, true);
            }
            4 if !homes.is_empty() => {
                let (_, i, s1) = homes.swap_remove((x >> 40) as usize % homes.len());
                remove_slot(&plain, i, s1, false);
                remove_slot(&tagged, i, s1, true);
            }
            _ => match (get_slot(&plain, t, false), get_slot(&tagged, t, true)) {
                (None, None) => {}
                (Some((a, fa, Home::Slot(ia, sa))), Some((b, fb, Home::Slot(ib, sb)))) => {
                    assert_whole(t, &a, fa);
                    assert_whole(t, &b, fb);
                    assert_eq!((a.frame, a.tex.len(), ia, sa), (b.frame, b.tex.len(), ib, sb), "step {step}");
                    hits += 1;
                    if homes.len() < 32 {
                        homes.push((t, ia, sa));
                    }
                }
                (a, b) => panic!("step {step} {t:#x}: plain {} tagged {}", a.is_some(), b.is_some()),
            },
        }
    }
    assert!(hits > 1000, "{hits} hits");
    for (i, (a, b)) in plain.iter().zip(tagged.iter()).enumerate() {
        let of = |s: &Slot| (s.table.load(Relaxed), s.frame.load(Relaxed), s.seq.load(Relaxed));
        assert_eq!(of(a), of(b), "slot {i}");
    }
    assert_tags_agree(&tagged);
}

/// The put that reads the ages evicts what the four-way scan evicts: same tables in the same ways at the same
/// sequences after random puts, refreshes and drops, with frames across several wraps of the age byte.
#[test]
fn aged_and_plain_stores_evict_the_same() {
    let _serial = crate::test_serial::lock();
    let (plain, aged) = (zeroed_slots(64), zeroed_slots(64));
    let tables: Vec<u64> = (0..160u64).map(|k| 0x7f00_0000_0020 + k * 0x340).collect();
    let mut x = 0x0bad_cafe_1234_5671u64;
    let (mut evicting, mut refreshed) = (0, 0);
    for step in 1..=80_000u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let t = tables[(x >> 20) as usize % tables.len()];
        // 1,250 frames in all; now and then a put of a stamp that waited up to 7 frames.
        let frame = 8 + step / 64 - if x >> 60 == 0 { (x >> 50) & 7 } else { 0 };
        let entry = || Entry { hash: step, len: 4, max: 8, meaning_gen: step, frame, tex: Default::default() };
        match x % 8 {
            0..=4 => {
                let base = set_in(&plain, t) * WAYS;
                let full = plain[base..base + WAYS].iter().all(|s| ![0, t].contains(&s.table.load(Relaxed)));
                evicting += u32::from(full);
                put_slot(&plain, t, &entry(), step, false);
                put_slot_aged(&aged, t, &entry(), step, true, true);
            }
            op => match (get_slot(&plain, t, false), get_slot(&aged, t, true)) {
                (None, None) => pull_victim(&aged, t, frame),
                (Some((a, fa, Home::Slot(ia, sa))), Some((b, fb, Home::Slot(ib, sb)))) => {
                    assert_eq!((a.hash, a.frame, fa, ia, sa), (b.hash, b.frame, fb, ib, sb), "step {step}");
                    if op == 5 {
                        remove_slot(&plain, ia, sa, false);
                        remove_slot(&aged, ib, sb, true);
                    } else {
                        refresh_slot(&plain, ia, sa, &entry(), false);
                        refresh_slot(&aged, ib, sb, &entry(), true);
                        refreshed += 1;
                    }
                }
                (a, b) => panic!("step {step} {t:#x}: plain {} aged {}", a.is_some(), b.is_some()),
            },
        }
    }
    assert!(evicting > 1000 && refreshed > 1000, "{evicting} evicting puts, {refreshed} refreshes");
    for (i, (a, b)) in plain.iter().zip(aged.iter()).enumerate() {
        let of = |s: &Slot| (s.table.load(Relaxed), s.frame.load(Relaxed), s.seq.load(Relaxed));
        assert_eq!(of(a), of(b), "slot {i}");
        if a.table.load(Relaxed) != 0 {
            assert_eq!(age_at(&aged, i).load(Relaxed), b.frame.load(Relaxed) as u8, "age of slot {i}");
        }
    }
    assert_tags_agree(&aged);
}

/// Equal tags do not make equal tables.
#[test]
fn a_tag_alias_is_not_a_hit() {
    let _serial = crate::test_serial::lock();
    let arr = zeroed_slots(64);
    let [a, b] = aliases(&arr);
    let (e, fg) = entry_of(a, 1, 2);
    put_slot(&arr, a, &e, fg, true);
    assert!(get_slot(&arr, b, true).is_none());
    let (e, fg) = entry_of(b, 2, 3);
    put_slot(&arr, b, &e, fg, true);
    for t in [a, b] {
        let (e, fg, _) = get_slot(&arr, t, true).expect("both kept");
        assert_whole(t, &e, fg);
    }
    forget_slots(&arr, a, true);
    assert!(get_slot(&arr, a, true).is_none() && get_slot(&arr, b, true).is_some());
    assert_tags_agree(&arr);
}

/// Writers of all ways of one set share the tag line: reads stay whole and the tags agree once they stop, so no
/// kept table is hidden for good.
#[test]
fn tags_survive_contention() {
    let _serial = crate::test_serial::lock();
    let arr = zeroed_slots(WAYS);
    let tables: Vec<u64> = (0..7u64).map(|k| 0x7e00_0000_0020 + k * 0x340).collect();
    let stop = AtomicBool::new(false);
    let start = std::sync::Barrier::new(5);
    std::thread::scope(|s| {
        let writers: Vec<_> = (0..3u64)
            .map(|w| {
                let (arr, tables, start) = (&arr, &tables, &start);
                s.spawn(move || {
                    start.wait();
                    for ver in 1..=20_000u64 {
                        let t = tables[((ver * (w + 1) + w) % 7) as usize];
                        if ver % 11 == 0 {
                            forget_slots(arr, t, true);
                            continue;
                        }
                        let (e, fg) = entry_of(t, ver + w * 1_000_000, (ver % 9) as usize);
                        put_slot(arr, t, &e, fg, true);
                    }
                })
            })
            .collect();
        for r in 0..2usize {
            let (arr, tables, stop, start) = (&arr, &tables, &stop, &start);
            s.spawn(move || {
                start.wait();
                let mut i = r;
                while !stop.load(Relaxed) {
                    let t = tables[i % 7];
                    i += 1;
                    if let Some((e, fg, Home::Slot(at, s1))) = get_slot(arr, t, true) {
                        assert_whole(t, &e, fg);
                        if i % 5 == 0 {
                            remove_slot(arr, at, s1, true);
                        }
                    }
                }
            });
        }
        let ended: Vec<_> = writers.into_iter().map(|w| w.join()).collect();
        stop.store(true, Relaxed);
        assert!(ended.iter().all(Result::is_ok));
    });
    assert_tags_agree(&arr);
    for s in arr.iter() {
        let t = s.table.load(Relaxed);
        if t != 0 {
            let (e, fg, _) = get_slot(&arr, t, true).expect("a kept table is found");
            assert_whole(t, &e, fg);
        }
    }
}

/// ns per `op` on `threads` threads, each over its own share of `tables`.
fn time(tables: &[u64], threads: usize, op: impl Fn(u64) + Sync) -> f64 {
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            let op = &op;
            s.spawn(move || tables.iter().skip(t).step_by(threads).for_each(|&table| op(table)));
        }
    });
    start.elapsed().as_nanos() as f64 * threads as f64 / tables.len() as f64
}

/// Two full arrays of the default size (192 MiB together, so most look-ups leave the caches), sides alternating.
#[test]
#[ignore = "timing: ns per miss, hit, miss + evicting put, drop + put of the four-way scan and the tag probe"]
fn bench_table_store_tags() {
    let _serial = crate::test_serial::lock();
    let sides = [zeroed_slots(1 << DEFAULT_LOG2), zeroed_slots(1 << DEFAULT_LOG2)];
    let at = |base: u64, n: u64| (0..n).map(|k| base + k * 0x340).collect::<Vec<u64>>();
    let fill = at(0x7100_0000_0000, 2 << DEFAULT_LOG2);
    let put = |arr: &[Slot], t: u64, frame: u64, tagged: bool| {
        let e = Entry { hash: t, len: 11, max: 16, meaning_gen: 1, frame, tex: Default::default() };
        put_slot(arr, t, &e, 1, tagged);
    };
    let absent = at(0x7300_0000_0000, 400_000);
    for threads in [1usize, 5] {
        // Newer frames than all before them, so both arrays are full of these.
        let frame = threads as u64 * 100;
        for (side, arr) in sides.iter().enumerate() {
            fill.iter().for_each(|&t| put(arr, t, frame, side == 1));
        }
        let mut kept = fill.clone();
        kept.retain(|&t| get_slot(&sides[1], t, true).is_some());
        kept.truncate(400_000);
        assert!(kept.iter().all(|&t| get_slot(&sides[0], t, false).is_some()), "both sides kept the same");
        let mut best = [[f64::MAX; 4]; 2];
        for round in 0..8u64 {
            for turn in 0..2 {
                let side = (round as usize + turn) % 2;
                let (arr, tagged) = (&sides[side][..], side == 1);
                let get = |t: u64| {
                    std::hint::black_box(get_slot(arr, t, tagged));
                };
                let b = &mut best[side];
                b[0] = b[0].min(time(&absent, threads, get));
                b[1] = b[1].min(time(&kept, threads, get));
                let drop_put = |t: u64| {
                    if let Some((_, _, Home::Slot(i, s1))) = get_slot(arr, t, tagged) {
                        remove_slot(arr, i, s1, tagged);
                    }
                    put(arr, t, frame, tagged);
                };
                b[3] = b[3].min(time(&kept, threads, drop_put));
            }
        }
        // Last: these puts replace what the look-ups above find. Fresh tables each round, so each one evicts.
        for round in 0..6u64 {
            let fresh = at(0x7400_0000_0000 + ((threads as u64 * 8 + round) << 36), 200_000);
            for turn in 0..2 {
                let side = (round as usize + turn) % 2;
                let (arr, tagged) = (&sides[side][..], side == 1);
                let miss_put = |t: u64| {
                    std::hint::black_box(get_slot(arr, t, tagged));
                    put(arr, t, frame + 1 + round, tagged);
                };
                best[side][2] = best[side][2].min(time(&fresh, threads, miss_put));
            }
        }
        for (name, b) in ["scan", "tags"].iter().zip(best) {
            println!(
                "{threads} threads {name}: miss {:6.1} ns | hit {:6.1} ns | miss + evicting put {:6.1} ns | drop + put {:6.1} ns",
                b[0], b[1], b[2], b[3]
            );
        }
    }
}

/// Stands for the stamp between a look-up and its put: `n` multiplications, each waiting for the last.
#[inline(never)]
fn stamp_work(mut x: u64, n: u32) -> u64 {
    for _ in 0..n {
        x = std::hint::black_box(x.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    }
    x
}

/// Before and after in one process: the four-way scan (the default), the tag probe, and the tag probe with
/// `VICTORY_TABLE_STORE_AHEAD`, taking turns on arrays of the default size (288 MiB together).
#[test]
#[ignore = "timing: ns per table of look-up + stamp-sized work + put, for new tables and refilled ones"]
fn bench_table_store_ahead() {
    const SIDES: [(&str, bool, bool); 3] = [("scan", false, false), ("tags", true, false), ("ahead", true, true)];
    const WORK: u32 = 400;
    const N: u64 = 200_000;
    const ROUNDS: u64 = 9;
    let _serial = crate::test_serial::lock();
    let arrays = SIDES.map(|_| zeroed_slots(1 << DEFAULT_LOG2));
    let at = |base: u64, n: u64| (0..n).map(|k| base + k * 0x340).collect::<Vec<u64>>();
    let entry = |t: u64, frame: u64| Entry { hash: t, len: 11, max: 16, meaning_gen: 1, frame, tex: Default::default() };
    let fill = at(0x7100_0000_0000, 2 << DEFAULT_LOG2);
    for (arr, (_, tagged, aged)) in arrays.iter().zip(SIDES) {
        fill.iter().for_each(|&t| put_slot_aged(arr, t, &entry(t, 1), 1, tagged, aged));
    }
    let mut frame = 1;
    for threads in [1usize, 5] {
        let work = |t: u64| {
            std::hint::black_box(stamp_work(t, WORK));
        };
        // Per side: new tables (each evicts), the same tables filled again (drop, then put).
        let mut ns: [[Vec<f64>; 2]; 3] = Default::default();
        let mut alone = Vec::new();
        for round in 0..ROUNDS {
            frame += 1;
            let fresh = at(0x7400_0000_0000 + ((threads as u64 * 16 + round) << 36), N);
            alone.push(time(&fresh, threads, work));
            for kind in 0..2 {
                for turn in 0..3 {
                    let side = (round as usize + turn) % 3;
                    let (arr, (_, tagged, aged)) = (&arrays[side][..], SIDES[side]);
                    let table = |t: u64| {
                        match get_slot(arr, t, tagged) {
                            Some((_, _, Home::Slot(i, s1))) => remove_slot(arr, i, s1, tagged),
                            _ if aged => pull_victim(arr, t, frame),
                            _ => {}
                        }
                        work(t);
                        put_slot_aged(arr, t, &entry(t, frame), 1, tagged, aged);
                    };
                    ns[side][kind].push(time(&fresh, threads, table));
                }
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let alone = median(&mut alone);
        println!("{threads} threads: work alone {alone:6.1} ns, left out below (median of {ROUNDS})");
        for ((name, ..), ns) in SIDES.iter().zip(&mut ns) {
            let [new, again] = ns.each_mut().map(|v| median(v) - alone);
            println!("{threads} threads {name:>5}: new table {new:6.1} ns | refilled table {again:6.1} ns");
        }
    }
}
