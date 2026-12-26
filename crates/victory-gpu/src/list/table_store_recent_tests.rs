use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use super::super::{Home, get_slot, put_slot_aged, remove_slot, zeroed_slots};
use super::*;

struct Sets;

impl Drop for Sets {
    fn drop(&mut self) {
        TEST_SETS.with(|t| t.set(0));
    }
}

fn rng(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// An entry whose every field follows from `(table, ver)`.
fn entry(table: u64, ver: u64, n: usize) -> Entry {
    let tex = (0..n as u64)
        .map(|k| Tex { key: (table ^ (ver << 20) ^ k) as usize, epoch: (ver * 7 + k) as u32, volatile: (ver ^ k) & 1 != 0 })
        .collect();
    Entry { hash: 0, len: (ver % 200) as u16, max: 0, meaning_gen: table ^ ver, frame: ver >> 6, tex }
}

fn assert_is(e: &Entry, table: u64, ver: u64) {
    let want = entry(table, ver, e.tex.len());
    assert_eq!((e.len, e.meaning_gen, e.frame), (want.len, want.meaning_gen, want.frame), "{table:#x} {ver}");
    for (a, b) in e.tex.iter().zip(&want.tex) {
        assert_eq!((a.key, a.epoch, a.volatile), (b.key, b.epoch, b.volatile), "{table:#x} {ver}");
    }
}

/// Against a map of everything put: an answer is always the entry last put for that very table and fill.
#[test]
fn an_answer_is_the_last_entry_of_that_table_and_fill() {
    let _sets = Sets;
    for sets in [1, 5, 0] {
        TEST_SETS.with(|t| t.set(sets));
        let r = Recent::new(8);
        let mut last: HashMap<u64, (u64, u64, usize)> = HashMap::new();
        let mut x = 0x1234_5678_9abc_def1u64 + sets as u64;
        let (mut hits, mut refilled) = (0, 0);
        for ver in 1..=60_000u64 {
            let table = 0x7b_0000_0000 + rng(&mut x) % 40 * 0x340;
            let (fill, n) = (1 + rng(&mut x) % 6, rng(&mut x) as usize % (INLINE_TEX + 1));
            match rng(&mut x) % 8 {
                0..=2 => {
                    assert!(r.put(table, &entry(table, ver, n), fill << 32 | ver & 0xffff_ffff));
                    last.insert(table, (fill, ver, n));
                }
                op => match r.get(table, fill, ver >> 6) {
                    Got::Entry(e, fill_gen, i, s1) => {
                        let (f, v, n) = last[&table];
                        assert_eq!((f, f << 32 | v, n), (fill, fill_gen, e.tex.len()));
                        assert_is(&e, table, v);
                        hits += 1;
                        if op == 3 {
                            r.remove(i, s1);
                            assert!(!matches!(r.get(table, fill, 0), Got::Entry(..)));
                            last.remove(&table);
                        }
                    }
                    Got::Refilled => refilled += 1,
                    // With room for all tables nothing is lost.
                    Got::Absent => assert!(sets != 0 || !last.contains_key(&table)),
                },
            }
        }
        assert!(hits > 500 && refilled > 500, "{sets}: {hits} {refilled}");
    }
    let r = Recent::new(8);
    assert!(!r.put(0x7b_0000_0000, &entry(0, 1, INLINE_TEX + 1), 1 << 32), "too many textures");
    assert!(!r.put(1 << 41, &entry(0, 1, 0), 1 << 32) && !r.put(0x7b_0000_0000, &entry(0, 1, 0), 5));
}

/// Writers and readers on one set: whatever is read is whole, and its key is the one asked for.
#[test]
fn entries_are_read_whole_under_contention() {
    let r = Recent::new(8);
    let tables: Vec<u64> = (0..7).map(|k| 0x7b_0000_0000 + k * 0x340).collect();
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (r, tables, stop) = (&r, &tables, &stop);
            s.spawn(move || {
                TEST_SETS.with(|t| t.set(1));
                let mut i = t;
                while !stop.load(Relaxed) {
                    i += 1;
                    if let Got::Entry(e, fg, at, s1) = r.get(tables[i % 7], 1 + i as u64 % 3, 0) {
                        // (The digest carries the version.)
                        assert_is(&e, tables[i % 7], fg & 0xffff_ffff);
                        if i % 5 == 0 {
                            r.remove(at, s1);
                        }
                    }
                }
            });
        }
        let writers: Vec<_> = (0..3u64)
            .map(|w| {
                let (r, tables) = (&r, &tables);
                s.spawn(move || {
                    TEST_SETS.with(|t| t.set(1));
                    for i in 1..=100_000u64 {
                        let (t, ver) = (tables[((i * (w + 1) + w) % 7) as usize], i * 3 + w);
                        r.put(t, &entry(t, ver, (i % 9) as usize), (1 + i % 3) << 32 | ver);
                    }
                })
            })
            .collect();
        let ended: Vec<_> = writers.into_iter().map(|w| w.join()).collect();
        stop.store(true, Relaxed);
        assert!(ended.iter().all(Result::is_ok));
    });
    for (i, b) in r.bodies.iter().enumerate() {
        assert_eq!(b.seq.load(Relaxed) & 1, 0);
        assert_eq!(b.key.load(Relaxed), r.sets[i / WAYS].keys[i % WAYS].load(Relaxed), "way {i}");
    }
}

/// ns per table of look-up + put, each timed alone (the clock's own cost taken off, the slowest 2 % left out: descheduled), big array
/// (as `lookup` and `stamp_miss` use it) and this one taking turns in one process. Cold: every thread reads 1 MiB of its
/// own before each look-up.
#[test]
#[ignore = "timing: ns per table, big array against the array of filled tables"]
fn bench_table_recent() {
    use std::time::Instant;
    const N: u64 = 4_000;
    const ROUNDS: u64 = 8;
    let big = zeroed_slots(1 << super::super::DEFAULT_LOG2);
    let recent = Recent::new(DEFAULT_LOG2);
    let entry = |t: u64, frame: u64| Entry {
        hash: 0,
        len: 11,
        max: 16,
        meaning_gen: 1,
        frame,
        tex: (0..4).map(|k| Tex { key: t as usize + k, epoch: 1, volatile: false }).collect(),
    };
    for k in 0..2u64 << super::super::DEFAULT_LOG2 {
        let t = 0x71_0000_0000 + k * 0x340;
        put_slot_aged(&big, t, &entry(t, 1), 1 << 32, false, false);
        recent.put(t, &entry(t, 1), 1 << 32);
    }
    let clock = {
        let mut v: Vec<u64> = (0..10_001).map(|_| Instant::now().elapsed().as_nanos() as u64).collect();
        v.sort_unstable();
        v[5_000] as f64
    };
    let mut frame = 1;
    for threads in [1u64, 5] {
        for cold in [false, true] {
            // [big, recent][new, filled again, bound again]
            let mut ns: [[Vec<f64>; 3]; 2] = Default::default();
            for round in 0..ROUNDS {
                frame += 1;
                let base = 0x20_0000_0000 + (threads << 35) + (u64::from(cold) << 34) + (round << 30);
                for kind in 0..3usize {
                    let fill = if kind == 0 { 1 } else { 2 };
                    for turn in 0..2 {
                        let side = (round as usize + turn) % 2;
                        let (big, recent) = (&big, &recent);
                        let mut all: Vec<u64> = std::thread::scope(|s| {
                            let hs: Vec<_> = (0..threads)
                                .map(|t| {
                                    s.spawn(move || {
                                        let cool = vec![1u64; 1 << 17];
                                        let mut each = Vec::with_capacity(N as usize);
                                        for k in (t..N * threads).step_by(threads as usize) {
                                            let table = base + k * 0x340;
                                            if cold {
                                                std::hint::black_box(cool.iter().step_by(8).sum::<u64>());
                                            }
                                            let e = entry(table, frame);
                                            let at = Instant::now();
                                            let mut found = false;
                                            if side == 0 {
                                                if let Some((e, fg, Home::Slot(i, s1))) = get_slot(big, table, false) {
                                                    found = fg >> 32 == fill;
                                                    std::hint::black_box(&e);
                                                    if !found {
                                                        remove_slot(big, i, s1, false);
                                                    }
                                                }
                                            } else if let Got::Entry(e, ..) = recent.get(table, fill, frame) {
                                                found = true;
                                                std::hint::black_box(&e);
                                            }
                                            let look = at.elapsed().as_nanos() as u64;
                                            // (Stands for the stamp between the two.)
                                            let mut x = table;
                                            for _ in 0..1000 {
                                                x = std::hint::black_box(x.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                                            }
                                            let at = Instant::now();
                                            if !found {
                                                if side == 0 {
                                                    put_slot_aged(big, table, &e, fill << 32, false, false);
                                                } else {
                                                    recent.put(table, &e, fill << 32);
                                                }
                                            }
                                            each.push(look + at.elapsed().as_nanos() as u64);
                                        }
                                        each
                                    })
                                })
                                .collect();
                            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                        });
                        all.sort_unstable();
                        all.truncate(all.len() - all.len() / 50);
                        ns[side][kind].push(all.iter().sum::<u64>() as f64 / all.len() as f64 - 2.0 * clock);
                    }
                }
            }
            let [a, b] = ns.map(|s| {
                s.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                })
            });
            for (k, name) in ["new table", "filled again", "bound again"].iter().enumerate() {
                let state = if cold { "cold 1 MiB" } else { "warm" };
                println!("{threads} thread(s) {state:>10} {name:>12}: big {:6.1} -> recent {:6.1} ns", a[k], b[k]);
            }
        }
    }
}
