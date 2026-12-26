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

/// CPU ns per table of look-up + stamp-sized work + put (the work alone taken off), big array (as `lookup` and `stamp_miss` use
/// it) and this one taking turns in one process. `cold` = KiB of other memory each thread reads before every table.
#[test]
#[ignore = "timing: ns per table, big array against the array of filled tables"]
fn bench_table_recent() {
    const N: u64 = 24_000;
    const ROUNDS: u64 = 7;
    fn cpu_ns() -> u64 {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `t` is a live timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut t) };
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }
    fn work(mut x: u64, cool: &[u64], at: &mut usize, lines: usize) {
        for _ in 0..200 {
            x = std::hint::black_box(x.wrapping_mul(0xD6E8_FEB8_6659_FD93));
        }
        for _ in 0..lines {
            *at = (*at + 8 * 67) % cool.len();
            std::hint::black_box(cool[*at]);
        }
    }
    let big = zeroed_slots(1 << super::super::DEFAULT_LOG2);
    let recent = Recent::new(DEFAULT_LOG2);
    let entry = |t: u64, frame: u64, n: usize| Entry {
        hash: 0,
        len: 11,
        max: 16,
        meaning_gen: 1,
        frame,
        tex: (0..n).map(|k| Tex { key: t as usize + k, epoch: 1, volatile: false }).collect(),
    };
    for k in 0..2u64 << super::super::DEFAULT_LOG2 {
        let t = 0x71_0000_0000 + k * 0x340;
        put_slot_aged(&big, t, &entry(t, 1, 4), 1 << 32, false, false);
        recent.put(t, &entry(t, 1, 4), 1 << 32);
    }
    let mut frame = 1;
    for threads in [1u64, 5] {
        for (cold, lines) in [("warm", 0usize), ("cold 256 KiB", 4096)] {
            let n = if lines == 0 { N } else { N / 16 };
            // [side: none, big, recent][kind: new, refilled, bound again]
            let mut ns: [[Vec<f64>; 3]; 3] = Default::default();
            for round in 0..ROUNDS {
                frame += 1;
                for kind in 0..3usize {
                    for turn in 0..3 {
                        let side = (round as usize + turn) % 3;
                        // New addresses each round and kind 0; the same again (another fill) for kind 1, the same fill for 2.
                        let fill = if kind == 0 { 1 } else { 2 };
                        let base = 0x20_0000_0000 + (threads << 36) + (((lines != 0) as u64) << 35) + (round << 31);
                        let (big, recent) = (&big, &recent);
                        let total: u64 = std::thread::scope(|s| {
                            let hs: Vec<_> = (0..threads)
                                .map(|t| {
                                    s.spawn(move || {
                                        let cool = vec![1u64; 4 << 17];
                                        let mut at = 0;
                                        let began = cpu_ns();
                                        for k in (t..n * threads).step_by(threads as usize) {
                                            let table = base + k * 0x340;
                                            work(table, &cool, &mut at, lines);
                                            let mut found = false;
                                            if side == 1 {
                                                if let Some((e, fg, Home::Slot(i, s1))) = get_slot(big, table, false) {
                                                    found = fg >> 32 == fill;
                                                    std::hint::black_box(&e);
                                                    if !found {
                                                        remove_slot(big, i, s1, false);
                                                    }
                                                }
                                            } else if side == 2 {
                                                if let Got::Entry(e, ..) = recent.get(table, fill, frame) {
                                                    found = true;
                                                    std::hint::black_box(&e);
                                                }
                                            }
                                            work(table, &cool, &mut at, 0);
                                            if !found && side != 0 {
                                                let e = entry(table, frame, 4);
                                                if side == 1 {
                                                    put_slot_aged(big, table, &e, fill << 32, false, false);
                                                } else {
                                                    recent.put(table, &e, fill << 32);
                                                }
                                            }
                                        }
                                        cpu_ns() - began
                                    })
                                })
                                .collect();
                            hs.into_iter().map(|h| h.join().unwrap()).sum()
                        });
                        ns[side][kind].push(total as f64 / (n * threads) as f64);
                    }
                }
            }
            let mid = ns.map(|s| {
                s.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                })
            });
            for (kind, name) in ["new table", "filled again", "bound again"].iter().enumerate() {
                let [none, a, b] = [0, 1, 2].map(|s| mid[s][kind]);
                println!("{threads} thread(s) {cold:>12} {name:>12}: big {:6.1} ns -> recent {:6.1} ns", a - none, b - none);
            }
        }
    }
}
