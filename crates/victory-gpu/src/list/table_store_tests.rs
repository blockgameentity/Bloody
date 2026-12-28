//! Store-only tests of [`super`] (no root tables are stamped here): the seqlock under contention, the zeroed slot
//! array, the map shards' counts and the eviction ghost.

use std::sync::atomic::AtomicBool;

use super::super::table_shared::{Entry, Tex};
use super::*;

/// An entry every field of which follows from `(table, ver)`, so a read that mixes two versions is visible.
pub(super) fn entry_of(table: u64, ver: u64, n: usize) -> (Entry, u64) {
    let e = Entry {
        hash: table ^ ver.rotate_left(17),
        len: ver as u16,
        max: (ver >> 3) as u16,
        meaning_gen: ver * 3,
        frame: ver,
        tex: (0..n)
            .map(|k| Tex::new(
                (table as usize) ^ (ver as usize) ^ k,
                ver as u32 ^ k as u32,
                (ver + k as u64) & 1 == 0,
            ))
            .collect(),
    };
    (e, ver * 7)
}

/// Panics unless `e` is exactly the entry `entry_of` makes for `(table, e.frame)` with `e.tex.len()` textures.
pub(super) fn assert_whole(table: u64, e: &Entry, fill_gen: u64) {
    let (want, want_fill) = entry_of(table, e.frame, e.tex.len());
    assert_eq!(
        (e.hash, e.len, e.max, e.meaning_gen, fill_gen),
        (want.hash, want.len, want.max, want.meaning_gen, want_fill),
        "torn entry for {table:#x} ver {}",
        e.frame
    );
    assert!(
        e.tex
            .iter()
            .zip(want.tex.iter())
            .all(|(a, b)| (a.key, a.epoch, a.volatile) == (b.key, b.epoch, b.volatile)),
        "torn textures for {table:#x} ver {}",
        e.frame
    );
}

fn same_set(first: u64, n: usize) -> Vec<u64> {
    let set = set_index(first);
    (0u64..)
        .map(|k| first + k * 0x20)
        .filter(|&t| set_index(t) == set)
        .take(n)
        .collect()
}

fn same_shard(first: u64, shard_of: usize, n: usize) -> Vec<u64> {
    (0u64..)
        .map(|k| first + k * 0x20)
        .filter(|&t| shard(t) == shard_of)
        .take(n)
        .collect()
}

fn big(n: usize) -> Entry {
    entry_of(0x1000, 5, n).0
}

/// More tables than ways fight for one set while readers check every entry they get and refresh or drop what
/// they read: no read mixes two writes, and a stale home never breaks the entry that replaced it.
#[test]
fn reads_under_contention_are_never_torn() {
    let _serial = crate::test_serial::lock();
    clear();
    let tables = same_set(0x7e00_0000_0000, 7);
    let stop = AtomicBool::new(false);
    let seen = AtomicU64::new(0);
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        let writers: Vec<_> = (0..2u64)
            .map(|w| {
                let (tables, start) = (&tables, &start);
                s.spawn(move || {
                    start.wait();
                    for ver in 1..=6000u64 {
                        let t = tables[((ver + w * 3) % tables.len() as u64) as usize];
                        let (e, fg) = entry_of(
                            t,
                            ver + w * 1_000_000,
                            (ver % 9) as usize % (INLINE_TEX + 1),
                        );
                        put_with_fill(t, e, fg);
                    }
                })
            })
            .collect();
        for r in 0..2usize {
            let (tables, stop, seen, start) = (&tables, &stop, &seen, &start);
            s.spawn(move || {
                start.wait();
                let mut i = r;
                // Even a reader descheduled at the barrier must inspect a full set.
                while i < r + tables.len() || !stop.load(Relaxed) {
                    let t = tables[i % tables.len()];
                    i += 1;
                    if let Some((e, fg, home)) = get_with_fill(t) {
                        assert_whole(t, &e, fg);
                        seen.fetch_add(1, Relaxed);
                        match i % 3 {
                            0 => refresh(t, home, &e),
                            1 => remove(t, home),
                            _ => {}
                        }
                    }
                }
            });
        }
        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Relaxed);
    });
    assert!(seen.load(Relaxed) > 0, "the readers never caught an entry");
    for &t in &tables {
        if let Some((e, fg, _)) = get_with_fill(t) {
            assert_whole(t, &e, fg);
        }
    }
}

/// The slot array comes from zeroed pages: such a slot must read as empty in every field and work as a slot.
#[test]
fn zeroed_slots_are_empty_slots() {
    let z = zeroed_slots(256);
    let r = Slot::new();
    for s in z.iter().chain([&r]) {
        let all = [
            &s.table,
            &s.hash,
            &s.fill_gen,
            &s.meta,
            &s.meaning_gen,
            &s.frame,
        ];
        assert!(
            all.iter().all(|a| a.load(Relaxed) == 0)
                && s.tex.iter().all(|a| a.load(Relaxed) == 0)
                && s.tags.iter().all(|a| a.load(Relaxed) == tags::EMPTY)
                && s.seq.load(Relaxed) == 0
        );
    }
    assert_eq!(z.len(), 256);
    assert_eq!(
        std::ptr::from_ref(&z[1]) as usize - std::ptr::from_ref(&z[0]) as usize,
        std::mem::size_of::<Slot>()
    );
    assert_eq!(
        std::ptr::from_ref(&z[0]) as usize % 64,
        0,
        "cache-line aligned"
    );
    let (e, fg) = entry_of(0x7d00_0000_0020, 11, 5);
    let k = z[200].lock().expect("a zeroed slot locks");
    z[200].write(0x7d00_0000_0020, &e, fg);
    z[200].unlock(k);
    assert_eq!(
        (
            z[200].table.load(Relaxed),
            z[200].fill_gen.load(Relaxed),
            z[200].seq.load(Relaxed)
        ),
        (0x7d00_0000_0020, fg, 2)
    );
    assert!(z[200].lock().is_some() && z[201].lock().is_some());
}

/// A lock taken at a sequence the slot has moved past fails, so a stale `Home` changes nothing.
#[test]
fn a_stale_sequence_cannot_take_a_slot() {
    let z = zeroed_slots(256);
    let s = &z[0];
    let k = s.lock().unwrap();
    assert!(s.lock().is_none(), "held");
    assert!(
        !s.try_lock_at(k),
        "held, even for the sequence it was taken at"
    );
    s.unlock(k);
    assert!(!s.try_lock_at(k), "moved on");
    assert!(s.try_lock_at(k.wrapping_add(2)));
}

/// Putting a table again overwrites its own way: one copy, no eviction, however many empty ways remain.
#[test]
fn a_table_put_twice_keeps_one_way() {
    let _serial = crate::test_serial::lock();
    clear();
    let t = 0x7c00_0000_0040;
    let before = EVICTED.get();
    for ver in 1..=5u64 {
        let (e, fg) = entry_of(t, ver, 2);
        put_with_fill(t, e, fg);
    }
    assert_eq!(EVICTED.get(), before);
    let base = set_index(t) * WAYS;
    assert_eq!(
        slots()[base..base + WAYS]
            .iter()
            .filter(|s| s.table.load(Relaxed) == t)
            .count(),
        1
    );
    let (e, fg, _) = get_with_fill(t).unwrap();
    assert_whole(t, &e, fg);
    assert_eq!(e.frame, 5);
}

/// An entry moving between slot and map (its textures grow past a slot, then shrink) is found once, in its
/// newest form, and a removed map entry is gone.
#[test]
fn an_entry_moves_between_slot_and_map() {
    let _serial = crate::test_serial::lock();
    clear();
    let t = 0x7b00_0000_0020;
    for n in [2usize, INLINE_TEX + 3, 4, INLINE_TEX + 1] {
        let (e, fg) = entry_of(t, n as u64 + 100, n);
        put_with_fill(t, e, fg);
        let (e, fg, home) = get_with_fill(t).expect("stored");
        assert_whole(t, &e, fg);
        assert_eq!(e.tex.len(), n);
        assert_eq!(matches!(home, Home::Map), n > INLINE_TEX, "n={n}");
    }
    let (_, _, home) = get_with_fill(t).unwrap();
    remove(t, home);
    assert!(get_with_fill(t).is_none());
}

/// The shard counts follow the maps (insert, overwrite, remove, start over) and gate their locks.
#[test]
fn map_shard_counts_follow_the_maps() {
    let _serial = crate::test_serial::lock();
    clear();
    let len = |t: u64| SHARDS[shard(t)].len.load(Relaxed);
    let a = same_shard(0x7a00_0000_0020, 2, 2);
    let other = same_shard(0x7a10_0000_0020, 5, 3);
    assert_eq!((len(a[0]), len(other[0])), (0, 0));
    assert!(get_with_fill(a[0]).is_none(), "an empty shard has nothing");
    for &t in &a {
        put_with_fill(t, big(INLINE_TEX + 2), 9);
    }
    put_with_fill(a[0], big(INLINE_TEX + 4), 10);
    assert_eq!(
        (len(a[0]), len(other[0])),
        (2, 0),
        "an overwrite is not a second entry"
    );
    let hits = MAP_HITS.get();
    let (e, fg, home) = get_with_fill(a[0]).expect("in its shard");
    assert_eq!((e.tex.len(), fg), (INLINE_TEX + 4, 10));
    assert_eq!(MAP_HITS.get(), hits + 1);
    assert!(
        other.iter().all(|&t| get_with_fill(t).is_none()),
        "another shard's entries do not answer"
    );
    remove(a[0], home);
    assert_eq!(len(a[0]), 1);
    remove(a[0], home);
    assert_eq!(len(a[0]), 1, "removing twice counts once");
    assert!(get_with_fill(a[0]).is_none() && get_with_fill(a[1]).is_some());
    let fields = {
        let mut out = Vec::new();
        super::fields(&mut out);
        out
    };
    assert_eq!(
        fields
            .iter()
            .find(|(k, _)| k == "table_store.in_maps")
            .map(|f| f.1),
        Some(1)
    );
}

/// A shard that fills up starts over (counted), keeps its newest entry and a count that matches it.
#[test]
fn a_full_map_shard_starts_over() {
    let _serial = crate::test_serial::lock();
    clear();
    let tables = same_shard(0x7900_0000_0020, 6, MAP_MOST + 2);
    let cleared = MAP_CLEARED.get();
    for &t in &tables[..MAP_MOST] {
        put_with_fill(t, big(INLINE_TEX + 1), 1);
    }
    assert_eq!(SHARDS[6].len.load(Relaxed) as usize, MAP_MOST);
    assert_eq!(MAP_CLEARED.get(), cleared);
    put_with_fill(tables[MAP_MOST], big(INLINE_TEX + 1), 1);
    assert_eq!(MAP_CLEARED.get(), cleared + 1);
    assert_eq!(SHARDS[6].len.load(Relaxed), 1);
    assert!(get_with_fill(tables[0]).is_none() && get_with_fill(tables[MAP_MOST]).is_some());
    put_with_fill(tables[MAP_MOST + 1], big(INLINE_TEX + 1), 1);
    assert_eq!(SHARDS[6].len.load(Relaxed), 2);
}

/// With every way of a set holding a different table the next put takes the oldest frame, and a refreshed entry is
/// younger than one that was not.
#[test]
fn the_oldest_frame_is_evicted_and_refresh_makes_one_younger() {
    let _serial = crate::test_serial::lock();
    clear();
    let ts = same_set(0x7800_0000_0020, 6);
    let put_at = |t: u64, frame: u64| {
        let (mut e, fg) = entry_of(t, frame, 1);
        e.frame = frame;
        put_with_fill(t, e, fg);
    };
    for (&t, frame) in ts[..4].iter().zip([30u64, 10, 20, 40]) {
        put_at(t, frame);
    }
    let (mut e, _, home) = get_with_fill(ts[1]).unwrap();
    e.frame = 50;
    refresh(ts[1], home, &e);
    let before = EVICTED.get();
    put_at(ts[4], 60);
    assert_eq!(EVICTED.get(), before + 1);
    assert!(
        get_with_fill(ts[2]).is_none(),
        "frame 20 was the oldest after the refresh moved frame 10 to 50"
    );
    assert!(
        [ts[0], ts[1], ts[3], ts[4]]
            .iter()
            .all(|&x| get_with_fill(x).is_some())
    );
    put_at(ts[5], 60);
    assert!(get_with_fill(ts[0]).is_none(), "frame 30 is next");
}

/// The ghost remembers evicted tables once: a second ask is no longer a return, a table never inserted is not
/// one (a Bloom set may say yes to a stranger now and then, never no to an inserted table).
#[test]
fn the_ghost_counts_each_return_once() {
    let g = Ghost::new();
    let evicted: Vec<u64> = (0..500u64).map(|k| 0x7700_0000_0000 + k * 0x340).collect();
    let strangers: Vec<u64> = (0..500u64).map(|k| 0x6600_0000_0000 + k * 0x220).collect();
    for &t in &evicted {
        g.insert(t);
    }
    assert!(
        strangers.iter().filter(|&&t| g.take(t)).count() <= 2,
        "500 evictions in 2^25 bits"
    );
    assert!(
        evicted.iter().all(|&t| g.take(t)),
        "every evicted table is remembered"
    );
    assert!(
        evicted.iter().all(|&t| !g.take(t)),
        "and forgotten once it came back"
    );
    g.insert(evicted[0]);
    g.insert(evicted[0]);
    assert!(g.take(evicted[0]) && !g.take(evicted[0]));
}

/// The map filter says no only for a table no map holds: through a second insert of the same table, removes, and a
/// shard starting over.
#[test]
fn the_map_filter_never_hides_a_kept_table() {
    let _serial = crate::test_serial::lock();
    clear();
    let tables: Vec<u64> = (0..6_000u64).map(|k| 0x7400_0000_0000 + k * 0x340).collect();
    let put = |t: u64| {
        let (e, fg) = entry_of(t, 1, INLINE_TEX + 1);
        put_with_fill(t, e, fg);
    };
    for &t in &tables {
        put(t);
        put(t);
    }
    for &t in tables.iter().step_by(2) {
        remove(t, Home::Map);
        remove(t, Home::Map);
    }
    for (i, &t) in tables.iter().enumerate() {
        assert_eq!(get_with_fill(t).is_some(), i % 2 == 1, "table {i}");
    }
    for &t in tables.iter().skip(1).step_by(2) {
        remove(t, Home::Map);
    }
    assert!(tables.iter().all(|&t| maps::maybe(t).is_none()), "every count back to zero");
    let full = same_shard(0x7500_0000_0020, 3, MAP_MOST + 1);
    for &t in &full {
        put(t);
    }
    assert!(get_with_fill(full[MAP_MOST]).is_some());
    assert_eq!(SHARDS[3].len.load(Relaxed), 1);
    remove(full[MAP_MOST], Home::Map);
    assert!(full.iter().all(|&t| maps::maybe(t).is_none()), "starting over forgot the counts");
    clear();
}

/// ns per `get_with_fill` on `threads` threads over `tables`.
fn time_gets(tables: &[u64], threads: usize) -> f64 {
    const ROUNDS: usize = 20;
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                for _ in 0..ROUNDS {
                    for &table in tables.iter().skip(t).step_by(threads) {
                        std::hint::black_box(get_with_fill(table).map(|e| e.1));
                    }
                }
            });
        }
    });
    start.elapsed().as_nanos() as f64 * threads as f64 / (ROUNDS * tables.len()) as f64
}

/// A frame's look-ups with the map shards in use, as in a run (w245: 8106 entries in maps, 1.1M misses of the store
/// against 29k hits of a map).
#[test]
#[ignore = "timing: ns per store look-up, missed and hit, with entries in the map shards"]
fn bench_table_store_lookup() {
    let _serial = crate::test_serial::lock();
    clear();
    let at = |base: u64, k: u64| base + k * 0x340;
    let wide: Vec<u64> = (0..8_000u64).map(|k| at(0x7100_0000_0000, k)).collect();
    for &t in &wide {
        let (e, fg) = entry_of(t, 1, INLINE_TEX + 4);
        put_with_fill(t, e, fg);
    }
    let kept: Vec<u64> = (0..100_000u64).map(|k| at(0x7200_0000_0000, k)).collect();
    for &t in &kept {
        let (e, fg) = entry_of(t, 1, 2);
        put_with_fill(t, e, fg);
    }
    let absent: Vec<u64> = (0..100_000u64).map(|k| at(0x7300_0000_0000, k)).collect();
    for threads in [1usize, 5] {
        let mut best = [f64::MAX; 3];
        for _ in 0..7 {
            best[0] = best[0].min(time_gets(&absent, threads));
            best[1] = best[1].min(time_gets(&kept, threads));
            best[2] = best[2].min(time_gets(&wide, threads));
        }
        println!(
            "{threads} threads: miss {:6.1} ns | slot hit {:6.1} ns | map hit {:6.1} ns",
            best[0], best[1], best[2]
        );
    }
    clear();
}

/// `VICTORY_TABLE_STORE_SMALL`: the default 96 MiB array holds 35,000 tables without loss, and the 1.5 MiB small array
/// (`SMALL_LOG2 = 13`, 8,192 slots) keeps 4,000 narrow non-filled tables with < 3% loss (`s60-emit-slim-v2` used 2 slots).
#[test]
fn the_small_array_keeps_the_tables_the_big_one_held() {
    assert_eq!(std::mem::size_of::<Slot>(), 192);
    assert_eq!((1usize << SMALL_LOG2) * std::mem::size_of::<Slot>(), 1_572_864, "small array is 1.5 MiB");
    assert_eq!((1usize << 17) * std::mem::size_of::<Slot>() - (1usize << SMALL_LOG2) * std::mem::size_of::<Slot>(), 23_592_960, "saves 22.5 MiB vs old SMALL_LOG2=17");
    const BIG_TABLES: u64 = 35_000;
    const SMALL_TABLES: u64 = 4_000;
    let at = |n: u64| 0xf4_7000_0000 + n * 0x2_0000 % 0x260_0000 + n / 0x130 * 0x160;
    let big_arr = zeroed_slots(1 << DEFAULT_LOG2);
    for n in 0..BIG_TABLES {
        let (e, fill) = entry_of(at(n), n, 3);
        put_slot_aged(&big_arr, at(n), &e, fill, false, false);
    }
    let big_left = (0..BIG_TABLES)
        .filter(|&n| get_slot(&big_arr, at(n), false).inspect(|(e, fill, _)| assert_whole(at(n), e, *fill)).is_some())
        .count() as u64;
    let small_arr = zeroed_slots(1 << SMALL_LOG2);
    for n in 0..SMALL_TABLES {
        let (e, fill) = entry_of(at(n), n, 3);
        put_slot_aged(&small_arr, at(n), &e, fill, false, false);
    }
    let small_left = (0..SMALL_TABLES)
        .filter(|&n| get_slot(&small_arr, at(n), false).inspect(|(e, fill, _)| assert_whole(at(n), e, *fill)).is_some())
        .count() as u64;
    assert!(
        BIG_TABLES - big_left <= 5 && SMALL_TABLES - small_left < SMALL_TABLES * 3 / 100,
        "big={big_left}/{BIG_TABLES}, small={small_left}/{SMALL_TABLES}"
    );
}

/// `table_store.used` counts the slots that hold a table.
#[test]
fn used_counts_the_slots_that_hold_a_table() {
    let arr = zeroed_slots(1 << 8);
    let used = || FILLED.get() - EMPTIED.get();
    let before = used();
    for n in 0..2000u64 {
        let table = 0x1_0000 + n % 700 * 0x20;
        let (e, fill) = entry_of(table, n, 1);
        match n % 5 {
            0 => forget_slots(&arr, table, false),
            1 => {
                if let Some((_, _, Home::Slot(i, s1))) = get_slot(&arr, table, false) {
                    remove_slot(&arr, i, s1, false);
                }
            }
            _ => put_slot_aged(&arr, table, &e, fill, false, false),
        }
        assert_eq!(used() - before, arr.iter().filter(|s| s.table.load(Relaxed) != 0).count() as u64, "{n}");
    }
}
