//! The stamp memo's second level: one table every stamping thread reads and fills
//! (`VICTORY_STAMP_MEMO_SHARED`, on by default; `=0` leaves only the per-thread level).
//!
//! The per-thread memo ([`super`]) only knows a record its own thread stamped the whole way. A
//! record reaches a root table in two steps, though: the heap scan threads (`heap-scan-N`, never
//! memo readers) stamp what the title creates, and the five Subrender job threads then meet the
//! same record a second time, copied into a transient table, each in a memo of its own that has
//! never seen it. w92 (`miss_absent` 3.1M, 2.2M of them whole stamps on the job threads at 3.4 us
//! against 0.5 us for a hit; a texture record again once per frame per thread) is that.
//!
//! Every answer a memo entry gives is checked on the hit against global state (the record's entry
//! frees, the texture epochs, the dirty marks, the frame, the import generations), never against
//! the thread that made it, so an entry made on one thread is as good on another.
//!
//! Layout: `SETS` sets of two entries, every entry a seqlock over [`WORDS`] atomic words (relaxed
//! loads and stores, so no data race): a reader copies the words between two reads of the version
//! and takes the copy only when they agree and the version is even; a writer takes the version
//! odd with one CAS and skips the store when another writer holds it (a lost fill is only a later
//! whole stamp). Nothing here blocks.

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU64, Ordering, fence,
    Ordering::{Acquire, Relaxed, Release},
};

use super::Memo;

/// Words of one entry.
const WORDS: usize = 12;
/// Sets are `1 << LOG2_SETS` (default 2^16 sets of two: 131k records, 12.5 MiB).
const DEFAULT_LOG2: u32 = 16;

struct Entry {
    ver: AtomicU64,
    w: [AtomicU64; WORDS],
}

impl Entry {
    const fn new() -> Entry {
        Entry { ver: AtomicU64::new(0), w: [const { AtomicU64::new(0) }; WORDS] }
    }
}

struct Table {
    sets: Box<[[Entry; 2]]>,
    mask: usize,
}

fn log2_sets() -> u32 {
    std::env::var("VICTORY_STAMP_MEMO_SHARED_LOG2")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .map_or(DEFAULT_LOG2, |n| n.clamp(4, 22))
}

static TABLE_STORE: OnceLock<Table> = OnceLock::new();
static TABLE_PTR: std::sync::atomic::AtomicPtr<Table> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn table() -> &'static Table {
    let p = TABLE_PTR.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: `TABLE_STORE` lives forever and is initialized before `TABLE_PTR` is released.
        return unsafe { &*p };
    }
    init_table()
}

#[cold]
fn init_table() -> &'static Table {
    let t = TABLE_STORE.get_or_init(|| {
        let n = 1usize << log2_sets();
        let mut sets = Vec::with_capacity(n);
        sets.resize_with(n, || [Entry::new(), Entry::new()]);
        Table { sets: sets.into_boxed_slice(), mask: n - 1 }
    });
    TABLE_PTR.store((t as *const Table).cast_mut(), Ordering::Release);
    t
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO_SHARED").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether the shared level is used.
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = super::TEST_SHARED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

fn hash(key: [u32; 2]) -> u64 {
    (u64::from(key[0]) | u64::from(key[1]) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn index(t: &Table, h: u64) -> usize {
    (h >> 24) as usize & t.mask
}

fn key_word(key: [u32; 2]) -> u64 {
    u64::from(key[0]) | u64::from(key[1]) << 32
}

fn pack(m: &Memo) -> [u64; WORDS] {
    [
        key_word(m.words),
        m.target,
        m.dev,
        m.gens,
        u64::from(m.size) | u64::from(m.full) << 32,
        u64::from(m.word6) | u64::from(m.tex) << 32,
        u64::from(m.has_target) | u64::from(m.volatile) << 1 | u64::from(m.frees) << 32,
        m.keys[0] as u64,
        m.keys[1] as u64,
        u64::from(m.epochs[0]) | u64::from(m.epochs[1]) << 32,
        m.frame,
        m.owner_note,
    ]
}

fn unpack(w: &[u64; WORDS]) -> Memo {
    Memo {
        words: [w[0] as u32, (w[0] >> 32) as u32],
        target: w[1],
        dev: w[2],
        gens: w[3],
        tile: None,
        size: w[4] as u32,
        full: (w[4] >> 32) as u32,
        word6: w[5] as u32,
        tex: (w[5] >> 32) as u32,
        has_target: w[6] & 1 != 0,
        volatile: w[6] & 2 != 0,
        frees: (w[6] >> 32) as u32,
        keys: [w[7] as usize, w[8] as usize],
        epochs: [w[9] as u32, (w[9] >> 32) as u32],
        frame: w[10],
        owner_note: w[11],
    }
}

/// The entry for record `key`, if one is stored and a consistent copy of it can be read.
pub(super) fn get(key: [u32; 2]) -> Option<Memo> {
    let t = table();
    let set = &t.sets[index(t, hash(key))];
    let want = key_word(key);
    for e in set {
        if e.w[0].load(Relaxed) != want {
            continue;
        }
        let v1 = e.ver.load(Acquire);
        if v1 & 1 != 0 {
            continue;
        }
        let mut w = [0u64; WORDS];
        for (dst, src) in w.iter_mut().zip(&e.w) {
            *dst = src.load(Relaxed);
        }
        fence(Acquire);
        if e.ver.load(Relaxed) == v1 && w[0] == want {
            return Some(unpack(&w));
        }
    }
    None
}

/// Read-only check returning `true` when the shared entry for `key` already holds the same
/// refreshed `(frame, frees, epochs, dev, size, full)` values, letting callers skip the contended
/// `put` CAS + 12 atomic stores across job threads.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn matches_current(
    key: [u32; 2],
    frame: u64,
    frees: u32,
    epochs: [u32; 2],
    dev: u64,
    size: u32,
    full: u32,
) -> bool {
    let t = table();
    let set = &t.sets[index(t, hash(key))];
    let want = key_word(key);
    let want_sf = u64::from(size) | u64::from(full) << 32;
    let want_ep = u64::from(epochs[0]) | u64::from(epochs[1]) << 32;
    for e in set {
        if e.w[0].load(Relaxed) != want || e.w[10].load(Relaxed) != frame {
            continue;
        }
        let v1 = e.ver.load(Acquire);
        if v1 & 1 != 0 {
            continue;
        }
        let ok = e.w[0].load(Relaxed) == want
            && e.w[2].load(Relaxed) == dev
            && e.w[4].load(Relaxed) == want_sf
            && (e.w[6].load(Relaxed) >> 32) as u32 == frees
            && e.w[9].load(Relaxed) == want_ep
            && e.w[10].load(Relaxed) == frame;
        fence(Acquire);
        if e.ver.load(Relaxed) == v1 {
            return ok;
        }
    }
    false
}

/// Pulls in the set a record's entry lives in (a table scan asks for records the thread has not met).
#[inline]
pub(super) fn prefetch(key: [u32; 2]) {
    let t = table();
    let set = &t.sets[index(t, hash(key))];
    let p = std::ptr::from_ref(set).cast::<u8>();
    for k in 0..4 {
        super::prefetch::line(p.wrapping_add(k * 64));
    }
}

/// Stores `m` (the same record replaces itself; otherwise an empty way, else one picked by the
/// hash). A writer that finds the entry taken skips: the record is stamped whole next time.
pub(super) fn put(m: &Memo) {
    let t = table();
    let h = hash(m.words);
    let set = &t.sets[index(t, h)];
    let want = key_word(m.words);
    let way = if set[0].w[0].load(Relaxed) == want {
        0
    } else if set[1].w[0].load(Relaxed) == want {
        1
    } else if set[0].w[0].load(Relaxed) == 0 {
        0
    } else if set[1].w[0].load(Relaxed) == 0 {
        1
    } else {
        (h >> 23) as usize & 1
    };
    let e = &set[way];
    let v = e.ver.load(Relaxed);
    if v & 1 != 0 || e.ver.compare_exchange(v, v + 1, Acquire, Relaxed).is_err() {
        return;
    }
    for (dst, w) in e.w.iter().zip(pack(m)) {
        dst.store(w, Relaxed);
    }
    e.ver.store(v + 2, Release);
}

/// Empties the table (tests).
#[cfg(test)]
pub(super) fn clear() {
    for set in &table().sets {
        for e in set {
            let v = e.ver.load(Relaxed);
            e.ver.store(v + (v & 1) + 2, Release);
            for w in &e.w {
                w.store(0, Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memo(i: u32, frame: u64) -> Memo {
        Memo {
            words: [i, 0x4000_0000 | i],
            target: 0x1000 * u64::from(i),
            dev: 0xd000_0000_0000 + u64::from(i),
            gens: 7,
            tile: None,
            size: 64,
            full: 128,
            word6: 9,
            tex: 5,
            has_target: true,
            keys: [1 + i as usize, 3],
            volatile: i % 2 == 0,
            epochs: [4, 5],
            frame,
            owner_note: 0x70_0000_0000,
            frees: 3,
        }
    }

    #[test]
    fn shared_entries_cannot_reuse_a_threads_local_tile_proof() {
        let mut m = memo(77, 11);
        m.gens = u64::MAX;
        m.tile = Some(super::super::address::Tile::for_test());
        let back = unpack(&pack(&m));
        assert!(back.tile.is_none());
        assert_eq!(back.gens, u64::MAX);
    }

    fn same(a: &Memo, b: &Memo) -> bool {
        pack(a) == pack(b)
    }

    #[test]
    fn an_entry_survives_a_round_trip_and_the_same_record_replaces_itself() {
        let _serial = crate::test_serial::lock();
        clear();
        let m = memo(11, 5);
        assert!(get(m.words).is_none());
        put(&m);
        let back = get(m.words).expect("stored");
        assert!(same(&back, &m));
        assert_eq!((back.size, back.full, back.tex, back.volatile, back.frees), (64, 128, 5, false, 3));
        let newer = memo(11, 6);
        put(&newer);
        assert_eq!(get(m.words).expect("stored").frame, 6);
        clear();
    }

    #[test]
    fn a_set_keeps_two_records_and_drops_one_for_a_third() {
        let _serial = crate::test_serial::lock();
        clear();
        // Records of one set: search by hash.
        let t = table();
        let mut same_set = Vec::new();
        let mut i = 1u32;
        while same_set.len() < 3 {
            let m = memo(i, 1);
            if index(t, hash(m.words)) == 0 {
                same_set.push(m);
            }
            i += 1;
        }
        put(&same_set[0]);
        put(&same_set[1]);
        assert!(get(same_set[0].words).is_some() && get(same_set[1].words).is_some());
        put(&same_set[2]);
        let kept = same_set.iter().filter(|m| get(m.words).is_some()).count();
        assert_eq!(kept, 2, "two ways: the third displaced one");
        assert!(get(same_set[2].words).is_some());
        clear();
    }

    #[test]
    fn readers_never_see_a_torn_entry_while_writers_race() {
        let _serial = crate::test_serial::lock();
        clear();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let torn = AtomicU64::new(0);
        let reads = AtomicU64::new(0);
        let key = memo(77, 0).words;
        std::thread::scope(|s| {
            for w in 0..3u64 {
                let stop = &stop;
                s.spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Relaxed) {
                        // Every word of one write carries `n`, so a mix of two writes shows.
                        let mut m = memo(77, w * 1_000_000 + n);
                        m.dev = m.frame;
                        m.owner_note = m.frame;
                        m.gens = m.frame;
                        put(&m);
                        n += 1;
                    }
                });
            }
            for _ in 0..2 {
                s.spawn(|| {
                    while !stop.load(Relaxed) {
                        if let Some(m) = get(key) {
                            reads.fetch_add(1, Relaxed);
                            if m.dev != m.frame || m.owner_note != m.frame || m.gens != m.frame {
                                torn.fetch_add(1, Relaxed);
                            }
                        }
                    }
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            stop.store(true, Relaxed);
        });
        assert_eq!(torn.load(Relaxed), 0, "{} reads", reads.load(Relaxed));
        assert!(reads.load(Relaxed) > 0);
        clear();
    }
}
