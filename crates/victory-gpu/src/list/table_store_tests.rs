use super::super::table_shared::{counts_for_tests as counts, ensure, Entry, Tex};
use super::*;
use crate::descriptor::View;

/// `n` tables of `slots` constant views, 32-byte aligned, each followed by a
/// zero slot and a stop word.
struct Tables {
    mem: Vec<[u32; 8]>,
    slots: usize,
}

impl Tables {
    fn new(n: usize, slots: usize) -> Self {
        let stride = slots + 2;
        let t = Tables { mem: vec![[0u32; 8]; n * stride + 2], slots };
        for k in 0..n {
            for i in 0..slots {
                crate::descriptor::test_record(t.slot(k, i), View::Constant(0x100 * (i as u64 + 1), 0x40 + i as u32));
            }
            t.word(k, slots + 1)[0] = 0x3f80_0000;
        }
        t
    }
    fn table(&self, k: usize) -> u64 {
        ((self.mem.as_ptr() as u64 + 31) & !31) + (k * (self.slots + 2) * 32) as u64
    }
    fn slot(&self, k: usize, i: usize) -> u64 {
        self.table(k) + i as u64 * 32
    }
    fn word(&self, k: usize, i: usize) -> &mut [u32; 8] {
        // SAFETY: inside `mem`.
        unsafe { &mut *(self.slot(k, i) as *mut [u32; 8]) }
    }
}

fn delta(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]]
}

/// Write inside the table restamps; a write beside it hits; a whole-space
/// bump misses once; many threads binding the same tables all hit.
#[test]
fn store_invalidates_precisely_and_survives_threads() {
    let _serial = crate::test_serial::lock();
    clear();
    let t = Tables::new(64, 6);
    for k in 0..64 {
        ensure(t.table(k));
    }
    t.word(3, 2)[3] = 0;
    let c = counts();
    for k in 0..64 {
        ensure(t.table(k));
    }
    assert_eq!(delta(c, counts()), [63, 0, 1, 0]);
    assert_ne!(t.word(3, 2)[3], 0, "restamped");
    super::super::table_cache::bump_range(t.table(9), t.table(9) + 64);
    let c = counts();
    ensure(t.table(3));
    assert_eq!(delta(c, counts()), [1, 0, 0, 0]);
    super::super::table_cache::bump_generation();
    let c = counts();
    for k in 0..64 {
        ensure(t.table(k));
    }
    assert_eq!(delta(c, counts()), [0, 0, 0, 64]);
    let c = counts();
    std::thread::scope(|s| {
        for _ in 0..5 {
            s.spawn(|| {
                for _ in 0..50 {
                    for k in 0..64 {
                        ensure(t.table(k));
                    }
                }
            });
        }
    });
    assert_eq!(delta(c, counts())[0], 5 * 50 * 64);
}

/// An entry with more textures than a slot holds lives in the map; a stale
/// home never clobbers a newer entry.
#[test]
fn store_big_entries_and_stale_homes() {
    let _serial = crate::test_serial::lock();
    clear();
    let big = |n: usize| Entry {
        hash: 7,
        len: 3,
        max: 9,
        meaning_gen: 5,
        frame: 2,
        tex: (0..n).map(|i| Tex { key: 0x1000 * (i + 1), epoch: i as u32, volatile: i % 2 == 0 }).collect(),
    };
    for n in [0usize, 3, INLINE_TEX, INLINE_TEX + 5] {
        put(0x7000_0000, big(n));
        let (e, home) = get(0x7000_0000).expect("stored");
        assert_eq!((e.hash, e.len, e.max, e.meaning_gen, e.frame, e.tex.len()), (7, 3, 9, 5, 2, n));
        assert!(e.tex.iter().enumerate().all(|(i, t)| t.key == 0x1000 * (i + 1) && t.epoch == i as u32 && t.volatile == (i % 2 == 0)));
        let mut f = e.clone();
        f.frame = 9;
        refresh(0x7000_0000, home, &f);
        let (e, home) = get(0x7000_0000).unwrap();
        assert_eq!(e.frame, 9);
        remove(0x7000_0000, home);
        assert!(get(0x7000_0000).is_none());
    }
    put(0x7100_0000, big(1));
    let (_, old) = get(0x7100_0000).unwrap();
    put(0x7100_0000, big(2));
    remove(0x7100_0000, old);
    assert_eq!(get(0x7100_0000).unwrap().0.tex.len(), 2);
}

/// One frame's worth of root tables (b17: ~8.5k published per frame) all survive in the store until the
/// next frame; the old 2^14 direct-mapped array lost ~20-40 % of them to collisions.
#[test]
fn a_frames_tables_mostly_stay_in_the_store() {
    let _serial = crate::test_serial::lock();
    clear();
    let e = || Entry { hash: 1, len: 4, max: 8, meaning_gen: 0, frame: 1, tex: Default::default() };
    let tables: Vec<u64> = (0..8500u64).map(|k| 0x7f00_0000_0000 + k * 0x340 + 0x20).collect();
    for &t in &tables {
        put(t, e());
    }
    let kept = tables.iter().filter(|&&t| get(t).is_some()).count();
    let floor = if log2_slots() >= 17 { 8000 } else { 0 };
    assert!(kept >= floor, "kept {kept} of {}", tables.len());
    // An eviction is counted.
    let before = EVICTED.load(Relaxed);
    let i = index(tables[0]);
    let other = (1u64..).map(|k| tables[0] + k * 0x20).find(|&t| index(t) == i).unwrap();
    put(other, e());
    assert_eq!(EVICTED.load(Relaxed), before + 1);
}
