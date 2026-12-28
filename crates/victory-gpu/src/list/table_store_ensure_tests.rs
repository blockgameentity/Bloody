//! The store under `table_shared::ensure`, big entries, stale homes and eviction.

use super::super::table_shared::{counts_for_tests as counts, ensure, Entry, Tex};
use super::*;
use crate::descriptor::View;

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
    #[allow(clippy::mut_from_ref)]
    fn word(&self, k: usize, i: usize) -> &mut [u32; 8] {
        unsafe { &mut *(self.slot(k, i) as *mut [u32; 8]) }
    }
}

fn delta(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]]
}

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
        tex: (0..n).map(|i| Tex::new(0x1000 * (i + 1), i as u32, i % 2 == 0)).collect(),
    };
    for n in [0usize, 3, INLINE_TEX, INLINE_TEX + 5] {
        put_with_fill(0x7000_0000, big(n), 42);
        let (e, fg, home) = get_with_fill(0x7000_0000).expect("stored");
        assert_eq!((e.hash, e.len, e.max, e.meaning_gen, e.frame, e.tex.len(), fg), (7, 3, 9, 5, 2, n, 42));
        let mut f = e.clone();
        f.frame = 9;
        refresh(0x7000_0000, home, &f);
        let (e, _, home) = get_with_fill(0x7000_0000).unwrap();
        assert_eq!(e.frame, 9);
        remove(0x7000_0000, home);
        assert!(get_with_fill(0x7000_0000).is_none());
    }
    put(0x7100_0000, big(1));
    let (_, old) = get(0x7100_0000).unwrap();
    put(0x7100_0000, big(2));
    remove(0x7100_0000, old);
    assert_eq!(get(0x7100_0000).unwrap().0.tex.len(), 2);
}

#[test]
fn four_way_sets_absorb_collisions_and_evict_oldest_fifth() {
    let _serial = crate::test_serial::lock();
    clear();
    let entry = |frame| Entry { hash: 1, len: 4, max: 8, meaning_gen: 0, frame, tex: Default::default() };
    let n = ((1usize << log2_slots()) / 2).min(8500);
    let tables: Vec<u64> = (0..n as u64).map(|k| 0x7f00_0000_0000 + k * 0x340 + 0x20).collect();
    for &t in &tables {
        put(t, entry(1));
    }
    let kept = tables.iter().filter(|&&t| get(t).is_some()).count();
    assert!(kept >= n * 99 / 100, "4-way kept {kept} of {}", tables.len());
    clear();
    let target_set = set_index(0x7f10_0000_0000);
    let colliding: Vec<u64> = (0u64..).map(|k| 0x7f10_0000_0000 + k * 0x20).filter(|&t| set_index(t) == target_set).take(5).collect();
    let before = EVICTED.get();
    for (idx, &t) in colliding[..4].iter().enumerate() {
        put(t, entry(10 + idx as u64));
    }
    assert_eq!(EVICTED.get(), before, "4 colliding entries fit in one 4-way set without eviction");
    assert!(colliding[..4].iter().all(|&t| get(t).is_some()));
    // 5th colliding key evicts the oldest-frame entry (colliding[0] with frame=10).
    put(colliding[4], entry(20));
    assert_eq!(EVICTED.get(), before + 1);
    assert!(get(colliding[0]).is_none());
    assert!(colliding[1..].iter().all(|&t| get(t).is_some()));
}
