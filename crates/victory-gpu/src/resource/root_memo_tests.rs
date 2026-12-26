use super::*;
use crate::resource::{NO_IMPORT_TEST, device_address_of, hold_import, mirrors_write, resolve_roots_into, retire_imports};
use smallvec::SmallVec;

const TAG: Tag = Tag { mirrors: 2, imports: 5, tiles: 4, tiles_on: true, tiles_ro: false };

#[test]
fn a_word_is_kept_only_while_every_table_is_unchanged_and_settled() {
    let changes: [fn(&mut Tag); 5] = [
        |t| t.mirrors += 2,
        |t| t.imports += 1,
        |t| t.tiles += 2,
        |t| t.tiles_on = false,
        |t| t.tiles_ro = true,
    ];
    for change in changes {
        let m = Memo::new();
        m.settle(TAG);
        m.keep(3, 0x1000, true, 0xd000);
        m.settle(TAG);
        assert_eq!(m.find(3, 0x1000), Some((true, 0xd000)));
        assert_eq!(m.find(4, 0x1000), None);
        assert_eq!(m.find(3, 0x1008), None);
        let mut other = TAG;
        change(&mut other);
        m.settle(other);
        assert_eq!(m.find(3, 0x1000), None, "{other:?}");
        // Nor does it come back with the old numbers: another word may have been true in between.
        m.settle(TAG);
        assert_eq!(m.find(3, 0x1000), None);
    }
    for odd in [Tag { mirrors: 3, ..TAG }, Tag { tiles: 5, ..TAG }] {
        let m = Memo::new();
        m.settle(odd);
        m.keep(3, 0x1000, false, 0xd000);
        assert_eq!(m.find(3, 0x1000), None, "a table is being written: {odd:?}");
    }
}

#[test]
fn two_addresses_a_slot_and_never_an_unmapped_one() {
    let m = Memo::new();
    m.settle(TAG);
    m.keep(0, 0x1000, false, 0xd000);
    m.keep(0, 0x2000, false, 0xe000);
    assert_eq!(m.find(0, 0x1000), Some((false, 0xd000)));
    assert_eq!(m.find(0, 0x2000), Some((false, 0xe000)));
    m.keep(0, 0x3000, false, 0xf000);
    assert_eq!(m.find(0, 0x1000), None);
    m.keep(1, 0x4000, false, 0x4000);
    assert_eq!(m.find(1, 0x4000), None, "its import is asked for again");
    m.keep(64, 0x1000, false, 0xd000);
    assert_eq!(m.find(64, 0x1000), None);
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Random root sets between random changes of the imports, the mirrored heaps and a view record: the words with reuse are those of a full resolve.
/// (Tiles are off without a device; their generation is the first test's.)
#[test]
fn reused_words_equal_a_full_resolve_over_a_random_sequence() {
    let _serial = crate::test_serial::lock();
    let no_import = NO_IMPORT_TEST.with(|n| n.replace(true));
    const RANGE: u64 = 1 << 20;
    const RANGES: u64 = 6;
    let mem = vec![0u64; ((RANGES + 1) * RANGE / 8) as usize];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    let at = |i: u64| base + i * RANGE;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut next_dev = 0xd100_0000_0000u64;
    let mut dev = || {
        next_dev += 4 * RANGE;
        next_dev
    };
    for i in 0..RANGES - 1 {
        hold_import(at(i), RANGE / 2, 100 + i, dev());
    }
    let mut mirrored = [false; RANGES as usize];
    // A render target record: the argument stays, what it names changes and no generation says so.
    let record = 0x7000_0000_0000u64;
    let mut named = at(0) + 0x40;
    let mut roots: Vec<(u32, u64)> = (0..8).map(|s| (s, at(u64::from(s) % RANGES) + 0x100)).collect();
    roots[7].1 = record;
    let mut before: Vec<(u32, u64, u64)> = Vec::new();
    let mut would_be_stale = 0;
    TEST_REUSED.with(|c| c.set(0));
    for step in 0..3000 {
        let i = rng.below(RANGES);
        match rng.below(40) {
            0 => {
                retire_imports(at(i), at(i) + RANGE / 2);
            }
            1 | 2 => hold_import(at(i), RANGE / 2, 200 + step, dev()),
            3 => {
                let r = at(i)..at(i) + RANGE / 2;
                let mut all = mirrors_write(r.start, r.end);
                if mirrored[i as usize] {
                    all.remove(r);
                } else {
                    all.insert(r, (999, dev()));
                }
                mirrored[i as usize] ^= true;
            }
            4 => named = at(i) + 0x40,
            _ => {}
        }
        // Most flushes change one argument.
        let slot = rng.below(7) as usize;
        roots[slot].1 = at(rng.below(RANGES)) + rng.below(16) * 256;
        let content_of = |a: u64| if a == record { named } else { a };
        let resolve = |on: bool| {
            TEST.with(|t| t.set(Some(on)));
            let mut out = SmallVec::new();
            resolve_roots_into(&roots, content_of, &mut out);
            out.to_vec()
        };
        let reused = resolve(true);
        let full = resolve(false);
        let tables: Vec<_> = roots.iter().map(|&(s, a)| (s, device_address_of(content_of(a)))).collect();
        assert_eq!(reused, full, "step {step}");
        assert_eq!(reused, tables, "step {step}");
        let now: Vec<_> = roots.iter().zip(&tables).map(|(&(s, a), &(_, d))| (s, a, d)).collect();
        would_be_stale += now.iter().zip(&before).filter(|(n, b)| n.1 == b.1 && n.2 != b.2).count();
        before = now;
    }
    TEST.with(|t| t.set(None));
    let reused = TEST_REUSED.with(Cell::get);
    assert!(reused > 8_000, "most words are reused: {reused} of 24000");
    assert!(would_be_stale > 100, "the changes hit unchanged arguments: {would_be_stale}");
    for i in 0..RANGES {
        mirrors_write(at(i), at(i) + RANGE / 2).remove(at(i)..at(i) + RANGE / 2);
        retire_imports(at(i), at(i) + RANGE / 2);
    }
    NO_IMPORT_TEST.with(|n| n.set(no_import));
    drop(mem);
}
