//! The three checks answer alike, and as the renderer's rules say.

use super::*;

/// A table slot at the alignment the title's tables have.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub(super) struct Slot(pub [u32; 8]);

pub(super) fn bytes(table: &[Slot]) -> &[u8] {
    // SAFETY: a `Slot` is 32 plain bytes without padding.
    unsafe { std::slice::from_raw_parts(table.as_ptr().cast(), size_of_val(table)) }
}

/// SplitMix64: the same inputs in every run.
pub(super) struct Rng(pub u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A record slot: half name a table entry (kind 0), the rest a view of their own. Words 3.. are noise no check may read.
pub(super) fn record(rng: &mut Rng) -> Slot {
    let a = rng.next();
    let kind = if rng.below(2) == 0 { 0 } else { 1 + rng.below(3) as u32 };
    let noise = rng.next() as u32;
    Slot([VIEW_TAG, a as u32 % FREES_LEN as u32, kind << 30 | (a >> 40) as u32, noise, !noise, noise ^ 7, 1, noise])
}

pub(super) fn free_counts(rng: &mut Rng) -> Box<[u32; FREES_LEN]> {
    let counts: Vec<u32> = (0..FREES_LEN).map(|_| rng.next() as u32 % 100).collect();
    counts.try_into().expect("the length")
}

pub(super) fn ranges(rng: &mut Rng, n: usize) -> Vec<(u64, u64)> {
    (0..n).map(|_| (rng.next() >> 16, rng.next() >> 40)).collect()
}

struct Kept {
    live: LiveTail,
    flat: FlatTail,
}

impl Kept {
    fn learn(table: &[u8], counts: &[u32; FREES_LEN], ranges: &[(u64, u64)]) -> Self {
        let (words, frees) = learn(table, counts);
        let mut kept = Self { live: LiveTail::default(), flat: FlatTail::default() };
        kept.live.fill(&words, &frees, ranges);
        kept.flat.fill(&words, &frees, ranges);
        kept
    }

    /// The answer all three give.
    fn verdict(&self, table: &[u8], counts: &[u32; FREES_LEN]) -> Verdict {
        let want = self.live.verify(table, counts);
        assert_eq!(self.flat.verify_rust(table, counts), want, "Rust, {} slots", table.len() / SLOT);
        assert_eq!(self.flat.verify_blood(table, counts), Some(want), "Blood, {} slots", table.len() / SLOT);
        want
    }
}

#[test]
fn every_length_hits_and_every_change_of_a_record_is_seen() {
    let mut rng = Rng(1);
    let counts = free_counts(&mut rng);
    for n in (0..=40).chain([63, 64, 65, 239, 240]) {
        let mut table: Vec<Slot> = (0..n).map(|_| record(&mut rng)).collect();
        let kept = Kept::learn(bytes(&table), &counts, &[]);
        assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Hit);
        for i in 0..n {
            for word in 0..8 {
                let old = table[i];
                table[i].0[word] ^= 1 << rng.below(32);
                let want = if word < 3 { Verdict::Differs } else { Verdict::Hit };
                assert_eq!(kept.verdict(bytes(&table), &counts), want, "slot {i} of {n}, word {word}");
                table[i] = old;
            }
        }
        // One record more, one fewer.
        table.push(record(&mut rng));
        assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Differs);
        table.truncate(n.saturating_sub(1));
        assert_eq!(kept.verdict(bytes(&table), &counts), if n == 0 { Verdict::Hit } else { Verdict::Differs });
    }
}

#[test]
fn zero_slots_are_passed_over_and_a_foreign_slot_ends_the_table() {
    let mut rng = Rng(2);
    let counts = free_counts(&mut rng);
    let records: Vec<Slot> = (0..9).map(|_| record(&mut rng)).collect();
    let kept = Kept::learn(bytes(&records), &counts, &[]);
    let zero = Slot([0, 0, 0, 5, 6, 7, 8, 9]);
    for at in 0..=9 {
        for zeros in 1..=9 {
            let mut table = records.clone();
            table.splice(at..at, std::iter::repeat_n(zero, zeros));
            assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Hit, "{zeros} zero slots at {at}");
        }
        // No tag: each of the three words alone makes the slot foreign.
        for word in 0..3 {
            let mut foreign = Slot::default();
            foreign.0[word] = 1;
            let mut table = records.clone();
            table.insert(at, foreign);
            let want = if at == 9 { Verdict::Hit } else { Verdict::Differs };
            assert_eq!(kept.verdict(bytes(&table), &counts), want, "foreign word {word} at {at}");
        }
    }
    // What lies past the end of the table is not looked at.
    let mut table = records.clone();
    table.push(Slot([1; 8]));
    table.push(record(&mut rng));
    assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Hit);
}

#[test]
fn a_freed_entry_makes_the_tail_stale_and_an_unnamed_one_does_not() {
    let mut rng = Rng(3);
    let mut counts = free_counts(&mut rng);
    let table: Vec<Slot> = (0..50).map(|_| record(&mut rng)).collect();
    let kept = Kept::learn(bytes(&table), &counts, &[]);
    let (_, frees) = learn(bytes(&table), &counts);
    assert!(frees.len() > 10);
    for &(i, _) in &frees {
        counts[i as usize] += 1;
        assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Stale);
        counts[i as usize] -= 1;
    }
    let unnamed = (0..FREES_LEN as u32).find(|i| frees.iter().all(|f| f.0 != *i)).expect("one");
    counts[unnamed as usize] += 1;
    assert_eq!(kept.verdict(bytes(&table), &counts), Verdict::Hit);
    // A record that differs is told first, as the renderer reads the records first.
    counts[frees[0].0 as usize] += 1;
    assert_eq!(kept.verdict(bytes(&table[1..]), &counts), Verdict::Differs);
}

#[test]
fn random_tables_get_the_same_answer_at_any_alignment() {
    let mut rng = Rng(4);
    let mut counts = free_counts(&mut rng);
    let mut seen = [0usize; 3];
    let mut kept = Kept { live: LiveTail::default(), flat: FlatTail::default() };
    for _ in 0..20_000 {
        let n = rng.below(48);
        let mut table: Vec<Slot> = (0..n)
            .map(|_| match rng.below(12) {
                0 => Slot::default(),
                _ => record(&mut rng),
            })
            .collect();
        if n > 0 && rng.below(4) == 0 {
            table[rng.below(n)] = Slot([rng.below(2) as u32; 8]);
        }
        let shift = rng.below(33);
        let mut raw = vec![0xa5u8; shift];
        raw.extend_from_slice(bytes(&table));
        let (words, frees) = learn(&raw[shift..], &counts);
        let ranges = {
            let n = rng.below(5);
            ranges(&mut rng, n)
        };
        // Refilled, so a shorter answer follows a longer one in the same block.
        kept.live.fill(&words, &frees, &ranges);
        kept.flat.fill(&words, &frees, &ranges);
        assert_eq!(kept.verdict(&raw[shift..], &counts), Verdict::Hit);
        let (mut a, mut b) = (vec![(1, 2)], vec![(1, 2)]);
        kept.live.append(&mut a);
        kept.flat.append(&mut b);
        assert_eq!(a, b);
        assert_eq!(a[1..], ranges);

        for _ in 0..rng.below(3) {
            if n > 0 {
                raw[shift + rng.below(n * SLOT)] ^= 1 << rng.below(8);
            }
        }
        if !frees.is_empty() && rng.below(3) == 0 {
            counts[frees[rng.below(frees.len())].0 as usize] += 1;
        }
        seen[kept.verdict(&raw[shift..], &counts) as usize] += 1;
    }
    assert!(seen.iter().all(|&n| n > 500), "hit, differs, stale: {seen:?}");
}

#[test]
fn lengths_the_kernel_cannot_take_are_refused() {
    let mut rng = Rng(5);
    let counts = free_counts(&mut rng);
    assert_eq!(FlatTail::default().verify_blood(&[], &counts), None);
    let mut tail = FlatTail::default();
    tail.fill(&[], &[], &[]);
    assert_eq!(tail.verify_blood(&[], &counts), Some(Verdict::Hit));
    let long = vec![Slot::default(); MAX_SLOTS + 1];
    assert_eq!(tail.verify_blood(bytes(&long), &counts), None);
    assert_eq!(tail.verify_blood(bytes(&long[1..]), &counts), Some(Verdict::Hit));
    // A record without the padding behind it, and a table of free counts cut short.
    let kept = [0u8; 16];
    for (kept_len, counts_len) in [(15, FREES_LEN), (0, FREES_LEN), (16, 1)] {
        // SAFETY: the pointers are live for the lengths given.
        let verdict = unsafe {
            victory_blood_taint_tail_verify(kept.as_ptr(), 0, kept.as_ptr(), kept_len, 1, counts.as_ptr(), 0, counts.as_ptr(), counts_len)
        };
        assert_eq!(verdict, 3);
    }
}
