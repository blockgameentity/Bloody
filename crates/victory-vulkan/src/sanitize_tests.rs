//! The host table's tests: every rule the shader's bounded scan rests on, and
//! the one invariant it shares with the emitter.

use crate::sanitize::{
    self, COUNT_AT, COUNTER_AT, ENTRY_BYTES, HOT_AT, HOT_ENTRIES, ImportTable, MAX_ENTRIES, Range,
    TABLE_WORDS,
};

/// Sorted by base, no two ranges overlapping, and none touching either.
fn assert_maximal(table: &ImportTable) {
    assert!(
        table.len() <= MAX_ENTRIES,
        "more entries than the scan reads"
    );
    for pair in table.ranges().windows(2) {
        assert!(
            pair[0].end() < pair[1].base(),
            "{}..{} and {}..{} are not merged",
            pair[0].base(),
            pair[0].end(),
            pair[1].base(),
            pair[1].end()
        );
    }
    for r in table.ranges() {
        assert!(r.span() > 0, "an empty range is not a range");
    }
}

fn table(ranges: &[(u64, u64)]) -> ImportTable {
    let t = ImportTable::of(ranges.iter().copied());
    assert_maximal(&t);
    t
}

#[test]
fn an_empty_table_admits_nothing() {
    let t = ImportTable::new();
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
    assert_eq!(t.dropped(), 0);
    assert_eq!(t.find(0), None);
    assert_eq!(t.find(u64::MAX), None);
    assert!(!t.contains(0, 1));
    assert!(!t.contains(0x1000, 4));
    assert!(!t.contains(0, u64::MAX));
    // An empty table still encodes: eight zero entries and a count of zero.
    let words = t.words();
    assert!(words[..COUNT_AT / 4].iter().all(|w| *w == 0));
    assert_eq!(words[COUNT_AT / 4], 0);
    assert_eq!(words[COUNTER_AT / 4], 0);
}

#[test]
fn overlapping_and_adjacent_ranges_merge_in_any_order() {
    // Overlap, high first.
    let t = table(&[(0x1080, 0x100), (0x1000, 0x100)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x180).unwrap());
    // Adjacency is overlap: an access across the join is one extent's.
    let t = table(&[(0x1100, 0x100), (0x1000, 0x100)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x200).unwrap());
    assert!(t.contains(0x10fc, 8), "a dword across the merged join");
    // Duplicates are one range, not two.
    let t = table(&[(0x1000, 0x100), (0x1000, 0x100)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x100).unwrap());
    // A range swallowing neighbours leaves one.
    let t = table(&[(0, 0x10), (0x100, 0x10), (0x200, 0x10), (0x8, 0x200)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0, 0x210).unwrap());
}

#[test]
fn the_ranges_come_out_in_address_order_whatever_the_input() {
    let t = table(&[(0x9000, 0x10), (0x1000, 0x10), (0x5000, 0x10)]);
    assert_eq!(
        t.ranges().iter().map(|r| r.base()).collect::<Vec<_>>(),
        vec![0x1000, 0x5000, 0x9000]
    );
}

#[test]
fn a_hit_is_inside_a_range_and_a_miss_is_not() {
    let t = table(&[(0x1000, 0x100), (0x2000, 0x100)]);
    assert!(t.contains(0x1000, 4), "the first byte");
    assert!(t.contains(0x10fc, 4), "the last dword");
    assert!(t.contains(0x1000, 0x100), "exactly the range");
    assert!(t.contains(0x2040, 8), "the second range");
    assert_eq!(t.find(0x10ff).map(|r| r.base()), Some(0x1000));
    // A miss: the gap between them holds nothing, and neither does the
    // address half a dword past the end.
    assert!(!t.contains(0x1100, 4));
    assert!(!t.contains(0x1fff, 4));
    assert!(!t.contains(0x1080, 0x100), "overlong");
    assert!(!t.contains(0xffc, 4));
    assert_eq!(t.find(0x1800), None);
    assert_eq!(t.find(0x1000), Some(Range::new(0x1000, 0x100).unwrap()));
}

#[test]
fn a_range_that_ends_exactly_at_the_address_does_not_hold_it() {
    let t = table(&[(0x1000, 0x100)]);
    // `0x1100` is one past the last byte, so both a read there and one that
    // reaches back into the range are refused: the range is half-open.
    assert!(!t.contains(0x1100, 1));
    assert!(!t.contains(0x10ff, 2));
    assert!(!t.contains(0x10fc, 8));
    assert_eq!(t.find(0x1100), None);
    assert!(t.contains(0x10ff, 1), "the last byte is inside it");
    assert_eq!(t.ranges()[0].end(), 0x1100);
}

#[test]
fn an_address_past_every_range_is_refused() {
    let t = table(&[(0x1000, 0x100), (0x2000, 0x100)]);
    assert!(
        !t.contains(0x2100, 1),
        "one past the last byte of the last range"
    );
    assert!(!t.contains(0x3000, 4));
    assert!(!t.contains(u64::MAX, 1));
    assert!(!t.contains(u64::MAX - 1, 2), "an access whose end wraps");
    assert_eq!(t.find(0x4000), None);
    assert_eq!(t.find(u64::MAX), None);
    // An access of no bytes names no range.
    assert!(!t.contains(0x1000, 0));
}

#[test]
fn ranges_that_name_nothing_are_ignored() {
    let t = table(&[(0x1000, 0), (u64::MAX, 2), (u64::MAX, u64::MAX)]);
    assert!(t.is_empty());
    assert!(!t.contains(0x1000, 4));
    let t = table(&[(0x1000, 0x10), (u64::MAX - 0x10, 0x20)]);
    assert_eq!(t.len(), 1, "the wrapping range was dropped");
}

#[test]
fn a_range_at_zero_is_an_ordinary_range() {
    let t = table(&[(0, 0x1000)]);
    assert!(t.contains(0, 4));
    assert_eq!(t.find(0).map(|r| r.base()), Some(0));
    assert_eq!(t.find(0x1000), None);
}

#[test]
fn the_table_keeps_the_widest_ranges_when_there_are_too_many() {
    // MAX_ENTRIES + 2 disjoint ranges: the two widest are kept, the narrowest
    // two dropped. With the table at 64, a full world load's chunk imports fit
    // without dropping anything, so this is the overflow path only.
    let mut ranges: Vec<(u64, u64)> = (0..MAX_ENTRIES as u64)
        .map(|i| (0x1000 * (i + 1), 10))
        .collect();
    ranges.push((0x9000_0000, 0x100));
    ranges.push((0xa000_0000, 0x100));
    let t = table(&ranges);
    assert_eq!(t.len(), MAX_ENTRIES);
    assert_eq!(t.dropped(), 2);
    assert!(t.contains(0x9000_0000, 0x100), "a wide range was kept");
    assert!(t.contains(0xa000_0000, 0x100), "a wide range was kept");
    // Exactly MAX_ENTRIES merged ranges is not a truncation.
    let exact: Vec<(u64, u64)> = (0..MAX_ENTRIES as u64)
        .map(|i| (0x1000 * (i + 1), 4))
        .collect();
    let t = table(&exact);
    assert_eq!((t.len(), t.dropped()), (MAX_ENTRIES, 0));
}

#[test]
fn the_encoder_writes_the_entries_then_the_count_and_a_zero_counter() {
    let t = table(&[(0x7f00_1234_5678_9abc, 0x2000_0030), (0x1000, 0x100)]);
    let words = t.words();
    assert_eq!(words.len(), TABLE_WORDS);
    // Address order: the low range is entry 0, low dword first.
    assert_eq!(words[0], 0x1000);
    assert_eq!(words[1], 0);
    assert_eq!(words[2], 0x100);
    assert_eq!(words[3], 0);
    assert_eq!(words[4], 0x5678_9abc);
    assert_eq!(words[5], 0x7f00_1234);
    assert_eq!(words[6], 0x2000_0030);
    assert_eq!(words[7], 0);
    // The unused entries are zero, so the scan's `count > i` is the only
    // thing that keeps them out of the answer.
    assert!(words[8..COUNT_AT / 4].iter().all(|w| *w == 0));
    assert_eq!(words[COUNT_AT / 4], 2, "the entry count");
    assert_eq!(
        words[COUNTER_AT / 4],
        0,
        "the counter the shader increments"
    );
    // Hot-2 fast-path slots hold the widest ranges first with precomputed `end`.
    let hot = HOT_AT / 4;
    let end0 = 0x7f00_1234_5678_9abcu64 + 0x2000_0030;
    assert_eq!(words[hot], 0x5678_9abc);
    assert_eq!(words[hot + 1], 0x7f00_1234);
    assert_eq!(words[hot + 2], end0 as u32);
    assert_eq!(words[hot + 3], (end0 >> 32) as u32);
    assert_eq!(words[hot + 4], 0x1000);
    assert_eq!(words[hot + 5], 0);
    assert_eq!(words[hot + 6], 0x1100);
    assert_eq!(words[hot + 7], 0);
    assert_eq!(ENTRY_BYTES, 4 * 4);
}

#[test]
fn the_push_constant_carries_the_address_low_dword_first() {
    let words = sanitize::push_constant_words(0x7f00_1234_5678_9abc);
    assert_eq!(words, [0x5678_9abc, 0x7f00_1234]);
    assert_eq!(sanitize::push_constant_words(0), [0, 0], "no table");
}

/// The layout is the emitter's, spelled out: `MAX_ENTRIES` `(base, span)`
/// `u64` pairs, then the count, then the counter. `victory-spirv-emit`'s
/// `emitter::ptr_check::MAX_RANGES` is `crate::sanitize::MAX_ENTRIES` there, so
/// this file is the one place the arithmetic is written down and the emitter
/// derives the same offsets from it. A change here that the other side does not
/// see would truncate a shader's view of the table, so the numbers are asserted
/// rather than assumed.
#[test]
fn the_layout_matches_the_emitters() {
    assert_eq!(MAX_ENTRIES, 256, "the emitter's MAX_RANGES");
    assert_eq!(COUNT_AT, 256 * 16, "256 16-byte entries");
    assert_eq!(COUNTER_AT, COUNT_AT + 4, "the count, then the counter");
    assert_eq!(HOT_AT, COUNTER_AT + 4, "hot fast-path entries after counter");
    assert_eq!(HOT_ENTRIES, 2, "two hot fast-path entries");
    assert_eq!(
        sanitize::TABLE_BYTES,
        HOT_AT + HOT_ENTRIES * ENTRY_BYTES,
        "the buffer the shader reads"
    );
    assert_eq!(
        TABLE_WORDS,
        sanitize::TABLE_BYTES / 4,
        "its words, as uploaded"
    );
}

/// An import is in the table the shader would read, and a retired one is not:
/// a table that still held a freed import would admit the very access this
/// sanitiser exists to refuse.
#[test]
fn an_import_is_rebuilt_into_the_table_and_retired_from_it() {
    let base = 0x7000_5000_0000u64;
    let bytes = 0x20_000u64;
    sanitize::imported(base, bytes);
    let t = sanitize::table();
    assert!(t.contains(base, 8), "the imported range is in the table");
    assert!(t.contains(base + bytes - 8, 8), "its last dword");
    assert!(!t.contains(base + bytes, 1), "and one past its end is not");
    // A second record of the same address is the same range, not a wider one.
    sanitize::imported(base, bytes);
    assert!(sanitize::table().contains(base, bytes));
    sanitize::retired_at(base);
    assert!(
        !sanitize::table().contains(base, 8),
        "the retired range is gone"
    );
    // A retire of something never recorded changes nothing and does not
    // panic.
    sanitize::retired_at(base);
}

#[test]
fn dirty_flag_tracks_imports_and_retirements() {
    let base = 0x7000_9000_0000u64;
    let bytes = 0x10_000u64;
    // Without an open device table buffer, flush_if_dirty returns false cleanly.
    sanitize::imported(base, bytes);
    assert!(sanitize::is_dirty(), "new import marks table dirty");
    assert!(
        !sanitize::flush_if_dirty(),
        "no device table buffer means nothing to upload yet"
    );
    sanitize::retired_at(base);
    assert!(sanitize::is_dirty(), "retirement marks table dirty");
    // Retiring an absent range does not panic or lose state.
    sanitize::retired_at(base);
}

/// The refusal count is a run's total, not the last table's: a publish zeroes
/// the word the guard increments, and a report that read only that word would
/// say `0` for a run that had refused thousands before its last publish.
#[test]
fn a_publish_banks_what_the_guard_had_already_refused() {
    // The table only exists on a device, so this asserts the arithmetic the
    // two functions share rather than a mapped buffer: the same add that
    // `write_table` does.
    let banked = std::sync::atomic::AtomicU64::new(0);
    let publish = |since: u32| {
        banked.fetch_add(u64::from(since), std::sync::atomic::Ordering::Relaxed);
    };
    let total = |now: u32| {
        banked
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(u64::from(now)) as u32
    };
    publish(7);
    assert_eq!(total(0), 7, "a publish after seven refusals keeps them");
    publish(0);
    assert_eq!(total(3), 10, "and adds what the new table has since");
    // Each publish banks what it held at that moment, so nothing a publish
    // zeroed is lost: 7 + 0 + 2 banked, plus the 2 the current table holds.
    publish(2);
    assert_eq!(total(2), 11);
}

#[test]
fn hot_ranges_selects_the_two_widest_heaps_regardless_of_address_order() {
    let empty = ImportTable::new();
    assert_eq!(empty.hot_ranges(), [None, None]);
    let one = table(&[(0x5000, 0x100)]);
    assert_eq!(one.hot_ranges(), [Range::new(0x5000, 0x100), None]);
    // Smallest range sits at the lowest VA (entry 0); the two widest sit at
    // higher VAs and must be promoted to hot[0] and hot[1].
    let many = table(&[
        (0x1000, 0x100),            // entry 0: tiny
        (0x2000_0000, 0x4000_0000), // 1 GiB (2nd widest)
        (0x9000_0000, 0x1000),      // tiny
        (0x4_0000_0000, 0x4_0000_0000), // 16 GiB (widest)
    ]);
    assert_eq!(
        many.hot_ranges(),
        [
            Range::new(0x4_0000_0000, 0x4_0000_0000),
            Range::new(0x2000_0000, 0x4000_0000),
        ]
    );
    let words = many.words();
    let hot = HOT_AT / 4;
    let h0_base = u64::from(words[hot]) | (u64::from(words[hot + 1]) << 32);
    let h0_end = u64::from(words[hot + 2]) | (u64::from(words[hot + 3]) << 32);
    assert_eq!((h0_base, h0_end), (0x4_0000_0000, 0x8_0000_0000));
    let h1_base = u64::from(words[hot + 4]) | (u64::from(words[hot + 5]) << 32);
    let h1_end = u64::from(words[hot + 6]) | (u64::from(words[hot + 7]) << 32);
    assert_eq!((h1_base, h1_end), (0x2000_0000, 0x6000_0000));
}
