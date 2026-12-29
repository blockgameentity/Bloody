//! Tests of the table cache and of the table scan ([`super::stamp_table`]).

use super::*;

#[test]
fn table_stamp_cache_hits_same_gen_and_invalidates_on_bump_or_clear() {
    let _serial = crate::test_serial::lock();
    let mut cache = TableStampCache::default();
    let g0 = generation();
    assert!(!cache.contains(0x5000_0000, g0));
    cache.insert(0x5000_0000, g0);
    assert!(cache.contains(0x5000_0000, g0));
    assert!(!cache.contains(0x5000_0020, g0));

    // A write elsewhere leaves the table cached.
    bump_range(0x6000_0000, 0x6000_0020);
    bump_range(0x5000_0000 - 0x20, 0x5000_0000);
    bump_range(0x5000_0000 + TABLE_SPAN, 0x5000_0000 + TABLE_SPAN + 0x20);
    let g1 = generation();
    assert!(g1 > g0);
    assert!(cache.contains(0x5000_0000, g1), "writes beside the table");

    // A write into any of its 256 slots makes it stale.
    bump_range(0x5000_0000 + 255 * 32, 0x5000_0000 + 256 * 32);
    let g2 = generation();
    assert!(!cache.contains(0x5000_0000, g2));
    cache.insert(0x5000_0000, g2);
    assert!(cache.contains(0x5000_0000, g2));

    // An unbounded bump (import moved, heap retired) makes every table stale.
    bump_generation();
    let g3 = generation();
    assert!(!cache.contains(0x5000_0000, g3));
    cache.insert(0x5000_0000, g3);

    // A table older than the log is stamped again.
    for i in 0..LOG_MOST as u64 + 1 {
        bump_range(0x7000_0000 + i * 32, 0x7000_0000 + i * 32 + 32);
    }
    assert!(!cache.contains(0x5000_0000, generation()));
    cache.insert(0x5000_0000, generation());

    // Explicit per-list invalidation (barrier/copy) clears it immediately.
    cache.invalidate();
    assert!(!cache.contains(0x5000_0000, generation()));
}

#[test]
fn stamp_table_slots_stops_at_non_descriptor_data() {
    let _serial = crate::test_serial::lock();
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    // Slot 0: inline constant view; Slot 1: non-descriptor float data;
    // Slot 2: stale VIEW_TAG bytes behind the float data (must not be stamped).
    let mut buf = [[0x55u32; 8]; 4];
    buf[0][0] = 0x4549_5676;
    buf[0][1] = 0x0010_0000;
    buf[0][2] = 0x4001_0000;
    buf[0][7] = super::super::seal_of(buf[0][1], buf[0][2]);
    buf[1][0] = 0xbf80_0000; // -1.0f
    buf[2][0] = 0x4549_5676;
    buf[2][1] = 0x0020_0000;
    buf[2][2] = 0x4001_0000;
    buf[2][7] = super::super::seal_of(buf[2][1], buf[2][2]);
    let sentinel = buf[2][4];
    assert!(stamp_table_slots(buf.as_ptr() as u64));
    assert_eq!(buf[0][4], 0x0010_0000, "slot 0 stamped");
    assert_eq!(buf[2][4], sentinel, "slot 2 past float data untouched");
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
}

/// `n` records (inline constant views at distinct addresses), then a foreign float slot, then one more record
/// that the scan must never reach, as the title leaves them (stale view bytes behind live data).
fn records_then_float(n: usize) -> Vec<[u32; 8]> {
    let mut buf = vec![[0x55u32; 8]; n + 2];
    for (k, slot) in buf[..n].iter_mut().enumerate() {
        slot[0] = 0x4549_5676;
        slot[1] = 0x0010_0000 + (k as u32) * 0x1000;
        slot[2] = 0x4001_0000;
        slot[7] = super::super::seal_of(slot[1], slot[2]);
    }
    buf[n][0] = 0xbf80_0000; // -1.0f
    let last = n + 1;
    buf[last][0] = 0x4549_5676;
    buf[last][1] = 0x00f0_0000;
    buf[last][2] = 0x4001_0000;
    buf[last][7] = super::super::seal_of(buf[last][1], buf[last][2]);
    buf
}

fn bytes_of(buf: &[[u32; 8]]) -> Vec<u32> {
    buf.iter().flatten().copied().collect()
}

/// Scans `records_then_float(n)` with the prefetch forced `on` or off; returns what it left and what it saw.
fn scan(n: usize, on: bool) -> (Vec<u32>, Scanned) {
    super::super::stamp_witness::clear();
    super::super::stamp_memo::prefetch::TEST_ON.with(|t| t.set(Some(on)));
    let buf = records_then_float(n);
    let scanned = stamp_table(buf.as_ptr() as u64, buf.len() as u64);
    super::super::stamp_memo::prefetch::TEST_ON.with(|t| t.set(None));
    (bytes_of(&buf), scanned)
}

#[test]
fn hints_do_not_change_what_a_scan_stamps_or_where_it_stops() {
    let _serial = crate::test_serial::lock();
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    // Shorter and longer than the probe and the prefetch distance: the float slot falls inside the head
    // (n = 1..3), at the edge of it (4) and beyond it, where only a hint can meet it first (5..9).
    for n in 1..=9 {
        let (off, off_scan) = scan(n, false);
        let (on, on_scan) = scan(n, true);
        assert_eq!(off_scan.len, n as u64 + 1, "n={n}: the scan ends at the float slot");
        assert_eq!(on_scan.len, off_scan.len, "n={n}");
        assert_eq!(on_scan.settled, off_scan.settled, "n={n}");
        // The record behind the float slot is never stamped, with hints or without.
        let tail = (n + 1) * 8;
        assert_eq!(&on[tail..tail + 8], &records_then_float(n)[n + 1][..], "n={n}: past the float data untouched");
        assert_eq!(on, off, "n={n}: the hints are not part of the answer");
        for k in 0..n {
            assert_ne!(on[k * 8 + 4], 0x5555_5555, "n={n}: slot {k} stamped");
        }
    }
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
}

#[test]
fn a_rewritten_slot_is_stamped_from_its_live_bytes_with_hints_on() {
    let _serial = crate::test_serial::lock();
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    super::super::stamp_witness::clear();
    super::super::stamp_memo::prefetch::TEST_ON.with(|t| t.set(Some(true)));
    // Eight records, then a float slot: slots 4..7 are only ever seen by a hint before their stamp.
    let mut buf = records_then_float(8);
    let table = buf.as_ptr() as u64;
    let first = stamp_table(table, buf.len() as u64);
    assert_eq!(first.len, 9);
    // The title rewrites slot 6 with another address: a second scan stamps that address, not the old one.
    buf[6][1] = 0x0077_0000;
    buf[6][4] = 0x5555_5555;
    buf[6][7] = super::super::seal_of(buf[6][1], buf[6][2]);
    let second = stamp_table(buf.as_ptr() as u64, buf.len() as u64);
    super::super::stamp_memo::prefetch::TEST_ON.with(|t| t.set(None));
    assert_eq!(second.len, 9);
    assert_eq!(buf[6][4], 0x0077_0000, "the live bytes decide the stamp");
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
}

#[test]
fn overlaps_tsv3_matches_deque_iter_across_wraps() {
    let mut dq: VecDeque<(u64, u64, u64)> = VecDeque::with_capacity(16);
    for ep in 1u64..=80 {
        if dq.len() == 16 {
            dq.pop_front();
        }
        let s = (ep.wrapping_mul(7) % 32) * 0x100;
        let e = s + 0x200;
        dq.push_back((ep, s, e));
        for since in [0, ep.saturating_sub(20), ep.saturating_sub(16), ep.saturating_sub(5), ep.saturating_sub(1), ep] {
            for probe in [0u64, s.saturating_sub(0x200), s, s + 0x100, e, e + 0x100] {
                let end = probe + 0x100;
                let exp_hit = dq
                    .iter()
                    .rev()
                    .take_while(|entry| entry.0 > since)
                    .any(|&(_, lo, hi)| lo < end && hi > probe);
                assert_eq!(overlaps_tsv3(&dq, probe, end, since), exp_hit, "ep={ep} since={since} probe={probe:#x}");
                let res = overlaps(&dq, probe, end, since);
                let oldest = dq.front().unwrap().0;
                if oldest > since + 1 {
                    assert!(res.is_err());
                } else {
                    assert_eq!(res.is_err(), exp_hit);
                }
            }
        }
    }
}
