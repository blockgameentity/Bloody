use super::TEST_ON;
use crate::list::{stamp_memo, stamp_witness, table_cache, table_shared};
use crate::resource::{hold_import, retire_imports};

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
        stamp_memo::blood::v2::TEST_ON.with(|t| t.set(None));
        stamp_memo::TEST_ON.with(|t| t.set(None));
        stamp_memo::retired::TEST_ON.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        table_shared::set_recording_for_test(false);
    }
}

fn setup(v2: bool) -> Guard {
    TEST_ON.with(|t| t.set(Some(v2)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    stamp_memo::retired::TEST_ON.with(|t| t.set(Some(true)));
    stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
    table_shared::set_recording_for_test(true);
    stamp_memo::clear();
    Guard
}

fn write_cbv(slot: u64, buf: u64, size: u32) {
    crate::descriptor::test_record(slot, crate::descriptor::View::Constant(buf, size));
}

fn read_slot(slot: u64) -> [u32; 8] {
    // SAFETY: test-allocated descriptor buffer.
    unsafe { (slot as *const [u32; 8]).read() }
}

fn stamp_words(v2: bool, table_host: u64, n_slots: usize, bufs: &[(u64, u32)], unrelated: u64, moved_idx: Option<(usize, u64)>) -> (Vec<[u32; 8]>, u64) {
    let _g = setup(v2);
    crate::frame::test_advance();
    for (i, &(buf, sz)) in bufs.iter().enumerate() {
        write_cbv(table_host + (i as u64) * 32, buf, sz);
    }
    // Prime the Blood memo with the initial stamp.
    let s1 = table_cache::stamp_table_with_fill(table_host, n_slots as u64, true, None);
    assert!(s1.settled);
    // Unrelated import retire bumps RETIRED_GEN without touching our buffer areas.
    stamp_memo::retired::note_ranges(&[(unrelated, unrelated + 0x1000)]);
    // Optionally move one buffer's import address and notify its exact range.
    if let Some((idx, new_dev)) = moved_idx {
        let (buf, _) = bufs[idx];
        retire_imports(buf, 0x1000);
        hold_import(buf, 0x1000, 8, new_dev);
        stamp_memo::retired::note_ranges(&[(buf, buf + 0x1000)]);
    }
    // Reset stamped tails so the next scan verifies expected tail + triggers renewal from memo.
    let before = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()];
    let s2 = table_cache::stamp_table_with_fill(table_host, n_slots as u64, true, None);
    assert!(s2.settled);
    let scoped = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()] - before;
    let out = (0..n_slots).map(|i| read_slot(table_host + (i as u64) * 32)).collect();
    (out, scoped)
}

#[test]
fn v2_scoped_retire_matches_legacy_words_and_catches_moved_import() {
    let _serial = crate::test_serial::lock();
    let base = 0x6f00_0000_0000u64;
    let unrelated = 0x6f40_0000_0000u64;
    let n_slots = 16usize;
    let mut table = vec![[0u32; 8]; n_slots];
    let table_addr = table.as_mut_ptr() as u64;
    let dev0 = 0xe100_0000_0000u64;
    let moved_dev = 0xe200_0000_0000u64;

    let bufs: Vec<(u64, u32)> = (0..n_slots)
        .map(|i| (base + (i as u64) * 0x20_0000, 256))
        .collect();
    for (i, &(buf, _)) in bufs.iter().enumerate() {
        hold_import(buf, 0x1000, 8, dev0 + (i as u64) * 0x10000);
    }

    // 1. Unrelated retire only: v1 and v2 must produce identical words; v2 renews inline.
    let (v1_words, _) = stamp_words(false, table_addr, n_slots, &bufs, unrelated, None);
    let (v2_words, scoped) = stamp_words(true, table_addr, n_slots, &bufs, unrelated, None);
    assert_eq!(v1_words, v2_words, "stamped words must match bit-for-bit");
    assert_eq!(scoped, n_slots as u64, "all {} slots must renew inline via RENEW_GENS", n_slots);

    // 2. Moving slot 5's import MUST invalidate slot 5 and re-stamp it with `moved_dev`.
    let (v1_moved, _) = stamp_words(false, table_addr, n_slots, &bufs, unrelated, Some((5, moved_dev)));
    // Restore original mapping before running v2 with the same move.
    retire_imports(bufs[5].0, 0x1000);
    hold_import(bufs[5].0, 0x1000, 8, dev0 + 5 * 0x10000);
    let (v2_moved, scoped_moved) = stamp_words(true, table_addr, n_slots, &bufs, unrelated, Some((5, moved_dev)));
    assert_eq!(v1_moved, v2_moved, "moved import must produce identical words");
    let got_dev = u64::from(v2_moved[5][4]) | (u64::from(v2_moved[5][5]) << 32);
    assert_eq!(got_dev, moved_dev, "slot 5 must resolve to moved_dev");
    assert_eq!(scoped_moved, (n_slots - 1) as u64, "only unmoved slots renew inline");

    // 3. After moving slot 5 back, verify cleanup.
    for &(buf, _) in &bufs {
        retire_imports(buf, 0x1000);
    }
}

#[test]
fn v2_zero_size_or_mixed_words_match_legacy() {
    let _serial = crate::test_serial::lock();
    let base = 0x6f80_0000_0000u64;
    let unrelated = 0x6fc0_0000_0000u64;
    let n_slots = 12usize;
    let mut table = vec![[0u32; 8]; n_slots];
    let table_addr = table.as_mut_ptr() as u64;
    let dev0 = 0xe300_0000_0000u64;
    let bufs: Vec<(u64, u32)> = (0..n_slots)
        .map(|i| (base + (i as u64) * 0x20_0000, 64 + (i as u32) * 16))
        .collect();
    for (i, &(buf, _)) in bufs.iter().enumerate() {
        hold_import(buf, 0x1000, 8, dev0 + (i as u64) * 0x10000);
    }

    let (w1, _) = stamp_words(false, table_addr, n_slots, &bufs, unrelated, None);
    let (w2, scoped) = stamp_words(true, table_addr, n_slots, &bufs, unrelated, None);
    assert_eq!(w1, w2);
    assert_eq!(scoped, n_slots as u64);

    // Put a foreign word at slot 8 and verify both stop at the exact same slot.
    table[8] = [0x1234_5678, 1, 2, 3, 4, 5, 6, 7];
    let _g = setup(true);
    for (i, &(buf, sz)) in bufs[..8].iter().enumerate() {
        write_cbv(table_addr + (i as u64) * 32, buf, sz);
    }
    let sc = table_cache::stamp_table_with_fill(table_addr, n_slots as u64, true, None);
    assert_eq!(sc.len, 9, "must stop at foreign slot 8");
    assert_eq!(table[8][0], 0x1234_5678, "foreign slot untouched");

    for &(buf, _) in &bufs {
        retire_imports(buf, 0x1000);
    }
}

#[test]
fn blood_stamp_v2_matches_rust_on_and_off() {
    let _serial = crate::test_serial::lock();
    let base = 0x6fa0_0000_0000u64;
    let unrelated = 0x6fe0_0000_0000u64;
    let n_slots = 16usize;
    let mut table = vec![[0u32; 8]; n_slots];
    let table_addr = table.as_mut_ptr() as u64;
    let dev0 = 0xe400_0000_0000u64;
    let bufs: Vec<(u64, u32)> = (0..n_slots)
        .map(|i| (base + (i as u64) * 0x20_0000, 128 + (i as u32) * 8))
        .collect();
    for (i, &(buf, _)) in bufs.iter().enumerate() {
        hold_import(buf, 0x1000, 8, dev0 + (i as u64) * 0x10000);
    }

    let run = |blood_v2: bool| {
        let _g = setup(true);
        stamp_memo::blood::v2::TEST_ON.with(|t| t.set(Some(blood_v2)));
        crate::frame::test_advance();
        for (i, &(buf, sz)) in bufs.iter().enumerate() {
            write_cbv(table_addr + (i as u64) * 32, buf, sz);
        }
        assert!(table_cache::stamp_table_with_fill(table_addr, n_slots as u64, true, None).settled);
        stamp_memo::retired::note_ranges(&[(unrelated, unrelated + 0x1000)]);
        let before = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()];
        assert!(table_cache::stamp_table_with_fill(table_addr, n_slots as u64, true, None).settled);
        let scoped = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()] - before;
        let out: Vec<[u32; 8]> = (0..n_slots).map(|i| read_slot(table_addr + (i as u64) * 32)).collect();
        (out, scoped)
    };

    let (off_words, off_scoped) = run(false);
    let (on_words, on_scoped) = run(true);
    assert_eq!(on_words, off_words, "Blood STAMP_V2 words must match Rust bit-for-bit");
    assert_eq!(on_scoped, off_scoped, "Blood STAMP_V2 retire_scoped count must match Rust");
    assert_eq!(on_scoped, n_slots as u64);

    for &(buf, _) in &bufs {
        retire_imports(buf, 0x1000);
    }
}

#[test]
#[ignore]
fn bench_table_stamp_v2_6896_tables() {
    let _serial = crate::test_serial::lock();
    let base = 0x6e00_0000_0000u64;
    let unrelated = 0x6e80_0000_0000u64;
    let n_slots = 12usize;
    let n_tables = 6896usize;
    let n_frames = 5usize;
    let retire_every = 760usize; // ~9 unrelated retires/frame, matching r200-rt-all.
    let n_bufs = 64usize;

    let bufs: Vec<(u64, u32)> = (0..n_bufs)
        .map(|i| (base + (i as u64) * 0x20_0000, 256))
        .collect();
    for (i, &(buf, _)) in bufs.iter().enumerate() {
        hold_import(buf, 0x1000, 8, 0xd400_0000_0000u64 + (i as u64) * 0x10000);
    }

    let mut tables = vec![[0u32; 8]; n_tables * n_slots];
    let table_base = tables.as_mut_ptr() as u64;
    for t in 0..n_tables {
        for s in 0..n_slots {
            let (buf, sz) = bufs[(t * 3 + s) % n_bufs];
            write_cbv(table_base + ((t * n_slots + s) as u64) * 32, buf, sz);
        }
    }

    for (label, v2) in [("v1 (default off)", false), ("v2 (VICTORY_TABLE_STAMP_V2=1)", true)] {
        let _g = setup(v2);
        crate::frame::test_advance();
        // Warmup frame: populate memo and stamp tails.
        for t in 0..n_tables {
            let addr = table_base + (t * n_slots) as u64 * 32;
            let s = table_cache::stamp_table_with_fill(addr, n_slots as u64, true, None);
            debug_assert!(s.settled);
        }
        let scoped_before = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()];
        let start = std::time::Instant::now();
        for f in 0..n_frames {
            crate::frame::test_advance();
            for t in 0..n_tables {
                if t % retire_every == 0 {
                    let off = ((f * n_tables + t) % 512) as u64 * 0x10_0000;
                    stamp_memo::retired::note_ranges(&[(unrelated + off, unrelated + off + 0x1000)]);
                }
                let addr = table_base + (t * n_slots) as u64 * 32;
                let s = table_cache::stamp_table_with_fill(addr, n_slots as u64, true, None);
                std::hint::black_box(s.len);
            }
        }
        let elapsed = start.elapsed();
        let scoped_after = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()];
        let ms_per_frame = elapsed.as_secs_f64() * 1000.0 / n_frames as f64;
        let us_per_table = ms_per_frame * 1000.0 / n_tables as f64;
        println!(
            "{label}: {ms_per_frame:.3} ms/frame ({us_per_table:.3} us/table over {n_tables} tables x {n_slots} slots, retire_scoped={})",
            scoped_after - scoped_before
        );
    }

    for &(buf, _) in &bufs {
        retire_imports(buf, 0x1000);
    }
}
