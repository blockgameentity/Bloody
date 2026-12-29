//! Deterministic parity tests and pinned-core CPU benchmarks for `VICTORY_STAMP_FAST_V5=1`.

use super::*;
use crate::list::{stamp_memo, stamp_witness, table_cache, table_shared};
use crate::resource::{hold_import, retire_imports};

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        crate::list::table_stamp_v2::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
        stamp_memo::TEST_ON.with(|t| t.set(None));
        stamp_memo::retired::TEST_ON.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        table_shared::set_recording_for_test(false);
        clear_here();
    }
}

fn setup(v5: bool) -> Guard {
    clear_here();
    TEST_ON.with(|t| t.set(Some(v5)));
    crate::list::table_stamp_v2::TEST_ON.with(|t| t.set(Some(true)));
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

#[test]
fn v5_table_stamp_matches_v4_bit_for_bit_across_retires_and_moves() {
    let _serial = crate::test_serial::lock();
    let base = 0x6c00_0000_0000u64;
    let unrelated = 0x6c80_0000_0000u64;
    let n_slots = 16usize;
    let mut table = vec![[0u32; 8]; n_slots];
    let table_addr = table.as_mut_ptr() as u64;
    let dev0 = 0xe500_0000_0000u64;
    let moved_dev = 0xe600_0000_0000u64;

    // Place pairs of views inside the SAME 64 KiB granule to exercise UNOWNED_GRANULE.
    let bufs: Vec<(u64, u32)> = (0..n_slots)
        .map(|i| (base + ((i / 2) as u64) * 0x20_0000 + ((i % 2) as u64) * 0x100, 256))
        .collect();
    for i in 0..(n_slots / 2) {
        hold_import(base + (i as u64) * 0x20_0000, 0x1000, 8, dev0 + (i as u64) * 0x10000);
    }

    let run = |v5: bool, move_idx: Option<usize>| {
        let _g = setup(v5);
        crate::frame::test_advance();
        for (i, &(buf, sz)) in bufs.iter().enumerate() {
            write_cbv(table_addr + (i as u64) * 32, buf, sz);
        }
        assert!(table_cache::stamp_table_with_fill(table_addr, n_slots as u64, true, None).settled);
        stamp_memo::retired::note_ranges(&[(unrelated, unrelated + 0x1000)]);
        if let Some(idx) = move_idx {
            let import_base = base + ((idx / 2) as u64) * 0x20_0000;
            retire_imports(import_base, 0x1000);
            hold_import(import_base, 0x1000, 8, moved_dev);
            stamp_memo::retired::note_ranges(&[(import_base, import_base + 0x1000)]);
        }
        let before = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()];
        assert!(table_cache::stamp_table_with_fill(table_addr, n_slots as u64, true, None).settled);
        let scoped = stamp_memo::totals()[stamp_memo::counts_retire_scoped_idx()] - before;
        let out: Vec<[u32; 8]> = (0..n_slots).map(|i| read_slot(table_addr + (i as u64) * 32)).collect();
        (out, scoped)
    };

    let (off_words, off_scoped) = run(false, None);
    let (on_words, on_scoped) = run(true, None);
    assert_eq!(on_words, off_words, "V5 stamped words must match V4 bit-for-bit");
    assert_eq!(on_scoped, off_scoped, "V5 retire_scoped count must match V4");
    assert_eq!(on_scoped, n_slots as u64);

    // Move one import shared by slots 4 & 5: both MUST re-resolve to moved_dev.
    let (off_moved, off_m_scoped) = run(false, Some(4));
    let import2 = base + 2 * 0x20_0000;
    retire_imports(import2, 0x1000);
    hold_import(import2, 0x1000, 8, dev0 + 2 * 0x10000);
    let (on_moved, on_m_scoped) = run(true, Some(4));
    assert_eq!(on_moved, off_moved, "moved import must produce identical words under V5");
    assert_eq!(on_m_scoped, off_m_scoped);
    for slot in [4usize, 5] {
        let got_dev = u64::from(on_moved[slot][4]) | (u64::from(on_moved[slot][5]) << 32);
        let exp_off = ((slot % 2) as u64) * 0x100;
        assert_eq!(got_dev, moved_dev + exp_off, "slot {slot} must track moved_dev");
    }

    for i in 0..(n_slots / 2) {
        retire_imports(base + (i as u64) * 0x20_0000, 0x1000);
    }
}

#[test]
fn v5_granule_cache_covers_intra_and_multi_granule_and_invalidates_on_publish() {
    let _serial = crate::test_serial::lock();
    clear_here();
    let g = 0x100u64;
    let base = 0x6d80_0000_0000u64;
    assert!(!granules_unowned_hit(base, 256, g));
    store_granule_unowned(base, g);
    // Any sub-view inside the same 64 KiB granule hits.
    assert!(granules_unowned_hit(base + 0x100, 512, g));
    assert!(granules_unowned_hit(base + 0xFF00, 256, g));
    // Adjacent granule not yet cached.
    assert!(!granules_unowned_hit(base + 0xFF00, 512, g));
    // Multi-granule (4 max) hits once all are cached.
    store_granule_unowned(base + GRANULE, g);
    store_granule_unowned(base + 2 * GRANULE, g);
    store_granule_unowned(base + 3 * GRANULE, g);
    assert!(granules_unowned_hit(base + 0x200, 3 * GRANULE + 0x100, g));
    // Beyond 4 granules declines cleanly.
    store_granule_unowned(base + 4 * GRANULE, g);
    assert!(!granules_unowned_hit(base, 4 * GRANULE + 1, g));
    // Advancing tiles_gen invalidates all entries.
    assert!(!granules_unowned_hit(base + 0x100, 512, g + 2));
    clear_here();
}

#[test]
fn v5_promote_dedup_and_last_excluded_respect_boundaries() {
    let _serial = crate::test_serial::lock();
    clear_here();
    let p = 0x7000_0000_0000u64;
    assert!(should_request_promote(p + 0x100, 256, 10, 4));
    assert!(!should_request_promote(p + 0x200, 512, 10, 4)); // same granule/frame/gen
    assert!(should_request_promote(p + 0x200, 512, 11, 4)); // new frame
    assert!(should_request_promote(p + 0x200, 512, 11, 6)); // new tiles_gen
    assert!(should_request_promote(p + 0x200, 512, 11, 7)); // odd gen never dedups

    // Intra-granule exclusion check.
    assert!(!last_excluded_hit(p, 8192));
    note_excluded_page(p + 0x1000, 8192);
    assert!(last_excluded_hit(p + 0x2000, 8192));
    assert!(last_excluded_hit(p + GRANULE - 8192, 8192));
    assert!(!last_excluded_hit(p + GRANULE - 8192 + 1, 8192)); // crosses boundary
    // Crossing boundary does not overwrite cached page.
    note_excluded_page(p + GRANULE + (GRANULE - 4096), 8192);
    assert!(last_excluded_hit(p + 0x2000, 8192));
    clear_here();
}

#[test]
fn v5_default_off_and_env_parsing() {
    assert!(!enabled() || std::env::var_os("VICTORY_STAMP_FAST_V5").is_some());
}

#[test]
#[ignore = "timing: pinned-core CPU benchmark for VICTORY_STAMP_FAST_V5 off vs on"]
fn bench_stamp_fast_v5() {
    let _serial = crate::test_serial::lock();
    let base = 0x6b00_0000_0000u64;
    let unrelated = 0x6b80_0000_0000u64;
    let n_slots = 12usize;
    let n_tables = 4096usize;
    let n_granules = 256usize;
    let views_per_granule = 16usize; // 4,096 distinct views across 256 granules (> 1,024 UNOWNED slots!)
    let n_frames = 8usize;

    let bufs: Vec<(u64, u32)> = (0..(n_granules * views_per_granule))
        .map(|i| {
            let g = i / views_per_granule;
            let v = i % views_per_granule;
            (base + (g as u64) * 0x20_0000 + (v as u64) * 0x100, 256)
        })
        .collect();
    for g in 0..n_granules {
        hold_import(base + (g as u64) * 0x20_0000, 0x10000, 8, 0xd800_0000_0000u64 + (g as u64) * 0x20000);
    }

    let mut tables = vec![[0u32; 8]; n_tables * n_slots];
    let table_base = tables.as_mut_ptr() as u64;
    for t in 0..n_tables {
        for s in 0..n_slots {
            let (buf, sz) = bufs[(t * n_slots + s) % bufs.len()];
            write_cbv(table_base + ((t * n_slots + s) as u64) * 32, buf, sz);
        }
    }

    // 1. table_stamp with 4,096 distinct views across 256 granules + unrelated retires.
    for (label, v5) in [("v4 (V5=0)", false), ("v5 (V5=1)", true)] {
        let _g = setup(v5);
        crate::frame::test_advance();
        for t in 0..n_tables {
            let addr = table_base + (t * n_slots) as u64 * 32;
            let _ = table_cache::stamp_table_with_fill(addr, n_slots as u64, true, None);
        }
        let t0 = std::time::Instant::now();
        for f in 0..n_frames {
            crate::frame::test_advance();
            for t in 0..n_tables {
                if t % 512 == 0 {
                    let off = ((f * n_tables + t) % 512) as u64 * 0x10_0000;
                    stamp_memo::retired::note_ranges(&[(unrelated + off, unrelated + off + 0x1000)]);
                }
                let addr = table_base + (t * n_slots) as u64 * 32;
                let s = table_cache::stamp_table_with_fill(addr, n_slots as u64, true, None);
                std::hint::black_box(s.len);
            }
        }
        let el = t0.elapsed();
        let total = (n_frames * n_tables) as f64;
        println!(
            "table_stamp {label}: {:.1} ns/table ({:.3} ms/f for {n_tables} tables x {n_slots} slots)",
            el.as_nanos() as f64 / total,
            el.as_secs_f64() * 1000.0 / n_frames as f64
        );
    }

    // 2. root_argument exclude_table_if_needed intra-granule benchmark (via last_excluded_hit/note_excluded_page).
    let iters = 200_000usize;
    let excl_base = 0x7100_0000_0000u64;
    for (label, v5) in [("exclude_page_gate v5 (V5=1)", true)] {
        clear_here();
        TEST_ON.with(|t| t.set(Some(v5)));
        note_excluded_page(excl_base, 8192);
        let t0 = std::time::Instant::now();
        for i in 0..iters {
            let off = ((i & 7) as u64) * 0x400; // intra-granule ring-buffer tables
            std::hint::black_box(last_excluded_hit(excl_base + off, 8192));
        }
        let el = t0.elapsed();
        println!("{label}: {:.2} ns/call ({iters} calls)", el.as_nanos() as f64 / iters as f64);
    }
    TEST_ON.with(|t| t.set(None));

    // 3. owns_none_cached with 4,096 distinct views across 256 granules (> 1,024 UNOWNED slots).
    let views: Vec<(u64, u64)> = bufs.iter().map(|&(b, sz)| (b, u64::from(sz))).collect();
    for (label, v5) in [("owns_none v4 (V5=0)", false), ("owns_none v5 (V5=1)", true)] {
        clear_here();
        TEST_ON.with(|t| t.set(Some(v5)));
        stamp_memo::clear();
        for &(b, sz) in &views {
            let _ = stamp_memo::owns_none_cached_for_bench(b, sz);
        }
        let t0 = std::time::Instant::now();
        for r in 0..40usize {
            for &(b, sz) in &views {
                std::hint::black_box(stamp_memo::owns_none_cached_for_bench(b, sz));
            }
            std::hint::black_box(r);
        }
        let el = t0.elapsed();
        let total = (40 * views.len()) as f64;
        println!("{label}: {:.2} ns/call ({} views across {n_granules} granules)", el.as_nanos() as f64 / total, views.len());
    }
    TEST_ON.with(|t| t.set(None));

    for g in 0..n_granules {
        retire_imports(base + (g as u64) * 0x20_0000, 0x10000);
    }
}
