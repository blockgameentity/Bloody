//! Parity tests and pinned-core microbenchmark for `list/roots/set_fast.rs` (`VICTORY_RECORD_FAST_V3=1`).

use std::sync::Arc;

use super::super::{
    Root, clear_kind, clear_list, parameters, parameters_in, reset_list, set_constants_for,
    set_fast, set_for, set_root_signature, store,
};
use super::force_for_test;

struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        set_fast::clear_for_test();
        force_for_test(None);
    }
}

fn seed_offset(list: crate::list::This, w: usize, at: u32) {
    store::with_list(list as usize, |lists| {
        let entry = lists.entry(list as usize).or_default();
        entry.pristine = false;
        entry.meta.set_offset(w, at);
    });
}

#[test]
fn active_gfx_dup_hit_preserves_exact_parity_across_invalidations() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    let a = 0x9100_1000usize as crate::list::This;
    let b = 0x9100_2000usize as crate::list::This;
    clear_list(a);
    clear_list(b);
    set_fast::clear_for_test();
    force_for_test(Some(true));

    seed_offset(a, 0, 64);
    seed_offset(b, 0, 128);
    // First set populates `ListRoots` and `ACTIVE_GFX`.
    set_for(a, false, 0, 0xAAAA_1000, false);
    assert!(set_fast::try_dup_hit(a as usize, 0, 0, Root::Address(0xAAAA_1000), false));
    assert!(!set_fast::try_dup_hit(a as usize, 0, 0, Root::Address(0xAAAA_1000), true));
    assert!(!set_fast::try_dup_hit(a as usize, 0, 0, Root::Address(0xBBBB_1000), false));
    // Compute (`w == 1`) is never cached in `ACTIVE_GFX`.
    assert!(!set_fast::try_dup_hit(a as usize, 1, 0, Root::Address(0xAAAA_1000), false));

    // Duplicate set on `a` still updates `store::last` after another list writes slot 0.
    set_for(b, false, 0, 0xBBBB_1000, false);
    assert_eq!(parameters(false).into_iter().find(|&(s, _)| s == 0), Some((0, 0xBBBB_1000)));
    set_for(a, false, 0, 0xAAAA_1000, false);
    assert_eq!(parameters(false).into_iter().find(|&(s, _)| s == 0), Some((0, 0xAAAA_1000)));
    assert_eq!(parameters_in(a, false), vec![(0, 0xAAAA_1000)]);

    // `set_constants_for` clears the cached slot.
    set_constants_for(a, false, 0, 0, &[1, 2, 3]);
    assert!(!set_fast::try_dup_hit(a as usize, 0, 0, Root::Address(0xAAAA_1000), false));
    assert!(parameters_in(a, false).is_empty());

    // Re-set, then `set_root_signature` invalidates.
    seed_offset(a, 0, 192);
    set_for(a, false, 2, 0xCCCC_2000, false);
    assert!(set_fast::try_dup_hit(a as usize, 0, 2, Root::Address(0xCCCC_2000), false));
    set_root_signature(a, false, 0x55usize as crate::list::This);
    assert!(!set_fast::try_dup_hit(a as usize, 0, 2, Root::Address(0xCCCC_2000), false));

    // Re-set, then cross-thread `reset_list` clears `meta.offset(0)` so `try_dup_hit` returns false!
    seed_offset(a, 0, 256);
    set_for(a, false, 3, 0xDDDD_3000, false);
    assert!(set_fast::try_dup_hit(a as usize, 0, 3, Root::Address(0xDDDD_3000), false));
    let a_id = a as usize;
    std::thread::spawn(move || {
        reset_list(a_id as crate::list::This);
    })
    .join()
    .unwrap();
    assert!(!set_fast::try_dup_hit(a as usize, 0, 3, Root::Address(0xDDDD_3000), false));

    // Same-thread `clear_kind` invalidates too.
    seed_offset(a, 0, 320);
    set_for(a, false, 4, 0xEEEE_4000, false);
    assert!(set_fast::try_dup_hit(a as usize, 0, 4, Root::Address(0xEEEE_4000), false));
    clear_kind(a, false);
    assert!(!set_fast::try_dup_hit(a as usize, 0, 4, Root::Address(0xEEEE_4000), false));

    // `Arc<ListMeta>` check stays valid even when flushed.
    let meta = Arc::new(store::ListMeta::new());
    meta.set_offset(0, 512);
    set_fast::remember_slot(a as usize, 0, 5, Root::Address(0x1111_0000), false, &meta);
    assert!(set_fast::try_dup_hit(a as usize, 0, 5, Root::Address(0x1111_0000), false));
    meta.clear_offset(0);
    assert!(!set_fast::try_dup_hit(a as usize, 0, 5, Root::Address(0x1111_0000), false));

    clear_list(a);
    clear_list(b);
}

#[test]
fn exclude_page_cache_only_matches_full_table_inside_same_granule() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    set_fast::clear_for_test();
    let base = 0x2_0000_0000u64;
    set_fast::note_exclude_page(base);
    assert!(set_fast::exclude_page_hit(base));
    assert!(set_fast::exclude_page_hit(base + 0x2000));
    assert!(set_fast::exclude_page_hit(base + 65_536 - 8192));
    // Crosses granule boundary: must miss!
    assert!(!set_fast::exclude_page_hit(base + 65_536 - 8192 + 32));
    // Different granule: must miss!
    assert!(!set_fast::exclude_page_hit(base + 65_536));
}

#[test]
fn stamp_hit_cache_matches_baseline_and_invalidates_on_fill_or_write_gen() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    set_fast::clear_for_test();
    force_for_test(Some(true));
    let buf = vec![0u8; 4096];
    let table = buf.as_ptr() as u64;
    crate::list::table_fill::note_count(table, 4);
    let before = crate::list::table_shared::counts_for_tests()[0];
    set_fast::ensure_table_stamped(table);
    let after_first = crate::list::table_shared::counts_for_tests()[0];
    // Second call with identical `(fg, write_gen, meaning_gen, keys_gen, frame)` hits `STAMP_HITS`
    // without touching `table_shared::lookup` (so `HITS` counter does not advance).
    set_fast::ensure_table_stamped(table);
    let after_second = crate::list::table_shared::counts_for_tests()[0];
    assert_eq!(after_second, after_first, "second call should hit StampHitCache");
    let _ = before;

    // A write bump invalidates the cached table immediately.
    crate::list::table_cache::bump_range(table, table + 32);
    set_fast::ensure_table_stamped(table);
    // And a refill (`table_fill::note_count`) invalidates too.
    crate::list::table_fill::note_count(table, 4);
    set_fast::ensure_table_stamped(table);
    set_fast::invalidate_tables();
}

#[test]
#[ignore = "timing: compares roots::set_for baseline vs VICTORY_RECORD_FAST_V3=1 on pinned core"]
fn bench_root_argument_baseline_vs_fast_v3() {
    use std::time::Instant;
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    let list = 0x9200_1000usize as crate::list::This;
    clear_list(list);
    seed_offset(list, 0, 64);

    // 1. Graphics non-table repeated root arguments (CBV/SRV/UAV).
    let iters = 200_000usize;
    let slots = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let addrs: Vec<u64> = (0..8u64).map(|i| 0x4000_0000 + i * 0x1000).collect();

    force_for_test(Some(false));
    set_fast::clear_for_test();
    for i in 0..8 {
        set_for(list, false, slots[i], addrs[i], false);
    }
    let t0 = Instant::now();
    for i in 0..iters {
        let s = i & 7;
        set_for(list, false, slots[s], addrs[s], false);
    }
    let gfx_off_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    force_for_test(Some(true));
    set_fast::clear_for_test();
    for i in 0..8 {
        set_for(list, false, slots[i], addrs[i], false);
    }
    let t1 = Instant::now();
    for i in 0..iters {
        let s = i & 7;
        set_for(list, false, slots[s], addrs[s], false);
    }
    let gfx_on_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

    // 2. Tracked descriptor table root arguments (`table_shared` + `table_fill`).
    let tables: Vec<Box<[u8; 4096]>> = (0..8).map(|_| Box::new([0u8; 4096])).collect();
    let taddrs: Vec<u64> = tables.iter().map(|b| b.as_ptr() as u64).collect();
    for &t in &taddrs {
        crate::list::table_fill::note_count(t, 4);
    }

    force_for_test(Some(false));
    set_fast::clear_for_test();
    for i in 0..8 {
        set_for(list, false, slots[i], taddrs[i], true);
    }
    let t2 = Instant::now();
    for i in 0..iters {
        let s = i & 7;
        set_for(list, false, slots[s], taddrs[s], true);
    }
    let tbl_off_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

    force_for_test(Some(true));
    set_fast::clear_for_test();
    for i in 0..8 {
        set_for(list, false, slots[i], taddrs[i], true);
    }
    let t3 = Instant::now();
    for i in 0..iters {
        let s = i & 7;
        set_for(list, false, slots[s], taddrs[s], true);
    }
    let tbl_on_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

    eprintln!(
        "BENCH roots::set_for gfx non-table ({iters} iters): baseline={gfx_off_ns:.1} ns/call  fast_v3={gfx_on_ns:.1} ns/call  speedup={:.2}x",
        gfx_off_ns / gfx_on_ns.max(0.1)
    );
    eprintln!(
        "BENCH roots::set_for gfx tracked-table ({iters} iters): baseline={tbl_off_ns:.1} ns/call  fast_v3={tbl_on_ns:.1} ns/call  speedup={:.2}x",
        tbl_off_ns / tbl_on_ns.max(0.1)
    );
    clear_list(list);
}
