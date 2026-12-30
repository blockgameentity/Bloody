//! Unit tests and pinned-core release microbenchmark for `VICTORY_HOOKS_MEMO_V3`.

use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::dispatch_access::Prog;
use crate::dispatch_hint::{Class, Info};
use crate::list::roots;
use crate::object::This;
use victory_vulkan::indirect_clamp::precise::DispatchHint;
use victory_vulkan::stream::Command;

struct Fixture {
    list: This,
    _mem: Vec<u64>,
    base: u64,
    _table: Vec<u8>,
    tbase: u64,
    _table2: Vec<u8>,
    tbase2: u64,
    _buf: usize,
}

impl Fixture {
    fn new(id_seed: u64) -> Self {
        while crate::frame::current() % crate::placement::DEFAULT_EVERY == 0 {
            crate::frame::test_advance();
        }
        let mem = vec![0u64; 16384];
        let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
        crate::resource::hold_import(base, 0x8000, id_seed, 0xd800_0000_0000 + id_seed * 0x10_0000);
        let list = Box::into_raw(crate::list::boxed(1, std::ptr::null(), false)) as This;
        let buf = crate::resource::test_buffer(0x4000) as usize;
        let mut table = vec![0u8; 8 * 32];
        let tbase = (table.as_mut_ptr() as u64 + 31) & !31;
        for i in 0..4u64 {
            crate::descriptor::test_record(tbase + i * 32, crate::descriptor::View::Unordered(buf, 0, None));
        }
        let mut table2 = vec![0u8; 8 * 32];
        let tbase2 = (table2.as_mut_ptr() as u64 + 31) & !31;
        for i in 0..4u64 {
            crate::descriptor::test_record(tbase2 + i * 32, crate::descriptor::View::Unordered(buf, 0, None));
        }
        let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };
        roots::set_for(list, true, 0, tbase, true);
        roots::note_compute_pipeline(list, true);
        crate::dispatch_hint::set_bound(
            list as usize,
            &(Info { class: Class::Roots, root_uav: false }, Arc::from("memo_v3_test"), prog),
        );
        let _ = crate::list::state::flush_roots_cmd(list, true);
        Self { list, _mem: mem, base, _table: table, tbase, _table2: table2, tbase2, _buf: buf }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        crate::dispatch_hint::clear_bound_for_test(self.list as usize);
        roots::clear_list(self.list);
        // SAFETY: allocated by `Box::into_raw(crate::list::boxed(...))` in `Fixture::new`.
        unsafe { drop(Box::from_raw(self.list as *mut crate::list::List)) };
    }
}

fn delta(a: (u64, u64, u64, u64, u64), b: (u64, u64, u64, u64, u64)) -> (u64, u64, u64, u64, u64) {
    (b.0 - a.0, b.1 - a.1, b.2 - a.2, b.3 - a.3, b.4 - a.4)
}

fn hint_shape(cmd: Option<Command>) -> Option<DispatchHint> {
    match cmd {
        Some(Command::DispatchHint(h)) => Some(h),
        None => None,
        Some(_) => panic!("unexpected non-DispatchHint command"),
    }
}

#[test]
fn parses_trimmed_ascii_case_insensitive_flags() {
    assert!(!parse_flag(None));
    for off in ["", "0", "off", "false", "no", "2", " OFF ", "False\n"] {
        assert!(!parse_flag(Some(off)), "expected false for {off:?}");
    }
    for on in ["1", " 1 ", "on", "ON", " On ", "true", "TRUE", " True\n"] {
        assert!(parse_flag(Some(on)), "expected true for {on:?}");
    }
}

#[test]
fn disabled_keeps_legacy_behavior_and_zero_hits() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(false));
    let fx = Fixture::new(101);
    let c0 = counters_for_test();
    for _ in 0..5 {
        crate::compute_hooks::run(fx.list as usize, true);
        let _ = crate::dispatch_hint::hint_v2(fx.list as usize, Some(fx.base), false);
    }
    assert_eq!(delta(c0, counters_for_test()), (0, 0, 0, 0, 0));
    force_for_test(None);
}

#[test]
fn consecutive_identical_dispatches_and_hints_hit_memo() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(102);

    // Capture baseline hint result with memo OFF.
    force_for_test(Some(false));
    let expected_none = hint_shape(crate::dispatch_hint::hint_v2(fx.list as usize, None, false));
    let expected_some = hint_shape(crate::dispatch_hint::hint_v2(fx.list as usize, Some(fx.base + 32), false));

    force_for_test(Some(true));
    let c0 = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let h0 = hint_shape(crate::dispatch_hint::hint_v2(fx.list as usize, None, false));
    let d1 = delta(c0, counters_for_test());
    assert_eq!(d1.0, 0, "first call must miss hooks memo");
    assert_eq!(d1.3, 0, "first call must miss hint memo");
    assert_eq!(h0, expected_none);

    let c1 = counters_for_test();
    for _ in 0..4 {
        crate::compute_hooks::run(fx.list as usize, true);
        crate::compute_hooks::run(fx.list as usize, false);
    }
    let h1 = hint_shape(crate::dispatch_hint::hint_v2(fx.list as usize, Some(fx.base + 32), false));
    let h2 = hint_shape(crate::dispatch_hint::hint_v2(fx.list as usize, None, false));
    let d2 = delta(c1, counters_for_test());
    assert_eq!(d2.0, 8, "all 8 consecutive compute_hooks::run calls hit memo");
    assert_eq!(d2.4, 8, "saved_walks must match hits");
    assert_eq!(d2.3, 2, "both hint_v2 calls hit memo (even with varying args)");
    assert_eq!(h1, expected_some);
    assert_eq!(h2, expected_none);

    // hint_run_v2 also hits memo cleanly.
    let c2 = counters_for_test();
    let mut out = smallvec::SmallVec::new();
    crate::dispatch_hint::hint_run_v2(fx.list as usize, fx.base, 16, 4, &mut out);
    assert_eq!(out.len(), 4);
    assert_eq!(delta(c2, counters_for_test()).3, 1);

    force_for_test(None);
}

#[test]
fn root_constant_only_updates_preserve_memo_but_slot_transition_invalidates() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(103);
    // Slot 2 starts as Constants.
    roots::set_constants_for(fx.list, true, 2, 0, &[1, 2]);
    let _ = crate::list::state::flush_roots_cmd(fx.list, true);

    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);

    // Updating inline dwords on an existing Constants slot keeps root_ver unchanged -> HIT!
    roots::set_constants_for(fx.list, true, 2, 0, &[99, 100]);
    let c0 = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d0 = delta(c0, counters_for_test());
    assert_eq!(d0.0, 1, "constant-only update should still hit hooks memo");
    assert_eq!(d0.3, 1, "constant-only update should still hit hint memo");

    // Transitioning slot 3 from None -> Constants MUST bump root_ver -> MISS!
    roots::set_constants_for(fx.list, true, 3, 0, &[7]);
    let c1 = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d1 = delta(c1, counters_for_test());
    assert_eq!(d1.0, 0, "slot kind transition must miss hooks memo");
    assert_eq!(d1.1, 1, "slot kind transition must count miss_ver");
    assert_eq!(d1.3, 0, "slot kind transition must miss hint memo");

    force_for_test(None);
}

#[test]
fn invalidates_on_pipeline_root_barrier_reset_clear_and_all_epochs() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(104);
    let warm = |list: This| {
        crate::compute_hooks::run(list as usize, true);
        let _ = crate::dispatch_hint::hint_v2(list as usize, None, false);
        crate::compute_hooks::run(list as usize, true);
        let _ = crate::dispatch_hint::hint_v2(list as usize, None, false);
    };

    // 1. Pipeline change invalidates.
    warm(fx.list);
    roots::note_compute_pipeline(fx.list, true);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.1, d.3), (0, 1, 0), "pipeline change must invalidate");

    // 2. Non-ready pipeline NEVER hits memo.
    roots::note_compute_pipeline(fx.list, false);
    warm(fx.list);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "non-ready pipeline must not hit hooks memo");
    roots::note_compute_pipeline(fx.list, true);

    // 3. Root table change invalidates.
    warm(fx.list);
    roots::set_for(fx.list, true, 0, fx.tbase2, true);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.1, d.3), (0, 1, 0), "root table change must invalidate");

    // 4. Barrier (`invalidate_tables_for`) invalidates even when `table_shared::enabled()` is true.
    warm(fx.list);
    roots::invalidate_tables_for(fx.list);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.1, d.3), (0, 1, 0), "barrier must invalidate");

    // 5. `refresh_compute_roots` invalidates.
    warm(fx.list);
    roots::refresh_compute_roots(fx.list);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.1), (0, 1), "refresh_compute_roots must invalidate");

    // 6. In-place descriptor table write (`bump_range` -> `write_gen`) invalidates.
    warm(fx.list);
    table_cache::bump_range(fx.tbase2, fx.tbase2 + 32);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.2, d.3), (0, 1, 0), "in-place table write must invalidate");

    // 7. Import retire / meaning_gen bump (`bump_generation`) invalidates.
    warm(fx.list);
    table_cache::bump_generation();
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.2, d.3), (0, 1, 0), "bump_generation must invalidate");

    // 8. Tile epoch bump (`test_begin_publish` odd rejected, `test_end_publish` even misses).
    warm(fx.list);
    crate::phys::vram_tiles::test_begin_publish();
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "in-flight odd tile publish must miss");
    crate::phys::vram_tiles::test_end_publish();
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.2, d.3), (0, 1, 0), "tile epoch bump must invalidate");

    // 9. Shadow publish (`pub_seq` bump) invalidates.
    warm(fx.list);
    crate::phys::vram_shadow::publish_for_test(fx.base + 0x5000, 0x1000);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.2, d.3), (0, 1, 0), "shadow pub_seq bump must invalidate");

    // 10. Frame advance invalidates (advance past any census frame).
    warm(fx.list);
    crate::frame::test_advance();
    if crate::frame::current() % crate::placement::DEFAULT_EVERY == 0 {
        crate::frame::test_advance();
    }
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d = delta(c, counters_for_test());
    assert_eq!((d.0, d.2, d.3), (0, 1, 0), "frame advance must invalidate");

    // 10b. Census frame (`frame % DEFAULT_EVERY == 0`) bypasses hooks memo so census never skips.
    while crate::frame::current() % crate::placement::DEFAULT_EVERY != 0 {
        crate::frame::test_advance();
    }
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "census frame must bypass hooks memo");
    crate::frame::test_advance();

    // 11. Pending compute pipeline bound in this frame disables hooks memo bypass.
    warm(fx.list);
    note_pending_frame(crate::frame::current());
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "pending frame must bypass hooks memo");
    clear_pending_frame_for_test();

    // 12. `reset_list` invalidates (even while TLS memo holds an `Arc<ListMeta>` clone!).
    warm(fx.list);
    roots::reset_list(fx.list);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "reset_list must invalidate");

    // 13. `dispatch_hint::set_bound` invalidates hint memo directly.
    roots::set_for(fx.list, true, 0, fx.tbase, true);
    roots::note_compute_pipeline(fx.list, true);
    warm(fx.list);
    let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };
    crate::dispatch_hint::set_bound(
        fx.list as usize,
        &(Info { class: Class::Roots, root_uav: false }, Arc::from("memo_v3_test_b"), prog),
    );
    let c = counters_for_test();
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    assert_eq!(delta(c, counters_for_test()).3, 0, "set_bound must invalidate hint memo");

    // 14. `clear_list` invalidates.
    warm(fx.list);
    roots::clear_list(fx.list);
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 0, "clear_list must invalidate");

    force_for_test(None);
}

fn delta7(
    a: (u64, u64, u64, u64, u64, u64, u64),
    b: (u64, u64, u64, u64, u64, u64, u64),
) -> (u64, u64, u64, u64, u64, u64, u64) {
    (b.0 - a.0, b.1 - a.1, b.2 - a.2, b.3 - a.3, b.4 - a.4, b.5 - a.5, b.6 - a.6)
}

#[test]
fn interleaved_16_lists_hit_and_17th_evicts_lru() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));

    let fixtures: Vec<Fixture> = (0..17u64).map(|i| Fixture::new(300 + i)).collect();
    // Warm lists 0..16 (fills all 16 LRU slots).
    for fx in &fixtures[..16] {
        crate::compute_hooks::run(fx.list as usize, true);
        let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    }

    // Interleave all 16 lists in reverse order: every single call MUST hit!
    let c0 = counters_for_test();
    let e0 = extra_counters_for_test();
    for round in 0..3 {
        for i in 0..16 {
            let idx = if round % 2 == 0 { i } else { 15 - i };
            let fx = &fixtures[idx];
            crate::compute_hooks::run(fx.list as usize, true);
            let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
        }
    }
    let d = delta(c0, counters_for_test());
    let ed = delta7(e0, extra_counters_for_test());
    assert_eq!(d.0, 48, "all 48 interleaved hooks probes across 16 lists must hit");
    assert_eq!(d.3, 48, "all 48 interleaved hint probes across 16 lists must hit");
    assert_eq!((d.1, d.2), (0, 0), "zero misses among 16 resident lists");
    assert!(ed.0 >= 40, "multi-slot cache saved interleaved hooks hits: {}", ed.0);
    assert!(ed.2 >= 40, "multi-slot cache saved interleaved hint hits: {}", ed.2);

    // After round 2 (forward 0..16), list 0 is LRU and list 15 is MRU.
    // Touch list 0 so list 1 becomes LRU, then warm 17th list (evicts list 1).
    crate::compute_hooks::run(fixtures[0].list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fixtures[0].list as usize, None, false);
    crate::compute_hooks::run(fixtures[16].list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fixtures[16].list as usize, None, false);

    // List 15 must still hit; list 1 must miss as evicted LRU.
    let c1 = counters_for_test();
    crate::compute_hooks::run(fixtures[15].list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fixtures[15].list as usize, None, false);
    let d1 = delta(c1, counters_for_test());
    assert_eq!((d1.0, d1.3), (1, 1), "non-LRU list 15 must remain resident");

    let c2 = counters_for_test();
    crate::compute_hooks::run(fixtures[1].list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fixtures[1].list as usize, None, false);
    let d2 = delta(c2, counters_for_test());
    assert_eq!((d2.0, d2.2, d2.3), (0, 1, 0), "LRU list 1 must have been evicted");

    force_for_test(None);
}

#[test]
fn scoped_meaning_gen_ignores_unrelated_range_but_invalidates_overlap() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(350);

    // Warm hooks and hint memos.
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);

    // Unrelated meaning-range bump (4 MiB away; avoids write_gen's 16 MiB bucket alias) MUST preserve hits.
    let unrelated = fx.tbase.wrapping_add(0x0040_0000);
    table_cache::bump_meaning_range(unrelated, unrelated + 32);
    let c0 = counters_for_test();
    let e0 = extra_counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d0 = delta(c0, counters_for_test());
    let ed0 = delta7(e0, extra_counters_for_test());
    assert_eq!((d0.0, d0.2, d0.3), (1, 0, 1), "unrelated meaning bump must hit");
    assert_eq!((ed0.1, ed0.3), (1, 1), "saved_by_meaning_scope must increment");

    // Overlapping meaning-range bump on fx.tbase MUST invalidate with MissEpoch.
    table_cache::bump_meaning_range(fx.tbase, fx.tbase + 32);
    let c1 = counters_for_test();
    let e1 = extra_counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d1 = delta(c1, counters_for_test());
    let ed1 = delta7(e1, extra_counters_for_test());
    assert_eq!((d1.0, d1.2, d1.3), (0, 1, 0), "overlapping meaning bump must miss");
    // Note: write_gen also bumped by bump_meaning_range, so MissEpoch fires either via table write_gen or meaning_log.
    let _ = ed1;

    // Re-warm and verify global bump_generation still invalidates.
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    table_cache::bump_generation();
    let c2 = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let d2 = delta(c2, counters_for_test());
    assert_eq!((d2.0, d2.2, d2.3), (0, 1, 0), "global bump_generation must miss");

    force_for_test(None);
}

#[test]
fn miss_ver_distinguishes_pipeline_ver_and_root_ver_and_owns_gen() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(360);
    crate::compute_hooks::run(fx.list as usize, true);

    // Pipeline change -> miss_ver_pver.
    roots::note_compute_pipeline(fx.list, true);
    let e0 = extra_counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let ed0 = delta7(e0, extra_counters_for_test());
    assert_eq!(ed0.4, 1, "pipeline bind must increment miss_ver_pver");

    // Root change -> miss_ver_rver.
    roots::invalidate_tables_for(fx.list);
    let e1 = extra_counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    let ed1 = delta7(e1, extra_counters_for_test());
    assert_eq!(ed1.5, 1, "barrier must increment miss_ver_rver");

    // Light PROT_NONE <-> PROT_READ flip preserves memo when owns_gen is enabled.
    crate::phys::vram_tiles::test_force_owns_gen(1);
    clear_caches_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    crate::phys::vram_tiles::test_store_map_prot_flip();
    let c = counters_for_test();
    crate::compute_hooks::run(fx.list as usize, true);
    assert_eq!(delta(c, counters_for_test()).0, 1, "light prot flip must keep memo hit");
    crate::phys::vram_tiles::test_force_owns_gen(0);

    force_for_test(None);
}

#[test]
fn hint_miss_breakdowns_and_nine_table_capture() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    clear_pending_frame_for_test();
    force_for_test(Some(true));
    let fx = Fixture::new(370);
    let extra: Vec<Vec<u8>> = (0..8).map(|_| vec![0u8; 32]).collect();
    for (i, t) in extra.iter().enumerate() {
        roots::set_for(fx.list, true, (i + 1) as u32, (t.as_ptr() as u64 + 31) & !31, true);
    }
    let h0 = hint_miss_counters_for_test();
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    assert_eq!(hint_miss_counters_for_test().0 - h0.0, 1, "first hint records hint_miss_list");
    assert_eq!(hint_miss_counters_for_test().9 - h0.9, 0, "9 tables fit in MAX_TABLES=16");
    let c0 = counters_for_test();
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    assert_eq!(delta(c0, counters_for_test()).3, 1, "9-table dispatch hits hint memo");
    let h1 = hint_miss_counters_for_test();
    roots::invalidate_tables_for(fx.list);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    assert_eq!(hint_miss_counters_for_test().3 - h1.3, 1, "barrier records hint_miss_rver");
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    let h2 = hint_miss_counters_for_test();
    table_cache::bump_range(fx.tbase, fx.tbase + 32);
    let _ = crate::dispatch_hint::hint_v2(fx.list as usize, None, false);
    assert_eq!(hint_miss_counters_for_test().5 - h2.5, 1, "table write records hint_miss_tables");
    force_for_test(None);
}

#[cfg(target_os = "linux")]
fn pin_core(core: usize) {
    // SAFETY: valid cpu_set_t for this thread on Linux.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Run: `taskset -c 0 cargo test -p victory-gpu --lib --release -- --ignored --nocapture bench_hooks_memo_v3`
#[test]
#[ignore = "timing: pinned-core CPU bench for VICTORY_HOOKS_MEMO_V3 off vs on"]
fn bench_hooks_memo_v3() {
    let _serial = crate::test_serial::lock();
    #[cfg(target_os = "linux")]
    pin_core(0);
    let fx = Fixture::new(201);
    crate::phys::vram_shadow::publish_for_test(fx.base + 0x6000, 0x1000);
    let iters = 200_000u64;

    let bench = |name: &str, f: &mut dyn FnMut()| {
        let mut ns = [0.0f64; 2];
        for round in 0..6 {
            for side in [round % 2, 1 - round % 2] {
                let on = side == 1;
                force_for_test(Some(on));
                clear_caches_for_test();
                for _ in 0..4_000 { f(); }
                let t0 = Instant::now();
                for _ in 0..iters { f(); }
                ns[side] += t0.elapsed().as_nanos() as f64 / iters as f64;
            }
        }
        let (off, on) = (ns[0] / 6.0, ns[1] / 6.0);
        let pct = (on - off) / off * 100.0;
        println!("{name:42}: off {off:7.1} ns | v3 {on:7.1} ns ({pct:+5.1}%)");
    };

    bench("compute_hooks::run(true)", &mut || {
        crate::compute_hooks::run(fx.list as usize, true);
    });
    bench("compute_hooks::run(false)", &mut || {
        crate::compute_hooks::run(fx.list as usize, false);
    });
    bench("dispatch_hint::hint_v2(Some)", &mut || {
        std::hint::black_box(crate::dispatch_hint::hint_v2(fx.list as usize, Some(fx.base), false));
    });
    bench("dispatch_hint::hint_run_v2(4)", &mut || {
        let mut out = smallvec::SmallVec::new();
        crate::dispatch_hint::hint_run_v2(fx.list as usize, fx.base, 16, 4, &mut out);
        std::hint::black_box(out);
    });
    bench("compute_hooks::run + hint_v2(Some)", &mut || {
        crate::compute_hooks::run(fx.list as usize, false);
        std::hint::black_box(crate::dispatch_hint::hint_v2(fx.list as usize, Some(fx.base), false));
    });
    bench("roots::flush_if_dirty(true, clean)", &mut || {
        std::hint::black_box(roots::flush_if_dirty(fx.list, true));
    });

    // Interleaved 16-list bench (proves 16-entry LRU TLS cache eliminates thrashing).
    let lists: Vec<Fixture> = (0..16u64).map(|i| Fixture::new(400 + i)).collect();
    let mut seq_idx = 0usize;
    let c0 = counters_for_test();
    bench("compute_hooks::run(16 lists interleaved)", &mut || {
        let f = &lists[seq_idx & 15];
        seq_idx = seq_idx.wrapping_add(1);
        crate::compute_hooks::run(f.list as usize, true);
    });
    let d_int = delta(c0, counters_for_test());
    let hit_pct = 100.0 * d_int.0 as f64 / (d_int.0 + d_int.1 + d_int.2).max(1) as f64;
    println!("  interleaved 16-list hit={hit_pct:.1}% ({}/{})", d_int.0, d_int.0 + d_int.1 + d_int.2);

    force_for_test(None);
}
