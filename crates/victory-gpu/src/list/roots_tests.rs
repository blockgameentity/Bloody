use super::*;

thread_local! {
    /// Every slice `write_and_record` wrote on this thread: its inputs and words.
    pub(in crate::list) static WRITTEN: std::cell::RefCell<Vec<Written>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Whether [`WRITTEN`] records (off for the other tests and the benches: it doubles the work).
    pub(in crate::list) static RECORDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Every list's entry as one map, for `f` (the store keeps them in shards).
struct Tables {
    lists: store::Lists,
}

fn with_tables<R>(f: impl FnOnce(&mut Tables) -> R) -> R {
    let mut t = Tables { lists: store::take_all() };
    let r = f(&mut t);
    store::put_all(t.lists);
    r
}

#[test]
fn per_list_roots_are_isolated_and_cleared_on_reset_or_sig_change() {
    let _serial = crate::test_serial::lock();
    let a = 0x1001 as super::super::This;
    let b = 0x1002 as super::super::This;
    set_for(a, false, 0, 0xAAAA_0000, false);
    set_for(b, false, 1, 0xBBBB_0000, false);
    set_for(a, true, 2, 0xCCCC_0000, false);

    with_tables(|t| {
        assert_eq!(t.lists[&(a as usize)].roots[0][0], Root::Address(0xAAAA_0000));
        assert_eq!(t.lists[&(a as usize)].roots[0][1], Root::None);
        assert_eq!(t.lists[&(b as usize)].roots[0][0], Root::None);
        assert_eq!(t.lists[&(b as usize)].roots[0][1], Root::Address(0xBBBB_0000));
    });

    clear_kind(a, false);
    with_tables(|t| {
        assert_eq!(t.lists[&(a as usize)].roots[0][0], Root::None);
        assert_eq!(t.lists[&(a as usize)].roots[1][2], Root::Address(0xCCCC_0000));
        assert_eq!(t.lists[&(b as usize)].roots[0][1], Root::Address(0xBBBB_0000));
    });

    clear_list(a);
    drop_list(b);
    with_tables(|t| {
        assert!(!t.lists.contains_key(&(a as usize)));
        assert!(!t.lists.contains_key(&(b as usize)));
    });
}

#[test]
fn same_root_signature_preserves_slot4_constants_and_different_clears() {
    let _serial = crate::test_serial::lock();
    let list = 0x2001 as super::super::This;
    let sig_a = 0xAA00 as super::super::This;
    let sig_b = 0xBB00 as super::super::This;
    clear_list(list);

    // Bind sig_a and set graphics slot-4 inline constants + compute slot-2.
    set_root_signature(list, false, sig_a);
    set_constants_for(list, false, 4, 0, &[0x1000_3493, 0x02d3_ad30]);
    set_for(list, true, 2, 0xCAFE_0000, false);

    // Re-binding the SAME root signature must preserve slot-4 constants.
    set_root_signature(list, false, sig_a);
    with_tables(|t| {
        let e = &t.lists[&(list as usize)];
        assert_eq!(e.roots[0][4], Root::Constants);
        let (_, (words, len)) = e.constants[0]
            .iter()
            .find(|(s, _)| *s == 4)
            .copied()
            .expect("rc4 kept");
        assert_eq!((words[0], words[1], len), (0x1000_3493, 0x02d3_ad30, 2));
    });

    // Binding a DIFFERENT root signature clears graphics slot-4 but keeps compute.
    set_root_signature(list, false, sig_b);
    with_tables(|t| {
        let e = &t.lists[&(list as usize)];
        assert_eq!(e.roots[0][4], Root::None);
        assert!(e.constants[0].is_empty());
        assert_eq!(e.roots[1][2], Root::Address(0xCAFE_0000));
    });

    drop_list(list);
}

#[test]
fn dirty_tracking_coalesces_root_sets_and_skips_unchanged_rebinds() {
    let _serial = crate::test_serial::lock();
    let list = 0x3001 as super::super::This;
    clear_list(list);
    let buf_a = [0u32; 8];
    let buf_b = [0u32; 8];
    let addr_a = buf_a.as_ptr() as u64;
    let addr_b = buf_b.as_ptr() as u64;

    // Multiple root sets coalesce into a single dirty flag.
    set_for(list, false, 0, addr_a, false);
    set_for(list, false, 1, addr_b, false);
    set_constants_for(list, false, 4, 0, &[7, 8]);
    with_tables(|t| {
        assert!(t.lists[&(list as usize)].dirty[0]);
        assert!(!t.lists[&(list as usize)].dirty[1]);
    });

    // First flush publishes once and clears dirty.
    assert!(flush_if_dirty(list, false).is_some());
    with_tables(|t| {
        assert!(!t.lists[&(list as usize)].dirty[0]);
        assert!(t.lists[&(list as usize)].meta.offset(0).is_some());
    });

    // Re-setting identical values does NOT re-dirty the bind point.
    set_for(list, false, 0, addr_a, false);
    set_constants_for(list, false, 4, 0, &[7, 8]);
    with_tables(|t| {
        assert!(!t.lists[&(list as usize)].dirty[0]);
    });
    assert!(flush_if_dirty(list, false).is_none());

    // Changing a single value marks it dirty again.
    set_constants_for(list, false, 4, 1, &[9]);
    with_tables(|t| {
        assert!(t.lists[&(list as usize)].dirty[0]);
    });
    assert!(flush_if_dirty(list, false).is_some());

    drop_list(list);
}

#[test]
fn table_stamp_cache_avoids_rescan_until_invalidated() {
    let _serial = crate::test_serial::lock();
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let list = 0x3002 as super::super::This;
    clear_list(list);
    let mut buf = [[0u32; 8]; 2];
    buf[0][0] = 0x4549_5676;
    buf[0][1] = 0x0010_0000;
    buf[0][2] = 0x4001_0000;
    buf[0][7] = super::super::seal_of(buf[0][1], buf[0][2]);
    let addr = buf.as_ptr() as u64;

    // First bind stamps slot 0 and caches `addr` on `list`.
    set_for(list, false, 1, addr, true);
    assert_eq!(buf[0][4], 0x0010_0000);

    // Overwrite stamped word +16 without bumping generation: cached bind skips rescan.
    buf[0][4] = 0xDEAD_BEEF;
    set_for(list, false, 1, addr, true);
    assert_eq!(buf[0][4], 0xDEAD_BEEF, "cache hit skipped redundant scan");

    // Per-list invalidation (barrier/copy) forces a fresh stamp.
    invalidate_tables_for(list);
    set_for(list, false, 1, addr, true);
    assert_eq!(buf[0][4], 0x0010_0000, "re-stamped after per-list invalidation");

    // Global generation bump (descriptor write) also forces a fresh stamp.
    buf[0][4] = 0xDEAD_BEEF;
    table_cache::bump_generation();
    set_for(list, false, 1, addr, true);
    assert_eq!(buf[0][4], 0x0010_0000, "re-stamped after descriptor write");

    drop_list(list);
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
}

/// One slice `write_and_record` wrote: `(compute, words, the words the uncached lookups gave then)`.
pub(super) type Written = (bool, Vec<(u32, u64)>, Vec<(u32, u64)>);

/// A recorded sequence of root sets over three lists and two imports (one replaced midway, one
/// dropped, a slot outside both): every slice's words are the ones the uncached lookups give for
/// the same roots, and the last-set view reads back what the old shared table held.
#[test]
fn published_words_equal_the_uncached_lookups_through_import_changes() {
    let _serial = crate::test_serial::lock();
    // No import is made here (and no device opened for one): the tables are the test's own.
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    use crate::resource::{hold_import, retire_imports};
    let mem = vec![0u64; (8 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    let (a_lo, b_lo) = (base, base + (2 << 20));
    hold_import(a_lo, 2 << 20, 31, 0xd700_0000_0000);
    hold_import(b_lo, 2 << 20, 32, 0xd780_0000_0000);
    let outside = base + (6 << 20);
    let lists = [0x9001 as super::super::This, 0x9002 as super::super::This, 0x9003 as super::super::This];
    for &l in &lists {
        clear_list(l);
    }
    crate::resource::ROOT_FAST.with(|c| c.set(0));
    WRITTEN.with(|w| w.borrow_mut().clear());
    RECORDING.with(|r| r.set(true));
    let saved_last = store::last(0);
    store::set_last_all(0, &[Root::None; store::SLOTS]);
    let mut expect_last = [Root::None; store::SLOTS];
    for d in 0..300u64 {
        let list = lists[(d % 3) as usize];
        let compute = d % 7 == 0;
        let cb = a_lo + (d % 97) * 256;
        let table = b_lo + (d % 13) * 4096;
        let third = if d % 5 == 0 { outside } else { a_lo + 0x100 };
        set_for(list, compute, 0, cb, false);
        set_for(list, compute, 1, table, false);
        set_for(list, compute, 2, third, false);
        set_constants_for(list, compute, 3, (d % 3) as u32, &[d as u32, 1, 2]);
        if !compute {
            expect_last[0] = Root::Address(cb);
            expect_last[1] = Root::Address(table);
            expect_last[2] = Root::Address(third);
            expect_last[3] = Root::Constants;
        }
        let _ = flush_if_dirty(list, compute);
        if d == 120 {
            // The import under `a` moves: every thread's cached range is stale now.
            retire_imports(a_lo, a_lo + (2 << 20));
            hold_import(a_lo, 2 << 20, 33, 0xd7c0_0000_0000);
        }
        if d == 200 {
            retire_imports(b_lo, b_lo + (2 << 20));
        }
    }
    RECORDING.with(|r| r.set(false));
    let written = WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()));
    let fast = crate::resource::ROOT_FAST.with(std::cell::Cell::get);
    assert!(fast > 400, "most slots answered from the thread's ranges: {fast}");
    assert!(written.len() >= 290, "a publish per draw: {}", written.len());
    for (i, (_, words, uncached)) in written.iter().enumerate() {
        assert_eq!(words, uncached, "slice {i}");
    }
    // After the move slot 0 reads the new import; with `b` gone the table slot is the title's pointer.
    let (_, last, _) = written.last().unwrap();
    assert!(last.iter().any(|&(s, w)| s == 0 && w >> 40 == 0xd7c0_0000_0000 >> 40), "{last:x?}");
    assert!(last.iter().any(|&(s, w)| s == 1 && w == b_lo + (299 % 13) * 4096), "{last:x?}");
    assert_eq!(store::last(0), expect_last);
    assert_eq!(parameters(false), store::collect_roots(&expect_last).to_vec());
    store::set_last_all(0, &saved_last);
    for &l in &lists {
        clear_list(l);
    }
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(false));
    retire_imports(a_lo, a_lo + (2 << 20));
    drop(mem);
}

/// The same draws with `VICTORY_ROOT_WORD_REUSE`: each slice still holds the words of the uncached lookups.
#[test]
fn published_words_equal_the_uncached_lookups_with_word_reuse() {
    use crate::resource::root_memo::{TEST, TEST_REUSED};
    TEST.with(|t| t.set(Some(true)));
    published_words_equal_the_uncached_lookups_through_import_changes();
    TEST.with(|t| t.set(None));
    let reused = TEST_REUSED.with(std::cell::Cell::get);
    assert!(reused > 200, "words were reused: {reused}");
}

#[test]
fn parameters_of_reads_the_lists_own_roots_not_the_last_thread_to_set_one() {
    let _serial = crate::test_serial::lock();
    // clear_list intentionally leaves the process-wide fallback intact.
    let saved = store::last(which(true));
    store::set_last_all(which(true), &[Root::None; store::SLOTS]);
    let a = 0x2001 as super::super::This;
    let b = 0x2002 as super::super::This;
    set_for(a, true, 0, 0xAAAA_0000, false);
    set_for(b, true, 0, 0xBBBB_0000, false);
    // The global snapshot is whoever set last; the list's own view is its own.
    assert_eq!(parameters(true), vec![(0, 0xBBBB_0000)]);
    assert_eq!(parameters_of(a, true), vec![(0, 0xAAAA_0000)]);
    assert_eq!(parameters_of(b, true), vec![(0, 0xBBBB_0000)]);
    // A list that set nothing falls back to the snapshot.
    assert_eq!(parameters_of(0x2003 as super::super::This, true), vec![(0, 0xBBBB_0000)]);
    clear_list(a);
    clear_list(b);
    store::set_last_all(which(true), &saved);
}

/// Two lists recorded interleaved (the Subrender jobs): every consumer that asks per list
/// (`taint`, the indirect audit) must see its own tables at each point, whoever set last.
#[test]
fn parameters_in_is_per_list_per_bind_point_under_interleaved_recording() {
    let _serial = crate::test_serial::lock();
    let a = 0x2101 as super::super::This;
    let b = 0x2102 as super::super::This;
    let none = 0x2103 as super::super::This;
    set_for(a, true, 0, 0xA000_0000, true);
    set_for(b, true, 0, 0xB000_0000, true);
    set_for(a, true, 3, 0xA300_0000, true);
    set_for(b, false, 1, 0xB100_0000, true);
    set_for(a, false, 2, 0xA200_0000, true);
    // The global snapshot is a mix of both lists; each list's own view is exact.
    assert_eq!(parameters_in(a, true), vec![(0, 0xA000_0000), (3, 0xA300_0000)]);
    assert_eq!(parameters_in(b, true), vec![(0, 0xB000_0000)]);
    assert_eq!(parameters_in(a, false), vec![(2, 0xA200_0000)]);
    assert_eq!(parameters_in(b, false), vec![(1, 0xB100_0000)]);
    assert_ne!(parameters(true), parameters_in(a, true));
    // A list that set nothing names nothing (unlike `parameters_of`, no fallback).
    assert!(parameters_in(none, true).is_empty());
    // A reset forgets only that list.
    clear_list(a);
    assert!(parameters_in(a, true).is_empty());
    assert_eq!(parameters_in(b, true), vec![(0, 0xB000_0000)]);
    clear_list(b);
}

#[test]
fn set_last_skips_seqlock_bump_on_identical_root_and_preserves_lww() {
    let _serial = crate::test_serial::lock();
    let slot = 17usize;
    let saved = store::last(0);

    // Distinct write bumps seq by 2; repeating the same root keeps seq unchanged.
    store::set_last(0, slot, Root::Address(0x1111_0000));
    let seq1 = store::last_seq_of(0, slot);
    store::set_last(0, slot, Root::Address(0x1111_0000));
    assert_eq!(store::last_seq_of(0, slot), seq1, "identical Address must skip seqlock write");
    assert_eq!(store::last(0)[slot], Root::Address(0x1111_0000));

    // Different address bumps seq by 2.
    store::set_last(0, slot, Root::Address(0x2222_0000));
    let seq2 = store::last_seq_of(0, slot);
    assert_eq!(seq2, seq1 + 2);

    // Cross-thread LWW: another thread overwrites with 0x3333_0000, then this thread re-writes
    // 0x2222_0000; stamp refresh (without seq bump) must let this thread win again.
    std::thread::spawn(move || {
        store::set_last(0, slot, Root::Address(0x3333_0000));
    })
    .join()
    .unwrap();
    assert_eq!(store::last(0)[slot], Root::Address(0x3333_0000));
    store::set_last(0, slot, Root::Address(0x2222_0000));
    assert_eq!(store::last_seq_of(0, slot), seq2, "stamp-only refresh skips seq bump");
    assert_eq!(store::last(0)[slot], Root::Address(0x2222_0000));

    // Switching to None bumps seq; repeating None skips seq bump.
    store::set_last(0, slot, Root::None);
    let seq3 = store::last_seq_of(0, slot);
    assert_eq!(seq3, seq2 + 2);
    store::set_last(0, slot, Root::None);
    assert_eq!(store::last_seq_of(0, slot), seq3, "identical None must skip seqlock write");

    // set_last_all also skips seq bumps on unchanged slots.
    let mut all = store::last(0);
    all[slot] = Root::None;
    store::set_last_all(0, &all);
    assert_eq!(store::last_seq_of(0, slot), seq3, "set_last_all skips unchanged slot");

    store::set_last_all(0, &saved);
}

#[test]
fn set_for_tracks_masks_cleanly_on_redundant_rebinds_and_kind_changes() {
    let _serial = crate::test_serial::lock();
    let list = 0x3099 as super::super::This;
    clear_list(list);
    let buf = [0u32; 8];
    let addr = buf.as_ptr() as u64;
    let bit = 1u64 << 3;

    // Bind non-table address: addr_mask set, table_mask clear.
    set_for(list, false, 3, addr, false);
    assert!(flush_if_dirty(list, false).is_some());
    with_tables(|t| {
        let e = &t.lists[&(list as usize)];
        assert_eq!(e.addr_mask[0] & bit, bit);
        assert_eq!(e.table_mask[0] & bit, 0);
        assert!(!e.dirty[0]);
    });

    // Redundant re-bind keeps dirty false and masks identical.
    set_for(list, false, 3, addr, false);
    with_tables(|t| {
        let e = &t.lists[&(list as usize)];
        assert_eq!(e.addr_mask[0] & bit, bit);
        assert_eq!(e.table_mask[0] & bit, 0);
        assert!(!e.dirty[0]);
    });

    // Switching to constants clears both masks.
    set_constants_for(list, false, 3, 0, &[42, 43]);
    with_tables(|t| {
        let e = &t.lists[&(list as usize)];
        assert_eq!(e.addr_mask[0] & bit, 0);
        assert_eq!(e.table_mask[0] & bit, 0);
        assert_eq!(e.roots[0][3], Root::Constants);
        assert!(e.dirty[0]);
    });

    clear_list(list);
}

#[test]
fn cached_publish_observes_cross_thread_mutation_and_reset() {
    let _serial = crate::test_serial::lock();
    let id = 0xead0_7700usize;
    let list = id as crate::object::This;
    clear_list(list);
    set_constants_for(list, false, 0, 0, &[7]);
    flush_if_dirty(list, false);
    assert!(cached(id, 0, false).is_some());
    std::thread::spawn(move || {
        set_constants_for(id as crate::object::This, false, 0, 0, &[8]);
    }).join().unwrap();
    assert!(cached(id, 0, false).is_none());
    assert!(flush_if_dirty(list, false).is_some());
    assert!(cached(id, 0, false).is_some());
    std::thread::spawn(move || clear_list(id as crate::object::This)).join().unwrap();
    assert!(cached(id, 0, false).is_none());
}

#[test]
fn cached_publish_does_not_skip_owed_tables_at_dispatch() {
    let _serial = crate::test_serial::lock();
    let id = 0xead0_7710usize;
    let list = id as crate::object::This;
    clear_list(list);
    set_constants_for(list, true, 0, 0, &[7]);
    flush_if_dirty(list, true);
    owed::FORCE.store(1, std::sync::atomic::Ordering::Relaxed);
    owed::set_compute_state(list, true);
    with_list(id, |m| assert!(owed::note_set(m.get_mut(&id).unwrap(), 1, 3, true)));
    owed::set_compute_state(list, false);
    assert!(cached(id, 1, false).is_some());
    assert!(cached(id, 1, true).is_none());
    flush_if_dirty(list, true);
    assert!(cached(id, 1, true).is_some());
    owed::FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
    clear_list(list);
}
