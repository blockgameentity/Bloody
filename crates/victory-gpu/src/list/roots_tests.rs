use super::*;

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
        assert!(t.lists[&(list as usize)].offsets[0].is_some());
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
}
