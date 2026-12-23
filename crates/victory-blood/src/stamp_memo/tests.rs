use super::*;

fn seal_of(i: u32, generation: u32) -> u32 {
    u32::from_le_bytes(*b"vSTM")
        ^ i.wrapping_mul(0x9E37_79B1)
        ^ generation.rotate_left(13).wrapping_mul(0x85EB_CA6B)
}

fn write_slot(table: &mut [u32], idx: usize, w1: u32, w2: u32, size: u32, dev: u64, word6: u32) {
    let o = idx * 8;
    table[o] = VIEW_TAG;
    table[o + 1] = w1;
    table[o + 2] = w2;
    table[o + 3] = size;
    table[o + 4] = dev as u32;
    table[o + 5] = (dev >> 32) as u32;
    table[o + 6] = word6;
    table[o + 7] = seal_of(w1, w2);
}

#[test]
fn put_lookup_rehash_round_trip() {
    let mut memo = BloodStampMemo::new(5, 13);
    assert_eq!(memo.capacity(), 32);
    for i in 1..=2000u32 {
        let w2 = (1u32 << 30) | i;
        let k = record_key(i, w2);
        memo.put(
            &StampHot {
                key: k,
                dev: 0xd000_0000 + u64::from(i) * 256,
                target: 0x6000_0000 + u64::from(i) * 256,
                gens: 7,
                size: 256,
                word6: i,
                flags: FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold {
                full: 512,
                owner_note: u64::from(i),
                ..Default::default()
            },
        );
    }
    assert_eq!(memo.len(), 2000);
    assert!(memo.capacity() >= 4096);
    for i in 1..=2000u32 {
        let w2 = (1u32 << 30) | i;
        let k = record_key(i, w2);
        let (_, h, c) = memo.lookup(k).expect("present");
        assert_eq!(h.dev, 0xd000_0000 + u64::from(i) * 256);
        assert_eq!(h.word6, i);
        assert_eq!(c.full, 512);
    }
    assert!(memo.lookup(record_key(99999, 1 << 30)).is_none());
}

#[test]
fn scan_batch_fast_path_and_slow_reasons() {
    let mut frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![0u32; EPOCH_LEN];
    let mut dirty = vec![0u64; DIRTY_WORDS];
    let mut unindexed = vec![!0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);

    // Slot 0: constant buffer view, already stamped (fast hit)
    let k0 = record_key(10, (1u32 << 30) | 1);
    memo.put(
        &StampHot {
            key: k0,
            dev: 0xd000_0100,
            target: 0x6000_0100,
            gens: 5,
            size: 256,
            word6: 0,
            flags: FLAG_HAS_TARGET,
            ..Default::default()
        },
        &StampCold::default(),
    );
    // Slot 1: kind-0 buffer view, already stamped (fast hit)
    let k1 = record_key(20, 2);
    frees[20] = 3;
    memo.put(
        &StampHot {
            key: k1,
            dev: 0xd000_0200,
            target: 0x6000_0200,
            gens: 5,
            size: 64,
            word6: 0,
            frees: 3,
            flags: FLAG_HAS_TARGET | FLAG_KIND0,
            ..Default::default()
        },
        &StampCold::default(),
    );
    // Slot 2: zero slot (skipped)
    // Slot 3: placed texture, clean, same frame (fast hit)
    let tex_key = 0x70_0001_0000usize;
    let eb = (((tex_key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;
    epochs[eb] = 9;
    let k3 = record_key(30, (2u32 << 30) | 3);
    memo.put(
        &StampHot {
            key: k3,
            dev: 0,
            target: 0,
            gens: 5,
            frame: 12,
            size: 0,
            word6: 0x1234,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ,
            epoch0: 9,
            ..Default::default()
        },
        &StampCold {
            key0: tex_key as u64,
            tex: 0x1234,
            ..Default::default()
        },
    );
    // Slot 4: constant buffer view, needs write (wrong dev in slot -> slow)
    // Slot 5: missing from memo (slow)
    // Slot 6: foreign tag (stop!)
    // Slot 7: after foreign (must NOT be scanned)

    let mut table = vec![0u32; 8 * 8];
    write_slot(&mut table, 0, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 0);
    write_slot(&mut table, 1, 20, 2, 64, 0xd000_0200, 0);
    write_slot(&mut table, 3, 30, (2u32 << 30) | 3, 0, 0, 0x1234);
    write_slot(&mut table, 4, 10, (1u32 << 30) | 1, 256, 0xdead_beef, 0);
    write_slot(&mut table, 5, 99, (1u32 << 30) | 9, 256, 0, 0);
    table[6 * 8] = 0x1234_5678;
    write_slot(&mut table, 7, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 0);

    let params = ScanParams {
        cur_gens: 5,
        cur_frame: 12,
        win_base: 0,
        win_size: 0,
        table_addr: 0,
        heap_start: 0,
        heap_end: 0,
        heap_stride: 32,
        cfg_flags: CFG_DIRTY_ANY
            | CFG_DIRTY_FILTER
            | CFG_KIND0_ON
            | CFG_TABLE_ALIGNED
            | CFG_TRACK_UNINDEXED,
        ..Default::default()
    };
    let mut slow = [0u32; 16];
    let stats = unsafe {
        memo.scan_batch(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            table.as_ptr(),
            8,
            &params,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats.scanned_len, 7);
    assert!(stats.stopped_foreign);
    assert_eq!(stats.zeros, 1);
    assert_eq!(stats.hits, 3);
    assert_eq!(stats.kind0_hits, 1);
    assert_eq!(&slow[..stats.slow_count], &[4, 5]);

    // Mark dirty bit for tex_key -> slot 3 goes slow.
    let mut x = tex_key as u64 >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    let db = ((x >> 32) as usize) & 0x0f_ffff;
    dirty[db >> 6] |= 1u64 << (db & 63);
    let stats2 = unsafe {
        memo.scan_batch(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            table.as_ptr(),
            8,
            &params,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats2.hits, 2);
    assert_eq!(&slow[..stats2.slow_count], &[3, 4, 5]);

    // Clear unindexed bit -> buffer slots 0, 1 go slow.
    unindexed.fill(0);
    let stats3 = unsafe {
        memo.scan_batch(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            table.as_ptr(),
            8,
            &params,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats3.hits, 0);
    assert_eq!(&slow[..stats3.slow_count], &[0, 1, 3, 4, 5]);
}

#[test]
fn scan_batch_mixed_heap_indexed_and_unindexed() {
    let frees = vec![0u32; FREES_LEN];
    let epochs = vec![0u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let unindexed = vec![!0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);

    let mut table = vec![0u32; 8 * 8];
    for i in 0..7u32 {
        let w1 = 100 + i;
        let w2 = (1u32 << 30) | (i + 1);
        let k = record_key(w1, w2);
        memo.put(
            &StampHot {
                key: k,
                dev: 0xd100_0000 + u64::from(i) * 256,
                target: 0x6100_0000 + u64::from(i) * 256,
                gens: 9,
                size: 256,
                word6: i,
                flags: FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold::default(),
        );
        write_slot(&mut table, i as usize, w1, w2, 256, 0xd100_0000 + u64::from(i) * 256, i);
    }
    // Foreign terminator at slot 7
    table[7 * 8] = 0xdead_beef;

    // Place table inside heap [0xf400_0000, 0xf400_2000). Mark slots 0, 1, 3, 5, 6 transient;
    // leave slots 2, 4 indexed.
    let heap_start = 0xf400_0000u64;
    let table_addr = heap_start + 64 * 32; // starts at heap slot index 64 (word 1, bit 0)
    let mut trans_bits = vec![0u64; 8];
    for &s in &[0usize, 1, 3, 5, 6] {
        let idx = 64 + s;
        trans_bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    let params = ScanParams {
        cur_gens: 9,
        cur_frame: 1,
        win_base: 0,
        win_size: 0,
        table_addr,
        heap_start,
        heap_end: heap_start + 0x2000,
        heap_stride: 32,
        cfg_flags: CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TRANS_ON,
        ..Default::default()
    };
    let mut slow = [0u32; 16];
    let stats = unsafe {
        memo.scan_batch_with_trans(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            trans_bits.as_ptr(),
            trans_bits.len(),
            table.as_ptr(),
            8,
            &params,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats.scanned_len, 8);
    assert!(stats.stopped_foreign);
    assert_eq!(stats.hits, 5);
    assert_eq!(&slow[..stats.slow_count], &[2, 4]);

    // With CFG_TRANS_ON off, every overlapping heap slot must go slow.
    let mut params_off = params;
    params_off.cfg_flags &= !CFG_TRANS_ON;
    let stats_off = unsafe {
        memo.scan_batch_with_trans(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            trans_bits.as_ptr(),
            trans_bits.len(),
            table.as_ptr(),
            8,
            &params_off,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats_off.hits, 0);
    assert_eq!(&slow[..stats_off.slow_count], &[0, 1, 2, 3, 4, 5, 6]);

    // Slot past heap_end (table straddles heap end at slot 4) stays unindexed outside heap.
    let mut params_straddle = params;
    params_straddle.heap_end = table_addr + 4 * 32;
    let stats_st = unsafe {
        memo.scan_batch_with_trans(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            trans_bits.as_ptr(),
            trans_bits.len(),
            table.as_ptr(),
            8,
            &params_straddle,
            &mut slow,
        )
    }
    .expect("scan ok");
    // Slots 0,1,3 transient; slot 2 indexed; slots 4,5,6 outside heap -> unindexed hits!
    assert_eq!(stats_st.hits, 6);
    assert_eq!(&slow[..stats_st.slow_count], &[2]);

    // Non-32 stride fallback: stride=64 makes odd relative slots indexed.
    let mut params_s64 = params;
    params_s64.heap_stride = 64;
    params_s64.table_addr = heap_start; // slots 0..7 at offsets 0, 32, 64, 96, ...
    trans_bits.fill(!0u64);
    let stats_s64 = unsafe {
        memo.scan_batch_with_trans(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            trans_bits.as_ptr(),
            trans_bits.len(),
            table.as_ptr(),
            8,
            &params_s64,
            &mut slow,
        )
    }
    .expect("scan ok");
    assert_eq!(stats_s64.hits, 4);
    assert_eq!(&slow[..stats_s64.slow_count], &[1, 3, 5]);
}

#[test]
fn l0_cache_and_find_match_lookup_across_zero_key_clear_and_grow() {
    let mut memo = BloodStampMemo::new(5, 10);
    // Key 0 must never falsely hit an empty L0 slot.
    assert!(memo.lookup(0).is_none());
    assert!(memo.lookup_uncached(0).is_none());

    memo.put(
        &StampHot { key: 0, dev: 0x1000, size: 64, ..Default::default() },
        &StampCold { full: 128, ..Default::default() },
    );
    // First lookup populates L0; second hits L0; both must match uncached lookup.
    let r1 = memo.lookup(0).expect("key 0 present");
    let r2 = memo.lookup(0).expect("key 0 L0 hit");
    assert_eq!(r1, r2);
    assert_eq!(Some(r1), memo.lookup_uncached(0));

    // In-place updates must be visible immediately through L0.
    assert!(memo.update_frame(r1.0, 0, 77));
    assert_eq!(memo.lookup(0).unwrap().1.frame, 77);
    assert!(memo.update_tile(r1.0, 0, 99, 5));
    let updated = memo.lookup(0).unwrap();
    assert_eq!(updated.2.tile_gen, 99);
    assert_eq!(updated.2.tile_mirrors, 5);
    assert_eq!(memo.lookup_uncached(0), Some(updated));

    // Trigger multiple grows while checking parity with uncached lookup.
    for i in 1..=200u64 {
        memo.put(
            &StampHot { key: i, dev: 0x2000 + i * 32, size: 32, ..Default::default() },
            &StampCold { full: i as u32, ..Default::default() },
        );
    }
    for i in 0..=200u64 {
        let a = memo.lookup(i);
        let b = memo.lookup(i);
        let c = memo.lookup_uncached(i);
        assert_eq!(a, c, "key {i} mismatch after grow");
        assert_eq!(b, c, "key {i} L0 mismatch after grow");
    }

    // Clear invalidates L0 and empties the table.
    memo.clear();
    assert!(memo.lookup(0).is_none());
    assert!(memo.lookup(42).is_none());
    assert!(memo.lookup_uncached(42).is_none());
    assert!(memo.find_ref(0).is_none());
    assert!(memo.find_hot(42).is_none());
}

#[test]
fn find_ref_and_find_hot_match_lookup() {
    let mut memo = BloodStampMemo::new(5, 10);
    for i in 0..100u64 {
        memo.put(
            &StampHot { key: i * 17, dev: 0x3000 + i * 16, size: 128, ..Default::default() },
            &StampCold { key0: 0x8000 + i, full: i as u32, ..Default::default() },
        );
    }
    for i in 0..100u64 {
        let k = i * 17;
        let expected = memo.lookup(k).expect("present");
        let (s1, h1, c1) = memo.find_ref(k).expect("find_ref");
        assert_eq!((s1, *h1, *c1), expected);
        let (s2, h2) = memo.find_hot(k).expect("find_hot");
        assert_eq!((s2, *h2), (expected.0, expected.1));
    }
    assert!(memo.find_ref(999_999).is_none());
    assert!(memo.find_hot(999_999).is_none());
}

#[path = "record_tests.rs"]
mod record;
