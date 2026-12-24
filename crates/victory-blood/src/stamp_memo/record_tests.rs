use super::*;

#[test]
fn scan_batch_record_matches_scan_batch_and_emits_tex_keys() {
    let mut frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![0u32; EPOCH_LEN];
    let mut dirty = vec![0u64; DIRTY_WORDS];
    let unindexed = vec![!0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);

    let eb = |key: u64| ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;
    let db = |key: u64| {
        let mut x = key >> 4;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        ((x >> 32) as usize) & 0x0f_ffff
    };

    // Slot 0: CBV hit
    let k0 = record_key(10, (1u32 << 30) | 1);
    memo.put(
        &StampHot {
            key: k0,
            dev: 0xd000_0100,
            target: 0x6000_0100,
            gens: 5,
            size: 256,
            word6: 16,
            flags: FLAG_HAS_TARGET,
            ..Default::default()
        },
        &StampCold::default(),
    );
    // Slot 1: single-key placed texture hit (volatile)
    let tk1 = 0x70_0001_0000u64;
    epochs[eb(tk1)] = 4;
    let k1 = record_key(20, (2u32 << 30) | 2);
    memo.put(
        &StampHot {
            key: k1,
            frame: 12,
            word6: 0x1111,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_VOLATILE,
            epoch0: 4,
            ..Default::default()
        },
        &StampCold { key0: tk1, tex: 0x1111, ..Default::default() },
    );
    // Slot 2: dual-key placed texture hit (non-volatile)
    let tk2a = 0x70_0002_0000u64;
    let tk2b = 0x70_0003_0000u64;
    epochs[eb(tk2a)] = 7;
    epochs[eb(tk2b)] = 8;
    let k2 = record_key(30, (2u32 << 30) | 3);
    memo.put(
        &StampHot {
            key: k2,
            frame: 12,
            word6: 0x2222,
            flags: FLAG_HAS_KEYS | FLAG_HAS_KEY1 | FLAG_TEX_NZ,
            epoch0: 7,
            epoch1: 8,
            ..Default::default()
        },
        &StampCold { key0: tk2a, key1: tk2b, tex: 0x2222, ..Default::default() },
    );
    // Slot 3: kind0 texture hit with stale frame -> slow
    let tk3 = 0x70_0004_0000u64;
    epochs[eb(tk3)] = 1;
    frees[40] = 2;
    let k3 = record_key(40, 4);
    memo.put(
        &StampHot {
            key: k3,
            frame: 11,
            frees: 2,
            word6: 0x3333,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_KIND0,
            epoch0: 1,
            ..Default::default()
        },
        &StampCold { key0: tk3, tex: 0x3333, ..Default::default() },
    );
    // Slot 4: texture with dirty bit set -> slow
    let tk4 = 0x70_0005_0000u64;
    epochs[eb(tk4)] = 3;
    let d4 = db(tk4);
    dirty[d4 >> 6] |= 1u64 << (d4 & 63);
    let k4 = record_key(50, (2u32 << 30) | 5);
    memo.put(
        &StampHot {
            key: k4,
            frame: 12,
            word6: 0x4444,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ,
            epoch0: 3,
            ..Default::default()
        },
        &StampCold { key0: tk4, tex: 0x4444, ..Default::default() },
    );

    let mut table = vec![0u32; 8 * 8];
    write_slot(&mut table, 0, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 16);
    write_slot(&mut table, 1, 20, (2u32 << 30) | 2, 0, 0, 0x1111);
    write_slot(&mut table, 2, 30, (2u32 << 30) | 3, 0, 0, 0x2222);
    write_slot(&mut table, 3, 40, 4, 0, 0, 0x3333);
    write_slot(&mut table, 4, 50, (2u32 << 30) | 5, 0, 0, 0x4444);
    // Slot 5: zero
    // Slot 6: foreign terminator
    table[6 * 8] = 0x9999_1111;

    let base_params = ScanParams {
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

    // 1. Parity with Blood kernel when CFG_RECORDING is clear.
    let mut slow_b = [0u32; 16];
    let mut slow_r = [0u32; 16];
    let mut tex_r = [RecordedTex::default(); 16];
    let sb = unsafe {
        memo.scan_batch(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            table.as_ptr(),
            8,
            &base_params,
            &mut slow_b,
        )
    }
    .expect("blood scan");
    let sr = unsafe {
        memo.scan_batch_record_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            std::ptr::null(),
            0,
            table.as_ptr(),
            8,
            &base_params,
            slow_r.as_mut_ptr(),
            slow_r.len(),
            tex_r.as_mut_ptr(),
            tex_r.len(),
        )
    }
    .expect("record scan");
    assert_eq!(sb, sr);
    assert_eq!(&slow_b[..sb.slow_count], &slow_r[..sr.slow_count]);

    // 2. With CFG_RECORDING set, texture hits complete in-batch and emit RecordedTex.
    let mut rec_params = base_params;
    rec_params.cfg_flags |= CFG_RECORDING;
    let sr_rec = unsafe {
        memo.scan_batch_record_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            std::ptr::null(),
            0,
            table.as_ptr(),
            8,
            &rec_params,
            slow_r.as_mut_ptr(),
            slow_r.len(),
            tex_r.as_mut_ptr(),
            tex_r.len(),
        )
    }
    .expect("rec scan");
    assert_eq!(sr_rec.scanned_len, 7);
    assert!(sr_rec.stopped_foreign);
    assert_eq!(sr_rec.zeros, 1);
    assert_eq!(sr_rec.hits, 3);
    assert_eq!(&slow_r[..sr_rec.slow_count], &[3, 4]);
    assert_eq!(
        &tex_r[..sr_rec.tex_count],
        &[
            RecordedTex { key: tk1, epoch: 4, volatile: 1 },
            RecordedTex { key: tk2a, epoch: 7, volatile: 0 },
            RecordedTex { key: tk2b, epoch: 8, volatile: 0 },
        ]
    );

    // 3. When out_tex_cap is too small for slot 2's 2 keys, slot 2 falls to out_slow.
    let sr_cap = unsafe {
        memo.scan_batch_record_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            std::ptr::null(),
            0,
            table.as_ptr(),
            8,
            &rec_params,
            slow_r.as_mut_ptr(),
            slow_r.len(),
            tex_r.as_mut_ptr(),
            2,
        )
    }
    .expect("cap scan");
    assert_eq!(sr_cap.hits, 2);
    assert_eq!(&slow_r[..sr_cap.slow_count], &[2, 3, 4]);
    assert_eq!(sr_cap.tex_count, 1);
    assert_eq!(tex_r[0], RecordedTex { key: tk1, epoch: 4, volatile: 1 });
}

#[test]
fn tile_proof_requires_current_generations_whole_extent_and_page_mark() {
    let frees = vec![0u32; FREES_LEN];
    let epochs = vec![0u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let mut unindexed = vec![0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);
    let mut table = [0u32; 8];
    let mut params = ScanParams {
        win_base: 0xd000_0000, win_size: 0x20000, tile_gen: 12, tile_mirrors: 5,
        cfg_flags: CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, ..Default::default()
    };
    let target = 0x1_ff00;
    let dev = params.win_base + 0xff00;
    for (generation, mirrors, size, full, marked, hits) in [
        (12, 5, 256, 256, true, 1),
        (12, 5, 257, 257, true, 0), // interior tile needs another mark
        (12, 5, 256, 257, true, 0),
        (12, 5, 256, 256, false, 0),
        (14, 5, 256, 256, true, 0),
        (12, 6, 256, 256, true, 0),
        (13, 5, 256, 256, true, 0),
        (12, 5, 256, 0, true, 0), // import generation alone is insufficient in the window
    ] {
        params.tile_gen = generation;
        params.tile_mirrors = mirrors;
        unindexed[0] = if marked { 1 << (target >> 12) } else { 0 };
        memo.put(&StampHot {
            key: record_key(1, 1 << 30), dev, target, size,
            gens: if full == 0 { params.cur_gens } else { u64::MAX },
            flags: if full == 0 { FLAG_HAS_TARGET } else { FLAG_HAS_TILE | FLAG_HAS_TARGET }, ..Default::default()
        }, &StampCold { tile_gen: 12, tile_mirrors: 5, full, ..Default::default() });
        write_slot(&mut table, 0, 1, 1 << 30, size, dev, 0);
        let mut slow = [0; 1];
        // SAFETY: all global arrays have their required lengths, with one complete slot
        // and one slow index. This buffer record has no texture dependencies.
        let (blood, rust) = unsafe {
            let b = memo.scan_batch(frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                table.as_ptr(), 1, &params, &mut slow).unwrap();
            let r = memo.scan_batch_record_raw(frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(),
                unindexed.as_ptr(), std::ptr::null(), 0, table.as_ptr(), 1, &params,
                slow.as_mut_ptr(), 1, std::ptr::null_mut(), 0).unwrap();
            (b, r)
        };
        assert_eq!(blood, rust);
        assert_eq!(blood.hits, hits);
    }
}

#[test]
fn inline_tile_revalidation_renews_only_valid_expired_proofs() {
    let frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![0u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let mut unindexed = vec![0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);
    let mut table = [0u32; 24]; // 3 slots
    let params = ScanParams {
        win_base: 0xd000_0000,
        win_size: 0x20000,
        tile_gen: 14, // bumped from 12
        tile_mirrors: 5,
        cur_frame: 7,
        cfg_flags: CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_RECORDING,
        ..Default::default()
    };
    let t0 = 0x1_0000u64;
    let d0 = params.win_base;
    let t1 = 0x1_1000u64;
    let d1 = params.win_base + 0x1000;
    let t2 = 0x1_2000u64;
    let d2 = params.win_base + 0x2000;
    unindexed[0] = (1 << (t0 >> 12)) | (1 << (t1 >> 12)) | (1 << (t2 >> 12));

    let tk0 = 0xaa00_1000u64;
    let b0 = ((tk0.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff;
    epochs[b0] = 3;

    // Slot 0: buffer with expired tile_gen=12, valid mirrors=5, revalidation succeeds.
    memo.put(
        &StampHot {
            key: record_key(1, 1 << 30),
            dev: d0,
            target: t0,
            size: 256,
            gens: u64::MAX,
            flags: FLAG_HAS_TILE | FLAG_HAS_TARGET,
            ..Default::default()
        },
        &StampCold { tile_gen: 12, tile_mirrors: 5, full: 256, ..Default::default() },
    );
    write_slot(&mut table, 0, 1, 1 << 30, 256, d0, 0);

    // Slot 1: texture with expired tile_gen=12, revalidation succeeds -> emits RecordedTex.
    memo.put(
        &StampHot {
            key: record_key(2, 2 << 30),
            dev: d1,
            target: t1,
            size: 256,
            frame: 7,
            gens: u64::MAX,
            epoch0: 3,
            flags: FLAG_HAS_TILE | FLAG_HAS_TARGET | FLAG_HAS_KEYS,
            ..Default::default()
        },
        &StampCold { key0: tk0, tile_gen: 12, tile_mirrors: 5, full: 256, ..Default::default() },
    );
    write_slot(&mut table, 1, 2, 2 << 30, 256, d1, 0);

    // Slot 2: buffer with expired tile_gen=12, revalidation returns false -> slow path, no tex/renew.
    memo.put(
        &StampHot {
            key: record_key(3, 1 << 30),
            dev: d2,
            target: t2,
            size: 256,
            gens: u64::MAX,
            flags: FLAG_HAS_TILE | FLAG_HAS_TARGET,
            ..Default::default()
        },
        &StampCold { tile_gen: 12, tile_mirrors: 5, full: 256, ..Default::default() },
    );
    write_slot(&mut table, 2, 3, 1 << 30, 256, d2, 0);

    let mut slow = [0u32; 3];
    let mut tex = [RecordedTex::default(); 4];
    let mut renew = [0u32; 3];
    let mut calls = 0usize;
    let mut reval = |target: u64, size: u64, dev: u64| {
        calls += 1;
        size == 256 && ((target == t0 && dev == d0) || (target == t1 && dev == d1))
    };

    let stats = unsafe {
        memo.scan_batch_record_reval_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            std::ptr::null(),
            0,
            table.as_ptr(),
            3,
            &params,
            slow.as_mut_ptr(),
            slow.len(),
            tex.as_mut_ptr(),
            tex.len(),
            renew.as_mut_ptr(),
            renew.len(),
            Some(&mut reval),
        )
    }
    .expect("reval scan");
    assert_eq!(calls, 3);
    assert_eq!(stats.hits, 2);
    assert_eq!(stats.tile_revalidated, 2);
    assert_eq!(stats.slow_count, 1);
    assert_eq!(&slow[..1], &[2]);
    assert_eq!(stats.tex_count, 1);
    assert_eq!(tex[0], RecordedTex { key: tk0, epoch: 3, volatile: 0 });

    // Before commit: cold tile_gen is still 12 (safe on race rollback).
    for &idx in &renew[..2] {
        assert_eq!(memo.cold[idx as usize].tile_gen, 12);
    }
    for &idx in &renew[..2] {
        memo.set_cold_tile_gen(idx as usize, params.tile_gen);
    }
    // Second pass hits directly without invoking reval closure.
    let mut calls2 = 0usize;
    let mut reval2 = |target: u64, size: u64, dev: u64| {
        calls2 += 1;
        target == t2 && size == 256 && dev == d2
    };
    let stats2 = unsafe {
        memo.scan_batch_record_reval_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unindexed.as_ptr(),
            std::ptr::null(),
            0,
            table.as_ptr(),
            3,
            &params,
            slow.as_mut_ptr(),
            slow.len(),
            tex.as_mut_ptr(),
            tex.len(),
            renew.as_mut_ptr(),
            renew.len(),
            Some(&mut reval2),
        )
    }
    .expect("second pass");
    assert_eq!(calls2, 1, "renewed slots must hit without revalidating again");
    assert_eq!(stats2.hits, 3);
    assert_eq!(stats2.tile_revalidated, 1);
    assert_eq!(stats2.slow_count, 0);

    // Odd tile_gen, mismatched mirrors, and partial view never invoke reval closure.
    for (tg, tm, full) in [(15, 5, 256), (14, 6, 256), (14, 5, 512)] {
        let mut p = params;
        p.tile_gen = tg;
        p.tile_mirrors = tm;
        memo.put(
            &StampHot {
                key: record_key(4, 1 << 30),
                dev: d0,
                target: t0,
                size: 256,
                gens: u64::MAX,
                flags: FLAG_HAS_TILE | FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold { tile_gen: 12, tile_mirrors: 5, full, ..Default::default() },
        );
        let mut g_table = [0u32; 8];
        write_slot(&mut g_table, 0, 4, 1 << 30, 256, d0, 0);
        let mut called = false;
        let mut never = |_, _, _| {
            called = true;
            true
        };
        let st = unsafe {
            memo.scan_batch_record_reval_raw(
                frees.as_ptr(),
                epochs.as_ptr(),
                dirty.as_ptr(),
                unindexed.as_ptr(),
                std::ptr::null(),
                0,
                g_table.as_ptr(),
                1,
                &p,
                slow.as_mut_ptr(),
                1,
                tex.as_mut_ptr(),
                4,
                renew.as_mut_ptr(),
                1,
                Some(&mut never),
            )
        }
        .unwrap();
        assert!(!called, "tg={tg} tm={tm} full={full}");
        assert_eq!(st.hits, 0);
        assert_eq!(st.slow_count, 1);
    }
}

#[test]
#[ignore = "timing: inline tile revalidation vs slow-path bailout"]
fn bench_tile_revalidate() {
    let frees = vec![0u32; FREES_LEN];
    let epochs = vec![0u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let unindexed = vec![u64::MAX; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(12, 15);
    let mut table = [0u32; 12 * 8];
    let base = 0xd000_0000u64;
    for s in 0..12u32 {
        let target = 0x1_0000 + u64::from(s) * 0x1000;
        let dev = base + u64::from(s) * 0x1000;
        memo.put(
            &StampHot {
                key: record_key(s + 1, 1 << 30),
                dev,
                target,
                size: 256,
                gens: u64::MAX,
                flags: FLAG_HAS_TILE | FLAG_HAS_TARGET,
                ..Default::default()
            },
            &StampCold { tile_gen: 12, tile_mirrors: 5, full: 256, ..Default::default() },
        );
        write_slot(&mut table, s as usize, s + 1, 1 << 30, 256, dev, 0);
    }
    let mut slow = [0u32; 16];
    let mut renew = [0u32; 16];
    let iters = 200_000usize;
    let params = ScanParams {
        win_base: base,
        win_size: 0x10_0000,
        tile_gen: 14,
        tile_mirrors: 5,
        cfg_flags: CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED,
        ..Default::default()
    };

    let t0 = std::time::Instant::now();
    let mut slow_total = 0usize;
    for _ in 0..iters {
        let st = unsafe {
            memo.scan_batch_record_reval_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                std::ptr::null(), 0, table.as_ptr(), 12, &params,
                slow.as_mut_ptr(), 16, std::ptr::null_mut(), 0,
                renew.as_mut_ptr(), 16, None,
            )
        }
        .unwrap();
        slow_total += st.slow_count;
    }
    let el_old = t0.elapsed();

    let mut reval_fn = |_: u64, _: u64, _: u64| true;
    let t1 = std::time::Instant::now();
    let mut hits_total = 0u64;
    for iter in 0..iters {
        let mut p = params;
        // Simulate publish every 16 tables (so 1 in 16 revalidates, 15 in 16 hit renewed proof).
        p.tile_gen = 14 + ((iter as u64 / 16) * 2);
        let st = unsafe {
            memo.scan_batch_record_reval_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                std::ptr::null(), 0, table.as_ptr(), 12, &p,
                slow.as_mut_ptr(), 16, std::ptr::null_mut(), 0,
                renew.as_mut_ptr(), 16, Some(&mut reval_fn),
            )
        }
        .unwrap();
        for &idx in &renew[..st.tile_revalidated as usize] {
            memo.set_cold_tile_gen(idx as usize, p.tile_gen);
        }
        hits_total += st.hits;
    }
    let el_new = t1.elapsed();
    eprintln!(
        "tile_reval 12-slot (publish/16): old bailout {:.1} ns/table (slow={slow_total}) vs inline reval {:.1} ns/table (hits={hits_total})",
        el_old.as_nanos() as f64 / iters as f64,
        el_new.as_nanos() as f64 / iters as f64,
    );
}

#[test]
fn blood_scan_record_batch_parity() {
    let mut frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![0u32; EPOCH_LEN];
    let mut dirty = vec![0u64; DIRTY_WORDS];
    let mut unindexed = vec![!0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(6, 10);

    let eb = |key: u64| ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;
    let db = |key: u64| {
        let mut x = key >> 4;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        ((x >> 32) as usize) & 0x0f_ffff
    };

    // Slot 0: CBV hit
    let k0 = record_key(10, (1u32 << 30) | 1);
    memo.put(
        &StampHot {
            key: k0, dev: 0xd000_0100, target: 0x6000_0100, gens: 5, size: 256, word6: 16,
            flags: FLAG_HAS_TARGET, ..Default::default()
        },
        &StampCold::default(),
    );
    // Slot 1: single-key volatile texture hit
    let tk1 = 0x70_0001_0000u64;
    epochs[eb(tk1)] = 4;
    memo.put(
        &StampHot {
            key: record_key(20, (2u32 << 30) | 2), frame: 12, word6: 0x1111,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_VOLATILE, epoch0: 4, ..Default::default()
        },
        &StampCold { key0: tk1, tex: 0x1111, ..Default::default() },
    );
    // Slot 2: dual-key non-volatile texture hit
    let tk2a = 0x70_0002_0000u64;
    let tk2b = 0x70_0003_0000u64;
    epochs[eb(tk2a)] = 7;
    epochs[eb(tk2b)] = 8;
    memo.put(
        &StampHot {
            key: record_key(30, (2u32 << 30) | 3), frame: 12, word6: 0x2222,
            flags: FLAG_HAS_KEYS | FLAG_HAS_KEY1 | FLAG_TEX_NZ, epoch0: 7, epoch1: 8,
            ..Default::default()
        },
        &StampCold { key0: tk2a, key1: tk2b, tex: 0x2222, ..Default::default() },
    );
    // Slot 3: kind0 texture stale frame -> slow
    let tk3 = 0x70_0004_0000u64;
    epochs[eb(tk3)] = 1;
    frees[40] = 2;
    memo.put(
        &StampHot {
            key: record_key(40, 4), frame: 11, frees: 2, word6: 0x3333,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_KIND0, epoch0: 1, ..Default::default()
        },
        &StampCold { key0: tk3, tex: 0x3333, ..Default::default() },
    );
    // Slot 4: texture with dirty bit set -> slow when dirty_any
    let tk4 = 0x70_0005_0000u64;
    epochs[eb(tk4)] = 3;
    let d4 = db(tk4);
    dirty[d4 >> 6] |= 1u64 << (d4 & 63);
    memo.put(
        &StampHot {
            key: record_key(50, (2u32 << 30) | 5), frame: 12, word6: 0x4444,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ, epoch0: 3, ..Default::default()
        },
        &StampCold { key0: tk4, tex: 0x4444, ..Default::default() },
    );
    // Slot 5: texture with epoch mismatch -> slow
    let tk5 = 0x70_0006_0000u64;
    epochs[eb(tk5)] = 9;
    memo.put(
        &StampHot {
            key: record_key(60, (2u32 << 30) | 6), frame: 12, word6: 0x5555,
            flags: FLAG_HAS_KEYS | FLAG_TEX_NZ, epoch0: 8, ..Default::default()
        },
        &StampCold { key0: tk5, tex: 0x5555, ..Default::default() },
    );
    // Slot 6: valid tile proof within single tile
    memo.put(
        &StampHot {
            key: record_key(70, (1u32 << 30) | 7), target: 0x1_ff00, dev: 0xd000_ff00,
            size: 256, gens: u64::MAX, flags: FLAG_HAS_TILE | FLAG_HAS_TARGET, ..Default::default()
        },
        &StampCold { tile_gen: 12, tile_mirrors: 5, full: 256, ..Default::default() },
    );
    // Slot 7: tile proof crossing tile edge (needs interior marks -> slow under track_unindexed)
    memo.put(
        &StampHot {
            key: record_key(80, (1u32 << 30) | 8), target: 0x1_ff00, dev: 0xd000_ff00,
            size: 257, gens: u64::MAX, flags: FLAG_HAS_TILE | FLAG_HAS_TARGET, ..Default::default()
        },
        &StampCold { tile_gen: 12, tile_mirrors: 5, full: 257, ..Default::default() },
    );
    // Slot 8: expired tile proof -> slow
    memo.put(
        &StampHot {
            key: record_key(90, (1u32 << 30) | 9), target: 0x1_ff00, dev: 0xd000_ff00,
            size: 256, gens: u64::MAX, flags: FLAG_HAS_TILE | FLAG_HAS_TARGET, ..Default::default()
        },
        &StampCold { tile_gen: 10, tile_mirrors: 5, full: 256, ..Default::default() },
    );
    // Slots 9..13: 4 zero slots (exercises 4x zero skip)
    // Slot 13: kind0 CBV hit
    frees[100] = 5;
    memo.put(
        &StampHot {
            key: record_key(100, 10), dev: 0xd000_0a00, target: 0x6000_0a00,
            gens: 5, size: 64, frees: 5, flags: FLAG_HAS_TARGET | FLAG_KIND0, ..Default::default()
        },
        &StampCold::default(),
    );
    // Slot 14: foreign terminator
    // Slot 15: after foreign (must not be scanned)

    let mut table = vec![0u32; 16 * 8];
    write_slot(&mut table, 0, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 16);
    write_slot(&mut table, 1, 20, (2u32 << 30) | 2, 0, 0, 0x1111);
    write_slot(&mut table, 2, 30, (2u32 << 30) | 3, 0, 0, 0x2222);
    write_slot(&mut table, 3, 40, 4, 0, 0, 0x3333);
    write_slot(&mut table, 4, 50, (2u32 << 30) | 5, 0, 0, 0x4444);
    write_slot(&mut table, 5, 60, (2u32 << 30) | 6, 0, 0, 0x5555);
    write_slot(&mut table, 6, 70, (1u32 << 30) | 7, 256, 0xd000_ff00, 0);
    write_slot(&mut table, 7, 80, (1u32 << 30) | 8, 257, 0xd000_ff00, 0);
    write_slot(&mut table, 8, 90, (1u32 << 30) | 9, 256, 0xd000_ff00, 0);
    write_slot(&mut table, 13, 100, 10, 64, 0xd000_0a00, 0);
    table[14 * 8] = 0xfeed_face;
    write_slot(&mut table, 15, 10, (1u32 << 30) | 1, 256, 0xd000_0100, 16);

    let heap_start = 0xf400_0000u64;
    let mut trans_bits = vec![0u64; 4];
    for s in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 13] {
        trans_bits[s >> 6] |= 1u64 << (s & 63);
    }

    let configs = [
        ("rec_dirty_filter", CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, 0u64, 0u64, 16usize),
        ("rec_dirty_unfiltered", CFG_RECORDING | CFG_DIRTY_ANY | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, 0, 0, 16),
        ("rec_tex_cap_overflow", CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, 0, 0, 2),
        ("rec_no_unindexed", CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED, 0, 0, 16),
        ("rec_heap_trans", CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TRANS_ON, heap_start, heap_start + 16 * 32, 16),
        ("rec_heap_no_trans", CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, heap_start, heap_start + 16 * 32, 16),
        ("non_rec", CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, 0, 0, 0),
        ("rec_tex_cap_zero", CFG_RECORDING | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED, 0, 0, 0),
    ];

    for (name, cfg_flags, hs, he, tex_cap) in configs {
        let params = ScanParams {
            cur_gens: 5,
            cur_frame: 12,
            win_base: 0xd000_0000,
            win_size: 0x20000,
            table_addr: heap_start,
            heap_start: hs,
            heap_end: he,
            heap_stride: 32,
            cfg_flags,
            tile_gen: 12,
            tile_mirrors: 5,
            ..Default::default()
        };
        let (tb_ptr, tb_len) = if hs != he { (trans_bits.as_ptr(), trans_bits.len()) } else { (std::ptr::null(), 0) };
        let mut slow_r = [0u32; 16];
        let mut slow_b = [0u32; 16];
        let mut tex_r = [RecordedTex::default(); 16];
        let mut tex_b = [RecordedTex::default(); 16];
        let sr = unsafe {
            memo.scan_batch_record_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                tb_ptr, tb_len, table.as_ptr(), 16, &params,
                slow_r.as_mut_ptr(), 16,
                if tex_cap == 0 { std::ptr::null_mut() } else { tex_r.as_mut_ptr() }, tex_cap,
            )
        }
        .expect("rust scan");
        let sb = unsafe {
            memo.scan_batch_record_blood_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                tb_ptr, tb_len, table.as_ptr(), 16, &params,
                slow_b.as_mut_ptr(), 16,
                if tex_cap == 0 { std::ptr::null_mut() } else { tex_b.as_mut_ptr() }, tex_cap,
            )
        }
        .expect("blood scan");
        assert_eq!(sb, sr, "stats mismatch in {name}");
        assert_eq!(&slow_b[..sb.slow_count], &slow_r[..sr.slow_count], "slow mismatch in {name}");
        assert_eq!(&tex_b[..sb.tex_count], &tex_r[..sr.tex_count], "tex mismatch in {name}");
    }

    // Clear unindexed -> buffered slots also go slow identically in both.
    unindexed.fill(0);
    let params = ScanParams {
        cur_gens: 5, cur_frame: 12, win_base: 0xd000_0000, win_size: 0x20000,
        tile_gen: 12, tile_mirrors: 5,
        cfg_flags: CFG_RECORDING | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED,
        ..Default::default()
    };
    let mut slow_r = [0u32; 16];
    let mut slow_b = [0u32; 16];
    let mut tex_r = [RecordedTex::default(); 16];
    let mut tex_b = [RecordedTex::default(); 16];
    let sr = unsafe {
        memo.scan_batch_record_raw(
            frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
            std::ptr::null(), 0, table.as_ptr(), 16, &params,
            slow_r.as_mut_ptr(), 16, tex_r.as_mut_ptr(), 16,
        )
    }.unwrap();
    let sb = unsafe {
        memo.scan_batch_record_blood_raw(
            frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
            std::ptr::null(), 0, table.as_ptr(), 16, &params,
            slow_b.as_mut_ptr(), 16, tex_b.as_mut_ptr(), 16,
        )
    }.unwrap();
    assert_eq!(sb, sr);
    assert_eq!(&slow_b[..sb.slow_count], &slow_r[..sr.slow_count]);
    assert_eq!(&tex_b[..sb.tex_count], &tex_r[..sr.tex_count]);
}

#[test]
#[ignore = "timing: Blood v0.0.22 scan_batch_record_blood_raw vs Rust scan_batch_record_raw"]
fn bench_blood_vs_rust_record_scan() {
    let frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![0u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let unindexed = vec![!0u64; UNINDEXED_WORDS];
    let mut memo = BloodStampMemo::new(12, 12);
    let eb = |key: u64| ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 48) as usize & 0xffff;

    let mut table = vec![0u32; 16 * 8];
    for s in 0..12u32 {
        if s < 7 {
            // CBV
            let w1 = 100 + s;
            let w2 = (1u32 << 30) | (s + 1);
            let dev = 0xd000_0000 + u64::from(s) * 256;
            let target = 0x6000_0000 + u64::from(s) * 256;
            memo.put(
                &StampHot {
                    key: record_key(w1, w2), dev, target, gens: 5, size: 256, word6: 16,
                    flags: FLAG_HAS_TARGET, ..Default::default()
                },
                &StampCold::default(),
            );
            write_slot(&mut table, s as usize, w1, w2, 256, dev, 16);
        } else {
            // Texture
            let tk = 0x70_0000_0000u64 + u64::from(s) * 0x10000;
            epochs[eb(tk)] = 3;
            let w1 = 200 + s;
            let w2 = (2u32 << 30) | (s + 1);
            memo.put(
                &StampHot {
                    key: record_key(w1, w2), frame: 12, word6: 0x1000 + s,
                    flags: FLAG_HAS_KEYS | FLAG_TEX_NZ, epoch0: 3, ..Default::default()
                },
                &StampCold { key0: tk, tex: 0x1000 + s, ..Default::default() },
            );
            write_slot(&mut table, s as usize, w1, w2, 0, 0, 0x1000 + s);
        }
    }
    table[12 * 8] = 0xdead_beef;
    let params = ScanParams {
        cur_gens: 5, cur_frame: 12,
        cfg_flags: CFG_RECORDING | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED,
        ..Default::default()
    };
    let mut slow = [0u32; 16];
    let mut tex = [RecordedTex::default(); 32];
    let iters = 500_000usize;

    let t0 = std::time::Instant::now();
    let mut hits_r = 0u64;
    for _ in 0..iters {
        let st = unsafe {
            memo.scan_batch_record_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                std::ptr::null(), 0, table.as_ptr(), 16, &params,
                slow.as_mut_ptr(), 16, tex.as_mut_ptr(), 32,
            )
        }.unwrap();
        hits_r += st.hits;
    }
    let d_rust = t0.elapsed();

    let t1 = std::time::Instant::now();
    let mut hits_b = 0u64;
    for _ in 0..iters {
        let st = unsafe {
            memo.scan_batch_record_blood_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unindexed.as_ptr(),
                std::ptr::null(), 0, table.as_ptr(), 16, &params,
                slow.as_mut_ptr(), 16, tex.as_mut_ptr(), 32,
            )
        }.unwrap();
        hits_b += st.hits;
    }
    let d_blood = t1.elapsed();
    assert_eq!(hits_r, hits_b);
    let ns_r = d_rust.as_nanos() as f64 / iters as f64;
    let ns_b = d_blood.as_nanos() as f64 / iters as f64;
    eprintln!(
        "record_scan 12-slot (7 CBV + 5 tex): Rust {ns_r:.1} ns/table ({:.1} ns/slot) vs Blood v0.0.22 {ns_b:.1} ns/table ({:.1} ns/slot) => {:.2}x",
        ns_r / 12.0,
        ns_b / 12.0,
        ns_r / ns_b,
    );
}
