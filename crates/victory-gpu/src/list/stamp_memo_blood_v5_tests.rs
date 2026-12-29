//! Parity tests and pinned-core head-to-head benchmark comparing the inlined const-generic
//! Rust v5 scanner (`rust_fast::scan_v5_rust_raw`) against Blood v5 (`victory_blood::stamp_v5`).

use super::*;
use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, FLAG_HAS_KEY1,
    FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_TEX_NZ, FLAG_VOLATILE,
    RecordedTex, ScanParams, StampCold, StampHot, VIEW_TAG, record_key,
};
use victory_blood::stamp_v3::{V3TileEntry, V3UnownedEntry};
use victory_blood::stamp_v5::{StampV5Out, V5GranuleEntry, V5PromoteEntry};

fn seal_of(i: u32, generation: u32) -> u32 {
    0x4d54_5376u32
        ^ i.wrapping_mul(0x9e37_79b1)
        ^ generation.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}

fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff
}

fn dirty_bucket(key: u64) -> usize {
    let mut x = key >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (x >> 32) as usize & 0x0f_ffff
}

fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}

fn granule_idx(page: u64) -> usize {
    ((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize
}

fn same_out(a: &StampV5Out, b: &StampV5Out) {
    assert_eq!(a.out_scanned_len, b.out_scanned_len);
    assert_eq!(a.out_slow_count, b.out_slow_count);
    assert_eq!(a.out_hits, b.out_hits);
    assert_eq!(a.out_kind0_hits, b.out_kind0_hits);
    assert_eq!(a.out_zeros, b.out_zeros);
    assert_eq!(a.out_stopped_foreign, b.out_stopped_foreign);
    assert_eq!(a.out_tex_count, b.out_tex_count);
    assert_eq!(a.out_cb_count, b.out_cb_count);
    assert_eq!(a.out_renew_count, b.out_renew_count);
    assert_eq!(a.out_retire_inline, b.out_retire_inline);
    assert_eq!(a.out_tile_inline, b.out_tile_inline);
    assert_eq!(a.out_note_stamps, b.out_note_stamps);
    assert_eq!(a.out_note_bytes, b.out_note_bytes);
}

struct Fixture {
    memo: BloodStampMemo,
    frees: Vec<u32>,
    key_epochs: Vec<u32>,
    dirty_bits: Vec<u64>,
    unindexed_bits: Vec<u64>,
    trans_bits: Vec<u64>,
    retired: Vec<u64>,
    unowned: Vec<V3UnownedEntry>,
    granules: Vec<V5GranuleEntry>,
    promote: Vec<V5PromoteEntry>,
    tiles: [V3TileEntry; 8],
    table: Vec<[u32; 8]>,
}

impl Fixture {
    fn new(n_slots: usize, seed: u64) -> Self {
        let mut memo = BloodStampMemo::new(10, 12);
        let mut frees = vec![0u32; 0x4_0000];
        let mut key_epochs = vec![7u32; 0x1_0000];
        let mut dirty_bits = vec![0u64; 0x10_0000 / 64];
        let unindexed_bits = vec![u64::MAX; (65521 / 64) + 2];
        let mut trans_bits = vec![0u64; 8];
        let retired = vec![10u64; 16384];
        let mut unowned = vec![V3UnownedEntry::default(); 1024];
        let mut granules = vec![V5GranuleEntry::default(); 4096];
        let promote = vec![V5PromoteEntry::default(); 2048];
        let mut tiles = [V3TileEntry::default(); 8];
        tiles[0] = V3TileEntry { tiles_gen: 12, lo: 0x8000_0000, end: 0x8100_0000, base_dev: 0xf000_0000 };
        let mut table = vec![[0u32; 8]; n_slots];

        for i in 0..n_slots {
            let tag_kind = i % 10;
            if tag_kind == 8 {
                // Zero slot.
                table[i] = [0; 8];
                continue;
            }
            let w1 = 0x100 + i as u32 + (seed as u32 * 0x10);
            let is_kind0 = tag_kind == 2 || tag_kind == 3;
            let w2 = if is_kind0 { 0x0000_1000 + i as u32 } else { 0x4000_1000 + i as u32 };
            let target = 0x8000_0000u64 + (i as u64) * 0x1_0000;
            let dev = 0xf000_0000u64 + (i as u64) * 0x1_0000;
            let size = 64u32;
            let word6 = 0x1234u32;
            let key0 = 0x7_0000_0000u64 + (i as u64) * 0x1000;
            let key1 = 0x7_1000_0000u64 + (i as u64) * 0x1000;
            let ep0 = 7u32;
            let ep1 = 7u32;
            key_epochs[epoch_bucket(key0)] = ep0;
            key_epochs[epoch_bucket(key1)] = ep1;
            frees[(w1 & 0x3_ffff) as usize] = 3;
            let mut flags = FLAG_HAS_TARGET;
            let mut gens = 100u64;
            let mut frame = 50u64;
            let mut tile_gen = 0u64;
            if is_kind0 {
                flags |= FLAG_KIND0 | FLAG_HAS_KEYS | FLAG_TEX_NZ | FLAG_VOLATILE;
                if i % 2 == 0 { flags |= FLAG_HAS_KEY1; }
            }
            if tag_kind == 4 {
                // Tile entry needing inline revalidation.
                flags |= FLAG_HAS_TILE;
                tile_gen = 10; // stale vs params.tile_gen = 12
            }
            if tag_kind == 5 {
                // Retire-scoped entry hitting UNOWNED_GRANULE.
                gens = 90; // stale vs cur_gens = 100
                let tg = 12u64;
                if i % 20 == 5 {
                    unowned[unowned_idx(target, 64)] = V3UnownedEntry { target, want: 64, tiles_gen: tg };
                } else {
                    granules[granule_idx(target)] = V5GranuleEntry { page: target & !0xffff, tiles_gen: tg };
                }
                flags |= FLAG_HAS_KEYS | FLAG_TEX_NZ;
            }
            if tag_kind == 6 {
                // Frame stale -> emits CB_FRAME.
                flags |= FLAG_HAS_KEYS | FLAG_TEX_NZ;
                frame = 49;
            }
            if tag_kind == 7 {
                // Dirty texture -> slow.
                flags |= FLAG_HAS_KEYS | FLAG_TEX_NZ;
                let db = dirty_bucket(key0);
                dirty_bits[db >> 6] |= 1u64 << (db & 63);
            }
            if tag_kind == 9 {
                // Keep odd ones indexed in mixed-heap tests.
            } else {
                trans_bits[i >> 6] |= 1u64 << (i & 63);
            }

            let h = StampHot {
                key: record_key(w1, w2), dev, target, gens, frame, size, word6, frees: 3, flags, epoch0: ep0, epoch1: ep1,
            };
            let c = StampCold {
                key0, key1: if (flags & FLAG_HAS_KEY1) != 0 { key1 } else { 0 },
                owner_note: 0, tile_gen, tile_mirrors: 0, full: size, tex: u32::from((flags & FLAG_TEX_NZ) != 0),
            };
            memo.put(&h, &c);
            table[i] = [VIEW_TAG, w1, w2, size, dev as u32, (dev >> 32) as u32, word6, seal_of(w1, w2)];
        }
        Self { memo, frees, key_epochs, dirty_bits, unindexed_bits, trans_bits, retired, unowned, granules, promote, tiles, table }
    }
}

#[test]
fn rust_v5_matches_blood_v5_bit_exact_across_modes() {
    if !has_avx2_bmi() {
        return;
    }
    let n_slots = 48usize;
    let fx = Fixture::new(n_slots, 1);
    let table_addr = fx.table.as_ptr() as u64;
    let skip_bits = [0x0000_0000_0005_0012u64, 0, 0, 0];

    for (skip, mixed_heap, track) in [
        (None, false, true),
        (None, false, false),
        (Some((&skip_bits, 0)), false, true),
        (None, true, true),
        (Some((&skip_bits, 0)), true, true),
    ] {
        let mut cfg = CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_TITLE_FAST;
        if track { cfg |= CFG_TRACK_UNINDEXED; }
        if mixed_heap { cfg |= CFG_TRANS_ON; }
        let params = ScanParams {
            tile_gen: 12, tile_mirrors: 0, cur_gens: 100, cur_frame: 50,
            win_base: 0, win_size: 0, table_addr,
            heap_start: if mixed_heap { table_addr } else { 0 },
            heap_end: if mixed_heap { table_addr + (n_slots as u64) * 32 } else { 0 },
            heap_stride: 32, cfg_flags: cfg, pad: 0,
        };
        let caches = V5InlineCaches {
            v4: V4InlineCaches {
                retired_ptr: fx.retired.as_ptr(),
                unowned_ptr: fx.unowned.as_ptr(),
                unowned_tiles_gen: 12,
                miss_v2_ptr: std::ptr::null(),
                front_epoch: 0,
                tile_cache_ptr: fx.tiles.as_ptr(),
                host_reval_on: true,
                promote_off: true,
                promote_check: false,
            },
            unowned_granule_ptr: fx.granules.as_ptr(),
            promote_seen_ptr: fx.promote.as_ptr(),
        };
        let (mut b_slow, mut r_slow) = (vec![0u32; n_slots], vec![0u32; n_slots]);
        let (mut b_tex, mut r_tex) = (vec![RecordedTex::default(); 128], vec![RecordedTex::default(); 128]);
        let (mut b_ren, mut r_ren) = (vec![0u32; 128], vec![0u32; 128]);
        let mut b_cb = std::mem::MaybeUninit::<[u64; 256]>::uninit();
        let mut r_cb = std::mem::MaybeUninit::<[u64; 256]>::uninit();

        let b_out = unsafe {
            victory_blood::stamp_v5::scan_v5_kernel_raw(
                &fx.memo, fx.frees.as_ptr(), fx.key_epochs.as_ptr(), fx.dirty_bits.as_ptr(),
                fx.unindexed_bits.as_ptr(), fx.trans_bits.as_ptr(), fx.trans_bits.len(),
                fx.table.as_ptr().cast::<u32>(), n_slots, &params,
                b_slow.as_mut_ptr(), b_slow.len(), b_tex.as_mut_ptr(), b_tex.len(),
                b_ren.as_mut_ptr(), b_ren.len(), skip, &caches, true, true, true, &mut b_cb,
            )
        }.expect("blood v5 ok");
        let r_out = unsafe {
            rust_fast::scan_v5_rust_raw(
                &fx.memo, fx.frees.as_ptr(), fx.key_epochs.as_ptr(), fx.dirty_bits.as_ptr(),
                fx.unindexed_bits.as_ptr(), fx.trans_bits.as_ptr(), fx.trans_bits.len(),
                fx.table.as_ptr().cast::<u32>(), n_slots, &params,
                r_slow.as_mut_ptr(), r_slow.len(), r_tex.as_mut_ptr(), r_tex.len(),
                r_ren.as_mut_ptr(), r_ren.len(), skip, &caches, true, true, true, &mut r_cb,
            )
        }.expect("rust v5 ok");
        same_out(&b_out, &r_out);
        assert!(b_out.out_hits > 0 && b_out.out_slow_count > 0);
        assert_eq!(&b_slow[..b_out.out_slow_count as usize], &r_slow[..r_out.out_slow_count as usize]);
        assert_eq!(
            b_tex[..b_out.out_tex_count as usize].iter().map(|t| (t.key, t.epoch, t.volatile)).collect::<Vec<_>>(),
            r_tex[..r_out.out_tex_count as usize].iter().map(|t| (t.key, t.epoch, t.volatile)).collect::<Vec<_>>(),
        );
        assert_eq!(&b_ren[..b_out.out_renew_count as usize], &r_ren[..r_out.out_renew_count as usize]);
        let b_cb_s = unsafe { std::slice::from_raw_parts(b_cb.as_ptr().cast::<u64>(), b_out.out_cb_count as usize) };
        let r_cb_s = unsafe { std::slice::from_raw_parts(r_cb.as_ptr().cast::<u64>(), r_out.out_cb_count as usize) };
        assert_eq!(b_cb_s, r_cb_s);
    }
}

#[test]
#[ignore = "pinned-core microbench: Rust v5 vs Blood v5 on identical 32-slot tables"]
fn bench_rust_v5_vs_blood_v5() {
    if !has_avx2_bmi() {
        return;
    }
    let n_slots = 32usize;
    let fx = Fixture::new(n_slots, 2);
    let table_addr = fx.table.as_ptr() as u64;
    let params = ScanParams {
        tile_gen: 12, tile_mirrors: 0, cur_gens: 100, cur_frame: 50,
        win_base: 0, win_size: 0, table_addr, heap_start: 0, heap_end: 0, heap_stride: 32,
        cfg_flags: CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED,
        pad: 0,
    };
    let caches = V5InlineCaches {
        v4: V4InlineCaches {
            retired_ptr: fx.retired.as_ptr(), unowned_ptr: fx.unowned.as_ptr(), unowned_tiles_gen: 12,
            miss_v2_ptr: std::ptr::null(), front_epoch: 0, tile_cache_ptr: fx.tiles.as_ptr(),
            host_reval_on: true, promote_off: true, promote_check: false,
        },
        unowned_granule_ptr: fx.granules.as_ptr(),
        promote_seen_ptr: fx.promote.as_ptr(),
    };
    let mut slow = [0u32; 32];
    let mut tex = [RecordedTex::default(); 64];
    let mut ren = [0u32; 64];
    let mut cb = std::mem::MaybeUninit::<[u64; 256]>::uninit();
    let iters = 200_000usize;

    let t0 = std::time::Instant::now();
    let mut b_hits = 0u64;
    for _ in 0..iters {
        let out = unsafe {
            victory_blood::stamp_v5::scan_v5_kernel_raw(
                &fx.memo, fx.frees.as_ptr(), fx.key_epochs.as_ptr(), fx.dirty_bits.as_ptr(),
                fx.unindexed_bits.as_ptr(), std::ptr::null(), 0,
                fx.table.as_ptr().cast::<u32>(), n_slots, &params,
                slow.as_mut_ptr(), slow.len(), tex.as_mut_ptr(), tex.len(),
                ren.as_mut_ptr(), ren.len(), None, &caches, true, true, true, &mut cb,
            )
        }.unwrap();
        b_hits += out.out_hits;
    }
    let blood_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = std::time::Instant::now();
    let mut r_hits = 0u64;
    for _ in 0..iters {
        let out = unsafe {
            rust_fast::scan_v5_rust_raw(
                &fx.memo, fx.frees.as_ptr(), fx.key_epochs.as_ptr(), fx.dirty_bits.as_ptr(),
                fx.unindexed_bits.as_ptr(), std::ptr::null(), 0,
                fx.table.as_ptr().cast::<u32>(), n_slots, &params,
                slow.as_mut_ptr(), slow.len(), tex.as_mut_ptr(), tex.len(),
                ren.as_mut_ptr(), ren.len(), None, &caches, true, true, true, &mut cb,
            )
        }.unwrap();
        r_hits += out.out_hits;
    }
    let rust_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(b_hits, r_hits);
    println!(
        "bench_rust_v5_vs_blood_v5 ({n_slots} slots x {iters}): blood={blood_ns:.1} ns/table ({:.2} ns/slot) vs rust={rust_ns:.1} ns/table ({:.2} ns/slot) | speedup={:.2}x",
        blood_ns / n_slots as f64,
        rust_ns / n_slots as f64,
        blood_ns / rust_ns.max(1.0),
    );
}
