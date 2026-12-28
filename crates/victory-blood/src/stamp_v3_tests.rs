use std::sync::atomic::AtomicU64;

use crate::low_stamp::{
    LOW_FL_CONSTANTS, LOW_FL_CX16, LOW_FL_FREE, LOW_FL_PLACED, LOW_FL_RECORDING, LOW_FL_SWIZZLED,
    LOW_FL_UAV_TRACK, LowShape, LowStampArgs, walk as low_walk_v2,
};
use crate::stamp_hot::scan_hot_record_raw;
use crate::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_VOLATILE,
    FREES_LEN, FrameRenewal, RENEW_GENS, RENEW_SLOT_MASK, RENEW_TILE, RecordedTex, ScanParams,
    StampCold, StampHot, UNINDEXED_WORDS, VIEW_TAG, record_key,
};
use crate::stamp_v3::{
    V3InlineCaches, V3MissEntry, V3TileEntry, V3UnownedEntry, low_walk_rec, low_walk_rec_eligible,
    scan_v3_record_raw,
};

const AREAS: usize = 1 << 14;
const UNOWNED_LEN: usize = 1 << 10;
const MISS_LEN: usize = 1 << 10;
const REQ_BIT: u64 = 1u64 << 63;

fn seal_of(i: u32, g: u32) -> u32 {
    0x4d54_5376 ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}
fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff
}
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}
fn miss_slot_v2(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
}
fn retired_idx(area: u64) -> usize {
    area.wrapping_add((area >> 14).wrapping_mul(0x9e5)) as usize & (AREAS - 1)
}

#[test]
fn stamp_v3_scan_parity_fast_skip_wide_inline_and_fallback() {
    let mut memo = BloodStampMemo::new(10, 10);
    let mut frees = vec![0u32; FREES_LEN];
    let mut epochs = vec![1u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let unidx = vec![!0u64; UNINDEXED_WORDS];
    let retired: Box<[AtomicU64]> = (0..AREAS).map(|_| AtomicU64::new(10)).collect();
    let mut unowned = vec![V3UnownedEntry::default(); UNOWNED_LEN].into_boxed_slice();
    let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN].into_boxed_slice();

    let tile_base0 = 0x6f00_0000_0000u64;
    let tile_base5 = 0x6f05_0000_0000u64;
    let tile_dev0 = 0xe100_0000_0000u64;
    let tile_dev5 = 0xe105_0000_0000u64;
    let mut tile_cache = [V3TileEntry::default(); 8];
    tile_cache[0] = V3TileEntry { tiles_gen: 10, lo: tile_base0, end: tile_base0 + 0x10_0000, base_dev: tile_dev0 };
    // Put a second tile range in slot 5 to exercise `v3_try_inline_tile_rest`.
    tile_cache[5] = V3TileEntry { tiles_gen: 10, lo: tile_base5, end: tile_base5 + 0x10_0000, base_dev: tile_dev5 };

    let mut recs: Vec<[u32; 8]> = Vec::new();
    let mut add_rec = |i: u32, kind: u32, target: u64, dev: u64, size: u32, has_tile: bool, has_keys: bool, has_k1: bool, gens: u64, tg: u64, vol: bool| {
        let w1 = 0x20000 + i * 17;
        let w2 = (kind << 30) | (0x5000 + i * 7);
        let k = record_key(w1, w2);
        let mut flags = FLAG_HAS_TARGET;
        if has_tile { flags |= FLAG_HAS_TILE; }
        if has_keys { flags |= FLAG_HAS_KEYS; }
        if has_k1 { flags |= FLAG_HAS_KEY1; }
        if kind == 0 { flags |= FLAG_KIND0; }
        if vol { flags |= FLAG_VOLATILE; }
        let k0 = if has_keys { 0x5555_0000 + i as u64 * 31 } else { 0 };
        let k1 = if has_k1 { 0x6666_0000 + i as u64 * 37 } else { 0 };
        let ep = 3 + i;
        if has_keys { epochs[epoch_bucket(k0)] = ep; }
        if has_k1 { epochs[epoch_bucket(k1)] = ep; }
        let fr = 10 + i;
        if kind == 0 { frees[(w1 & 0x3_ffff) as usize] = fr; }
        memo.put(
            &StampHot { key: k, dev, target, gens, frame: 101, size, word6: 0x100 + i, frees: fr, flags, epoch0: ep, epoch1: ep },
            &StampCold { key0: k0, key1: k1, owner_note: 0, tile_gen: tg, tile_mirrors: 3, full: size, tex: 0 },
        );
        recs.push([VIEW_TAG, w1, w2, size, dev as u32, (dev >> 32) as u32, 0x100 + i, seal_of(w1, w2)]);
    };

    // 0: pure hit kind0 with 2 keys (volatile)
    add_rec(0, 0, 0x6f10_0000_0000, 0xe110_0000_0000, 256, false, true, true, 42, 10, true);
    // 1: inline retire_scoped single-area buffer (with miss_v2 promote-skip entry)
    let t1 = 0x6f11_0000_0000u64;
    add_rec(1, 2, t1, 0xe111_0000_0000, 512, false, false, false, 41, 10, false);
    unowned[unowned_idx(t1, 512)] = V3UnownedEntry { target: t1, want: 512, tiles_gen: 10 };
    miss_v2[miss_slot_v2(t1)] = V3MissEntry { page: t1, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
    // 2: inline retire_scoped multi-area span (exercises `v3_try_inline_retire_multi`)
    let t2 = 0x6f12_000f_ff00u64;
    add_rec(2, 1, t2, 0xe112_000f_ff00, 0x1_0000, false, true, false, 41, 10, false);
    unowned[unowned_idx(t2, 0x1_0000)] = V3UnownedEntry { target: t2, want: 0x1_0000, tiles_gen: 10 };
    // 3: retire_scoped UNOWNED miss -> falls back to cb_buf (`reval_gens` approves it)
    let t3 = 0x6f13_0000_0000u64;
    add_rec(3, 2, t3, 0xe113_0000_0000, 128, false, false, false, 41, 10, false);
    // 4: retire_scoped retired area bumped -> cb_buf rejects -> slow path
    let t4 = 0x6f14_0000_0000u64;
    add_rec(4, 2, t4, 0xe114_0000_0000, 128, false, false, false, 41, 10, false);
    retired[retired_idx(t4 >> 20)].store(99, std::sync::atomic::Ordering::Relaxed);
    unowned[unowned_idx(t4, 128)] = V3UnownedEntry { target: t4, want: 128, tiles_gen: 10 };
    miss_v2[miss_slot_v2(t4)] = V3MissEntry { page: t4, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
    // 5: inline tile slot 0 hit
    add_rec(5, 2, tile_base0 + 0x1000, tile_dev0 + 0x1000, 256, true, false, false, 42, 8, false);
    // 6: inline tile slot 5 hit (`v3_try_inline_tile_rest`)
    add_rec(6, 2, tile_base5 + 0x2000, tile_dev5 + 0x2000, 256, true, false, false, 42, 8, false);
    // 7: tile miss -> falls back to cb_buf -> slow path
    add_rec(7, 2, 0x6f99_0000_0000, 0xe199_0000_0000, 256, true, false, false, 42, 8, false);

    // Build table with zeros (4-zero run), title_fast bit31, and foreign stopper at end.
    let mut table: Vec<[u32; 8]> = recs.clone();
    table.extend_from_slice(&[[0; 8]; 5]);
    table.push([VIEW_TAG, 1, 1 << 30, 64, 0, 0x8000_0000, 0, 0]);
    table.push([0xdead_beef, 1, 2, 3, 4, 5, 6, 7]);

    let params = ScanParams {
        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0, table_addr: 0,
        heap_start: 0, heap_end: 0, heap_stride: 32,
        cfg_flags: CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
            | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST,
        pad: 0, tile_gen: 10, tile_mirrors: 3,
    };
    let caches = V3InlineCaches {
        retired_ptr: retired.as_ptr() as *const u64,
        unowned_ptr: unowned.as_ptr(),
        unowned_tiles_gen: 10,
        miss_v2_ptr: miss_v2.as_ptr(),
        front_epoch: 77,
        tile_cache_ptr: tile_cache.as_ptr(),
        host_reval_on: true,
        promote_off: false,
        promote_check: true,
    };

    let mut slow_v2 = [0u32; 256];
    let mut slow_v3 = [0u32; 256];
    let mut tex_v2 = [RecordedTex::default(); 512];
    let mut tex_v3 = [RecordedTex::default(); 512];
    let mut ren_v2 = [0u32; 512];
    let mut ren_v3 = [0u32; 512];

    let tile_ok = |t: u64, sz: u64, dev: u64| {
        tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= t && t + sz <= te.end && te.base_dev + (t - te.lo) == dev)
    };
    let retire_ok = |h: &StampHot, _c: &StampCold| h.target != t4;

    type SkipCase = (&'static str, Option<([u64; 4], usize)>);
    let skip_cases: [SkipCase; 3] = [
        ("fast", None),
        ("skip_le64", Some(([0x0000_0000_0000_0020, 0, 0, 0], 0))),
        ("skip_wide", Some(([0, 0x0000_0000_0000_0002, 0, 0], 60))),
    ];
    for (name, skip) in skip_cases {
        let skip_ref = skip.as_ref().map(|(b, base)| (b, *base));
        let st2 = unsafe {
            scan_hot_record_raw(
                &memo, frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unidx.as_ptr(),
                std::ptr::null(), 0, table.as_ptr() as *const u32, table.len(), &params,
                slow_v2.as_mut_ptr(), 256, tex_v2.as_mut_ptr(), 512, ren_v2.as_mut_ptr(), 512,
                skip_ref, true, tile_ok, true, |_, _, _| FrameRenewal::None, true, retire_ok,
            )
        }.unwrap();
        let (st3, note_cnt, note_bytes) = unsafe {
            scan_v3_record_raw(
                &memo, frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unidx.as_ptr(),
                table.as_ptr() as *const u32, table.len(), &params,
                slow_v3.as_mut_ptr(), 256, tex_v3.as_mut_ptr(), 512, ren_v3.as_mut_ptr(), 512,
                skip_ref, &caches, true, tile_ok, true, |_, _, _| FrameRenewal::None, true, retire_ok,
            )
        }.unwrap();
        assert_eq!(st3.scanned_len, st2.scanned_len, "{name}: scanned_len");
        assert_eq!(st3.slow_count, st2.slow_count, "{name}: slow_count");
        assert_eq!(&slow_v3[..st3.slow_count], &slow_v2[..st2.slow_count], "{name}: slow");
        assert_eq!(st3.hits, st2.hits, "{name}: hits");
        assert_eq!(st3.kind0_hits, st2.kind0_hits, "{name}: kind0_hits");
        assert_eq!(st3.zeros, st2.zeros, "{name}: zeros");
        assert_eq!(st3.stopped_foreign, st2.stopped_foreign, "{name}: stopped_foreign");
        assert_eq!(st3.tex_count, st2.tex_count, "{name}: tex_count");
        assert_eq!(st3.tile_revalidated, st2.tile_revalidated, "{name}: tile_revalidated");
        assert_eq!(st3.retire_scoped, st2.retire_scoped, "{name}: retire_scoped");
        let mut t2s = tex_v2[..st2.tex_count].to_vec();
        let mut t3s = tex_v3[..st3.tex_count].to_vec();
        t2s.sort_by_key(|t| (t.key, t.epoch, t.volatile));
        t3s.sort_by_key(|t| (t.key, t.epoch, t.volatile));
        assert_eq!(t3s, t2s, "{name}: tex entries");
        let mut r2s = ren_v2[..st2.renew_count].to_vec();
        let mut r3s = ren_v3[..st3.renew_count].to_vec();
        r2s.sort_unstable();
        r3s.sort_unstable();
        assert_eq!(r3s, r2s, "{name}: renew entries");
        let mut want_cnt = 0u64;
        let mut want_bytes = 0u64;
        for &e in &ren_v3[..st3.renew_count] {
            if (e & RENEW_GENS) != 0 {
                want_cnt += 1;
                want_bytes += u64::from(memo.get_hot_cold((e & RENEW_SLOT_MASK) as usize).unwrap().0.size);
            } else if (e & RENEW_TILE) != 0 {
                // sanity check tile slot emitted
                let _ = e & RENEW_SLOT_MASK;
            }
        }
        assert_eq!((note_cnt, note_bytes), (want_cnt, want_bytes), "{name}: note_stamps parity (incl. cb_buf fallback)");
    }
}

#[test]
fn stamp_v3_low_walk_rec_parity_with_v2_and_eligibility() {
    const TAG: u32 = 0x4549_5676;
    const LO: u64 = 0xf470_0000;
    const HI: u64 = 1u64 << 32;
    const DELTA: u64 = 0x7b40_0000u64.wrapping_sub(LO);
    let mut tags = [0u32; 1024];
    let mut is_buf = [0u64; 16];
    let mut shapes = [LowShape::default(); 1024];
    tags[3] = 4;
    tags[4] = 5;
    is_buf[0] = (1 << 3) | (1 << 4);
    shapes[3] = LowShape { off: 64, size: 128, word6: 16, flags: 2, pad: 0 }; // SRV volatile
    shapes[4] = LowShape { off: 0, size: 64, word6: 8, flags: 1, pad: 0 };    // UAV

    let make_table = || {
        let mut mem = vec![[0u64; 4]; 8];
        let write_head = |mem: &mut [[u64; 4]], idx: usize, w1: u32, w2: u32, sealed: bool| {
            let p = mem[idx].as_mut_ptr() as *mut u32;
            unsafe {
                p.write(TAG);
                p.add(1).write(w1);
                p.add(2).write(w2);
                if sealed {
                    p.add(7).write(seal_of(w1, w2));
                }
            }
        };
        let cbv = (256u64 << 47) | (LO + 0x1000);
        write_head(&mut mem, 0, cbv as u32, (1u32 << 30) | (cbv >> 32) as u32, true);
        let srv = (3u64 << 40) | (LO + 0x2000);
        write_head(&mut mem, 1, srv as u32, (2u32 << 30) | (srv >> 32) as u32, true);
        // duplicate SRV owner address for dedup
        write_head(&mut mem, 2, srv as u32, (2u32 << 30) | (srv >> 32) as u32, true);
        // UAV
        let uav = (4u64 << 40) | (LO + 0x3000);
        write_head(&mut mem, 3, uav as u32, (2u32 << 30) | (uav >> 32) as u32, true);
        // unsealed CBV (must refuse)
        let uns = (128u64 << 47) | (LO + 0x4000);
        write_head(&mut mem, 4, uns as u32, (1u32 << 30) | (uns >> 32) as u32, false);
        // zero slot at 5, foreign at 6
        mem[6][0] = 0x1234_5678;
        mem
    };

    for &extra_fl in &[0u32, LOW_FL_CX16, LOW_FL_UAV_TRACK, LOW_FL_CX16 | LOW_FL_UAV_TRACK] {
        let mut m2 = make_table();
        let mut m3 = make_table();
        let u2: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let u3: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let wgen = AtomicU64::new(0);
        let wcnt = AtomicU64::new(1);
        let (mut k2, mut v2) = ([0u64; 16], [0u32; 16]);
        let (mut k3, mut v3) = ([0u64; 16], [0u32; 16]);
        let mk = |mem: &mut [[u64; 4]], unidx: &AtomicU64, tk: &mut [u64; 16], tv: &mut [u32; 16]| LowStampArgs {
            table_addr: mem.as_mut_ptr() as u64,
            max_slots: 8,
            delta: DELTA,
            span_len: 1,
            spans_lo: [LO, 0, 0, 0, 0, 0, 0, 0],
            spans_hi: [HI, 0, 0, 0, 0, 0, 0, 0],
            shape_tags_ptr: tags.as_ptr() as u64,
            shape_is_buf_ptr: is_buf.as_ptr() as u64,
            shape_lean_ptr: shapes.as_ptr() as u64,
            unindexed_ptr: unidx as *const AtomicU64 as u64,
            written_gen_ptr: &wgen as *const AtomicU64 as u64,
            written_count_ptr: &wcnt as *const AtomicU64 as u64,
            tex_keys_ptr: tk.as_mut_ptr() as u64,
            tex_vol_ptr: tv.as_mut_ptr() as u64,
            cbv_stride: 16,
            flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | extra_fl,
            ..Default::default()
        };
        let mut a2 = mk(&mut m2, &u2[0], &mut k2, &mut v2);
        let mut a3 = mk(&mut m3, &u3[0], &mut k3, &mut v3);
        assert!(low_walk_rec_eligible(&a3));
        // Fresh write pass
        assert_eq!(unsafe { low_walk_rec(&mut a3) }, unsafe { low_walk_v2(&mut a2) });
        assert_eq!(m3, m2, "words mismatch on write extra_fl={extra_fl:#x}");
        assert_eq!(a3.done, a2.done);
        assert_eq!(a3.first, a2.first);
        assert_eq!(a3.end, a2.end);
        assert_eq!(a3.len, a2.len);
        assert_eq!(a3.zeros, a2.zeros);
        assert_eq!(a3.foreign, a2.foreign);
        assert_eq!(a3.stamped, a2.stamped);
        assert_eq!(a3.written, a2.written);
        assert_eq!(a3.left, a2.left);
        assert_eq!(a3.bytes, a2.bytes);
        assert_eq!(a3.refused_unsealed, a2.refused_unsealed);
        assert_eq!(a3.tex_keys_len, a2.tex_keys_len);
        assert_eq!(&k3[..a3.tex_keys_len as usize], &k2[..a2.tex_keys_len as usize]);
        assert_eq!(&v3[..a3.tex_keys_len as usize], &v2[..a2.tex_keys_len as usize]);
        // Held re-walk pass
        let mut b2 = mk(&mut m2, &u2[0], &mut k2, &mut v2);
        let mut b3 = mk(&mut m3, &u3[0], &mut k3, &mut v3);
        assert_eq!(unsafe { low_walk_rec(&mut b3) }, unsafe { low_walk_v2(&mut b2) });
        assert_eq!(b3.stamped, b2.stamped);
        assert_eq!(b3.written, b2.written);
        assert_eq!(b3.bytes, b2.bytes);
        assert_eq!(b3.done, b2.done);
        assert_eq!(b3.refused_unsealed, b2.refused_unsealed);
    }

    // Eligibility guards
    let mut bad = LowStampArgs { span_len: 2, max_slots: 8, flags: LOW_FL_RECORDING | LOW_FL_FREE, ..Default::default() };
    assert!(!low_walk_rec_eligible(&bad));
    bad.span_len = 1;
    bad.max_slots = 65;
    assert!(!low_walk_rec_eligible(&bad));
    bad.max_slots = 8;
    bad.flags |= LOW_FL_SWIZZLED;
    assert!(!low_walk_rec_eligible(&bad));
    bad.flags = LOW_FL_FREE;
    assert!(!low_walk_rec_eligible(&bad));
    bad.flags = LOW_FL_RECORDING;
    assert!(!low_walk_rec_eligible(&bad));
}
