use std::sync::atomic::AtomicU64;

use crate::low_stamp::{
    LOW_FL_CONSTANTS, LOW_FL_CX16, LOW_FL_FREE, LOW_FL_PLACED, LOW_FL_RECORDING, LowShape,
    LowStampArgs,
};
use crate::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FREES_LEN, FrameRenewal,
    RecordedTex, ScanParams, StampCold, StampHot, UNINDEXED_WORDS, VIEW_TAG, record_key,
};
use crate::stamp_v3::{V3MissEntry, V3TileEntry, V3UnownedEntry};
use crate::stamp_v4::{
    V4InlineCaches, low_walk_rec, low_walk_rec_eligible, scan_v4_record_raw,
};

const SLOT_MARK: u32 = 0x4d54_5376;
const AREAS: usize = 1 << 14;
const UNOWNED_LEN: usize = 1 << 10;
const MISS_LEN: usize = 1 << 10;
const REQ_BIT: u64 = 1u64 << 63;

fn seal_of(i: u32, g: u32) -> u32 {
    SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}
fn miss_slot_v2(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
}
fn retired_idx(area: u64) -> usize {
    let shifted = area.wrapping_add((area >> 14).wrapping_mul(0x9e5));
    shifted as usize & (AREAS - 1)
}

#[test]
fn stamp_v4_scan_parity_nonheap_heap_all_trans_mixed_and_wide() {
    let mut memo = BloodStampMemo::new(8, 12);
    let frees = vec![7u32; FREES_LEN];
    let epochs = vec![11u32; EPOCH_LEN];
    let dirty = vec![0u64; DIRTY_WORDS];
    let unidx = vec![!0u64; UNINDEXED_WORDS];
    let retired: Box<[AtomicU64; AREAS]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
    let mut unowned = vec![
        V3UnownedEntry { target: 0, want: 0, tiles_gen: u64::MAX };
        UNOWNED_LEN
    ];
    let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN];
    let mut tile_cache = [V3TileEntry::default(); 8];
    tile_cache[3] = V3TileEntry {
        tiles_gen: 10,
        lo: 0x3000_0000,
        end: 0x3100_0000,
        base_dev: 0x9000_0000,
    };

    let n_slots = 80usize;
    let mut table = vec![[0u32; 8]; n_slots];
    for (i, slot) in table.iter_mut().enumerate() {
        let w1 = 0x100 + i as u32;
        let w2 = if i % 4 == 0 {
            0x200 + i as u32
        } else {
            (1u32 << 30) | (0x200 + i as u32)
        };
        if i == 7 || i == 70 {
            continue; // zero slots
        }
        let target = if i % 5 == 0 {
            0x3000_0000 + (i as u64) * 0x1000
        } else {
            0x4000_0000 + (i as u64) * 0x1000
        };
        let dev = if i % 5 == 0 {
            0x9000_0000 + (i as u64) * 0x1000
        } else {
            0x8000_0000 + (i as u64) * 0x1000
        };
        let size = 256u32;
        let word6 = 16u32;
        *slot = [
            VIEW_TAG,
            w1,
            w2,
            size,
            dev as u32,
            (dev >> 32) as u32,
            word6,
            seal_of(w1, w2),
        ];
        if i % 5 == 0 {
            memo.put(
                &StampHot {
                    key: record_key(w1, w2),
                    target,
                    dev,
                    gens: 42,
                    frame: 101,
                    size,
                    word6,
                    frees: 7,
                    epoch0: 11,
                    epoch1: 0,
                    flags: FLAG_HAS_TARGET | FLAG_HAS_TILE | if i % 4 == 0 { FLAG_KIND0 } else { 0 },
                },
                &StampCold {
                    tile_gen: 8,
                    tile_mirrors: 3,
                    full: size,
                    ..Default::default()
                },
            );
        } else if i % 3 == 0 {
            let ue = &mut unowned[unowned_idx(target, u64::from(size))];
            *ue = V3UnownedEntry { target, want: u64::from(size), tiles_gen: 10 };
            let pg = target & !0xffff;
            miss_v2[miss_slot_v2(pg)] = V3MissEntry {
                page: pg,
                tiles_gen: 77,
                frame_tagged: 101 | REQ_BIT,
                skip_epoch: 0,
            };
            retired[retired_idx(target >> 20)].store(40, std::sync::atomic::Ordering::Relaxed);
            memo.put(
                &StampHot {
                    key: record_key(w1, w2),
                    target,
                    dev,
                    gens: 41,
                    frame: 101,
                    size,
                    word6,
                    frees: 7,
                    epoch0: 11,
                    epoch1: 0,
                    flags: FLAG_HAS_TARGET | if i % 4 == 0 { FLAG_KIND0 } else { 0 },
                },
                &StampCold { full: size, ..Default::default() },
            );
        } else {
            memo.put(
                &StampHot {
                    key: record_key(w1, w2),
                    target,
                    dev,
                    gens: 42,
                    frame: 101,
                    size,
                    word6,
                    frees: 7,
                    epoch0: 11,
                    epoch1: 0,
                    flags: FLAG_HAS_TARGET | FLAG_HAS_KEYS | if i % 4 == 0 { FLAG_KIND0 } else { 0 },
                },
                &StampCold { key0: 0x5555 + i as u64, full: size, ..Default::default() },
            );
        }
    }

    let heap_start = 0xf470_0000u64;
    let heap_end = heap_start + 128 * 32;
    let all_trans = [u64::MAX; 4];
    let mixed_trans = [0x5555_5555_5555_5555u64, 0x5555_5555_5555_5555u64, 0, 0];
    let no_trans = [0u64; 4];

    let caches = V4InlineCaches {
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
    let skip_bits = [0x0000_0000_0f0f_0000u64, 0x0000_0000_0000_0003u64, 0, 0];

    for (case, n, hs, he, trans_on, tb, skip) in [
        ("nonheap_fast_32", 32usize, 0u64, 0u64, false, &no_trans[..], None),
        ("nonheap_skip_32", 32, 0, 0, false, &no_trans[..], Some((&skip_bits, 0))),
        ("heap_all_trans_fast_32", 32, heap_start, heap_end, true, &all_trans[..], None),
        ("heap_all_trans_skip_32", 32, heap_start, heap_end, true, &all_trans[..], Some((&skip_bits, 0))),
        ("heap_mixed_fast_32", 32, heap_start, heap_end, true, &mixed_trans[..], None),
        ("heap_mixed_skip_32", 32, heap_start, heap_end, true, &mixed_trans[..], Some((&skip_bits, 0))),
        ("heap_no_trans_fast_32", 32, heap_start, heap_end, false, &all_trans[..], None),
        ("heap_all_trans_skip_wide_80", 80, heap_start, heap_end, true, &all_trans[..], Some((&skip_bits, 0))),
        ("heap_mixed_skip_wide_80", 80, heap_start, heap_end, true, &mixed_trans[..], Some((&skip_bits, 0))),
    ] {
        let mut cfg = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST;
        if trans_on {
            cfg |= CFG_TRANS_ON;
        }
        let params = ScanParams {
            cur_gens: 42,
            cur_frame: 101,
            win_base: 0,
            win_size: 0,
            table_addr: heap_start,
            heap_start: hs,
            heap_end: he,
            heap_stride: 32,
            cfg_flags: cfg,
            pad: 0,
            tile_gen: 10,
            tile_mirrors: 3,
        };
        let mut slow_ref = [0u32; 256];
        let mut tex_ref = [RecordedTex::default(); 512];
        let mut renew_ref = [0u32; 512];
        let st_ref = unsafe {
            memo.scan_batch_record_fast_skip_v2_raw(
                frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unidx.as_ptr(),
                tb.as_ptr(), tb.len(), table.as_ptr().cast(), n, &params,
                slow_ref.as_mut_ptr(), 256, tex_ref.as_mut_ptr(), 512, renew_ref.as_mut_ptr(), 512,
                skip, true, |target, size, dev| {
                    tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev)
                },
                true, |_, _, _| FrameRenewal::None,
                |e, _| {
                    let want = u64::from(e.size).max(1);
                    let ue = unowned[unowned_idx(e.target, want)];
                    ue.tiles_gen == 10 && ue.target == e.target && ue.want == want
                },
            )
        }.expect(case);

        let mut slow_v4 = [0u32; 256];
        let mut tex_v4 = [RecordedTex::default(); 512];
        let mut renew_v4 = [0u32; 512];
        let (st_v4, note_cnt, note_bytes) = unsafe {
            scan_v4_record_raw(
                &memo, frees.as_ptr(), epochs.as_ptr(), dirty.as_ptr(), unidx.as_ptr(),
                tb.as_ptr(), tb.len(), table.as_ptr().cast(), n, &params,
                slow_v4.as_mut_ptr(), 256, tex_v4.as_mut_ptr(), 512, renew_v4.as_mut_ptr(), 512,
                skip, &caches, true, |target, size, dev| {
                    tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev)
                },
                true, |_, _, _| FrameRenewal::None,
                true, |e, _| {
                    let want = u64::from(e.size).max(1);
                    let ue = unowned[unowned_idx(e.target, want)];
                    ue.tiles_gen == 10 && ue.target == e.target && ue.want == want
                },
            )
        }.expect(case);

        assert_eq!(st_v4, st_ref, "stats mismatch in {case}");
        assert_eq!(&slow_v4[..st_v4.slow_count], &slow_ref[..st_ref.slow_count], "slow mismatch in {case}");
        assert_eq!(&tex_v4[..st_v4.tex_count], &tex_ref[..st_ref.tex_count], "tex mismatch in {case}");
        assert_eq!(&renew_v4[..st_v4.renew_count], &renew_ref[..st_ref.renew_count], "renew mismatch in {case}");
        assert_eq!(note_cnt, st_v4.retire_scoped, "note_cnt mismatch in {case}");
        assert_eq!(note_bytes, st_v4.retire_scoped * 256, "note_bytes mismatch in {case}");
    }
}

#[test]
fn stamp_v4_low_walk_rec_parity_held_fresh_write_zero_left_foreign() {
    const TAG: u32 = 0x4549_5676;
    const LO: u64 = 0xf470_0000;
    const HI: u64 = 1u64 << 32;
    const DELTA: u64 = 0x7b40_0000u64.wrapping_sub(LO);

    let mut tags = [0u32; 1024];
    let mut is_buf = [0u64; 16];
    let mut shapes = [LowShape::default(); 1024];
    tags[3] = 4;
    is_buf[0] = 1 << 3;
    shapes[3] = LowShape { off: 64, size: 128, word6: 16, flags: 2, pad: 0 };

    let make_table = |fresh: bool| -> Vec<[u32; 8]> {
        let mut t = vec![[0u32; 8]; 12];
        for (i, s) in t.iter_mut().enumerate() {
            if i == 2 || i == 7 {
                continue; // zero slots
            }
            if i == 10 {
                s[0] = 0xdead_beef; // foreign stop
                continue;
            }
            let (w1, w2, sz, dev) = if i == 5 {
                // left slot (out of span)
                let p = (256u64 << 47) | 0x1000_0000;
                (p as u32, (1u32 << 30) | (p >> 32) as u32, 256u32, 0u64)
            } else if i % 4 == 0 {
                let p = (3u64 << 40) | (LO + (i as u64) * 0x1000);
                (p as u32, (2u32 << 30) | (p >> 32) as u32, 128, (LO + (i as u64) * 0x1000 + 64).wrapping_add(DELTA))
            } else {
                let p = (256u64 << 47) | (LO + (i as u64) * 0x1000);
                (p as u32, (1u32 << 30) | (p >> 32) as u32, 256, (LO + (i as u64) * 0x1000).wrapping_add(DELTA))
            };
            let seal = seal_of(w1, w2);
            *s = [
                TAG, w1, w2,
                if fresh { 0 } else { sz },
                if fresh { 0 } else { dev as u32 },
                if fresh { 0 } else { (dev >> 32) as u32 },
                if fresh { 0 } else { 16 },
                seal,
            ];
        }
        t
    };

    for fresh in [false, true] {
        let mut t2 = make_table(fresh);
        let mut t4 = make_table(fresh);
        let unidx: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(!0u64)));
        let wgen = AtomicU64::new(0);
        let wcnt = AtomicU64::new(0);
        let mut tk2 = [0u64; 16];
        let mut tv2 = [0u32; 16];
        let mut tk4 = [0u64; 16];
        let mut tv4 = [0u32; 16];
        let mk_args = |tbl: &mut [[u32; 8]], tk: &mut [u64; 16], tv: &mut [u32; 16]| LowStampArgs {
            table_addr: tbl.as_mut_ptr() as u64,
            max_slots: tbl.len() as u64,
            delta: DELTA,
            span_len: 1,
            spans_lo: [LO, 0, 0, 0, 0, 0, 0, 0],
            spans_hi: [HI, 0, 0, 0, 0, 0, 0, 0],
            shape_tags_ptr: tags.as_ptr() as u64,
            shape_is_buf_ptr: is_buf.as_ptr() as u64,
            shape_lean_ptr: shapes.as_ptr() as u64,
            unindexed_ptr: unidx.as_ptr() as u64,
            written_gen_ptr: &wgen as *const AtomicU64 as u64,
            written_count_ptr: &wcnt as *const AtomicU64 as u64,
            tex_keys_ptr: tk.as_mut_ptr() as u64,
            tex_vol_ptr: tv.as_mut_ptr() as u64,
            cbv_stride: 16,
            flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | LOW_FL_CX16,
            ..Default::default()
        };
        let mut a2 = mk_args(&mut t2, &mut tk2, &mut tv2);
        let mut a4 = mk_args(&mut t4, &mut tk4, &mut tv4);
        assert!(low_walk_rec_eligible(&a4));
        assert!(unsafe { crate::low_stamp::walk(&mut a2) });
        assert!(unsafe { low_walk_rec(&mut a4) });
        assert_eq!(a4.done, a2.done, "done fresh={fresh}");
        assert_eq!(a4.first, a2.first, "first fresh={fresh}");
        assert_eq!(a4.end, a2.end, "end fresh={fresh}");
        assert_eq!(a4.len, a2.len, "len fresh={fresh}");
        assert_eq!(a4.zeros, a2.zeros, "zeros fresh={fresh}");
        assert_eq!(a4.stamped, a2.stamped, "stamped fresh={fresh}");
        assert_eq!(a4.written, a2.written, "written fresh={fresh}");
        assert_eq!(a4.left, a2.left, "left fresh={fresh}");
        assert_eq!(a4.foreign, a2.foreign, "foreign fresh={fresh}");
        assert_eq!(a4.bytes, a2.bytes, "bytes fresh={fresh}");
        assert_eq!(a4.wrote_events, a2.wrote_events, "wrote_events fresh={fresh}");
        assert_eq!(a4.wrote_bytes, a2.wrote_bytes, "wrote_bytes fresh={fresh}");
        assert_eq!(a4.tex_keys_len, a2.tex_keys_len, "tex_keys_len fresh={fresh}");
        assert_eq!(&tk4[..a4.tex_keys_len as usize], &tk2[..a2.tex_keys_len as usize]);
        assert_eq!(&tv4[..a4.tex_keys_len as usize], &tv2[..a2.tex_keys_len as usize]);
        assert_eq!(t4, t2, "table bytes fresh={fresh}");
    }
}
