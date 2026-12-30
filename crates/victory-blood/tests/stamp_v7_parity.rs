//! Exhaustive + randomized parity tests and pinned-core benchmarks for `stamp_v7`.
//!
//! Run parity:
//!   CARGO_BUILD_JOBS=2 nice -n 19 cargo test -p victory-blood --release --test stamp_v7_parity
//! Run benchmark on core 0:
//!   taskset -c 0 <bin> --ignored --nocapture --test-threads=1

use std::sync::atomic::{AtomicU64, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_VOLATILE,
    FREES_LEN, FrameRenewal, RecordedTex, ScanParams, StampCold, StampHot, UNINDEXED_WORDS,
    VIEW_TAG, record_key,
};
use victory_blood::stamp_v3::{V3MissEntry, V3TileEntry, V3UnownedEntry};
use victory_blood::stamp_v5::{V5GranuleEntry, V5InlineCaches, V5PromoteEntry};
use victory_blood::stamp_v6::{
    StampV6Cfg, StampV6Out, V6_CFG_HOST_REVAL_ON, V6_CFG_PROMOTE_CHECK, V6_CFG_RETIRE_SCOPED,
    V6_CFG_REVAL_TILE, call_raw_fast as v6_fast, call_raw_skip as v6_skip,
    classify_batch as v6_classify_batch,
};
use victory_blood::stamp_v7::{
    StampV7Cfg, StampV7Out, V7_CFG_HAS_SKIP, V7_CFG_HOST_REVAL_ON, V7_CFG_PROMOTE_CHECK,
    V7_CFG_RETIRE_SCOPED, V7_CFG_REVAL_TILE, call_raw_fast as v7_fast, call_raw_skip as v7_skip,
    classify_batch as v7_classify_batch, diff_batch as v7_diff_batch, memo_raw_parts,
    pack_headers as v7_pack_headers, scan_v7_record_raw,
};

const SLOT_MARK: u32 = 0x4d54_5376;
const AREAS: usize = 1 << 14;
const UNOWNED_LEN: usize = 1 << 10;
const GRANULE_LEN: usize = 1 << 12;
const PROMOTE_LEN: usize = 1 << 11;
const MISS_LEN: usize = 1 << 10;
const REQ_BIT: u64 = 1u64 << 63;
const GRANULE_MASK: u64 = 0xffff;

fn seal_of(i: u32, g: u32) -> u32 { SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b) }
fn unowned_idx(target: u64, want: u64) -> usize { ((target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9)) >> 54) as usize }
fn granule_idx(page: u64) -> usize { (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 52) as usize }
fn promote_idx(start_page: u64, end_page: u64) -> usize { (((start_page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (end_page >> 16).wrapping_mul(0xbf58_476d_1ce4_e5b9)) >> 53) as usize }
fn miss_slot_v2(page: u64) -> usize { (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize }
fn retired_idx(area: u64) -> usize { area.wrapping_add((area >> 14).wrapping_mul(0x9e5)) as usize & (AREAS - 1) }

fn rust_classify_batch(table: &[[u32; 8]], cfg_flags: u32, out_view: &mut [u64], out_zero: &mut [u64], out_cand: &mut [u64]) -> (usize, bool) {
    let n_slots = table.len();
    let words = n_slots.div_ceil(64);
    for w in 0..words {
        out_view[w] = 0; out_zero[w] = 0; out_cand[w] = 0;
    }
    let kind0_on = (cfg_flags & CFG_KIND0_ON) != 0;
    let title_fast = (cfg_flags & CFG_TITLE_FAST) != 0;
    let (mut scanned_len, mut stopped_foreign) = (n_slots, false);
    for (i, s) in table.iter().enumerate() {
        let (w, bit) = (i >> 6, 1u64 << (i & 63));
        if s[0] != VIEW_TAG {
            if s[0] == 0 && s[1] == 0 && s[2] == 0 {
                out_zero[w] |= bit;
                continue;
            }
            scanned_len = i + 1;
            stopped_foreign = true;
            break;
        }
        out_view[w] |= bit;
        let kind = s[2] >> 30;
        let ok_kind = kind == 1 || kind == 2 || (kind == 0 && kind0_on);
        let ok_title = !title_fast || (s[5] & 0x8000_0000) == 0;
        if ok_kind && ok_title {
            out_cand[w] |= bit;
        }
    }
    (scanned_len, stopped_foreign)
}

fn rust_diff_batch(a: &[u8], b: &[u8], mask: &[u8; 32], n_slots: usize, out: &mut [u64]) -> usize {
    out[..n_slots.div_ceil(64)].fill(0);
    let mut changed = 0usize;
    for i in 0..n_slots {
        let off = i * 32;
        let mut diff = false;
        for j in 0..32 {
            if mask[j] >= 0x80 && a[off + j] != b[off + j] {
                diff = true;
                break;
            }
        }
        if diff {
            out[i >> 6] |= 1u64 << (i & 63);
            changed += 1;
        }
    }
    changed
}

fn rust_pack_headers(table: &[u8], n_slots: usize, out: &mut [u8]) {
    for i in 0..n_slots {
        let (s, d) = (i * 32, i * 16);
        out[d..d + 12].copy_from_slice(&table[s..s + 12]);
        out[d + 12..d + 16].copy_from_slice(&table[s + 20..s + 24]);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

struct Fixture {
    memo: BloodStampMemo,
    frees: Vec<u32>,
    epochs: Vec<u32>,
    dirty: Vec<u64>,
    unidx: Vec<u64>,
    retired: Box<[AtomicU64; AREAS]>,
    unowned: Vec<V3UnownedEntry>,
    granules: Vec<V5GranuleEntry>,
    promote: Vec<V5PromoteEntry>,
    miss_v2: Vec<V3MissEntry>,
    tile_cache: [V3TileEntry; 8],
    table: Vec<[u32; 8]>,
}

impl Fixture {
    fn build(n_slots: usize, seed: u64, miss_heavy: bool, with_foreign: bool, zero_heavy: bool) -> Self {
        let mut rng = Rng(seed);
        let mut memo = BloodStampMemo::new(10, 14);
        let (frees, epochs) = (vec![7u32; FREES_LEN], vec![11u32; EPOCH_LEN]);
        let mut dirty = vec![0u64; DIRTY_WORDS];
        let unidx = vec![!0u64; UNINDEXED_WORDS];
        let retired: Box<[AtomicU64; AREAS]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let mut unowned = vec![V3UnownedEntry { target: 0, want: 0, tiles_gen: u64::MAX }; UNOWNED_LEN];
        let mut granules = vec![V5GranuleEntry { page: 0, tiles_gen: u64::MAX }; GRANULE_LEN];
        let mut promote = vec![V5PromoteEntry { start_page: 0, end_page: 0, frame: u64::MAX, tiles_gen: u64::MAX }; PROMOTE_LEN];
        let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN];
        let mut tile_cache = [V3TileEntry::default(); 8];
        tile_cache[3] = V3TileEntry { tiles_gen: 10, lo: 0x3000_0000, end: 0x3200_0000, base_dev: 0x9000_0000 };
        dirty[0] |= 1u64 << 3;

        let mut table = vec![[0u32; 8]; n_slots];
        for (i, slot) in table.iter_mut().enumerate() {
            if with_foreign && i + 1 == n_slots && n_slots > 4 {
                slot[0] = 0xdead_beef;
                continue;
            }
            let r = rng.below(100);
            if r < if zero_heavy { 75 } else { 8 } {
                continue;
            }
            let w1 = 0x100 + i as u32;
            let kind = match r { 0..28 => 0u32, 28..64 => 1u32, _ => 2u32 };
            let w2 = (kind << 30) | (0x200 + i as u32);
            let is_tile = (72..82).contains(&r);
            let is_retire = (28..52).contains(&r);
            let is_tex = (52..72).contains(&r);
            let is_memo_miss = miss_heavy && (i & 3) == 1;
            let is_k1 = is_tex && (i & 1) == 1;
            let (target, dev) = if is_tile {
                (0x3000_0000 + (i as u64) * 0x1000, 0x9000_0000 + (i as u64) * 0x1000)
            } else {
                (0x4000_0000 + (i as u64) * 0x1000, 0x8000_0000 + (i as u64) * 0x1000)
            };
            let (size, word6) = (256u32, 16u32);
            *slot = [VIEW_TAG, w1, w2, size, dev as u32, (dev >> 32) as u32, word6, seal_of(w1, w2)];
            if is_memo_miss { continue; }
            let k0_flag = if kind == 0 { FLAG_KIND0 } else { 0 };
            if is_tile {
                memo.put(
                    &StampHot { key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6, frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | FLAG_HAS_TILE | k0_flag },
                    &StampCold { tile_gen: 8, tile_mirrors: 3, full: size, ..Default::default() },
                );
            } else if is_retire {
                let want = u64::from(size);
                let pg = target & !GRANULE_MASK;
                let end_pg = (target + want + GRANULE_MASK) & !GRANULE_MASK;
                if miss_heavy {
                    granules[granule_idx(pg)] = V5GranuleEntry { page: pg, tiles_gen: 10 };
                    promote[promote_idx(pg, end_pg)] = V5PromoteEntry { start_page: pg, end_page: end_pg, frame: 101, tiles_gen: 10 };
                } else {
                    unowned[unowned_idx(target, want)] = V3UnownedEntry { target, want, tiles_gen: 10 };
                    miss_v2[miss_slot_v2(pg)] = V3MissEntry { page: pg, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
                }
                retired[retired_idx(target >> 20)].store(40, Ordering::Relaxed);
                memo.put(
                    &StampHot { key: record_key(w1, w2), target, dev, gens: 41, frame: 101, size, word6, frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | k0_flag },
                    &StampCold { full: size, ..Default::default() },
                );
            } else if is_tex {
                let flags = FLAG_HAS_TARGET | FLAG_HAS_KEYS | k0_flag | if is_k1 { FLAG_HAS_KEY1 | FLAG_VOLATILE } else { 0 };
                memo.put(
                    &StampHot { key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6, frees: 7, epoch0: 11, epoch1: 11, flags },
                    &StampCold { key0: 0x5555 + i as u64, key1: if is_k1 { 0x9999 + i as u64 } else { 0 }, full: size, ..Default::default() },
                );
            } else {
                memo.put(
                    &StampHot { key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6, frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | k0_flag },
                    &StampCold { full: size, ..Default::default() },
                );
            }
        }
        Self { memo, frees, epochs, dirty, unidx, retired, unowned, granules, promote, miss_v2, tile_cache, table }
    }
}

#[test]
fn stamp_v7_parity_exhaustive_and_randomized() {
    let heap_start = 0xf470_0000u64;
    let (all_trans, mixed_trans, no_trans) = ([u64::MAX; 8], [0x5555_5555_5555_5555u64; 8], [0u64; 8]);
    let skip_bits = [0x0000_0000_0f0f_0000u64, 0x0000_0000_0000_0003u64, 0, 0];

    for seed in [0x1234_5678u64, 0x9e37_79b9, 0xdead_cafe] {
        for n in [1usize, 4, 7, 8, 9, 12, 16, 31, 32, 63, 64, 80, 128, 256] {
            for miss_heavy in [false, true] {
                let fx = Fixture::build(n, seed ^ n as u64, miss_heavy, n >= 12, false);
                let heap_end = heap_start + (n as u64 + 32) * 32;
                let caches = V5InlineCaches {
                    v4: victory_blood::stamp_v4::V4InlineCaches {
                        retired_ptr: fx.retired.as_ptr() as *const u64, unowned_ptr: fx.unowned.as_ptr(),
                        unowned_tiles_gen: 10, miss_v2_ptr: fx.miss_v2.as_ptr(), front_epoch: 77,
                        tile_cache_ptr: fx.tile_cache.as_ptr(), host_reval_on: true, promote_off: false, promote_check: true,
                    },
                    unowned_granule_ptr: fx.granules.as_ptr(),
                    promote_seen_ptr: fx.promote.as_ptr(),
                };
                for (case, hs, he, trans_on, tb, skip) in [
                    ("nonheap_fast", 0u64, 0u64, false, &no_trans[..], None),
                    ("nonheap_skip", 0, 0, false, &no_trans[..], Some((&skip_bits, 0))),
                    ("heap_all_trans", heap_start, heap_end, true, &all_trans[..], None),
                    ("heap_mixed", heap_start, heap_end, true, &mixed_trans[..], None),
                    ("heap_mixed_skip", heap_start, heap_end, true, &mixed_trans[..], Some((&skip_bits, 0))),
                ] {
                    let cfg = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
                        | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST
                        | if trans_on { CFG_TRANS_ON } else { 0 };
                    let params = ScanParams {
                        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0,
                        table_addr: heap_start, heap_start: hs, heap_end: he, heap_stride: 32,
                        cfg_flags: cfg, pad: 0, tile_gen: 10, tile_mirrors: 3,
                    };
                    let check_tile = |t: u64, s: u64, d: u64| fx.tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= t && t + s <= te.end && te.base_dev + (t - te.lo) == d);
                    let check_retire = |e: &StampHot, _: &StampCold| {
                        let want = u64::from(e.size).max(1);
                        let (ue, ge) = (fx.unowned[unowned_idx(e.target, want)], fx.granules[granule_idx(e.target & !GRANULE_MASK)]);
                        (ue.tiles_gen == 10 && ue.target == e.target && ue.want == want) || (ge.tiles_gen == 10 && ge.page == (e.target & !GRANULE_MASK))
                    };
                    let (mut slow_ref, mut tex_ref, mut renew_ref) = ([0u32; 256], [RecordedTex::default(); 512], [0u32; 512]);
                    let st_ref = unsafe {
                        fx.memo.scan_batch_record_fast_skip_v2_raw(
                            fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(), fx.unidx.as_ptr(),
                            tb.as_ptr(), tb.len(), fx.table.as_ptr().cast(), n, &params, slow_ref.as_mut_ptr(), 256,
                            tex_ref.as_mut_ptr(), 512, renew_ref.as_mut_ptr(), 512, skip, true, check_tile,
                            true, |_, _, _| FrameRenewal::None, check_retire,
                        )
                    }.expect("ref");
                    let (mut slow_v7, mut tex_v7, mut renew_v7) = ([0u32; 256], [RecordedTex::default(); 512], [0u32; 512]);
                    let (st_v7, note_cnt, note_bytes) = unsafe {
                        scan_v7_record_raw(
                            &fx.memo, fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(), fx.unidx.as_ptr(),
                            tb.as_ptr(), tb.len(), fx.table.as_ptr().cast(), n, &params, slow_v7.as_mut_ptr(), 256,
                            tex_v7.as_mut_ptr(), 512, renew_v7.as_mut_ptr(), 512, skip, &caches, true, check_tile,
                            true, |_, _, _| FrameRenewal::None, true, check_retire,
                        )
                    }.expect("v7");
                    assert_eq!(st_v7, st_ref, "stats {case} n={n} miss={miss_heavy} seed={seed:#x}");
                    assert_eq!(&slow_v7[..st_v7.slow_count], &slow_ref[..st_ref.slow_count], "slow {case} n={n}");
                    assert_eq!(&tex_v7[..st_v7.tex_count], &tex_ref[..st_ref.tex_count], "tex {case} n={n}");
                    assert_eq!(&renew_v7[..st_v7.renew_count], &renew_ref[..st_ref.renew_count], "renew {case} n={n}");
                    assert_eq!((note_cnt, note_bytes), (st_v7.retire_scoped, st_v7.retire_scoped * 256));

                    for cflags in [cfg, cfg & !CFG_KIND0_ON, cfg & !CFG_TITLE_FAST, 0] {
                        let (mut rv, mut rz, mut rc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                        let (mut bv, mut bz, mut bc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                        let r_cl = rust_classify_batch(&fx.table, cflags, &mut rv, &mut rz, &mut rc);
                        let b_cl = unsafe { v7_classify_batch(fx.table.as_ptr().cast(), n, cflags, &mut bv, &mut bz, &mut bc) }.expect("classify");
                        let w = n.div_ceil(64);
                        assert_eq!(b_cl, r_cl, "classify len/foreign n={n} cflags={cflags:#x}");
                        assert_eq!((&bv[..w], &bz[..w], &bc[..w]), (&rv[..w], &rz[..w], &rc[..w]));
                    }
                }
            }
        }
    }
}

#[test]
fn stamp_v7_diff_batch_and_pack_headers_parity() {
    let mut rng = Rng(0xabcdef01_23456789);
    for n in [1usize, 7, 8, 17, 64, 129, 512] {
        let bytes = n * 32;
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        for i in 0..bytes {
            let v = (rng.next() & 0xff) as u8;
            a[i] = v; b[i] = v;
        }
        for i in 0..n {
            if i % 3 == 0 { b[i * 32 + 28] ^= 0x5a; }
            if i % 5 == 0 { b[i * 32 + 17] ^= 0x01; }
        }
        let mut mask = [0xffu8; 32];
        mask[28..32].fill(0x00);
        let words = n.div_ceil(64);
        let (mut rd, mut bd) = (vec![0u64; words], vec![0u64; words]);
        assert_eq!(v7_diff_batch(&a, &b, &mask, n, &mut bd).expect("diff"), rust_diff_batch(&a, &b, &mask, n, &mut rd));
        assert_eq!(bd, rd);
        let (mut rh, mut bh) = (vec![0u8; n * 16], vec![0u8; n * 16]);
        rust_pack_headers(&a, n, &mut rh);
        assert!(v7_pack_headers(&a, n, &mut bh));
        assert_eq!(bh, rh);
    }
}

#[test]
fn stamp_v7_supports_512_slots_and_foreign_mid_group() {
    let n = 512usize;
    let mut fx = Fixture::build(n, 0xbeef_5678, true, false, false);
    fx.table[10][2] = (3u32 << 30) | 0x42;
    fx.table[18][5] |= 0x8000_0000;
    let (ctrl, hot, cold, mask) = memo_raw_parts(&fx.memo);
    let (mut slow, mut tex, mut renew, mut cb) = ([0u32; 512], [RecordedTex::default(); 1024], [0u32; 1024], [0u64; 512]);
    let cfg = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
        | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST
        | V7_CFG_REVAL_TILE | V7_CFG_RETIRE_SCOPED | V7_CFG_HOST_REVAL_ON | V7_CFG_PROMOTE_CHECK;
    let cfg7 = StampV7Cfg {
        frees_ptr: fx.frees.as_ptr() as u64, key_epochs_ptr: fx.epochs.as_ptr() as u64,
        dirty_bits_ptr: fx.dirty.as_ptr() as u64, unindexed_bits_ptr: fx.unidx.as_ptr() as u64,
        table_words_ptr: fx.table.as_ptr() as u64, out_slow_ptr: slow.as_mut_ptr() as u64,
        out_tex_ptr: tex.as_mut_ptr() as u64, out_cb_ptr: cb.as_mut_ptr() as u64,
        out_renew_ptr: renew.as_mut_ptr() as u64, retired_ptr: fx.retired.as_ptr() as u64,
        unowned_ptr: fx.unowned.as_ptr() as u64, miss_v2_ptr: fx.miss_v2.as_ptr() as u64,
        tile_cache_ptr: fx.tile_cache.as_ptr() as u64, mask, n_slots: n as u64,
        out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: 512, out_renew_cap: 1024,
        cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
        front_epoch: 77, cfg_flags: cfg, unowned_granule_ptr: fx.granules.as_ptr() as u64,
        promote_seen_ptr: fx.promote.as_ptr() as u64, ..Default::default()
    };
    let mut out7 = StampV7Out::default();
    assert!(unsafe { v7_fast(ctrl, hot, cold, &cfg7, &mut out7) });
    let (mut slow6, mut tex6, mut renew6, mut cb6) = ([0u32; 512], [RecordedTex::default(); 1024], [0u32; 1024], [0u64; 512]);
    let cfg6 = StampV6Cfg {
        frees_ptr: cfg7.frees_ptr, key_epochs_ptr: cfg7.key_epochs_ptr, dirty_bits_ptr: cfg7.dirty_bits_ptr,
        unindexed_bits_ptr: cfg7.unindexed_bits_ptr, table_words_ptr: cfg7.table_words_ptr,
        out_slow_ptr: slow6.as_mut_ptr() as u64, out_tex_ptr: tex6.as_mut_ptr() as u64,
        out_cb_ptr: cb6.as_mut_ptr() as u64, out_renew_ptr: renew6.as_mut_ptr() as u64,
        retired_ptr: cfg7.retired_ptr, unowned_ptr: cfg7.unowned_ptr, miss_v2_ptr: cfg7.miss_v2_ptr,
        tile_cache_ptr: cfg7.tile_cache_ptr, mask, n_slots: n as u64,
        out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: 512, out_renew_cap: 1024,
        cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
        front_epoch: 77, cfg_flags: cfg, unowned_granule_ptr: cfg7.unowned_granule_ptr,
        promote_seen_ptr: cfg7.promote_seen_ptr, ..Default::default()
    };
    let mut out6 = StampV6Out::default();
    assert!(unsafe { v6_fast(ctrl, hot, cold, &cfg6, &mut out6) });
    assert_eq!((out7.out_scanned_len, out7.out_slow_count, out7.out_hits, out7.out_zeros),
               (out6.out_scanned_len, out6.out_slow_count, out6.out_hits, out6.out_zeros));
    assert_eq!((out7.out_tex_count, out7.out_cb_count, out7.out_retire_inline),
               (out6.out_tex_count, out6.out_cb_count, out6.out_retire_inline));
    assert_eq!(&slow[..out7.out_slow_count as usize], &slow6[..out6.out_slow_count as usize]);
    let (mut cfg7_s, mut cfg6_s) = (cfg7, cfg6);
    cfg7_s.n_slots = 64; cfg7_s.skip0 = 0x5555_5555_5555_5555; cfg7_s.cfg_flags |= V7_CFG_HAS_SKIP;
    cfg6_s.n_slots = 64; cfg6_s.skip0 = 0x5555_5555_5555_5555; cfg6_s.cfg_flags |= victory_blood::stamp_v6::V6_CFG_HAS_SKIP;
    let (mut o7s, mut o6s) = (StampV7Out::default(), StampV6Out::default());
    assert!(unsafe { v7_skip(ctrl, hot, cold, &cfg7_s, &mut o7s) });
    assert!(unsafe { v6_skip(ctrl, hot, cold, &cfg6_s, &mut o6s) });
    assert_eq!((o7s.out_hits, o7s.out_slow_count), (o6s.out_hits, o6s.out_slow_count));
}

fn thread_cpu_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
    }
    #[cfg(not(target_os = "linux"))]
    { 0 }
}

fn median_of(v: &mut [f64]) -> f64 { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] }

fn bench_median_ns(rounds: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    let mut s = Vec::with_capacity(rounds);
    for _ in 0..(iters / 5).max(1) { f(); }
    for _ in 0..rounds {
        let t0 = thread_cpu_ns();
        for _ in 0..iters { f(); }
        s.push((thread_cpu_ns().saturating_sub(t0)) as f64 / iters as f64);
    }
    median_of(&mut s)
}

#[test]
#[ignore = "3-way pinned-core benchmark: Rust vs Blood v6 vs Blood v7 (8..512 slots)"]
fn bench_stamp_v7_3way() {
    const ROUNDS: usize = 7;
    for (label, miss_heavy, zero_heavy) in [
        ("hit_heavy (all inline hits)", false, false),
        ("miss_heavy (granule_only + 25% SwissMap misses)", true, false),
        ("zero_heavy (75% empty slots)", false, true),
    ] {
        println!("\n=== 3-Way scan_fast Benchmark [{label}] (median thread-CPU ns/table, core 0) ===");
        println!("{:<8} {:>12} {:>12} {:>12} {:>10} {:>10}", "slots", "Rust(ns)", "V6(ns)", "V7(ns)", "V7/Rust", "V7/V6");
        for n in [8usize, 16, 32, 64, 128, 256, 512] {
            let fx = Fixture::build(n, 0xfeed_face ^ n as u64, miss_heavy, false, zero_heavy);
            let (ctrl, hot, cold, mask) = memo_raw_parts(&fx.memo);
            let (mut slow, mut tex, mut renew, mut cb) = ([0u32; 512], [RecordedTex::default(); 1024], [0u32; 1024], [0u64; 512]);
            let cfg_flags = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST;
            let params = ScanParams {
                cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0, table_addr: 0,
                heap_start: 0, heap_end: 0, heap_stride: 32, cfg_flags, pad: 0, tile_gen: 10, tile_mirrors: 3,
            };
            let cfg_b = cfg_flags | V6_CFG_REVAL_TILE | V6_CFG_RETIRE_SCOPED | V6_CFG_HOST_REVAL_ON | V6_CFG_PROMOTE_CHECK;
            let (fp, ep, dp, up, tp) = (fx.frees.as_ptr() as u64, fx.epochs.as_ptr() as u64, fx.dirty.as_ptr() as u64, fx.unidx.as_ptr() as u64, fx.table.as_ptr() as u64);
            let (slp, txp, cbp, rnp) = (slow.as_mut_ptr() as u64, tex.as_mut_ptr() as u64, cb.as_mut_ptr() as u64, renew.as_mut_ptr() as u64);
            let (rp, uwp, mvp, tcp) = (fx.retired.as_ptr() as u64, fx.unowned.as_ptr() as u64, fx.miss_v2.as_ptr() as u64, fx.tile_cache.as_ptr() as u64);
            let (gp, pp) = (fx.granules.as_ptr() as u64, fx.promote.as_ptr() as u64);
            let cfg6 = StampV6Cfg {
                frees_ptr: fp, key_epochs_ptr: ep, dirty_bits_ptr: dp, unindexed_bits_ptr: up, table_words_ptr: tp,
                out_slow_ptr: slp, out_tex_ptr: txp, out_cb_ptr: cbp, out_renew_ptr: rnp,
                retired_ptr: rp, unowned_ptr: uwp, miss_v2_ptr: mvp, tile_cache_ptr: tcp, mask, n_slots: n as u64,
                out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: 512, out_renew_cap: 1024,
                cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
                front_epoch: 77, cfg_flags: cfg_b, unowned_granule_ptr: gp, promote_seen_ptr: pp, ..Default::default()
            };
            let cfg7 = StampV7Cfg {
                frees_ptr: fp, key_epochs_ptr: ep, dirty_bits_ptr: dp, unindexed_bits_ptr: up, table_words_ptr: tp,
                out_slow_ptr: slp, out_tex_ptr: txp, out_cb_ptr: cbp, out_renew_ptr: rnp,
                retired_ptr: rp, unowned_ptr: uwp, miss_v2_ptr: mvp, tile_cache_ptr: tcp, mask, n_slots: n as u64,
                out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: 512, out_renew_cap: 1024,
                cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
                front_epoch: 77, cfg_flags: cfg_b, unowned_granule_ptr: gp, promote_seen_ptr: pp, ..Default::default()
            };
            let iters = (400_000 / n).clamp(4_000, 60_000);
            let check_tile = |t: u64, s: u64, d: u64| fx.tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= t && t + s <= te.end && te.base_dev + (t - te.lo) == d);
            let check_retire = |e: &StampHot, _: &StampCold| {
                let want = u64::from(e.size).max(1);
                let (ue, ge) = (fx.unowned[unowned_idx(e.target, want)], fx.granules[granule_idx(e.target & !GRANULE_MASK)]);
                (ue.tiles_gen == 10 && ue.target == e.target && ue.want == want) || (ge.tiles_gen == 10 && ge.page == (e.target & !GRANULE_MASK))
            };
            let (mut rust_s, mut v6_s, mut v7_s) = (Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS));
            let (mut o6, mut o7) = (StampV6Out::default(), StampV7Out::default());
            for round in 0..=ROUNDS {
                let t0 = thread_cpu_ns();
                for _ in 0..iters {
                    std::hint::black_box(unsafe { fx.memo.scan_batch_record_fast_skip_v2_raw(
                        fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(), fx.unidx.as_ptr(),
                        std::ptr::null(), 0, fx.table.as_ptr().cast(), n, &params, slow.as_mut_ptr(), 512,
                        tex.as_mut_ptr(), 1024, renew.as_mut_ptr(), 1024, None, true, check_tile,
                        true, |_, _, _| FrameRenewal::None, check_retire,
                    ) });
                }
                let dt_r = (thread_cpu_ns().saturating_sub(t0)) as f64 / iters as f64;
                let t1 = thread_cpu_ns();
                for _ in 0..iters { std::hint::black_box(unsafe { v6_fast(ctrl, hot, cold, &cfg6, &mut o6) }); std::hint::black_box(o6.out_hits); }
                let dt_6 = (thread_cpu_ns().saturating_sub(t1)) as f64 / iters as f64;
                let t2 = thread_cpu_ns();
                for _ in 0..iters { std::hint::black_box(unsafe { v7_fast(ctrl, hot, cold, &cfg7, &mut o7) }); std::hint::black_box(o7.out_hits); }
                let dt_7 = (thread_cpu_ns().saturating_sub(t2)) as f64 / iters as f64;
                if round > 0 { rust_s.push(dt_r); v6_s.push(dt_6); v7_s.push(dt_7); }
            }
            let (rust_ns, v6_ns, v7_ns) = (median_of(&mut rust_s), median_of(&mut v6_s), median_of(&mut v7_s));
            println!("{:<8} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x {:>9.2}x", n, rust_ns, v6_ns, v7_ns, rust_ns / v7_ns, v6_ns / v7_ns);
        }
    }

    println!("\n=== 3-Way classify_batch Benchmark (median thread-CPU ns/table, core 0) ===");
    println!("{:<8} {:>12} {:>12} {:>12} {:>10} {:>10}", "slots", "Rust(ns)", "V6(ns)", "V7(ns)", "V7/Rust", "V7/V6");
    for n in [8usize, 16, 32, 64, 128, 256, 512] {
        let fx = Fixture::build(n, 0xc0de_cafe ^ n as u64, false, false, false);
        let cfg = CFG_KIND0_ON | CFG_TITLE_FAST;
        let (mut rv, mut rz, mut rc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let (mut v6v, mut v6z, mut v6c) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let (mut v7v, mut v7z, mut v7c) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let iters = (500_000 / n).clamp(5_000, 100_000);
        let r_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(rust_classify_batch(&fx.table, cfg, &mut rv, &mut rz, &mut rc)); });
        let v6_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(unsafe { v6_classify_batch(fx.table.as_ptr().cast(), n, cfg, &mut v6v, &mut v6z, &mut v6c) }); });
        let v7_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(unsafe { v7_classify_batch(fx.table.as_ptr().cast(), n, cfg, &mut v7v, &mut v7z, &mut v7c) }); });
        println!("{:<8} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x {:>9.2}x", n, r_ns, v6_ns, v7_ns, r_ns / v7_ns, v6_ns / v7_ns);
    }

    println!("\n=== diff_batch & pack_headers Benchmark (median thread-CPU ns/table, core 0) ===");
    println!("{:<8} {:>12} {:>12} {:>10} {:>12} {:>12} {:>10}", "slots", "RustDiff", "V7Diff", "Speedup", "RustPack", "V7Pack", "Speedup");
    for n in [8usize, 32, 64, 128, 256, 512] {
        let a = vec![0x33u8; n * 32];
        let mut b = a.clone();
        b[(n - 1) * 32 + 16] ^= 1;
        let mut mask = [0xffu8; 32];
        mask[28..32].fill(0);
        let (mut rd, mut bd) = (vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]);
        let (mut rh, mut bh) = (vec![0u8; n * 16], vec![0u8; n * 16]);
        let iters = (400_000 / n).clamp(4_000, 60_000);
        let rd_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(rust_diff_batch(&a, &b, &mask, n, &mut rd)); });
        let vd_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(v7_diff_batch(&a, &b, &mask, n, &mut bd)); });
        let rp_ns = bench_median_ns(ROUNDS, iters, || { rust_pack_headers(&a, n, &mut rh); std::hint::black_box(rh[0]); });
        let vp_ns = bench_median_ns(ROUNDS, iters, || { v7_pack_headers(&a, n, &mut bh); std::hint::black_box(bh[0]); });
        println!("{:<8} {:>12.1} {:>12.1} {:>9.2}x {:>12.1} {:>12.1} {:>9.2}x", n, rd_ns, vd_ns, rd_ns / vd_ns, rp_ns, vp_ns, rp_ns / vp_ns);
    }
}
