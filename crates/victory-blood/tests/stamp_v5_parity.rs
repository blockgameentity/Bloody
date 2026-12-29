//! Exhaustive + randomized parity tests and 3-way pinned-core benchmark for `stamp_v5`.
//!
//! Run parity:
//!   CARGO_BUILD_JOBS=2 nice -n 19 cargo test -p victory-blood --test stamp_v5_parity
//! Run 3-way benchmark on core 0:
//!   CARGO_BUILD_JOBS=2 nice -n 19 taskset -c 0 cargo test -p victory-blood --release --test stamp_v5_parity -- --ignored --nocapture --test-threads=1

use std::sync::atomic::{AtomicU64, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_VOLATILE,
    FREES_LEN, FrameRenewal, RecordedTex, ScanParams, StampCold, StampHot, UNINDEXED_WORDS,
    VIEW_TAG, record_key,
};
use victory_blood::stamp_v3::{V3MissEntry, V3TileEntry, V3UnownedEntry};
use victory_blood::stamp_v4::{StampV4Cfg, StampV4Out, V4InlineCaches, call_raw_fast as v4_fast};
use victory_blood::stamp_v5::{
    StampV5Cfg, StampV5Out, V5GranuleEntry, V5InlineCaches, V5PromoteEntry, call_raw_fast as v5_fast,
    call_raw_skip as v5_skip, classify_batch, memo_raw_parts, scan_v5_record_raw,
};

const SLOT_MARK: u32 = 0x4d54_5376;
const AREAS: usize = 1 << 14;
const UNOWNED_LEN: usize = 1 << 10;
const GRANULE_LEN: usize = 1 << 12;
const PROMOTE_LEN: usize = 1 << 11;
const MISS_LEN: usize = 1 << 10;
const REQ_BIT: u64 = 1u64 << 63;
const GRANULE_MASK: u64 = 0xffff;

fn seal_of(i: u32, g: u32) -> u32 {
    SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}
fn granule_idx(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 52) as usize
}
fn promote_idx(start_page: u64, end_page: u64) -> usize {
    let h = (start_page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (end_page >> 16).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 53) as usize
}
fn miss_slot_v2(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
}
fn retired_idx(area: u64) -> usize {
    let shifted = area.wrapping_add((area >> 14).wrapping_mul(0x9e5));
    shifted as usize & (AREAS - 1)
}

/// Matched safe-Rust classifier matching `victory_blood_stamp_v5_classify_batch`.
fn rust_classify_batch(
    table: &[[u32; 8]],
    cfg_flags: u32,
    out_view: &mut [u64],
    out_zero: &mut [u64],
    out_cand: &mut [u64],
) -> (usize, bool) {
    let n_slots = table.len();
    let words = n_slots.div_ceil(64);
    for w in 0..words {
        out_view[w] = 0;
        out_zero[w] = 0;
        out_cand[w] = 0;
    }
    let kind0_on = (cfg_flags & CFG_KIND0_ON) != 0;
    let title_fast = (cfg_flags & CFG_TITLE_FAST) != 0;
    let mut scanned_len = n_slots;
    let mut stopped_foreign = false;
    for (i, s) in table.iter().enumerate() {
        let w = i >> 6;
        let bit = 1u64 << (i & 63);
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

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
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
    fn build(n_slots: usize, seed: u64, use_granule_only: bool, with_foreign: bool) -> Self {
        let mut rng = Rng(seed);
        let mut memo = BloodStampMemo::new(10, 14);
        let frees = vec![7u32; FREES_LEN];
        let epochs = vec![11u32; EPOCH_LEN];
        let mut dirty = vec![0u64; DIRTY_WORDS];
        let unidx = vec![!0u64; UNINDEXED_WORDS];
        let retired: Box<[AtomicU64; AREAS]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let mut unowned = vec![
            V3UnownedEntry { target: 0, want: 0, tiles_gen: u64::MAX };
            UNOWNED_LEN
        ];
        let mut granules = vec![
            V5GranuleEntry { page: 0, tiles_gen: u64::MAX };
            GRANULE_LEN
        ];
        let mut promote = vec![
            V5PromoteEntry { start_page: 0, end_page: 0, frame: u64::MAX, tiles_gen: u64::MAX };
            PROMOTE_LEN
        ];
        let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN];
        let mut tile_cache = [V3TileEntry::default(); 8];
        tile_cache[3] = V3TileEntry {
            tiles_gen: 10,
            lo: 0x3000_0000,
            end: 0x3200_0000,
            base_dev: 0x9000_0000,
        };
        // Mark one dirty bit to exercise dirty filtering.
        dirty[0] |= 1u64 << 3;

        let mut table = vec![[0u32; 8]; n_slots];
        for (i, slot) in table.iter_mut().enumerate() {
            if with_foreign && i + 1 == n_slots && n_slots > 4 {
                slot[0] = 0xdead_beef;
                continue;
            }
            let r = rng.below(100);
            if r < 8 {
                continue; // zero slot
            }
            let w1 = 0x100 + i as u32;
            let kind = match r {
                8..28 => 0u32,
                28..64 => 1u32,
                _ => 2u32,
            };
            let w2 = (kind << 30) | (0x200 + i as u32);
            let is_tile = (72..82).contains(&r);
            let is_retire = (28..52).contains(&r);
            let is_tex = (52..72).contains(&r);
            let is_k1 = is_tex && (i & 1) == 1;
            let (target, dev) = if is_tile {
                (0x3000_0000 + (i as u64) * 0x1000, 0x9000_0000 + (i as u64) * 0x1000)
            } else {
                (0x4000_0000 + (i as u64) * 0x1000, 0x8000_0000 + (i as u64) * 0x1000)
            };
            let (size, word6) = (256u32, 16u32);
            *slot = [VIEW_TAG, w1, w2, size, dev as u32, (dev >> 32) as u32, word6, seal_of(w1, w2)];
            let k0_flag = if kind == 0 { FLAG_KIND0 } else { 0 };
            if is_tile {
                memo.put(
                    &StampHot {
                        key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6,
                        frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | FLAG_HAS_TILE | k0_flag,
                    },
                    &StampCold { tile_gen: 8, tile_mirrors: 3, full: size, ..Default::default() },
                );
            } else if is_retire {
                let want = u64::from(size);
                let pg = target & !GRANULE_MASK;
                let end_pg = (target + want + GRANULE_MASK) & !GRANULE_MASK;
                if use_granule_only {
                    granules[granule_idx(pg)] = V5GranuleEntry { page: pg, tiles_gen: 10 };
                    promote[promote_idx(pg, end_pg)] = V5PromoteEntry { start_page: pg, end_page: end_pg, frame: 101, tiles_gen: 10 };
                } else {
                    unowned[unowned_idx(target, want)] = V3UnownedEntry { target, want, tiles_gen: 10 };
                    miss_v2[miss_slot_v2(pg)] = V3MissEntry { page: pg, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
                }
                retired[retired_idx(target >> 20)].store(40, Ordering::Relaxed);
                memo.put(
                    &StampHot {
                        key: record_key(w1, w2), target, dev, gens: 41, frame: 101, size, word6,
                        frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | k0_flag,
                    },
                    &StampCold { full: size, ..Default::default() },
                );
            } else if is_tex {
                let flags = FLAG_HAS_TARGET | FLAG_HAS_KEYS | k0_flag | if is_k1 { FLAG_HAS_KEY1 | FLAG_VOLATILE } else { 0 };
                memo.put(
                    &StampHot {
                        key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6,
                        frees: 7, epoch0: 11, epoch1: 11, flags,
                    },
                    &StampCold { key0: 0x5555 + i as u64, key1: if is_k1 { 0x9999 + i as u64 } else { 0 }, full: size, ..Default::default() },
                );
            } else {
                memo.put(
                    &StampHot {
                        key: record_key(w1, w2), target, dev, gens: 42, frame: 101, size, word6,
                        frees: 7, epoch0: 11, epoch1: 0, flags: FLAG_HAS_TARGET | k0_flag,
                    },
                    &StampCold { full: size, ..Default::default() },
                );
            }
        }
        Self {
            memo, frees, epochs, dirty, unidx, retired, unowned, granules, promote, miss_v2,
            tile_cache, table,
        }
    }
}

#[test]
fn stamp_v5_parity_exhaustive_and_randomized() {
    let heap_start = 0xf470_0000u64;
    let all_trans = [u64::MAX; 8];
    let mixed_trans = [0x5555_5555_5555_5555u64; 8];
    let no_trans = [0u64; 8];
    let skip_bits = [0x0000_0000_0f0f_0000u64, 0x0000_0000_0000_0003u64, 0, 0];

    for seed in [0x1234_5678u64, 0x9e37_79b9, 0xdead_cafe] {
        for n in [1usize, 4, 8, 12, 16, 32, 64, 80, 128, 256] {
            for use_granule_only in [false, true] {
                let fx = Fixture::build(n, seed ^ n as u64, use_granule_only, n >= 12);
                let heap_end = heap_start + (n as u64 + 32) * 32;
                let v4_caches = V4InlineCaches {
                    retired_ptr: fx.retired.as_ptr() as *const u64,
                    unowned_ptr: fx.unowned.as_ptr(),
                    unowned_tiles_gen: 10,
                    miss_v2_ptr: fx.miss_v2.as_ptr(),
                    front_epoch: 77,
                    tile_cache_ptr: fx.tile_cache.as_ptr(),
                    host_reval_on: true,
                    promote_off: false,
                    promote_check: true,
                };
                let v5_caches = V5InlineCaches {
                    v4: v4_caches,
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
                    let mut cfg = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
                        | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST;
                    if trans_on {
                        cfg |= CFG_TRANS_ON;
                    }
                    let params = ScanParams {
                        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0,
                        table_addr: heap_start, heap_start: hs, heap_end: he, heap_stride: 32,
                        cfg_flags: cfg, pad: 0, tile_gen: 10, tile_mirrors: 3,
                    };
                    let check_tile = |target: u64, size: u64, dev: u64| {
                        fx.tile_cache.iter().any(|te| {
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end
                                && te.base_dev + (target - te.lo) == dev
                        })
                    };
                    let check_retire = |e: &StampHot, _: &StampCold| {
                        let want = u64::from(e.size).max(1);
                        let ue = fx.unowned[unowned_idx(e.target, want)];
                        if ue.tiles_gen == 10 && ue.target == e.target && ue.want == want {
                            return true;
                        }
                        let pg = e.target & !GRANULE_MASK;
                        let ge = fx.granules[granule_idx(pg)];
                        ge.tiles_gen == 10 && ge.page == pg
                    };

                    let mut slow_ref = [0u32; 256];
                    let mut tex_ref = [RecordedTex::default(); 512];
                    let mut renew_ref = [0u32; 512];
                    let st_ref = unsafe {
                        fx.memo.scan_batch_record_fast_skip_v2_raw(
                            fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(),
                            fx.unidx.as_ptr(), tb.as_ptr(), tb.len(), fx.table.as_ptr().cast(), n,
                            &params, slow_ref.as_mut_ptr(), 256, tex_ref.as_mut_ptr(), 512,
                            renew_ref.as_mut_ptr(), 512, skip, true, check_tile,
                            true, |_, _, _| FrameRenewal::None, check_retire,
                        )
                    }.expect("ref");

                    let mut slow_v5 = [0u32; 256];
                    let mut tex_v5 = [RecordedTex::default(); 512];
                    let mut renew_v5 = [0u32; 512];
                    let (st_v5, note_cnt, note_bytes) = unsafe {
                        scan_v5_record_raw(
                            &fx.memo, fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(),
                            fx.unidx.as_ptr(), tb.as_ptr(), tb.len(), fx.table.as_ptr().cast(), n,
                            &params, slow_v5.as_mut_ptr(), 256, tex_v5.as_mut_ptr(), 512,
                            renew_v5.as_mut_ptr(), 512, skip, &v5_caches, true, check_tile,
                            true, |_, _, _| FrameRenewal::None, true, check_retire,
                        )
                    }.expect("v5");

                    assert_eq!(st_v5, st_ref, "stats mismatch {case} n={n} gran={use_granule_only} seed={seed:#x}");
                    assert_eq!(&slow_v5[..st_v5.slow_count], &slow_ref[..st_ref.slow_count], "slow {case} n={n}");
                    assert_eq!(&tex_v5[..st_v5.tex_count], &tex_ref[..st_ref.tex_count], "tex {case} n={n}");
                    assert_eq!(&renew_v5[..st_v5.renew_count], &renew_ref[..st_ref.renew_count], "renew {case} n={n}");
                    assert_eq!(note_cnt, st_v5.retire_scoped);
                    assert_eq!(note_bytes, st_v5.retire_scoped * 256);

                    // Verify classify_batch matches safe Rust bit-for-bit.
                    let (mut rv, mut rz, mut rc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                    let (mut bv, mut bz, mut bc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                    let r_cl = rust_classify_batch(&fx.table, cfg, &mut rv, &mut rz, &mut rc);
                    let b_cl = unsafe {
                        classify_batch(fx.table.as_ptr().cast(), n, cfg, &mut bv, &mut bz, &mut bc)
                    }.expect("classify");
                    assert_eq!(b_cl, r_cl, "classify len/foreign n={n}");
                    let w = n.div_ceil(64);
                    assert_eq!(&bv[..w], &rv[..w], "classify view n={n}");
                    assert_eq!(&bz[..w], &rz[..w], "classify zero n={n}");
                    assert_eq!(&bc[..w], &rc[..w], "classify cand n={n}");
                }
            }
        }
    }
}

#[test]
fn stamp_v5_supports_512_slots_and_inline_granule_cache() {
    let n = 512usize;
    let fx = Fixture::build(n, 0xbeef_1234, true, false);
    let (ctrl, hot, cold, mask) = memo_raw_parts(&fx.memo);
    let mut slow = [0u32; 512];
    let mut tex = [RecordedTex::default(); 1024];
    let mut renew = [0u32; 1024];
    let mut cb = [0u64; 512];
    let cfg = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
        | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST
        | victory_blood::stamp_v5::V5_CFG_REVAL_TILE
        | victory_blood::stamp_v5::V5_CFG_RETIRE_SCOPED
        | victory_blood::stamp_v5::V5_CFG_HOST_REVAL_ON
        | victory_blood::stamp_v5::V5_CFG_PROMOTE_CHECK;
    let cfg_s = StampV5Cfg {
        frees_ptr: fx.frees.as_ptr() as u64,
        key_epochs_ptr: fx.epochs.as_ptr() as u64,
        dirty_bits_ptr: fx.dirty.as_ptr() as u64,
        unindexed_bits_ptr: fx.unidx.as_ptr() as u64,
        table_words_ptr: fx.table.as_ptr() as u64,
        out_slow_ptr: slow.as_mut_ptr() as u64,
        out_tex_ptr: tex.as_mut_ptr() as u64,
        out_cb_ptr: cb.as_mut_ptr() as u64,
        out_renew_ptr: renew.as_mut_ptr() as u64,
        retired_ptr: fx.retired.as_ptr() as u64,
        unowned_ptr: fx.unowned.as_ptr() as u64,
        miss_v2_ptr: fx.miss_v2.as_ptr() as u64,
        tile_cache_ptr: fx.tile_cache.as_ptr() as u64,
        mask,
        n_slots: n as u64,
        out_slow_cap: 512,
        out_tex_cap: 1024,
        out_cb_cap: 512,
        out_renew_cap: 1024,
        cur_gens: 42,
        cur_frame: 101,
        tile_gen: 10,
        tile_mirrors: 3,
        unowned_tiles_gen: 10,
        front_epoch: 77,
        cfg_flags: cfg,
        unowned_granule_ptr: fx.granules.as_ptr() as u64,
        promote_seen_ptr: fx.promote.as_ptr() as u64,
        ..Default::default()
    };
    let mut out = StampV5Out::default();
    assert!(unsafe { v5_fast(ctrl, hot, cold, &cfg_s, &mut out) });
    assert_eq!(out.out_scanned_len, 512);
    assert_eq!(out.out_cb_count, 0, "all granule+promote hits must stay inline with 0 callbacks!");
    assert!(out.out_retire_inline > 0, "expected inline granule retires");
    assert!(out.out_hits + out.out_zeros + out.out_slow_count == 512);

    // Also test classify_batch at 512 slots.
    let (mut rv, mut rz, mut rc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
    let (mut bv, mut bz, mut bc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
    assert_eq!(
        unsafe { classify_batch(fx.table.as_ptr().cast(), 512, cfg, &mut bv, &mut bz, &mut bc) },
        Some(rust_classify_batch(&fx.table, cfg, &mut rv, &mut rz, &mut rc))
    );
    assert_eq!(bv, rv);
    assert_eq!(bz, rz);
    assert_eq!(bc, rc);

    // Test skip path on 64 slots.
    let mut cfg_skip = cfg_s;
    cfg_skip.n_slots = 64;
    cfg_skip.skip0 = 0x5555_5555_5555_5555;
    cfg_skip.skip_base = 0;
    cfg_skip.cfg_flags |= victory_blood::stamp_v5::V5_CFG_HAS_SKIP;
    let mut out_skip = StampV5Out::default();
    assert!(unsafe { v5_skip(ctrl, hot, cold, &cfg_skip, &mut out_skip) });
    assert_eq!(out_skip.out_cb_count, 0);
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

fn median_of(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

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
#[ignore = "3-way pinned-core benchmark: Rust vs Blood v4 vs Blood v5 (8..512 slots)"]
fn bench_stamp_v5_3way() {
    const ROUNDS: usize = 7;
    for use_granule_only in [false, true] {
        let label = if use_granule_only {
            "granule_only=true (V4 kicks to cb_buf; V5 stays inline!)"
        } else {
            "granule_only=false (all inline in both V4 and V5)"
        };
        println!("\n=== 3-Way scan_fast Benchmark [{label}] (median thread-CPU ns/table, core 0) ===");
        println!("{:<8} {:>12} {:>12} {:>12} {:>10} {:>10}", "slots", "Rust(ns)", "V4(ns)", "V5(ns)", "V5/Rust", "V5/V4");
        for n in [8usize, 16, 32, 64, 128, 256, 512] {
            let fx = Fixture::build(n, 0xfeed_face ^ n as u64, use_granule_only, false);
            let (ctrl, hot, cold, mask) = memo_raw_parts(&fx.memo);
            let (mut slow, mut tex, mut renew, mut cb) = ([0u32; 512], [RecordedTex::default(); 1024], [0u32; 1024], [0u64; 512]);
            let cfg_flags = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
                | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST;
            let params = ScanParams {
                cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0, table_addr: 0,
                heap_start: 0, heap_end: 0, heap_stride: 32, cfg_flags, pad: 0, tile_gen: 10, tile_mirrors: 3,
            };
            let cfg_b = cfg_flags | victory_blood::stamp_v5::V5_CFG_REVAL_TILE | victory_blood::stamp_v5::V5_CFG_RETIRE_SCOPED
                | victory_blood::stamp_v5::V5_CFG_HOST_REVAL_ON | victory_blood::stamp_v5::V5_CFG_PROMOTE_CHECK;
            let mut cb4 = std::mem::MaybeUninit::<[u64; 256]>::uninit();
            let mut cb5 = std::mem::MaybeUninit::<[u64; 256]>::uninit();
            let cfg4c = StampV4Cfg {
                frees_ptr: fx.frees.as_ptr() as u64, key_epochs_ptr: fx.epochs.as_ptr() as u64,
                dirty_bits_ptr: fx.dirty.as_ptr() as u64, unindexed_bits_ptr: fx.unidx.as_ptr() as u64,
                table_words_ptr: fx.table.as_ptr() as u64, out_slow_ptr: slow.as_mut_ptr() as u64,
                out_tex_ptr: tex.as_mut_ptr() as u64, out_cb_ptr: cb4.as_mut_ptr() as u64,
                out_renew_ptr: renew.as_mut_ptr() as u64, retired_ptr: fx.retired.as_ptr() as u64,
                unowned_ptr: fx.unowned.as_ptr() as u64, miss_v2_ptr: fx.miss_v2.as_ptr() as u64,
                tile_cache_ptr: fx.tile_cache.as_ptr() as u64, mask, n_slots: n as u64,
                out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: 256, out_renew_cap: 1024,
                cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
                front_epoch: 77, cfg_flags: cfg_b, ..Default::default()
            };
            let cfg5c = StampV5Cfg {
                frees_ptr: cfg4c.frees_ptr, key_epochs_ptr: cfg4c.key_epochs_ptr, dirty_bits_ptr: cfg4c.dirty_bits_ptr,
                unindexed_bits_ptr: cfg4c.unindexed_bits_ptr, table_words_ptr: cfg4c.table_words_ptr,
                out_slow_ptr: cfg4c.out_slow_ptr, out_tex_ptr: cfg4c.out_tex_ptr,
                out_cb_ptr: if n <= 256 { cb5.as_mut_ptr() as u64 } else { cb.as_mut_ptr() as u64 },
                out_renew_ptr: cfg4c.out_renew_ptr, retired_ptr: cfg4c.retired_ptr, unowned_ptr: cfg4c.unowned_ptr,
                miss_v2_ptr: cfg4c.miss_v2_ptr, tile_cache_ptr: cfg4c.tile_cache_ptr, mask, n_slots: n as u64,
                out_slow_cap: 512, out_tex_cap: 1024, out_cb_cap: if n <= 256 { 256 } else { 512 }, out_renew_cap: 1024,
                cur_gens: 42, cur_frame: 101, tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10,
                front_epoch: 77, cfg_flags: cfg_b, unowned_granule_ptr: fx.granules.as_ptr() as u64,
                promote_seen_ptr: fx.promote.as_ptr() as u64, ..Default::default()
            };
            let iters = (400_000 / n).clamp(4_000, 60_000);
            let check_tile = |t: u64, s: u64, d: u64| {
                fx.tile_cache.iter().any(|te| te.tiles_gen == 10 && te.lo <= t && t + s <= te.end && te.base_dev + (t - te.lo) == d)
            };
            let check_retire = |e: &StampHot, _: &StampCold| {
                if e.dev == 0 || e.dev == e.target { return false; }
                let want = u64::from(e.size).max(1);
                let (first, last) = (e.target >> 20, e.target.saturating_add(want - 1) >> 20);
                for a in first..=last { if fx.retired[retired_idx(a)].load(Ordering::Acquire) > e.gens { return false; } }
                let pg = e.target & !GRANULE_MASK;
                let ue = fx.unowned[unowned_idx(e.target, want)];
                let ge = fx.granules[granule_idx(pg)];
                if !((ue.tiles_gen == 10 && ue.target == e.target && ue.want == want) || (ge.tiles_gen == 10 && ge.page == pg)) {
                    return false;
                }
                if (e.flags & FLAG_HAS_KEYS) == 0 {
                    let end_pg = (e.target + want + GRANULE_MASK) & !GRANULE_MASK;
                    let mp = fx.miss_v2[miss_slot_v2(pg)];
                    if !(mp.page == pg && mp.tiles_gen == 77 && mp.frame_tagged == (101 | REQ_BIT) && mp.skip_epoch == 0) {
                        let pe = fx.promote[promote_idx(pg, end_pg)];
                        return pe.tiles_gen == 10 && pe.frame == 101 && pe.start_page == pg && pe.end_page == end_pg;
                    }
                }
                true
            };
            let (mut rust_s, mut v4_s, mut v5_s) = (Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS));
            let (mut o4, mut o5) = (StampV4Out::default(), StampV5Out::default());
            for round in 0..=ROUNDS {
                let t0 = thread_cpu_ns();
                for _ in 0..iters {
                    std::hint::black_box(unsafe {
                        fx.memo.scan_batch_record_fast_skip_v2_raw(
                            fx.frees.as_ptr(), fx.epochs.as_ptr(), fx.dirty.as_ptr(), fx.unidx.as_ptr(),
                            std::ptr::null(), 0, fx.table.as_ptr().cast(), n, &params, slow.as_mut_ptr(), 512,
                            tex.as_mut_ptr(), 1024, renew.as_mut_ptr(), 1024, None, true, check_tile,
                            true, |_, _, _| FrameRenewal::None, check_retire,
                        )
                    });
                }
                let dt_r = (thread_cpu_ns().saturating_sub(t0)) as f64 / iters as f64;
                let mut dt_4 = 0.0;
                if n <= 256 {
                    let t1 = thread_cpu_ns();
                    for _ in 0..iters {
                        if unsafe { v4_fast(ctrl, hot, cold, &cfg4c, &mut o4) } && o4.out_cb_count != 0 {
                            std::hint::black_box(unsafe {
                                victory_blood::stamp_v3::finish_callbacks(
                                    &fx.memo, &params, o4, &cb4, slow.as_mut_ptr(), tex.as_mut_ptr(),
                                    renew.as_mut_ptr(), 1024, true, check_tile, true, |_, _, _| FrameRenewal::None, true, check_retire,
                                )
                            });
                        }
                        std::hint::black_box(o4.out_hits);
                    }
                    dt_4 = (thread_cpu_ns().saturating_sub(t1)) as f64 / iters as f64;
                }
                let t2 = thread_cpu_ns();
                for _ in 0..iters {
                    if unsafe { v5_fast(ctrl, hot, cold, &cfg5c, &mut o5) } && n <= 256 && o5.out_cb_count != 0 {
                        std::hint::black_box(unsafe {
                            victory_blood::stamp_v5::finish_callbacks(
                                &fx.memo, &params, o5, &cb5, slow.as_mut_ptr(), tex.as_mut_ptr(),
                                renew.as_mut_ptr(), 1024, true, check_tile, true, |_, _, _| FrameRenewal::None, true, check_retire,
                            )
                        });
                    }
                    std::hint::black_box(o5.out_hits);
                }
                let dt_5 = (thread_cpu_ns().saturating_sub(t2)) as f64 / iters as f64;
                if round > 0 { rust_s.push(dt_r); v4_s.push(dt_4); v5_s.push(dt_5); }
            }
            let (rust_ns, v4_ns, v5_ns) = (median_of(&mut rust_s), median_of(&mut v4_s), median_of(&mut v5_s));
            if n <= 256 {
                println!("{:<8} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x {:>9.2}x", n, rust_ns, v4_ns, v5_ns, rust_ns / v5_ns, v4_ns / v5_ns);
            } else {
                println!("{:<8} {:>12.1} {:>12} {:>12.1} {:>9.2}x {:>10}", n, rust_ns, "n/a(>256)", v5_ns, rust_ns / v5_ns, "n/a");
            }
        }
    }

    println!("\n=== classify_batch Benchmark (median thread-CPU ns/table, core 0) ===");
    println!("{:<8} {:>12} {:>12} {:>10}", "slots", "Rust(ns)", "BloodV5(ns)", "Speedup");
    for n in [8usize, 16, 32, 64, 128, 256, 512] {
        let fx = Fixture::build(n, 0xc0de_cafe ^ n as u64, false, false);
        let cfg = CFG_KIND0_ON | CFG_TITLE_FAST;
        let (mut rv, mut rz, mut rc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let (mut bv, mut bz, mut bc) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let iters = (500_000 / n).clamp(5_000, 100_000);
        let r_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(rust_classify_batch(&fx.table, cfg, &mut rv, &mut rz, &mut rc)); });
        let b_ns = bench_median_ns(ROUNDS, iters, || { std::hint::black_box(unsafe { classify_batch(fx.table.as_ptr().cast(), n, cfg, &mut bv, &mut bz, &mut bc) }); });
        println!("{:<8} {:>12.1} {:>12.1} {:>9.2}x", n, r_ns, b_ns, r_ns / b_ns);
    }
}
