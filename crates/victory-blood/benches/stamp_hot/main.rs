//! Interleaved benchmark: live Rust (`scan_batch_record_fast_skip_v2_raw`) vs
//! matched-algorithm SIMD safe Rust (`out_cb` pending queue) vs zero-trap safe
//! AVX2 Blood (`victory_blood_stamp_hot_scan_fast` / `_skip`).
//!
//! Run:
//!   CARGO_BUILD_JOBS=2 cargo bench -p victory-blood --bench stamp_hot

#![feature(portable_simd)]

mod matched;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use matched::{MatchedMap, epoch_bucket, matched_safe_rust, real_renew_frame, real_reval_gens, real_reval_tile, seal_of};
use victory_blood::stamp_hot::scan_hot_record_raw;
use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FREES_LEN,
    FrameRenewal, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, UNINDEXED_WORDS,
    VIEW_TAG, record_key,
};

struct CountingAlloc;
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Fixture {
    memo: BloodStampMemo,
    matched: MatchedMap,
    frees: Vec<u32>,
    epochs: Vec<u32>,
    dirty: Vec<u64>,
    unidx: Vec<u64>,
    tables: Vec<[u32; 8]>,
    n_tables: usize,
    slots_per_table: usize,
}

impl Fixture {
    fn new(n_records: usize, n_tables: usize, slots_per_table: usize, live_cb_mix: bool) -> Self {
        let log2 = (n_records.next_power_of_two().trailing_zeros() + 1).clamp(8, 15);
        let mut memo = BloodStampMemo::new(log2, log2);
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![1u32; EPOCH_LEN];
        let dirty = vec![0u64; DIRTY_WORDS];
        let unidx = vec![!0u64; UNINDEXED_WORDS];
        let mut recs = Vec::with_capacity(n_records);

        for i in 0..n_records as u32 {
            let kind = if i % 2 == 0 { 0u32 } else { 2u32 };
            let w1 = 0x10000 + i * 11;
            let w2 = (kind << 30) | (0x4000 + i * 5);
            let k = record_key(w1, w2);
            let target = 0x6f00_0000_0000u64 + (i as u64) * 0x10000;
            let dev = 0xe100_0000_0000u64 + (i as u64) * 0x10000;
            let has_tile = live_cb_mix && i % 16 == 0;
            let has_keys = i % 3 == 0;
            let mut flags = FLAG_HAS_TARGET;
            if has_tile { flags |= FLAG_HAS_TILE; }
            if has_keys { flags |= FLAG_HAS_KEYS; }
            if has_keys && i % 9 == 0 { flags |= FLAG_HAS_KEY1; }
            if kind == 0 { flags |= FLAG_KIND0; }
            let k0 = if has_keys { 0x3333_0000 + (i as u64) * 19 } else { 0 };
            let k1 = if has_keys && i % 9 == 0 { 0x4444_0000 + (i as u64) * 23 } else { 0 };
            let ep = 7 + (i % 4);
            if has_keys { epochs[epoch_bucket(k0)] = ep; }
            if k1 != 0 { epochs[epoch_bucket(k1)] = ep; }
            let fr = 1 + (i % 5);
            if kind == 0 { frees[(w1 & 0x3_ffff) as usize] = fr; }
            let gens = if live_cb_mix && i % 7 == 0 { 41 } else { 42 };
            let frame = if live_cb_mix && has_keys && i % 10 == 0 { 100 } else { 101 };
            let tg = if has_tile { 8 } else { 10 };
            let hot = StampHot {
                key: k, dev, target, gens, frame,
                size: 256, word6: 0x50 + i, frees: fr, flags, epoch0: ep, epoch1: ep,
            };
            let cold = StampCold {
                key0: k0, key1: k1, owner_note: 0, tile_gen: tg, tile_mirrors: 3, full: 256, tex: 0,
            };
            memo.put(&hot, &cold);
            recs.push([VIEW_TAG, w1, w2, 256, dev as u32, (dev >> 32) as u32, 0x50 + i, seal_of(w1, w2)]);
        }

        let mut tables = Vec::with_capacity(n_tables * slots_per_table);
        for t in 0..n_tables {
            for s in 0..slots_per_table {
                tables.push(recs[(t * 7 + s * 3) % n_records]);
            }
        }
        let matched = MatchedMap::build(&tables, memo.capacity());
        Self { memo, matched, frees, epochs, dirty, unidx, tables, n_tables, slots_per_table }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn call_live<F, G, H>(
    memo: &BloodStampMemo,
    frees: &[u32],
    epochs: &[u32],
    dirty: &[u64],
    unidx: &[u64],
    words: *const u32,
    n_slots: usize,
    params: &ScanParams,
    slow: &mut [u32; 256],
    tex: &mut [RecordedTex; 512],
    renew: &mut [u32; 512],
    skip_done: Option<(&[u64; 4], usize)>,
    reval_tile: F,
    renew_frame: G,
    reval_gens: H,
) -> ScanStats
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    unsafe {
        memo.scan_batch_record_fast_skip_v2_raw(
            frees.as_ptr(),
            epochs.as_ptr(),
            dirty.as_ptr(),
            unidx.as_ptr(),
            std::ptr::null(),
            0,
            words,
            n_slots,
            params,
            slow.as_mut_ptr(),
            256,
            tex.as_mut_ptr(),
            512,
            renew.as_mut_ptr(),
            512,
            skip_done,
            true,
            reval_tile,
            true,
            renew_frame,
            reval_gens,
        )
    }
    .unwrap()
}

fn run_case(label: &str, f: &Fixture, skip_done: Option<(&[u64; 4], usize)>, rounds: usize, iters: usize) {
    let params = ScanParams {
        cur_gens: 42,
        cur_frame: 101,
        win_base: 0,
        win_size: 0,
        table_addr: 0,
        heap_start: 0,
        heap_end: 0,
        heap_stride: 32,
        cfg_flags: CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST,
        pad: 0,
        tile_gen: 10,
        tile_mirrors: 3,
    };
    let mut slow = [0u32; 256];
    let mut tex = [RecordedTex::default(); 512];
    let mut renew = [0u32; 512];
    let total_slots = (f.n_tables * f.slots_per_table * iters) as f64;
    let mut ns = [Vec::with_capacity(rounds), Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
    let mut allocs = [(0u64, 0u64); 3];

    for r in 0..rounds {
        for off in 0..3 {
            let arm = (r + off) % 3;
            ALLOC_CALLS.store(0, Ordering::Relaxed);
            ALLOC_BYTES.store(0, Ordering::Relaxed);
            let t0 = Instant::now();
            let mut sum = 0u64;
            match arm {
                0 => {
                    for _ in 0..iters {
                        for t in 0..f.n_tables {
                            let start = t * f.slots_per_table;
                            let st = call_live(
                                &f.memo, &f.frees, &f.epochs, &f.dirty, &f.unidx,
                                f.tables[start..].as_ptr().cast::<u32>(), f.slots_per_table,
                                &params, &mut slow, &mut tex, &mut renew, skip_done,
                                real_reval_tile, real_renew_frame, real_reval_gens,
                            );
                            sum += st.hits + st.slow_count as u64;
                        }
                    }
                }
                1 => {
                    for _ in 0..iters {
                        for t in 0..f.n_tables {
                            let start = t * f.slots_per_table;
                            let end = start + f.slots_per_table;
                            let words = unsafe {
                                std::slice::from_raw_parts(f.tables[start..end].as_ptr().cast::<u32>(), f.slots_per_table * 8)
                            };
                            let st = matched_safe_rust(
                                &f.matched, &f.frees, &f.epochs, &f.dirty, &f.unidx, words,
                                &params, skip_done, &mut slow, &mut tex, &mut renew,
                                real_reval_tile, real_renew_frame, real_reval_gens,
                            );
                            sum += st.hits + st.slow_count as u64;
                        }
                    }
                }
                _ => {
                    for _ in 0..iters {
                        for t in 0..f.n_tables {
                            let start = t * f.slots_per_table;
                            let st = unsafe {
                                scan_hot_record_raw(
                                    &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                                    std::ptr::null(), 0, f.tables[start..].as_ptr().cast::<u32>(), f.slots_per_table,
                                    &params, slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                                    skip_done, true, real_reval_tile, true, real_renew_frame, true, real_reval_gens,
                                )
                            }
                            .unwrap();
                            sum += st.hits + st.slow_count as u64;
                        }
                    }
                }
            }
            black_box(sum);
            ns[arm].push(t0.elapsed().as_nanos() as f64 / total_slots);
            allocs[arm] = (ALLOC_CALLS.load(Ordering::Relaxed), ALLOC_BYTES.load(Ordering::Relaxed));
        }
    }

    for v in &mut ns {
        v.sort_unstable_by(f64::total_cmp);
    }
    let med = |v: &[f64]| v[v.len() / 2];
    let (l, m, b) = (med(&ns[0]), med(&ns[1]), med(&ns[2]));
    println!(
        "{label:24} | live={l:6.2} ({}/{}) | matched={m:6.2} ({}/{}) | blood={b:6.2} ({}/{}) | live/blood={:.2}x | matched/blood={:.2}x",
        allocs[0].0, allocs[0].1, allocs[1].0, allocs[1].1, allocs[2].0, allocs[2].1, l / b, m / b
    );
}

fn main() {
    let f_pure = Fixture::new(1024, 256, 16, false);
    let f_live_small = Fixture::new(512, 128, 16, true);
    let f_live_mid = Fixture::new(4096, 1024, 12, true);
    let f_live_large = Fixture::new(16384, 2048, 16, true);
    let skip_half = [0x00ff_00ff_00ff_00ffu64, 0, 0, 0];

    run_case("pure_hits_1024r_16s", &f_pure, None, 15, 20);
    run_case("live_mix_512r_16s", &f_live_small, None, 15, 20);
    run_case("live_mix_4096r_12s", &f_live_mid, None, 15, 8);
    run_case("live_mix_16384r_16s", &f_live_large, None, 15, 4);
    run_case("skip_low_4096r_12s", &f_live_mid, Some((&skip_half, 0)), 15, 8);
}
