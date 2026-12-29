//! Interleaved pinned-core benchmark for `stamp_v3`:
//! 1. `stamp_scan` (`r200-w2-main` mix: ~14% `retire_scoped`, ~6% `tile_revalidated`, ~3% frame, ~77% pure hits):
//!    - live Rust (`scan_batch_record_fast_skip_v2_raw`)
//!    - Blood v2 (`stamp_hot::scan_hot_record_raw`)
//!    - Blood v3 (`stamp_v3::scan_v3_record_raw` with inline `retire_scoped` + inline `TileEntry` cache)
//!    - matched safe Rust (exact same inline `retire_scoped` + inline `TileEntry` cache algorithm)
//! 2. `low_walk_rec` (`r200-w2-main` live `recording == true` single-span <=64-slot tables):
//!    - Blood v2 (`low_stamp::walk`)
//!    - Blood v3 (`stamp_v3::low_walk_rec`)
//!    - matched safe Rust (`low_walk_rec_rust`)
//!
//! Run:
//!   CARGO_BUILD_JOBS=2 cargo bench -p victory-blood --bench stamp_v3

#![feature(portable_simd)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::simd::cmp::SimdPartialEq;
use std::simd::u8x16;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_blood::low_stamp::{
    LOW_FL_CONSTANTS, LOW_FL_CX16, LOW_FL_FREE, LOW_FL_PLACED, LOW_FL_RECORDING, LowShape,
    LowStampArgs,
};
use victory_blood::stamp_hot::scan_hot_record_raw;
use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FREES_LEN,
    FrameRenewal, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, UNINDEXED_WORDS,
    VIEW_TAG, record_key,
};
use victory_blood::stamp_v3::{
    V3InlineCaches, V3MissEntry, V3TileEntry, V3UnownedEntry, low_walk_rec, scan_v3_record_raw,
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

const FX_K: u64 = 0xf135_7aea_2e62_a9c5;
const SLOT_MARK: u32 = 0x4d54_5376;
const AREAS: usize = 1 << 14;
const UNOWNED_LEN: usize = 1 << 10;
const MISS_LEN: usize = 1 << 10;
const REQ_BIT: u64 = 1u64 << 63;

#[inline]
fn seal_of(i: u32, g: u32) -> u32 {
    SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}
#[inline]
fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff
}
#[inline]
fn dirty_bucket(key: u64) -> usize {
    let mut x = key >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (x >> 32) as usize & 0x0f_ffff
}
#[inline]
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}
#[inline]
fn miss_slot_v2(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
}
#[inline]
fn retired_entry(retired: &[AtomicU64], area: u64) -> u64 {
    let shifted = area.wrapping_add((area >> 14).wrapping_mul(0x9e5));
    retired[shifted as usize & (AREAS - 1)].load(Ordering::Acquire)
}

#[cfg(unix)]
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
}

#[cfg(not(unix))]
fn cpu_ns() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

fn pin_core0() {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
include!("ref_scan.rs");
fn bench_scan(label: &str, f: &mut ScanFixture, n_records: usize, skip_done: Option<(&[u64; 4], usize)>) {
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
    let caches = V3InlineCaches {
        retired_ptr: f.retired.as_ptr() as *const u64,
        unowned_ptr: f.unowned.as_ptr(),
        unowned_tiles_gen: 10,
        miss_v2_ptr: f.miss_v2.as_ptr(),
        front_epoch: 77,
        tile_cache_ptr: f.tile_cache.as_ptr(),
        host_reval_on: true,
        promote_off: false,
        promote_check: true,
    };
    let mut slow = [0u32; 256];
    let mut tex = [RecordedTex::default(); 512];
    let mut renew = [0u32; 512];

    let mut check_counts = vec![(0u64, 0u64, 0u64); f.n_tables];
    let rounds = 11usize;
    let iters = 80usize;
    let mut ns_live = vec![0.0f64; rounds];
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    let mut ns_m = vec![0.0f64; rounds];
    let mut allocs = [0u64; 4];

    for r in 0..rounds {
        // 1. Live Rust
        let ac0 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t0 = cpu_ns();
        for iter_i in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let st = unsafe {
                    f.memo.scan_batch_record_fast_skip_v2_raw(
                        f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        std::ptr::null(), 0, ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done,
                        true, |target, size, dev| {
                            let te = &f.tile_cache[0];
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                        },
                        true, |_, _, _| FrameRenewal::None,
                        |e, c| {
                            let want = u64::from(e.size).max(1);
                            let first = e.target >> 20;
                            let last = e.target.saturating_add(want - 1) >> 20;
                            let ret = if first == last { retired_entry(&f.retired, first) <= e.gens } else { false };
                            let ue = f.unowned[unowned_idx(e.target, want)];
                            let un = ue.tiles_gen == 10 && ue.target == e.target && ue.want == want;
                            let pr = (e.flags & FLAG_HAS_KEYS) != 0 || {
                                let pg = e.target & !0xffff;
                                let me = f.miss_v2[miss_slot_v2(pg)];
                                me.page == pg && me.tiles_gen == 77 && me.frame_tagged == (101 | REQ_BIT) && me.skip_epoch == 0
                            };
                            let _ = c;
                            ret && un && pr
                        },
                    )
                }.unwrap();
                if r == 0 && iter_i == 0 {
                    check_counts[t] = (st.hits, st.retire_scoped, st.tile_revalidated);
                }
                black_box(st.hits);
            }
        }
        ns_live[r] = (cpu_ns() - t0) as f64 / (iters * f.n_tables) as f64;
        allocs[0] += ALLOC_CALLS.load(Ordering::Relaxed) - ac0;

        // 2. Blood v2 (`stamp_hot`)
        let ac1 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t1 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let st = unsafe {
                    scan_hot_record_raw(
                        &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        std::ptr::null(), 0, ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done,
                        true, |target, size, dev| {
                            let te = &f.tile_cache[0];
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                        },
                        true, |_, _, _| FrameRenewal::None,
                        true,
                        |e, c| {
                            let want = u64::from(e.size).max(1);
                            let first = e.target >> 20;
                            let last = e.target.saturating_add(want - 1) >> 20;
                            let ret = if first == last { retired_entry(&f.retired, first) <= e.gens } else { false };
                            let ue = f.unowned[unowned_idx(e.target, want)];
                            let un = ue.tiles_gen == 10 && ue.target == e.target && ue.want == want;
                            let pr = (e.flags & FLAG_HAS_KEYS) != 0 || {
                                let pg = e.target & !0xffff;
                                let me = f.miss_v2[miss_slot_v2(pg)];
                                me.page == pg && me.tiles_gen == 77 && me.frame_tagged == (101 | REQ_BIT) && me.skip_epoch == 0
                            };
                            let _ = c;
                            ret && un && pr
                        },
                    )
                }.unwrap();
                assert_eq!((st.hits, st.retire_scoped, st.tile_revalidated), check_counts[t], "v2 mismatch t={t}");
                black_box(st.hits);
            }
        }
        ns_v2[r] = (cpu_ns() - t1) as f64 / (iters * f.n_tables) as f64;
        allocs[1] += ALLOC_CALLS.load(Ordering::Relaxed) - ac1;

        // 3. Blood v3 (`stamp_v3`)
        f.reset_renewals(n_records);
        let ac2 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t2 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let (st, _, _) = unsafe {
                    scan_v3_record_raw(
                        &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done, &caches,
                        true, |target, size, dev| {
                            let te = &f.tile_cache[0];
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                        },
                        true, |_, _, _| FrameRenewal::None,
                        true,
                        |_, _| false,
                    )
                }.unwrap();
                black_box(st.hits);
            }
        }
        ns_v3[r] = (cpu_ns() - t2) as f64 / (iters * f.n_tables) as f64;
        allocs[2] += ALLOC_CALLS.load(Ordering::Relaxed) - ac2;

        // Re-seed stale gens/tile_gen for steady-state parity comparison next round
        f.reset_renewals(n_records);

        // 4. Matched safe Rust
        let (ctrl, hot, cold, mask) = {
            // Expose read-only view for matched Rust
            let (cp, cl, hp, hl, col_p, col_l, m) = f.memo.raw_parts_mut();
            unsafe {
                (
                    std::slice::from_raw_parts(cp, cl),
                    std::slice::from_raw_parts(hp, hl),
                    std::slice::from_raw_parts(col_p, col_l),
                    m,
                )
            }
        };
        let ac3 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t3 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..f.n_tables {
                let slice = &f.tables[t * f.slots_per_table..(t + 1) * f.slots_per_table];
                let (st, _, _) = matched_v3_safe_rust(
                    ctrl, hot, cold, mask, &f.frees, &f.epochs, &f.dirty, &f.unidx,
                    &f.retired, &f.unowned, &f.miss_v2, &f.tile_cache, slice, &params, skip_done,
                    &mut slow, &mut tex, &mut renew,
                );
                assert_eq!((st.hits, st.retire_scoped, st.tile_revalidated), check_counts[t], "matched mismatch t={t}");
                black_box(st.hits);
            }
        }
        ns_m[r] = (cpu_ns() - t3) as f64 / (iters * f.n_tables) as f64;
        allocs[3] += ALLOC_CALLS.load(Ordering::Relaxed) - ac3;
    }

    let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (ml, m2, m3, mm) = (med(ns_live), med(ns_v2), med(ns_v3), med(ns_m));
    println!(
        "{label:<26} live={ml:6.1}ns  v2={m2:6.1}ns  v3={m3:6.1}ns  matched={mm:6.1}ns  | v3/live={:.2}x  v3/v2={:.2}x  v3/matched={:.2}x  allocs={allocs:?}",
        ml / m3, m2 / m3, mm / m3
    );

    let (ctrl, hot, cold, mask) = {
        let (cp, cl, hp, hl, col_p, col_l, m) = f.memo.raw_parts_mut();
        unsafe {
            (
                std::slice::from_raw_parts(cp, cl),
                std::slice::from_raw_parts(hp, hl),
                std::slice::from_raw_parts(col_p, col_l),
                m,
            )
        }
    };
    let mut cfg_r = victory_blood::stamp_v3::StampV3Cfg {
        frees_ptr: f.frees.as_ptr() as u64,
        key_epochs_ptr: f.epochs.as_ptr() as u64,
        dirty_bits_ptr: f.dirty.as_ptr() as u64,
        unindexed_bits_ptr: f.unidx.as_ptr() as u64,
        trans_bits_ptr: 0,
        table_words_ptr: 0,
        out_slow_ptr: slow.as_mut_ptr() as u64,
        out_tex_ptr: tex.as_mut_ptr() as u64,
        out_cb_ptr: 0,
        out_renew_ptr: renew.as_mut_ptr() as u64,
        retired_ptr: f.retired.as_ptr() as u64,
        unowned_ptr: f.unowned.as_ptr() as u64,
        miss_v2_ptr: f.miss_v2.as_ptr() as u64,
        tile_cache_ptr: f.tile_cache.as_ptr() as u64,
        mask,
        n_slots: f.slots_per_table as u64,
        out_slow_cap: 256,
        out_tex_cap: 512,
        out_cb_cap: 0,
        out_renew_cap: 512,
        trans_bits_len: 0,
        cur_gens: 42,
        cur_frame: 101,
        win_base: 0,
        win_size: 0,
        table_addr: 0,
        heap_start: 0,
        heap_end: 0,
        tile_gen: 10,
        tile_mirrors: 3,
        unowned_tiles_gen: 10,
        front_epoch: 77,
        skip0: skip_done.map_or(0, |(b, _)| b[0]),
        skip1: skip_done.map_or(0, |(b, _)| b[1]),
        skip2: skip_done.map_or(0, |(b, _)| b[2]),
        skip3: skip_done.map_or(0, |(b, _)| b[3]),
        skip_base: skip_done.map_or(0, |(_, base)| base as u64),
        cfg_flags: params.cfg_flags | 1024 | 4096 | 16384 | 65536,
        pad0: 0,
    };
    let mut out_r = victory_blood::stamp_v3::StampV3Out::default();
    let mut ns_raw = vec![0.0f64; rounds];
    for raw_slot in &mut ns_raw {
        let t_raw = cpu_ns();
        for _ in 0..iters {
            for t in 0..f.n_tables {
                cfg_r.table_words_ptr = f.tables[t * f.slots_per_table].as_ptr() as u64;
                let ok = if skip_done.is_none() {
                    unsafe { victory_blood::stamp_v3::call_raw_fast(ctrl, hot, cold, &cfg_r, &mut out_r) }
                } else {
                    unsafe { victory_blood::stamp_v3::call_raw_skip(ctrl, hot, cold, &cfg_r, &mut out_r) }
                };
                debug_assert!(ok);
                black_box(out_r.out_hits);
            }
        }
        *raw_slot = (cpu_ns() - t_raw) as f64 / (iters * f.n_tables) as f64;
    }
    let mraw = med(ns_raw);
    println!("  (v3 reused_ctx pure_kernel={mraw:6.1}ns | raw/matched={:.2}x | wrapper_overhead={:+.1}ns)", mm / mraw, m3 - mraw);
    f.reset_renewals(n_records);
    let ptr = f.tables[0].as_ptr();
    let mut reval_cb = 0u64;
    let mut tile_cb = 0u64;
    let (st3, ns_cnt, ns_bytes) = unsafe {
        scan_v3_record_raw(
            &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
            ptr, f.slots_per_table, &params,
            slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
            skip_done, &caches,
            true, |_, _, _| { tile_cb += 1; true },
            true, |_, _, _| FrameRenewal::None,
            true, |_, _| { reval_cb += 1; true },
        )
    }.unwrap();
    if reval_cb != 0 || tile_cb != 0 {
        eprintln!("  (cold renew cb fallback: reval_cb={reval_cb} tile_cb={tile_cb} retire_tot={} ns_cnt={ns_cnt})", st3.retire_scoped);
    }
    assert_eq!(st3.retire_scoped, ns_cnt, "note_stamp count mismatch");
    let _ = ns_bytes;
}

fn bench_scan_always_renew(label: &str, f: &mut ScanFixture, n_records: usize, skip_done: Option<(&[u64; 4], usize)>) {
    // Also measure steady-state when EVERY table call triggers real inline renewals (no caching benefit from in-place commit)
    let params = ScanParams {
        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0, table_addr: 0,
        heap_start: 0, heap_end: 0, heap_stride: 32,
        cfg_flags: CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST,
        pad: 0, tile_gen: 10, tile_mirrors: 3,
    };
    let caches = V3InlineCaches {
        retired_ptr: f.retired.as_ptr() as *const u64,
        unowned_ptr: f.unowned.as_ptr(),
        unowned_tiles_gen: 10,
        miss_v2_ptr: f.miss_v2.as_ptr(),
        front_epoch: 77,
        tile_cache_ptr: f.tile_cache.as_ptr(),
        host_reval_on: true, promote_off: false, promote_check: true,
    };
    let mut slow = [0u32; 256];
    let mut tex = [RecordedTex::default(); 512];
    let mut renew = [0u32; 512];
    let rounds = 7usize;
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    for r in 0..rounds {
        f.reset_renewals(n_records);
        let t0 = cpu_ns();
        for t in 0..f.n_tables {
            let ptr = f.tables[t * f.slots_per_table].as_ptr();
            let st = unsafe {
                scan_hot_record_raw(
                    &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                    std::ptr::null(), 0, ptr, f.slots_per_table, &params,
                    slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                    skip_done,
                    true, |target, size, dev| {
                        let te = &f.tile_cache[0];
                        te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                    },
                    true, |_, _, _| FrameRenewal::None,
                    true,
                    |e, _| {
                        let want = u64::from(e.size).max(1);
                        let first = e.target >> 20;
                        let ue = f.unowned[unowned_idx(e.target, want)];
                        retired_entry(&f.retired, first) <= e.gens && ue.tiles_gen == 10 && ue.target == e.target && ue.want == want
                    },
                )
            }.unwrap();
            black_box(st.retire_scoped);
        }
        ns_v2[r] = (cpu_ns() - t0) as f64 / f.n_tables as f64;

        f.reset_renewals(n_records);
        let t1 = cpu_ns();
        for t in 0..f.n_tables {
            let ptr = f.tables[t * f.slots_per_table].as_ptr();
            let (st, _, _) = unsafe {
                scan_v3_record_raw(
                    &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                    ptr, f.slots_per_table, &params,
                    slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                    skip_done, &caches,
                    true, |target, size, dev| {
                        let te = &f.tile_cache[0];
                        te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                    },
                    true, |_, _, _| FrameRenewal::None,
                    true, |_, _| false,
                )
            }.unwrap();
            black_box(st.retire_scoped);
        }
        ns_v3[r] = (cpu_ns() - t1) as f64 / f.n_tables as f64;
    }
    let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (m2, m3) = (med(ns_v2), med(ns_v3));
    println!("{label:<26} v2_renew={m2:6.1}ns  v3_renew={m3:6.1}ns  | v3/v2={:.2}x", m2 / m3);
}

include!("low_bench.rs");
fn main() {
    pin_core0();
    let mut f = ScanFixture::new(512, 256, 32);
    bench_scan("scan_fast 32s (512 recs)", &mut f, 512, None);
    f.reset_renewals(512);
    let skip_bits = [0x0000_0000_aaaa_aaaa_u64, 0, 0, 0];
    bench_scan("scan_skip 32s (512 recs)", &mut f, 512, Some((&skip_bits, 0)));
    bench_scan_always_renew("always_renew fast 32s", &mut f, 512, None);
    bench_scan_always_renew("always_renew skip 32s", &mut f, 512, Some((&skip_bits, 0)));
    bench_low_walk_rec();
}
