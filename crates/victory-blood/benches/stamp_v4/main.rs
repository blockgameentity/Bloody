//! Interleaved pinned-core benchmark for `stamp_v4` vs live Rust vs Blood v2/v3 vs matched safe Rust.
//! Covers:
//! - `scan_fast 32s` (non-heap)
//! - `scan_skip 32s` (non-heap, 50% pre-stamped)
//! - `scan_skip_heap_all_trans 32s` (live `r200-w3-main` steady-state where v3 fell back!)
//! - `scan_skip_heap_mixed 32s` (mixed transient + non-transient heap slots)
//! - `low_walk_rec` (16 slots, HELD)
//! - `low_walk_rec` (16 slots, fresh write)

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
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, DIRTY_WORDS, EPOCH_LEN,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FREES_LEN,
    FrameRenewal, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, UNINDEXED_WORDS,
    VIEW_TAG, record_key,
};
use victory_blood::stamp_v3::{
    V3InlineCaches, V3MissEntry, V3TileEntry, V3UnownedEntry, low_walk_rec,
    low_walk_rec as low_walk_rec_v3, scan_v3_record_raw,
};
use victory_blood::stamp_v4::{
    StampV4Cfg, StampV4Out, call_raw_fast, call_raw_skip, low_walk_rec as low_walk_rec_v4,
    scan_v4_record_raw,
};

struct CountingAlloc;
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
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
fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

include!("../stamp_v3/ref_scan.rs");
include!("../stamp_v3/low_bench.rs");

fn bench_scan_case(
    label: &str,
    f: &mut ScanFixture,
    skip_done: Option<(&[u64; 4], usize)>,
    heap_range: Option<(u64, u64)>,
    tb: &[u64],
) {
    let mut cfg_flags = CFG_DIRTY_ANY | CFG_DIRTY_FILTER | CFG_KIND0_ON | CFG_RECORDING
        | CFG_TABLE_ALIGNED | CFG_TRACK_UNINDEXED | CFG_TITLE_FAST;
    let (hs, he) = if let Some((lo, hi)) = heap_range {
        cfg_flags |= CFG_TRANS_ON;
        (lo, hi)
    } else {
        (0, 0)
    };
    let params = ScanParams {
        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0,
        table_addr: hs, heap_start: hs, heap_end: he, heap_stride: 32,
        cfg_flags, pad: 0, tile_gen: 10, tile_mirrors: 3,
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
    let rounds = 11usize;
    let iters = 80usize;
    let mut ns_live = vec![0.0f64; rounds];
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    let mut ns_v4 = vec![0.0f64; rounds];
    let mut ns_m = vec![0.0f64; rounds];
    let mut ns_raw = vec![0.0f64; rounds];
    let mut allocs = [0u64; 5];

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
    let mut cfg_r = StampV4Cfg {
        frees_ptr: f.frees.as_ptr() as u64,
        key_epochs_ptr: f.epochs.as_ptr() as u64,
        dirty_bits_ptr: f.dirty.as_ptr() as u64,
        unindexed_bits_ptr: f.unidx.as_ptr() as u64,
        trans_bits_ptr: tb.as_ptr() as u64,
        table_words_ptr: 0,
        out_slow_ptr: slow.as_mut_ptr() as u64,
        out_tex_ptr: tex.as_mut_ptr() as u64,
        out_cb_ptr: 0,
        out_renew_ptr: renew.as_mut_ptr() as u64,
        retired_ptr: f.retired.as_ptr() as u64,
        unowned_ptr: f.unowned.as_ptr() as u64,
        miss_v2_ptr: f.miss_v2.as_ptr() as u64,
        tile_cache_ptr: f.tile_cache.as_ptr() as u64,
        mask, n_slots: f.slots_per_table as u64,
        out_slow_cap: 256, out_tex_cap: 512, out_cb_cap: 0, out_renew_cap: 512,
        trans_bits_len: tb.len() as u64,
        cur_gens: 42, cur_frame: 101, win_base: 0, win_size: 0,
        table_addr: hs, heap_start: hs, heap_end: he,
        tile_gen: 10, tile_mirrors: 3, unowned_tiles_gen: 10, front_epoch: 77,
        skip0: skip_done.map_or(0, |(b, _)| b[0]),
        skip1: skip_done.map_or(0, |(b, _)| b[1]),
        skip2: skip_done.map_or(0, |(b, _)| b[2]),
        skip3: skip_done.map_or(0, |(b, _)| b[3]),
        skip_base: skip_done.map_or(0, |(_, base)| base as u64),
        cfg_flags: cfg_flags | 1024 | 4096 | 16384 | 65536,
        pad0: 0,
    };
    let mut out_r = StampV4Out::default();

    for r in 0..rounds {
        let a0 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t0 = cpu_ns();
        for _ in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let st = unsafe {
                    f.memo.scan_batch_record_fast_skip_v2_raw(
                        f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        tb.as_ptr(), tb.len(), ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done, true, |target, size, dev| {
                            let te = &f.tile_cache[0];
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                        },
                        true, |_, _, _| FrameRenewal::None,
                        |e, _| {
                            let want = u64::from(e.size).max(1);
                            let ue = f.unowned[unowned_idx(e.target, want)];
                            retired_entry(&f.retired, e.target >> 20) <= e.gens && ue.tiles_gen == 10 && ue.target == e.target && ue.want == want
                        },
                    )
                }.unwrap();
                black_box(st.hits);
            }
        }
        ns_live[r] = (cpu_ns() - t0) as f64 / (iters * f.n_tables) as f64;
        allocs[0] += ALLOC_CALLS.load(Ordering::Relaxed) - a0;

        let a1 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t1 = cpu_ns();
        for _ in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let st = unsafe {
                    scan_hot_record_raw(
                        &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        tb.as_ptr(), tb.len(), ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done, true, |target, size, dev| {
                            let te = &f.tile_cache[0];
                            te.tiles_gen == 10 && te.lo <= target && target + size <= te.end && te.base_dev + (target - te.lo) == dev
                        },
                        true, |_, _, _| FrameRenewal::None,
                        true, |e, _| {
                            let want = u64::from(e.size).max(1);
                            let ue = f.unowned[unowned_idx(e.target, want)];
                            retired_entry(&f.retired, e.target >> 20) <= e.gens && ue.tiles_gen == 10 && ue.target == e.target && ue.want == want
                        },
                    )
                }.unwrap();
                black_box(st.hits);
            }
        }
        ns_v2[r] = (cpu_ns() - t1) as f64 / (iters * f.n_tables) as f64;
        allocs[1] += ALLOC_CALLS.load(Ordering::Relaxed) - a1;

        if heap_range.is_none() {
            let a2 = ALLOC_CALLS.load(Ordering::Relaxed);
            let t2 = cpu_ns();
            for _ in 0..iters {
                for t in 0..f.n_tables {
                    let ptr = f.tables[t * f.slots_per_table].as_ptr();
                    let (st, _, _) = unsafe {
                        scan_v3_record_raw(
                            &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                            ptr, f.slots_per_table, &params,
                            slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                            skip_done, &caches, true, |_, _, _| false,
                            true, |_, _, _| FrameRenewal::None, true, |_, _| false,
                        )
                    }.unwrap();
                    black_box(st.hits);
                }
            }
            ns_v3[r] = (cpu_ns() - t2) as f64 / (iters * f.n_tables) as f64;
            allocs[2] += ALLOC_CALLS.load(Ordering::Relaxed) - a2;
        }

        let a3 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t3 = cpu_ns();
        for _ in 0..iters {
            for t in 0..f.n_tables {
                let ptr = f.tables[t * f.slots_per_table].as_ptr();
                let (st, _, _) = unsafe {
                    scan_v4_record_raw(
                        &f.memo, f.frees.as_ptr(), f.epochs.as_ptr(), f.dirty.as_ptr(), f.unidx.as_ptr(),
                        tb.as_ptr(), tb.len(), ptr, f.slots_per_table, &params,
                        slow.as_mut_ptr(), 256, tex.as_mut_ptr(), 512, renew.as_mut_ptr(), 512,
                        skip_done, &caches, true, |_, _, _| false,
                        true, |_, _, _| FrameRenewal::None, true, |_, _| false,
                    )
                }.unwrap();
                black_box(st.hits);
            }
        }
        ns_v4[r] = (cpu_ns() - t3) as f64 / (iters * f.n_tables) as f64;
        allocs[3] += ALLOC_CALLS.load(Ordering::Relaxed) - a3;

        let t_raw = cpu_ns();
        for _ in 0..iters {
            for t in 0..f.n_tables {
                cfg_r.table_words_ptr = f.tables[t * f.slots_per_table].as_ptr() as u64;
                let ok = if skip_done.is_none() {
                    unsafe { call_raw_fast(ctrl, hot, cold, &cfg_r, &mut out_r) }
                } else {
                    unsafe { call_raw_skip(ctrl, hot, cold, &cfg_r, &mut out_r) }
                };
                debug_assert!(ok);
                black_box(out_r.out_hits);
            }
        }
        ns_raw[r] = (cpu_ns() - t_raw) as f64 / (iters * f.n_tables) as f64;

        if heap_range.is_none() {
            let a4 = ALLOC_CALLS.load(Ordering::Relaxed);
            let t4 = cpu_ns();
            for _ in 0..iters {
                for t in 0..f.n_tables {
                    let slice = &f.tables[t * f.slots_per_table..(t + 1) * f.slots_per_table];
                    let (st, _, _) = matched_v3_safe_rust(
                        ctrl, hot, cold, mask, &f.frees, &f.epochs, &f.dirty, &f.unidx,
                        &f.retired, &f.unowned, &f.miss_v2, &f.tile_cache, slice, &params, skip_done,
                        &mut slow, &mut tex, &mut renew,
                    );
                    black_box(st.hits);
                }
            }
            ns_m[r] = (cpu_ns() - t4) as f64 / (iters * f.n_tables) as f64;
            allocs[4] += ALLOC_CALLS.load(Ordering::Relaxed) - a4;
        }
    }

    let (ml, m2, m4, mr) = (med(ns_live), med(ns_v2), med(ns_v4), med(ns_raw));
    if heap_range.is_none() {
        let (m3, mm) = (med(ns_v3), med(ns_m));
        println!(
            "{label:<28} live={ml:6.1} v2={m2:6.1} v3={m3:6.1} v4={m4:6.1} raw={mr:6.1} matched={mm:6.1} | v4/live={:.2}x v4/v2={:.2}x v4/v3={:.2}x v4/matched={:.2}x raw/matched={:.2}x allocs={allocs:?}",
            ml / m4, m2 / m4, m3 / m4, mm / m4, mm / mr
        );
    } else {
        println!(
            "{label:<28} live={ml:6.1} v2={m2:6.1} v4={m4:6.1} raw={mr:6.1} | v4/live={:.2}x v4/v2={:.2}x allocs={allocs:?}",
            ml / m4, m2 / m4
        );
    }
}

fn bench_low_v4(fresh: bool) {
    const TAG: u32 = 0x4549_5676;
    const LO: u64 = 0xf470_0000;
    const HI: u64 = 1u64 << 32;
    const DELTA: u64 = 0x7b40_0000u64.wrapping_sub(LO);
    let n_tables = 512usize;
    let max_slots = 16usize;
    let mut mem = vec![[0u64; 4]; n_tables * max_slots];
    let mut tags = [0u32; 1024];
    let mut is_buf = [0u64; 16];
    let mut shapes = [LowShape::default(); 1024];
    tags[3] = 4;
    is_buf[0] = 1 << 3;
    shapes[3] = LowShape { off: 64, size: 128, word6: 16, flags: 2, pad: 0 };
    let seed = |m: &mut [[u64; 4]], wipe: bool| {
        for t in 0..n_tables {
            for s in 0..max_slots {
                let slot_p = m[t * max_slots + s].as_mut_ptr() as *mut u32;
                let (w1, w2) = if s % 4 == 0 {
                    let p = (3u64 << 40) | (LO + ((t * 16 + s) as u64) * 0x1000);
                    (p as u32, (2u32 << 30) | (p >> 32) as u32)
                } else {
                    let p = (256u64 << 47) | (LO + ((t * 16 + s) as u64) * 0x1000);
                    (p as u32, (1u32 << 30) | (p >> 32) as u32)
                };
                let dev = if s % 4 == 0 { LO + ((t * 16 + s) as u64) * 0x1000 + 64 + DELTA } else { LO + ((t * 16 + s) as u64) * 0x1000 + DELTA };
                let sz = if s % 4 == 0 { 128 } else { 256 };
                unsafe {
                    slot_p.write(TAG);
                    slot_p.add(1).write(w1);
                    slot_p.add(2).write(w2);
                    slot_p.add(3).write(if wipe { 0 } else { sz });
                    slot_p.add(4).write(if wipe { 0 } else { dev as u32 });
                    slot_p.add(5).write(if wipe { 0 } else { (dev >> 32) as u32 });
                    slot_p.add(6).write(if wipe { 0 } else { 16 });
                    slot_p.add(7).write(seal_of(w1, w2));
                }
            }
        }
    };
    let unidx: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(!0u64)));
    let wgen = AtomicU64::new(0);
    let wcnt = AtomicU64::new(0);
    let mut tkeys = [0u64; 16];
    let mut tvol = [0u32; 16];
    let rounds = 9usize;
    let iters = if fresh { 1usize } else { 30usize };
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    let mut ns_v4 = vec![0.0f64; rounds];
    let mut ns_m = vec![0.0f64; rounds];
    for r in 0..rounds {
        let mk = |t: usize, m: &[[u64; 4]], tk: &mut [u64; 16], tv: &mut [u32; 16]| LowStampArgs {
            table_addr: m[t * max_slots].as_ptr() as u64,
            max_slots: max_slots as u64, delta: DELTA, span_len: 1,
            spans_lo: [LO, 0, 0, 0, 0, 0, 0, 0], spans_hi: [HI, 0, 0, 0, 0, 0, 0, 0],
            shape_tags_ptr: tags.as_ptr() as u64, shape_is_buf_ptr: is_buf.as_ptr() as u64,
            shape_lean_ptr: shapes.as_ptr() as u64, unindexed_ptr: unidx.as_ptr() as u64,
            written_gen_ptr: &wgen as *const AtomicU64 as u64,
            written_count_ptr: &wcnt as *const AtomicU64 as u64,
            tex_keys_ptr: tk.as_mut_ptr() as u64, tex_vol_ptr: tv.as_mut_ptr() as u64,
            cbv_stride: 16,
            flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | LOW_FL_CX16,
            ..Default::default()
        };
        if fresh { seed(&mut mem, true); } else { seed(&mut mem, false); }
        let t0 = cpu_ns();
        for _ in 0..iters {
            for t in 0..n_tables {
                let mut a = mk(t, &mem, &mut tkeys, &mut tvol);
                assert!(unsafe { victory_blood::low_stamp::walk(&mut a) });
                black_box(a.stamped);
            }
        }
        ns_v2[r] = (cpu_ns() - t0) as f64 / (iters * n_tables) as f64;
        if fresh { seed(&mut mem, true); }
        let t1 = cpu_ns();
        for _ in 0..iters {
            for t in 0..n_tables {
                let mut a = mk(t, &mem, &mut tkeys, &mut tvol);
                assert!(unsafe { low_walk_rec_v3(&mut a) });
                black_box(a.stamped);
            }
        }
        ns_v3[r] = (cpu_ns() - t1) as f64 / (iters * n_tables) as f64;
        if fresh { seed(&mut mem, true); }
        let t2 = cpu_ns();
        for _ in 0..iters {
            for t in 0..n_tables {
                let mut a = mk(t, &mem, &mut tkeys, &mut tvol);
                assert!(unsafe { low_walk_rec_v4(&mut a) });
                black_box(a.stamped);
            }
        }
        ns_v4[r] = (cpu_ns() - t2) as f64 / (iters * n_tables) as f64;
        if !fresh {
            let t3 = cpu_ns();
            for _ in 0..iters {
                for t in 0..n_tables {
                    let ptr = mem[t * max_slots].as_ptr() as *const [u32; 8];
                    let slice = unsafe { std::slice::from_raw_parts(ptr, max_slots) };
                    black_box(low_walk_rec_rust(slice, LO, HI, DELTA, &tags, &is_buf, &shapes, &unidx, &wgen, &wcnt, &mut tkeys, &mut tvol, 16));
                }
            }
            ns_m[r] = (cpu_ns() - t3) as f64 / (iters * n_tables) as f64;
        }
    }
    let (m2, m3, m4) = (med(ns_v2), med(ns_v3), med(ns_v4));
    if !fresh {
        let mm = med(ns_m);
        println!("low_walk_rec HELD (16s)      v2={m2:6.1} v3={m3:6.1} v4={m4:6.1} matched={mm:6.1} | v4/v2={:.2}x v4/v3={:.2}x v4/matched={:.2}x", m2 / m4, m3 / m4, mm / m4);
    } else {
        println!("low_walk_rec FRESH (16s)     v2={m2:6.1} v3={m3:6.1} v4={m4:6.1} | v4/v2={:.2}x v4/v3={:.2}x", m2 / m4, m3 / m4);
    }
}

fn main() {
    pin_core0();
    let mut f = ScanFixture::new(512, 256, 32);
    let skip_bits = [0x0000_0000_aaaa_aaaa_u64, 0, 0, 0];
    let all_trans = [u64::MAX; 4];
    let mixed_trans = [0x5555_5555_5555_5555u64; 4];
    let heap = (0xf470_0000u64, 0xf470_0000u64 + 128 * 32);
    bench_scan_case("scan_fast 32s", &mut f, None, None, &[]);
    bench_scan_case("scan_skip 32s", &mut f, Some((&skip_bits, 0)), None, &[]);
    bench_scan_case("scan_skip_heap_all 32s", &mut f, Some((&skip_bits, 0)), Some(heap), &all_trans);
    bench_scan_case("scan_skip_heap_mix 32s", &mut f, Some((&skip_bits, 0)), Some(heap), &mixed_trans);
    bench_low_v4(false);
    bench_low_v4(true);
}
