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

fn cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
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

/// Matched safe Rust reference implementing the exact same inline `retire_scoped` +
/// 8-slot `TileEntry` cache algorithm as `stamp_v3.blood` (re-evaluated with gens=41
/// reset every call via fixed `cur_gens` / `tile_gen` snapshot so both compare identical work).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn matched_v3_safe_rust(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    mask: u64,
    frees: &[u32],
    epochs: &[u32],
    dirty: &[u64],
    unidx: &[u64],
    retired: &[AtomicU64],
    unowned: &[V3UnownedEntry],
    miss_v2: &[V3MissEntry],
    tile_cache: &[V3TileEntry; 8],
    tables: &[[u32; 8]],
    params: &ScanParams,
    skip_done: Option<(&[u64; 4], usize)>,
    out_slow: &mut [u32; 256],
    out_tex: &mut [RecordedTex; 512],
    out_renew: &mut [u32; 512],
) -> (ScanStats, u64, u64) {
    let n_slots = tables.len();
    let empty_vec = u8x16::splat(0xff);
    let mut hits = 0u64;
    let mut kind0_hits = 0u64;
    let mut zeros = 0u64;
    let mut stopped_foreign = false;
    let mut scanned_len = n_slots;
    let mut slow_count = 0usize;
    let mut tex_count = 0usize;
    let mut renew_count = 0usize;
    let mut retire_scoped = 0u64;
    let mut tile_reval = 0u64;
    let mut note_stamps = 0u64;
    let mut note_bytes = 0u64;
    let title_fast = (params.cfg_flags & CFG_TITLE_FAST) != 0;
    let kind0_on = (params.cfg_flags & CFG_KIND0_ON) != 0;
    let dirty_any = (params.cfg_flags & CFG_DIRTY_ANY) != 0;
    let dirty_filter = (params.cfg_flags & CFG_DIRTY_FILTER) != 0;
    let recording = (params.cfg_flags & CFG_RECORDING) != 0;
    let track_unidx = (params.cfg_flags & CFG_TRACK_UNINDEXED) != 0;
    let mut i = 0usize;
    while i < n_slots {
        if let Some((bits, base)) = skip_done {
            let abs = base + i;
            if (bits[abs >> 6] & (1u64 << (abs & 63))) != 0 {
                i += 1;
                continue;
            }
        }
        let s = &tables[i];
        if s[0] != VIEW_TAG {
            if s[0] == 0 && s[1] == 0 && s[2] == 0 {
                zeros += 1;
                i += 1;
                continue;
            }
            scanned_len = i + 1;
            stopped_foreign = true;
            break;
        }
        let w1 = s[1];
        let w2 = s[2];
        let kind = w2 >> 30;
        let is_kind0 = kind == 0;
        if (kind != 1 && kind != 2 && !(is_kind0 && kind0_on))
            || (title_fast && (s[5] & 0x8000_0000) != 0)
        {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
            i += 1;
            continue;
        }
        let k = u64::from(w1) | (u64::from(w2) << 32);
        let h = k.wrapping_mul(FX_K);
        let tag_vec = u8x16::splat((h >> 57) as u8);
        let mut pos = ((h >> 26) & mask) as usize;
        let mut step = 0usize;
        let mut matched_slot = usize::MAX;
        loop {
            let g = u8x16::from_slice(&ctrl[pos..pos + 16]);
            let mut mm = g.simd_eq(tag_vec).to_bitmask();
            while mm != 0 {
                let tz = mm.trailing_zeros() as usize;
                let slot = (pos + tz) & (mask as usize);
                if hot[slot].key == k {
                    matched_slot = slot;
                    break;
                }
                mm &= mm - 1;
            }
            if matched_slot != usize::MAX {
                break;
            }
            if g.simd_eq(empty_vec).to_bitmask() != 0 {
                break;
            }
            step += 16;
            pos = (pos + step) & (mask as usize);
        }
        if matched_slot == usize::MAX {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
            i += 1;
            continue;
        }
        let e = &hot[matched_slot];
        let c = &cold[matched_slot];
        let mut ok = true;
        let mut act = 0u32;
        if is_kind0 && frees[(w1 & 0x3_ffff) as usize] != e.frees {
            ok = false;
        }
        if ok && s[3] != e.size {
            ok = false;
        }
        let has_keys = (e.flags & FLAG_HAS_KEYS) != 0;
        if ok && e.target >= 0x10000 {
            if (e.flags & FLAG_HAS_TILE) != 0 {
                if (params.tile_gen & 1) != 0 || c.tile_mirrors != params.tile_mirrors || (c.full != 0 && c.full != e.size) {
                    ok = false;
                } else if c.tile_gen != params.tile_gen {
                    let end = e.target.wrapping_add(u64::from(e.size));
                    let found = end >= e.target && tile_cache.iter().any(|te| {
                        te.tiles_gen == params.tile_gen
                            && te.lo <= e.target
                            && end <= te.end
                            && te.base_dev.wrapping_add(e.target - te.lo) == e.dev
                    });
                    if found { act |= 1; } else { ok = false; }
                }
            } else if e.gens == u64::MAX {
                ok = false;
            } else if e.gens != params.cur_gens {
                let want = u64::from(e.size).max(1);
                let first = e.target >> 20;
                let last = e.target.saturating_add(want - 1) >> 20;
                let ret_ok = if first == last {
                    retired_entry(retired, first) <= e.gens
                } else {
                    last - first < 4 && (first..=last).all(|a| retired_entry(retired, a) <= e.gens)
                };
                let ue = unowned[unowned_idx(e.target, want)];
                let un_ok = ue.tiles_gen == 10 && ue.target == e.target && ue.want == want;
                let prom_ok = if has_keys {
                    true
                } else {
                    let pg = e.target & !0xffff;
                    let me = miss_v2[miss_slot_v2(pg)];
                    me.page == pg && me.tiles_gen == 77 && me.frame_tagged == (params.cur_frame | REQ_BIT) && me.skip_epoch == 0
                };
                if ret_ok && un_ok && prom_ok {
                    act |= 2;
                } else {
                    ok = false;
                }
            }
        }
        let dev = u64::from(s[4]) | (u64::from(s[5]) << 32);
        if ok && (dev != e.dev || s[6] != e.word6 || s[7] != seal_of(w1, w2)) {
            ok = false;
        }
        let has_k1 = (e.flags & FLAG_HAS_KEY1) != 0;
        let need_tex = if has_keys && recording { if has_k1 { 2 } else { 1 } } else { 0 };
        if ok && has_keys {
            if dirty_any && !dirty_filter {
                ok = false;
            } else if tex_count + need_tex > out_tex.len() || e.frame != params.cur_frame || epochs[epoch_bucket(c.key0)] != e.epoch0 {
                ok = false;
            } else if dirty_any && {
                let db = dirty_bucket(c.key0);
                (dirty[db >> 6] & (1u64 << (db & 63))) != 0
            } {
                ok = false;
            } else if has_k1 {
                if epochs[epoch_bucket(c.key1)] != e.epoch1 {
                    ok = false;
                } else if dirty_any && {
                    let d1 = dirty_bucket(c.key1);
                    (dirty[d1 >> 6] & (1u64 << (d1 & 63))) != 0
                } {
                    ok = false;
                }
            }
        }
        if ok && track_unidx && e.target >= 0x10000 {
            let gr = (e.target >> 12) % 65521;
            if (unidx[(gr >> 6) as usize] & (1u64 << (gr & 63))) == 0 {
                ok = false;
            }
        }
        if ok && act != 0 {
            let need_rn = usize::from((act & 1) != 0) + usize::from((act & 2) != 0);
            if renew_count + need_rn > out_renew.len() {
                ok = false;
            } else {
                if (act & 1) != 0 {
                    out_renew[renew_count] = (matched_slot as u32) | 0x4000_0000;
                    renew_count += 1;
                    tile_reval += 1;
                }
                if (act & 2) != 0 {
                    out_renew[renew_count] = (matched_slot as u32) | 0x1000_0000;
                    renew_count += 1;
                    retire_scoped += 1;
                    note_stamps += 1;
                    note_bytes += u64::from(e.size);
                }
            }
        }
        if ok {
            if need_tex != 0 {
                out_tex[tex_count] = RecordedTex { key: c.key0, epoch: e.epoch0, volatile: 0 };
                tex_count += 1;
                if has_k1 {
                    out_tex[tex_count] = RecordedTex { key: c.key1, epoch: e.epoch1, volatile: 0 };
                    tex_count += 1;
                }
            }
            hits += 1;
            if is_kind0 { kind0_hits += 1; }
        } else {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
        }
        i += 1;
    }
    (
        ScanStats {
            scanned_len,
            slow_count,
            hits,
            kind0_hits,
            zeros,
            stopped_foreign,
            tex_count,
            renew_count,
            tile_revalidated: tile_reval,
            retire_scoped,
            frame_refreshed: 0,
            frame_shared: 0,
        },
        note_stamps,
        note_bytes,
    )
}

struct ScanFixture {
    memo: BloodStampMemo,
    frees: Vec<u32>,
    epochs: Vec<u32>,
    dirty: Vec<u64>,
    unidx: Vec<u64>,
    retired: Box<[AtomicU64]>,
    unowned: Box<[V3UnownedEntry]>,
    miss_v2: Box<[V3MissEntry]>,
    tile_cache: [V3TileEntry; 8],
    tables: Vec<[u32; 8]>,
    n_tables: usize,
    slots_per_table: usize,
}

impl ScanFixture {
    fn new(n_records: usize, n_tables: usize, slots_per_table: usize) -> Self {
        let log2 = (n_records.next_power_of_two().trailing_zeros() + 1).clamp(8, 15);
        let mut memo = BloodStampMemo::new(log2, log2);
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![1u32; EPOCH_LEN];
        let dirty = vec![0u64; DIRTY_WORDS];
        let unidx = vec![!0u64; UNINDEXED_WORDS];
        let retired: Box<[AtomicU64]> = (0..AREAS).map(|_| AtomicU64::new(10)).collect();
        let mut unowned = vec![V3UnownedEntry::default(); UNOWNED_LEN].into_boxed_slice();
        let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN].into_boxed_slice();
        let tile_base = 0x6f00_0000_0000u64;
        let tile_dev = 0xe100_0000_0000u64;
        let tile_cache = [
            V3TileEntry { tiles_gen: 10, lo: tile_base, end: tile_base + 0x400_0000, base_dev: tile_dev },
            V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(),
            V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(),
        ];
        let mut recs = Vec::with_capacity(n_records);

        for i in 0..n_records as u32 {
            let kind = if i % 2 == 0 { 0u32 } else { 2u32 };
            let w1 = 0x10000 + i * 11;
            let w2 = (kind << 30) | (0x4000 + i * 5);
            let k = record_key(w1, w2);
            // Distinct 64 KiB pages that don't collide in 1024-entry caches for working set <= 512
            let target = tile_base + (i as u64) * 0x10000;
            let dev = tile_dev + (i as u64) * 0x10000;
            let has_tile = i % 16 == 0;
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
            // ~14% retire_scoped (matching r200-w2-main: 12.7M / 94.2M = 13.5%).
            let gens = if !has_tile && i % 7 == 0 { 41 } else { 42 };
            let tg = if has_tile { 8 } else { 10 };
            let hot = StampHot {
                key: k, dev, target, gens, frame: 101,
                size: 256, word6: 0x50 + i, frees: fr, flags, epoch0: ep, epoch1: ep,
            };
            let cold = StampCold {
                key0: k0, key1: k1, owner_note: 0, tile_gen: tg, tile_mirrors: 3, full: 256, tex: 0,
            };
            memo.put(&hot, &cold);
            unowned[unowned_idx(target, 256)] = V3UnownedEntry { target, want: 256, tiles_gen: 10 };
            miss_v2[miss_slot_v2(target)] = V3MissEntry { page: target, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
            recs.push([VIEW_TAG, w1, w2, 256, dev as u32, (dev >> 32) as u32, 0x50 + i, seal_of(w1, w2)]);
        }

        let mut tables = Vec::with_capacity(n_tables * slots_per_table);
        for t in 0..n_tables {
            for s in 0..slots_per_table {
                tables.push(recs[(t * 7 + s * 3) % n_records]);
            }
        }
        Self { memo, frees, epochs, dirty, unidx, retired, unowned, miss_v2, tile_cache, tables, n_tables, slots_per_table }
    }

    fn reset_renewals(&mut self, n_records: usize) {
        for i in 0..n_records as u32 {
            let kind = if i % 2 == 0 { 0u32 } else { 2u32 };
            let w1 = 0x10000 + i * 11;
            let w2 = (kind << 30) | (0x4000 + i * 5);
            let k = record_key(w1, w2);
            let has_tile = i % 16 == 0;
            if let Some((slot, _, _)) = self.memo.find_ref(k) {
                if has_tile {
                    self.memo.set_cold_tile_gen(slot, 8);
                } else if i % 7 == 0 {
                    self.memo.set_hot_gens(slot, 41);
                }
            }
        }
    }
}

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
    for r in 0..rounds {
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
        ns_raw[r] = (cpu_ns() - t_raw) as f64 / (iters * f.n_tables) as f64;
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn low_walk_rec_rust(
    table: &[[u32; 8]],
    lo0: u64,
    hi0: u64,
    delta: u64,
    tags: &[u32; 1024],
    is_buf: &[u64; 16],
    shapes: &[LowShape; 1024],
    unidx: &[AtomicU64; 1024],
    wgen: &AtomicU64,
    wcnt: &AtomicU64,
    tex_keys: &mut [u64; 16],
    tex_vol: &mut [u32; 16],
    cbv_stride: u32,
) -> (u64, u32, u32, u64, usize) {
    const TAG: u32 = 0x4549_5676;
    let mut done = 0u64;
    let mut stamped = 0u32;
    let mut left = 0u32;
    let mut bytes = 0u64;
    let mut tex_len = 0usize;
    let mut last_page = u64::MAX;
    // Head check (matches `low_walk_rec`).
    let mut has_head = false;
    for s in table.iter().take(4) {
        let kind = s[2] >> 30;
        if s[0] == TAG && (kind == 1 || kind == 2) {
            has_head = true;
            break;
        }
    }
    if !has_head {
        return (0, 0, 0, 0, 0);
    }
    for (i, s) in table.iter().enumerate() {
        let w0 = s[0];
        if w0 != TAG {
            if w0 == 0 && s[1] == 0 && s[2] == 0 {
                continue;
            }
            break;
        }
        let w1 = s[1];
        let w2 = s[2];
        let kind = w2 >> 30;
        let mut is_srv = false;
        let mut owner_addr = 0u64;
        let mut owner_id = 0u32;
        let mut volatile = 0u32;
        let (buf, size, word6) = if kind == 1 {
            let payload = (u64::from(w2 & 0x3fff_ffff) << 32) | u64::from(w1);
            let code = (payload >> 47) as u32;
            let sz = if (code >> 14) == 0 { code } else { (code & 0x3fff) << 8 };
            (payload & 0x0000_7fff_ffff_ffff, sz, cbv_stride)
        } else if kind == 2 {
            let payload = (u64::from(w2 & 0x3fff_ffff) << 32) | u64::from(w1);
            let id = (payload >> 40) as u32;
            let addr = payload & 0x0000_00ff_ffff_ffff;
            let sidx = (id & 1023) as usize;
            if addr != 0 && (addr >> 32) == 0 && tags[sidx] == id + 1 && ((is_buf[sidx >> 6] >> (sidx & 63)) & 1) != 0 {
                let sh = &shapes[sidx];
                if (sh.flags & 1) == 0 {
                    is_srv = true;
                    volatile = (sh.flags >> 1) & 1;
                    owner_addr = addr;
                    owner_id = id;
                }
                (addr.wrapping_add(sh.off), sh.size, sh.word6)
            } else {
                left += 1;
                continue;
            }
        } else {
            left += 1;
            continue;
        };
        if size == 0 || buf < lo0 || buf.wrapping_add(u64::from(size)) > hi0 {
            left += 1;
            continue;
        }
        let mut needs_alias = 0u32;
        if is_srv {
            if tex_len >= 16 {
                left += 1;
                continue;
            }
            let wg = wgen.load(Ordering::Acquire);
            let wc = wcnt.load(Ordering::Acquire);
            if (wg & 1) != 0 || wc != 0 {
                needs_alias = 2;
            }
        }
        let dev = buf.wrapping_add(delta);
        let seal = seal_of(w1, w2);
        let want8 = u64::from(w2) | (u64::from(size) << 32);
        let want24 = u64::from(word6) | (u64::from(seal) << 32);
        let sp = s.as_ptr() as *const u64;
        let old24 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(3) as *mut u64).load(Ordering::Acquire) };
        let old8 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(1) as *mut u64).load(Ordering::Acquire) };
        let old16 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(2) as *mut u64).load(Ordering::Acquire) };
        let held = old24 == want24
            && old8 == want8
            && old16 == dev
            && unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(1) as *mut u64).load(Ordering::Acquire) } == want8
            && unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(3) as *mut u64).load(Ordering::Acquire) } == want24
            && s[0] == TAG && s[1] == w1;
        if !held {
            left += 1;
            continue;
        }
        if is_srv && !tex_keys[..tex_len].contains(&owner_addr) && tex_len < 16 {
            tex_keys[tex_len] = owner_addr;
            tex_vol[tex_len] = volatile | needs_alias | (owner_id << 2);
            tex_len += 1;
        }
        let page = buf >> 12;
        if page != last_page {
            let gr = page % 65521;
            let wi = (gr >> 6) as usize;
            let bit = 1u64 << (gr & 63);
            if (unidx[wi].load(Ordering::Relaxed) & bit) == 0 {
                unidx[wi].fetch_or(bit, Ordering::SeqCst);
            }
            last_page = page;
        }
        done |= 1u64 << i;
        stamped += 1;
        bytes += u64::from(size);
    }
    (done, stamped, left, bytes, tex_len)
}

fn bench_low_walk_rec() {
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

    for t in 0..n_tables {
        for s in 0..max_slots {
            let slot_p = mem[t * max_slots + s].as_mut_ptr() as *mut u32;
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
                slot_p.add(3).write(sz);
                slot_p.add(4).write(dev as u32);
                slot_p.add(5).write((dev >> 32) as u32);
                slot_p.add(6).write(16);
                slot_p.add(7).write(seal_of(w1, w2));
            }
        }
    }
    let unidx: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(!0u64)));
    let wgen = AtomicU64::new(0);
    let wcnt = AtomicU64::new(0);
    let mut tkeys = [0u64; 16];
    let mut tvol = [0u32; 16];
    let rounds = 7usize;
    let iters = 30usize;
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    let mut ns_m = vec![0.0f64; rounds];
    let mut allocs = [0u64; 3];

    for r in 0..rounds {
        let a0 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t0 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let mut args = LowStampArgs {
                    table_addr: mem[t * max_slots].as_ptr() as u64,
                    max_slots: max_slots as u64,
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
                    tex_keys_ptr: tkeys.as_mut_ptr() as u64,
                    tex_vol_ptr: tvol.as_mut_ptr() as u64,
                    cbv_stride: 16,
                    flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | LOW_FL_CX16,
                    ..Default::default()
                };
                assert!(unsafe { victory_blood::low_stamp::walk(&mut args) });
                black_box(args.stamped);
            }
        }
        ns_v2[r] = (cpu_ns() - t0) as f64 / (iters * n_tables) as f64;
        allocs[0] += ALLOC_CALLS.load(Ordering::Relaxed) - a0;

        let a1 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t1 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let mut args = LowStampArgs {
                    table_addr: mem[t * max_slots].as_ptr() as u64,
                    max_slots: max_slots as u64,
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
                    tex_keys_ptr: tkeys.as_mut_ptr() as u64,
                    tex_vol_ptr: tvol.as_mut_ptr() as u64,
                    cbv_stride: 16,
                    flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | LOW_FL_CX16,
                    ..Default::default()
                };
                assert!(unsafe { low_walk_rec(&mut args) });
                black_box(args.stamped);
            }
        }
        ns_v3[r] = (cpu_ns() - t1) as f64 / (iters * n_tables) as f64;
        allocs[1] += ALLOC_CALLS.load(Ordering::Relaxed) - a1;

        let a2 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t2 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let ptr = mem[t * max_slots].as_ptr() as *const [u32; 8];
                let slice = unsafe { std::slice::from_raw_parts(ptr, max_slots) };
                let (done, stamped, left, bytes, tex_len) = low_walk_rec_rust(
                    slice, LO, HI, DELTA, &tags, &is_buf, &shapes, &unidx, &wgen, &wcnt,
                    &mut tkeys, &mut tvol, 16,
                );
                black_box((done, stamped, left, bytes, tex_len));
            }
        }
        ns_m[r] = (cpu_ns() - t2) as f64 / (iters * n_tables) as f64;
        allocs[2] += ALLOC_CALLS.load(Ordering::Relaxed) - a2;
    }
    let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (m2, m3, mm) = (med(ns_v2), med(ns_v3), med(ns_m));
    println!(
        "low_walk_rec (16 slots)    v2={m2:6.1}ns  v3={m3:6.1}ns  matched={mm:6.1}ns  | v3/v2={:.2}x  v3/matched={:.2}x  allocs={allocs:?}",
        m2 / m3, mm / m3
    );
}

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
