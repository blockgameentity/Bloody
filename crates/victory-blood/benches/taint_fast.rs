#![feature(portable_simd)]
//! Pinned-core (core 0 on Linux), alternating-round 3-way benchmark for W5-15:
//! Live Rust vs Matched-algorithm Safe Rust vs Blood (`taint_fast` + `taint_tail`).
//!
//! Run: `scripts/shell cargo bench --locked -p victory-blood --bench taint_fast`

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::{u32x4, u32x8, u64x4};
#[cfg(not(target_os = "linux"))]
use std::time::Instant;

use victory_blood::taint_fast as tf;
use victory_blood::taint_tail as tt;

struct Counting;

thread_local!(static ALLOCS: Cell<usize> = const { Cell::new(0) });

// SAFETY: forwards directly to `System` and updates a non-allocating `const` TLS cell.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn pin_core0() {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[inline]
fn now_ns() -> u64 {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t);
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }
    #[cfg(not(target_os = "linux"))]
    {
        static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

const ROUNDS: usize = 15;
const TF_HASH_K: u64 = 0x9E37_79B9_7F4A_7C15;
const TF_K1: u64 = 0xbf58_476d_1ce4_e5b9;
const TF_K2: u64 = 0x94d0_49bb_1331_11eb;
const SHIFTS: [u32; 4] = [12, 21, 30, 39];
const BITS: [u32; 4] = [20, 16, 12, 12];
const MAX_PAGES: u64 = 64;

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn bench_3(
    name: &str,
    iters: u64,
    check_eq: bool,
    mut f_live: impl FnMut() -> u64,
    mut f_match: impl FnMut() -> u64,
    mut f_blood: impl FnMut() -> u64,
) {
    let a = f_live();
    let b = f_match();
    let c = f_blood();
    assert_eq!(b, c, "{name}: matched ({b:#x}) != blood ({c:#x})");
    if check_eq {
        assert_eq!(a, b, "{name}: live ({a:#x}) != matched ({b:#x})");
    }
    let b0 = ALLOCS.get();
    let _ = black_box(f_blood());
    let b_allocs = ALLOCS.get() - b0;
    assert_eq!(b_allocs, 0, "{name}: blood allocated {b_allocs} times");

    let mut t = [Vec::new(), Vec::new(), Vec::new()];
    for r in 0..ROUNDS {
        for step in 0..3 {
            let arm = (r + step) % 3;
            let t0 = now_ns();
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(match arm { 0 => f_live(), 1 => f_match(), _ => f_blood() });
            }
            let elapsed = now_ns().saturating_sub(t0) as f64 / iters as f64;
            black_box(acc);
            t[arm].push(elapsed);
        }
    }
    for v in &mut t {
        v.sort_by(f64::total_cmp);
    }
    let [ml, mm, mb] = [t[0][ROUNDS / 2], t[1][ROUNDS / 2], t[2][ROUNDS / 2]];
    let verdict = if mb <= mm * 1.02 { "WIN/TIE" } else { "RUST" };
    println!(
        "{name:<32} | {ml:7.2} | {mm:7.2} | {mb:7.2} | {:>6.2}x | {:>6.2}x | {b_allocs} | {verdict}",
        ml / mb,
        mm / mb
    );
}

// --- 1. pair_find (taint/index.rs::RangeList::push) ---

#[inline(never)]
fn live_pair_find(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    starts.iter().zip(ends).position(|(&s, &e)| s == s0 && e == e0)
}

#[inline(never)]
fn match_pair_find(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    let n = starts.len();
    if n == 0 || ends.len() < n {
        return None;
    }
    let vs0 = u64x4::splat(s0);
    let ve0 = u64x4::splat(e0);
    let mut i = 0;
    while i + 8 <= n {
        let s_a = u64x4::from_slice(&starts[i..i + 4]);
        let e_a = u64x4::from_slice(&ends[i..i + 4]);
        let s_b = u64x4::from_slice(&starts[i + 4..i + 8]);
        let e_b = u64x4::from_slice(&ends[i + 4..i + 8]);
        let h_a = s_a.simd_eq(vs0) & e_a.simd_eq(ve0);
        let h_b = s_b.simd_eq(vs0) & e_b.simd_eq(ve0);
        if (h_a | h_b).any() {
            if h_a.any() {
                return Some(i + h_a.to_bitmask().trailing_zeros() as usize);
            }
            return Some(i + 4 + h_b.to_bitmask().trailing_zeros() as usize);
        }
        i += 8;
    }
    while i + 4 <= n {
        let vs = u64x4::from_slice(&starts[i..i + 4]);
        let ve = u64x4::from_slice(&ends[i..i + 4]);
        let hit = vs.simd_eq(vs0) & ve.simd_eq(ve0);
        if hit.any() {
            return Some(i + hit.to_bitmask().trailing_zeros() as usize);
        }
        i += 4;
    }
    while i < n {
        if starts[i] == s0 && ends[i] == e0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

// --- 2. page_filter_maybe (taint/index.rs::Index::maybe) ---

#[inline(always)]
fn pf_slot(page: u64, bits: u32) -> (usize, u64) {
    let h = page.wrapping_mul(TF_HASH_K) >> (64 - bits);
    ((h >> 6) as usize, 1u64 << (h & 63))
}

#[inline(never)]
fn live_page_filter_maybe(f: &[Vec<u64>; 4], held: &[u32; 4], start: u64, end: u64) -> bool {
    let em1 = end.saturating_sub(1).max(start);
    (0..4).any(|l| {
        if held[l] == 0 {
            return false;
        }
        let lo = start >> SHIFTS[l];
        let hi = em1 >> SHIFTS[l];
        hi - lo >= MAX_PAGES
            || (lo..=hi).any(|page| {
                let (w, m) = pf_slot(page, BITS[l]);
                f[l][w] & m != 0
            })
    })
}

#[inline(always)]
fn match_level_maybe(filter: &[u64], shift: u32, bits: u32, need_words: usize, start: u64, end_m1: u64) -> bool {
    let lo = start >> shift;
    let hi = end_m1 >> shift;
    if hi - lo >= MAX_PAGES || filter.len() < need_words {
        return true;
    }
    let w_mask = need_words - 1;
    let rsh = 64 - bits;
    let mut p = lo;
    while p + 4 <= hi + 1 {
        let h0 = p.wrapping_mul(TF_HASH_K) >> rsh;
        let h1 = p.wrapping_add(1).wrapping_mul(TF_HASH_K) >> rsh;
        let h2 = p.wrapping_add(2).wrapping_mul(TF_HASH_K) >> rsh;
        let h3 = p.wrapping_add(3).wrapping_mul(TF_HASH_K) >> rsh;
        let b0 = (filter[(h0 >> 6) as usize & w_mask] & (1u64 << (h0 & 63))) != 0;
        let b1 = (filter[(h1 >> 6) as usize & w_mask] & (1u64 << (h1 & 63))) != 0;
        let b2 = (filter[(h2 >> 6) as usize & w_mask] & (1u64 << (h2 & 63))) != 0;
        let b3 = (filter[(h3 >> 6) as usize & w_mask] & (1u64 << (h3 & 63))) != 0;
        if b0 || b1 || b2 || b3 {
            return true;
        }
        p += 4;
    }
    while p <= hi {
        let h = p.wrapping_mul(TF_HASH_K) >> rsh;
        if (filter[(h >> 6) as usize & w_mask] & (1u64 << (h & 63))) != 0 {
            return true;
        }
        p += 1;
    }
    false
}

#[inline(never)]
fn match_page_filter_maybe(f: &[Vec<u64>; 4], held_mask: u32, start: u64, end: u64) -> bool {
    if held_mask == 0 {
        return false;
    }
    let em1 = end.saturating_sub(1).max(start);
    if held_mask & 1 != 0 && match_level_maybe(&f[0], 12, 20, 16384, start, em1) {
        return true;
    }
    if held_mask & 2 != 0 && match_level_maybe(&f[1], 21, 16, 1024, start, em1) {
        return true;
    }
    if held_mask & 4 != 0 && match_level_maybe(&f[2], 30, 12, 64, start, em1) {
        return true;
    }
    if held_mask & 8 != 0 && match_level_maybe(&f[3], 39, 12, 64, start, em1) {
        return true;
    }
    false
}

// --- 3. l0_verify (taint/walk_memo.rs L0 / extra_memo_apply) ---

#[inline(never)]
fn live_l0_verify(slot: &[[u32; 3]], words: &[[u32; 3]], frees: &[(u32, u32)], table: &[u32]) -> u32 {
    if slot != words {
        return 0;
    }
    if frees.iter().all(|&(i, f)| table[(i as usize) & 0x3_ffff] == f) { 1 } else { 2 }
}

#[inline(never)]
fn match_l0_verify(slot: &[[u32; 3]], words: &[[u32; 3]], frees: &[(u32, u32)], table: &[u32]) -> u32 {
    let n = words.len() * 3;
    if slot.len() * 3 < n || table.len() != tf::FREES_LEN {
        return 3;
    }
    // Safe flat view via flattened iter/chunks (no unsafe needed).
    let sw: &[u32] = slot.as_flattened();
    let ws: &[u32] = words.as_flattened();
    let mut i = 0;
    while i + 8 <= n {
        let a = u32x8::from_slice(&sw[i..i + 8]);
        let b = u32x8::from_slice(&ws[i..i + 8]);
        if a.simd_ne(b).any() {
            return 0;
        }
        i += 8;
    }
    if i + 4 <= n {
        let a4 = u32x4::from_slice(&sw[i..i + 4]);
        let b4 = u32x4::from_slice(&ws[i..i + 4]);
        if a4.simd_ne(b4).any() {
            return 0;
        }
        i += 4;
    }
    while i < n {
        if sw[i] != ws[i] {
            return 0;
        }
        i += 1;
    }
    for &(idx, exp) in frees {
        if table[(idx as usize) & 0x3_ffff] != exp {
            return 2;
        }
    }
    1
}

// --- 4. pairs_eq2 (taint/drop_fast.rs::seen) ---

#[inline(never)]
fn live_pairs_eq2(a0: &[(u64, u64)], b0: &[(u64, u64)], a1: &[(u64, u64)], b1: &[(u64, u64)]) -> bool {
    a0 == b0 && a1 == b1
}

#[inline(never)]
fn match_pairs_eq2(a0: &[(u64, u64)], b0: &[(u64, u64)], a1: &[(u64, u64)], b1: &[(u64, u64)]) -> bool {
    let eq_pairs = |x: &[(u64, u64)], y: &[(u64, u64)]| -> bool {
        if x.len() != y.len() {
            return false;
        }
        let n = x.len();
        let mut i = 0;
        while i + 2 <= n {
            let va = u64x4::from_array([x[i].0, x[i].1, x[i + 1].0, x[i + 1].1]);
            let vb = u64x4::from_array([y[i].0, y[i].1, y[i + 1].0, y[i + 1].1]);
            if va.simd_ne(vb).any() {
                return false;
            }
            i += 2;
        }
        i >= n || x[i] == y[i]
    };
    eq_pairs(a0, b0) && eq_pairs(a1, b1)
}

// --- 5. note_ranges_hash (taint/note_group.rs::key_of) ---

#[inline(never)]
fn live_note_key(ranges: &[(u64, u64)]) -> u64 {
    let mut h = ranges.len() as u64;
    for &(a, l) in ranges {
        h = (h.rotate_left(29) ^ a).wrapping_mul(TF_HASH_K);
        h = (h.rotate_left(31) ^ l).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    }
    h | 1
}

#[inline(always)]
fn mix64(x: u64) -> u64 {
    let h = (x ^ (x >> 30)).wrapping_mul(TF_K1);
    let h = (h ^ (h >> 27)).wrapping_mul(TF_K2);
    h ^ (h >> 31)
}

#[inline(never)]
fn match_note_hash(ranges: &[(u64, u64)]) -> u64 {
    let n = ranges.len() * 2;
    if n == 0 {
        return 1;
    }
    let k0 = u32x8::from_array([
        0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f,
        0x1656_67b1, 0x9fb2_1c65, 0x2545_f491, 0x6c8e_9cf5,
    ]);
    let k1 = u32x8::from_array([
        0x7f4a_7c15, 0x94d0_49bb, 0xd6e8_feb9, 0xa076_1d65,
        0xe703_7ed1, 0x8ebc_6af1, 0x5899_65cd, 0x1d8e_4e27,
    ]);
    let mut acc = u32x8::splat(n as u32) ^ k0;
    let mut i = 0;
    while i + 2 <= ranges.len() {
        let (a0, b0) = ranges[i];
        let (a1, b1) = ranges[i + 1];
        let v = u32x8::from_array([
            a0 as u32, (a0 >> 32) as u32,
            b0 as u32, (b0 >> 32) as u32,
            a1 as u32, (a1 >> 32) as u32,
            b1 as u32, (b1 >> 32) as u32,
        ]);
        let t = (acc ^ v) * k1;
        acc = ((t << u32x8::splat(13)) | (t >> u32x8::splat(19))) + (v ^ k0);
        i += 2;
    }
    let mut tail = (n as u64).wrapping_mul(TF_HASH_K);
    if i < ranges.len() {
        let (a0, b0) = ranges[i];
        tail = (tail.rotate_left(29) ^ a0).wrapping_mul(TF_K1);
        tail = (tail.rotate_left(29) ^ b0).wrapping_mul(TF_K1);
    }
    let a = acc.to_array();
    let x0 = u64::from(a[0]) | (u64::from(a[1]) << 32);
    let x1 = u64::from(a[2]) | (u64::from(a[3]) << 32);
    let x2 = u64::from(a[4]) | (u64::from(a[5]) << 32);
    let x3 = u64::from(a[6]) | (u64::from(a[7]) << 32);
    mix64((x0 ^ x2).wrapping_mul(TF_K1).wrapping_add((x1 ^ x3).wrapping_mul(TF_K2)).wrapping_add(tail)) | 1
}

// --- 6. readable_memo_get (readable_memo.rs::Memo::get) ---

#[inline(never)]
fn live_readable_memo_get(ways: &[(u64, u64); 4], address: u64) -> Option<u64> {
    ways.iter().find(|w| w.0 <= address && address < w.1).map(|w| w.1)
}

#[inline(never)]
fn match_readable_memo_get(starts: &[u64; 4], ends: &[u64; 4], address: u64) -> Option<u64> {
    let vs = u64x4::from_array(*starts);
    let ve = u64x4::from_array(*ends);
    let va = u64x4::splat(address);
    let hit = vs.simd_le(va) & va.simd_lt(ve);
    if hit.any() {
        let idx = hit.to_bitmask().trailing_zeros() as usize;
        return Some(ends[idx & 3]);
    }
    None
}

fn main() {
    pin_core0();
    assert!(tf::supported(), "AVX2+BMI1+BMI2 required");
    println!(
        "{:<32} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | A | status",
        "kernel (ns/op, median 15)", "live", "match", "blood", "B/live", "B/mtch"
    );
    println!("{:-<98}", "");

    let mut seed = 0xcafe_babe_dead_beefu64;

    // 1. pair_find
    for &n in &[16usize, 256, 1024, 4096] {
        let mut st = Vec::with_capacity(n);
        let mut en = Vec::with_capacity(n);
        for _ in 0..n {
            let s = 0xf3_0000_0000u64 + (next(&mut seed) & 0x3fff_ffff);
            st.push(s);
            en.push(s + 0x1000);
        }
        let iters = (400_000 / n as u64).clamp(4_000, 100_000);
        bench_3(
            &format!("pair_find miss N={n}"),
            iters,
            true,
            || live_pair_find(&st, &en, black_box(1), black_box(2)).unwrap_or(usize::MAX) as u64,
            || match_pair_find(&st, &en, black_box(1), black_box(2)).unwrap_or(usize::MAX) as u64,
            || tf::pair_find(&st, &en, black_box(1), black_box(2)).unwrap_or(usize::MAX) as u64,
        );
    }

    // 2. page_filter_maybe
    let mut f = [
        vec![0u64; 1 << (BITS[0] - 6)],
        vec![0u64; 1 << (BITS[1] - 6)],
        vec![0u64; 1 << (BITS[2] - 6)],
        vec![0u64; 1 << (BITS[3] - 6)],
    ];
    let held = [10u32, 4, 0, 0];
    let held_mask = 0b0011u32;
    for l in 0..2 {
        for i in 0..10u64 {
            let addr = 0xf3_0000_0000u64 + i * (1 << 24);
            let (w, m) = pf_slot(addr >> SHIFTS[l], BITS[l]);
            f[l][w] |= m;
        }
    }
    for (label, s, e) in [
        ("page_filter miss 1pg", 0xf4_0000_1000u64, 0xf4_0000_2000u64),
        ("page_filter miss 16pg", 0xf4_0010_0000u64, 0xf4_0011_0000u64),
        ("page_filter miss 48pg", 0xf4_0020_0000u64, 0xf4_0023_0000u64),
    ] {
        bench_3(
            label,
            100_000,
            true,
            || live_page_filter_maybe(&f, &held, black_box(s), black_box(e)) as u64,
            || match_page_filter_maybe(&f, held_mask, black_box(s), black_box(e)) as u64,
            || tf::page_filter_maybe(&f[0], &f[1], &f[2], &f[3], held_mask, black_box(s), black_box(e)) as u64,
        );
    }
    for (label, s, e) in [
        ("page_lvl0 miss 1pg", 0xf4_0000_1000u64, 0xf4_0000_2000u64),
        ("page_lvl0 miss 16pg", 0xf4_0010_0000u64, 0xf4_0011_0000u64),
        ("page_lvl0 miss 48pg", 0xf4_0020_0000u64, 0xf4_0023_0000u64),
    ] {
        let lo = s >> SHIFTS[0];
        let hi = e.saturating_sub(1).max(s) >> SHIFTS[0];
        bench_3(
            label,
            100_000,
            true,
            || (lo..=hi).any(|page| { let (w, m) = pf_slot(page, BITS[0]); f[0][w] & m != 0 }) as u64,
            || match_level_maybe(&f[0], SHIFTS[0], BITS[0], 16384, black_box(s), black_box(e.saturating_sub(1).max(s))) as u64,
            || tf::page_level_maybe(&f[0], black_box(lo), black_box(hi), BITS[0]) as u64,
        );
    }

    // 3. l0_verify
    let mut table = vec![0u32; tf::FREES_LEN];
    for (i, t) in table.iter_mut().enumerate().take(64) {
        *t = i as u32 + 7;
    }
    for &n in &[4usize, 16, 32] {
        let words: Vec<[u32; 3]> = (0..n).map(|i| [0x4549_5676, i as u32, i as u32 * 3]).collect();
        let frees: Vec<(u32, u32)> = (0..n.min(16)).map(|i| (i as u32, table[i])).collect();
        bench_3(
            &format!("l0_verify hit W={n}"),
            100_000,
            true,
            || live_l0_verify(black_box(&words), black_box(&words), black_box(&frees), &table) as u64,
            || match_l0_verify(black_box(&words), black_box(&words), black_box(&frees), &table) as u64,
            || unsafe { tf::l0_verify(black_box(&words), black_box(&words), black_box(&frees), table.as_ptr()) as u64 },
        );
    }

    // 4. pairs_eq2
    for &n in &[2usize, 8, 32] {
        let a0: Vec<(u64, u64)> = (0..n).map(|i| (0xf3_0000_0000 + i as u64 * 4096, 4096)).collect();
        let a1: Vec<(u64, u64)> = (0..n / 2).map(|i| (0xf4_0000_0000 + i as u64 * 4096, 256)).collect();
        bench_3(
            &format!("pairs_eq2 hit N={n}"),
            100_000,
            true,
            || live_pairs_eq2(black_box(&a0), black_box(&a0), black_box(&a1), black_box(&a1)) as u64,
            || match_pairs_eq2(black_box(&a0), black_box(&a0), black_box(&a1), black_box(&a1)) as u64,
            || tf::pairs_eq2(black_box(&a0), black_box(&a0), black_box(&a1), black_box(&a1)) as u64,
        );
    }

    // 5. note_ranges_hash
    for &n in &[2usize, 8, 32] {
        let r: Vec<(u64, u64)> = (0..n).map(|i| (0xf3_0000_0000 + i as u64 * 0x10000, 0x1000)).collect();
        bench_3(
            &format!("note_ranges_hash N={n}"),
            100_000,
            false,
            || live_note_key(black_box(&r)),
            || match_note_hash(black_box(&r)),
            || tf::note_ranges_hash(black_box(&r)),
        );
    }

    // 6. readable_memo_get
    let ways = [(0x1000u64, 0x2000u64), (0x1_0000, 0x2_0000), (0x10_0000, 0x20_0000), (0xf3_0000_0000, 0xf3_1000_0000)];
    let rs = ways.map(|w| w.0);
    let re = ways.map(|w| w.1);
    for (label, addr) in [("readable_memo hit way3", 0xf3_0001_0000u64), ("readable_memo miss", 0x99_0000u64)] {
        bench_3(
            label,
            200_000,
            true,
            || live_readable_memo_get(black_box(&ways), black_box(addr)).unwrap_or(0),
            || match_readable_memo_get(black_box(&rs), black_box(&re), black_box(addr)).unwrap_or(0),
            || tf::readable_memo_get(black_box(&rs), black_box(&re), black_box(addr)).unwrap_or(0),
        );
    }

    // 7. existing taint_tail.blood vs extra_memo live Rust
    for &slots in &[16usize, 64, 240] {
        let mut raw = vec![0u8; slots * tt::SLOT];
        let mut words = Vec::with_capacity(slots);
        let mut frees = Vec::with_capacity(slots);
        let mut ranges = Vec::with_capacity(slots);
        for i in 0..slots {
            let w = [tt::VIEW_TAG, i as u32, (i as u32) << 2];
            raw[i * tt::SLOT..i * tt::SLOT + 4].copy_from_slice(&w[0].to_le_bytes());
            raw[i * tt::SLOT + 4..i * tt::SLOT + 8].copy_from_slice(&w[1].to_le_bytes());
            raw[i * tt::SLOT + 8..i * tt::SLOT + 12].copy_from_slice(&w[2].to_le_bytes());
            words.push(w);
            if i < 16 {
                frees.push((i as u32, table[i]));
            }
            ranges.push((0xf3_0000_0000 + i as u64 * 4096, 4096));
        }
        let mut live = tt::LiveTail::default();
        live.fill(&words, &frees, &ranges);
        let mut flat = tt::FlatTail::default();
        flat.fill(&words, &frees, &ranges);
        let ft: &[u32; tt::FREES_LEN] = table.as_slice().try_into().unwrap();
        let iters = (400_000 / slots as u64).clamp(4_000, 100_000);
        bench_3(
            &format!("taint_tail hit S={slots}"),
            iters,
            true,
            || live.verify(black_box(&raw), ft) as u64,
            || flat.verify_rust(black_box(&raw), ft) as u64,
            || flat.verify_blood(black_box(&raw), ft).expect("taken") as u64,
        );
    }
}
