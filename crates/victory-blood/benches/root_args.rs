//! Pinned P-core alternating-round benchmark for `blood/kernels/root_args.blood`:
//! compares **live Rust** vs **matched-algorithm safe Rust** vs **Blood** (latency + heap allocs).
//!
//! Run:
//!   `CARGO_BUILD_JOBS=2 cargo bench -p victory-blood --bench root_args`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_blood::root_args::{
    EXCLUDE_LEN, EXCLUDE_WAYS, ExcludeCache, RECENT_WAYS, ROOT_SLOTS, ROOT_WORDS, RecentProbe,
    addr_mask_raw, collect_masked_raw, recent_probe, recent_victim,
    write_gen_chunks_raw, write_gen_pages_raw,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

// SAFETY: forwards directly to `System`.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn pin_pcore() {
    #[cfg(target_os = "linux")]
    // SAFETY: zeroed cpu_set_t, pin to CPU 0 (first P-core).
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set);
    }
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

const TABLE_MASK: u64 = (1u64 << 35) - 1;

// --- 1. Live Rust & matched safe Rust for `table_store_recent::{get, victim}` ---

#[inline(never)]
fn live_recent_probe(keys: &[u64; 4], frames: &[u32; 4], key: u64, frame: u32) -> RecentProbe {
    let mut refilled = false;
    for (w, &k) in keys.iter().enumerate() {
        if k == key {
            return RecentProbe::Hit(w);
        } else if (k ^ key) & TABLE_MASK == 0 {
            refilled = true;
        }
    }
    let v = live_recent_victim(keys, frames, key, frame);
    if refilled { RecentProbe::Refilled(v) } else { RecentProbe::Absent(v) }
}

#[inline(never)]
fn live_recent_victim(keys: &[u64; 4], frames: &[u32; 4], key: u64, frame: u32) -> usize {
    let mut best = (0usize, 0u64);
    for (w, &k) in keys.iter().enumerate() {
        let score = if (k ^ key) & TABLE_MASK == 0 {
            return w;
        } else if k == 0 {
            u64::MAX
        } else {
            1 + u64::from(frame.wrapping_add(16).wrapping_sub(frames[w]))
        };
        if score > best.1 {
            best = (w, score);
        }
    }
    best.0
}

#[inline(never)]
fn matched_recent_probe(keys: &[u64; 4], frames: &[u32; 4], key: u64, frame: u32) -> RecentProbe {
    let mut hit_mask = 0u32;
    let mut refill_mask = 0u32;
    let mut empty_mask = 0u32;
    for (w, &k) in keys.iter().enumerate() {
        hit_mask |= u32::from(k == key) << w;
        refill_mask |= u32::from(((k ^ key) & TABLE_MASK) == 0) << w;
        empty_mask |= u32::from(k == 0) << w;
    }
    if hit_mask != 0 {
        return RecentProbe::Hit(hit_mask.trailing_zeros() as usize);
    }
    if refill_mask != 0 {
        return RecentProbe::Refilled(refill_mask.trailing_zeros() as usize);
    }
    if empty_mask != 0 {
        return RecentProbe::Absent(empty_mask.trailing_zeros() as usize);
    }
    let now = frame.wrapping_add(16);
    let a = [
        now.wrapping_sub(frames[0]),
        now.wrapping_sub(frames[1]),
        now.wrapping_sub(frames[2]),
        now.wrapping_sub(frames[3]),
    ];
    let mx = a[0].max(a[1]).max(a[2]).max(a[3]);
    let mut best_mask = 0u32;
    for (w, &val) in a.iter().enumerate() {
        best_mask |= u32::from(val == mx) << w;
    }
    RecentProbe::Absent(best_mask.trailing_zeros() as usize)
}

#[inline(never)]
fn matched_recent_victim(keys: &[u64; 4], frames: &[u32; 4], key: u64, frame: u32) -> usize {
    let mut refill_mask = 0u32;
    let mut empty_mask = 0u32;
    for (w, &k) in keys.iter().enumerate() {
        refill_mask |= u32::from(((k ^ key) & TABLE_MASK) == 0) << w;
        empty_mask |= u32::from(k == 0) << w;
    }
    if refill_mask != 0 {
        return refill_mask.trailing_zeros() as usize;
    }
    if empty_mask != 0 {
        return empty_mask.trailing_zeros() as usize;
    }
    let now = frame.wrapping_add(16);
    let a = [
        now.wrapping_sub(frames[0]),
        now.wrapping_sub(frames[1]),
        now.wrapping_sub(frames[2]),
        now.wrapping_sub(frames[3]),
    ];
    let mx = a[0].max(a[1]).max(a[2]).max(a[3]);
    let mut best_mask = 0u32;
    for (w, &val) in a.iter().enumerate() {
        best_mask |= u32::from(val == mx) << w;
    }
    best_mask.trailing_zeros() as usize
}

// --- 2. Live Rust (direct-mapped) & matched safe Rust (4-way SoA) for `exclude` ---

#[inline]
fn live_exclude_slot(p0: u64, p1: u64) -> usize {
    let h = p0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ p1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 58) as usize
}

#[inline(never)]
fn live_exclude_probe(dm: &[(u64, u64); 64], p0: u64, p1: u64) -> bool {
    dm[live_exclude_slot(p0, p1)] == (p0, p1)
}

#[inline(never)]
fn matched_exclude_probe(cache: &ExcludeCache, p0: u64, p1: u64) -> bool {
    let base = ExcludeCache::set_of(p0, p1) * EXCLUDE_WAYS;
    let mut m = 0u32;
    for w in 0..4 {
        m |= u32::from(cache.keys[base + w] == p0 && cache.keys[EXCLUDE_LEN + base + w] == p1) << w;
    }
    m != 0
}

// --- 3. Live Rust & matched safe Rust for `addr_mask` / `collect_masked` ---

#[inline(never)]
fn live_addr_mask(roots: &[u64; ROOT_WORDS]) -> u64 {
    let mut mask = 0u64;
    for slot in 0..ROOT_SLOTS {
        if roots[slot * 2] == 1 {
            mask |= 1u64 << slot;
        }
    }
    mask
}

#[inline(never)]
fn matched_addr_mask(roots: &[u64; ROOT_WORDS]) -> u64 {
    let mut mask = 0u64;
    let mut i = 0;
    while i < ROOT_SLOTS {
        let b0 = if roots[i * 2] == 1 { 1u64 << i } else { 0 };
        let b1 = if roots[(i + 1) * 2] == 1 { 1u64 << (i + 1) } else { 0 };
        let b2 = if roots[(i + 2) * 2] == 1 { 1u64 << (i + 2) } else { 0 };
        let b3 = if roots[(i + 3) * 2] == 1 { 1u64 << (i + 3) } else { 0 };
        mask |= (b0 | b1) | (b2 | b3);
        i += 4;
    }
    mask
}

#[inline(never)]
fn live_collect_masked_vec(roots: &[u64; ROOT_WORDS], mut mask: u64) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if roots[slot * 2] == 1 {
            out.push((slot as u32, roots[slot * 2 + 1]));
        }
    }
    out
}

#[inline(never)]
fn matched_collect_masked(
    roots: &[u64; ROOT_WORDS],
    mut mask: u64,
    out_slots: &mut [u32; ROOT_SLOTS],
    out_addrs: &mut [u64; ROOT_SLOTS],
) -> usize {
    let mut n = 0usize;
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if roots[slot * 2] == 1 {
            out_slots[n] = slot as u32;
            out_addrs[n] = roots[slot * 2 + 1];
            n += 1;
        }
    }
    n
}

// --- 4. Live Rust & matched safe Rust for `write_gen_mix` ---

#[inline(never)]
fn live_write_gen_mix(gens: &[AtomicU64], buckets_mask: u64, stride_u64: usize, first: u64, last: u64, mut acc: u64) -> u64 {
    for at in first..=last {
        let g = gens[(at & buckets_mask) as usize * stride_u64].load(Ordering::Acquire);
        acc = acc.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ g;
    }
    acc
}

fn measure<T>(iters: u64, mut f: impl FnMut(u64) -> T) -> (f64, u64, u64) {
    // Warm up
    for i in 0..1024u64 {
        black_box(f(i));
    }
    let a0 = ALLOC_COUNT.load(Ordering::Relaxed);
    let b0 = ALLOC_BYTES.load(Ordering::Relaxed);
    let t0 = Instant::now();
    for i in 0..iters {
        black_box(f(i));
    }
    let dt = t0.elapsed().as_nanos() as f64 / iters as f64;
    let ac = ALLOC_COUNT.load(Ordering::Relaxed) - a0;
    let ab = ALLOC_BYTES.load(Ordering::Relaxed) - b0;
    (dt, ac, ab)
}

fn report(name: &str, rounds: usize, iters: u64, mut live: impl FnMut(u64) -> u64, mut matched: impl FnMut(u64) -> u64, mut blood: impl FnMut(u64) -> u64) {
    let mut ls = Vec::with_capacity(rounds);
    let mut ms = Vec::with_capacity(rounds);
    let mut bs = Vec::with_capacity(rounds);
    let (mut la, mut ma, mut ba) = ((0, 0), (0, 0), (0, 0));
    for r in 0..rounds {
        match r % 3 {
            0 => {
                let (t, c, b) = measure(iters, &mut live); ls.push(t); la = (c, b);
                let (t, c, b) = measure(iters, &mut matched); ms.push(t); ma = (c, b);
                let (t, c, b) = measure(iters, &mut blood); bs.push(t); ba = (c, b);
            }
            1 => {
                let (t, c, b) = measure(iters, &mut matched); ms.push(t); ma = (c, b);
                let (t, c, b) = measure(iters, &mut blood); bs.push(t); ba = (c, b);
                let (t, c, b) = measure(iters, &mut live); ls.push(t); la = (c, b);
            }
            _ => {
                let (t, c, b) = measure(iters, &mut blood); bs.push(t); ba = (c, b);
                let (t, c, b) = measure(iters, &mut live); ls.push(t); la = (c, b);
                let (t, c, b) = measure(iters, &mut matched); ms.push(t); ma = (c, b);
            }
        }
    }
    ls.sort_by(f64::total_cmp);
    ms.sort_by(f64::total_cmp);
    bs.sort_by(f64::total_cmp);
    let med = |v: &[f64]| v[v.len() / 2];
    let (lm, mm, bm) = (med(&ls), med(&ms), med(&bs));
    println!(
        "{name:28} | live {lm:6.2} ns ({:5}a/{:7}B) | matched {mm:6.2} ns ({:5}a/{:7}B) | blood {bm:6.2} ns ({:5}a/{:7}B) | vs_live {:.2}x | vs_matched {:.2}x",
        la.0, la.1, ma.0, ma.1, ba.0, ba.1, lm / bm, mm / bm
    );
}

fn main() {
    pin_pcore();
    let rounds = 9;
    println!("victory-blood root_args benchmark (pinned P-core 0, median of {rounds} alternating rounds)");
    println!("avx2={} bmi1={} bmi2={}", std::arch::is_x86_feature_detected!("avx2"), std::arch::is_x86_feature_detected!("bmi1"), std::arch::is_x86_feature_detected!("bmi2"));

    let mut rng = 0xdead_beef_cafe_babeu64;
    // Build realistic recent probe sets (70% miss_new, 10% refill, 20% hit, mixed empty/full).
    const NSETS: usize = 256;
    let mut r_keys = vec![[0u64; RECENT_WAYS]; NSETS];
    let mut r_frames = vec![[0u32; RECENT_WAYS]; NSETS];
    let mut r_qkey = vec![0u64; NSETS];
    let mut r_qframe = vec![0u32; NSETS];
    for s in 0..NSETS {
        let frame = 1000 + (s as u32 % 17);
        r_qframe[s] = frame;
        for w in 0..RECENT_WAYS {
            let tbl = (xorshift(&mut rng) & TABLE_MASK) | 1;
            let fg = ((xorshift(&mut rng) & 0x1fff_ffff) | 1) << 35;
            r_keys[s][w] = tbl | fg;
            r_frames[s][w] = frame.wrapping_sub((xorshift(&mut rng) % 12) as u32);
        }
        match s % 10 {
            0 | 1 => r_qkey[s] = r_keys[s][s % 4],
            2 => {
                let tbl = r_keys[s][s % 4] & TABLE_MASK;
                let fg = ((xorshift(&mut rng) & 0x1fff_ffff) | 1) << 35;
                r_qkey[s] = tbl | fg;
            }
            _ => {
                if s % 10 == 3 {
                    r_keys[s][3] = 0;
                }
                let tbl = (xorshift(&mut rng) & TABLE_MASK) | 1;
                let fg = ((xorshift(&mut rng) & 0x1fff_ffff) | 1) << 35;
                r_qkey[s] = tbl | fg;
            }
        }
    }
    // Parity check.
    for s in 0..NSETS {
        let l = live_recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        let m = matched_recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        let b = recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        assert_eq!(l, m);
        assert_eq!(l, b);
        let lv = live_recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        let mv = matched_recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        let bv = recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]);
        assert_eq!(lv, mv);
        assert_eq!(lv, bv);
    }
    let pack_probe = |p: RecentProbe| match p {
        RecentProbe::Hit(w) => 4 | w as u64,
        RecentProbe::Refilled(w) => 8 | w as u64,
        RecentProbe::Absent(w) => w as u64,
    };
    let iters = 2_000_000u64;
    report(
        "recent_probe (mixed)",
        rounds,
        iters,
        |i| { let s = (i as usize) & (NSETS - 1); pack_probe(live_recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s])) },
        |i| { let s = (i as usize) & (NSETS - 1); pack_probe(matched_recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s])) },
        |i| { let s = (i as usize) & (NSETS - 1); pack_probe(recent_probe(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s])) },
    );
    report(
        "recent_victim (mixed)",
        rounds,
        iters,
        |i| { let s = (i as usize) & (NSETS - 1); live_recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]) as u64 },
        |i| { let s = (i as usize) & (NSETS - 1); matched_recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]) as u64 },
        |i| { let s = (i as usize) & (NSETS - 1); recent_victim(&r_keys[s], &r_frames[s], r_qkey[s], r_qframe[s]) as u64 },
    );

    // Exclude cache: 32 unique hot table pages inserted into both direct-mapped and 4-way SoA.
    let mut dm = [(u64::MAX, u64::MAX); EXCLUDE_LEN];
    let mut ec = ExcludeCache::new();
    let mut queries = [(0u64, 0u64); 64];
    for (i, q) in queries.iter_mut().enumerate().take(48) {
        let p0 = 0x10000 + (i as u64) * 3;
        let p1 = p0 + (i as u64 & 1);
        dm[live_exclude_slot(p0, p1)] = (p0, p1);
        ec.insert(p0, p1);
        *q = (p0, p1);
    }
    for (i, q) in queries.iter_mut().enumerate().skip(48) {
        *q = (0x99999 + i as u64, 0x99999 + i as u64 + 1);
    }
    report(
        "exclude_probe (48/64)",
        rounds,
        iters,
        |i| u64::from(live_exclude_probe(&dm, queries[(i as usize) & 63].0, queries[(i as usize) & 63].1)),
        |i| u64::from(matched_exclude_probe(&ec, queries[(i as usize) & 63].0, queries[(i as usize) & 63].1)),
        |i| u64::from(ec.probe(queries[(i as usize) & 63].0, queries[(i as usize) & 63].1)),
    );
    // Conflict-miss-aware exclude lookup (48 hot pages with real HashSet fallback).
    let mut seen_dm: std::collections::HashSet<(u64, u64)> = queries[..48].iter().copied().collect();
    let mut seen_4w: std::collections::HashSet<(u64, u64)> = queries[..48].iter().copied().collect();
    let mut seen_bl: std::collections::HashSet<(u64, u64)> = queries[..48].iter().copied().collect();
    let mut dm_c = dm;
    let mut ec_m = ec.clone();
    let mut ec_b = ec.clone();
    report(
        "exclude+seen (48 hot pages)",
        rounds,
        iters,
        |i| {
            let p = queries[(i as usize) % 48];
            let s = live_exclude_slot(p.0, p.1);
            if dm_c[s] == p { return 1; }
            let fresh = seen_dm.insert(p);
            dm_c[s] = p;
            u64::from(fresh)
        },
        |i| {
            let p = queries[(i as usize) % 48];
            if matched_exclude_probe(&ec_m, p.0, p.1) { return 1; }
            let fresh = seen_4w.insert(p);
            ec_m.insert(p.0, p.1);
            u64::from(fresh)
        },
        |i| {
            let p = queries[(i as usize) % 48];
            if ec_b.probe(p.0, p.1) { return 1; }
            let fresh = seen_bl.insert(p);
            ec_b.insert(p.0, p.1);
            u64::from(fresh)
        },
    );

    // Root mask & collect (12 active slots out of 64).
    let mut roots = [0u64; ROOT_WORDS];
    let mut active_mask = 0u64;
    for slot in [0usize, 1, 2, 3, 5, 7, 11, 14, 19, 25, 33, 47] {
        roots[slot * 2] = 1;
        roots[slot * 2 + 1] = 0x7000_0000 + (slot as u64) * 0x1000;
        active_mask |= 1u64 << slot;
    }
    for slot in [4usize, 6, 12] {
        roots[slot * 2] = 2; // Constants
    }
    assert_eq!(live_addr_mask(&roots), active_mask);
    assert_eq!(matched_addr_mask(&roots), active_mask);
    assert_eq!(unsafe { addr_mask_raw(roots.as_ptr()) }, active_mask);
    report(
        "addr_mask (64 slots)",
        rounds,
        iters,
        |_| live_addr_mask(&roots),
        |_| matched_addr_mask(&roots),
        |_| unsafe { addr_mask_raw(roots.as_ptr()) },
    );
    let mut out_sm = [0u32; ROOT_SLOTS];
    let mut out_am = [0u64; ROOT_SLOTS];
    let mut out_sb = [0u32; ROOT_SLOTS];
    let mut out_ab = [0u64; ROOT_SLOTS];
    let nm = matched_collect_masked(&roots, active_mask, &mut out_sm, &mut out_am);
    let nb = unsafe { collect_masked_raw(roots.as_ptr(), active_mask, out_sb.as_mut_ptr(), out_ab.as_mut_ptr()) };
    assert_eq!(nm, nb);
    assert_eq!(&out_sm[..nm], &out_sb[..nb]);
    assert_eq!(&out_am[..nm], &out_ab[..nb]);
    report(
        "collect_masked (12 active)",
        rounds,
        iters / 4,
        |_| live_collect_masked_vec(&roots, active_mask).len() as u64,
        |_| matched_collect_masked(&roots, active_mask, &mut out_sm, &mut out_am) as u64,
        |_| unsafe { collect_masked_raw(roots.as_ptr(), active_mask, out_sb.as_mut_ptr(), out_ab.as_mut_ptr()) } as u64,
    );

    // write_gen_mix (3 pages at 64B stride, and 33 chunks at 8B stride).
    let page_gens: Vec<AtomicU64> = (0..4096 * 8).map(|i| AtomicU64::new(i as u64 * 17 + 3)).collect();
    let chunk_gens: Vec<AtomicU64> = (0..65536).map(|i| AtomicU64::new(i as u64 * 31 + 7)).collect();
    assert_eq!(
        live_write_gen_mix(&page_gens, 4095, 8, 100, 102, 1),
        unsafe { write_gen_pages_raw(page_gens.as_ptr() as u64, 4095, 100, 102, 1) }
    );
    assert_eq!(
        live_write_gen_mix(&chunk_gens, 65535, 1, 200, 232, 1),
        unsafe { write_gen_chunks_raw(chunk_gens.as_ptr() as u64, 65535, 200, 232, 1) }
    );
    report(
        "write_gen_pages (3 pages)",
        rounds,
        iters,
        |i| live_write_gen_mix(&page_gens, 4095, 8, i & 4095, (i & 4095) + 2, 1),
        |i| live_write_gen_mix(&page_gens, 4095, 8, i & 4095, (i & 4095) + 2, 1),
        |i| unsafe { write_gen_pages_raw(page_gens.as_ptr() as u64, 4095, i & 4095, (i & 4095) + 2, 1) },
    );
    report(
        "write_gen_chunks (33 chks)",
        rounds,
        iters / 4,
        |i| live_write_gen_mix(&chunk_gens, 65535, 1, i & 65535, (i & 65535) + 32, 1),
        |i| live_write_gen_mix(&chunk_gens, 65535, 1, i & 65535, (i & 65535) + 32, 1),
        |i| unsafe { write_gen_chunks_raw(chunk_gens.as_ptr() as u64, 65535, i & 65535, (i & 65535) + 32, 1) },
    );
}
