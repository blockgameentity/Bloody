//! Head-to-head benchmark: Blood v0.0.25 AVX2 `u64x4` `taint_scan` vs live Rust AoS (`Entry`)
//! vs matched safe Rust SoA (`u64` scalar & 4-wide auto-vec) vs Blood `EytzRanges::overlaps_one`.
//!
//! Run: `scripts/shell cargo bench -j 4 -p victory-blood --bench taint_scan`

use std::hint::black_box;
use std::time::Instant;
use victory_blood::range_scan::EytzRanges;
use victory_blood::taint_scan;

/// Exact replica of `crates/victory-gpu/src/taint/index.rs::Entry` (48 B AoS).
#[allow(dead_code)]
struct Entry {
    seq: u32,
    start: u64,
    end: u64,
    producer: String,
}

#[inline(never)]
fn live_aos_1(entries: &[Entry], s0: u64, e0: u64) -> Option<usize> {
    if s0 >= e0 {
        return None;
    }
    entries.iter().position(|e| s0 < e.end && e.start < e0)
}

#[inline(never)]
fn live_aos_2(entries: &[Entry], s0: u64, e0: u64, s1: u64, e1: u64) -> Option<usize> {
    let spans = [(s0, e0), (s1, e1)];
    entries
        .iter()
        .position(|e| spans.iter().any(|&(s, en)| s < en && s < e.end && e.start < en))
}

#[inline(never)]
fn rust_soa_scalar_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    if s0 >= e0 {
        return None;
    }
    let n = starts.len().min(ends.len());
    (0..n).find(|&i| starts[i] < e0 && s0 < ends[i])
}

#[inline(never)]
fn rust_soa_scalar_2(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    let n = starts.len().min(ends.len());
    let v0 = s0 < e0;
    let v1 = s1 < e1;
    if !v0 && !v1 {
        return None;
    }
    (0..n).find(|&i| {
        let st = starts[i];
        let en = ends[i];
        (v0 && st < e0 && s0 < en) || (v1 && st < e1 && s1 < en)
    })
}

#[inline(never)]
fn rust_soa_4wide_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    if s0 >= e0 {
        return None;
    }
    let n = starts.len().min(ends.len());
    let sc = starts[..n].chunks_exact(4);
    let ec = ends[..n].chunks_exact(4);
    let mut i = 0;
    for (s, e) in sc.zip(ec) {
        let m0 = (s[0] < e0) & (s0 < e[0]);
        let m1 = (s[1] < e0) & (s0 < e[1]);
        let m2 = (s[2] < e0) & (s0 < e[2]);
        let m3 = (s[3] < e0) & (s0 < e[3]);
        if m0 | m1 | m2 | m3 {
            let mask = (m0 as u32) | ((m1 as u32) << 1) | ((m2 as u32) << 2) | ((m3 as u32) << 3);
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 4;
    }
    for j in i..n {
        if starts[j] < e0 && s0 < ends[j] {
            return Some(j);
        }
    }
    None
}

#[inline(never)]
fn rust_soa_4wide_2(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    let n = starts.len().min(ends.len());
    let (a0, b0, a1, b1) = if s0 >= e0 {
        if s1 >= e1 {
            return None;
        }
        (s1, e1, s1, e1)
    } else if s1 >= e1 {
        (s0, e0, s0, e0)
    } else {
        (s0, e0, s1, e1)
    };
    let sc = starts[..n].chunks_exact(4);
    let ec = ends[..n].chunks_exact(4);
    let mut i = 0;
    for (s, e) in sc.zip(ec) {
        let m0 = ((s[0] < b0) & (a0 < e[0])) | ((s[0] < b1) & (a1 < e[0]));
        let m1 = ((s[1] < b0) & (a0 < e[1])) | ((s[1] < b1) & (a1 < e[1]));
        let m2 = ((s[2] < b0) & (a0 < e[2])) | ((s[2] < b1) & (a1 < e[2]));
        let m3 = ((s[3] < b0) & (a0 < e[3])) | ((s[3] < b1) & (a1 < e[3]));
        if m0 | m1 | m2 | m3 {
            let mask = (m0 as u32) | ((m1 as u32) << 1) | ((m2 as u32) << 2) | ((m3 as u32) << 3);
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 4;
    }
    for j in i..n {
        let st = starts[j];
        let en = ends[j];
        if (st < b0 && a0 < en) || (st < b1 && a1 < en) {
            return Some(j);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_avx2_1_inner(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = starts.len().min(ends.len());
    if n == 0 || s0 >= e0 {
        return None;
    }
    let sign = _mm256_set1_epi64x(i64::MIN);
    let vs0 = _mm256_xor_si256(_mm256_set1_epi64x(s0 as i64), sign);
    let ve0 = _mm256_xor_si256(_mm256_set1_epi64x(e0 as i64), sign);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= starts.len().min(ends.len())`.
        let (vs, ve) = unsafe {
            (
                _mm256_xor_si256(_mm256_loadu_si256(starts.as_ptr().add(i).cast()), sign),
                _mm256_xor_si256(_mm256_loadu_si256(ends.as_ptr().add(i).cast()), sign),
            )
        };
        let c0 = _mm256_cmpgt_epi64(ve0, vs);
        let c1 = _mm256_cmpgt_epi64(ve, vs0);
        let mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(c0, c1))) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 4;
    }
    while i < n {
        if starts[i] < e0 && s0 < ends[i] {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn rust_avx2_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: benchmark host is x86-64 with AVX2 (same target Blood compiles for).
        unsafe { rust_avx2_1_inner(starts, ends, s0, e0) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        rust_soa_scalar_1(starts, ends, s0, e0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rust_avx2_2_inner(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = starts.len().min(ends.len());
    if n == 0 {
        return None;
    }
    let (a0, b0, a1, b1) = if s0 >= e0 {
        if s1 >= e1 {
            return None;
        }
        (s1, e1, s1, e1)
    } else if s1 >= e1 {
        (s0, e0, s0, e0)
    } else {
        (s0, e0, s1, e1)
    };
    let sign = _mm256_set1_epi64x(i64::MIN);
    let vs0 = _mm256_xor_si256(_mm256_set1_epi64x(a0 as i64), sign);
    let ve0 = _mm256_xor_si256(_mm256_set1_epi64x(b0 as i64), sign);
    let vs1 = _mm256_xor_si256(_mm256_set1_epi64x(a1 as i64), sign);
    let ve1 = _mm256_xor_si256(_mm256_set1_epi64x(b1 as i64), sign);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= starts.len().min(ends.len())`.
        let (vs, ve) = unsafe {
            (
                _mm256_xor_si256(_mm256_loadu_si256(starts.as_ptr().add(i).cast()), sign),
                _mm256_xor_si256(_mm256_loadu_si256(ends.as_ptr().add(i).cast()), sign),
            )
        };
        let h0 = _mm256_and_si256(_mm256_cmpgt_epi64(ve0, vs), _mm256_cmpgt_epi64(ve, vs0));
        let h1 = _mm256_and_si256(_mm256_cmpgt_epi64(ve1, vs), _mm256_cmpgt_epi64(ve, vs1));
        let mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(h0, h1))) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 4;
    }
    while i < n {
        let st = starts[i];
        let en = ends[i];
        if (st < b0 && a0 < en) || (st < b1 && a1 < en) {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn rust_avx2_2(
    starts: &[u64],
    ends: &[u64],
    s0: u64,
    e0: u64,
    s1: u64,
    e1: u64,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { rust_avx2_2_inner(starts, ends, s0, e0, s1, e1) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        rust_soa_scalar_2(starts, ends, s0, e0, s1, e1)
    }
}

fn build_merged_eytz(starts: &[u64], ends: &[u64]) -> EytzRanges {
    let mut spans: Vec<(u64, u64)> = starts.iter().copied().zip(ends.iter().copied()).collect();
    spans.sort_unstable_by_key(|s| s.0);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
            continue;
        }
        merged.push((lo, hi));
    }
    EytzRanges::from_sorted_spans(&merged)
}

fn make_data(n: usize) -> (Vec<Entry>, Vec<u64>, Vec<u64>) {
    let mut entries = Vec::with_capacity(n);
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    // Title-like 48-bit GPU addresses spaced by 1 MiB, with occasional overlap-free gaps.
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let base = 0xf3_0000_0000u64 + (i as u64) * 0x10_0000;
        let len = 0x1000 + (x & 0x3_f000);
        let end = base + len;
        entries.push(Entry {
            seq: i as u32,
            start: base,
            end,
            producer: format!("cs_producer_{i:04}"),
        });
        starts.push(base);
        ends.push(end);
    }
    // Shuffle entries deterministically to match real frame insertion order across buffer pools.
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = (x as usize) % (i + 1);
        entries.swap(i, j);
        entries[i].seq = i as u32;
        entries[j].seq = j as u32;
        starts.swap(i, j);
        ends.swap(i, j);
    }
    (entries, starts, ends)
}

fn bench_ns(iters: usize, mut f: impl FnMut() -> Option<usize>) -> (f64, usize) {
    let mut acc = 0usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        acc = acc.wrapping_add(black_box(f()).unwrap_or(usize::MAX) & 0xff);
    }
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    (ns, black_box(acc))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    const ROUNDS: usize = 15;
    let sizes = [4usize, 16, 64, 256, 1024, 4096];

    println!("=== 1-SPAN OVERLAP (ns/call, median of {ROUNDS} rounds) ===");
    println!(
        "{:>5} {:>5} | {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "N", "case", "liveAoS", "rustScal", "rust4w", "rustAVX2", "blood4w", "blood8w", "eytzNeg", "B/AoS", "B/AVX2"
    );
    for &n in &sizes {
        let (entries, starts, ends) = make_data(n);
        let eytz = build_merged_eytz(&starts, &ends);
        let iters = (400_000 / n.max(1)).clamp(4_000, 100_000);
        let mid = n / 2;
        let cases = [
            ("HIT", starts[mid] + 16, ends[mid].min(starts[mid] + 64)),
            ("MISS", 0xf3_0008_0000u64, 0xf3_0008_1000u64),
        ];
        for (name, s0, e0) in cases {
            let want = live_aos_1(&entries, s0, e0);
            assert_eq!(rust_soa_scalar_1(&starts, &ends, s0, e0), want);
            assert_eq!(rust_soa_4wide_1(&starts, &ends, s0, e0), want);
            assert_eq!(rust_avx2_1(&starts, &ends, s0, e0), want);
            assert_eq!(taint_scan::overlap_1(&starts, &ends, s0, e0), want);
            assert_eq!(taint_scan::overlap_1_x2(&starts, &ends, s0, e0), want);
            assert_eq!(eytz.overlaps_one(s0, e0), want.is_some());

            let mut t = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for r in 0..ROUNDS {
                for step in 0..7 {
                    let arm = (r + step) % 7;
                    let (ns, _) = match arm {
                        0 => bench_ns(iters, || live_aos_1(&entries, black_box(s0), black_box(e0))),
                        1 => bench_ns(iters, || rust_soa_scalar_1(&starts, &ends, black_box(s0), black_box(e0))),
                        2 => bench_ns(iters, || rust_soa_4wide_1(&starts, &ends, black_box(s0), black_box(e0))),
                        3 => bench_ns(iters, || rust_avx2_1(&starts, &ends, black_box(s0), black_box(e0))),
                        4 => bench_ns(iters, || taint_scan::overlap_1(&starts, &ends, black_box(s0), black_box(e0))),
                        5 => bench_ns(iters, || taint_scan::overlap_1_x2(&starts, &ends, black_box(s0), black_box(e0))),
                        _ => bench_ns(iters, || {
                            if eytz.overlaps_one(black_box(s0), black_box(e0)) {
                                taint_scan::overlap_1(&starts, &ends, black_box(s0), black_box(e0))
                            } else {
                                None
                            }
                        }),
                    };
                    t[arm].push(ns);
                }
            }
            let [aos, rsc, r4w, ravx, b4w, b8w, ey] = t.map(median);
            let best_b = b4w.min(b8w);
            println!(
                "{n:>5} {name:>5} | {aos:>8.2} {rsc:>9.2} {r4w:>9.2} {ravx:>9.2} {b4w:>9.2} {b8w:>9.2} {ey:>9.2} | {:>6.2}x {:>6.2}x",
                aos / best_b,
                ravx / best_b,
            );
        }
    }

    println!();
    println!("=== 2-SPAN OVERLAP (ns/call, median of {ROUNDS} rounds) ===");
    println!(
        "{:>5} {:>5} | {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "N", "case", "liveAoS", "rustScal", "rust4w", "rustAVX2", "blood4w", "blood8w", "eytzNeg", "B/AoS", "B/AVX2"
    );
    for &n in &sizes {
        let (entries, starts, ends) = make_data(n);
        let eytz = build_merged_eytz(&starts, &ends);
        let iters = (400_000 / n.max(1)).clamp(4_000, 100_000);
        let mid = n / 2;
        let cases = [
            (
                "HIT",
                0xf3_0008_0000u64,
                0xf3_0008_1000u64,
                starts[mid] + 16,
                ends[mid].min(starts[mid] + 64),
            ),
            (
                "MISS",
                0xf3_0008_0000u64,
                0xf3_0008_1000u64,
                0xf3_0018_0000u64,
                0xf3_0018_0004u64,
            ),
        ];
        for (name, s0, e0, s1, e1) in cases {
            let want = live_aos_2(&entries, s0, e0, s1, e1);
            assert_eq!(rust_soa_scalar_2(&starts, &ends, s0, e0, s1, e1), want);
            assert_eq!(rust_soa_4wide_2(&starts, &ends, s0, e0, s1, e1), want);
            assert_eq!(rust_avx2_2(&starts, &ends, s0, e0, s1, e1), want);
            assert_eq!(taint_scan::overlap_2(&starts, &ends, s0, e0, s1, e1), want);
            assert_eq!(taint_scan::overlap_2_x2(&starts, &ends, s0, e0, s1, e1), want);

            let mut t = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for r in 0..ROUNDS {
                for step in 0..7 {
                    let arm = (r + step) % 7;
                    let (ns, _) = match arm {
                        0 => bench_ns(iters, || {
                            live_aos_2(&entries, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        1 => bench_ns(iters, || {
                            rust_soa_scalar_2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        2 => bench_ns(iters, || {
                            rust_soa_4wide_2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        3 => bench_ns(iters, || {
                            rust_avx2_2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        4 => bench_ns(iters, || {
                            taint_scan::overlap_2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        5 => bench_ns(iters, || {
                            taint_scan::overlap_2_x2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                        }),
                        _ => bench_ns(iters, || {
                            if eytz.overlaps_one(black_box(s0), black_box(e0))
                                || eytz.overlaps_one(black_box(s1), black_box(e1))
                            {
                                taint_scan::overlap_2(&starts, &ends, black_box(s0), black_box(e0), black_box(s1), black_box(e1))
                            } else {
                                None
                            }
                        }),
                    };
                    t[arm].push(ns);
                }
            }
            let [aos, rsc, r4w, ravx, b4w, b8w, ey] = t.map(median);
            let best_b = b4w.min(b8w);
            println!(
                "{n:>5} {name:>5} | {aos:>8.2} {rsc:>9.2} {r4w:>9.2} {ravx:>9.2} {b4w:>9.2} {b8w:>9.2} {ey:>9.2} | {:>6.2}x {:>6.2}x",
                aos / best_b,
                ravx / best_b,
            );
        }
    }

    println!();
    println!("=== EYTZ BUILD COST (us/build, median of {ROUNDS} rounds) ===");
    for &n in &[64usize, 256, 1024, 4096] {
        let (_, starts, ends) = make_data(n);
        let mut ts = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let t0 = Instant::now();
            let e = build_merged_eytz(&starts, &ends);
            black_box(&e);
            ts.push(t0.elapsed().as_nanos() as f64 / 1e3);
        }
        println!("N={n:>4}: {:.2} us", median(ts));
    }
}
