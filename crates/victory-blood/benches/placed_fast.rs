#![feature(portable_simd)]
//! Pinned-core (core 0 on Linux), alternating-round 3-way benchmark for W6-17:
//! Live Rust vs Matched-algorithm Safe Rust vs Blood (`placed_fast`).
//!
//! Run: `taskset -c 0 cargo bench --locked -p victory-blood --bench placed_fast`

use std::hint::black_box;
use std::simd::cmp::SimdPartialEq;
use std::simd::u64x4;
#[cfg(not(target_os = "linux"))]
use std::time::Instant;

use victory_blood::heap_scan::SeenSlot;
use victory_blood::placed_fast as pf;

const ROUNDS: usize = 15;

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

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn bench_3(
    name: &str,
    iters: usize,
    mut f_live: impl FnMut() -> u64,
    mut f_match: impl FnMut() -> u64,
    mut f_blood: impl FnMut() -> u64,
) {
    let mut t_live = Vec::with_capacity(ROUNDS);
    let mut t_match = Vec::with_capacity(ROUNDS);
    let mut t_blood = Vec::with_capacity(ROUNDS);
    for _ in 0..3 { black_box(f_live()); black_box(f_match()); black_box(f_blood()); }
    for r in 0..ROUNDS {
        let order = match r % 3 { 0 => [0, 1, 2], 1 => [1, 2, 0], _ => [2, 0, 1] };
        for &which in &order {
            let t0 = now_ns();
            let mut acc = 0u64;
            match which {
                0 => { for _ in 0..iters { acc ^= f_live(); } t_live.push((now_ns() - t0) as f64 / iters as f64); }
                1 => { for _ in 0..iters { acc ^= f_match(); } t_match.push((now_ns() - t0) as f64 / iters as f64); }
                _ => { for _ in 0..iters { acc ^= f_blood(); } t_blood.push((now_ns() - t0) as f64 / iters as f64); }
            }
            black_box(acc);
        }
    }
    t_live.sort_by(f64::total_cmp);
    t_match.sort_by(f64::total_cmp);
    t_blood.sort_by(f64::total_cmp);
    let m_live = t_live[ROUNDS / 2];
    let m_match = t_match[ROUNDS / 2];
    let m_blood = t_blood[ROUNDS / 2];
    println!(
        "{:<28} | {:>9.1}ns | {:>9.1}ns | {:>9.1}ns | {:>7.2}x | {:>7.2}x",
        name,
        m_live,
        m_match,
        m_blood,
        m_live / m_blood,
        m_match / m_blood,
    );
}

fn rust_live_scan_masked(
    heap: &[u8],
    seen: &[SeenSlot],
    skip: &[u64],
    base_idx: usize,
    out: &mut Vec<pf::PfHeapJob>,
) -> usize {
    let mut high = 0usize;
    let mut cur = 0usize;
    let count = seen.len();
    while cur < count {
        let idx = base_idx + cur;
        let wi = idx >> 6;
        let bit = idx & 63;
        let take = (64 - bit).min(count - cur);
        let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << bit };
        let w = skip.get(wi).copied().unwrap_or(0) & mask;
        if w != mask {
            for rel in cur..cur + take {
                let s_idx = base_idx + rel;
                if ((w >> (s_idx & 63)) & 1) == 0 {
                    let p = unsafe { heap.as_ptr().add(rel * 32).cast::<[u32; 3]>().read_unaligned() };
                    if (p[0] | p[1] | p[2]) != 0 {
                        high = s_idx + 1;
                    }
                    let s = seen[rel];
                    if s.words != p || s.state == 0 {
                        out.push(pf::PfHeapJob { idx: s_idx as u32, w0: p[0], w1: p[1], w2: p[2] });
                    }
                }
            }
        }
        cur += take;
    }
    high
}

fn rust_matched_scan_masked(
    heap: &[u8],
    seen: &[SeenSlot],
    skip: &[u64],
    base_idx: usize,
    out: &mut Vec<pf::PfHeapJob>,
) -> usize {
    let mut high = 0usize;
    let mut cur = 0usize;
    let count = seen.len();
    while cur < count {
        let idx = base_idx + cur;
        let wi = idx >> 6;
        let bit = idx & 63;
        let take = (64 - bit).min(count - cur);
        let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << bit };
        let w = skip.get(wi).copied().unwrap_or(0) & mask;
        if w == mask {
            cur += take;
            continue;
        }
        let mut active = (!w) & mask;
        while active != 0 {
            let b = active.trailing_zeros() as usize;
            let rel = cur + (b - bit);
            let s_idx = base_idx + rel;
            let p = unsafe { heap.as_ptr().add(rel * 32).cast::<[u32; 3]>().read_unaligned() };
            if (p[0] | p[1] | p[2]) != 0 {
                high = high.max(s_idx + 1);
            }
            let s = seen[rel];
            if s.words != p || s.state == 0 {
                out.push(pf::PfHeapJob { idx: s_idx as u32, w0: p[0], w1: p[1], w2: p[2] });
            }
            active &= active - 1;
        }
        cur += take;
    }
    high
}

fn rust_live_merge(ranges: &mut Vec<(usize, usize)>) -> usize {
    ranges.retain(|&(a, b)| a < b);
    if ranges.len() <= 1 {
        return ranges.len();
    }
    ranges.sort_unstable_by_key(|&(a, b)| (a, b));
    let mut w = 0usize;
    for i in 1..ranges.len() {
        let (a, b) = ranges[i];
        if a <= ranges[w].1 {
            ranges[w].1 = ranges[w].1.max(b);
        } else {
            w += 1;
            ranges[w] = (a, b);
        }
    }
    ranges.truncate(w + 1);
    ranges.len()
}

fn rust_matched_merge(
    in_pairs: &[u64],
    count: usize,
    scratch: &mut [u64],
    counts: &mut [u32],
    out: &mut [u64],
) -> usize {
    let mut kept = 0usize;
    let mut sorted = true;
    let mut prev_lo = 0u64;
    let mut max_lo = 0u64;
    for i in 0..count {
        let lo = in_pairs[i * 2];
        let hi = in_pairs[i * 2 + 1];
        if lo < hi {
            if kept != 0 && lo < prev_lo {
                sorted = false;
            }
            max_lo = max_lo.max(lo);
            prev_lo = lo;
            out[kept * 2] = lo;
            out[kept * 2 + 1] = hi;
            kept += 1;
        }
    }
    if kept <= 1 {
        return kept;
    }
    if !sorted {
        counts.fill(0);
        for i in 0..kept {
            counts[(out[i * 2] & 2047) as usize] += 1;
        }
        let mut sum = 0u32;
        for c in counts.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for i in 0..kept {
            let lo = out[i * 2];
            let hi = out[i * 2 + 1];
            let b = (lo & 2047) as usize;
            let dst = counts[b] as usize;
            counts[b] += 1;
            scratch[dst * 2] = lo;
            scratch[dst * 2 + 1] = hi;
        }
        if max_lo >= 2048 {
            counts.fill(0);
            for i in 0..kept {
                counts[((scratch[i * 2] >> 11) & 2047) as usize] += 1;
            }
            let mut sum = 0u32;
            for c in counts.iter_mut() {
                let v = *c;
                *c = sum;
                sum += v;
            }
            for i in 0..kept {
                let lo = scratch[i * 2];
                let hi = scratch[i * 2 + 1];
                let b = ((lo >> 11) & 2047) as usize;
                let dst = counts[b] as usize;
                counts[b] += 1;
                out[dst * 2] = lo;
                out[dst * 2 + 1] = hi;
            }
        } else {
            out[..kept * 2].copy_from_slice(&scratch[..kept * 2]);
        }
    }
    let mut w = 0usize;
    let mut cur_lo = out[0];
    let mut cur_hi = out[1];
    for i in 1..kept {
        let lo = out[i * 2];
        let hi = out[i * 2 + 1];
        if lo <= cur_hi {
            cur_hi = cur_hi.max(hi);
        } else {
            out[w * 2] = cur_lo;
            out[w * 2 + 1] = cur_hi;
            w += 1;
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    out[w * 2] = cur_lo;
    out[w * 2 + 1] = cur_hi;
    w + 1
}

fn rust_find_nz_matched(words: &[u64], out: &mut [u32]) -> usize {
    let z = u64x4::splat(0);
    let mut n = 0usize;
    let mut i = 0usize;
    while i + 8 <= words.len() {
        let v0 = u64x4::from_slice(&words[i..i + 4]);
        let v1 = u64x4::from_slice(&words[i + 4..i + 8]);
        if (v0 | v1).simd_ne(z).any() {
            let mut m0 = v0.simd_ne(z).to_bitmask();
            while m0 != 0 {
                let l = m0.trailing_zeros() as usize;
                out[n] = (i + l) as u32;
                n += 1;
                m0 &= m0 - 1;
            }
            let mut m1 = v1.simd_ne(z).to_bitmask();
            while m1 != 0 {
                let l = m1.trailing_zeros() as usize;
                out[n] = (i + 4 + l) as u32;
                n += 1;
                m1 &= m1 - 1;
            }
        }
        i += 8;
    }
    while i < words.len() {
        if words[i] != 0 {
            out[n] = i as u32;
            n += 1;
        }
        i += 1;
    }
    n
}

fn main() {
    pin_core0();
    assert!(pf::supported(), "CPU must support AVX2+BMI1+BMI2");
    println!(
        "\n=== W6-17 placed_fast 3-way pinned-core benchmark ({ROUNDS} alternating rounds, median) ==="
    );
    println!(
        "{:<28} | {:>11} | {:>11} | {:>11} | {:>8} | {:>8}",
        "kernel", "Rust live", "Rust match", "Blood AVX2", "vs live", "vs match"
    );
    println!("{}", "-".repeat(92));

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;

    // 1. heap_scan_32_avx2 vs heap_scan.blood (SSE) vs live Rust (2048 slots)
    {
        let count = 2048usize;
        let mut heap = vec![0u8; count * 32];
        let mut seen = vec![SeenSlot { words: [0; 3], state: 1, _pad: [0; 3] }; count];
        for i in 0..count {
            let w = [0x4549_5676u32, (i as u32).wrapping_mul(2654435761), 0x8000_0001];
            heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
            heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
            heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
            seen[i].words = w;
            if i % 200 == 17 {
                seen[i].words[1] ^= 1;
            }
        }
        let mut s_jobs = [victory_blood::heap_scan::HeapJob::default(); 256];
        let mut p_jobs = [pf::PfHeapJob::default(); 256];
        let mut r_jobs = Vec::with_capacity(64);
        bench_3(
            "heap_scan_32 2k 0.5% dirty",
            2000,
            || {
                r_jobs.clear();
                rust_live_scan_masked(black_box(&heap), black_box(&seen), &[], 0, &mut r_jobs) as u64
                    ^ r_jobs.len() as u64
            },
            || {
                let (_, n, h, _) = victory_blood::heap_scan::scan_32_chunk(
                    black_box(&heap),
                    black_box(&seen),
                    0,
                    &mut s_jobs,
                )
                .unwrap();
                h as u64 ^ n as u64
            },
            || {
                let (_, n, h, _) = pf::heap_scan_32_avx2_chunk(
                    black_box(&heap),
                    black_box(&seen),
                    0,
                    &mut p_jobs,
                )
                .unwrap();
                h as u64 ^ n as u64
            },
        );
    }

    // 2. heap_scan_32_masked (partial transient blocks: 2048 slots)
    {
        let count = 2048usize;
        let mut heap = vec![0u8; count * 32];
        let mut seen = vec![SeenSlot { words: [0; 3], state: 1, _pad: [0; 3] }; count];
        let skip: Vec<u64> = (0..count / 64)
            .map(|w| match w % 4 {
                0 => 0,
                1 => u64::MAX,
                _ => 0x0f0f_f0f0_5555_aaaa,
            })
            .collect();
        for i in 0..count {
            let w = [0x4549_5676u32, (i as u32).wrapping_mul(2654435761), 0x8000_0001];
            heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
            heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
            heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
            seen[i].words = w;
            if i % 199 == 7 {
                seen[i].words[1] ^= 1;
            }
        }
        let mut r_jobs0 = Vec::with_capacity(64);
        let mut r_jobs1 = Vec::with_capacity(64);
        let mut p_jobs = [pf::PfHeapJob::default(); 256];
        bench_3(
            "heap_scan_masked 2k mixed",
            2000,
            || {
                r_jobs0.clear();
                rust_live_scan_masked(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut r_jobs0) as u64
                    ^ r_jobs0.len() as u64
            },
            || {
                r_jobs1.clear();
                rust_matched_scan_masked(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut r_jobs1) as u64
                    ^ r_jobs1.len() as u64
            },
            || {
                let (_, n, h, _) = pf::heap_scan_32_masked_chunk(
                    black_box(&heap),
                    black_box(&seen),
                    black_box(&skip),
                    0,
                    &mut p_jobs,
                )
                .unwrap();
                h as u64 ^ n as u64
            },
        );
    }

    // 3. merge_ranges (unsorted 128, 1024, 4096 ranges — includes end-to-end Vec<(usize, usize)> copy)
    for &n in &[128usize, 1024, 4096] {
        let mut pairs = Vec::with_capacity(n * 2);
        let mut tup = Vec::with_capacity(n);
        for _ in 0..n {
            let lo = next(&mut rng) % 100_000;
            let hi = lo + 1 + (next(&mut rng) % 32);
            pairs.push(lo);
            pairs.push(hi);
            tup.push((lo as usize, hi as usize));
        }
        let mut scratch0 = vec![0u64; n * 2];
        let mut counts0 = vec![0u32; pf::PF_RADIX_BUCKETS];
        let mut out0 = vec![0u64; n * 2];
        let mut tmp0 = tup.clone();
        let mut tmp1 = tup.clone();
        bench_3(
            &format!("merge_ranges {n} unsorted"),
            (200_000 / n).max(50),
            || { tmp0.clear(); tmp0.extend_from_slice(&tup); rust_live_merge(&mut tmp0) as u64 },
            || rust_matched_merge(black_box(&pairs), n, &mut scratch0, &mut counts0, &mut out0) as u64,
            || { tmp1.clear(); tmp1.extend_from_slice(&tup); pf::merge_ranges_usize(&mut tmp1); tmp1.len() as u64 },
        );
    }

    // 4. find_nz_u64 (residency::drain_wanted 152 KiB = 19,456 u64s)
    {
        let n = 19_456usize;
        let mut words = vec![0u64; n];
        for i in (0..n).step_by(311) {
            words[i] = 1u64 << (i & 63);
        }
        let mut out0 = vec![0u32; n];
        let mut out1 = vec![0u32; n];
        let mut out2 = vec![0u32; n];
        bench_3(
            "find_nz_u64 152KiB sparse",
            2000,
            || {
                let mut k = 0usize;
                for (i, &w) in black_box(&words).iter().enumerate() {
                    if w != 0 {
                        out0[k] = i as u32;
                        k += 1;
                    }
                }
                k as u64
            },
            || rust_find_nz_matched(black_box(&words), &mut out1) as u64,
            || pf::find_nz_u64(black_box(&words), &mut out2).unwrap() as u64,
        );
    }

    // 5. fill_page_bdas (256 pages = 16 MiB texture)
    {
        let n = 256usize;
        let base = 0x10_0000_0000u64;
        let mut out0 = vec![0u64; n];
        let mut out1 = vec![0u64; n];
        let mut out2 = vec![0u64; n];
        bench_3(
            "fill_page_bdas 256 (16MiB)",
            20_000,
            || {
                for (i, v) in out0.iter_mut().enumerate() {
                    *v = base + (i as u64) * 65536;
                }
                black_box(out0[n - 1])
            },
            || {
                let step4 = u64x4::splat(65536 * 4);
                let mut v = u64x4::from_array([base, base + 65536, base + 131072, base + 196608]);
                for i in (0..n).step_by(4) {
                    v.copy_to_slice(&mut out1[i..i + 4]);
                    v += step4;
                }
                black_box(out1[n - 1])
            },
            || {
                pf::fill_page_bdas(black_box(base), n, &mut out2);
                black_box(out2[n - 1])
            },
        );
    }

    // 6. overlap_scan (made.rs bucket = 256 entries)
    {
        let n = 256usize;
        let mut entries = Vec::with_capacity(n * 3);
        for i in 0..n {
            let s = next(&mut rng) % 4_000_000;
            let e = s + 4096 + (next(&mut rng) % 65536);
            entries.extend_from_slice(&[0x7000_0000 + i as u64, s, e]);
        }
        let mut out0 = vec![0u64; n];
        let mut out1 = vec![0u64; n];
        let mut out2 = vec![0u64; n];
        bench_3(
            "overlap_scan 256 entries",
            10_000,
            || {
                let mut k = 0usize;
                for c in black_box(&entries).chunks_exact(3) {
                    if c[1] < 2_500_000 && 2_000_000 < c[2] {
                        out0[k] = c[0];
                        k += 1;
                    }
                }
                k as u64
            },
            || {
                let mut k = 0usize;
                let mut i = 0usize;
                while i + 4 <= n {
                    let b = i * 3;
                    let h0 = entries[b + 1] < 2_500_000 && 2_000_000 < entries[b + 2];
                    let h1 = entries[b + 4] < 2_500_000 && 2_000_000 < entries[b + 5];
                    let h2 = entries[b + 7] < 2_500_000 && 2_000_000 < entries[b + 8];
                    let h3 = entries[b + 10] < 2_500_000 && 2_000_000 < entries[b + 11];
                    if h0 || h1 || h2 || h3 {
                        if h0 { out1[k] = entries[b]; k += 1; }
                        if h1 { out1[k] = entries[b + 3]; k += 1; }
                        if h2 { out1[k] = entries[b + 6]; k += 1; }
                        if h3 { out1[k] = entries[b + 9]; k += 1; }
                    }
                    i += 4;
                }
                k as u64
            },
            || pf::overlap_scan(black_box(&entries), n, 2_000_000, 2_500_000, &mut out2).unwrap() as u64,
        );
    }

    // 7. content_hash (target/prep.rs::hash_of 4 MiB vs Blood content_hash::hash)
    {
        let n = 4usize << 20;
        let buf: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(31) ^ (i >> 11)) as u8).collect();
        bench_3(
            "content_hash 4MiB (prep)",
            20,
            || xxhash_rust::xxh3::xxh3_64(black_box(&buf)),
            || xxhash_rust::xxh3::xxh3_64(black_box(&buf)),
            || victory_blood::content_hash::hash(black_box(&buf)),
        );
    }
}
