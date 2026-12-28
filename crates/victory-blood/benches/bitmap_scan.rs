//! Head-to-head benchmark: Blood v0.0.25 AVX2 `u32x8` `bitmap_scan` vs matched sparse Rust
//! vs live `victory_devmem::bitmap::decode` algorithm (`HashMap` + `HashSet`).
//!
//! Covers a 512 KiB bitmap (`131,072` `u32` words = `4,194,304` bits) at 0.1%, 1%, 5%, 25%, 100% dirty.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

const BITS_LOG2: u32 = 22;
const BITS: u64 = 1 << BITS_LOG2;
const WORDS: usize = (BITS / 32) as usize;
const GRANULE_SHIFT: u32 = 16;

#[derive(Clone, Copy)]
struct Window {
    va: u64,
    device: u64,
    len: u64,
}

#[derive(Default, PartialEq, Eq, Debug)]
struct Decoded {
    written: Vec<(u64, u64)>,
    ambiguous: u64,
    set_bits: u64,
    orphan_bits: u64,
}

#[inline(always)]
fn index(device_addr: u64) -> u32 {
    ((device_addr >> GRANULE_SHIFT) & (BITS - 1)) as u32
}

fn make_bitmap(density_permille: u32) -> Vec<u32> {
    let mut words = vec![0u32; WORDS];
    if density_permille >= 1000 {
        words.fill(u32::MAX);
        return words;
    }
    let total_bits = BITS as usize;
    let target = (total_bits as u64 * u64::from(density_permille) / 1000) as usize;
    // Deterministic xorshift64 spread across the full 512 KiB bitmap.
    let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(density_permille);
    let mut set = 0usize;
    while set < target {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bit = (x as usize) & (total_bits - 1);
        let w = &mut words[bit >> 5];
        let m = 1u32 << (bit & 31);
        if (*w & m) == 0 {
            *w |= m;
            set += 1;
        }
    }
    words
}

/// Exact replica of `crates/victory-devmem/src/bitmap.rs::decode` (live Rust baseline).
fn live_rust_decode(words: &[u32], windows: &[Window]) -> Decoded {
    let mut out = Decoded {
        set_bits: words.iter().map(|w| u64::from(w.count_ones())).sum(),
        ..Decoded::default()
    };
    let mut owners: HashMap<u32, u32> = HashMap::new();
    let mut explained = 0u64;
    let mut seen = HashSet::new();
    for w in windows {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        for g in first..=last {
            *owners.entry(index(g << GRANULE_SHIFT)).or_insert(0) += 1;
        }
    }
    for w in windows {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        for g in first..=last {
            let i = index(g << GRANULE_SHIFT);
            let set = words[(i >> 5) as usize] >> (i & 31) & 1 == 1;
            if owners[&i] > 1 {
                out.ambiguous += 1;
                continue;
            }
            if set {
                if seen.insert(i) {
                    explained += 1;
                }
                let dev_lo = (g << GRANULE_SHIFT).max(w.device);
                let dev_hi = ((g + 1) << GRANULE_SHIFT).min(w.device + w.len);
                let va = w.va + (dev_lo - w.device);
                out.written.push((va, dev_hi - dev_lo));
            }
        }
    }
    out.orphan_bits = out.set_bits.saturating_sub(explained);
    out
}

/// Matched safe Rust sparse scanner: 32-word / 8-word nonzero skip + `count_ones` + `trailing_zeros`.
fn rust_sparse_scan_indices(words: &[u32], out_idx: &mut [u32]) -> Option<(u64, usize)> {
    let mut pop = 0u64;
    let mut emitted = 0usize;
    let cap = out_idx.len();
    let (chunks, rem) = words.as_chunks::<32>();
    let mut base = 0usize;
    for c32 in chunks {
        let mut any = 0u32;
        for &w in c32 {
            any |= w;
        }
        if any != 0 {
            for (g8, c8) in c32.as_chunks::<8>().0.iter().enumerate() {
                let mut m = 0u32;
                for (l, &w) in c8.iter().enumerate() {
                    if w != 0 {
                        m |= 1u32 << l;
                    }
                }
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    let wi = base + g8 * 8 + l;
                    let mut w = c8[l];
                    let p = u64::from(w.count_ones());
                    pop += p;
                    if emitted + p as usize > cap {
                        return None;
                    }
                    let bbase = (wi as u32) << 5;
                    while w != 0 {
                        let b = w.trailing_zeros();
                        out_idx[emitted] = bbase | b;
                        emitted += 1;
                        w &= w - 1;
                    }
                    m &= m - 1;
                }
            }
        }
        base += 32;
    }
    for (k, &w0) in rem.iter().enumerate() {
        if w0 != 0 {
            let mut w = w0;
            let p = u64::from(w.count_ones());
            pop += p;
            if emitted + p as usize > cap {
                return None;
            }
            let bbase = ((base + k) as u32) << 5;
            while w != 0 {
                let b = w.trailing_zeros();
                out_idx[emitted] = bbase | b;
                emitted += 1;
                w &= w - 1;
            }
        }
    }
    Some((pop, emitted))
}

/// Matched safe Rust nonzero-word scanner (no bit expansion).
fn rust_sparse_scan_nz_words(words: &[u32], out_words: &mut [u32]) -> Option<(u64, usize)> {
    let mut pop = 0u64;
    let mut emitted = 0usize;
    let cap = out_words.len();
    let (chunks, rem) = words.as_chunks::<32>();
    let mut base = 0usize;
    for c32 in chunks {
        let mut any = 0u32;
        for &w in c32 {
            any |= w;
        }
        if any != 0 {
            for (k, &w) in c32.iter().enumerate() {
                if w != 0 {
                    if emitted >= cap {
                        return None;
                    }
                    pop += u64::from(w.count_ones());
                    out_words[emitted] = (base + k) as u32;
                    emitted += 1;
                }
            }
        }
        base += 32;
    }
    for (k, &w) in rem.iter().enumerate() {
        if w != 0 {
            if emitted >= cap {
                return None;
            }
            pop += u64::from(w.count_ones());
            out_words[emitted] = (base + k) as u32;
            emitted += 1;
        }
    }
    Some((pop, emitted))
}

/// Matched AVX2+POPCNT+BMI1 Rust nonzero-word scanner (`#[target_feature]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1")]
unsafe fn rust_avx2_scan_nz_words(words: &[u32], out_words: &mut [u32]) -> Option<(u64, usize)> {
    use std::arch::x86_64::*;
    let n = words.len();
    let cap = out_words.len();
    let zero = _mm256_setzero_si256();
    let mut pop = 0u64;
    let mut emitted = 0usize;
    let mut i = 0usize;
    let ptr = words.as_ptr();
    unsafe {
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`, unaligned loads allowed.
            let v0 = _mm256_loadu_si256(ptr.add(i).cast());
            let v1 = _mm256_loadu_si256(ptr.add(i + 8).cast());
            let v2 = _mm256_loadu_si256(ptr.add(i + 16).cast());
            let v3 = _mm256_loadu_si256(ptr.add(i + 24).cast());
            let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
            if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(any, zero))) != 0xff {
                let mut process = |v: __m256i, base: usize| -> bool {
                    let mut m = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) ^ 0xff) as u32;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        if emitted >= cap {
                            return false;
                        }
                        let wi = base + l;
                        pop += u64::from((*ptr.add(wi)).count_ones());
                        *out_words.get_unchecked_mut(emitted) = wi as u32;
                        emitted += 1;
                        m &= m - 1;
                    }
                    true
                };
                if !process(v0, i) || !process(v1, i + 8) || !process(v2, i + 16) || !process(v3, i + 24) {
                    return None;
                }
            }
            i += 32;
        }
    }
    while i < n {
        let w = words[i];
        if w != 0 {
            if emitted >= cap {
                return None;
            }
            pop += u64::from(w.count_ones());
            out_words[emitted] = i as u32;
            emitted += 1;
        }
        i += 1;
    }
    Some((pop, emitted))
}

/// Matched safe Rust sparse `decode`: skips `HashMap`/`HashSet` using sorted windows
/// and splits colliding intervals cleanly so only exact colliding granules are ambiguous.
fn sparse_decode_from_indices(
    dirty_bits: &[u32],
    set_bits: u64,
    windows: &[Window],
) -> Decoded {
    let mut out = Decoded { set_bits, ..Default::default() };
    let mut explained = 0u64;
    let mut ranges: Vec<(u32, u32, u64, usize)> = Vec::with_capacity(windows.len() * 2);
    for (wi, w) in windows.iter().enumerate() {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        let r0 = index(first << GRANULE_SHIFT);
        let r1 = index(last << GRANULE_SHIFT);
        if r0 <= r1 && (last - first) < BITS {
            ranges.push((r0, r1, first, wi));
        } else {
            let mut g = first;
            while g <= last {
                let r = index(g << GRANULE_SHIFT);
                ranges.push((r, r, g, wi));
                g += 1;
            }
        }
    }
    ranges.sort_unstable_by_key(|r| (r.0, r.1));
    // Exact sweep-line collision list (only colliding granules are excluded).
    let mut collide_pts: Vec<u32> = Vec::new();
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            if ranges[j].0 > ranges[i].1 {
                break;
            }
            let lo = ranges[i].0.max(ranges[j].0);
            let hi = ranges[i].1.min(ranges[j].1);
            for r in lo..=hi {
                collide_pts.push(r);
            }
        }
    }
    collide_pts.sort_unstable();
    collide_pts.dedup();
    if !collide_pts.is_empty() {
        for &(r0, r1, _, _) in &ranges {
            let s = collide_pts.partition_point(|&p| p < r0);
            let e = collide_pts.partition_point(|&p| p <= r1);
            out.ambiguous += (e - s) as u64;
        }
    }
    let mut ri = 0usize;
    let mut ci = 0usize;
    for &b in dirty_bits {
        while ri < ranges.len() && ranges[ri].1 < b {
            ri += 1;
        }
        if ri >= ranges.len() {
            break;
        }
        let mut k = ri;
        while k < ranges.len() && ranges[k].0 <= b {
            if b <= ranges[k].1 {
                while ci < collide_pts.len() && collide_pts[ci] < b {
                    ci += 1;
                }
                let is_col = ci < collide_pts.len() && collide_pts[ci] == b;
                if !is_col {
                    let (_, _, g_first, wi) = ranges[k];
                    let w = &windows[wi];
                    let g = g_first + u64::from(b - ranges[k].0);
                    explained += 1;
                    let dev_lo = (g << GRANULE_SHIFT).max(w.device);
                    let dev_hi = ((g + 1) << GRANULE_SHIFT).min(w.device + w.len);
                    let va = w.va + (dev_lo - w.device);
                    out.written.push((va, dev_hi - dev_lo));
                }
            }
            k += 1;
        }
    }
    out.orphan_bits = out.set_bits.saturating_sub(explained);
    out
}

/// Matched safe Rust sparse `decode` from nonzero words (no bit expansion outside windows!).
fn sparse_decode_from_words(
    words: &[u32],
    nz_words: &[u32],
    set_bits: u64,
    windows: &[Window],
) -> Decoded {
    let mut out = Decoded { set_bits, ..Default::default() };
    let mut explained = 0u64;
    let mut ranges: Vec<(u32, u32, u64, usize)> = Vec::with_capacity(windows.len() * 2);
    for (wi, w) in windows.iter().enumerate() {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        let r0 = index(first << GRANULE_SHIFT);
        let r1 = index(last << GRANULE_SHIFT);
        if r0 <= r1 && (last - first) < BITS {
            ranges.push((r0, r1, first, wi));
        } else {
            let mut g = first;
            while g <= last {
                let r = index(g << GRANULE_SHIFT);
                ranges.push((r, r, g, wi));
                g += 1;
            }
        }
    }
    ranges.sort_unstable_by_key(|r| (r.0, r.1));
    let mut collide_pts: Vec<u32> = Vec::new();
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            if ranges[j].0 > ranges[i].1 {
                break;
            }
            let lo = ranges[i].0.max(ranges[j].0);
            let hi = ranges[i].1.min(ranges[j].1);
            for r in lo..=hi {
                collide_pts.push(r);
            }
        }
    }
    collide_pts.sort_unstable();
    collide_pts.dedup();
    if !collide_pts.is_empty() {
        for &(r0, r1, _, _) in &ranges {
            let s = collide_pts.partition_point(|&p| p < r0);
            let e = collide_pts.partition_point(|&p| p <= r1);
            out.ambiguous += (e - s) as u64;
        }
    }
    let mut ri = 0usize;
    let mut ci = 0usize;
    for &wi_u32 in nz_words {
        let w_lo = wi_u32 << 5;
        let w_hi = w_lo + 31;
        while ri < ranges.len() && ranges[ri].1 < w_lo {
            ri += 1;
        }
        if ri >= ranges.len() {
            break;
        }
        if ranges[ri].0 > w_hi {
            continue;
        }
        let mut word = words[wi_u32 as usize];
        while word != 0 {
            let b = w_lo | word.trailing_zeros();
            word &= word - 1;
            let mut k = ri;
            while k < ranges.len() && ranges[k].0 <= b {
                if b <= ranges[k].1 {
                    while ci < collide_pts.len() && collide_pts[ci] < b {
                        ci += 1;
                    }
                    let is_col = ci < collide_pts.len() && collide_pts[ci] == b;
                    if !is_col {
                        let (_, _, g_first, wi) = ranges[k];
                        let w = &windows[wi];
                        let g = g_first + u64::from(b - ranges[k].0);
                        explained += 1;
                        let dev_lo = (g << GRANULE_SHIFT).max(w.device);
                        let dev_hi = ((g + 1) << GRANULE_SHIFT).min(w.device + w.len);
                        let va = w.va + (dev_lo - w.device);
                        out.written.push((va, dev_hi - dev_lo));
                    }
                }
                k += 1;
            }
        }
    }
    out.orphan_bits = out.set_bits.saturating_sub(explained);
    out
}

fn bench_us<F: FnMut()>(rounds: usize, mut f: F) -> (f64, f64) {
    // Warmup
    for _ in 0..3 {
        f();
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed());
    }
    times.sort_unstable();
    let best = times[0].as_secs_f64() * 1e6;
    let p25 = times[rounds / 4].as_secs_f64() * 1e6;
    (best, p25)
}

fn make_windows() -> Vec<Window> {
    // 8 realistic import windows (~1 GiB total device space, 16,384 granules) + 1 colliding pair.
    let mut ws = Vec::new();
    let mut dev = 0x1000_0000u64;
    for i in 0..8u64 {
        ws.push(Window {
            va: 0x2_0000_0000 + i * 0x1000_0000,
            device: dev,
            len: 2048 << GRANULE_SHIFT,
        });
        dev += 4096 << GRANULE_SHIFT;
    }
    ws.push(Window { va: 0x9_0000_0000, device: 0x1000_0000 + (BITS << GRANULE_SHIFT), len: 1 << GRANULE_SHIFT });
    ws
}

fn main() {
    let densities = [(1u32, "0.1%"), (10, "1%"), (50, "5%"), (250, "25%"), (1000, "100%")];
    let windows = make_windows();
    let mut idx_buf_r = vec![0u32; BITS as usize];
    let mut idx_buf_b = vec![0u32; BITS as usize];
    let mut nz_buf_r = vec![0u32; WORDS];
    let mut nz_buf_b = vec![0u32; WORDS];

    println!("=== KERNEL-ONLY: 512 KiB bitmap (131,072 u32 words = 4,194,304 bits), best / p25 us ===");
    println!(
        "{:<8} {:>16} {:>16} {:>10} {:>16} {:>16} {:>16} {:>8} {:>8}",
        "density", "rs_idx", "bl_idx", "bl/rs", "rs_nz", "rs_avx2_nz", "bl_nz", "bl/rs", "bl/avx"
    );
    for &(pm, label) in &densities {
        let words = make_bitmap(pm);
        let rounds = if pm >= 250 { 40 } else { 150 };

        let rr = rust_sparse_scan_indices(&words, &mut idx_buf_r).unwrap();
        let rb = victory_blood::bitmap_scan::scan_indices(&words, &mut idx_buf_b).unwrap();
        assert_eq!(rr, rb, "scan_indices meta mismatch at {label}");
        assert_eq!(&idx_buf_r[..rr.1], &idx_buf_b[..rb.1], "scan_indices data mismatch at {label}");

        let nr = rust_sparse_scan_nz_words(&words, &mut nz_buf_r).unwrap();
        let nb = victory_blood::bitmap_scan::scan_nz_words(&words, &mut nz_buf_b).unwrap();
        assert_eq!(nr, nb, "scan_nz_words meta mismatch at {label}");
        assert_eq!(&nz_buf_r[..nr.1], &nz_buf_b[..nb.1], "scan_nz_words data mismatch at {label}");
        #[cfg(target_arch = "x86_64")]
        {
            let na = unsafe { rust_avx2_scan_nz_words(&words, &mut nz_buf_r).unwrap() };
            assert_eq!(na, nb, "avx2 scan_nz_words mismatch at {label}");
        }

        let pr: u64 = words.iter().map(|w| u64::from(w.count_ones())).sum();
        let pb = victory_blood::bitmap_scan::popcount(&words);
        assert_eq!(pr, pb, "popcount mismatch at {label}");

        let (ri_b, ri_p) = bench_us(rounds, || {
            std::hint::black_box(rust_sparse_scan_indices(std::hint::black_box(&words), &mut idx_buf_r));
        });
        let (bi_b, bi_p) = bench_us(rounds, || {
            std::hint::black_box(victory_blood::bitmap_scan::scan_indices(std::hint::black_box(&words), &mut idx_buf_b));
        });
        let (rn_b, rn_p) = bench_us(rounds, || {
            std::hint::black_box(rust_sparse_scan_nz_words(std::hint::black_box(&words), &mut nz_buf_r));
        });
        let (an_b, an_p) = bench_us(rounds, || {
            #[cfg(target_arch = "x86_64")]
            std::hint::black_box(unsafe { rust_avx2_scan_nz_words(std::hint::black_box(&words), &mut nz_buf_r) });
        });
        let (bn_b, bn_p) = bench_us(rounds, || {
            std::hint::black_box(victory_blood::bitmap_scan::scan_nz_words(std::hint::black_box(&words), &mut nz_buf_b));
        });

        println!(
            "{:<8} {:>16} {:>16} {:>10} {:>16} {:>16} {:>16} {:>8} {:>8}",
            label,
            format!("{ri_b:.1}/{ri_p:.1}"),
            format!("{bi_b:.1}/{bi_p:.1}"),
            format!("{:.2}x", ri_b / bi_b),
            format!("{rn_b:.1}/{rn_p:.1}"),
            format!("{an_b:.1}/{an_p:.1}"),
            format!("{bn_b:.1}/{bn_p:.1}"),
            format!("{:.2}x", rn_b / bn_b),
            format!("{:.2}x", an_b / bn_b),
        );
    }

    println!();
    println!("=== END-TO-END DECODE (16,385 granules across 9 windows, 1 collision), best / p25 us ===");
    println!(
        "{:<8} {:>16} {:>16} {:>16} {:>16} {:>10} {:>10}",
        "density", "live_rust", "sparse_rs_nz", "blood_nz", "blood_idx", "bl_nz/lv", "bl_nz/rs"
    );
    for &(pm, label) in &densities {
        let words = make_bitmap(pm);
        let rounds = if pm >= 250 { 30 } else { 80 };

        let ref_d = live_rust_decode(&words, &windows);
        let (pop, em) = victory_blood::bitmap_scan::scan_indices(&words, &mut idx_buf_b).unwrap();
        let bl_d = sparse_decode_from_indices(&idx_buf_b[..em], pop, &windows);
        assert_eq!(ref_d.set_bits, bl_d.set_bits);
        assert_eq!(ref_d.ambiguous, bl_d.ambiguous);
        assert_eq!(ref_d.orphan_bits, bl_d.orphan_bits);
        assert_eq!(ref_d.written.len(), bl_d.written.len());

        let (npop, nem) = victory_blood::bitmap_scan::scan_nz_words(&words, &mut nz_buf_b).unwrap();
        let bn_d = sparse_decode_from_words(&words, &nz_buf_b[..nem], npop, &windows);
        assert_eq!(ref_d.set_bits, bn_d.set_bits);
        assert_eq!(ref_d.ambiguous, bn_d.ambiguous);
        assert_eq!(ref_d.orphan_bits, bn_d.orphan_bits);
        assert_eq!(ref_d.written.len(), bn_d.written.len());

        let (lr_b, lr_p) = bench_us(rounds, || {
            std::hint::black_box(live_rust_decode(std::hint::black_box(&words), std::hint::black_box(&windows)));
        });
        let (sr_b, sr_p) = bench_us(rounds, || {
            let (p, e) = rust_sparse_scan_nz_words(std::hint::black_box(&words), &mut nz_buf_r).unwrap();
            std::hint::black_box(sparse_decode_from_words(&words, &nz_buf_r[..e], p, std::hint::black_box(&windows)));
        });
        let (bn_b, bn_p) = bench_us(rounds, || {
            let (p, e) = victory_blood::bitmap_scan::scan_nz_words(std::hint::black_box(&words), &mut nz_buf_b).unwrap();
            std::hint::black_box(sparse_decode_from_words(&words, &nz_buf_b[..e], p, std::hint::black_box(&windows)));
        });
        let (bi_b, bi_p) = bench_us(rounds, || {
            let (p, e) = victory_blood::bitmap_scan::scan_indices(std::hint::black_box(&words), &mut idx_buf_b).unwrap();
            std::hint::black_box(sparse_decode_from_indices(&idx_buf_b[..e], p, std::hint::black_box(&windows)));
        });
        println!(
            "{:<8} {:>16} {:>16} {:>16} {:>16} {:>10} {:>10}",
            label,
            format!("{lr_b:.1}/{lr_p:.1}"),
            format!("{sr_b:.1}/{sr_p:.1}"),
            format!("{bn_b:.1}/{bn_p:.1}"),
            format!("{bi_b:.1}/{bi_p:.1}"),
            format!("{:.2}x", lr_b / bn_b),
            format!("{:.2}x", sr_b / bn_b),
        );
    }
    let _ = Duration::ZERO;
}
