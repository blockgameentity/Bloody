//! Head-to-head benchmark: Blood v0.0.25 AVX2 `rgba_scan` vs live `shown.rs` scalar Rust
//! vs matched safe Rust (unrolled/autovec on default Cargo build) vs explicit `unsafe` AVX2 Rust.
//!
//! Pins to CPU 0 (P-core) and runs alternating rounds across 64x64, 512x512, 1280x720,
//! 1920x1080, and 3840x2160 RGBA8 buffers.

use std::time::Instant;
use victory_blood::rgba_scan::Rgba8Summary;

#[cfg(target_os = "linux")]
fn pin_pcore(cpu: usize) {
    // SAFETY: valid cpu_set_t for the current thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        assert_eq!(rc, 0, "sched_setaffinity({cpu}) failed");
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_pcore(_cpu: usize) {}

/// Exact replica of `crates/victory-gpu/src/target/shown.rs::summarize_rgba_with_format`.
fn live_rust_scalar(rgba: &[u8]) -> Rgba8Summary {
    let mut chunks = rgba.chunks_exact(4);
    let Some(first) = chunks.next() else {
        return Rgba8Summary::default();
    };
    let luma_of = |px: &[u8]| -> f32 {
        (0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])) / 255.0
    };
    let mut min = [first[0], first[1], first[2], first[3]];
    let mut max = min;
    let first_luma = luma_of(first);
    let mut min_luma = first_luma;
    let mut max_luma = first_luma;
    let mut non_zero_px = u64::from((first[0] | first[1] | first[2]) != 0);
    let mut sum = [first[0], first[1], first[2], first[3]].map(u64::from);
    let mut alpha_px = u64::from(first[3] != 0);
    for px in chunks {
        for c in 0..4 {
            min[c] = min[c].min(px[c]);
            max[c] = max[c].max(px[c]);
            sum[c] += u64::from(px[c]);
        }
        alpha_px += u64::from(px[3] != 0);
        if (px[0] | px[1] | px[2]) != 0 {
            non_zero_px += 1;
        }
        let l = luma_of(px);
        min_luma = min_luma.min(l);
        max_luma = max_luma.max(l);
    }
    Rgba8Summary {
        sum,
        non_zero_px,
        alpha_px,
        min,
        max,
        min_luma,
        max_luma,
    }
}

/// Matched safe Rust (8-px = 32B chunks, u32 batch accumulators flushed every 512 KiB,
/// default Cargo target features, no `unsafe`).
fn matched_safe_rust(rgba: &[u8]) -> Rgba8Summary {
    let n_bytes = rgba.len() & !3usize;
    if n_bytes == 0 {
        return Rgba8Summary::default();
    }
    let rgba = &rgba[..n_bytes];
    let mut sum = [0u64; 4];
    let mut nz_px = 0u64;
    let mut alpha_px = 0u64;
    let mut min_b = [255u8; 32];
    let mut max_b = [0u8; 32];
    let mut min_l = [1000.0f32; 8];
    let mut max_l = [-1.0f32; 8];

    let (body, tail) = rgba.split_at(n_bytes & !31usize);
    for batch in body.chunks(524_288) {
        let mut sr = [0u32; 8];
        let mut sg = [0u32; 8];
        let mut sb = [0u32; 8];
        let mut sa = [0u32; 8];
        for c in batch.chunks_exact(32) {
            for k in 0..32 {
                let v = c[k];
                min_b[k] = min_b[k].min(v);
                max_b[k] = max_b[k].max(v);
            }
            for p in 0..8 {
                let r = c[p * 4];
                let g = c[p * 4 + 1];
                let b = c[p * 4 + 2];
                let a = c[p * 4 + 3];
                sr[p] += u32::from(r);
                sg[p] += u32::from(g);
                sb[p] += u32::from(b);
                sa[p] += u32::from(a);
                nz_px += u64::from((r | g | b) != 0);
                alpha_px += u64::from(a != 0);
                let l = (0.2126 * f32::from(r) + 0.7152 * f32::from(g)) + 0.0722 * f32::from(b);
                min_l[p] = min_l[p].min(l);
                max_l[p] = max_l[p].max(l);
            }
        }
        for p in 0..8 {
            sum[0] += u64::from(sr[p]);
            sum[1] += u64::from(sg[p]);
            sum[2] += u64::from(sb[p]);
            sum[3] += u64::from(sa[p]);
        }
    }

    let mut min = [255u8; 4];
    let mut max = [0u8; 4];
    for p in 0..8 {
        for ch in 0..4 {
            min[ch] = min[ch].min(min_b[p * 4 + ch]);
            max[ch] = max[ch].max(max_b[p * 4 + ch]);
        }
    }
    let mut min_luma_num = 1000.0f32;
    let mut max_luma_num = -1.0f32;
    if !body.is_empty() {
        for p in 0..8 {
            min_luma_num = min_luma_num.min(min_l[p]);
            max_luma_num = max_luma_num.max(max_l[p]);
        }
    }
    for px in tail.chunks_exact(4) {
        let [r, g, b, a] = [px[0], px[1], px[2], px[3]];
        for ch in 0..4 {
            min[ch] = min[ch].min(px[ch]);
            max[ch] = max[ch].max(px[ch]);
            sum[ch] += u64::from(px[ch]);
        }
        nz_px += u64::from((r | g | b) != 0);
        alpha_px += u64::from(a != 0);
        let l = (0.2126 * f32::from(r) + 0.7152 * f32::from(g)) + 0.0722 * f32::from(b);
        min_luma_num = min_luma_num.min(l);
        max_luma_num = max_luma_num.max(l);
    }

    Rgba8Summary {
        sum,
        non_zero_px: nz_px,
        alpha_px,
        min,
        max,
        min_luma: min_luma_num / 255.0,
        max_luma: max_luma_num / 255.0,
    }
}

/// Explicit `unsafe` AVX2 Rust implementation (no FMA contraction, exact bit parity).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rust_avx2_unsafe(rgba: &[u8]) -> Rgba8Summary {
    use std::arch::x86_64::*;
    let n_bytes = rgba.len() & !3usize;
    if n_bytes == 0 {
        return Rgba8Summary::default();
    }
    let simd_end = n_bytes & !31usize;
    let mut sum = [0u64; 4];
    let mut nz_px = 0u64;
    let mut alpha_px = 0u64;
    let mut min = [255u8; 4];
    let mut max = [0u8; 4];
    let mut min_luma_num = 1000.0f32;
    let mut max_luma_num = -1.0f32;

    let mut i = 0usize;
    let ptr = rgba.as_ptr();
    unsafe {
        if simd_end != 0 {
            let mut min_v = _mm256_set1_epi8(-1i8);
            let mut max_v = _mm256_setzero_si256();
            let mut min_l = _mm256_set1_ps(1000.0);
            let mut max_l = _mm256_set1_ps(-1.0);
            let zero = _mm256_setzero_si256();
            let mask_ff = _mm256_set1_epi32(0xff);
            let mask_rgb = _mm256_set1_epi32(0x00ff_ffff);
            let wr = _mm256_set1_ps(0.2126);
            let wg = _mm256_set1_ps(0.7152);
            let wb = _mm256_set1_ps(0.0722);

            while i < simd_end {
                let batch_end = (i + 524_288).min(simd_end);
                let mut sr = zero;
                let mut sg = zero;
                let mut sb = zero;
                let mut sa = zero;
                while i < batch_end {
                    let v = _mm256_loadu_si256(ptr.add(i).cast());
                    min_v = _mm256_min_epu8(min_v, v);
                    max_v = _mm256_max_epu8(max_v, v);

                    let r = _mm256_and_si256(v, mask_ff);
                    let g = _mm256_and_si256(_mm256_srli_epi32(v, 8), mask_ff);
                    let b = _mm256_and_si256(_mm256_srli_epi32(v, 16), mask_ff);
                    let a = _mm256_srli_epi32(v, 24);

                    sr = _mm256_add_epi32(sr, r);
                    sg = _mm256_add_epi32(sg, g);
                    sb = _mm256_add_epi32(sb, b);
                    sa = _mm256_add_epi32(sa, a);

                    let rgb = _mm256_and_si256(v, mask_rgb);
                    let nz_m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(rgb, zero))) ^ 0xff;
                    let a_m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, zero))) ^ 0xff;
                    nz_px += u64::from((nz_m as u32).count_ones());
                    alpha_px += u64::from((a_m as u32).count_ones());

                    let rf = _mm256_cvtepi32_ps(r);
                    let gf = _mm256_cvtepi32_ps(g);
                    let bf = _mm256_cvtepi32_ps(b);
                    let luma = _mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(wr, rf), _mm256_mul_ps(wg, gf)),
                        _mm256_mul_ps(wb, bf),
                    );
                    min_l = _mm256_min_ps(min_l, luma);
                    max_l = _mm256_max_ps(max_l, luma);

                    i += 32;
                }
                let mut tmp = [0u32; 8];
                for (ch, acc) in [sr, sg, sb, sa].into_iter().enumerate() {
                    _mm256_storeu_si256(tmp.as_mut_ptr().cast(), acc);
                    sum[ch] += tmp.into_iter().map(u64::from).sum::<u64>();
                }
            }
            let mut min_arr = [0u8; 32];
            let mut max_arr = [0u8; 32];
            _mm256_storeu_si256(min_arr.as_mut_ptr().cast(), min_v);
            _mm256_storeu_si256(max_arr.as_mut_ptr().cast(), max_v);
            for p in 0..8 {
                for ch in 0..4 {
                    min[ch] = min[ch].min(min_arr[p * 4 + ch]);
                    max[ch] = max[ch].max(max_arr[p * 4 + ch]);
                }
            }
            let mut min_la = [0f32; 8];
            let mut max_la = [0f32; 8];
            _mm256_storeu_ps(min_la.as_mut_ptr(), min_l);
            _mm256_storeu_ps(max_la.as_mut_ptr(), max_l);
            for p in 0..8 {
                min_luma_num = min_luma_num.min(min_la[p]);
                max_luma_num = max_luma_num.max(max_la[p]);
            }
        }
    }
    for px in rgba[i..n_bytes].chunks_exact(4) {
        let [r, g, b, a] = [px[0], px[1], px[2], px[3]];
        for ch in 0..4 {
            min[ch] = min[ch].min(px[ch]);
            max[ch] = max[ch].max(px[ch]);
            sum[ch] += u64::from(px[ch]);
        }
        nz_px += u64::from((r | g | b) != 0);
        alpha_px += u64::from(a != 0);
        let l = (0.2126 * f32::from(r) + 0.7152 * f32::from(g)) + 0.0722 * f32::from(b);
        min_luma_num = min_luma_num.min(l);
        max_luma_num = max_luma_num.max(l);
    }
    Rgba8Summary {
        sum,
        non_zero_px: nz_px,
        alpha_px,
        min,
        max,
        min_luma: min_luma_num / 255.0,
        max_luma: max_luma_num / 255.0,
    }
}

fn make_rgba(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let px = w * h;
    let mut out = vec![0u8; px * 4];
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    for c in out.chunks_exact_mut(4) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.copy_from_slice(&(x as u32).to_le_bytes());
    }
    out
}

fn assert_eq_bits(a: Rgba8Summary, b: Rgba8Summary, name: &str) {
    assert_eq!(a.sum, b.sum, "sum mismatch {name}");
    assert_eq!(a.non_zero_px, b.non_zero_px, "nz mismatch {name}");
    assert_eq!(a.alpha_px, b.alpha_px, "alpha mismatch {name}");
    assert_eq!(a.min, b.min, "min mismatch {name}");
    assert_eq!(a.max, b.max, "max mismatch {name}");
    assert_eq!(a.min_luma.to_bits(), b.min_luma.to_bits(), "min_luma mismatch {name}");
    assert_eq!(a.max_luma.to_bits(), b.max_luma.to_bits(), "max_luma mismatch {name}");
}

fn stats_ms(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[0], samples[samples.len() / 2])
}

fn main() {
    pin_pcore(0);
    assert!(victory_blood::rgba_scan::supported(), "AVX2 required for rgba_scan bench");

    let sizes = [
        (64usize, 64usize, 2000usize),
        (512, 512, 400),
        (1280, 720, 80),
        (1920, 1080, 40),
        (3840, 2160, 12),
    ];

    println!("=== RGBA8 SUMMARY (random, pinned CPU 0, 9 alternating rounds): best/med ms (best GB/s) ===");
    println!(
        "{:<10} {:>6} {:>20} {:>20} {:>20} {:>20} {:>7} {:>7} {:>7}",
        "size", "MiB", "live_rust", "matched_rs", "avx2_rs", "blood_avx2", "bl/lv", "bl/mr", "bl/ax"
    );

    for &(w, h, iters) in &sizes {
        let rgba = make_rgba(w, h, (w * 31 + h) as u64);
        let mib = rgba.len() as f64 / (1024.0 * 1024.0);
        let gb = rgba.len() as f64 / 1e9;

        let ref_s = live_rust_scalar(&rgba);
        let mr_s = matched_safe_rust(&rgba);
        let bl_s = victory_blood::rgba_scan::summarize_rgba8(&rgba);
        #[cfg(target_arch = "x86_64")]
        let ax_s = unsafe { rust_avx2_unsafe(&rgba) };
        #[cfg(not(target_arch = "x86_64"))]
        let ax_s = ref_s;

        let label = format!("{w}x{h}");
        assert_eq_bits(mr_s, ref_s, &format!("{label} matched"));
        assert_eq_bits(bl_s, ref_s, &format!("{label} blood"));
        assert_eq_bits(ax_s, ref_s, &format!("{label} avx2_rs"));

        let mut t_lv = Vec::with_capacity(9);
        let mut t_mr = Vec::with_capacity(9);
        let mut t_ax = Vec::with_capacity(9);
        let mut t_bl = Vec::with_capacity(9);

        // Warmup.
        for _ in 0..2 {
            std::hint::black_box(live_rust_scalar(&rgba));
            std::hint::black_box(matched_safe_rust(&rgba));
            #[cfg(target_arch = "x86_64")]
            std::hint::black_box(unsafe { rust_avx2_unsafe(&rgba) });
            std::hint::black_box(victory_blood::rgba_scan::summarize_rgba8(&rgba));
        }

        let rounds = 9usize;
        for r in 0..rounds {
            for step in 0..4 {
                let which = (r + step) % 4;
                let t0 = Instant::now();
                match which {
                    0 => {
                        for _ in 0..iters {
                            std::hint::black_box(live_rust_scalar(std::hint::black_box(&rgba)));
                        }
                        t_lv.push(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                    }
                    1 => {
                        for _ in 0..iters {
                            std::hint::black_box(matched_safe_rust(std::hint::black_box(&rgba)));
                        }
                        t_mr.push(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                    }
                    2 => {
                        for _ in 0..iters {
                            #[cfg(target_arch = "x86_64")]
                            std::hint::black_box(unsafe {
                                rust_avx2_unsafe(std::hint::black_box(&rgba))
                            });
                        }
                        t_ax.push(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                    }
                    _ => {
                        for _ in 0..iters {
                            std::hint::black_box(victory_blood::rgba_scan::summarize_rgba8(
                                std::hint::black_box(&rgba),
                            ));
                        }
                        t_bl.push(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                    }
                }
            }
        }

        let (lv_b, lv_m) = stats_ms(&mut t_lv);
        let (mr_b, mr_m) = stats_ms(&mut t_mr);
        let (ax_b, ax_m) = stats_ms(&mut t_ax);
        let (bl_b, bl_m) = stats_ms(&mut t_bl);

        let fmt = |best: f64, med: f64| {
            let gbs = gb / (best * 1e-3);
            format!("{best:.4}/{med:.4} ({gbs:.1})")
        };
        println!(
            "{:<10} {:>6.2} {:>20} {:>20} {:>20} {:>20} {:>6.2}x {:>6.2}x {:>6.2}x",
            label,
            mib,
            fmt(lv_b, lv_m),
            fmt(mr_b, mr_m),
            fmt(ax_b, ax_m),
            fmt(bl_b, bl_m),
            lv_b / bl_b,
            mr_b / bl_b,
            ax_b / bl_b,
        );
    }
}
