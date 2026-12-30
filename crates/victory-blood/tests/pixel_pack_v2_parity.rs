//! Exhaustive bit-exact parity tests for `victory_blood::pixel_pack_v2` (W12-03).

use victory_blood::{pixel_conv, pixel_pack_v2};
use victory_blood::pixel_pack_v2::{FloatAnomalies, Rgba8DiffBounds};

fn ref_f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x3FF) << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn ref_f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = mant | 0x80_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut h = sig >> shift;
        let rem = sig & rem_mask;
        if rem > half_lsb || (rem == half_lsb && (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let mut h = ((unbiased + 15) as u32) << 10 | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
        if h >= 0x7C00 {
            return sign | 0x7C00;
        }
    }
    sign | (h as u16)
}

fn make_srgb_lut() -> [u8; 4096] {
    std::array::from_fn(|i| {
        let v = i as f32 / 4095.0;
        let s = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    })
}

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 16) as u32
}

fn ref_diff_bounds(a: &[u8], b: &[u8], w: u32, h: u32) -> Rgba8DiffBounds {
    let mut diff_px = 0u32;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut max_diff = [0u8; 4];
    for y in 0..h {
        let mut row_dirty = false;
        for x in 0..w {
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            let mut px_dirty = false;
            for c in 0..4 {
                let d = a[off + c].abs_diff(b[off + c]);
                if d != 0 {
                    px_dirty = true;
                    max_diff[c] = max_diff[c].max(d);
                }
            }
            if px_dirty {
                row_dirty = true;
                diff_px += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
        if row_dirty {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    Rgba8DiffBounds { diff_px, min_x, min_y, max_x, max_y, max_diff }
}

fn ref_blend_over(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len()) & !3;
    for i in (0..n).step_by(4) {
        let sa = u16::from(src[i + 3]);
        if sa == 255 {
            dst[i..i + 4].copy_from_slice(&src[i..i + 4]);
        } else if sa != 0 {
            let inv = 255 - sa;
            for c in 0..3 {
                let t = u16::from(src[i + c]) * sa + u16::from(dst[i + c]) * inv + 128;
                dst[i + c] = ((t + (t >> 8)) >> 8) as u8;
            }
            let at = u16::from(dst[i + 3]) * inv + 128;
            dst[i + 3] = (sa + ((at + (at >> 8)) >> 8)) as u8;
        }
    }
}

#[test]
fn env_escape_hatch_parsing() {
    assert!(pixel_pack_v2::parse_enabled(None));
    assert!(pixel_pack_v2::parse_enabled(Some("")));
    assert!(pixel_pack_v2::parse_enabled(Some("1")));
    assert!(pixel_pack_v2::parse_enabled(Some("on")));
    assert!(pixel_pack_v2::parse_enabled(Some("true")));
    assert!(!pixel_pack_v2::parse_enabled(Some("0")));
    assert!(!pixel_pack_v2::parse_enabled(Some("off")));
    assert!(!pixel_pack_v2::parse_enabled(Some("OFF")));
    assert!(!pixel_pack_v2::parse_enabled(Some("false")));
    assert!(!pixel_pack_v2::parse_enabled(Some(" False ")));
}

#[test]
fn parity_f32_to_rgba8_and_rgba8_to_f32() {
    if !pixel_pack_v2::supported() {
        return;
    }
    // Special floats + boundary sweeps + random across every tail length.
    let mut vals = vec![
        0.0f32, -0.0, -1.0, -1e20, 1.0, 1.5, 2.0, 1e20,
        f32::NAN, f32::NEG_INFINITY, f32::INFINITY,
        0.5 / 255.0, 127.5 / 255.0, 254.5 / 255.0, 254.49 / 255.0, 255.0 / 255.0,
    ];
    let mut rng = 0x1234_5678_9abc_def0u64;
    for _ in 0..1024 {
        let u = next_u32(&mut rng);
        vals.push((u as f32 / u32::MAX as f32) * 1.4 - 0.2);
    }
    for &len in &[0usize, 1, 7, 31, 32, 33, 63, 64, 95, vals.len()] {
        let src = &vals[..len];
        let mut got = vec![0xAAu8; len];
        let mut want = vec![0xAAu8; len];
        assert_eq!(pixel_pack_v2::f32_to_rgba8_pack(src, &mut got), len);
        assert_eq!(pixel_conv::f32_to_rgba8(src, &mut want), len);
        assert_eq!(got, want, "f32_to_rgba8_pack vs v1 len={len}");
        for i in 0..len {
            let v = src[i] * 255.0;
            let ref_u8 = (v.clamp(0.0, 255.0) + 0.5) as u8;
            assert_eq!(got[i], ref_u8, "f32_to_rgba8_pack vs scalar len={len} i={i} v={}", src[i]);
        }
    }

    // All 256 byte values repeated across SIMD + tail.
    let all_u8: Vec<u8> = (0..515).map(|i| (i & 255) as u8).collect();
    for &len in &[0usize, 1, 15, 31, 32, 33, 256, 515] {
        let src = &all_u8[..len];
        let mut got = vec![0.0f32; len];
        let mut want = vec![0.0f32; len];
        assert_eq!(pixel_pack_v2::rgba8_to_f32_unpack(src, &mut got), len);
        assert_eq!(pixel_conv::rgba8_to_f32(src, &mut want), len);
        for i in 0..len {
            let ref_f = f32::from(src[i]) / 255.0;
            assert_eq!(got[i].to_bits(), ref_f.to_bits(), "rgba8_to_f32 len={len} i={i}");
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "rgba8_to_f32 vs v1 len={len} i={i}");
        }
    }
}

#[test]
fn parity_f16_to_rgba8_linear_and_srgb_all_65536() {
    if !pixel_pack_v2::supported() {
        return;
    }
    let all_h: Vec<u16> = (0..=u16::MAX).collect();
    let mut got_lin = vec![0u8; all_h.len()];
    assert_eq!(pixel_pack_v2::f16_to_rgba8_linear(&all_h, &mut got_lin), all_h.len());
    for (i, &h) in all_h.iter().enumerate() {
        let v = ref_f16_to_f32(h);
        let want = if v.is_finite() {
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        } else {
            0
        };
        assert_eq!(got_lin[i], want, "f16_to_rgba8_linear h=0x{h:04x} v={v}");
    }

    // Odd tail check for linear
    for &len in &[0usize, 1, 7, 31, 32, 33, 65] {
        let src = &all_h[..len];
        let mut got = vec![0u8; len];
        assert_eq!(pixel_pack_v2::f16_to_rgba8_linear(src, &mut got), len);
        for i in 0..len {
            assert_eq!(got[i], got_lin[i], "linear tail len={len} i={i}");
        }
    }

    // sRGB + anomaly stats across all 65,536 half values (16,384 RGBA16F pixels).
    let lut = make_srgb_lut();
    let mut got_srgb = vec![0u8; all_h.len()];
    let (px, stats) = pixel_pack_v2::f16_to_rgba8_srgb_with_stats(&all_h, &lut, &mut got_srgb);
    assert_eq!(px, all_h.len() / 4);
    let mut want_srgb = vec![0u8; all_h.len()];
    let mut want_stats = FloatAnomalies::default();
    for (p, chunk) in all_h.as_chunks::<4>().0.iter().enumerate() {
        let f = [
            ref_f16_to_f32(chunk[0]),
            ref_f16_to_f32(chunk[1]),
            ref_f16_to_f32(chunk[2]),
            ref_f16_to_f32(chunk[3]),
        ];
        if f.iter().any(|v| v.is_nan()) {
            want_stats.nan_px += 1;
        } else if f.iter().any(|v| v.is_infinite()) {
            want_stats.inf_px += 1;
        } else if f.iter().any(|&v| v < 0.0) {
            want_stats.neg_px += 1;
        }
        for c in 0..3 {
            want_srgb[p * 4 + c] = if f[c].is_finite() {
                lut[(f[c].clamp(0.0, 1.0) * 4095.0 + 0.5) as usize]
            } else {
                0
            };
        }
        want_srgb[p * 4 + 3] = if f[3].is_finite() {
            (f[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        } else {
            0
        };
    }
    assert_eq!(got_srgb, want_srgb, "f16_to_rgba8_srgb mismatch");
    assert_eq!(stats, want_stats, "f16_to_rgba8_srgb stats mismatch");

    // Tail pixels with no stats buffer.
    for &n_px in &[0usize, 1, 7, 8, 9, 15, 16, 17] {
        let n = n_px * 4;
        let mut g = vec![0u8; n];
        assert_eq!(pixel_pack_v2::f16_to_rgba8_srgb(&all_h[..n], &lut, &mut g), n_px);
        assert_eq!(g, want_srgb[..n], "srgb tail n_px={n_px}");
    }
}

#[test]
fn parity_f32_to_f16_and_rgba16_to_rgba8() {
    if !pixel_pack_v2::supported() {
        return;
    }
    let mut rng = 0xfeed_face_cafe_babeu64;
    let mut src_f = vec![
        0.0f32, -0.0, 1.0, -1.0, 65504.0, 70000.0, -70000.0, 1e-6,
        f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.5, 0.3333333, 123.456, 6.1035156e-5, 5.9604645e-8,
    ];
    for _ in 0..513 {
        let u = next_u32(&mut rng);
        src_f.push((u as f32 / u32::MAX as f32) * 100.0 - 20.0);
    }
    let mut got_h = vec![0u16; src_f.len()];
    let mut want_h = vec![0u16; src_f.len()];
    assert_eq!(pixel_pack_v2::f32_to_f16_pack(&src_f, &mut got_h, false), src_f.len());
    assert_eq!(pixel_conv::f32_to_f16(&src_f, &mut want_h), src_f.len());
    assert_eq!(got_h, want_h, "f32_to_f16_pack(sanitize=false) vs v1");

    let mut got_s = vec![0u16; src_f.len()];
    assert_eq!(pixel_pack_v2::f32_to_f16_pack(&src_f, &mut got_s, true), src_f.len());
    for (i, &v) in src_f.iter().enumerate() {
        let sv = if v.is_finite() && v > 0.0 { v.min(65504.0) } else { 0.0 };
        assert_eq!(got_s[i], ref_f32_to_f16(sv), "f32_to_f16_pack(sanitize=true) i={i} v={v}");
    }

    // Exhaustive all 65,536 u16 values for rgba16_to_rgba8_pack.
    let all_u16: Vec<u16> = (0..=u16::MAX).collect();
    let mut got_u8 = vec![0u8; all_u16.len()];
    assert_eq!(pixel_pack_v2::rgba16_to_rgba8_pack(&all_u16, &mut got_u8), all_u16.len());
    for (i, &v) in all_u16.iter().enumerate() {
        let want = ((u32::from(v) * 255 + 32895) >> 16) as u8;
        assert_eq!(got_u8[i], want, "rgba16_to_rgba8_pack v={v}");
    }
    // Check tail lengths.
    for &len in &[0usize, 1, 15, 31, 32, 33, 65] {
        let mut g = vec![0u8; len];
        assert_eq!(pixel_pack_v2::rgba16_to_rgba8_pack(&all_u16[..len], &mut g), len);
        assert_eq!(g, got_u8[..len]);
    }
}

#[test]
fn parity_hdr10_pack_diff_bounds_and_blend_over() {
    if !pixel_pack_v2::supported() {
        return;
    }
    // HDR10 A2B10G10R10 pack.
    let mut rng = 0x9988_7766_5544_3322u64;
    let mut hdr_in = vec![
        0.0f32, 0.5, 1.0, 1.0,
        -0.5, 1.5, f32::NAN, f32::INFINITY,
        f32::NEG_INFINITY, 0.25, 0.75, 0.33333334,
        0.0004, 0.9996, 0.5 / 1023.0, 0.5 / 3.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.5,
        0.0, 0.0, 1.0, 0.85,
    ];
    for _ in 0..400 {
        hdr_in.push((next_u32(&mut rng) as f32 / u32::MAX as f32) * 1.6 - 0.3);
    }
    let n_px = hdr_in.len() / 4;
    let mut got_hdr = vec![0u32; n_px];
    assert_eq!(pixel_pack_v2::hdr10_a2b10g10r10_pack(&hdr_in, &mut got_hdr), n_px);
    for (p, &got) in got_hdr.iter().enumerate().take(n_px) {
        let q = |v: f32, s: f32| -> u32 {
            if v.is_finite() {
                (v.clamp(0.0, 1.0) * s + 0.5) as u32
            } else {
                0
            }
        };
        let b = p * 4;
        let want = q(hdr_in[b], 1023.0)
            | (q(hdr_in[b + 1], 1023.0) << 10)
            | (q(hdr_in[b + 2], 1023.0) << 20)
            | (q(hdr_in[b + 3], 3.0) << 30);
        assert_eq!(got, want, "hdr10 pack p={p}");
    }

    // Framebuffer diff count & bounds.
    for &(w, h) in &[(0u32, 0u32), (1, 1), (7, 3), (8, 4), (19, 11), (64, 32)] {
        let bytes = (w as usize) * (h as usize) * 4;
        let mut a = vec![0u8; bytes];
        let mut b = vec![0u8; bytes];
        for i in 0..bytes {
            a[i] = next_u32(&mut rng) as u8;
            b[i] = a[i];
        }
        assert_eq!(
            pixel_pack_v2::rgba8_diff_count_and_bounds(&a, &b, w, h),
            Some(ref_diff_bounds(&a, &b, w, h)),
            "identical {w}x{h}"
        );
        if bytes >= 4 {
            let edits = (w * h).clamp(1, 23) as usize;
            for e in 0..edits {
                let px = (next_u32(&mut rng) as usize) % ((w * h) as usize);
                let ch = e % 4;
                b[px * 4 + ch] ^= (1 + (next_u32(&mut rng) % 255)) as u8;
            }
            assert_eq!(
                pixel_pack_v2::rgba8_diff_count_and_bounds(&a, &b, w, h),
                Some(ref_diff_bounds(&a, &b, w, h)),
                "mutated {w}x{h}"
            );
        }
    }
    assert_eq!(pixel_pack_v2::rgba8_diff_count_and_bounds(&[0; 12], &[0; 12], 2, 2), None);

    // Alpha blend over (including all-transparent, all-opaque, and mixed batches).
    for &n_px in &[0usize, 1, 7, 8, 9, 31, 32, 33, 256] {
        let len = n_px * 4;
        let mut src = vec![0u8; len];
        let mut dst = vec![0u8; len];
        for i in 0..len {
            src[i] = next_u32(&mut rng) as u8;
            dst[i] = next_u32(&mut rng) as u8;
        }
        // Force mixed 0/255/partial alpha values inside SIMD blocks.
        if n_px >= 8 {
            for p in 0..8 {
                src[p * 4 + 3] = 0;
            }
        }
        if n_px >= 16 {
            for p in 8..16 {
                src[p * 4 + 3] = 255;
            }
        }
        if n_px >= 24 {
            src[16 * 4 + 3] = 0;
            src[17 * 4 + 3] = 255;
            src[18 * 4 + 3] = 1;
            src[19 * 4 + 3] = 127;
            src[20 * 4 + 3] = 128;
            src[21 * 4 + 3] = 254;
        }
        let mut want = dst.clone();
        ref_blend_over(&src, &mut want);
        assert_eq!(pixel_pack_v2::rgba8_blend_over(&src, &mut dst), n_px);
        assert_eq!(dst, want, "blend_over n_px={n_px}");
    }
}

fn bench_pair<T, F: FnMut(&mut [T]), G: FnMut(&mut [T])>(
    name: &str,
    elems: usize,
    iters: usize,
    out: &mut [T],
    mut base: F,
    mut cand: G,
) {
    let rounds = 9usize;
    let mut tb = Vec::with_capacity(rounds);
    let mut tc = Vec::with_capacity(rounds);
    base(out);
    cand(out);
    for r in 0..rounds {
        let run = |f: &mut dyn FnMut(&mut [T]), buf: &mut [T]| -> f64 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f(buf);
            }
            t0.elapsed().as_nanos() as f64 / (iters as f64 * elems as f64)
        };
        if r % 2 == 0 {
            tb.push(run(&mut base, out));
            tc.push(run(&mut cand, out));
        } else {
            tc.push(run(&mut cand, out));
            tb.push(run(&mut base, out));
        }
    }
    tb.sort_by(f64::total_cmp);
    tc.sort_by(f64::total_cmp);
    let (mb, mc) = (tb[rounds / 2], tc[rounds / 2]);
    println!("{name:<36} | base={mb:6.3} ns/px | v2={mc:6.3} ns/px | speedup={:5.2}x", mb / mc);
}

#[test]
#[ignore]
fn bench_pixel_pack_v2_pinned() {
    use std::hint::black_box;
    if !pixel_pack_v2::supported() {
        return;
    }
    let _ = black_box(pixel_pack_v2::anchor());
    let _ = black_box(pixel_conv::anchor());
    let lut = make_srgb_lut();
    let mut rng = 0x243f_6a88_85a3_08d3u64;
    let (w, h) = (512u32, 512u32);
    let px = (w * h) as usize;
    let ch = px * 4;
    let iters = 200usize;

    let f32_in: Vec<f32> = (0..ch).map(|_| (next_u32(&mut rng) as f32 / u32::MAX as f32) * 1.2 - 0.1).collect();
    let u8_in: Vec<u8> = (0..ch).map(|_| next_u32(&mut rng) as u8).collect();
    let mut u8_b = u8_in.clone();
    for i in (0..ch).step_by(4096) {
        u8_b[i] ^= 37;
    }
    let f16_in: Vec<u16> = (0..ch).map(|_| next_u32(&mut rng) as u16).collect();
    let u16_in: Vec<u16> = (0..ch).map(|_| next_u32(&mut rng) as u16).collect();

    let mut out_u8 = vec![0u8; ch];
    let mut out_f32 = vec![0.0f32; ch];
    let mut out_u16 = vec![0u16; ch];
    let mut out_u32 = vec![0u32; px];
    let mut out_dst = u8_b.clone();
    let mut dummy = [0u8; 1];

    println!("=== pixel_pack_v2 pinned-core release bench ({w}x{h} = {px} px, {iters} iters, 9 rounds) ===");
    bench_pair("f32_to_rgba8 vs rust_scalar", px, iters, &mut out_u8,
        |o| { for (d, &v) in o.iter_mut().zip(black_box(&f32_in)) { *d = ((v * 255.0).clamp(0.0, 255.0) + 0.5) as u8; } black_box(o); },
        |o| { black_box(pixel_pack_v2::f32_to_rgba8_pack(black_box(&f32_in), black_box(o))); });
    bench_pair("f32_to_rgba8 vs pixel_conv_v1", px, iters, &mut out_u8,
        |o| { black_box(pixel_conv::f32_to_rgba8(black_box(&f32_in), black_box(o))); },
        |o| { black_box(pixel_pack_v2::f32_to_rgba8_pack(black_box(&f32_in), black_box(o))); });
    bench_pair("rgba8_to_f32 vs rust_scalar", px, iters, &mut out_f32,
        |o| { for (d, &b) in o.iter_mut().zip(black_box(&u8_in)) { *d = f32::from(b) / 255.0; } black_box(o); },
        |o| { black_box(pixel_pack_v2::rgba8_to_f32_unpack(black_box(&u8_in), black_box(o))); });
    bench_pair("rgba8_to_f32 vs pixel_conv_v1", px, iters, &mut out_f32,
        |o| { black_box(pixel_conv::rgba8_to_f32(black_box(&u8_in), black_box(o))); },
        |o| { black_box(pixel_pack_v2::rgba8_to_f32_unpack(black_box(&u8_in), black_box(o))); });
    bench_pair("f16_to_rgba8_linear vs rust", px, iters, &mut out_u8,
        |o| { for (d, &hv) in o.iter_mut().zip(black_box(&f16_in)) { let v = ref_f16_to_f32(hv); *d = if v.is_finite() { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 }; } black_box(o); },
        |o| { black_box(pixel_pack_v2::f16_to_rgba8_linear(black_box(&f16_in), black_box(o))); });
    bench_pair("f16_to_rgba8_srgb vs rust", px, iters, &mut out_u8,
        |o| {
            for (p, chunk) in black_box(&f16_in).as_chunks::<4>().0.iter().enumerate() {
                let b = p * 4;
                for c in 0..3 { let v = ref_f16_to_f32(chunk[c]); o[b + c] = if v.is_finite() { lut[(v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize] } else { 0 }; }
                let va = ref_f16_to_f32(chunk[3]); o[b + 3] = if va.is_finite() { (va.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 };
            }
            black_box(o);
        },
        |o| { black_box(pixel_pack_v2::f16_to_rgba8_srgb(black_box(&f16_in), &lut, black_box(o))); });
    bench_pair("f32_to_f16(raw) vs pixel_conv_v1", px, iters, &mut out_u16,
        |o| { black_box(pixel_conv::f32_to_f16(black_box(&f32_in), black_box(o))); },
        |o| { black_box(pixel_pack_v2::f32_to_f16_pack(black_box(&f32_in), black_box(o), false)); });
    bench_pair("f32_to_f16(san) vs rust_scalar", px, iters, &mut out_u16,
        |o| { for (d, &v) in o.iter_mut().zip(black_box(&f32_in)) { let s = if v.is_finite() && v > 0.0 { v.min(65504.0) } else { 0.0 }; *d = ref_f32_to_f16(s); } black_box(o); },
        |o| { black_box(pixel_pack_v2::f32_to_f16_pack(black_box(&f32_in), black_box(o), true)); });
    bench_pair("rgba16_to_rgba8 vs rust_scalar", px, iters, &mut out_u8,
        |o| { for (d, &v) in o.iter_mut().zip(black_box(&u16_in)) { *d = ((u32::from(v) * 255 + 32895) >> 16) as u8; } black_box(o); },
        |o| { black_box(pixel_pack_v2::rgba16_to_rgba8_pack(black_box(&u16_in), black_box(o))); });
    bench_pair("hdr10_pack vs rust_scalar", px, iters, &mut out_u32,
        |o| {
            for (d, c) in o.iter_mut().zip(black_box(&f32_in).as_chunks::<4>().0) {
                let q = |v: f32, s: f32| if v.is_finite() { (v.clamp(0.0, 1.0) * s + 0.5) as u32 } else { 0 };
                *d = q(c[0], 1023.0) | (q(c[1], 1023.0) << 10) | (q(c[2], 1023.0) << 20) | (q(c[3], 3.0) << 30);
            }
            black_box(o);
        },
        |o| { black_box(pixel_pack_v2::hdr10_a2b10g10r10_pack(black_box(&f32_in), black_box(o))); });
    bench_pair("diff_bounds(sparse) vs rust", px, iters, &mut dummy,
        |_| { black_box(ref_diff_bounds(black_box(&u8_in), black_box(&u8_b), w, h)); },
        |_| { black_box(pixel_pack_v2::rgba8_diff_count_and_bounds(black_box(&u8_in), black_box(&u8_b), w, h)); });
    bench_pair("blend_over vs rust_scalar", px, iters, &mut out_dst,
        |o| { ref_blend_over(black_box(&u8_in), black_box(o)); black_box(o); },
        |o| { black_box(pixel_pack_v2::rgba8_blend_over(black_box(&u8_in), black_box(o))); });
}
