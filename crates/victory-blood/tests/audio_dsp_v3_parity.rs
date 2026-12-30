//! Exhaustive parity tests and pinned-core Rust-vs-Blood benchmarks
//! for `blood/kernels/audio_dsp_v3.blood` (W13-04: Patch #14/#15/#16 AVX2 audio DSP).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::audio_dsp_v3::{
    anchor, f32_apply_chan_vol, f32_deinterleave_bytes, f32_downmix_71_to_stereo, f32_fir_fma,
    f32_spatial_accum, f32_xaudio_mix_1x2, f32_xaudio_mix_2x2, i16_fir_maddwd,
    i16_rms_energy_maddwd, i16_stereo_mix_maddwd, parse_enabled, supported,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32_mix(&mut self) -> f32 {
        match self.next() & 31 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::NAN,
            3 => f32::from_bits(0x7fc0_1234),
            4 => f32::from_bits(0xffc0_5678),
            5 => f32::INFINITY,
            6 => f32::NEG_INFINITY,
            7 => f32::from_bits(1),
            8 => f32::from_bits(0x8000_0001),
            9 => 1.0,
            10 => -1.0,
            11 => 1.5,
            12 => -1.5,
            13 => 0.5 / 32768.0,
            14 => -0.5 / 32768.0,
            15 => 0.49999997 / 32768.0,
            _ => ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.5,
        }
    }
    fn f32_finite(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
    fn i16_mix(&mut self) -> i16 {
        match self.next() & 15 {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => 0,
            3 => -1,
            4 => 1,
            5 => -32767,
            _ => (self.next() & 0xffff) as i16,
        }
    }
}

fn ref_i16_fir(src: &[i16], coeffs: &[i16], dst: &mut [i16]) -> usize {
    let taps = coeffs.len();
    let out_n = dst.len();
    if taps == 0 || out_n == 0 || src.len() < out_n + taps - 1 {
        return 0;
    }
    for n in 0..out_n {
        let mut acc = 0i32;
        for k in 0..taps {
            acc = acc.wrapping_add((src[n + k] as i32).wrapping_mul(coeffs[k] as i32));
        }
        let y = acc.wrapping_add(16384) >> 15;
        dst[n] = y.clamp(-32768, 32767) as i16;
    }
    out_n
}

fn ref_i16_rms_energy(src: &[i16]) -> u64 {
    let mut sum = 0u64;
    for &s in src {
        let x = s as i64;
        sum = sum.wrapping_add((x * x) as u64);
    }
    sum
}

fn ref_i16_stereo_mix(src: &[i16], dst: &mut [i16], gl0: i16, gr0: i16, gl1: i16, gr1: i16) -> usize {
    let frames = (src.len() / 2).min(dst.len() / 2);
    for f in 0..frames {
        let sl = src[f * 2] as i32;
        let sr = src[f * 2 + 1] as i32;
        let ol = sl
            .wrapping_mul(gl0 as i32)
            .wrapping_add(sr.wrapping_mul(gr0 as i32))
            .wrapping_add(16384)
            >> 15;
        let or_ = sl
            .wrapping_mul(gl1 as i32)
            .wrapping_add(sr.wrapping_mul(gr1 as i32))
            .wrapping_add(16384)
            >> 15;
        dst[f * 2] = ol.clamp(-32768, 32767) as i16;
        dst[f * 2 + 1] = or_.clamp(-32768, 32767) as i16;
    }
    frames
}

fn ref_f32_fir(src: &[f32], coeffs: &[f32], dst: &mut [f32]) -> usize {
    let taps = coeffs.len();
    let out_n = dst.len();
    if taps == 0 || out_n == 0 || src.len() < out_n + taps - 1 {
        return 0;
    }
    for n in 0..out_n {
        let mut acc = 0.0f32;
        for k in 0..taps {
            let v = src[n + k];
            let sv = if v.is_finite() { v } else { 0.0 };
            acc += sv * coeffs[k];
        }
        dst[n] = acc;
    }
    out_n
}

fn ref_xaudio_mix_2x2(src: &[f32], into: &mut [f32], m0: f32, m1: f32, m2: f32, m3: f32) -> usize {
    let frames = (src.len() / 2).min(into.len() / 2);
    for f in 0..frames {
        let (l, r) = (src[f * 2], src[f * 2 + 1]);
        into[f * 2] += l * m0 + r * m1;
        into[f * 2 + 1] += l * m2 + r * m3;
    }
    frames
}

fn ref_xaudio_mix_1x2(src: &[f32], into: &mut [f32], m0: f32, m1: f32) -> usize {
    let frames = src.len().min(into.len() / 2);
    for f in 0..frames {
        let s = src[f];
        into[f * 2] += s * m0;
        into[f * 2 + 1] += s * m1;
    }
    frames
}

fn ref_apply_chan_vol(buf: &mut [f32], vol: f32, chan_vols: &[f32]) -> usize {
    let ch = chan_vols.len();
    if ch == 0 {
        return 0;
    }
    let frames = buf.len() / ch;
    for f in 0..frames {
        for c in 0..ch {
            buf[f * ch + c] *= vol * chan_vols[c];
        }
    }
    frames
}

fn ref_spatial_accum(src: &[f32], gains: &[f32], dst: &mut [f32]) -> usize {
    let ch = gains.len();
    if ch == 0 {
        return 0;
    }
    let frames = src.len().min(dst.len() / ch);
    for f in 0..frames {
        let s = if src[f].is_finite() { src[f] } else { 0.0 };
        for c in 0..ch {
            dst[f * ch + c] += s * gains[c];
        }
    }
    frames
}

fn ref_downmix_71(src: &[f32], dst: &mut [f32]) -> usize {
    use std::f32::consts::FRAC_1_SQRT_2;
    let frames = (src.len() / 8).min(dst.len() / 2);
    let san = |v: f32| if v.is_finite() { v } else { 0.0 };
    for f in 0..frames {
        let s = &src[f * 8..];
        let fl = san(s[0]);
        let fr = san(s[1]);
        let fc = san(s[2]) * FRAC_1_SQRT_2;
        let lfe = san(s[3]) * 0.5;
        let bl = san(s[4]) * FRAC_1_SQRT_2;
        let br = san(s[5]) * FRAC_1_SQRT_2;
        let sl = san(s[6]) * FRAC_1_SQRT_2;
        let sr = san(s[7]) * FRAC_1_SQRT_2;
        dst[f * 2] = ((fl + fc + lfe) + (bl + sl)) * 0.5;
        dst[f * 2 + 1] = ((fr + fc + lfe) + (br + sr)) * 0.5;
    }
    frames
}

fn ref_deinterleave_bytes(src: &[f32], left: &mut [u8], right: &mut [u8]) -> usize {
    let frames = (src.len() / 2).min(left.len() / 4).min(right.len() / 4);
    for f in 0..frames {
        left[f * 4..f * 4 + 4].copy_from_slice(&src[f * 2].to_le_bytes());
        right[f * 4..f * 4 + 4].copy_from_slice(&src[f * 2 + 1].to_le_bytes());
    }
    frames
}

fn assert_f32_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}[{i}]: got {g} (0x{:08x}) != want {w} (0x{:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[test]
fn env_toggle_parsing() {
    assert!(parse_enabled(None));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some("on")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("  OFF  ")));
}

#[test]
fn patch16_maddwd_parity_and_edges() {
    if !supported() {
        return;
    }
    assert_ne!(anchor(), 0);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    assert_eq!(i16_rms_energy_maddwd(&[]), 0);
    assert_eq!(
        i16_rms_energy_maddwd(&[i16::MIN; 257]),
        ref_i16_rms_energy(&[i16::MIN; 257])
    );
    for len in 0..=130 {
        let xs: Vec<i16> = (0..len).map(|_| rng.i16_mix()).collect();
        assert_eq!(i16_rms_energy_maddwd(&xs), ref_i16_rms_energy(&xs), "rms len={len}");
    }

    for taps in [1usize, 7, 16, 17, 32, 47, 64] {
        let coeffs: Vec<i16> = (0..taps).map(|_| ((rng.next() % 16000) as i16) - 8000).collect();
        for out_n in [0usize, 1, 7, 8, 15, 16, 65, 128] {
            let src_n = out_n + taps;
            let src: Vec<i16> = (0..src_n).map(|_| rng.i16_mix()).collect();
            let (mut g, mut w) = (vec![0i16; out_n], vec![0i16; out_n]);
            assert_eq!(i16_fir_maddwd(&src, &coeffs, &mut g), ref_i16_fir(&src, &coeffs, &mut w));
            assert_eq!(g, w, "i16_fir taps={taps} out_n={out_n}");
        }
    }
    assert_eq!(i16_fir_maddwd(&[1; 4], &[], &mut [0; 2]), 0);
    assert_eq!(i16_fir_maddwd(&[1; 3], &[1; 5], &mut [0; 2]), 0);

    for frames in 0..=67 {
        let src: Vec<i16> = (0..frames * 2).map(|_| rng.i16_mix()).collect();
        let (gl0, gr0, gl1, gr1) = (23170i16, -9830i16, 11469i16, 26214i16);
        let (mut g, mut w) = (vec![0i16; frames * 2], vec![0i16; frames * 2]);
        assert_eq!(
            i16_stereo_mix_maddwd(&src, &mut g, gl0, gr0, gl1, gr1),
            ref_i16_stereo_mix(&src, &mut w, gl0, gr0, gl1, gr1)
        );
        assert_eq!(g, w, "i16_stereo_mix frames={frames}");
    }
}

#[test]
fn f32_dsp_and_xaudio_parity() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);

    for taps in [1usize, 5, 16, 33] {
        let coeffs: Vec<f32> = (0..taps).map(|i| (i as f32 + 1.0) / (taps as f32 * 4.0)).collect();
        for out_n in [0usize, 1, 7, 8, 17, 64] {
            let mut src: Vec<f32> = (0..out_n + taps).map(|_| rng.f32_finite()).collect();
            if src.len() > 3 {
                src[1] = f32::NAN;
                src[2] = f32::INFINITY;
            }
            let (mut g, mut w) = (vec![0.0f32; out_n], vec![0.0f32; out_n]);
            assert_eq!(f32_fir_fma(&src, &coeffs, &mut g), ref_f32_fir(&src, &coeffs, &mut w));
            for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
                assert!(a.is_finite() && (a - b).abs() < 1e-5, "fir t={taps} n={out_n} [{i}]: {a} vs {b}");
            }
        }
    }

    for frames in 0..=67 {
        let src2: Vec<f32> = (0..frames * 2).map(|_| rng.f32_finite()).collect();
        let init2: Vec<f32> = (0..frames * 2).map(|_| rng.f32_finite()).collect();
        let (mut g2, mut w2) = (init2.clone(), init2.clone());
        assert_eq!(
            f32_xaudio_mix_2x2(&src2, &mut g2, 0.7, -0.25, 0.3, 0.85),
            ref_xaudio_mix_2x2(&src2, &mut w2, 0.7, -0.25, 0.3, 0.85)
        );
        assert_f32_bits_eq(&g2, &w2, "xaudio_mix_2x2");

        let src1: Vec<f32> = (0..frames).map(|_| rng.f32_finite()).collect();
        let (mut g1, mut w1) = (init2.clone(), init2.clone());
        assert_eq!(
            f32_xaudio_mix_1x2(&src1, &mut g1, 0.6, 0.8),
            ref_xaudio_mix_1x2(&src1, &mut w1, 0.6, 0.8)
        );
        assert_f32_bits_eq(&g1, &w1, "xaudio_mix_1x2");

        for ch in [1usize, 2, 4, 6, 8] {
            let vols: Vec<f32> = (0..ch).map(|c| 0.25 + c as f32 * 0.1).collect();
            let buf: Vec<f32> = (0..frames * ch).map(|_| rng.f32_finite()).collect();
            let (mut gv, mut wv) = (buf.clone(), buf.clone());
            assert_eq!(f32_apply_chan_vol(&mut gv, 0.75, &vols), ref_apply_chan_vol(&mut wv, 0.75, &vols));
            assert_f32_bits_eq(&gv, &wv, &format!("chan_vol ch={ch}"));
        }

        let sp_src: Vec<f32> = (0..frames).map(|_| rng.f32_mix()).collect();
        for ch in [2usize, 6, 8] {
            let gains: Vec<f32> = (0..ch).map(|c| 0.15 + c as f32 * 0.08).collect();
            let init: Vec<f32> = (0..frames * ch).map(|_| rng.f32_finite()).collect();
            let (mut gs, mut ws) = (init.clone(), init.clone());
            assert_eq!(f32_spatial_accum(&sp_src, &gains, &mut gs), ref_spatial_accum(&sp_src, &gains, &mut ws));
            assert_f32_bits_eq(&gs, &ws, &format!("spatial ch={ch}"));
        }

        let src71: Vec<f32> = (0..frames * 8).map(|_| rng.f32_mix()).collect();
        let (mut dm_g, mut dm_w) = (vec![0.0f32; frames * 2], vec![0.0f32; frames * 2]);
        assert_eq!(f32_downmix_71_to_stereo(&src71, &mut dm_g), ref_downmix_71(&src71, &mut dm_w));
        assert_f32_bits_eq(&dm_g, &dm_w, "downmix_71");

        let (mut lb_g, mut rb_g) = (vec![0xAAu8; frames * 4 + 1], vec![0xBBu8; frames * 4 + 1]);
        let (mut lb_w, mut rb_w) = (vec![0xAAu8; frames * 4 + 1], vec![0xBBu8; frames * 4 + 1]);
        assert_eq!(
            f32_deinterleave_bytes(&src2, &mut lb_g[1..], &mut rb_g[1..]),
            ref_deinterleave_bytes(&src2, &mut lb_w[1..], &mut rb_w[1..])
        );
        assert_eq!(lb_g, lb_w, "deint_bytes L frames={frames}");
        assert_eq!(rb_g, rb_w, "deint_bytes R frames={frames}");
    }
}

/// Alternating-order race returning `(rust_median_ns, blood_median_ns)`.
fn race(name: &str, calls: u32, mut rust_fn: impl FnMut(), mut blood_fn: impl FnMut()) {
    const TURNS: usize = 61;
    let mut r = Vec::with_capacity(TURNS);
    let mut b = Vec::with_capacity(TURNS);
    for turn in 0..TURNS {
        for slot in 0..2 {
            let is_blood = (slot + turn) & 1 == 1;
            let t0 = Instant::now();
            if is_blood {
                for _ in 0..calls {
                    blood_fn();
                }
                b.push(t0.elapsed().as_nanos() as f64 / f64::from(calls));
            } else {
                for _ in 0..calls {
                    rust_fn();
                }
                r.push(t0.elapsed().as_nanos() as f64 / f64::from(calls));
            }
        }
    }
    r.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    let rm = r[TURNS / 2];
    let bm = b[TURNS / 2];
    println!("| {name:<28} | {rm:8.1} ns | {bm:8.1} ns | {:5.2}x |", rm / bm);
}

#[test]
#[ignore]
fn pinned_core_bench() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    println!("| Kernel (median of 61 turns)  | Rust        | Blood v3    | Speedup |");
    println!("|------------------------------|-------------|-------------|---------|");

    let s16: Vec<i16> = (0..4096).map(|_| rng.i16_mix()).collect();
    let c16: Vec<i16> = (0..64).map(|_| ((rng.next() % 4000) as i16) - 2000).collect();
    let (mut f16_r, mut f16_b) = (vec![0i16; 1024], vec![0i16; 1024]);
    race(
        "i16_fir_maddwd (1024x64)",
        16,
        || { black_box(ref_i16_fir(black_box(&s16), black_box(&c16), black_box(&mut f16_r))); },
        || { black_box(i16_fir_maddwd(black_box(&s16), black_box(&c16), black_box(&mut f16_b))); },
    );
    race(
        "i16_rms_energy_maddwd (4096)",
        64,
        || { black_box(ref_i16_rms_energy(black_box(&s16))); },
        || { black_box(i16_rms_energy_maddwd(black_box(&s16))); },
    );
    let (mut m16_r, mut m16_b) = (vec![0i16; 4096], vec![0i16; 4096]);
    race(
        "i16_stereo_mix_maddwd (2kfr)",
        64,
        || { black_box(ref_i16_stereo_mix(black_box(&s16), black_box(&mut m16_r), 23170, -9830, 11469, 26214)); },
        || { black_box(i16_stereo_mix_maddwd(black_box(&s16), black_box(&mut m16_b), 23170, -9830, 11469, 26214)); },
    );

    let sf: Vec<f32> = (0..4096).map(|_| rng.f32_finite()).collect();
    let cf: Vec<f32> = (0..64).map(|_| 0.015625f32).collect();
    let (mut ff_r, mut ff_b) = (vec![0.0f32; 1024], vec![0.0f32; 1024]);
    race(
        "f32_fir_fma (1024x64)",
        16,
        || { black_box(ref_f32_fir(black_box(&sf), black_box(&cf), black_box(&mut ff_r))); },
        || { black_box(f32_fir_fma(black_box(&sf), black_box(&cf), black_box(&mut ff_b))); },
    );

    let (mut xm2_r, mut xm2_b) = (vec![0.0f32; 960], vec![0.0f32; 960]);
    race(
        "xaudio_mix_2x2 (480fr)",
        128,
        || { black_box(ref_xaudio_mix_2x2(black_box(&sf[..960]), black_box(&mut xm2_r), 0.7, -0.25, 0.3, 0.85)); },
        || { black_box(f32_xaudio_mix_2x2(black_box(&sf[..960]), black_box(&mut xm2_b), 0.7, -0.25, 0.3, 0.85)); },
    );
    race(
        "xaudio_mix_1x2 (480fr)",
        128,
        || { black_box(ref_xaudio_mix_1x2(black_box(&sf[..480]), black_box(&mut xm2_r), 0.6, 0.8)); },
        || { black_box(f32_xaudio_mix_1x2(black_box(&sf[..480]), black_box(&mut xm2_b), 0.6, 0.8)); },
    );

    for ch in [2usize, 8] {
        let vols = vec![0.8f32; ch];
        let src_v = &sf[..480 * ch];
        let mut vr = src_v.to_vec();
        let mut vb = src_v.to_vec();
        race(
            &format!("apply_chan_vol (480fr {ch}ch)"),
            64,
            || { vr.copy_from_slice(src_v); black_box(ref_apply_chan_vol(black_box(&mut vr), 0.75, black_box(&vols))); },
            || { vb.copy_from_slice(src_v); black_box(f32_apply_chan_vol(black_box(&mut vb), 0.75, black_box(&vols))); },
        );
        let mut sr = vec![0.0f32; 480 * ch];
        let mut sb = vec![0.0f32; 480 * ch];
        race(
            &format!("spatial_accum (480fr {ch}ch)"),
            64,
            || { black_box(ref_spatial_accum(black_box(&sf[..480]), black_box(&vols), black_box(&mut sr))); },
            || { black_box(f32_spatial_accum(black_box(&sf[..480]), black_box(&vols), black_box(&mut sb))); },
        );
    }

    let (mut dm_r, mut dm_b) = (vec![0.0f32; 960], vec![0.0f32; 960]);
    race(
        "downmix_71_to_stereo (480fr)",
        64,
        || { black_box(ref_downmix_71(black_box(&sf[..3840]), black_box(&mut dm_r))); },
        || { black_box(f32_downmix_71_to_stereo(black_box(&sf[..3840]), black_box(&mut dm_b))); },
    );

    let (mut lb_r, mut rb_r) = (vec![0u8; 3840], vec![0u8; 3840]);
    let (mut lb_b, mut rb_b) = (vec![0u8; 3840], vec![0u8; 3840]);
    race(
        "deinterleave_bytes (960fr)",
        128,
        || { black_box(ref_deinterleave_bytes(black_box(&sf[..1920]), black_box(&mut lb_r), black_box(&mut rb_r))); },
        || { black_box(f32_deinterleave_bytes(black_box(&sf[..1920]), black_box(&mut lb_b), black_box(&mut rb_b))); },
    );
}
