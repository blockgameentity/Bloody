//! Exhaustive parity tests and pinned-core Rust-vs-Blood benchmarks
//! for `blood/kernels/audio_dsp_v2.blood` (W12-02: Patch #14/#15 AVX2 audio DSP).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::audio_dsp_v2::{
    anchor, f32_downmix_51_to_stereo, f32_mix_gain_accum, f32_peak_silence, f32_sanitize_blendv,
    f32_soft_clip, f32_to_i16_pcm, f32_to_u8_pcm, f32_to_u16_pcm, parse_enabled, pcm_i16_bswap,
    pcm_i16_pack_peak_le, pcm_i16_to_f32_deinterleave, supported, u8_gate_blendv,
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
            9 => f32::MIN_POSITIVE,
            10 => 1.0,
            11 => -1.0,
            12 => 1.5,
            13 => -1.5,
            14 => 0.5 / 32768.0,
            15 => -0.5 / 32768.0,
            _ => ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.5,
        }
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
    fn u8_val(&mut self) -> u8 {
        (self.next() & 0xff) as u8
    }
}

fn special_f32s() -> [f32; 22] {
    [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_5678),
        f32::from_bits(0x7f80_0001),
        -1.0001,
        -1.0,
        -0.85,
        -0.5 / 32768.0,
        0.49999997 / 32768.0,
        0.85,
        1.0,
        32767.5 / 32768.0,
    ]
}

fn ref_f32_to_u8(src: &[f32], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    for i in 0..n {
        let v = src[i];
        let sv = if v.is_finite() { v } else { 0.0 };
        let x = sv * 127.5 + 127.5;
        let y = x.clamp(0.0, 255.0);
        dst[i] = (y + 0.49999997) as u8;
    }
    n
}

fn ref_f32_to_u16(src: &[f32], dst: &mut [u16]) -> usize {
    let n = src.len().min(dst.len());
    for i in 0..n {
        let v = src[i];
        let sv = if v.is_finite() { v } else { 0.0 };
        let x = sv * 32767.5 + 32767.5;
        let y = x.clamp(0.0, 65535.0);
        dst[i] = (y + 0.49999997) as u16;
    }
    n
}

fn ref_f32_to_i16(src: &[f32], dst: &mut [i16]) -> usize {
    let n = src.len().min(dst.len());
    for i in 0..n {
        let v = src[i];
        let sv = if v.is_nan() { 0.0 } else { v };
        let x = sv * 32768.0;
        let y = x.clamp(-32768.0, 32767.0);
        let h = if y < 0.0 { -0.49999997 } else { 0.49999997 };
        dst[i] = (y + h) as i32 as i16;
    }
    n
}

fn ref_sanitize(src: &[f32], dst: &mut [f32]) -> Option<bool> {
    if src.len() != dst.len() {
        return None;
    }
    let mut active = false;
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        if v.is_finite() {
            *o = v;
            if v != 0.0 {
                active = true;
            }
        } else {
            *o = 0.0;
        }
    }
    Some(active)
}

fn ref_soft_clip(src: &[f32], dst: &mut [f32], threshold: f32, ceiling: f32) -> usize {
    if !threshold.is_finite() || !ceiling.is_finite() || threshold < 0.0 || ceiling <= threshold {
        return 0;
    }
    let n = src.len().min(dst.len());
    let range = ceiling - threshold;
    let inv_range = 1.0 / range;
    for i in 0..n {
        let raw = src[i];
        let san = if raw.is_finite() { raw } else { 0.0 };
        let mag = f32::from_bits(san.to_bits() & 0x7fff_ffff);
        if mag > threshold {
            let over = (mag - threshold) * inv_range;
            let shaped = threshold + range * (over / (1.0 + over));
            dst[i] = f32::from_bits(shaped.to_bits() | (san.to_bits() & 0x8000_0000));
        } else {
            dst[i] = san;
        }
    }
    n
}

fn ref_mix_gain_accum(src: &[f32], dst: &mut [f32], gain: f32) -> usize {
    let n = src.len().min(dst.len());
    for i in 0..n {
        let sv = if src[i].is_finite() { src[i] } else { 0.0 };
        dst[i] += sv * gain;
    }
    n
}

fn ref_peak_silence(src: &[f32]) -> (f32, bool) {
    let mut peak = 0.0_f32;
    let mut active = false;
    for &v in src {
        if v.is_finite() {
            if v != 0.0 {
                active = true;
            }
            let mag = v.abs();
            if mag > peak {
                peak = mag;
            }
        }
    }
    (peak, active)
}

fn ref_pcm_i16_pack_peak_le(src: &[i16], dst: &mut [u8]) -> i16 {
    let n = src.len().min(dst.len() / 2);
    let mut peak = 0i16;
    for (s, pair) in src[..n].iter().zip(dst[..n * 2].as_chunks_mut::<2>().0) {
        peak = peak.max(s.saturating_abs());
        pair.copy_from_slice(&s.to_le_bytes());
    }
    peak
}

fn ref_pcm_i16_bswap(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len()) & !1;
    let mut i = 0;
    while i < n {
        dst[i] = src[i + 1];
        dst[i + 1] = src[i];
        i += 2;
    }
    n
}

fn ref_u8_gate_blendv(a: &[u8], b: &[u8], mask: &[u8], dst: &mut [u8]) -> usize {
    let n = a.len().min(b.len()).min(mask.len()).min(dst.len());
    for i in 0..n {
        dst[i] = if (mask[i] & 0x80) != 0 { b[i] } else { a[i] };
    }
    n
}

fn ref_pcm_i16_to_f32_deinterleave(src: &[i16], left: &mut [f32], right: &mut [f32]) -> usize {
    let frames = (src.len() / 2).min(left.len()).min(right.len());
    let inv = 1.0_f32 / 32768.0_f32;
    for f in 0..frames {
        left[f] = src[f * 2] as f32 * inv;
        right[f] = src[f * 2 + 1] as f32 * inv;
    }
    frames
}

fn ref_downmix_51(src: &[f32], dst: &mut [f32]) -> usize {
    use std::f32::consts::FRAC_1_SQRT_2;
    let frames = (src.len() / 6).min(dst.len() / 2);
    for f in 0..frames {
        let s = &src[f * 6..];
        let san = |v: f32| if v.is_finite() { v } else { 0.0 };
        let fl = san(s[0]);
        let fr = san(s[1]);
        let fc = san(s[2]) * FRAC_1_SQRT_2;
        let lfe = san(s[3]) * 0.5;
        let sl = san(s[4]) * FRAC_1_SQRT_2;
        let sr = san(s[5]) * FRAC_1_SQRT_2;
        dst[f * 2] = (fl + fc + lfe + sl) * FRAC_1_SQRT_2;
        dst[f * 2 + 1] = (fr + fc + lfe + sr) * FRAC_1_SQRT_2;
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
    assert!(!parse_enabled(Some("  FALSE  ")));
}

#[test]
fn edge_lengths_and_specials_parity() {
    if !supported() {
        return;
    }
    assert_ne!(anchor(), 0);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let specials = special_f32s();

    // Test every length 0..=515 for PCM conversions, sanitize, soft-clip, mix, peak, bswap, gate.
    for len in 0..=515usize {
        let mut fs = Vec::with_capacity(len);
        let mut is = Vec::with_capacity(len);
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        let mut mask = Vec::with_capacity(len);
        for i in 0..len {
            fs.push(if i < specials.len() { specials[i] } else { rng.f32_mix() });
            is.push(rng.i16_mix());
            a.push(rng.u8_val());
            b.push(rng.u8_val());
            mask.push(match i & 3 {
                0 => 0x00,
                1 => 0x7f,
                2 => 0x80,
                _ => 0xff,
            });
        }

        let (mut u8_g, mut u8_w) = (vec![0xAAu8; len], vec![0xAAu8; len]);
        assert_eq!(f32_to_u8_pcm(&fs, &mut u8_g), ref_f32_to_u8(&fs, &mut u8_w));
        assert_eq!(u8_g, u8_w, "f32_to_u8_pcm len={len}");

        let (mut u16_g, mut u16_w) = (vec![0xAAAAu16; len], vec![0xAAAAu16; len]);
        assert_eq!(f32_to_u16_pcm(&fs, &mut u16_g), ref_f32_to_u16(&fs, &mut u16_w));
        assert_eq!(u16_g, u16_w, "f32_to_u16_pcm len={len}");

        let (mut i16_g, mut i16_w) = (vec![0x5555i16; len], vec![0x5555i16; len]);
        assert_eq!(f32_to_i16_pcm(&fs, &mut i16_g), ref_f32_to_i16(&fs, &mut i16_w));
        assert_eq!(i16_g, i16_w, "f32_to_i16_pcm len={len}");

        let (mut san_g, mut san_w) = (vec![1.0f32; len], vec![1.0f32; len]);
        assert_eq!(f32_sanitize_blendv(&fs, &mut san_g), ref_sanitize(&fs, &mut san_w));
        assert_f32_bits_eq(&san_g, &san_w, "sanitize");

        let (mut sc_g, mut sc_w) = (vec![0.0f32; len], vec![0.0f32; len]);
        assert_eq!(f32_soft_clip(&fs, &mut sc_g, 0.85, 0.95), ref_soft_clip(&fs, &mut sc_w, 0.85, 0.95));
        assert_f32_bits_eq(&sc_g, &sc_w, "soft_clip");

        let mut mg: Vec<f32> = (0..len).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let mut mw = mg.clone();
        assert_eq!(f32_mix_gain_accum(&fs, &mut mg, 0.625), ref_mix_gain_accum(&fs, &mut mw, 0.625));
        assert_f32_bits_eq(&mg, &mw, "mix_gain_accum");

        let (pg, ag) = f32_peak_silence(&fs);
        let (pw, aw) = ref_peak_silence(&fs);
        assert_eq!((pg.to_bits(), ag), (pw.to_bits(), aw), "peak_silence len={len}");

        let (mut pk_g, mut pk_w) = (vec![0xCCu8; len * 2], vec![0xCCu8; len * 2]);
        assert_eq!(
            pcm_i16_pack_peak_le(&is, &mut pk_g),
            ref_pcm_i16_pack_peak_le(&is, &mut pk_w),
            "pcm_i16_pack_peak_le peak len={len}"
        );
        assert_eq!(pk_g, pk_w, "pcm_i16_pack_peak_le bytes len={len}");

        let (mut bs_g, mut bs_w) = (vec![0xEEu8; len], vec![0xEEu8; len]);
        assert_eq!(pcm_i16_bswap(&a, &mut bs_g), ref_pcm_i16_bswap(&a, &mut bs_w));
        assert_eq!(bs_g, bs_w, "pcm_i16_bswap len={len}");

        let (mut gt_g, mut gt_w) = (vec![0u8; len], vec![0u8; len]);
        assert_eq!(u8_gate_blendv(&a, &b, &mask, &mut gt_g), ref_u8_gate_blendv(&a, &b, &mask, &mut gt_w));
        assert_eq!(gt_g, gt_w, "u8_gate_blendv len={len}");

        let frames = len / 2;
        let (mut lg, mut rg) = (vec![0.0f32; frames], vec![0.0f32; frames]);
        let (mut lw, mut rw) = (vec![0.0f32; frames], vec![0.0f32; frames]);
        assert_eq!(
            pcm_i16_to_f32_deinterleave(&is, &mut lg, &mut rg),
            ref_pcm_i16_to_f32_deinterleave(&is, &mut lw, &mut rw)
        );
        assert_f32_bits_eq(&lg, &lw, "deint_l");
        assert_f32_bits_eq(&rg, &rw, "deint_r");

        let f51 = len / 6;
        let (mut dm_g, mut dm_w) = (vec![0.0f32; f51 * 2], vec![0.0f32; f51 * 2]);
        assert_eq!(f32_downmix_51_to_stereo(&fs, &mut dm_g), ref_downmix_51(&fs, &mut dm_w));
        assert_f32_bits_eq(&dm_g, &dm_w, "downmix_51");
    }
}

#[test]
fn silence_and_invalid_args() {
    if !supported() {
        return;
    }
    let only_bad_and_zero = [0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::NAN, 0.0];
    let mut dst = vec![1.0; only_bad_and_zero.len()];
    assert_eq!(f32_sanitize_blendv(&only_bad_and_zero, &mut dst), Some(false));
    assert_eq!(f32_peak_silence(&only_bad_and_zero), (0.0, false));
    assert_eq!(f32_sanitize_blendv(&only_bad_and_zero, &mut dst[..3]), None);
    assert_eq!(f32_soft_clip(&only_bad_and_zero, &mut dst, -0.1, 0.9), 0);
    assert_eq!(f32_soft_clip(&only_bad_and_zero, &mut dst, 0.9, 0.9), 0);
    assert_eq!(f32_soft_clip(&only_bad_and_zero, &mut dst, f32::NAN, 0.9), 0);
    assert_eq!(pcm_i16_pack_peak_le(&[i16::MIN; 37], &mut [0u8; 74]), i16::MAX);
}

#[test]
fn deterministic_fuzz_random_lengths() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    for _ in 0..200 {
        let len = (rng.next() as usize) % 2049;
        let fs: Vec<f32> = (0..len).map(|_| rng.f32_mix()).collect();
        let (mut g, mut w) = (vec![0u8; len], vec![0u8; len]);
        assert_eq!(f32_to_u8_pcm(&fs, &mut g), ref_f32_to_u8(&fs, &mut w));
        assert_eq!(g, w);
        let (mut sg, mut sw) = (vec![0i16; len], vec![0i16; len]);
        assert_eq!(f32_to_i16_pcm(&fs, &mut sg), ref_f32_to_i16(&fs, &mut sw));
        assert_eq!(sg, sw);
        let (mut ug, mut uw) = (vec![0u16; len], vec![0u16; len]);
        assert_eq!(f32_to_u16_pcm(&fs, &mut ug), ref_f32_to_u16(&fs, &mut uw));
        assert_eq!(ug, uw);
    }
}

fn bench<F: FnMut()>(iters: u32, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(5) {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_nanos() as f64 / iters as f64
}

#[test]
#[ignore]
fn pinned_core_bench() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    let n = 4096usize;
    let iters = 2000u32;
    let fs: Vec<f32> = (0..n).map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.2).collect();
    let is: Vec<i16> = (0..n).map(|_| rng.i16_mix()).collect();
    let a: Vec<u8> = (0..n).map(|_| rng.u8_val()).collect();
    let b: Vec<u8> = (0..n).map(|_| rng.u8_val()).collect();
    let mask: Vec<u8> = (0..n).map(|_| rng.u8_val()).collect();
    let src51: Vec<f32> = (0..n * 6).map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0).collect();

    let report = |name: &str, rust_ns: f64, blood_ns: f64| {
        println!("| {name:<28} | {rust_ns:8.1} ns | {blood_ns:8.1} ns | {:5.2}x |", rust_ns / blood_ns);
    };
    println!("| Kernel (N={n})               | Rust        | Blood v2    | Speedup |");
    println!("|------------------------------|-------------|-------------|---------|");

    let (mut u8_r, mut u8_b) = (vec![0u8; n], vec![0u8; n]);
    report("f32_to_u8_pcm", bench(iters, || { black_box(ref_f32_to_u8(black_box(&fs), black_box(&mut u8_r))); }), bench(iters, || { black_box(f32_to_u8_pcm(black_box(&fs), black_box(&mut u8_b))); }));

    let (mut u16_r, mut u16_b) = (vec![0u16; n], vec![0u16; n]);
    report("f32_to_u16_pcm", bench(iters, || { black_box(ref_f32_to_u16(black_box(&fs), black_box(&mut u16_r))); }), bench(iters, || { black_box(f32_to_u16_pcm(black_box(&fs), black_box(&mut u16_b))); }));

    let (mut i16_r, mut i16_b) = (vec![0i16; n], vec![0i16; n]);
    report("f32_to_i16_pcm", bench(iters, || { black_box(ref_f32_to_i16(black_box(&fs), black_box(&mut i16_r))); }), bench(iters, || { black_box(f32_to_i16_pcm(black_box(&fs), black_box(&mut i16_b))); }));

    let (mut sf_r, mut sf_b) = (vec![0.0f32; n], vec![0.0f32; n]);
    report("f32_sanitize_blendv", bench(iters, || { black_box(ref_sanitize(black_box(&fs), black_box(&mut sf_r))); }), bench(iters, || { black_box(f32_sanitize_blendv(black_box(&fs), black_box(&mut sf_b))); }));
    report("f32_soft_clip", bench(iters, || { black_box(ref_soft_clip(black_box(&fs), black_box(&mut sf_r), 0.85, 0.95)); }), bench(iters, || { black_box(f32_soft_clip(black_box(&fs), black_box(&mut sf_b), 0.85, 0.95)); }));
    report("f32_mix_gain_accum", bench(iters, || { black_box(ref_mix_gain_accum(black_box(&fs), black_box(&mut sf_r), 0.7)); }), bench(iters, || { black_box(f32_mix_gain_accum(black_box(&fs), black_box(&mut sf_b), 0.7)); }));
    report("f32_peak_silence", bench(iters, || { black_box(ref_peak_silence(black_box(&fs))); }), bench(iters, || { black_box(f32_peak_silence(black_box(&fs))); }));

    let (mut pk_r, mut pk_b) = (vec![0u8; n * 2], vec![0u8; n * 2]);
    report("pcm_i16_pack_peak_le (4096)", bench(iters, || { black_box(ref_pcm_i16_pack_peak_le(black_box(&is), black_box(&mut pk_r))); }), bench(iters, || { black_box(pcm_i16_pack_peak_le(black_box(&is), black_box(&mut pk_b))); }));

    let is128 = &is[..128];
    let (mut pk128_r, mut pk128_b) = (vec![0u8; 256], vec![0u8; 256]);
    report("pcm_i16_pack_peak_le (128)", bench(iters * 8, || { black_box(ref_pcm_i16_pack_peak_le(black_box(is128), black_box(&mut pk128_r))); }), bench(iters * 8, || { black_box(pcm_i16_pack_peak_le(black_box(is128), black_box(&mut pk128_b))); }));

    let (mut bs_r, mut bs_b) = (vec![0u8; n], vec![0u8; n]);
    report("pcm_i16_bswap", bench(iters, || { black_box(ref_pcm_i16_bswap(black_box(&a), black_box(&mut bs_r))); }), bench(iters, || { black_box(pcm_i16_bswap(black_box(&a), black_box(&mut bs_b))); }));
    report("u8_gate_blendv", bench(iters, || { black_box(ref_u8_gate_blendv(black_box(&a), black_box(&b), black_box(&mask), black_box(&mut bs_r))); }), bench(iters, || { black_box(u8_gate_blendv(black_box(&a), black_box(&b), black_box(&mask), black_box(&mut bs_b))); }));

    let (mut l_r, mut r_r) = (vec![0.0f32; n / 2], vec![0.0f32; n / 2]);
    let (mut l_b, mut r_b) = (vec![0.0f32; n / 2], vec![0.0f32; n / 2]);
    report("pcm_i16_to_f32_deinterleave", bench(iters, || { black_box(ref_pcm_i16_to_f32_deinterleave(black_box(&is), black_box(&mut l_r), black_box(&mut r_r))); }), bench(iters, || { black_box(pcm_i16_to_f32_deinterleave(black_box(&is), black_box(&mut l_b), black_box(&mut r_b))); }));

    let (mut dm_r, mut dm_b) = (vec![0.0f32; n * 2], vec![0.0f32; n * 2]);
    report("f32_downmix_51_to_stereo", bench(iters / 2, || { black_box(ref_downmix_51(black_box(&src51), black_box(&mut dm_r))); }), bench(iters / 2, || { black_box(f32_downmix_51_to_stereo(black_box(&src51), black_box(&mut dm_b))); }));
}
