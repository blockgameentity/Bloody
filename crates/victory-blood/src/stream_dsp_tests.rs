use super::*;

fn ref_fft(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
    let bits = FFT_N.trailing_zeros();
    let (cos, sin): (Vec<f32>, Vec<f32>) = (0..FFT_N / 2)
        .map(|k| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / FFT_N as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .unzip();
    for i in 0..FFT_N {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { -1.0_f32 } else { 1.0_f32 };
    let mut len = 2;
    while len <= FFT_N {
        let half = len / 2;
        let step = FFT_N / len;
        for start in (0..FFT_N).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (cos[k * step], sign * sin[k * step]);
                let (a, b) = (start + k, start + k + half);
                let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - br;
                im[b] = im[a] - bi;
                re[a] += br;
                im[a] += bi;
            }
        }
        len *= 2;
    }
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

#[test]
fn fft2048_is_bit_exact_fwd_and_inv() {
    if !supported() {
        return;
    }
    assert_ne!(anchor(), 0);
    for inverse in [false, true] {
        for seed in [1u64, 42, 0x1234_5678] {
            let re_src = noise(FFT_N, seed);
            let im_src = noise(FFT_N, seed ^ 0xbeef);
            let mut re_ref: [f32; FFT_N] = re_src.clone().try_into().unwrap();
            let mut im_ref: [f32; FFT_N] = im_src.clone().try_into().unwrap();
            let mut re_got = re_ref;
            let mut im_got = im_ref;
            ref_fft(&mut re_ref, &mut im_ref, inverse);
            assert!(fft2048(&mut re_got, &mut im_got, inverse));
            for i in 0..FFT_N {
                assert_eq!(
                    re_got[i].to_bits(),
                    re_ref[i].to_bits(),
                    "re mismatch inverse={inverse} seed={seed} i={i}: {} vs {}",
                    re_got[i],
                    re_ref[i]
                );
                assert_eq!(
                    im_got[i].to_bits(),
                    im_ref[i].to_bits(),
                    "im mismatch inverse={inverse} seed={seed} i={i}: {} vs {}",
                    im_got[i],
                    im_ref[i]
                );
            }
        }
    }
}

#[test]
fn convolve_step_matches_scalar_reference_bit_for_bit() {
    if !supported() {
        return;
    }
    let parts = 8usize;
    let h_re = noise(parts * FFT_B, 0x1111);
    let h_im = noise(parts * FFT_B, 0x2222);
    let mut x_re_ref = vec![0.0_f32; parts * FFT_B];
    let mut x_im_ref = vec![0.0_f32; parts * FFT_B];
    let mut x_re_bld = x_re_ref.clone();
    let mut x_im_bld = x_im_ref.clone();
    let mut re_scr = [0.0_f32; FFT_N];
    let mut im_scr = [0.0_f32; FFT_N];
    let (mut head, mut quiet_ref, mut quiet_bld) = (0usize, usize::MAX, usize::MAX);
    let scale = 2.0_f32 / FFT_N as f32;

    for step in 0..14usize {
        let mut input = if step < 4 || step == 6 {
            noise(FFT_B, 0x5000 + step as u64)
        } else {
            vec![0.0_f32; FFT_B]
        };
        if step == 1 {
            input[7] = f32::NAN;
            input[513] = f32::INFINITY;
            input[1023] = -0.0;
        }
        if step == 5 {
            input[12] = -0.0;
            input[99] = f32::NEG_INFINITY;
        }
        head = (head + 1) % parts;
        let slot = head * FFT_B;
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        quiet_ref = if silent { quiet_ref.saturating_add(1) } else { 0 };
        let mut out_ref = vec![0.0_f32; FFT_B];
        if silent {
            x_re_ref[slot..slot + FFT_B].fill(0.0);
            x_im_ref[slot..slot + FFT_B].fill(0.0);
            if quiet_ref < parts {
                let mut yr = [0.0_f32; FFT_N];
                let mut yi = [0.0_f32; FFT_N];
                for k in 0..parts {
                    let x = ((head + parts - k) % parts) * FFT_B;
                    let h = k * FFT_B;
                    for b in 0..FFT_B {
                        yr[b] += x_re_ref[x + b] * h_re[h + b] - x_im_ref[x + b] * h_im[h + b];
                        yi[b] += x_re_ref[x + b] * h_im[h + b] + x_im_ref[x + b] * h_re[h + b];
                    }
                }
                for b in 1..FFT_B {
                    yr[FFT_N - b] = yr[b];
                    yi[FFT_N - b] = -yi[b];
                }
                yi[0] = 0.0;
                ref_fft(&mut yr, &mut yi, true);
                for i in 0..FFT_B {
                    out_ref[i] = yr[FFT_B + i] * scale;
                }
            }
        } else {
            let mut re = [0.0_f32; FFT_N];
            let mut im = [0.0_f32; FFT_N];
            for (r, &v) in re.iter_mut().zip(&input) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            ref_fft(&mut re, &mut im, false);
            x_re_ref[slot..slot + FFT_B].copy_from_slice(&re[..FFT_B]);
            x_im_ref[slot..slot + FFT_B].copy_from_slice(&im[..FFT_B]);
            let mut yr = [0.0_f32; FFT_N];
            let mut yi = [0.0_f32; FFT_N];
            for k in 0..parts {
                let x = ((head + parts - k) % parts) * FFT_B;
                let h = k * FFT_B;
                for b in 0..FFT_B {
                    yr[b] += x_re_ref[x + b] * h_re[h + b] - x_im_ref[x + b] * h_im[h + b];
                    yi[b] += x_re_ref[x + b] * h_im[h + b] + x_im_ref[x + b] * h_re[h + b];
                }
            }
            for b in 1..FFT_B {
                yr[FFT_N - b] = yr[b];
                yi[FFT_N - b] = -yi[b];
            }
            yi[0] = 0.0;
            ref_fft(&mut yr, &mut yi, true);
            for i in 0..FFT_B {
                out_ref[i] = yr[FFT_B + i] * scale;
            }
        }

        let mut out_bld = vec![1.0_f32; FFT_B];
        let outcome = convolve_step(
            &input,
            &mut out_bld,
            &mut x_re_bld,
            &mut x_im_bld,
            &h_re,
            &h_im,
            &mut re_scr,
            &mut im_scr,
            head,
            parts,
            quiet_bld.saturating_add(1),
            scale,
        )
        .expect("blood convolve_step");
        quiet_bld = match outcome {
            ConvolveOutcome::Active => 0,
            ConvolveOutcome::Quiet | ConvolveOutcome::Tail => quiet_bld.saturating_add(1),
        };
        assert_eq!(quiet_bld, quiet_ref, "step {step} quiet mismatch");
        for i in 0..FFT_B {
            assert_eq!(
                out_bld[i].to_bits(),
                out_ref[i].to_bits(),
                "step {step} sample {i}: {} vs {}",
                out_bld[i],
                out_ref[i]
            );
        }
    }
}

#[test]
fn cmac_matches_scalar_reference_bit_for_bit() {
    if !supported() {
        return;
    }
    let parts = 12usize;
    let x_re = noise(parts * FFT_B, 0x3333);
    let x_im = noise(parts * FFT_B, 0x4444);
    let h_re = noise(parts * FFT_B, 0x5555);
    let h_im = noise(parts * FFT_B, 0x6666);
    for head in [0usize, 1, 5, 11] {
        let mut yr_ref = vec![0.0_f32; FFT_B];
        let mut yi_ref = vec![0.0_f32; FFT_B];
        for k in 0..parts {
            let x = ((head + parts - k) % parts) * FFT_B;
            let h = k * FFT_B;
            for b in 0..FFT_B {
                yr_ref[b] += x_re[x + b] * h_re[h + b] - x_im[x + b] * h_im[h + b];
                yi_ref[b] += x_re[x + b] * h_im[h + b] + x_im[x + b] * h_re[h + b];
            }
        }
        let mut yr_got = vec![0.0_f32; FFT_B];
        let mut yi_got = vec![0.0_f32; FFT_B];
        assert!(cmac(&x_re, &x_im, &h_re, &h_im, head, parts, &mut yr_got, &mut yi_got));
        assert!(yr_ref.iter().zip(&yr_got).all(|(a, b)| a.to_bits() == b.to_bits()), "head={head} yr");
        assert!(yi_ref.iter().zip(&yi_got).all(|(a, b)| a.to_bits() == b.to_bits()), "head={head} yi");
    }
}

#[test]
fn audio_helpers_are_bit_exact() {
    if !supported() {
        return;
    }
    let mut src = noise(259, 0xaaaa);
    src[0] = f32::NAN;
    src[17] = f32::INFINITY;
    src[258] = f32::NEG_INFINITY;
    src[5] = -0.0;
    let mut dst = vec![0.0_f32; src.len()];
    assert!(sanitize_f32(&src, &mut dst));
    for (a, b) in src.iter().zip(&dst) {
        let want = if a.is_finite() { *a } else { 0.0 };
        assert_eq!(b.to_bits(), want.to_bits());
    }
    let st = noise(2 * 37, 0xbbbb);
    let (mut l, mut r) = (vec![0.0_f32; 37], vec![0.0_f32; 37]);
    assert!(deinterleave_f32(&st, &mut l, &mut r));
    for i in 0..37 {
        assert_eq!(l[i].to_bits(), st[2 * i].to_bits());
        assert_eq!(r[i].to_bits(), st[2 * i + 1].to_bits());
    }
    let bleed = 0.28_f32;
    let norm = 1.0_f32 / (1.0_f32 + bleed);
    let mut cf_ref = noise(2 * 19, 0xcccc);
    let mut cf_bld = cf_ref.clone();
    for f in cf_ref.as_chunks_mut::<2>().0 {
        let (l, r) = (f[0], f[1]);
        f[0] = (l + bleed * r) * norm;
        f[1] = (r + bleed * l) * norm;
    }
    assert!(crossfeed_f32(&mut cf_bld, bleed, norm));
    for (a, b) in cf_ref.iter().zip(&cf_bld) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let mut rs_src = noise(2 * 441, 0xdddd);
    rs_src[10] = f32::NAN;
    let (sr, dr) = (44_100u32, 48_000u32);
    let dst_frames = (441u64 * u64::from(dr)).div_ceil(u64::from(sr)) as usize;
    let mut rs_bld = vec![0.0_f32; dst_frames * 2];
    assert!(resample_stereo_f32(&rs_src, sr, dr, &mut rs_bld));
    let step = f64::from(sr) / f64::from(dr);
    for df in 0..dst_frames {
        let pos = df as f64 * step;
        let i0 = (pos as usize).min(440);
        let i1 = (i0 + 1).min(440);
        let frac = (pos - i0 as f64) as f32;
        for c in 0..2 {
            let a = if rs_src[i0 * 2 + c].is_finite() { rs_src[i0 * 2 + c] } else { 0.0 };
            let b = if rs_src[i1 * 2 + c].is_finite() { rs_src[i1 * 2 + c] } else { 0.0 };
            assert_eq!(rs_bld[df * 2 + c].to_bits(), (a + (b - a) * frac).to_bits());
        }
    }
}

#[test]
fn invalid_lengths_are_rejected_without_trapping() {
    if !supported() {
        return;
    }
    assert!(!sanitize_f32(&[1.0; 8], &mut [0.0; 7]));
    assert!(!deinterleave_f32(&[1.0; 7], &mut [0.0; 4], &mut [0.0; 4]));
    assert!(!crossfeed_f32(&mut [0.0; 3], 0.28, 0.78));
    assert!(!resample_stereo_f32(&[0.0; 8], 0, 48_000, &mut [0.0; 8]));
    assert!(!resample_stereo_f32(&[0.0; 8], 48_000, 0, &mut [0.0; 8]));
    assert!(!cmac(&[], &[], &[], &[], 0, 0, &mut [], &mut []));
    assert!(convolve_step(
        &[0.0; 16],
        &mut [0.0; 16],
        &mut [],
        &mut [],
        &[],
        &[],
        &mut [0.0; FFT_N],
        &mut [0.0; FFT_N],
        0,
        0,
        0,
        1.0
    ).is_none());
}
