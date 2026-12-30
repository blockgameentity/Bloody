//! Exhaustive bit-exact parity tests & pinned-core benchmarks for `victory_blood::rgba_scan_v2` (W13-05).

use victory_blood::{rgba_scan, rgba_scan_v2};
use victory_blood::rgba_scan_v2::{
    CLASS_ALL_BYTES_ZERO, CLASS_ALL_SAME, CLASS_ALPHA_ALL_255, CLASS_ALPHA_ALL_ZERO,
    CLASS_RGB_ALL_ZERO, Rgba8ColorScan, Rgba8DiffSadBounds, Rgba8Summary,
};

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 16) as u32
}

fn make_random_rgba(px: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; px * 4];
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    for chunk in out.as_chunks_mut::<4>().0 {
        *chunk = next_u32(&mut rng).to_le_bytes();
    }
    out
}

fn ref_summary(rgba: &[u8]) -> Rgba8Summary {
    let (chunks, _) = rgba.as_chunks::<4>();
    let Some(&first) = chunks.first() else {
        return Rgba8Summary::default();
    };
    let luma_of = |px: &[u8; 4]| -> f32 {
        (0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])) / 255.0
    };
    let mut min = first;
    let mut max = first;
    let fl = luma_of(&first);
    let mut min_luma = fl;
    let mut max_luma = fl;
    let mut non_zero_px = u64::from((first[0] | first[1] | first[2]) != 0);
    let mut sum = first.map(u64::from);
    let mut alpha_px = u64::from(first[3] != 0);
    for px in &chunks[1..] {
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
    Rgba8Summary { sum, non_zero_px, alpha_px, min, max, min_luma, max_luma }
}

fn assert_eq_summary(got: Rgba8Summary, want: Rgba8Summary, label: &str) {
    assert_eq!(got.sum, want.sum, "sum mismatch: {label}");
    assert_eq!(got.non_zero_px, want.non_zero_px, "non_zero_px mismatch: {label}");
    assert_eq!(got.alpha_px, want.alpha_px, "alpha_px mismatch: {label}");
    assert_eq!(got.min, want.min, "min mismatch: {label}");
    assert_eq!(got.max, want.max, "max mismatch: {label}");
    assert_eq!(got.min_luma.to_bits(), want.min_luma.to_bits(), "min_luma bits: {label}");
    assert_eq!(got.max_luma.to_bits(), want.max_luma.to_bits(), "max_luma bits: {label}");
}

fn ref_classify(rgba: &[u8]) -> u32 {
    let (chunks, _) = rgba.as_chunks::<4>();
    let Some(&p0) = chunks.first() else {
        return CLASS_RGB_ALL_ZERO | CLASS_ALL_SAME | CLASS_ALPHA_ALL_ZERO | CLASS_ALL_BYTES_ZERO;
    };
    let mut flags = CLASS_RGB_ALL_ZERO
        | CLASS_ALL_SAME
        | CLASS_ALPHA_ALL_ZERO
        | CLASS_ALPHA_ALL_255
        | CLASS_ALL_BYTES_ZERO;
    for &p in chunks {
        if p != [0, 0, 0, 0] {
            flags &= !CLASS_ALL_BYTES_ZERO;
        }
        if p != p0 {
            flags &= !CLASS_ALL_SAME;
        }
        if (p[0] | p[1] | p[2]) != 0 {
            flags &= !CLASS_RGB_ALL_ZERO;
        }
        if p[3] != 0 {
            flags &= !CLASS_ALPHA_ALL_ZERO;
        }
        if p[3] != 255 {
            flags &= !CLASS_ALPHA_ALL_255;
        }
    }
    flags
}

fn ref_diff_sad_bounds(a: &[u8], b: &[u8], w: u32, h: u32) -> Rgba8DiffSadBounds {
    let mut diff_px = 0u64;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut sad_total = 0u64;
    let mut max_diff = [0u8; 4];
    for y in 0..h {
        let mut row_dirty = false;
        for x in 0..w {
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            let mut dirty = false;
            for c in 0..4 {
                let d = a[off + c].abs_diff(b[off + c]);
                if d != 0 {
                    dirty = true;
                    sad_total += u64::from(d);
                    max_diff[c] = max_diff[c].max(d);
                }
            }
            if dirty {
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
    Rgba8DiffSadBounds { diff_px, min_x, min_y, max_x, max_y, sad_total, max_diff }
}

fn ref_scan_vs_color(rgba: &[u8], w: u32, h: u32, common: [u8; 4]) -> Rgba8ColorScan {
    let total = (w as usize) * (h as usize);
    if total == 0 {
        return Rgba8ColorScan::default();
    }
    let mut cmin = [255u8; 4];
    let mut cmax = [0u8; 4];
    let mut non_common = 0u32;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..h {
        for x in 0..w {
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            let px = [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
            for c in 0..4 {
                cmin[c] = cmin[c].min(px[c]);
                cmax[c] = cmax[c].max(px[c]);
            }
            if px != common {
                non_common += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    Rgba8ColorScan {
        non_common_px: non_common,
        bbox: (non_common > 0).then_some([min_x, min_y, max_x, max_y]),
        channel_min: cmin,
        channel_max: cmax,
    }
}

#[test]
fn env_escape_hatch_parsing() {
    assert!(rgba_scan_v2::parse_enabled(None));
    assert!(rgba_scan_v2::parse_enabled(Some("")));
    assert!(rgba_scan_v2::parse_enabled(Some("1")));
    assert!(rgba_scan_v2::parse_enabled(Some("on")));
    assert!(rgba_scan_v2::parse_enabled(Some("true")));
    assert!(!rgba_scan_v2::parse_enabled(Some("0")));
    assert!(!rgba_scan_v2::parse_enabled(Some("off")));
    assert!(!rgba_scan_v2::parse_enabled(Some("OFF")));
    assert!(!rgba_scan_v2::parse_enabled(Some("false")));
    assert!(!rgba_scan_v2::parse_enabled(Some(" False ")));
}

#[test]
fn parity_summarize_edges_uniform_and_large() {
    if !rgba_scan_v2::supported() {
        return;
    }
    for n in 0..4 {
        let buf = vec![99u8; n];
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), ref_summary(&buf), &format!("bytes={n}"));
    }
    for px in 1..=41 {
        let mut buf = make_random_rgba(px, px as u64 * 31 + 7);
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), ref_summary(&buf), &format!("rand={px}"));
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), rgba_scan::summarize_rgba8(&buf), &format!("v1={px}"));
        buf.extend_from_slice(&[0x7f, 0x80]);
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), ref_summary(&buf), &format!("rand={px}+2B"));
    }
    for (label, val) in [
        ("zero_100", [0u8, 0, 0, 0]),
        ("ff_100", [255, 255, 255, 255]),
        ("opaque_black_100", [0, 0, 0, 255]),
        ("alpha0_white_100", [255, 255, 255, 0]),
        ("color_100", [12, 134, 240, 128]),
    ] {
        let mut buf: Vec<u8> = val.into_iter().cycle().take(100 * 4).collect();
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), ref_summary(&buf), label);
        buf[50 * 4] ^= 0xff;
        buf[99 * 4 + 3] ^= 0x55;
        assert_eq_summary(rgba_scan_v2::summarize_rgba8(&buf), ref_summary(&buf), &format!("{label}_dirty"));
    }
    let big = make_random_rgba(140_003, 0xdead_beef_cafe);
    assert_eq_summary(rgba_scan_v2::summarize_rgba8(&big), rgba_scan::summarize_rgba8(&big), "big_v1");
    assert_eq_summary(rgba_scan_v2::summarize_rgba8(&big), ref_summary(&big), "big_ref");
}

#[test]
fn parity_sad_and_avg_u8() {
    if !rgba_scan_v2::supported() {
        return;
    }
    let a = make_random_rgba(137, 11);
    let b = make_random_rgba(137, 29);
    for &len in &[0usize, 1, 3, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, a.len()] {
        let sa = &a[..len];
        let sb = &b[..len];
        let want_sad: u64 = sa.iter().zip(sb).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum();
        assert_eq!(rgba_scan_v2::sad_rgba8(sa, sb), want_sad, "sad len={len}");

        let mut want_ch = [0u64; 4];
        for (pa, pb) in sa.as_chunks::<4>().0.iter().zip(sb.as_chunks::<4>().0) {
            for c in 0..4 {
                want_ch[c] += u64::from(pa[c].abs_diff(pb[c]));
            }
        }
        assert_eq!(rgba_scan_v2::sad_channels_rgba8(sa, sb), want_ch, "sad_ch len={len}");

        let mut got_avg = vec![0xEEu8; len];
        assert_eq!(rgba_scan_v2::avg_u8_blend(sa, sb, &mut got_avg), len);
        for i in 0..len {
            let want = ((u16::from(sa[i]) + u16::from(sb[i]) + 1) >> 1) as u8;
            assert_eq!(got_avg[i], want, "avg_u8 len={len} i={i}");
        }
    }

    for &(w, h) in &[(0u32, 0u32), (1, 1), (2, 2), (3, 3), (15, 7), (16, 4), (19, 5), (34, 9)] {
        let src = make_random_rgba((w * h) as usize, (w as u64) * 97 + h as u64);
        let (ow, oh) = (w / 2, h / 2);
        let mut got = vec![0u8; (ow * oh * 4) as usize];
        assert_eq!(rgba_scan_v2::downsample_2x2_avg(&src, w, h, &mut got), (ow * oh) as usize);
        let mut want = vec![0u8; (ow * oh * 4) as usize];
        for y in 0..oh {
            for x in 0..ow {
                for c in 0..4 {
                    let s0 = ((2 * y * w + 2 * x) * 4 + c) as usize;
                    let s1 = (((2 * y + 1) * w + 2 * x) * 4 + c) as usize;
                    let va = (u16::from(src[s0]) + u16::from(src[s1]) + 1) >> 1;
                    let vb = (u16::from(src[s0 + 4]) + u16::from(src[s1 + 4]) + 1) >> 1;
                    want[((y * ow + x) * 4 + c) as usize] = ((va + vb + 1) >> 1) as u8;
                }
            }
        }
        assert_eq!(got, want, "downsample {w}x{h}");
    }
}

#[test]
fn parity_classify_diff_and_scan_vs_color() {
    if !rgba_scan_v2::supported() {
        return;
    }
    for (label, pat, count) in [
        ("empty", [0u8, 0, 0, 0], 0usize),
        ("zero_17", [0, 0, 0, 0], 17),
        ("op_blk_17", [0, 0, 0, 255], 17),
        ("tr_wht_17", [255, 255, 255, 0], 17),
        ("solid_17", [4, 5, 6, 7], 17),
        ("solid_ff_17", [10, 20, 30, 255], 17),
    ] {
        let buf: Vec<u8> = pat.into_iter().cycle().take(count * 4).collect();
        assert_eq!(rgba_scan_v2::classify_rgba8(&buf), ref_classify(&buf), "{label}");
        if count > 0 {
            let mut b2 = buf.clone();
            b2[(count - 1) * 4 + 1] ^= 1;
            assert_eq!(rgba_scan_v2::classify_rgba8(&b2), ref_classify(&b2), "{label}_tail");
        }
    }

    for &(w, h) in &[(0u32, 0u32), (1, 1), (7, 3), (8, 4), (17, 11), (65, 19)] {
        let a = make_random_rgba((w * h) as usize, (w as u64) * 13 + h as u64);
        let mut b = a.clone();
        assert_eq!(rgba_scan_v2::diff_sad_and_bounds(&a, &b, w, h), Some(ref_diff_sad_bounds(&a, &b, w, h)));
        if w > 0 && h > 0 {
            b[0] ^= 0x11;
            let last = b.len() - 1;
            b[last] ^= 0x80;
            if b.len() > 20 {
                b[18] ^= 0x5a;
            }
        }
        assert_eq!(
            rgba_scan_v2::diff_sad_and_bounds(&a, &b, w, h),
            Some(ref_diff_sad_bounds(&a, &b, w, h)),
            "diff {w}x{h}"
        );

        let common = [10u8, 20, 30, 255];
        let mut cbuf: Vec<u8> = common.into_iter().cycle().take((w * h * 4) as usize).collect();
        assert_eq!(
            rgba_scan_v2::scan_vs_color(&cbuf, w, h, common),
            Some(ref_scan_vs_color(&cbuf, w, h, common)),
            "scan_all_common {w}x{h}"
        );
        if w > 0 && h > 0 {
            cbuf[((h / 2) * w + (w / 2)) as usize * 4] = 200;
            let last = cbuf.len() - 1;
            cbuf[last] = 1;
        }
        assert_eq!(
            rgba_scan_v2::scan_vs_color(&cbuf, w, h, common),
            Some(ref_scan_vs_color(&cbuf, w, h, common)),
            "scan_dirty {w}x{h}"
        );
    }
    assert!(rgba_scan_v2::diff_sad_and_bounds(&[0; 12], &[0; 12], 2, 2).is_none());
    assert!(rgba_scan_v2::scan_vs_color(&[0; 12], 2, 2, [0; 4]).is_none());
}

fn bench_pair<R1, R2>(
    name: &str,
    px: usize,
    iters: usize,
    mut base: impl FnMut() -> R1,
    mut cand: impl FnMut() -> R2,
) {
    use std::hint::black_box;
    use std::time::Instant;
    for _ in 0..3 {
        black_box(base());
        black_box(cand());
    }
    let rounds = 9usize;
    let mut tb = Vec::with_capacity(rounds);
    let mut tc = Vec::with_capacity(rounds);
    let run = |f: &mut dyn FnMut()| -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        t0.elapsed().as_nanos() as f64 / (iters * px) as f64
    };
    for r in 0..rounds {
        let mut b = || { black_box(base()); };
        let mut c = || { black_box(cand()); };
        if r % 2 == 0 {
            tb.push(run(&mut b));
            tc.push(run(&mut c));
        } else {
            tc.push(run(&mut c));
            tb.push(run(&mut b));
        }
    }
    tb.sort_by(f64::total_cmp);
    tc.sort_by(f64::total_cmp);
    let (mb, mc) = (tb[rounds / 2], tc[rounds / 2]);
    println!("{name:<42} | base={mb:6.3} ns/px | v2={mc:6.3} ns/px | speedup={:5.2}x", mb / mc);
}

fn bench_pair_buf<T>(
    name: &str,
    px: usize,
    iters: usize,
    buf: &mut [T],
    mut base: impl FnMut(&mut [T]),
    mut cand: impl FnMut(&mut [T]),
) {
    use std::time::Instant;
    for _ in 0..3 {
        base(buf);
        cand(buf);
    }
    let rounds = 9usize;
    let mut tb = Vec::with_capacity(rounds);
    let mut tc = Vec::with_capacity(rounds);
    let run = |f: &mut dyn FnMut(&mut [T]), out: &mut [T]| -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f(out);
        }
        t0.elapsed().as_nanos() as f64 / (iters * px) as f64
    };
    for r in 0..rounds {
        if r % 2 == 0 {
            tb.push(run(&mut base, buf));
            tc.push(run(&mut cand, buf));
        } else {
            tc.push(run(&mut cand, buf));
            tb.push(run(&mut base, buf));
        }
    }
    tb.sort_by(f64::total_cmp);
    tc.sort_by(f64::total_cmp);
    let (mb, mc) = (tb[rounds / 2], tc[rounds / 2]);
    println!("{name:<42} | base={mb:6.3} ns/px | v2={mc:6.3} ns/px | speedup={:5.2}x", mb / mc);
}

#[test]
#[ignore]
fn bench_rgba_scan_v2_pinned() {
    use std::hint::black_box;
    if !rgba_scan_v2::supported() {
        return;
    }
    let _ = black_box(rgba_scan_v2::anchor());
    let (w, h) = (512u32, 512u32);
    let px = (w * h) as usize;
    let iters = 200usize;
    let rand_a = make_random_rgba(px, 0x1234_5678);
    let rand_b = make_random_rgba(px, 0x9abc_def0);
    let mut sparse_b = rand_a.clone();
    for i in (0..sparse_b.len()).step_by(8192) {
        sparse_b[i] ^= 41;
    }
    let flat: Vec<u8> = [12u8, 34, 56, 255].into_iter().cycle().take(px * 4).collect();
    let mut out_blend = vec![0u8; px * 4];
    let mut out_ds = vec![0u8; (px / 4) * 4];

    println!("=== rgba_scan_v2 pinned-core release bench (512x512 = {px} px, {iters} iters, 9 rounds) ===");
    bench_pair("summarize(rand) vs rust", px, iters,
        || ref_summary(black_box(&rand_a)),
        || rgba_scan_v2::summarize_rgba8(black_box(&rand_a)));
    bench_pair("summarize(rand) vs v1", px, iters,
        || rgba_scan::summarize_rgba8(black_box(&rand_a)),
        || rgba_scan_v2::summarize_rgba8(black_box(&rand_a)));
    bench_pair("summarize(flat) vs rust", px, iters,
        || ref_summary(black_box(&flat)),
        || rgba_scan_v2::summarize_rgba8(black_box(&flat)));
    bench_pair("summarize(flat) vs v1", px, iters,
        || rgba_scan::summarize_rgba8(black_box(&flat)),
        || rgba_scan_v2::summarize_rgba8(black_box(&flat)));
    bench_pair("sad_rgba8 vs rust", px, iters,
        || black_box(&rand_a).iter().zip(black_box(&rand_b)).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum::<u64>(),
        || rgba_scan_v2::sad_rgba8(black_box(&rand_a), black_box(&rand_b)));
    bench_pair("sad_channels_rgba8 vs rust", px, iters,
        || {
            let mut ch = [0u64; 4];
            for (p, q) in black_box(&rand_a).as_chunks::<4>().0.iter().zip(black_box(&rand_b).as_chunks::<4>().0) {
                for c in 0..4 { ch[c] += u64::from(p[c].abs_diff(q[c])); }
            }
            ch
        },
        || rgba_scan_v2::sad_channels_rgba8(black_box(&rand_a), black_box(&rand_b)));
    bench_pair_buf("avg_u8_blend vs rust", px, iters, &mut out_blend,
        |out| {
            for ((d, &x), &y) in out.iter_mut().zip(black_box(&rand_a)).zip(black_box(&rand_b)) {
                *d = ((u16::from(x) + u16::from(y) + 1) >> 1) as u8;
            }
            black_box(out[0]);
        },
        |out| { black_box(rgba_scan_v2::avg_u8_blend(black_box(&rand_a), black_box(&rand_b), black_box(out))); });
    bench_pair_buf("downsample_2x2_avg vs rust", px, iters, &mut out_ds,
        |out| {
            let (ow, oh) = (w / 2, h / 2);
            for y in 0..oh {
                for x in 0..ow {
                    for c in 0..4 {
                        let s0 = ((2 * y * w + 2 * x) * 4 + c) as usize;
                        let s1 = (((2 * y + 1) * w + 2 * x) * 4 + c) as usize;
                        let va = (u16::from(rand_a[s0]) + u16::from(rand_a[s1]) + 1) >> 1;
                        let vb = (u16::from(rand_a[s0 + 4]) + u16::from(rand_a[s1 + 4]) + 1) >> 1;
                        out[((y * ow + x) * 4 + c) as usize] = ((va + vb + 1) >> 1) as u8;
                    }
                }
            }
            black_box(out[0]);
        },
        |out| { black_box(rgba_scan_v2::downsample_2x2_avg(black_box(&rand_a), w, h, black_box(out))); });
    bench_pair("classify(flat) vs rust", px, iters,
        || ref_classify(black_box(&flat)),
        || rgba_scan_v2::classify_rgba8(black_box(&flat)));
    bench_pair("diff_sad_bounds(sparse) vs rust", px, iters,
        || ref_diff_sad_bounds(black_box(&rand_a), black_box(&sparse_b), w, h),
        || rgba_scan_v2::diff_sad_and_bounds(black_box(&rand_a), black_box(&sparse_b), w, h));
    bench_pair("scan_vs_color(flat) vs rust", px, iters,
        || ref_scan_vs_color(black_box(&flat), w, h, [12, 34, 56, 255]),
        || rgba_scan_v2::scan_vs_color(black_box(&flat), w, h, [12, 34, 56, 255]));
}
