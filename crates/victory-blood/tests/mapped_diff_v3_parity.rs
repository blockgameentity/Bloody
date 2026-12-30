//! Exhaustive parity tests and pinned benchmark for `victory_blood::mapped_diff_v3` (W13-02).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::mapped_diff_v2::{self, DirtyBox2D};
use victory_blood::mapped_diff_v3;

fn ref_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    let n = now.len().min(then.len());
    let mut it = now[..n]
        .iter()
        .zip(&then[..n])
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i);
    let first = it.next()?;
    Some((first, it.next_back().unwrap_or(first)))
}

fn ref_changed_span_rust(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    const BLOCK: usize = 4096;
    let len = now.len().min(then.len());
    let (now, then) = (&now[..len], &then[..len]);
    if now == then {
        return None;
    }
    let first_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).position(|(a, b)| a != b)?;
    let last_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).rposition(|(a, b)| a != b)?;
    let within = |block: usize| (block * BLOCK, ((block + 1) * BLOCK).min(len));
    let (lo, hi) = within(first_block);
    let first = lo + now[lo..hi].iter().zip(&then[lo..hi]).position(|(a, b)| a != b)?;
    let (lo, hi) = within(last_block);
    let last = lo + now[lo..hi].iter().zip(&then[lo..hi]).rposition(|(a, b)| a != b)?;
    Some((first, last))
}

fn ref_box_2d(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
    row_tol: u64,
) -> Option<DirtyBox2D> {
    let mut y_lo = usize::MAX;
    let mut y_hi = 0;
    let mut x_lo = usize::MAX;
    let mut x_hi = 0;
    for y in 0..rows {
        let base = y * pitch;
        let a = &now[base..base + row_bytes];
        let b = &then[base..base + row_bytes];
        let sad: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
        if sad <= row_tol {
            continue;
        }
        let Some((fx, lx)) = ref_span(a, b) else { continue };
        y_lo = y_lo.min(y);
        y_hi = y_hi.max(y);
        x_lo = x_lo.min(fx);
        x_hi = x_hi.max(lx);
    }
    (y_lo != usize::MAX).then_some(DirtyBox2D { y_lo, y_hi, x_lo, x_hi })
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fill_pattern(buf: &mut [u8], seed: u64) {
    let mut s = seed | 1;
    for b in buf.iter_mut() {
        *b = (xorshift64(&mut s) >> 32) as u8;
    }
}

#[test]
fn mdv3_anchor_and_support() {
    let _ = mapped_diff_v3::anchor();
    if !mapped_diff_v3::supported() {
        eprintln!("skipping mapped_diff_v3 tests: no AVX2+BMI1+BMI2");
        return;
    }
    assert!(mapped_diff_v3::enabled());
}

#[test]
fn mdv3_every_length_offset_and_single_byte_flip() {
    if !mapped_diff_v3::supported() {
        return;
    }
    let mut base = vec![0u8; 320];
    fill_pattern(&mut base, 0x1234_5678_9abc_def0);
    for len in 0..=265usize {
        for (oa, ob) in [(0, 0), (1, 0), (0, 31), (17, 5)] {
            let mut a = vec![0xaau8; len + 64];
            let mut b = vec![0x55u8; len + 64];
            a[oa..oa + len].copy_from_slice(&base[..len]);
            b[ob..ob + len].copy_from_slice(&base[..len]);
            let sa = &a[oa..oa + len];
            let sb = &b[ob..ob + len];
            assert_eq!(mapped_diff_v3::changed_span(sa, sb), None, "eq len={len}");
            assert_eq!(mapped_diff_v3::find_first(sa, sb), None, "ff eq len={len}");
            assert_eq!(mapped_diff_v3::changed_span_snapshot(sa, sb), None, "snap eq len={len}");
            let mut dst = vec![0xccu8; len];
            assert_eq!(mapped_diff_v3::changed_span_copy_into(sa, sb, &mut dst), None);
            assert!(dst.iter().all(|&x| x == 0xcc), "equal must not write dst");
            let mut sh = sb.to_vec();
            assert_eq!(mapped_diff_v3::diff_copy_in_place(sa, &mut sh), None);
            assert_eq!(mapped_diff_v3::sad_u8(sa, sb), Some(0));
            assert_eq!(mapped_diff_v3::sad_exceeds(sa, sb, 0), Some(false));

            if len > 0 {
                let positions = [0, 1, 15, 31, 32, 63, 64, 95, 127, 128, 129, len / 2, len - 1];
                for &i in &positions {
                    if i >= len {
                        continue;
                    }
                    let delta = ((i * 7 + 1) & 0xff).max(1) as u8;
                    a[oa + i] ^= delta;
                    let sa = &a[oa..oa + len];
                    let expected_sad = sa[i].abs_diff(sb[i]) as u64;
                    assert_eq!(mapped_diff_v3::changed_span(sa, sb), Some((i, i)), "len={len} i={i}");
                    assert_eq!(mapped_diff_v3::find_first(sa, sb), Some(i), "ff len={len} i={i}");
                    let (snap, span) = mapped_diff_v3::changed_span_snapshot(sa, sb).unwrap();
                    assert_eq!(span, (i, i));
                    assert_eq!(&snap[..], sa);
                    let mut dst2 = vec![0xeeu8; len];
                    assert_eq!(mapped_diff_v3::changed_span_copy_into(sa, sb, &mut dst2), Some((i, i)));
                    assert_eq!(&dst2[..], sa);
                    let mut sh2 = sb.to_vec();
                    assert_eq!(mapped_diff_v3::diff_copy_in_place(sa, &mut sh2), Some((i, i)));
                    assert_eq!(&sh2[..], sa);
                    assert_eq!(mapped_diff_v3::sad_u8(sa, sb), Some(expected_sad));
                    assert_eq!(mapped_diff_v3::sad_exceeds(sa, sb, expected_sad), Some(false));
                    assert_eq!(mapped_diff_v3::sad_exceeds(sa, sb, expected_sad - 1), Some(true));
                    a[oa + i] ^= delta;
                }
            }
        }
    }
}

#[test]
fn mdv3_pairs_and_large_prefetch_boundary() {
    if !mapped_diff_v3::supported() {
        return;
    }
    for len in [1usize, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257] {
        let b = vec![9u8; len];
        let mut a = b.clone();
        for i in (0..len).step_by(7.max(len / 8)) {
            for j in (i..len).step_by(7.max(len / 8)) {
                a[i] = 1;
                a[j] = 2;
                let expect = Some((i, j));
                assert_eq!(mapped_diff_v3::changed_span(&a, &b), expect);
                assert_eq!(mapped_diff_v3::changed_span(&a, &b), mapped_diff_v2::changed_span(&a, &b));
                let (snap, span) = mapped_diff_v3::changed_span_snapshot(&a, &b).unwrap();
                assert_eq!(span, (i, j));
                assert_eq!(snap, a);
                let mut sh = b.clone();
                assert_eq!(mapped_diff_v3::diff_copy_in_place(&a, &mut sh), expect);
                assert_eq!(sh, a);
                a[i] = 9;
                a[j] = 9;
            }
        }
    }
    for len in [524_288usize, 524_288 + 137, 1_048_576, 1_048_576 + 33] {
        let mut b = vec![0u8; len];
        fill_pattern(&mut b, len as u64);
        let mut a = b.clone();
        assert_eq!(mapped_diff_v3::changed_span(&a, &b), None);
        assert_eq!(mapped_diff_v3::sad_u8(&a, &b), Some(0));
        for &(i, j) in &[(0, 0), (17, 17), (1024, len - 1), (len / 2, len / 2 + 5), (len - 1, len - 1)] {
            a[i] ^= 0x33;
            a[j] ^= 0x55;
            let expect = ref_span(&a, &b);
            assert_eq!(mapped_diff_v3::changed_span(&a, &b), expect, "len={len} ({i},{j})");
            let (snap, span) = mapped_diff_v3::changed_span_snapshot(&a, &b).unwrap();
            assert_eq!(Some(span), expect);
            assert_eq!(snap[i], a[i]);
            assert_eq!(snap[j], a[j]);
            let mut sh = b.clone();
            assert_eq!(mapped_diff_v3::diff_copy_in_place(&a, &mut sh), expect);
            assert_eq!(sh[i], a[i]);
            assert_eq!(sh[j], a[j]);
            let sad_exp: u64 = if i == j {
                a[i].abs_diff(b[i]) as u64
            } else {
                a[i].abs_diff(b[i]) as u64 + a[j].abs_diff(b[j]) as u64
            };
            assert_eq!(mapped_diff_v3::sad_u8(&a, &b), Some(sad_exp));
            a[i] = b[i];
            a[j] = b[j];
        }
    }
}

#[test]
fn mdv3_2d_and_fused_copy_and_sad_parity() {
    if !mapped_diff_v3::supported() {
        return;
    }
    assert_eq!(mapped_diff_v3::changed_rows_2d(&[], &[], 0, 16, 32), Some(None));
    assert_eq!(mapped_diff_v3::changed_rows_2d(&[], &[], 4, 0, 32), Some(None));
    assert_eq!(mapped_diff_v3::changed_rows_2d(&[0; 16], &[0; 16], 1, 16, 15), None);
    assert_eq!(mapped_diff_v3::changed_rows_2d(&[0; 15], &[0; 15], 1, 16, 16), None);
    assert_eq!(mapped_diff_v3::changed_rows_2d_sad(&[0; 16], &[0; 16], 1, 16, 15, 0), None);

    let mut rng = 0xfeed_face_cafe_babdu64;
    for &(rows, row_bytes, pitch) in &[
        (1, 1, 1),
        (1, 31, 64),
        (8, 32, 64),
        (12, 65, 128),
        (16, 127, 256),
        (17, 128, 256),
        (20, 260, 512),
        (32, 300, 384),
        (64, 513, 768),
    ] {
        let len = (rows - 1) * pitch + row_bytes + 19;
        let mut then = vec![0u8; len];
        fill_pattern(&mut then, (rows * 131 + row_bytes * 17 + pitch) as u64);
        let mut now = then.clone();
        for y in 0..rows.saturating_sub(1) {
            if pitch > row_bytes {
                now[y * pitch + row_bytes] ^= 0xff;
            }
        }
        now[len - 1] ^= 0x77;

        assert_eq!(mapped_diff_v3::changed_rows_2d(&now, &then, rows, row_bytes, pitch), Some(None));
        assert_eq!(mapped_diff_v3::changed_rows_2d_snapshot(&now, &then, rows, row_bytes, pitch), None);
        let mut dst = vec![0xaau8; len];
        assert_eq!(
            mapped_diff_v3::changed_rows_2d_copy_into(&now, &then, rows, row_bytes, pitch, &mut dst),
            Some(None)
        );
        assert!(dst.iter().all(|&x| x == 0xaa));

        for _ in 0..8 {
            let mut a = now.clone();
            let flips = 1 + (xorshift64(&mut rng) as usize % 6);
            for _ in 0..flips {
                let ry = xorshift64(&mut rng) as usize % rows;
                let rx = xorshift64(&mut rng) as usize % row_bytes;
                let d = 1 + (xorshift64(&mut rng) as u8 % 50);
                a[ry * pitch + rx] ^= d;
            }
            let expect = ref_box_2d(&a, &then, rows, row_bytes, pitch, 0);
            assert_eq!(
                mapped_diff_v3::changed_rows_2d(&a, &then, rows, row_bytes, pitch),
                Some(expect),
                "2d ({rows},{row_bytes},{pitch})"
            );
            assert_eq!(
                mapped_diff_v3::changed_rows_2d(&a, &then, rows, row_bytes, pitch),
                mapped_diff_v2::changed_rows_2d(&a, &then, rows, row_bytes, pitch)
            );
            let mut dst2 = vec![0x55u8; len];
            assert_eq!(
                mapped_diff_v3::changed_rows_2d_copy_into(&a, &then, rows, row_bytes, pitch, &mut dst2),
                Some(expect)
            );
            if expect.is_some() {
                assert_eq!(dst2, a, "copy_into must preserve exact padding and trailing bytes");
                let (snap, b) =
                    mapped_diff_v3::changed_rows_2d_snapshot(&a, &then, rows, row_bytes, pitch).unwrap();
                assert_eq!(Some(b), expect);
                assert_eq!(snap, a);
            }
            for tol in [0u64, 10, 40, 200] {
                let exp_sad = ref_box_2d(&a, &then, rows, row_bytes, pitch, tol);
                assert_eq!(
                    mapped_diff_v3::changed_rows_2d_sad(&a, &then, rows, row_bytes, pitch, tol),
                    Some(exp_sad),
                    "2d_sad tol={tol} ({rows},{row_bytes},{pitch})"
                );
            }
        }
    }
}

#[test]
fn mdv3_sad_blend_avg_parity() {
    if !mapped_diff_v3::supported() {
        return;
    }
    let mut rng = 0x55aa_1122_3344_5566u64;
    for len in [0usize, 1, 7, 31, 32, 33, 63, 127, 128, 129, 255, 1024, 4099] {
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        let mut mask = vec![0u8; len];
        fill_pattern(&mut a, 11 + len as u64);
        fill_pattern(&mut b, 29 + len as u64);
        for m in &mut mask {
            *m = (xorshift64(&mut rng) >> 40) as u8;
        }
        let exp_sad: u64 = a.iter().zip(&b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
        assert_eq!(mapped_diff_v3::sad_u8(&a, &b), Some(exp_sad));
        if exp_sad > 0 {
            assert_eq!(mapped_diff_v3::sad_exceeds(&a, &b, exp_sad - 1), Some(true));
        }
        assert_eq!(mapped_diff_v3::sad_exceeds(&a, &b, exp_sad), Some(false));
        assert_eq!(mapped_diff_v3::sad_exceeds(&a, &b, u64::MAX), Some(false));

        let mut dst_got = b.clone();
        let mut dst_exp = b.clone();
        let mut exp_cnt = 0usize;
        for i in 0..len {
            if (mask[i] & 0x80) != 0 {
                dst_exp[i] = a[i];
                exp_cnt += 1;
            }
        }
        assert_eq!(mapped_diff_v3::blend_masked_u8(&a, &mut dst_got, &mask), Some(exp_cnt));
        assert_eq!(dst_got, dst_exp);

        let mut avg_got = vec![0u8; len];
        let avg_exp: Vec<u8> =
            a.iter().zip(&b).map(|(&x, &y)| ((x as u32 + y as u32 + 1) >> 1) as u8).collect();
        assert!(mapped_diff_v3::avg_u8(&a, &b, &mut avg_got));
        assert_eq!(avg_got, avg_exp);
    }
    let mut all_a = Vec::with_capacity(256 * 256);
    let mut all_b = Vec::with_capacity(256 * 256);
    for x in 0..=255u8 {
        for y in 0..=255u8 {
            all_a.push(x);
            all_b.push(y);
        }
    }
    let mut out = vec![0u8; all_a.len()];
    assert!(mapped_diff_v3::avg_u8(&all_a, &all_b, &mut out));
    for i in 0..all_a.len() {
        assert_eq!(out[i], ((all_a[i] as u16 + all_b[i] as u16 + 1) >> 1) as u8);
    }
}

fn median_ns(iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 10).max(2) {
        f();
    }
    let mut samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[4]
}

#[test]
#[ignore = "pinned CPU benchmark: taskset -c 0 cargo test --release -p victory-blood --test mapped_diff_v3_parity bench_mapped_diff_v3_pinned -- --ignored --nocapture"]
fn bench_mapped_diff_v3_pinned() {
    assert!(mapped_diff_v3::supported());
    let sizes: &[(usize, usize)] = &[
        (4 * 1024, 2000),
        (64 * 1024, 500),
        (256 * 1024, 200),
        (2 * 1024 * 1024, 30),
        (16 * 1024 * 1024, 5),
    ];
    println!("=== changed_span (ns) ===");
    println!("{:<8} {:<10} {:>10} {:>10} {:>10} {:>8} {:>8}", "size", "pattern", "rust", "mdv2", "mdv3", "v3/rust", "v3/v2");
    for &(len, iters) in sizes {
        let mut then = vec![0u8; len];
        fill_pattern(&mut then, len as u64 + 7);
        for &pat in &["equal", "early", "mid", "late", "full"] {
            let mut now = then.clone();
            match pat {
                "early" => now[17] ^= 1,
                "mid" => now[len / 2] ^= 1,
                "late" => now[len - 19] ^= 1,
                "full" => now.iter_mut().for_each(|b| *b ^= 0x5a),
                _ => {}
            }
            let r = median_ns(iters, || { black_box(ref_changed_span_rust(black_box(&now), black_box(&then))); });
            let v2 = median_ns(iters, || { black_box(mapped_diff_v2::changed_span(black_box(&now), black_box(&then))); });
            let v3 = median_ns(iters, || { black_box(mapped_diff_v3::changed_span(black_box(&now), black_box(&then))); });
            println!("{:<8} {:<10} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x", len, pat, r, v2, v3, r / v3, v2 / v3);
        }
    }

    println!("\n=== changed_span_snapshot (ns) ===");
    println!("{:<8} {:<10} {:>10} {:>10} {:>8}", "size", "pattern", "mdv2", "mdv3", "v3/v2");
    for &(len, iters) in sizes {
        let mut then = vec![0u8; len];
        fill_pattern(&mut then, len as u64 + 13);
        for &pat in &["equal", "early", "mid", "late", "full"] {
            let mut now = then.clone();
            match pat {
                "early" => now[17] ^= 1,
                "mid" => now[len / 2] ^= 1,
                "late" => now[len - 19] ^= 1,
                "full" => now.iter_mut().for_each(|b| *b ^= 0x5a),
                _ => {}
            }
            let v2 = median_ns(iters, || { black_box(mapped_diff_v2::changed_span_snapshot(black_box(&now), black_box(&then))); });
            let v3 = median_ns(iters, || { black_box(mapped_diff_v3::changed_span_snapshot(black_box(&now), black_box(&then))); });
            println!("{:<8} {:<10} {:>10.1} {:>10.1} {:>7.2}x", len, pat, v2, v3, v2 / v3);
        }
    }

    println!("\n=== diff_copy_in_place (ns) ===");
    println!("{:<8} {:<10} {:>10} {:>10} {:>8}", "size", "pattern", "mdv2", "mdv3", "v3/v2");
    for &(len, iters) in sizes {
        let mut then = vec![0u8; len];
        fill_pattern(&mut then, len as u64 + 19);
        for &pat in &["equal", "early", "mid", "late", "full"] {
            let mut now = then.clone();
            match pat {
                "early" => now[17] ^= 1,
                "mid" => now[len / 2] ^= 1,
                "late" => now[len - 19] ^= 1,
                "full" => now.iter_mut().for_each(|b| *b ^= 0x5a),
                _ => {}
            }
            let mut sh2 = then.clone();
            let mut sh3 = then.clone();
            let v2 = median_ns(iters, || {
                sh2.copy_from_slice(&then);
                black_box(mapped_diff_v2::diff_copy_in_place(black_box(&now), black_box(&mut sh2)));
            });
            let v3 = median_ns(iters, || {
                sh3.copy_from_slice(&then);
                black_box(mapped_diff_v3::diff_copy_in_place(black_box(&now), black_box(&mut sh3)));
            });
            println!("{:<8} {:<10} {:>10.1} {:>10.1} {:>7.2}x", len, pat, v2, v3, v2 / v3);
        }
    }

    println!("\n=== changed_rows_2d + snapshot (ns) ===");
    println!("{:<18} {:<8} {:>10} {:>10} {:>8} | {:>10} {:>10} {:>8}", "shape", "pat", "2d_v2", "2d_v3", "v3/v2", "snap_v2", "snap_v3", "v3/v2");
    let shapes: &[(usize, usize, usize, usize)] = &[
        (64, 100, 256, 800),
        (256, 200, 256, 400),
        (512, 1000, 1024, 100),
        (1024, 2000, 2048, 30),
        (2048, 4000, 4096, 8),
    ];
    for &(rows, rb, pitch, iters) in shapes {
        let len = (rows - 1) * pitch + rb;
        let mut then = vec![0u8; len];
        fill_pattern(&mut then, (rows + rb + pitch) as u64);
        for &pat in &["equal", "one_row", "two_rows", "full"] {
            let mut now = then.clone();
            match pat {
                "one_row" => now[(rows / 2) * pitch + rb / 2] ^= 1,
                "two_rows" => {
                    now[pitch + 3] ^= 1;
                    now[(rows - 2) * pitch + rb - 4] ^= 1;
                }
                "full" => now.iter_mut().for_each(|b| *b ^= 0x3c),
                _ => {}
            }
            let v2 = median_ns(iters, || {
                black_box(mapped_diff_v2::changed_rows_2d(black_box(&now), black_box(&then), rows, rb, pitch));
            });
            let v3 = median_ns(iters, || {
                black_box(mapped_diff_v3::changed_rows_2d(black_box(&now), black_box(&then), rows, rb, pitch));
            });
            let sv2 = median_ns(iters, || {
                if let Some(Some(b)) = mapped_diff_v2::changed_rows_2d(black_box(&now), black_box(&then), rows, rb, pitch) {
                    black_box((now.to_vec(), b));
                }
            });
            let sv3 = median_ns(iters, || {
                black_box(mapped_diff_v3::changed_rows_2d_snapshot(black_box(&now), black_box(&then), rows, rb, pitch));
            });
            println!(
                "{:<18} {:<8} {:>10.1} {:>10.1} {:>7.2}x | {:>10.1} {:>10.1} {:>7.2}x",
                format!("{rows}x{rb}/{pitch}"),
                pat,
                v2,
                v3,
                v2 / v3,
                sv2,
                sv3,
                sv2 / sv3
            );
        }
    }

    println!("\n=== P16 sad_u8 & avg_u8 & P15 blend_masked_u8 (ns) ===");
    println!("{:<8} {:>10} {:>10} {:>8} | {:>10} {:>10} {:>8} | {:>10} {:>10} {:>8}", "size", "sad_rs", "sad_v3", "x", "avg_rs", "avg_v3", "x", "bld_rs", "bld_v3", "x");
    for &(len, iters) in sizes {
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        let mut mask = vec![0u8; len];
        let mut out_rs = vec![0u8; len];
        let mut out_v3 = vec![0u8; len];
        fill_pattern(&mut a, len as u64 + 31);
        fill_pattern(&mut b, len as u64 + 37);
        fill_pattern(&mut mask, len as u64 + 41);

        let sad_rs = median_ns(iters, || {
            let s: u64 = black_box(&a).iter().zip(black_box(&b)).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
            black_box(s);
        });
        let sad_v3 = median_ns(iters, || {
            black_box(mapped_diff_v3::sad_u8(black_box(&a), black_box(&b)));
        });
        let avg_rs = median_ns(iters, || {
            for ((o, &x), &y) in out_rs.iter_mut().zip(a.iter()).zip(b.iter()) {
                *o = ((x as u32 + y as u32 + 1) >> 1) as u8;
            }
            black_box(&out_rs);
        });
        let avg_v3 = median_ns(iters, || {
            mapped_diff_v3::avg_u8(black_box(&a), black_box(&b), black_box(&mut out_v3));
        });
        let bld_rs = median_ns(iters, || {
            let mut c = 0usize;
            for ((d, &x), &m) in out_rs.iter_mut().zip(a.iter()).zip(mask.iter()) {
                if (m & 0x80) != 0 {
                    *d = x;
                    c += 1;
                }
            }
            black_box((c, &out_rs));
        });
        let bld_v3 = median_ns(iters, || {
            black_box(mapped_diff_v3::blend_masked_u8(black_box(&a), black_box(&mut out_v3), black_box(&mask)));
        });
        println!(
            "{:<8} {:>10.1} {:>10.1} {:>7.2}x | {:>10.1} {:>10.1} {:>7.2}x | {:>10.1} {:>10.1} {:>7.2}x",
            len, sad_rs, sad_v3, sad_rs / sad_v3, avg_rs, avg_v3, avg_rs / avg_v3, bld_rs, bld_v3, bld_rs / bld_v3
        );
    }
}
