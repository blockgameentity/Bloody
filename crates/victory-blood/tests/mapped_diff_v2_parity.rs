//! Exhaustive parity tests for `victory_blood::mapped_diff_v2` (W9-14).

use victory_blood::mapped_diff;
use victory_blood::mapped_diff_v2::{self, DirtyBox2D};

fn ref_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    let mut first = None;
    let mut last = 0usize;
    for i in 0..len {
        if now[i] != then[i] {
            if first.is_none() {
                first = Some(i);
            }
            last = i;
        }
    }
    first.map(|f| (f, last))
}

fn ref_box_2d(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
) -> Option<DirtyBox2D> {
    let mut y_lo = usize::MAX;
    let mut y_hi = 0usize;
    let mut x_lo = usize::MAX;
    let mut x_hi = 0usize;
    for y in 0..rows {
        let base = y * pitch;
        for x in 0..row_bytes {
            if now[base + x] != then[base + x] {
                y_lo = y_lo.min(y);
                y_hi = y_hi.max(y);
                x_lo = x_lo.min(x);
                x_hi = x_hi.max(x);
            }
        }
    }
    (y_lo != usize::MAX).then_some(DirtyBox2D { y_lo, y_hi, x_lo, x_hi })
}

#[test]
fn anchor_and_supported() {
    let _ = mapped_diff_v2::anchor();
    if !mapped_diff_v2::supported() {
        eprintln!("skipping mapped_diff_v2 tests: no AVX2+BMI1+BMI2");
        return;
    }
    assert!(mapped_diff_v2::enabled());
}

#[test]
fn all_lengths_0_to_300_all_alignments_single_byte_diffs() {
    if !mapped_diff_v2::supported() {
        return;
    }
    let base: Vec<u8> = (0..400u32).map(|i| (i.wrapping_mul(73) ^ (i >> 3)) as u8).collect();
    for len in 0..=300usize {
        for (oa, ob) in [(0, 0), (1, 0), (0, 31), (17, 5), (3, 19)] {
            let then = &base[..len];
            let mut a = vec![0xaau8; len + 64];
            let mut b = vec![0x55u8; len + 64];
            a[oa..oa + len].copy_from_slice(then);
            b[ob..ob + len].copy_from_slice(then);
            let sa = &a[oa..oa + len];
            let sb = &b[ob..ob + len];
            assert_eq!(mapped_diff_v2::changed_span(sa, sb), None, "eq len={len}");
            assert_eq!(mapped_diff_v2::find_first(sa, sb), None, "ff eq len={len}");
            assert_eq!(mapped_diff_v2::changed_span_snapshot(sa, sb), None, "snap eq len={len}");
            let mut sh = sb.to_vec();
            assert_eq!(mapped_diff_v2::diff_copy_in_place(sa, &mut sh), None, "ip eq len={len}");
            assert_eq!(sh, sb);

            for i in 0..len {
                // Flip low bit (tests that `d | (d + 0x7f)` catches 0x01, not just MSB!).
                let delta = match i % 5 {
                    0 => 0x01u8,
                    1 => 0x7fu8,
                    2 => 0x80u8,
                    3 => 0x81u8,
                    _ => 0xffu8,
                };
                a[oa + i] ^= delta;
                let sa = &a[oa..oa + len];
                let expect = Some((i, i));
                assert_eq!(mapped_diff_v2::changed_span(sa, sb), expect, "len={len} i={i} d={delta:#x}");
                assert_eq!(mapped_diff_v2::changed_span(sa, sb), mapped_diff::changed_span(sa, sb));
                assert_eq!(mapped_diff_v2::find_first(sa, sb), Some(i), "ff len={len} i={i}");
                let (snap, span) = mapped_diff_v2::changed_span_snapshot(sa, sb).expect("dirty snap");
                assert_eq!(span, (i, i));
                assert_eq!(snap, sa, "snap bytes len={len} i={i}");
                let mut sh = sb.to_vec();
                assert_eq!(mapped_diff_v2::diff_copy_in_place(sa, &mut sh), expect, "ip len={len} i={i}");
                assert_eq!(sh, sa, "ip bytes len={len} i={i}");
                a[oa + i] ^= delta;
            }
        }
    }
}

#[test]
fn pairs_of_diffs_across_boundaries() {
    if !mapped_diff_v2::supported() {
        return;
    }
    for len in [1usize, 2, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 160, 191, 255, 256, 257, 385] {
        let b = vec![0x42u8; len];
        let mut a = b.clone();
        for i in 0..len {
            let step = if len > 160 { 7 } else { 1 };
            let mut j = i;
            while j < len {
                a[i] ^= 0x01;
                if j != i {
                    a[j] ^= 0x80;
                }
                let expect = Some((i, j));
                assert_eq!(mapped_diff_v2::changed_span(&a, &b), expect, "len={len} ({i},{j})");
                let mut dst = vec![0xccu8; len];
                assert_eq!(mapped_diff_v2::changed_span_copy_into(&a, &b, &mut dst), expect);
                assert_eq!(dst, a);
                a[i] = 0x42;
                a[j] = 0x42;
                j += step;
            }
        }
    }
}

#[test]
fn lengths_up_to_64k_and_different_lengths() {
    if !mapped_diff_v2::supported() {
        return;
    }
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut rng = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x as usize) % n
    };
    for len in [
        0usize, 1, 7, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257,
        511, 512, 1024, 4095, 4096, 4097, 8192, 16384, 32767, 32768, 65535, 65536,
    ] {
        let oa = rng(37);
        let ob = rng(37);
        let mut a = vec![0x11u8; oa + len + 32];
        let mut b = vec![0x22u8; ob + len + 32];
        for i in 0..len {
            let v = (i.wrapping_mul(31) ^ (i >> 5)) as u8;
            a[oa + i] = v;
            b[ob + i] = v;
        }
        let sa = &a[oa..oa + len];
        let sb = &b[ob..ob + len];
        assert_eq!(mapped_diff_v2::changed_span(sa, sb), None);
        assert_eq!(mapped_diff_v2::changed_span_snapshot(sa, sb), None);
        if len > 0 {
            let spots = [0, len / 2, len - 1, rng(len), rng(len)];
            for &pos in &spots {
                a[oa + pos] ^= 0x01;
                let sa = &a[oa..oa + len];
                let expect = ref_span(sa, sb);
                assert_eq!(mapped_diff_v2::changed_span(sa, sb), expect, "len={len} pos={pos}");
                assert_eq!(mapped_diff_v2::changed_span(sa, sb), mapped_diff::changed_span(sa, sb));
                let (snap, _span) = match expect {
                    Some(exp) => {
                        let res = mapped_diff_v2::changed_span_snapshot(sa, sb).unwrap();
                        assert_eq!(res.1, exp);
                        res
                    }
                    None => {
                        assert_eq!(mapped_diff_v2::changed_span_snapshot(sa, sb), None);
                        assert_eq!(mapped_diff_v2::diff_copy_in_place(sa, &mut sb.to_vec()), None);
                        continue;
                    }
                };
                assert_eq!(snap, sa);
                let mut sh = sb.to_vec();
                assert_eq!(mapped_diff_v2::diff_copy_in_place(sa, &mut sh), expect);
                assert_eq!(sh, sa);
            }
        }
    }

    // Mismatched lengths compare shorter prefix only.
    let a = vec![3u8; 5000];
    let mut b = vec![3u8; 4099];
    assert_eq!(mapped_diff_v2::changed_span(&a, &b), None);
    assert_eq!(mapped_diff_v2::changed_span(&b, &a), None);
    assert_eq!(mapped_diff_v2::changed_span(&a, &[]), None);
    b[4098] = 4;
    assert_eq!(mapped_diff_v2::changed_span(&a, &b), Some((4098, 4098)));
    assert_eq!(mapped_diff_v2::changed_span(&b, &a), Some((4098, 4098)));
}

#[test]
fn changed_rows_2d_exact_box_and_ignores_padding() {
    if !mapped_diff_v2::supported() {
        return;
    }
    let mut x = 0xcafe_babe_dead_beefu64;
    let mut rng = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x as usize) % n
    };

    // Edge cases: empty / invalid.
    assert_eq!(mapped_diff_v2::changed_rows_2d(&[], &[], 0, 16, 32), Some(None));
    assert_eq!(mapped_diff_v2::changed_rows_2d(&[], &[], 4, 0, 32), Some(None));
    assert_eq!(mapped_diff_v2::changed_rows_2d(&[0; 16], &[0; 16], 1, 16, 15), None);
    assert_eq!(mapped_diff_v2::changed_rows_2d(&[0; 15], &[0; 15], 1, 16, 16), None);

    let configs: [(usize, usize, usize); 13] = [
        (1, 1, 1),
        (1, 17, 256),
        (4, 31, 64),
        (5, 32, 64),
        (7, 33, 256),
        (8, 127, 256),
        (9, 128, 128),
        (10, 129, 256),
        (16, 255, 256),
        (16, 256, 512),
        (32, 300, 512),
        (64, 192, 256),
        (40, 280, 512),
    ];
    for (rows, row_bytes, pitch) in configs {
        let len = (rows - 1) * pitch + row_bytes + pitch.saturating_sub(row_bytes);
        let oa = rng(23);
        let ob = rng(23);
        let mut a = vec![0x33u8; oa + len + 16];
        let mut b = vec![0x33u8; ob + len + 16];
        for i in 0..len {
            let v = (i.wrapping_mul(17) ^ (i >> 4)) as u8;
            a[oa + i] = v;
            b[ob + i] = v;
        }
        // Corrupt every padding byte in `a`: must still report equal!
        if pitch > row_bytes {
            for y in 0..rows {
                let start = oa + y * pitch + row_bytes;
                let end = (start + (pitch - row_bytes)).min(oa + len);
                for slot in &mut a[start..end] {
                    *slot ^= 0xff;
                }
            }
        }
        let sa = &a[oa..oa + len];
        let sb = &b[ob..ob + len];
        assert_eq!(
            mapped_diff_v2::changed_rows_2d(sa, sb, rows, row_bytes, pitch),
            Some(None),
            "pad-only ({rows},{row_bytes},{pitch})"
        );

        // Single-byte flips at corners and center.
        for (y, cx) in [
            (0, 0),
            (0, row_bytes - 1),
            (rows - 1, 0),
            (rows - 1, row_bytes - 1),
            (rows / 2, row_bytes / 2),
        ] {
            let idx = oa + y * pitch + cx;
            a[idx] ^= 0x01;
            let got = mapped_diff_v2::changed_rows_2d(&a[oa..oa + len], sb, rows, row_bytes, pitch);
            let exp = ref_box_2d(&a[oa..oa + len], sb, rows, row_bytes, pitch);
            assert_eq!(got, Some(exp), "corner ({rows},{row_bytes},{pitch}) at ({y},{cx})");
            a[idx] ^= 0x01;
        }

        // Random multi-byte dirty patterns, including interior rows tightening x_lo and x_hi.
        for _ in 0..25 {
            let mut flips = Vec::new();
            for _ in 0..(1 + rng(12)) {
                let y = rng(rows);
                let cx = rng(row_bytes);
                let delta = 1 + (rng(255) as u8);
                let idx = oa + y * pitch + cx;
                a[idx] ^= delta;
                flips.push((idx, delta));
            }
            let got = mapped_diff_v2::changed_rows_2d(&a[oa..oa + len], sb, rows, row_bytes, pitch);
            let exp = ref_box_2d(&a[oa..oa + len], sb, rows, row_bytes, pitch);
            assert_eq!(got, Some(exp), "rand ({rows},{row_bytes},{pitch})");
            for (idx, delta) in flips {
                a[idx] ^= delta;
            }
        }
    }
}

#[test]
fn all_byte_delta_values_1_to_255_detected() {
    if !mapped_diff_v2::supported() {
        return;
    }
    let then = vec![0x00u8; 256];
    let mut now = then.clone();
    for delta in 1u8..=255 {
        for pos in [0usize, 1, 15, 31, 32, 63, 127, 128, 223, 224, 255] {
            now[pos] = delta;
            assert_eq!(
                mapped_diff_v2::changed_span(&now, &then),
                Some((pos, pos)),
                "delta={delta:#x} pos={pos}"
            );
            now[pos] = 0;
        }
    }
}
