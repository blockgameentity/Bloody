//! Exhaustive parity tests and pinned-core (`taskset -c 0`) release microbenchmarks
//! for `blood/kernels/indirect_fast_v2.blood` (W12-07).

use std::time::Instant;

use victory_blood::indirect_fast_v2 as if2;

fn ref_coalesce_sorted(starts: &[u64], lens: &[u64]) -> Option<Vec<(u64, u64)>> {
    let n = starts.len().min(lens.len());
    let (mut out, mut cur, mut prev_s) = (Vec::new(), None::<(u64, u64)>, 0u64);
    for i in 0..n {
        let (s, l) = (starts[i], lens[i]);
        if i > 0 && s < prev_s { return None; }
        prev_s = s;
        if l == 0 { continue; }
        let e = s.saturating_add(l);
        match cur {
            None => cur = Some((s, e)),
            Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
            Some(done) => { out.push(done); cur = Some((s, e)); }
        }
    }
    if let Some(done) = cur { out.push(done); }
    Some(out)
}

fn ref_dedup_batch(starts: &[u64], lens: &[u64], max_out: usize) -> Option<Vec<(u64, u64)>> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (&s, &l) in starts.iter().zip(lens) {
        if l == 0 { continue; }
        let pair = (s, s.saturating_add(l));
        if !out.contains(&pair) {
            if out.len() >= max_out { return None; }
            out.push(pair);
        }
    }
    Some(out)
}

fn ref_dirty_span_mask(ss: &[u64], se: &[u64], ds: u64, de: u64) -> (Vec<u8>, usize) {
    let n = ss.len().min(se.len());
    let mut bits = vec![0u8; n.div_ceil(8)];
    if ds >= de { return (bits, 0); }
    let mut hits = 0usize;
    for i in 0..n {
        if ss[i] < se[i] && ss[i] < de && ds < se[i] {
            bits[i / 8] |= 1u8 << (i % 8);
            hits += 1;
        }
    }
    (bits, hits)
}

fn ref_spans_contained_any(ss: &[u64], se: &[u64], qs: u64, qe: u64) -> u32 {
    if qs >= qe { return 0; }
    let mut flags = 0u32;
    for (&s, &e) in ss.iter().zip(se) {
        if s < e && s < qe && qs < e {
            flags |= if2::SPAN_OVERLAP;
            if s <= qs && qe <= e { return flags | if2::SPAN_CONTAINED; }
        }
    }
    flags
}

fn ref_sig_arg_offsets(kinds: &[u8], counts: &[u32], strides: &[u32], counted: &[u8]) -> (Vec<u64>, Vec<u8>, usize) {
    let n = kinds.len().min(counts.len()).min(strides.len()).min(counted.len());
    let (mut out_b, mut out_f, mut active) = (vec![0u64; n], vec![0u8; n], 0usize);
    for i in 0..n {
        let (k, mx, st, cnt) = (kinds[i], counts[i], strides[i], counted[i] != 0);
        let (mb, is_c, ok) = match k {
            0 => (16u64, false, mx == 1 || st == 16),
            1 => (20u64, false, mx == 1 || st == 20),
            2 | 105 => (12u64, true, !cnt && (mx == 1 || (st >= 12 && st % 4 == 0))),
            10 => (12u64, false, mx == 1 || st == 12),
            _ => (0u64, false, false),
        };
        if !ok { continue; }
        if mx == 0 {
            out_f[i] = if2::SIG_VALID | if2::SIG_NOOP_MAX0 | if is_c { if2::SIG_COMPUTE } else { 0 };
            continue;
        }
        out_b[i] = if mx == 1 { mb } else { u64::from(mx - 1).saturating_mul(u64::from(st)).saturating_add(mb) };
        out_f[i] = if2::SIG_VALID | if is_c { if2::SIG_COMPUTE | if mx > 1 { if2::SIG_MULTI_DISPATCH } else { 0 } } else { 0 };
        active += 1;
    }
    (out_b, out_f, active)
}

fn ref_root_diff_u32(prev: &[u32], curr: &[u32]) -> (Vec<u64>, usize) {
    let n = prev.len().min(curr.len());
    let (mut out, mut changed) = (vec![0u64; n.div_ceil(64)], 0usize);
    for i in 0..n {
        if prev[i] != curr[i] { out[i / 64] |= 1u64 << (i % 64); changed += 1; }
    }
    (out, changed)
}

fn ref_root_diff_u64(prev: &[u64], curr: &[u64]) -> u64 {
    let mut mask = 0u64;
    for (i, (&a, &b)) in prev.iter().zip(curr).take(64).enumerate() {
        if a != b { mask |= 1u64 << i; }
    }
    mask
}

fn ref_pack_dirty_u8(src: &[i32]) -> (Vec<u8>, usize) {
    let (mut out, mut nz) = (vec![0u8; src.len()], 0usize);
    for (dst, &x) in out.iter_mut().zip(src) {
        let b = x.clamp(0, 255) as u8;
        *dst = b;
        if b != 0 { nz += 1; }
    }
    (out, nz)
}

fn ref_blend_bytes(dst: &mut [u8], src: &[u8], mask: &[u8]) -> usize {
    let mut taken = 0usize;
    for ((d, &s), &m) in dst.iter_mut().zip(src).zip(mask) {
        if (m & 0x80) != 0 { *d = s; taken += 1; }
    }
    taken
}

fn ref_blend_f32(dst: &mut [f32], src: &[f32], mask: &[u32]) -> usize {
    let mut taken = 0usize;
    for ((d, &s), &m) in dst.iter_mut().zip(src).zip(mask) {
        if (m & 0x8000_0000) != 0 { *d = f32::from_bits(s.to_bits()); taken += 1; }
    }
    taken
}

fn next_rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn parse_flag_defaults_on_and_disables_explicitly() {
    assert!(if2::parse_flag(None));
    assert!(if2::parse_flag(Some("1")));
    assert!(if2::parse_flag(Some("on")));
    assert!(!if2::parse_flag(Some("0")));
    assert!(!if2::parse_flag(Some("off")));
    assert!(!if2::parse_flag(Some("FALSE")));
    assert!(!if2::parse_flag(Some(" false ")));
    assert_ne!(if2::anchor(), 0);
}

#[test]
fn coalesce_and_dedup_parity() {
    let mut rng = 0x1234_5678_9abc_def0u64;
    for len in [0usize, 1, 2, 3, 4, 7, 8, 15, 31, 64, 129] {
        let mut starts = Vec::with_capacity(len);
        let mut lens = Vec::with_capacity(len);
        let mut cur = 0x1000u64;
        for _ in 0..len {
            let r = next_rng(&mut rng);
            let step = r & 0x3f;
            cur = cur.saturating_add(step);
            starts.push(cur);
            lens.push(if (r & 7) == 0 { 0 } else { (r >> 8) & 0x7f });
        }
        if len >= 2 {
            starts[len - 1] = u64::MAX - 8;
            lens[len - 1] = 64;
        }
        let want = ref_coalesce_sorted(&starts, &lens).unwrap();
        let mut os = vec![0u64; len + 1];
        let mut oe = vec![0u64; len + 1];
        let got_n = if2::coalesce_sorted_ranges(&starts, &lens, &mut os, &mut oe).unwrap();
        let got: Vec<(u64, u64)> = os[..got_n].iter().copied().zip(oe[..got_n].iter().copied()).collect();
        assert_eq!(got, want, "coalesce len={len}");
    }
    // Unsorted rejected.
    let mut os = [0u64; 4];
    let mut oe = [0u64; 4];
    assert_eq!(if2::coalesce_sorted_ranges(&[10, 20, 15], &[4, 4, 4], &mut os, &mut oe), None);
    // Capacity overflow rejected.
    let mut os1 = [0u64; 1];
    let mut oe1 = [0u64; 1];
    assert_eq!(if2::coalesce_sorted_ranges(&[10, 100], &[4, 4], &mut os1, &mut oe1), None);

    // Unsorted dedup parity.
    for len in [0usize, 1, 3, 4, 5, 16, 40, 97] {
        let mut starts = Vec::with_capacity(len);
        let mut lens = Vec::with_capacity(len);
        for _ in 0..len {
            let r = next_rng(&mut rng);
            let slot = r % 13;
            starts.push(if slot == 12 { u64::MAX - 4 } else { 0x5000 + slot * 0x20 });
            lens.push(if (r & 3) == 0 { 0 } else { ((r >> 4) % 3) * 16 + 16 });
        }
        let max_out = 32;
        let want = ref_dedup_batch(&starts, &lens, max_out);
        let mut os = vec![0u64; max_out];
        let mut oe = vec![0u64; max_out];
        let got_n = if2::dedup_ranges_batch(&starts, &lens, &mut os, &mut oe, max_out);
        match (got_n, want) {
            (Some(k), Some(w)) => {
                let got: Vec<(u64, u64)> = os[..k].iter().copied().zip(oe[..k].iter().copied()).collect();
                assert_eq!(got, w, "dedup len={len}");
            }
            (None, None) => {}
            (g, w) => panic!("dedup mismatch len={len}: got={g:?} want={w:?}"),
        }
    }
}

#[test]
fn dirty_span_mask_and_containment_parity() {
    let mut rng = 0xfeed_face_cafe_beefu64;
    for has_hi in [false, true] {
        for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 31, 64, 133] {
            let mut ss = Vec::with_capacity(n);
            let mut se = Vec::with_capacity(n);
            for _ in 0..n {
                let base = if has_hi && (next_rng(&mut rng) & 3) == 0 {
                    0xffff_0000_0000_0000u64
                } else {
                    0x1000_0000u64
                };
                let s = base + (next_rng(&mut rng) & 0xfff);
                let l = match next_rng(&mut rng) & 7 {
                    0 => 0,
                    _ => (next_rng(&mut rng) & 0xff) + 1,
                };
                ss.push(s);
                se.push(s.saturating_add(l));
            }
            for _ in 0..16 {
                let base = if has_hi && (next_rng(&mut rng) & 1) == 0 {
                    0xffff_0000_0000_0000u64
                } else {
                    0x1000_0000u64
                };
                let ds = base + (next_rng(&mut rng) & 0xfff);
                let dl = if (next_rng(&mut rng) & 7) == 0 { 0 } else { (next_rng(&mut rng) & 0x7f) + 1 };
                let de = ds.saturating_add(dl);
                let (want_bits, want_hits) = ref_dirty_span_mask(&ss, &se, ds, de);
                let mut got_bits = vec![0xffu8; want_bits.len()];
                let got_hits = if2::dirty_span_mask(&ss, &se, has_hi, ds, de, &mut got_bits).unwrap();
                assert_eq!((got_hits, &got_bits), (want_hits, &want_bits), "mask hi={has_hi} n={n}");

                let want_c = ref_spans_contained_any(&ss, &se, ds, de);
                let got_c = if2::spans_contained_any(&ss, &se, has_hi, ds, de);
                assert_eq!(got_c, want_c, "contain hi={has_hi} n={n}");
            }
        }
    }
}

#[test]
fn sig_arg_offsets_exhaustive_parity() {
    let mut rng = 0x0bad_f00d_dead_beefu64;
    let special = [0u8, 1, 2, 3, 9, 10, 11, 15, 16, 17, 18, 26, 104, 105, 106, 128, 130, 138, 233, 255];
    for n in [0usize, 1, 7, 31, 32, 33, 63, 64, 137] {
        let (mut kinds, mut counts, mut strides, mut counted) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let r = next_rng(&mut rng);
            kinds.push(if i < special.len() { special[i] } else { special[(r as usize) % special.len()] });
            counts.push(match r & 7 { 0 => 0, 1 => 1, 2 => 2, 3 => 4, 4 => u32::MAX, _ => ((r >> 4) as u32) & 0xff });
            strides.push(match (r >> 12) & 7 { 0 => 0, 1 => 8, 2 => 12, 3 => 14, 4 => 16, 5 => 20, 6 => 24, _ => ((r >> 16) as u32) & 0x3f });
            counted.push(((r >> 24) & 1) as u8);
        }
        let (want_b, want_f, want_a) = ref_sig_arg_offsets(&kinds, &counts, &strides, &counted);
        let (mut got_b, mut got_f) = (vec![99u64; n], vec![99u8; n]);
        let got_a = if2::sig_arg_offsets(&kinds, &counts, &strides, &counted, &mut got_b, &mut got_f).unwrap();
        assert_eq!((got_a, got_b, got_f), (want_a, want_b, want_f), "sig n={n}");
    }
}

#[test]
fn root_diffs_pack_blend_and_probe_parity() {
    let mut rng = 0xaaaa_5555_1357_2468u64;
    for n in [0usize, 1, 7, 8, 9, 31, 63, 64, 65, 128, 199] {
        let a: Vec<u32> = (0..n).map(|_| next_rng(&mut rng) as u32).collect();
        let b: Vec<u32> = a.iter().map(|&v| if (next_rng(&mut rng) & 3) == 0 { v ^ 1 } else { v }).collect();
        let (want_m, want_c) = ref_root_diff_u32(&a, &b);
        let mut got_m = vec![0xdead_beefu64; want_m.len()];
        assert_eq!((if2::root_diff_u32_mask(&a, &b, &mut got_m).unwrap(), &got_m), (want_c, &want_m), "u32 diff n={n}");
    }
    for n in [0usize, 1, 3, 4, 7, 8, 33, 63, 64, 80] {
        let a: Vec<u64> = (0..n).map(|_| next_rng(&mut rng)).collect();
        let b: Vec<u64> = a.iter().enumerate().map(|(i, &v)| if (next_rng(&mut rng) & 3) == 0 { v ^ (1u64 << (i & 63)) } else { v }).collect();
        assert_eq!(if2::root_diff_u64_mask64(&a, &b), ref_root_diff_u64(&a, &b), "u64 diff n={n}");
    }
    for n in [0usize, 1, 15, 31, 32, 33, 64, 99, 160] {
        let src: Vec<i32> = (0..n).map(|i| [i32::MIN, -100, -1, 0, 1, 127, 128, 255, i32::MAX][i % 9]).collect();
        let (want, want_nz) = ref_pack_dirty_u8(&src);
        let mut got = vec![0xabu8; n];
        assert_eq!((if2::pack_slot_dirty_u8(&src, &mut got).unwrap(), &got), (want_nz, &want), "pack n={n}");
    }
    for n in [0usize, 1, 17, 31, 32, 33, 96, 131] {
        let (mut dst_b, mut dst_r) = ((0..n).map(|i| i as u8).collect::<Vec<_>>(), (0..n).map(|i| i as u8).collect::<Vec<_>>());
        let src: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(37).wrapping_add(5)).collect();
        let mask: Vec<u8> = (0..n).map(|_| [0x00, 0x7f, 0x80, 0xff][(next_rng(&mut rng) & 3) as usize]).collect();
        assert_eq!((if2::blend_root_bytes(&mut dst_b, &src, &mask).unwrap(), &dst_b), (ref_blend_bytes(&mut dst_r, &src, &mask), &dst_r), "blend_bytes n={n}");
    }
    for n in [0usize, 1, 7, 8, 9, 32, 67] {
        let mut dst_b: Vec<f32> = (0..n).map(|i| f32::from_bits(match i % 4 { 0 => 0x8000_0000, 1 => 0x7fc0_1234, _ => (1.5 + i as f32).to_bits() })).collect();
        let mut dst_r = dst_b.clone();
        let src: Vec<f32> = (0..n).map(|i| f32::from_bits(match i % 5 { 0 => 0x7f80_0001, 1 => 0x8000_0000, _ => (-2.25 - i as f32).to_bits() })).collect();
        let mask: Vec<u32> = (0..n).map(|_| [0x0000_0000, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff][(next_rng(&mut rng) & 3) as usize]).collect();
        let got_t = if2::blend_f32_args(&mut dst_b, &src, &mask).unwrap();
        let want_t = ref_blend_f32(&mut dst_r, &src, &mask);
        assert_eq!((got_t, dst_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()), (want_t, dst_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()), "blend_f32 n={n}");
    }
    let slots: [u64; 32] = std::array::from_fn(|i| 0x10_0000 + (i as u64) * 3);
    for (i, &s) in slots.iter().enumerate() { assert_eq!(if2::probe_page_u64x32(&slots, s), Some(i)); }
    assert_eq!(if2::probe_page_u64x32(&slots, 0x9999), None);
}

fn bench_pair<F: FnMut(usize)>(name: &str, iters: u64, mut f: F) {
    let mut r_ns = 0.0f64;
    let mut b_ns = 0.0f64;
    let rounds = 6usize;
    for r in 0..rounds {
        for side in [r & 1, 1 - (r & 1)] {
            for _ in 0..(iters / 10).max(16) {
                f(side);
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                f(side);
            }
            let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            if side == 0 { r_ns += ns; } else { b_ns += ns; }
        }
    }
    r_ns /= rounds as f64;
    b_ns /= rounds as f64;
    let speedup = r_ns / b_ns;
    println!("{name:34} | rust {r_ns:8.1} ns | blood {b_ns:8.1} ns | {speedup:5.2}x");
}

#[test]
#[ignore = "timing: taskset -c 0 cargo test -p victory-blood --release --test indirect_fast_v2_parity bench_indirect_fast_v2 -- --ignored --nocapture"]
fn bench_indirect_fast_v2() {
    let mut rng = 0x5151_7373_9595_b7b7u64;
    let n = 1024usize;
    let mut span_s = Vec::with_capacity(n);
    let mut span_e = Vec::with_capacity(n);
    let mut lens = Vec::with_capacity(n);
    for _ in 0..n {
        let s = 0x1000_0000 + (next_rng(&mut rng) & 0x3f_ffff);
        let l = (next_rng(&mut rng) & 0xfff) + 16;
        span_s.push(s);
        span_e.push(s + l);
        lens.push(l);
    }
    let mut out_bits = vec![0u8; n.div_ceil(8)];
    bench_pair("dirty_span_mask (1024)", 20_000, |side| {
        if side == 0 {
            let mut h = 0usize;
            out_bits.fill(0);
            for i in 0..n {
                if span_s[i] < span_e[i] && span_s[i] < 0x1020_0100 && 0x1020_0000 < span_e[i] {
                    out_bits[i / 8] |= 1 << (i % 8);
                    h += 1;
                }
            }
            std::hint::black_box(h);
        } else {
            std::hint::black_box(if2::dirty_span_mask(&span_s, &span_e, false, 0x1020_0000, 0x1020_0100, &mut out_bits));
        }
    });

    bench_pair("spans_contained_any (1024)", 20_000, |side| {
        if side == 0 {
            std::hint::black_box(ref_spans_contained_any(&span_s, &span_e, 0x1030_0000, 0x1030_0020));
        } else {
            std::hint::black_box(if2::spans_contained_any(&span_s, &span_e, false, 0x1030_0000, 0x1030_0020));
        }
    });

    let mut kinds = vec![0u8; n];
    let mut counts = vec![0u32; n];
    let mut strides = vec![0u32; n];
    let counted = vec![0u8; n];
    for i in 0..n {
        kinds[i] = [0u8, 1, 2, 10, 105][i % 5];
        counts[i] = (i % 4) as u32 + 1;
        strides[i] = match kinds[i] { 0 => 16, 1 => 20, _ => 12 };
    }
    let mut ob = vec![0u64; n];
    let mut of = vec![0u8; n];
    bench_pair("sig_arg_offsets (1024)", 10_000, |side| {
        if side == 0 {
            let mut active = 0usize;
            for i in 0..n {
                let (mb, is_c, ok) = match kinds[i] {
                    0 => (16u64, false, counts[i] == 1 || strides[i] == 16),
                    1 => (20u64, false, counts[i] == 1 || strides[i] == 20),
                    2 | 105 => (12u64, true, counted[i] == 0 && (counts[i] == 1 || (strides[i] >= 12 && strides[i] % 4 == 0))),
                    10 => (12u64, false, counts[i] == 1 || strides[i] == 12),
                    _ => (0u64, false, false),
                };
                if ok && counts[i] > 0 {
                    ob[i] = u64::from(counts[i] - 1) * u64::from(strides[i]) + mb;
                    of[i] = 1 | if is_c { 2 } else { 0 };
                    active += 1;
                } else {
                    ob[i] = 0;
                    of[i] = 0;
                }
            }
            std::hint::black_box(active);
        } else {
            std::hint::black_box(if2::sig_arg_offsets(&kinds, &counts, &strides, &counted, &mut ob, &mut of));
        }
    });

    let p32: Vec<u32> = (0..128u32).collect();
    let mut c32 = p32.clone();
    c32[17] ^= 1;
    c32[91] ^= 2;
    let mut m64 = [0u64; 2];
    bench_pair("root_diff_u32_mask (128)", 100_000, |side| {
        if side == 0 {
            let mut ch = 0usize;
            m64 = [0, 0];
            for i in 0..128usize {
                if p32[i] != c32[i] {
                    m64[i / 64] |= 1u64 << (i % 64);
                    ch += 1;
                }
            }
            std::hint::black_box((ch, m64));
        } else {
            std::hint::black_box(if2::root_diff_u32_mask(&p32, &c32, &mut m64));
        }
    });

    let p64: Vec<u64> = (0..64u64).map(|i| i * 17).collect();
    let mut c64 = p64.clone();
    c64[31] ^= 1;
    bench_pair("root_diff_u64_mask64 (64)", 200_000, |side| {
        if side == 0 {
            let mut m = 0u64;
            for i in 0..64usize {
                if p64[i] != c64[i] {
                    m |= 1u64 << i;
                }
            }
            std::hint::black_box(m);
        } else {
            std::hint::black_box(if2::root_diff_u64_mask64(&p64, &c64));
        }
    });

    let d_i32: Vec<i32> = (0..256i32).map(|i| i * 3 - 100).collect();
    let mut p_u8 = vec![0u8; 256];
    bench_pair("pack_slot_dirty_u8 (256)", 100_000, |side| {
        if side == 0 {
            let mut nz = 0usize;
            for i in 0..256usize {
                let b = d_i32[i].clamp(0, 255) as u8;
                p_u8[i] = b;
                if b != 0 { nz += 1; }
            }
            std::hint::black_box(nz);
        } else {
            std::hint::black_box(if2::pack_slot_dirty_u8(&d_i32, &mut p_u8));
        }
    });

    let mut dst_b = vec![1u8; 256];
    let src_b = vec![2u8; 256];
    let m_b: Vec<u8> = (0..256usize).map(|i| if i % 3 == 0 { 0x80 } else { 0 }).collect();
    bench_pair("blend_root_bytes (256)", 100_000, |side| {
        if side == 0 {
            std::hint::black_box(ref_blend_bytes(&mut dst_b, &src_b, &m_b));
        } else {
            std::hint::black_box(if2::blend_root_bytes(&mut dst_b, &src_b, &m_b));
        }
    });

    let mut dst_f = vec![1.0f32; 64];
    let src_f = vec![2.0f32; 64];
    let m_f: Vec<u32> = (0..64usize).map(|i| if i % 3 == 0 { 0x8000_0000 } else { 0 }).collect();
    bench_pair("blend_f32_args (64)", 200_000, |side| {
        if side == 0 {
            std::hint::black_box(ref_blend_f32(&mut dst_f, &src_f, &m_f));
        } else {
            std::hint::black_box(if2::blend_f32_args(&mut dst_f, &src_f, &m_f));
        }
    });

    let mut slots = [0u64; 32];
    for (i, s) in slots.iter_mut().enumerate() {
        *s = 0x1000 + i as u64;
    }
    bench_pair("probe_page_u64x32 (hit 23)", 500_000, |side| {
        if side == 0 {
            let mut idx = None;
            for (i, &s) in slots.iter().enumerate() {
                if s == 0x1017 { idx = Some(i); break; }
            }
            std::hint::black_box(idx);
        } else {
            std::hint::black_box(if2::probe_page_u64x32(&slots, 0x1017));
        }
    });

    let mut s_sorted = vec![0u64; 256];
    let mut l_sorted = vec![0u64; 256];
    for i in 0..256usize {
        s_sorted[i] = (i as u64) * 32;
        l_sorted[i] = if i % 3 == 0 { 48 } else { 16 };
    }
    let mut cs = vec![0u64; 256];
    let mut ce = vec![0u64; 256];
    bench_pair("coalesce_sorted_ranges (256)", 50_000, |side| {
        if side == 0 {
            std::hint::black_box(ref_coalesce_sorted(&s_sorted, &l_sorted));
        } else {
            std::hint::black_box(if2::coalesce_sorted_ranges(&s_sorted, &l_sorted, &mut cs, &mut ce));
        }
    });
}
