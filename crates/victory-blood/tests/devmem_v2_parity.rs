//! Exhaustive + randomized parity tests and pinned-core benchmarks for
//! `victory_blood::devmem_v2` (W11-06) vs Rust and `devmem_ops` / `bitmap_scan` v1.

use std::hint::black_box;
use std::time::Instant;

use victory_blood::bitmap_scan as bs1;
use victory_blood::devmem_ops as dm1;
use victory_blood::devmem_v2 as dm2;

const G: u64 = 65536;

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
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn ref_nz_words(words: &[u32]) -> (u64, Vec<u32>) {
    let mut pop = 0u64;
    let mut out = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        if w != 0 {
            pop += u64::from(w.count_ones());
            out.push(i as u32);
        }
    }
    (pop, out)
}

fn ref_scan_bits(words: &[u32]) -> (u64, Vec<u32>) {
    let mut pop = 0u64;
    let mut out = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        let mut x = w;
        while x != 0 {
            let b = x.trailing_zeros();
            out.push(((i as u32) << 5) | b);
            pop += 1;
            x &= x - 1;
        }
    }
    (pop, out)
}

fn ref_readable_end_in(ranges: &[(u64, u64)], va: u64, end: u64) -> u64 {
    let g0 = va / G * G;
    let i = ranges.partition_point(|&(s, l)| s.wrapping_add(l) <= g0);
    match ranges.get(i) {
        Some(&(s, l)) if s <= g0 => s.wrapping_add(l).min(end),
        Some(&(s, _)) if s < end => s.max(va),
        _ => end,
    }
}

fn ref_cap_spans(spans: &[(u64, u64)], start: u64, end: u64) -> u64 {
    if start >= end || spans.is_empty() {
        return end;
    }
    if end <= spans[0].0 || start >= spans[spans.len() - 1].1 {
        return end;
    }
    let idx = spans.partition_point(|&(_, hi)| hi <= start);
    match spans.get(idx) {
        Some(&(lo, _)) if lo < end => lo.max(start),
        _ => end,
    }
}

fn ref_gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    if hi <= lo || address < lo || address >= hi {
        return None;
    }
    let idx = spans.partition_point(|&(_, s_hi)| s_hi <= address);
    let prev_hi = idx.checked_sub(1).map_or(lo, |i| spans[i].1);
    let gap_lo = lo.max(prev_hi);
    let gap_hi = match spans.get(idx) {
        Some(&(s_lo, _)) if s_lo <= address => return None,
        Some(&(s_lo, _)) => hi.min(s_lo),
        None => hi,
    };
    (address >= gap_lo && address < gap_hi).then_some((gap_lo, gap_hi))
}

fn ref_spans_union(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = if j >= b.len() || (i < a.len() && a[i].0 <= b[j].0) {
            i += 1;
            a[i - 1]
        } else {
            j += 1;
            b[j - 1]
        };
        match out.last_mut() {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => out.push(next),
        }
    }
    out
}

fn ref_zero_blocks(buf: &[u8], block: usize) -> Vec<u8> {
    buf.chunks(block)
        .map(|c| u8::from(c.iter().all(|&b| b == 0)))
        .collect()
}

fn ref_seam_delta(a: &[u8], b: &[u8]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            let s = i as u64;
            while i < a.len() && a[i] != b[i] {
                i += 1;
            }
            out.push((s, i as u64));
        } else {
            i += 1;
        }
    }
    out
}

fn ref_state_transitions(a: &[u8], b: &[u8]) -> Vec<u32> {
    a.iter()
        .zip(b.iter())
        .enumerate()
        .filter_map(|(i, (&x, &y))| (x != y).then_some(i as u32))
        .collect()
}

fn ref_granule_coalesce(vas: &[u64]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &va in vas {
        match out.last_mut() {
            Some((_, hi)) if *hi == va => *hi += G,
            Some((lo, hi)) if va >= *lo && va < *hi => {}
            _ => out.push((va, va + G)),
        }
    }
    out
}

fn make_disjoint_spans(rng: &mut Rng, n: usize, start: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(n);
    let mut cur = start;
    for _ in 0..n {
        cur += (1 + rng.range(4) as u64) * G;
        let len = (1 + rng.range(5) as u64) * G;
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

fn make_sorted_ranges_len(spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    spans.iter().map(|&(lo, hi)| (lo, hi - lo)).collect()
}

#[test]
fn env_gate_parsing() {
    assert!(dm2::parse_enabled(None));
    assert!(dm2::parse_enabled(Some("1")));
    assert!(dm2::parse_enabled(Some("on")));
    assert!(dm2::parse_enabled(Some("true")));
    assert!(!dm2::parse_enabled(Some("0")));
    assert!(!dm2::parse_enabled(Some("off")));
    assert!(!dm2::parse_enabled(Some("FALSE")));
    assert_ne!(dm2::anchor(), 0);
}

#[test]
fn bitmap_kernels_parity() {
    let mut rng = Rng(0x1111_2222_3333_4444);
    for &n in &[0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 257, 4096] {
        for mode in 0..4u32 {
            let mut words = vec![0u32; n];
            for w in &mut words {
                *w = match mode {
                    0 => 0,
                    1 => u32::MAX,
                    2 => if rng.range(16) == 0 { rng.next() as u32 } else { 0 },
                    _ => if rng.range(2) == 0 { rng.next() as u32 | 0x8000_0000 } else { 0x8000_0000 },
                };
            }
            let (want_pop, want_nz) = ref_nz_words(&words);
            let mut got_nz = vec![0u32; n];
            let (pop2, cnt2) = dm2::bitmap_nz_words(&words, &mut got_nz).unwrap();
            assert_eq!((pop2, &got_nz[..cnt2]), (want_pop, want_nz.as_slice()), "nz n={n} mode={mode}");
            assert_eq!(dm2::bitmap_popcount(&words), want_pop, "pop n={n} mode={mode}");
            if n > 0 {
                let mut v1_nz = vec![0u32; n];
                let (p1, c1) = bs1::scan_nz_words(&words, &mut v1_nz).unwrap();
                assert_eq!((pop2, &got_nz[..cnt2]), (p1, &v1_nz[..c1]));
            }
            let (want_bpop, want_bits) = ref_scan_bits(&words);
            let mut got_bits = vec![0u32; want_bits.len()];
            let (bp2, bc2) = dm2::bitmap_scan_bits(&words, &mut got_bits).unwrap();
            assert_eq!((bp2, &got_bits[..bc2]), (want_bpop, want_bits.as_slice()), "bits n={n} mode={mode}");
            if !want_nz.is_empty() {
                assert!(dm2::bitmap_nz_words(&words, &mut got_nz[..want_nz.len() - 1]).is_none());
            }
            if !want_bits.is_empty() {
                assert!(dm2::bitmap_scan_bits(&words, &mut got_bits[..want_bits.len() - 1]).is_none());
            }
        }
    }
}

#[test]
fn range_readable_cap_and_gap_parity() {
    let mut rng = Rng(0x2222_3333_4444_5555);
    for &n in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 257, 1024] {
        let spans = make_disjoint_spans(&mut rng, n, 0x1000 * G);
        let ranges = make_sorted_ranges_len(&spans);
        let max_hi = spans.last().map_or(0x2000 * G, |s| s.1) + 4 * G;
        let mut qs = vec![0u64, 1, G - 1, G, 0x1000 * G - 1, 0x1000 * G, max_hi, u64::MAX - 1, u64::MAX];
        for &(lo, hi) in spans.iter().take(16).chain(spans.iter().rev().take(8)) {
            qs.extend([lo.saturating_sub(1), lo, lo + 123, lo + (hi - lo) / 2, hi - 1, hi, hi + 1]);
        }
        for _ in 0..64 {
            qs.push(0x0ff0 * G + (rng.next() % (max_hi - 0x0ff0 * G + 1)));
        }
        let mut vas = Vec::new();
        let mut ends = Vec::new();
        for &s in &qs {
            for &delta in &[0u64, 1, G / 2, G, 3 * G, 32 * G] {
                let e = s.saturating_add(delta);
                vas.push(s);
                ends.push(e);
                assert_eq!(dm2::readable_end_in_one(&ranges, s, e), ref_readable_end_in(&ranges, s, e), "r1 n={n} s={s:#x} e={e:#x}");
                assert_eq!(dm2::cap_spans_one(&spans, s, e), ref_cap_spans(&spans, s, e), "c1 n={n} s={s:#x} e={e:#x}");
                assert_eq!(dm2::gap_in_spans(&spans, s, s.saturating_sub(G), e), ref_gap_in_spans(&spans, s, s.saturating_sub(G), e), "gap n={n} s={s:#x} e={e:#x}");
                assert_eq!(dm2::gap_in_spans(&spans, s, s.saturating_sub(G), e), dm1::gap_in_spans(&spans, s, s.saturating_sub(G), e));
            }
        }
        let mut out_r = vec![0u64; vas.len()];
        let mut out_c = vec![0u64; vas.len()];
        assert!(dm2::readable_end_in_batch(&ranges, &vas, &ends, &mut out_r));
        assert!(dm2::cap_spans_batch(&spans, &vas, &ends, &mut out_c));
        for i in 0..vas.len() {
            assert_eq!(out_r[i], ref_readable_end_in(&ranges, vas[i], ends[i]), "rb n={n} i={i}");
            assert_eq!(out_c[i], ref_cap_spans(&spans, vas[i], ends[i]), "cb n={n} i={i}");
        }
    }
}

#[test]
fn spans_union_parity() {
    let mut rng = Rng(0x3333_4444_5555_6666);
    for &(na, nb) in &[
        (0, 0), (0, 5), (5, 0), (1, 1), (4, 3), (16, 16),
        (32, 1), (64, 3), (256, 4), (512, 16), (4, 256), (16, 512),
        (200, 180), (1024, 3), (3, 1024),
    ] {
        let a = make_disjoint_spans(&mut rng, na, 0x100 * G);
        let b = make_disjoint_spans(&mut rng, nb, 0x100 * G);
        let want = ref_spans_union(&a, &b);
        let mut got = vec![(0u64, 0u64); na + nb];
        let k = dm2::spans_union(&a, &b, &mut got).unwrap();
        assert_eq!(&got[..k], want.as_slice(), "union ({na},{nb})");
        let mut v1 = vec![(0u64, 0u64); na + nb];
        let k1 = dm1::spans_union(&a, &b, &mut v1).unwrap();
        assert_eq!(&got[..k], &v1[..k1]);
        // Adjacent touching spans test
        if na == 256 && nb == 4 {
            let touch: Vec<(u64, u64)> = (0..4).map(|i| (a[i * 10].1, a[i * 10 + 1].0)).collect();
            let want_t = ref_spans_union(&a, &touch);
            let mut got_t = vec![(0u64, 0u64); na + 4];
            let kt = dm2::spans_union(&a, &touch, &mut got_t).unwrap();
            assert_eq!(&got_t[..kt], want_t.as_slice(), "union touching");
        }
    }
    let a = [(0, G), (2 * G, 3 * G)];
    assert!(dm2::spans_union(&a, &a, &mut [(0, 0); 2]).is_none());
}

#[test]
fn zero_blocks_seam_delta_state_and_coalesce_parity() {
    let mut rng = Rng(0x4444_5555_6666_7777);
    // zero_blocks
    for &(len, blk) in &[(0, 4096), (1, 1), (37, 32), (129, 64), (4096 * 5 + 37, 4096), (65536, 4096)] {
        let mut buf = vec![0u8; len];
        if len > 0 {
            for _ in 0..3 {
                let idx = rng.range(len);
                buf[idx] = (rng.next() as u8).max(1);
            }
        }
        let nb = if len == 0 { 0 } else { len.div_ceil(blk) };
        let mut got = vec![0u8; nb];
        assert_eq!(dm2::zero_blocks(&buf, blk, &mut got), Some(nb));
        assert_eq!(got, ref_zero_blocks(&buf, blk), "zb len={len} blk={blk}");
    }
    assert!(dm2::zero_blocks(&[0; 16], 0, &mut []).is_none());

    // seam_delta_ranges
    for &n in &[0usize, 1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 1024, 65536] {
        let a: Vec<u8> = (0..n).map(|i| (i * 17) as u8).collect();
        let mut b = a.clone();
        for _ in 0..(n / 16).min(12) {
            let s = rng.range(n.max(1));
            let e = (s + 1 + rng.range(70)).min(n);
            for byte in &mut b[s..e] {
                *byte ^= 0x5A;
            }
        }
        if n > 0 {
            b[0] ^= 1;
            b[n - 1] ^= 2;
        }
        let want = ref_seam_delta(&a, &b);
        let mut os = vec![0u64; want.len() + 4];
        let mut oe = vec![0u64; want.len() + 4];
        let k = dm2::seam_delta_ranges(&a, &b, &mut os, &mut oe).unwrap();
        let got: Vec<(u64, u64)> = (0..k).map(|i| (os[i], oe[i])).collect();
        assert_eq!(got, want, "seam n={n}");
        let mut s1 = vec![0u64; want.len() + 4];
        let mut e1 = vec![0u64; want.len() + 4];
        let k1 = dm1::seam_delta_ranges(&a, &b, &mut s1, &mut e1).unwrap();
        assert_eq!((k, &os[..k], &oe[..k]), (k1, &s1[..k1], &e1[..k1]));
        if !want.is_empty() {
            assert!(dm2::seam_delta_ranges(&a, &b, &mut os[..want.len() - 1], &mut oe[..want.len() - 1]).is_none());
        }
    }

    // pack_state_transitions
    for &n in &[0usize, 1, 31, 32, 33, 63, 64, 65, 129, 4096] {
        let a: Vec<u8> = (0..n).map(|i| (i & 7) as u8).collect();
        let mut b = a.clone();
        for byte in &mut b {
            if rng.range(11) == 0 {
                *byte ^= 1;
            }
        }
        let want = ref_state_transitions(&a, &b);
        let mut out = vec![0u32; n];
        let k = dm2::pack_state_transitions(&a, &b, &mut out).unwrap();
        assert_eq!(&out[..k], want.as_slice(), "state n={n}");
        if !want.is_empty() {
            assert!(dm2::pack_state_transitions(&a, &b, &mut out[..want.len() - 1]).is_none());
        }
    }

    // granule_pages_coalesce
    for &n in &[0usize, 1, 2, 4, 5, 6, 8, 9, 64, 1024] {
        let mut vas = Vec::with_capacity(n);
        let mut cur = 0x1000 * G;
        for _ in 0..n {
            match rng.range(5) {
                0 => {} // duplicate
                1..=3 => cur += G,
                _ => cur += (2 + rng.range(4) as u64) * G,
            }
            vas.push(cur);
        }
        let want = ref_granule_coalesce(&vas);
        let mut out = vec![(0u64, 0u64); n.max(1)];
        let k = dm2::granule_pages_coalesce(&vas, &mut out).unwrap();
        assert_eq!(&out[..k], want.as_slice(), "coalesce n={n}");
    }
}

fn time_best<F: FnMut() -> u64>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..iters {
            acc = acc.wrapping_add(black_box(f()));
        }
        black_box(acc);
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        if ns < best {
            best = ns;
        }
    }
    best
}

#[test]
#[ignore = "pinned-core benchmark: run with taskset -c 0 cargo test --release -p victory-blood --test devmem_v2_parity -- --ignored --nocapture"]
fn bench_devmem_v2_vs_rust_and_v1() {
    let mut rng = Rng(0xdead_beef_cafe_babe);

    // 1. Bitmap 131,072 words (512 KiB) — sparse (0.1%) and medium (5%)
    for (label, pct) in [("sparse 0.1%", 1000usize), ("med 5%", 20usize)] {
        let mut words = vec![0u32; 131_072];
        for w in &mut words {
            if rng.range(pct) == 0 {
                *w = (rng.next() as u32) | 1;
            }
        }
        let mut out = vec![0u32; words.len()];
        let t_rust = time_best(100, || ref_nz_words(&words).0);
        let t_v1 = time_best(100, || bs1::scan_nz_words(&words, &mut out).unwrap().0);
        let t_v2 = time_best(100, || dm2::bitmap_nz_words(&words, &mut out).unwrap().0);
        eprintln!("bitmap_nz_words ({label}): rust={t_rust:.0}ns v1={t_v1:.0}ns v2={t_v2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", t_rust / t_v2, t_v1 / t_v2);

        let t_pr = time_best(100, || words.iter().map(|w| u64::from(w.count_ones())).sum::<u64>());
        let t_p1 = time_best(100, || bs1::popcount(&words));
        let t_p2 = time_best(100, || dm2::bitmap_popcount(&words));
        eprintln!("bitmap_popcount ({label}): rust={t_pr:.0}ns v1={t_p1:.0}ns v2={t_p2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", t_pr / t_p2, t_p1 / t_p2);
    }

    // 2. readable_end_in & cap_spans & gap_in_spans (n=1024 and n=16)
    for &n in &[16usize, 1024, 16384] {
        let spans = make_disjoint_spans(&mut rng, n, 0x1000 * G);
        let ranges = make_sorted_ranges_len(&spans);
        let max_hi = spans.last().unwrap().1 + G;
        let qn = 1024usize;
        let vas: Vec<u64> = (0..qn).map(|_| 0x1000 * G + (rng.next() % (max_hi - 0x1000 * G))).collect();
        let ends: Vec<u64> = vas.iter().map(|&v| v + 4 * G).collect();
        let mut out_r = vec![0u64; qn];

        let tr_one = time_best(50, || vas.iter().zip(&ends).fold(0u64, |a, (&v, &e)| a ^ ref_readable_end_in(&ranges, v, e)));
        let t2_one = time_best(50, || vas.iter().zip(&ends).fold(0u64, |a, (&v, &e)| a ^ dm2::readable_end_in_one(&ranges, v, e)));
        let t2_bat = time_best(50, || { dm2::readable_end_in_batch(&ranges, &vas, &ends, &mut out_r); out_r[0] });
        eprintln!("readable_end_in (n={n:5}, {qn}q): rust={tr_one:.0}ns v2_one={t2_one:.0}ns ({:.2}x) v2_batch={t2_bat:.0}ns ({:.2}x)", tr_one / t2_one, tr_one / t2_bat);

        let tc_rust = time_best(50, || vas.iter().zip(&ends).fold(0u64, |a, (&v, &e)| a ^ ref_cap_spans(&spans, v, e)));
        let tc_one = time_best(50, || vas.iter().zip(&ends).fold(0u64, |a, (&v, &e)| a ^ dm2::cap_spans_one(&spans, v, e)));
        let tc_bat = time_best(50, || { dm2::cap_spans_batch(&spans, &vas, &ends, &mut out_r); out_r[0] });
        eprintln!("cap_spans       (n={n:5}, {qn}q): rust={tc_rust:.0}ns v2_one={tc_one:.0}ns ({:.2}x) v2_batch={tc_bat:.0}ns ({:.2}x)", tc_rust / tc_one, tc_rust / tc_bat);

        let tg_rust = time_best(50, || vas.iter().fold(0u64, |a, &v| a ^ ref_gap_in_spans(&spans, v, 0x1000 * G, max_hi).map_or(0, |x| x.0)));
        let tg_v1 = time_best(50, || vas.iter().fold(0u64, |a, &v| a ^ dm1::gap_in_spans(&spans, v, 0x1000 * G, max_hi).map_or(0, |x| x.0)));
        let tg_v2 = time_best(50, || vas.iter().fold(0u64, |a, &v| a ^ dm2::gap_in_spans(&spans, v, 0x1000 * G, max_hi).map_or(0, |x| x.0)));
        eprintln!("gap_in_spans    (n={n:5}, {qn}q): rust={tg_rust:.0}ns v1={tg_v1:.0}ns v2={tg_v2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", tg_rust / tg_v2, tg_v1 / tg_v2);
    }

    // 3. spans_union (imbalanced 16k + 16 scattered, balanced 4k + 4k)
    let a16 = make_disjoint_spans(&mut rng, 16384, 0x100 * G);
    let b16_scat: Vec<(u64, u64)> = (0..16).map(|i| (a16[i * 1000].1, a16[i * 1000 + 1].0)).collect();
    let mut uout = vec![(0u64, 0u64); a16.len() + b16_scat.len()];
    let tur = time_best(200, || ref_spans_union(&a16, &b16_scat).len() as u64);
    let tu1 = time_best(200, || dm1::spans_union(&a16, &b16_scat, &mut uout).unwrap() as u64);
    let tu2 = time_best(200, || dm2::spans_union(&a16, &b16_scat, &mut uout).unwrap() as u64);
    eprintln!("spans_union     (16k+16sc):rust={tur:.0}ns v1={tu1:.0}ns v2={tu2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", tur / tu2, tu1 / tu2);
    for (label, na, nb) in [("16k+16", 16384usize, 16usize), ("4k+4k", 4096, 4096)] {
        let a = make_disjoint_spans(&mut rng, na, 0x100 * G);
        let b = make_disjoint_spans(&mut rng, nb, 0x100 * G);
        let mut out = vec![(0u64, 0u64); na + nb];
        let tr = time_best(200, || ref_spans_union(&a, &b).len() as u64);
        let t1 = time_best(200, || dm1::spans_union(&a, &b, &mut out).unwrap() as u64);
        let t2 = time_best(200, || dm2::spans_union(&a, &b, &mut out).unwrap() as u64);
        eprintln!("spans_union     ({label}): rust={tr:.0}ns v1={t1:.0}ns v2={t2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", tr / t2, t1 / t2);
    }

    // 4. zero_blocks (1 MiB, 4 KiB blocks)
    let mut zbuf = vec![0u8; 1 << 20];
    zbuf[500_000] = 1;
    let mut zout = vec![0u8; 256];
    let tzr = time_best(200, || ref_zero_blocks(&zbuf, 4096)[0] as u64);
    let tz1 = time_best(200, || dm1::zero_blocks(&zbuf, 4096, &mut zout).unwrap() as u64);
    let tz2 = time_best(200, || dm2::zero_blocks(&zbuf, 4096, &mut zout).unwrap() as u64);
    eprintln!("zero_blocks     (1MiB/4K): rust={tzr:.0}ns v1={tz1:.0}ns v2={tz2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", tzr / tz2, tz1 / tz2);

    // 5. seam_delta_ranges (64 KiB page, sparse diffs)
    let sa = vec![0xAAu8; 65536];
    let mut sb = sa.clone();
    sb[120..145].fill(1);
    sb[40000..40128].fill(2);
    let (mut os, mut oe) = (vec![0u64; 1024], vec![0u64; 1024]);
    let tsr = time_best(500, || ref_seam_delta(&sa, &sb).len() as u64);
    let ts1 = time_best(500, || dm1::seam_delta_ranges(&sa, &sb, &mut os, &mut oe).unwrap() as u64);
    let ts2 = time_best(500, || dm2::seam_delta_ranges(&sa, &sb, &mut os, &mut oe).unwrap() as u64);
    eprintln!("seam_delta      (64KiB):   rust={tsr:.0}ns v1={ts1:.0}ns v2={ts2:.0}ns  v2/rust={:.2}x v2/v1={:.2}x", tsr / ts2, ts1 / ts2);

    // 6. pack_state_transitions (32,768 pages, 1% changed)
    let pa = vec![1u8; 32768];
    let mut pb = pa.clone();
    for i in (0..pb.len()).step_by(100) { pb[i] = 2; }
    let mut pout = vec![0u32; 32768];
    let tpr = time_best(500, || ref_state_transitions(&pa, &pb).len() as u64);
    let tp2 = time_best(500, || dm2::pack_state_transitions(&pa, &pb, &mut pout).unwrap() as u64);
    eprintln!("state_trans     (32K 1%):  rust={tpr:.0}ns v2={tp2:.0}ns  v2/rust={:.2}x", tpr / tp2);

    // 7. granule_pages_coalesce (16,384 sorted pages, mostly contiguous)
    let mut vas = Vec::with_capacity(16384);
    let mut cur = 0x1000 * G;
    for i in 0..16384 {
        cur += if i % 16 == 0 { 3 * G } else { G };
        vas.push(cur);
    }
    let mut gout = vec![(0u64, 0u64); 16384];
    let tcr = time_best(500, || ref_granule_coalesce(&vas).len() as u64);
    let tc2 = time_best(500, || dm2::granule_pages_coalesce(&vas, &mut gout).unwrap() as u64);
    eprintln!("granule_coalesce(16K):     rust={tcr:.0}ns v2={tc2:.0}ns  v2/rust={:.2}x", tcr / tc2);
}
