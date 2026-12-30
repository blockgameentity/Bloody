//! Exhaustive + randomized bit-exact parity tests and pinned-core release benchmarks
//! for `blood/kernels/dstorage_fast.blood` (W11-07).
//!
//! Run parity:
//!   `CARGO_BUILD_JOBS=2 cargo test --release -p victory-blood --test dstorage_fast_parity`
//! Run pinned-core benchmark:
//!   `taskset -c 0 cargo test --release -p victory-blood --test dstorage_fast_parity bench_dstorage_fast -- --ignored --nocapture`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::bcpack::LaneTables;
use victory_blood::bcpack_blocks::BlockTables;
use victory_blood::dstorage_fast::{
    anchor, bcpack_lanes_v2, coalesce_spans, copy_avx2, decode_bcpack_v2, enabled, mark_unspanned,
    parse_enabled, ranges_disjoint, ranges_overlap, supported,
};
use victory_formats::bcpack::{self, Layout, Tables};

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

fn ref_ranges_disjoint(ranges: &[(usize, usize)]) -> bool {
    ranges.windows(2).all(|w| w[0].1 <= w[1].0)
}

fn ref_ranges_overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (sa, ea) = a[i];
        if sa >= ea {
            i += 1;
            continue;
        }
        let (sb, eb) = b[j];
        if sb >= eb {
            j += 1;
            continue;
        }
        if sa < eb && sb < ea {
            return true;
        }
        if ea <= sb {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

fn ref_coalesce_spans_into(
    items: &[[u64; 4]],
    base_gap: u64,
    hard_gap: u64,
    max_span: u64,
    amortize_extra_gap: bool,
    spans: &mut Vec<[u64; 5]>,
) {
    spans.clear();
    let mut i = 0usize;
    while i < items.len() {
        let (file, start, mut end) = (items[i][0], items[i][1], items[i][2]);
        let mut prev_len = end - start;
        let mut j = i + 1;
        while let Some(next) = items.get(j) {
            if next[0] != file {
                break;
            }
            let gap = next[1].saturating_sub(end);
            let next_len = next[2] - next[1];
            let allowed_gap = if amortize_extra_gap {
                base_gap.max(prev_len.saturating_add(next_len).min(hard_gap))
            } else {
                base_gap
            };
            if gap > allowed_gap {
                break;
            }
            let new_end = end.max(next[2]);
            if new_end - start > max_span {
                break;
            }
            end = new_end;
            prev_len = next_len;
            j += 1;
        }
        if j - i >= 2 {
            spans.push([file, start, end, i as u64, (j - i) as u64]);
        }
        i = j;
    }
}

fn ref_coalesce_spans(
    items: &[[u64; 4]],
    base_gap: u64,
    hard_gap: u64,
    max_span: u64,
    amortize_extra_gap: bool,
) -> Vec<[u64; 5]> {
    let mut spans = Vec::new();
    ref_coalesce_spans_into(items, base_gap, hard_gap, max_span, amortize_extra_gap, &mut spans);
    spans
}

fn gen_sorted_disjoint(rng: &mut Rng, n: usize, max_gap: usize, max_len: usize, allow_empty: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(n);
    let mut cur = rng.next_usize(4096);
    for _ in 0..n {
        let gap = rng.next_usize(max_gap + 1);
        cur = cur.saturating_add(gap);
        let len = if allow_empty && rng.next_usize(6) == 0 {
            0
        } else {
            1 + rng.next_usize(max_len)
        };
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

fn gen_sorted_items(rng: &mut Rng, n: usize, files: u64) -> Vec<[u64; 4]> {
    let mut items = Vec::with_capacity(n);
    for idx in 0..n {
        let file = 0x1000 + (rng.next_u64() % files) * 0x100;
        let start = rng.next_u64() % (8 << 20);
        let len = 1 + (rng.next_u64() % (256 << 10));
        items.push([file, start, start + len, idx as u64]);
    }
    items.sort_unstable_by_key(|it| (it[0], it[1]));
    items
}

fn make_bcpack_sample(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len).map(|_| (rng.next_u64() >> 24) as u8).collect()
}

fn median_ns(mut samples: Vec<u128>) -> f64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid] as f64
    } else {
        (samples[mid - 1] + samples[mid]) as f64 * 0.5
    }
}

#[test]
fn env_and_anchor_behave() {
    assert!(parse_enabled(None));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("TRUE")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("FALSE")));
    assert!(!parse_enabled(Some("  Off  ")));
    if supported() {
        assert_ne!(anchor(), 0);
        assert!(enabled());
    }
}

#[test]
fn bcpack_lanes_v2_matches_v1_and_rust() {
    if !supported() {
        return;
    }
    let tables = Tables::builtin().expect("builtin bcpack tables");
    let lanes = LaneTables::new(&tables);
    let blocks = BlockTables::new(&tables);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut ok_count = 0usize;
    for round in 0..1200usize {
        let src = make_bcpack_sample(&mut rng, round % 640);
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let block = if matches!(bc, 1 | 4) { 8 } else { 16 };
            let out_len = block * (1 + round % 6);
            let layout = Layout::of(bc, out_len).expect("valid layout");
            let rec_len = (out_len / layout.block) * (16 * layout.per);
            let mut v1_rec = vec![0u8; rec_len];
            let mut v2_rec = vec![0u8; rec_len];
            let v1_ok = lanes.rows(layout.widths, layout.per, &src, &mut v1_rec);
            let v2_ok = bcpack_lanes_v2(&lanes, layout.widths, layout.per, &src, &mut v2_rec);
            assert_eq!(v2_ok, v1_ok, "lanes status BC{bc} round {round}");
            if v1_ok {
                assert_eq!(v2_rec, v1_rec, "lanes bytes BC{bc} round {round}");
                ok_count += 1;
            }

            let mut want = vec![0u8; out_len];
            let mut got = vec![0u8; out_len];
            let r_want = bcpack::decode(bc, &src, &mut want, &tables).is_ok();
            let r_got = decode_bcpack_v2(bc, &src, &mut got, &lanes, &blocks).is_ok();
            assert_eq!(r_got, r_want, "decode status BC{bc} round {round}");
            if r_want {
                assert_eq!(got, want, "decode bytes BC{bc} round {round}");
            }
        }
    }
    assert!(ok_count > 100, "too few valid bcpack decodes: {ok_count}");
    // Bad arguments return false cleanly.
    let mut bad = [0u8; 8];
    assert!(!bcpack_lanes_v2(&lanes, &[1u8; 17], 1, &[], &mut bad));
    assert!(!bcpack_lanes_v2(&lanes, &[1u8; 12], 3, &[], &mut bad));
    assert!(!bcpack_lanes_v2(&lanes, &[1u8; 12], 1, &[], &mut bad));
}

#[test]
fn ranges_disjoint_parity() {
    if !supported() {
        return;
    }
    assert!(ranges_disjoint(&[]));
    assert!(ranges_disjoint(&[(0, 100)]));
    assert!(ranges_disjoint(&[(0, 10), (10, 20)]));
    assert!(!ranges_disjoint(&[(0, 11), (10, 20)]));

    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for len in 0..=80usize {
        let mut ranges = gen_sorted_disjoint(&mut rng, len, 64, 128, true);
        assert_eq!(ranges_disjoint(&ranges), ref_ranges_disjoint(&ranges), "disjoint len={len}");
        if len >= 2 {
            for pos in 0..(len - 1) {
                let prev_end = ranges[pos].1;
                ranges[pos].1 = ranges[pos + 1].0 + 1;
                assert_eq!(
                    ranges_disjoint(&ranges),
                    ref_ranges_disjoint(&ranges),
                    "overlap len={len} pos={pos}"
                );
                ranges[pos].1 = prev_end;
            }
        }
    }
}

#[test]
fn ranges_overlap_parity() {
    if !supported() {
        return;
    }
    assert!(!ranges_overlap(&[], &[(0, 10)]));
    assert!(!ranges_overlap(&[(0, 10)], &[]));
    assert!(!ranges_overlap(&[(0, 10)], &[(10, 20)]));
    assert!(ranges_overlap(&[(0, 11)], &[(10, 20)]));
    assert!(!ranges_overlap(&[(5, 5)], &[(0, 10)]));

    let mut rng = Rng(0x1319_8a2e_0370_7344);
    for _ in 0..500 {
        let na = rng.next_usize(65);
        let nb = rng.next_usize(65);
        let a = gen_sorted_disjoint(&mut rng, na, 256, 128, true);
        let b = gen_sorted_disjoint(&mut rng, nb, 256, 128, true);
        assert_eq!(ranges_overlap(&a, &b), ref_ranges_overlap(&a, &b), "na={na} nb={nb}");
    }
    // Skewed lengths: binary search prefix skip path.
    let big = gen_sorted_disjoint(&mut rng, 256, 32, 64, false);
    for &idx in &[0usize, 1, 15, 16, 127, 255] {
        let (s, e) = big[idx];
        assert!(ranges_overlap(&big, &[(s, s + 1)]));
        assert!(ranges_overlap(&[(s, s + 1)], &big));
        assert!(!ranges_overlap(&big, &[(e, e)]));
        if idx + 1 < big.len() && big[idx + 1].0 > e {
            let gap = (e, big[idx + 1].0);
            assert!(!ranges_overlap(&big, &[gap]));
            assert!(!ranges_overlap(&[gap], &big));
        }
    }
}

#[test]
fn coalesce_spans_parity() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0xa409_3822_299f_31d0);
    let mut out = vec![[0u64; 5]; 512];
    for amort in [false, true] {
        for len in [0usize, 1, 2, 3, 7, 16, 64, 192] {
            for _ in 0..20 {
                let items = gen_sorted_items(&mut rng, len, 4);
                let want = ref_coalesce_spans(&items, 64 << 10, 128 << 10, 4 << 20, amort);
                let got_n = coalesce_spans(&items, 64 << 10, 128 << 10, 4 << 20, amort, &mut out)
                    .expect("enough span capacity");
                assert_eq!(&out[..got_n], want.as_slice(), "amort={amort} len={len}");
            }
        }
    }
    // Overflow saturation on `prev_len + next_len` and tiny `out_spans` capacity.
    let sat_items = [
        [1u64, 0, u64::MAX - 10, 0],
        [1u64, u64::MAX - 5, u64::MAX, 1],
    ];
    let want_sat = ref_coalesce_spans(&sat_items, 4, 100, u64::MAX, true);
    let got_sat = coalesce_spans(&sat_items, 4, 100, u64::MAX, true, &mut out).expect("sat");
    assert_eq!(&out[..got_sat], want_sat.as_slice());

    let pair = [[1u64, 0, 10, 0], [1u64, 10, 20, 1]];
    let mut zero_cap: Vec<[u64; 5]> = Vec::new();
    assert!(coalesce_spans(&pair, 64, 64, 1024, false, &mut zero_cap).is_none());
}

#[test]
fn mark_unspanned_parity() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0x082e_fa98_ec4e_6c89);
    let mut out = vec![0u64; 600];
    for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 257, 513] {
        // All unspanned.
        let zeros = vec![0u8; len];
        let want_z: Vec<u64> = (0..len as u64).collect();
        let wz = mark_unspanned(&zeros, &mut out).expect("zeros");
        assert_eq!(&out[..wz], want_z.as_slice(), "zeros len={len}");
        // All spanned.
        let ones = vec![1u8; len];
        assert_eq!(mark_unspanned(&ones, &mut out), Some(0), "ones len={len}");
        // Random mix.
        let mut flags = vec![0u8; len];
        let mut want = Vec::new();
        for (i, f) in flags.iter_mut().enumerate() {
            let bit = (rng.next_u64() & 1) as u8;
            *f = bit;
            if bit == 0 {
                want.push(i as u64);
            }
        }
        let w = mark_unspanned(&flags, &mut out).expect("rand");
        assert_eq!(&out[..w], want.as_slice(), "rand len={len}");
    }
    // Too-small output rejected cleanly.
    let mut tiny = [0u64; 3];
    assert!(mark_unspanned(&[0u8; 4], &mut tiny).is_none());
}

#[test]
fn copy_avx2_parity() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0x4528_21e6_38d0_1377);
    for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 127, 128, 129, 4096, 65536, 300_000] {
        let src: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let mut dst = vec![0xAAu8; len];
        assert!(copy_avx2(&src, &mut dst), "len={len}");
        assert_eq!(dst, src, "len={len}");
    }
    // Misaligned sub-slice parity.
    let src: Vec<u8> = (0..4096).map(|i| (i * 37) as u8).collect();
    let mut dst = vec![0u8; 4096];
    assert!(copy_avx2(&src[3..4091], &mut dst[5..4093]));
    assert_eq!(&dst[5..4093], &src[3..4091]);
    // Too-small dst returns false.
    let mut short = vec![0u8; 10];
    assert!(!copy_avx2(&src[..11], &mut short));
}

fn bench_pair<F: FnMut(), G: FnMut()>(label: &str, runs: usize, iters: usize, mut rust_fn: F, mut blood_fn: G) {
    let (mut sr, mut sb) = (Vec::with_capacity(runs), Vec::with_capacity(runs));
    for _ in 0..runs {
        let t = Instant::now();
        for _ in 0..iters {
            rust_fn();
        }
        sr.push(t.elapsed().as_nanos());
        let t = Instant::now();
        for _ in 0..iters {
            blood_fn();
        }
        sb.push(t.elapsed().as_nanos());
    }
    let (rm, bm) = (median_ns(sr), median_ns(sb));
    println!("{label}: rust={:.1}us blood={:.1}us speedup={:.2}x", rm / 1e3, bm / 1e3, rm / bm);
}

#[test]
#[ignore = "pinned-core release benchmark"]
fn bench_dstorage_fast() {
    assert!(supported(), "AVX2+BMI1+BMI2 required");
    const RUNS: usize = 9;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    // 1. BCPack rANS lanes (v2 Patch #14 vs v1 Blood vs Rust schedule).
    let tables = Tables::builtin().expect("builtin bcpack tables");
    let lanes = LaneTables::new(&tables);
    let mut bc_cases: Vec<(u8, Vec<u8>, usize)> = Vec::new();
    let mut scan_rng = Rng(0x1234_5678_9abc_def0);
    for round in 0..2000usize {
        let src = make_bcpack_sample(&mut scan_rng, 200 + (round % 450));
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let block = if matches!(bc, 1 | 4) { 8 } else { 16 };
            let out_len = block * 32;
            let layout = Layout::of(bc, out_len).unwrap();
            let rec_len = (out_len / layout.block) * (16 * layout.per);
            let mut tmp = vec![0u8; rec_len];
            if lanes.rows(layout.widths, layout.per, &src, &mut tmp) {
                bc_cases.push((bc, src.clone(), out_len));
                if bc_cases.len() >= 128 {
                    break;
                }
            }
        }
        if bc_cases.len() >= 128 {
            break;
        }
    }
    if !bc_cases.is_empty() {
        let mut rec = vec![0u8; 4096];
        let (mut s_v1, mut s_v2, mut s_rs) = (Vec::with_capacity(RUNS), Vec::with_capacity(RUNS), Vec::with_capacity(RUNS));
        for _ in 0..RUNS {
            let t = Instant::now();
            for _ in 0..8 {
                for (bc, src, out_len) in &bc_cases {
                    let layout = Layout::of(*bc, *out_len).unwrap();
                    let rec_len = (*out_len / layout.block) * (16 * layout.per);
                    black_box(lanes.rows(layout.widths, layout.per, src, &mut rec[..rec_len]));
                }
            }
            s_v1.push(t.elapsed().as_nanos());
            let t = Instant::now();
            for _ in 0..8 {
                for (bc, src, out_len) in &bc_cases {
                    let layout = Layout::of(*bc, *out_len).unwrap();
                    let rec_len = (*out_len / layout.block) * (16 * layout.per);
                    black_box(bcpack_lanes_v2(&lanes, layout.widths, layout.per, src, &mut rec[..rec_len]));
                }
            }
            s_v2.push(t.elapsed().as_nanos());
            let t = Instant::now();
            for _ in 0..8 {
                for (bc, src, out_len) in &bc_cases {
                    let layout = Layout::of(*bc, *out_len).unwrap();
                    let rec_len = (*out_len / layout.block) * (16 * layout.per);
                    let mut it = src.iter().copied();
                    let _ = black_box(bcpack::schedule(
                        &tables, layout.widths, layout.per, *out_len / layout.block, |_| it.next(), &mut rec[..rec_len],
                    ));
                }
            }
            s_rs.push(t.elapsed().as_nanos());
        }
        let (v1, v2, rs) = (median_ns(s_v1), median_ns(s_v2), median_ns(s_rs));
        println!(
            "bcpack_lanes ({} valid): rust={:.1}us blood_v1={:.1}us blood_v2={:.1}us (v2/v1={:.2}x v2/rust={:.2}x)",
            bc_cases.len(), rs / 1e3, v1 / 1e3, v2 / 1e3, v1 / v2, rs / v2
        );
    }

    // 2. ranges_disjoint (n = 64, 256).
    for n in [64usize, 256] {
        let r = gen_sorted_disjoint(&mut rng, n, 64, 65536, false);
        bench_pair(&format!("ranges_disjoint n={n}"), RUNS, 10_000, || {
            black_box(ref_ranges_disjoint(black_box(&r)));
        }, || {
            black_box(ranges_disjoint(black_box(&r)));
        });
    }

    // 3. ranges_overlap (random, interleaved disjoint, bbox disjoint, skewed).
    for (na, nb) in [(64usize, 64usize), (256, 256), (4, 256)] {
        let a = gen_sorted_disjoint(&mut rng, na, 256, 128, false);
        let b = gen_sorted_disjoint(&mut rng, nb, 256, 128, false);
        bench_pair(&format!("ranges_overlap_rand {na}x{nb}"), RUNS, 10_000, || {
            black_box(ref_ranges_overlap(black_box(&a), black_box(&b)));
        }, || {
            black_box(ranges_overlap(black_box(&a), black_box(&b)));
        });
    }
    for n in [64usize, 256] {
        let a: Vec<(usize, usize)> = (0..n).map(|i| (i * 1024, i * 1024 + 256)).collect();
        let b: Vec<(usize, usize)> = (0..n).map(|i| (i * 1024 + 512, i * 1024 + 768)).collect();
        bench_pair(&format!("ranges_overlap_interleaved_disjoint {n}x{n}"), RUNS, 10_000, || {
            black_box(ref_ranges_overlap(black_box(&a), black_box(&b)));
        }, || {
            black_box(ranges_overlap(black_box(&a), black_box(&b)));
        });
        let base_b = a.last().unwrap().1 + 4096;
        let b2: Vec<(usize, usize)> = (0..n).map(|i| (base_b + i * 1024, base_b + i * 1024 + 256)).collect();
        bench_pair(&format!("ranges_overlap_bbox_disjoint {n}x{n}"), RUNS, 10_000, || {
            black_box(ref_ranges_overlap(black_box(&a), black_box(&b2)));
        }, || {
            black_box(ranges_overlap(black_box(&a), black_box(&b2)));
        });
    }

    // 4. coalesce_spans (n = 64, 256) — apples-to-apples preallocated output.
    for n in [64usize, 256] {
        let items = gen_sorted_items(&mut rng, n, 2);
        let mut out = vec![[0u64; 5]; n];
        let mut out_r: Vec<[u64; 5]> = Vec::with_capacity(n);
        bench_pair(&format!("coalesce_spans_prealloc n={n}"), RUNS, 5_000, || {
            ref_coalesce_spans_into(black_box(&items), 64 << 10, 128 << 10, 4 << 20, true, &mut out_r);
            black_box(out_r.len());
        }, || {
            black_box(coalesce_spans(black_box(&items), 64 << 10, 128 << 10, 4 << 20, true, &mut out));
        });
    }

    // 5. mark_unspanned (n = 64, 256, 1024).
    for n in [64usize, 256, 1024] {
        let flags: Vec<u8> = (0..n).map(|_| if rng.next_usize(4) == 0 { 0 } else { 1 }).collect();
        let mut out_b = vec![0u64; n];
        let mut out_r = vec![0usize; n];
        bench_pair(&format!("mark_unspanned n={n}"), RUNS, 10_000, || {
            out_r.clear();
            for (i, &f) in black_box(&flags).iter().enumerate() {
                if f == 0 {
                    out_r.push(i);
                }
            }
            black_box(out_r.len());
        }, || {
            black_box(mark_unspanned(black_box(&flags), &mut out_b));
        });
    }

    // 6. copy_avx2 vs copy_from_slice (16 KiB, 64 KiB, 256 KiB, 1 MiB).
    for sz in [16 << 10, 64 << 10, 256 << 10, 1 << 20] {
        let src: Vec<u8> = (0..sz).map(|i| (i * 13) as u8).collect();
        let mut dst = vec![0u8; sz];
        let mut dst2 = vec![0u8; sz];
        let iters = (64 << 20) / sz;
        bench_pair(&format!("copy sz={}K", sz >> 10), RUNS, iters, || {
            dst.copy_from_slice(black_box(&src));
            black_box(dst[0]);
        }, || {
            black_box(copy_avx2(black_box(&src), &mut dst2));
            black_box(dst2[0]);
        });
    }
}
