//! Exhaustive + randomized parity tests and pinned-core 3-way benchmarks for
//! `blood/kernels/table_scan_v2.blood` (W8-13).

use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

use victory_blood::table_scan_v2::{
    MergeSlotsOut, TSV2_RADIX_BUCKETS, anchor, digest_slot32_xxh3, digest_slots_fast,
    digest_slots_xxh3, enabled, find_run_avx2, find_u64, log_overlap, sort_dedup_merge_slots,
    supported,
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
    fn range(&mut self, hi: u64) -> u64 {
        if hi == 0 { 0 } else { self.next() % hi }
    }
}

fn ref_log_overlap(
    log: &VecDeque<(u64, u64, u64)>,
    since: u64,
    target: u64,
    target_end: u64,
) -> bool {
    if log.front().is_none_or(|&(oldest, ..)| oldest > since + 1) {
        return true;
    }
    log.iter()
        .rev()
        .take_while(|e| e.0 > since)
        .any(|&(_, s, e)| s < target_end && target < e)
}

fn ref_sort_dedup_merge(
    slots: &mut Vec<u64>,
    max_ranges: usize,
    merge_gap: u64,
) -> (Vec<(u64, u64)>, bool) {
    slots.sort_unstable();
    slots.dedup();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for &s in slots.iter() {
        let s_end = s.saturating_add(32);
        match ranges.last_mut() {
            Some(last) if s <= last.1.saturating_add(merge_gap) => last.1 = s_end,
            _ => ranges.push((s, s_end)),
        }
    }
    if ranges.len() > max_ranges {
        (Vec::new(), true)
    } else {
        (ranges, false)
    }
}

#[test]
fn anchor_links_and_cpu_check() {
    assert_ne!(anchor(), 0);
    let _ = supported();
    let _ = enabled();
}

#[test]
fn log_overlap_exhaustive_and_wraparound() {
    const CAP: usize = 32;
    let mut epochs = [0u64; CAP];
    let mut starts = [0u64; CAP];
    let mut ends = [0u64; CAP];
    let mut dq: VecDeque<(u64, u64, u64)> = VecDeque::new();
    let mut head = 0usize;
    let mut count = 0usize;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    // Empty ring always returns true (stale).
    assert!(log_overlap(&epochs, &starts, &ends, head, count, 0, 100, 200));

    for ep in 1u64..=180 {
        let s = (rng.range(64)) * 0x100;
        let len = (1 + rng.range(16)) * 0x100;
        let e = s + len;
        if count == CAP {
            (epochs[head], starts[head], ends[head]) = (ep, s, e);
            head = (head + 1) % CAP;
            dq.pop_front();
        } else {
            let tail = (head + count) % CAP;
            (epochs[tail], starts[tail], ends[tail]) = (ep, s, e);
            count += 1;
        }
        dq.push_back((ep, s, e));
        // Check a grid of `since` values (including evicted, exact boundary, and current).
        let oldest = dq.front().unwrap().0;
        let candidates = [
            0, oldest.saturating_sub(2), oldest.saturating_sub(1), oldest,
            oldest + 1, ep.saturating_sub(16), ep.saturating_sub(5), ep.saturating_sub(1), ep,
        ];
        for &since in &candidates {
            for _ in 0..8 {
                let t = rng.range(72) * 0x100;
                let te = t + (1 + rng.range(8)) * 0x100;
                let expected = ref_log_overlap(&dq, since, t, te);
                let got = log_overlap(&epochs, &starts, &ends, head, count, since, t, te);
                assert_eq!(
                    got, expected,
                    "ep={ep} head={head} count={count} since={since} [{t:#x}, {te:#x})"
                );
            }
        }
        // Exact non-overlapping touch boundary check on the last entry.
        let got_before = log_overlap(&epochs, &starts, &ends, head, count, ep - 1, s.saturating_sub(0x100), s);
        let exp_before = ref_log_overlap(&dq, ep - 1, s.saturating_sub(0x100), s);
        assert_eq!(got_before, exp_before);
        let got_after = log_overlap(&epochs, &starts, &ends, head, count, ep - 1, e, e + 0x100);
        let exp_after = ref_log_overlap(&dq, ep - 1, e, e + 0x100);
        assert_eq!(got_after, exp_after);
    }

    // Invalid buffer lengths return conservative `true`.
    assert!(log_overlap(&epochs[..4], &starts, &ends, 0, 4, 10, 0, 1));
    assert!(log_overlap(&epochs, &starts, &ends, CAP, 1, 10, 0, 1));
}

#[test]
fn find_u64_exhaustive() {
    for n in 0usize..=48 {
        let words: Vec<u64> = (0..n as u64).map(|i| 0x1000 + i * 32).collect();
        for pos in 0..n {
            assert_eq!(find_u64(&words, words[pos]), Some(pos), "n={n} pos={pos}");
        }
        assert_eq!(find_u64(&words, 0xdead_beef), None, "n={n} miss");
        if n >= 3 {
            let mut dup = words.clone();
            let v = dup[n / 3];
            dup[n - 1] = v;
            assert_eq!(find_u64(&dup, v), Some(n / 3), "n={n} dup first");
        }
    }
}

#[test]
fn sort_dedup_merge_slots_parity() {
    let mut rng = Rng(0xfeed_face_cafe_babe);
    let mut scratch = vec![0u64; 16384];
    let mut counts = [0u32; TSV2_RADIX_BUCKETS];
    let mut out_ranges = [0u64; 64 * 2];

    // Edge cases including near-u64::MAX.
    let cases: Vec<Vec<u64>> = vec![
        vec![],
        vec![0x7f00_0000_0000],
        vec![u64::MAX - 10, u64::MAX - 40, u64::MAX - 10],
        vec![0x2000; 64],
        (0..47u64).rev().map(|i| 0x7e00_0000 + i * 32).collect(),
        (0..48u64).rev().map(|i| 0x7e00_0000 + i * 32).collect(),
        (0..49u64).rev().map(|i| 0x7e00_0000 + i * 32).collect(),
        (0..200u64).map(|i| 0x7e00_0000 + i * 0x2000).collect(), // > 64 ranges
    ];
    for case in cases {
        let mut blood = case.clone();
        let mut rust = case.clone();
        let (exp_ranges, exp_ovf) = ref_sort_dedup_merge(&mut rust, 64, 1024);
        let got = sort_dedup_merge_slots(&mut blood, &mut scratch, &mut counts, &mut out_ranges, 64, 1024).expect("valid buffers");
        match got {
            MergeSlotsOut::Overflow { dedup_len } => {
                assert!(exp_ovf, "unexpected overflow");
                assert_eq!(&blood[..dedup_len], rust.as_slice());
            }
            MergeSlotsOut::Ranges { dedup_len, range_count } => {
                assert!(!exp_ovf, "expected overflow");
                assert_eq!(&blood[..dedup_len], rust.as_slice());
                let got_ranges: Vec<(u64, u64)> = (0..range_count)
                    .map(|i| (out_ranges[i * 2], out_ranges[i * 2 + 1]))
                    .collect();
                assert_eq!(got_ranges, exp_ranges);
            }
        }
    }

    // Randomized stress across sizes spanning insertion sort and adaptive radix sort.
    for &n in &[1usize, 7, 16, 48, 49, 128, 513, 2048, 8192, 16384] {
        for mode in 0..3 {
            let base = 0x7f00_0000_0000u64;
            let data: Vec<u64> = (0..n)
                .map(|_| match mode {
                    0 => base + rng.range(256) * 32,          // clustered (few ranges, many dups)
                    1 => base + rng.range(100_000) * 32,      // sparse (many ranges / overflow)
                    _ => rng.next() & !31u64,                 // full 64-bit random aligned addresses
                })
                .collect();
            let mut blood = data.clone();
            let mut rust = data;
            let (exp_ranges, exp_ovf) = ref_sort_dedup_merge(&mut rust, 64, 1024);
            let got = sort_dedup_merge_slots(&mut blood, &mut scratch, &mut counts, &mut out_ranges, 64, 1024).expect("valid buffers");
            match got {
                MergeSlotsOut::Overflow { dedup_len } => {
                    assert!(exp_ovf, "n={n} mode={mode}");
                    assert_eq!(&blood[..dedup_len], rust.as_slice(), "n={n} mode={mode}");
                }
                MergeSlotsOut::Ranges { dedup_len, range_count } => {
                    assert!(!exp_ovf, "n={n} mode={mode}");
                    assert_eq!(&blood[..dedup_len], rust.as_slice(), "n={n} mode={mode}");
                    let got_ranges: Vec<(u64, u64)> = (0..range_count)
                        .map(|i| (out_ranges[i * 2], out_ranges[i * 2 + 1]))
                        .collect();
                    assert_eq!(got_ranges, exp_ranges, "n={n} mode={mode}");
                }
            }
        }
    }

    // Invalid buffer returns None (never traps).
    let mut small = [3u64, 1, 2];
    let mut tiny_ranges = [0u64; 2];
    assert_eq!(sort_dedup_merge_slots(&mut small, &mut scratch, &mut counts, &mut tiny_ranges, 4, 1024), None);
}

#[test]
fn digest_slots_xxh3_bit_exact() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for &n_slots in &[0usize, 1, 2, 3, 4, 7, 16, 63, 128] {
        let mut table = vec![0u8; n_slots * 32];
        for (k, chunk) in table.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let v = match k % 4 {
                0 => 0u64,
                1 => u64::MAX,
                2 => k as u64,
                _ => rng.next(),
            };
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let mut out = vec![0u64; n_slots];
        assert!(digest_slots_xxh3(&table, &mut out));
        for i in 0..n_slots {
            let slot: &[u8; 32] = table[i * 32..(i + 1) * 32].try_into().unwrap();
            let exp = xxhash_rust::xxh3::xxh3_64(slot);
            assert_eq!(out[i], exp, "batch mismatch at n_slots={n_slots} i={i}");
            assert_eq!(digest_slot32_xxh3(slot), exp, "single mismatch at i={i}");
        }
    }
    assert!(!digest_slots_xxh3(&[0u8; 31], &mut [0u64; 1]));
}

#[test]
fn digest_slots_fast_avalanche() {
    let mut rng = Rng(0xcafe_babe_0102_0304);
    let mut base = [0u8; 32];
    for chunk in base.as_chunks_mut::<8>().0 {
        chunk.copy_from_slice(&rng.next().to_le_bytes());
    }
    let mut h0 = [0u64; 1];
    assert!(digest_slots_fast(&base, &mut h0));
    let mut total_flips = 0u64;
    let mut trials = 0u64;
    for byte in 0..32 {
        for bit in 0..8 {
            let mut m = base;
            m[byte] ^= 1 << bit;
            let mut h1 = [0u64; 1];
            assert!(digest_slots_fast(&m, &mut h1));
            assert_ne!(h1[0], h0[0]);
            total_flips += u64::from((h1[0] ^ h0[0]).count_ones());
            trials += 1;
        }
    }
    let avg = total_flips as f64 / trials as f64;
    assert!((28.0..=36.0).contains(&avg), "poor avalanche avg={avg:.2}");
}

#[test]
fn find_run_avx2_exhaustive() {
    let mut lo = [0u64; 8];
    let mut hi = [0u64; 8];
    for i in 0..8 {
        lo[i] = (i as u64 + 1) * 0x1000;
        hi[i] = lo[i] + 0x800;
    }
    for len in 0..=8 {
        for mask in 0u64..(1u64 << len) {
            for probe in 0..10u64 {
                let buf = probe * 0x1000 + 0x200;
                let end = buf + 0x100;
                let exp = (0..len).find(|&i| ((mask >> i) & 1) != 0 && lo[i] <= buf && end <= hi[i]);
                let got = find_run_avx2(&lo, &hi, mask, buf, end, len);
                assert_eq!(got, exp, "len={len} mask={mask:#b} buf={buf:#x}");
            }
            // Boundary past hi.
            let buf = 0x1780;
            let end = 0x1880;
            let exp = (0..len).find(|&i| ((mask >> i) & 1) != 0 && lo[i] <= buf && end <= hi[i]);
            assert_eq!(find_run_avx2(&lo, &hi, mask, buf, end, len), exp);
        }
    }
}

#[test]
#[ignore = "pinned-core 3-way benchmark: run with taskset -c 0"]
fn bench_table_scan_v2_3way() {
    let mut rng = Rng(0x2468_ace0_1357_9bdf);

    // 1. log_overlap (1024-entry ring, 64 active entries since `since`, miss at end)
    {
        const CAP: usize = 1024;
        let mut dq = VecDeque::with_capacity(CAP);
        let mut epochs = [0u64; CAP];
        let mut starts = [0u64; CAP];
        let mut ends = [0u64; CAP];
        for i in 0..CAP {
            let (ep, s) = (100 + i as u64, (i as u64) * 0x1000);
            let e = s + 0x400;
            dq.push_back((ep, s, e));
            (epochs[i], starts[i], ends[i]) = (ep, s, e);
        }
        let since = 100 + CAP as u64 - 65; // scans 64 entries
        let target = 0x9999_0000;
        let target_end = target + 0x100;
        let iters = 200_000u32;

        let t0 = Instant::now();
        let mut acc0 = 0usize;
        for _ in 0..iters {
            acc0 += usize::from(ref_log_overlap(black_box(&dq), black_box(since), black_box(target), black_box(target_end)));
        }
        let d_orig = t0.elapsed();

        let t1 = Instant::now();
        let mut acc1 = 0usize;
        for _ in 0..iters {
            let mut hit = false;
            if epochs[0] > since + 1 {
                hit = true;
            } else {
                let mut i = CAP;
                while i > 0 {
                    i -= 1;
                    if epochs[i] <= since { break; }
                    if starts[i] < target_end && target < ends[i] { hit = true; break; }
                }
            }
            acc1 += usize::from(hit);
        }
        let d_safe = t1.elapsed();

        let t2 = Instant::now();
        let mut acc2 = 0usize;
        for _ in 0..iters {
            acc2 += usize::from(log_overlap(black_box(&epochs), black_box(&starts), black_box(&ends), 0, CAP, black_box(since), black_box(target), black_box(target_end)));
        }
        let d_blood = t2.elapsed();
        assert_eq!((acc0, acc1), (acc2, acc2));
        println!(
            "log_overlap(64 active): orig_dq={:.1} ns | safe_soa={:.1} ns | blood_avx2={:.1} ns | vs_orig={:.2}x | vs_safe={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }

    // 2. find_u64 (n=32, n=128, n=512)
    for &n in &[8usize, 32, 128, 512] {
        let words: Vec<u64> = (0..n as u64).map(|i| 0x7e00_0000 + i * 32).collect();
        let target = words[n - 1];
        let iters = 200_000u32;

        let t0 = Instant::now();
        let mut a0 = 0usize;
        for _ in 0..iters {
            a0 += black_box(&words).iter().position(|&s| s == black_box(target)).unwrap_or(0);
        }
        let d_orig = t0.elapsed();

        let t1 = Instant::now();
        let mut a1 = 0usize;
        for _ in 0..iters {
            let mut found = 0usize;
            for (i, &w) in black_box(&words).iter().enumerate() {
                if w == black_box(target) { found = i; break; }
            }
            a1 += found;
        }
        let d_safe = t1.elapsed();

        let t2 = Instant::now();
        let mut a2 = 0usize;
        for _ in 0..iters {
            a2 += find_u64(black_box(&words), black_box(target)).unwrap_or(0);
        }
        let d_blood = t2.elapsed();
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "find_u64(n={n:3}):        orig={:.1} ns | safe_scan={:.1} ns | blood_avx2={:.1} ns | vs_orig={:.2}x | vs_safe={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }

    // 3. sort_dedup_merge_slots (n=64, 512, 4096)
    for &n in &[64usize, 512, 4096] {
        let base = 0x7f00_0000_0000u64;
        let orig_data: Vec<u64> = (0..n).map(|_| base + rng.range(16_384) * 32).collect();
        let iters = if n <= 512 { 5_000u32 } else { 800u32 };
        let mut buf = vec![0u64; n];
        let mut scratch = vec![0u64; n];
        let mut counts = [0u32; TSV2_RADIX_BUCKETS];
        let mut out_ranges = [0u64; 64 * 2];

        let t0 = Instant::now();
        let mut a0 = 0usize;
        for _ in 0..iters {
            let mut v = orig_data.clone();
            let (r, ovf) = ref_sort_dedup_merge(&mut v, 64, 1024);
            a0 += black_box(v.len()) + if ovf { 0xff } else { r.len() };
        }
        let d_orig = t0.elapsed();

        let t1 = Instant::now();
        let mut a1 = 0usize;
        for _ in 0..iters {
            buf.copy_from_slice(&orig_data);
            buf.sort_unstable();
            let mut d = 1usize;
            let mut cur_lo = buf[0];
            let mut cur_hi = buf[0].saturating_add(32);
            let mut rc = 0usize;
            let mut ovf = false;
            for i in 1..n {
                let s = buf[i];
                if s != buf[d - 1] {
                    buf[d] = s;
                    d += 1;
                    if !ovf {
                        if s <= cur_hi.saturating_add(1024) {
                            cur_hi = s.saturating_add(32);
                        } else if rc < 64 {
                            out_ranges[rc * 2] = cur_lo;
                            out_ranges[rc * 2 + 1] = cur_hi;
                            rc += 1;
                            cur_lo = s;
                            cur_hi = s.saturating_add(32);
                        } else {
                            ovf = true;
                        }
                    }
                }
            }
            if !ovf {
                if rc < 64 { out_ranges[rc * 2] = cur_lo; out_ranges[rc * 2 + 1] = cur_hi; rc += 1; } else { ovf = true; }
            }
            a1 += black_box(d) + if ovf { 0xff } else { rc };
        }
        let d_safe = t1.elapsed();

        let t2 = Instant::now();
        let mut a2 = 0usize;
        for _ in 0..iters {
            buf.copy_from_slice(&orig_data);
            let res = sort_dedup_merge_slots(&mut buf, &mut scratch, &mut counts, &mut out_ranges, 64, 1024).unwrap();
            a2 += match res {
                MergeSlotsOut::Ranges { dedup_len, range_count } => dedup_len + range_count,
                MergeSlotsOut::Overflow { dedup_len } => dedup_len + 0xff,
            };
        }
        let d_blood = t2.elapsed();
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "sort_merge(n={n:4}):      orig={:.0} ns | safe_inplace={:.0} ns | blood_radix={:.0} ns | vs_orig={:.2}x | vs_safe={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }

    // 4. digest_slots (n_slots=12, 64)
    for &ns in &[12usize, 64] {
        let mut table = vec![0u8; ns * 32];
        for c in table.as_chunks_mut::<8>().0 {
            c.copy_from_slice(&rng.next().to_le_bytes());
        }
        let mut out = vec![0u64; ns];
        let iters = 100_000u32;

        let t0 = Instant::now();
        let mut a0 = 0u64;
        for _ in 0..iters {
            for i in 0..ns {
                out[i] = xxhash_rust::xxh3::xxh3_64(black_box(&table[i * 32..(i + 1) * 32]));
            }
            a0 ^= black_box(out[ns - 1]);
        }
        let d_orig = t0.elapsed();

        let t1 = Instant::now();
        let mut a1 = 0u64;
        for _ in 0..iters {
            assert!(digest_slots_xxh3(black_box(&table), black_box(&mut out)));
            a1 ^= black_box(out[ns - 1]);
        }
        let d_xxh_blood = t1.elapsed();
        assert_eq!(a0, a1);

        let t2 = Instant::now();
        let mut a2 = 0u64;
        for _ in 0..iters {
            assert!(digest_slots_fast(black_box(&table), black_box(&mut out)));
            a2 ^= black_box(out[ns - 1]);
        }
        let d_fast_blood = t2.elapsed();
        black_box(a2);
        println!(
            "digest_slots(n={ns:2}):     rust_xxh3={:.1} ns | blood_xxh3={:.1} ns (x{:.2}) | blood_avx2_fast={:.1} ns (x{:.2})",
            d_orig.as_nanos() as f64 / iters as f64,
            d_xxh_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_xxh_blood.as_secs_f64(),
            d_fast_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_fast_blood.as_secs_f64(),
        );
    }

    // 5. find_run_avx2 (8 runs, hit at slot 7)
    {
        let lo = [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000];
        let hi = [0x1800u64, 0x2800, 0x3800, 0x4800, 0x5800, 0x6800, 0x7800, 0x8800];
        #[repr(C)]
        struct AoSRun { lo: u64, hi: u64, dev: u64, pub_lo: u64, pub_hi: u64, win_gen: u64, keys: [u64; 4] }
        let aos: [AoSRun; 8] = std::array::from_fn(|i| AoSRun {
            lo: lo[i], hi: hi[i], dev: 0, pub_lo: 0, pub_hi: 0, win_gen: 0, keys: [1; 4],
        });
        let (buf, end, valid_mask) = (0x8200u64, 0x8300u64, 0xffu64);
        let iters = 1_000_000u32;

        let t0 = Instant::now();
        let mut a0 = 0usize;
        for _ in 0..iters {
            let mut hit = 0usize;
            for i in 0..8 {
                let r = &black_box(&aos)[i];
                if r.lo <= black_box(buf) && black_box(end) <= r.hi && r.keys == [1; 4] { hit = i; break; }
            }
            a0 += hit;
        }
        let d_orig = t0.elapsed();

        let t1 = Instant::now();
        let mut a1 = 0usize;
        for _ in 0..iters {
            let mut hit = 0usize;
            for i in 0..8 {
                if ((valid_mask >> i) & 1) != 0 && black_box(&lo)[i] <= black_box(buf) && black_box(end) <= black_box(&hi)[i] {
                    hit = i;
                    break;
                }
            }
            a1 += hit;
        }
        let d_safe = t1.elapsed();

        let t2 = Instant::now();
        let mut a2 = 0usize;
        for _ in 0..iters {
            a2 += find_run_avx2(black_box(&lo), black_box(&hi), black_box(valid_mask), black_box(buf), black_box(end), 8).unwrap_or(0);
        }
        let d_blood = t2.elapsed();
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "find_run(8, tail):        orig_aos={:.1} ns | safe_soa={:.1} ns | blood_avx2={:.1} ns | vs_orig={:.2}x | vs_safe={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }
}
