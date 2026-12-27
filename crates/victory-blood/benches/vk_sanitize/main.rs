
//! Head-to-head benchmark & parity check: Blood v0.0.25 AVX2 `vk_sanitize` kernels
//! vs live Rust (`victory-vulkan::sanitize` / `victory-shader::guard_dir` logic)
//! vs matched safe Rust.
//!
//! Run: `CARGO_BUILD_JOBS=2 scripts/shell taskset -c 16 cargo bench -j 2 -p victory-blood --bench vk_sanitize`

use std::hint::black_box;
use std::time::Instant;
use victory_blood::vk_sanitize;

include!("ref_impl.rs");

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Live-load shaped ranges: 2 giant heaps + scattered 64 KiB-aligned imports across 28 GiB.
fn make_live_ranges(n: usize, seed: u64) -> (Vec<Range>, Vec<u64>, Vec<u64>, Vec<u64>) {
    let mut next = rng(seed);
    let mut raw: Vec<(u64, u64)> = Vec::with_capacity(n);
    if n >= 2 {
        raw.push((0x0400_0000, 4u64 << 30));
        raw.push((0x1_8000_0000, 2u64 << 30));
    }
    let mut at = 0x2_4000_0000u64;
    while raw.len() < n {
        let span = ((1 + (next() % 16)) << 16) + if raw.len() % 17 == 0 { 0x100 } else { 0 };
        let gap = (1 + (next() % 64)) << 20;
        raw.push((at, span));
        at += span + gap;
    }
    raw.sort_unstable();
    let ranges: Vec<Range> = raw.into_iter().take(n).map(|(base, span)| Range { base, span }).collect();
    let bases: Vec<u64> = ranges.iter().map(|r| r.base).collect();
    let spans: Vec<u64> = ranges.iter().map(|r| r.span).collect();
    let ends: Vec<u64> = ranges.iter().map(|r| r.end()).collect();
    (ranges, bases, spans, ends)
}

fn verify_edge_cases() {
    let edge_sets: Vec<Vec<(u64, u64)>> = vec![
        vec![],
        vec![(0, 0x1000)],
        vec![(0, 1 << 23), ((1 << 23) + 1, 5), (3 << 23, 1 << 23), (5 << 23, 1)],
        vec![
            (0x1000, 0x10000),
            (0x20000, 0x10000),
            (0x40000, 0x10000),
            (1u64 << 30, 40u64 << 30),
            (50u64 << 30, 1),
            (70u64 << 30, 1u64 << 30),
            (512u64 << 30, 512u64 << 30),
            (u64::MAX - 0xfff, 0xff),
        ],
        vec![(1 << 23, 1 << 23), (2 << 23, 1 << 16), (2 << 23 | 0x20000, 1 << 16)],
    ];
    let mut next = rng(0xcafe_babe);
    for raw in edge_sets {
        let ranges: Vec<Range> = raw.iter().map(|&(b, s)| Range { base: b, span: s }).collect();
        let bases: Vec<u64> = ranges.iter().map(|r| r.base).collect();
        let spans: Vec<u64> = ranges.iter().map(|r| r.span).collect();
        let ends: Vec<u64> = ranges.iter().map(|r| r.end()).collect();

        let mut want_words = vec![0xdead_beefu32; TABLE_WORDS];
        let mut safe_words = vec![0xdead_beefu32; TABLE_WORDS];
        let mut blood_words = vec![0xdead_beefu32; TABLE_WORDS];
        live_encode_words(&ranges, &bases, &mut want_words);
        safe_rust_encode_words(&bases, &spans, &mut safe_words);
        assert!(vk_sanitize::encode_words(&bases, &spans, &mut blood_words));
        assert_eq!(safe_words, want_words, "safe encode mismatch for n={}", ranges.len());
        assert_eq!(blood_words, want_words, "blood encode mismatch for n={}", ranges.len());

        let mut want_dir = vec![9u32; BUCKETS];
        let mut safe_dir = vec![9u32; BUCKETS];
        let mut blood_dir = vec![9u32; BUCKETS];
        live_dir_write(&bases, &mut want_dir);
        safe_rust_dir_write(&bases, &mut safe_dir);
        assert!(vk_sanitize::dir_write(&bases, &mut blood_dir));
        assert_eq!(safe_dir, want_dir);
        assert_eq!(blood_dir, want_dir);

        let want_hot = live_hot2(&ranges);
        let got_hot = vk_sanitize::hot2(&bases, &spans);
        assert_eq!(got_hot.0, want_hot[0].map(|r| (r.base, r.end())));
        assert_eq!(got_hot.1, want_hot[1].map(|r| (r.base, r.end())));

        let mut addrs = vec![0u64, 1, u64::MAX, u64::MAX - 1, (1 << 23) - 1, 1 << 23, (BUCKETS as u64) << BUCKET_BITS];
        let mut qspans = vec![0u64, 1, 1, 2, 1, 4, 8];
        for r in &ranges {
            for &a in &[r.base.saturating_sub(1), r.base, r.end().saturating_sub(1), r.end()] {
                for &s in &[0u64, 1, 4, 8, u64::MAX] {
                    addrs.push(a);
                    qspans.push(s);
                }
            }
        }
        for _ in 0..256 {
            addrs.push(next());
            qspans.push(next() % 1024);
        }
        let qn = addrs.len();
        let (mut want, mut rs, mut rb, mut rd, mut bs, mut bb, mut bd) = (
            vec![2u8; qn], vec![2u8; qn], vec![2u8; qn], vec![2u8; qn],
            vec![2u8; qn], vec![2u8; qn], vec![2u8; qn],
        );
        live_contains_batch(&ranges, &addrs, &qspans, &mut want);
        safe_rust_contains_scan(&bases, &ends, &addrs, &qspans, &mut rs);
        safe_rust_contains_bsearch(&bases, &ends, &addrs, &qspans, &mut rb);
        safe_rust_contains_dir(&bases, &ends, &want_dir, &addrs, &qspans, &mut rd);
        assert!(vk_sanitize::contains_scan(&bases, &ends, &addrs, &qspans, &mut bs));
        assert!(vk_sanitize::contains_bsearch(&bases, &ends, &addrs, &qspans, &mut bb));
        assert!(vk_sanitize::contains_dir(&bases, &ends, &want_dir, &addrs, &qspans, &mut bd));
        assert_eq!(rs, want);
        assert_eq!(rb, want);
        assert_eq!(rd, want);
        assert_eq!(bs, want);
        assert_eq!(bb, want);
        assert_eq!(bd, want);
    }
    println!("parity: ALL edge cases PASSED (empty, 1, zero, u64::MAX, bucket edges, unaligned, multi-bucket)");
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    assert!(vk_sanitize::supported(), "AVX2 + BMI1 required");
    verify_edge_cases();

    const ROUNDS: usize = 31;
    let mut next = rng(0x1234_5678_9abc_def0);

    println!("\n=== BATCH CONTAINS (ns/query, median of {ROUNDS} rounds, 1024 mixed queries) ===");
    println!(
        "{:>5} | {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "N", "livePP", "rustScan", "rustBS4", "rustDir", "bldScan", "bldBS4", "bldDir", "B/live", "B/safe"
    );
    for &n in &[8usize, 16, 32, 64, 256, 600, 1024] {
        let (ranges, bases, _spans, ends) = make_live_ranges(n, 0xabcd + n as u64);
        let mut dir = vec![0u32; BUCKETS];
        safe_rust_dir_write(&bases, &mut dir);
        let qn = 1024usize;
        let mut addrs = Vec::with_capacity(qn);
        let mut qspans = Vec::with_capacity(qn);
        for i in 0..qn {
            if i % 3 == 0 {
                // Hit inside random range
                let r = ranges[(next() as usize) % n];
                let off = next() % r.span;
                addrs.push(r.base + off);
                qspans.push(1 + (next() % 16));
            } else if i % 3 == 1 {
                // Hot heap hit
                let r = ranges[(next() as usize) % 2.min(n)];
                addrs.push(r.base + (next() % (r.span - 64)));
                qspans.push(16);
            } else {
                // Miss
                addrs.push(0x3_0000_0000 + (next() % (32u64 << 30)));
                qspans.push(16);
            }
        }
        let iters = 256usize;
        let mut out = vec![0u8; qn];
        let mut want = vec![0u8; qn];
        live_contains_batch(&ranges, &addrs, &qspans, &mut want);
        let mut ts: [Vec<f64>; 7] = Default::default();
        for r in 0..ROUNDS {
            for step in 0..7 {
                let arm = (r + step) % 7;
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {
                    match arm {
                        0 => live_contains_batch(black_box(&ranges), black_box(&addrs), black_box(&qspans), &mut out),
                        1 => safe_rust_contains_scan(black_box(&bases), black_box(&ends), black_box(&addrs), black_box(&qspans), &mut out),
                        2 => safe_rust_contains_bsearch(black_box(&bases), black_box(&ends), black_box(&addrs), black_box(&qspans), &mut out),
                        3 => safe_rust_contains_dir(black_box(&bases), black_box(&ends), black_box(&dir), black_box(&addrs), black_box(&qspans), &mut out),
                        4 => { vk_sanitize::contains_scan(black_box(&bases), black_box(&ends), black_box(&addrs), black_box(&qspans), &mut out); }
                        5 => { vk_sanitize::contains_bsearch(black_box(&bases), black_box(&ends), black_box(&addrs), black_box(&qspans), &mut out); }
                        _ => { vk_sanitize::contains_dir(black_box(&bases), black_box(&ends), black_box(&dir), black_box(&addrs), black_box(&qspans), &mut out); }
                    }
                    acc = acc.wrapping_add(black_box(out[0] as u64) + black_box(out[qn - 1] as u64));
                }
                black_box(acc);
                assert_eq!(out, want, "arm {arm} mismatch at n={n}");
                ts[arm].push(t0.elapsed().as_nanos() as f64 / (iters * qn) as f64);
            }
        }
        let [live, rsc, rbs, rdr, bsc, bbs, bdr] = ts.map(median);
        let best_r = rsc.min(rbs).min(rdr);
        let best_b = bsc.min(bbs).min(bdr);
        println!(
            "{n:>5} | {live:>8.2} {rsc:>9.2} {rbs:>9.2} {rdr:>9.2} {bsc:>9.2} {bbs:>9.2} {bdr:>9.2} | {:>6.2}x {:>6.2}x",
            live / best_b,
            best_r / best_b,
        );
    }

    println!("\n=== DIR_WRITE (us/call, median of {ROUNDS} rounds, 8192 buckets) ===");
    for &n in &[0usize, 16, 256, 600, 1024] {
        let (_ranges, bases, _spans, _ends) = make_live_ranges(n, 0x5555 + n as u64);
        let mut out_l = vec![0u32; BUCKETS];
        let mut out_s = vec![0u32; BUCKETS];
        let mut out_b = vec![0u32; BUCKETS];
        let iters = 500usize;
        let mut ts: [Vec<f64>; 3] = Default::default();
        for r in 0..ROUNDS {
            for step in 0..3 {
                let arm = (r + step) % 3;
                let t0 = Instant::now();
                for _ in 0..iters {
                    match arm {
                        0 => live_dir_write(black_box(&bases), black_box(&mut out_l)),
                        1 => safe_rust_dir_write(black_box(&bases), black_box(&mut out_s)),
                        _ => { vk_sanitize::dir_write(black_box(&bases), black_box(&mut out_b)); }
                    }
                }
                ts[arm].push(t0.elapsed().as_nanos() as f64 / (iters as f64 * 1e3));
            }
        }
        assert_eq!(out_s, out_l);
        assert_eq!(out_b, out_l);
        let [l, s, b] = ts.map(median);
        println!("N={n:>4}: live={l:>6.2} us  safe_rust={s:>6.2} us  blood={b:>6.2} us  | B/live={:.2}x  B/safe={:.2}x", l / b, s / b);
    }

    println!("\n=== HOT2 (ns/call, median of {ROUNDS} rounds) ===");
    for &n in &[64usize, 256, 600, 1024] {
        let (ranges, bases, spans, _ends) = make_live_ranges(n, 0x7777 + n as u64);
        let iters = 4_000usize;
        let mut ts: [Vec<f64>; 3] = Default::default();
        for r in 0..ROUNDS {
            for step in 0..3 {
                let arm = (r + step) % 3;
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {
                    match arm {
                        0 => {
                            let h = live_hot2(black_box(&ranges));
                            acc = acc.wrapping_add(h[0].map_or(0, |x| x.base));
                        }
                        1 => {
                            let h = safe_rust_hot2(black_box(&bases), black_box(&spans));
                            acc = acc.wrapping_add(h.0.map_or(0, |x| x.0));
                        }
                        _ => {
                            let h = vk_sanitize::hot2(black_box(&bases), black_box(&spans));
                            acc = acc.wrapping_add(h.0.map_or(0, |x| x.0));
                        }
                    }
                }
                black_box(acc);
                ts[arm].push(t0.elapsed().as_nanos() as f64 / iters as f64);
            }
        }
        let [l, s, b] = ts.map(median);
        println!("N={n:>4}: live={l:>6.1} ns  safe_rust={s:>6.1} ns  blood={b:>6.1} ns  | B/live={:.2}x  B/safe={:.2}x", l / b, s / b);
    }

    println!("\n=== ENCODE_WORDS (us/call, median of {ROUNDS} rounds, TABLE_WORDS={TABLE_WORDS}) ===");
    for &n in &[16usize, 256, 600, 1024] {
        let (ranges, bases, spans, _ends) = make_live_ranges(n, 0x9999 + n as u64);
        let mut out_l = vec![0u32; TABLE_WORDS];
        let mut out_s = vec![0u32; TABLE_WORDS];
        let mut out_b = vec![0u32; TABLE_WORDS];
        let iters = 200usize;
        let mut ts: [Vec<f64>; 3] = Default::default();
        for r in 0..ROUNDS {
            for step in 0..3 {
                let arm = (r + step) % 3;
                let t0 = Instant::now();
                for _ in 0..iters {
                    match arm {
                        0 => live_encode_words(black_box(&ranges), black_box(&bases), black_box(&mut out_l)),
                        1 => safe_rust_encode_words(black_box(&bases), black_box(&spans), black_box(&mut out_s)),
                        _ => { vk_sanitize::encode_words(black_box(&bases), black_box(&spans), black_box(&mut out_b)); }
                    }
                }
                ts[arm].push(t0.elapsed().as_nanos() as f64 / (iters as f64 * 1e3));
            }
        }
        assert_eq!(out_s, out_l);
        assert_eq!(out_b, out_l);
        let [l, s, b] = ts.map(median);
        println!("N={n:>4}: live={l:>6.2} us  safe_rust={s:>6.2} us  blood={b:>6.2} us  | B/live={:.2}x  B/safe={:.2}x", l / b, s / b);
    }
    let _ = MAX_ENTRIES;
}
