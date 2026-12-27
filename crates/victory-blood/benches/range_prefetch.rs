//! Benchmark: single-query and batch Eytzinger lookup latency across small (L1),
//! medium (L2), and large (L3/DRAM) tables to tune adaptive `prefetch_read_u64`.
//!
//! `scripts/shell cargo bench -j 4 -p victory-blood --bench range_prefetch`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::range_scan::{EytzRanges, rust_eytz_lookup};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn bench_queries<F: FnMut(u64) -> u64>(queries: &[u64], rounds: usize, mut f: F) -> (f64, u64) {
    let mut sum = 0u64;
    for &q in queries {
        sum = sum.wrapping_add(f(q));
    }
    black_box(sum);
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut s = 0u64;
        for &q in queries {
            s = s.wrapping_add(f(q));
        }
        let ns = t0.elapsed().as_nanos() as f64 / queries.len() as f64;
        if ns < best {
            best = ns;
        }
        sum = black_box(s);
    }
    (best, sum)
}

fn bench_dep<F: FnMut(u64) -> u64>(queries: &[u64], rounds: usize, mut f: F) -> (f64, u64) {
    let mut acc = 0u64;
    for &q in queries {
        acc = f(q ^ (acc & 1));
    }
    black_box(acc);
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut s = 0u64;
        for &q in queries {
            s = s.wrapping_add(f(q ^ (s & 1)));
        }
        let ns = t0.elapsed().as_nanos() as f64 / queries.len() as f64;
        if ns < best {
            best = ns;
        }
        acc = black_box(s);
    }
    (best, acc)
}

fn bench_batch(e: &EytzRanges, queries: &[u64], batch: usize, rounds: usize) -> (f64, u64) {
    let mut out = vec![0u64; batch];
    for chunk in queries.chunks_exact(batch) {
        e.lookup_batch(chunk, &mut out);
    }
    let mut best = f64::INFINITY;
    let mut sum = 0u64;
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut s = 0u64;
        for chunk in queries.chunks_exact(batch) {
            e.lookup_batch(chunk, &mut out);
            s = s.wrapping_add(black_box(out[0]));
        }
        let ns = t0.elapsed().as_nanos() as f64 / queries.len() as f64;
        if ns < best {
            best = ns;
        }
        sum = s;
    }
    (best, sum)
}

fn main() {
    let sizes = [32usize, 57, 128, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
    const QUERIES: usize = 65_536;
    const ROUNDS: usize = 12;

    println!("=== Adaptive prefetch Eytzinger lookup (ns/query, best of {ROUNDS} x {QUERIES}) ===");
    println!(
        "{:>7} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>9}",
        "N", "Rust one", "Blood one", "Rust dep", "Blood dep", "ovlp ind", "ovlp dep", "batch16"
    );
    println!("{}", "-".repeat(86));

    for &n in &sizes {
        let ranges: Vec<(u64, u64, u64)> = (0..n)
            .map(|i| {
                let b = 0x10_0000_0000u64 + (i as u64) * 0x2_0000;
                (b, b + 0x1_0000, 0xd0_0000_0000u64 + (i as u64) * 0x1_0000)
            })
            .collect();
        let eytz = EytzRanges::from_tuples(ranges.clone());
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ n as u64);
        let queries: Vec<u64> = (0..QUERIES)
            .map(|_| {
                let idx = (rng.next() as usize) % n;
                let miss = (rng.next() & 1) == 0;
                ranges[idx].0 + if miss { 0x1_4000 } else { rng.next() & 0xfff8 }
            })
            .collect();

        let (ro, c1) = bench_queries(&queries, ROUNDS, |q| rust_eytz_lookup(&eytz, q).unwrap_or(0));
        let (bo, c2) = bench_queries(&queries, ROUNDS, |q| eytz.lookup_one(q).unwrap_or(0));
        assert_eq!(c1, c2);
        let (rd, c3) = bench_dep(&queries, ROUNDS, |q| rust_eytz_lookup(&eytz, q).unwrap_or(0));
        let (bd, c4) = bench_dep(&queries, ROUNDS, |q| eytz.lookup_one(q).unwrap_or(0));
        assert_eq!(c3, c4);
        let (oi, _) = bench_queries(&queries, ROUNDS, |q| u64::from(eytz.overlaps_one(q, q + 12)));
        let (od, _) = bench_dep(&queries, ROUNDS, |q| u64::from(eytz.overlaps_one(q, q + 12)));
        let (bt, _) = bench_batch(&eytz, &queries, 16, ROUNDS);
        println!(
            "{:>7} | {:>8.2}n {:>8.2}n | {:>8.2}n {:>8.2}n | {:>8.2}n {:>8.2}n | {:>8.2}n",
            n, ro, bo, rd, bd, oi, od, bt
        );
    }
}
