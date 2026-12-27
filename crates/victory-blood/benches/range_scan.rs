//! Benchmark: Blood batch range lookup (`bsearch_batch`, `eytz_batch`) vs
//! Rust `partition_point`, `binary_search_by`, and `BTreeMap` across
//! table sizes [32, 128, 512, 2048, 8192] and batch sizes [4, 8, 16, 32].
//!
//! `scripts/shell cargo bench -p victory-blood --bench range_scan`

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use victory_blood::range_scan::{EytzRanges, FlatRanges, RANGE_MISS};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[inline(never)]
fn rust_partition_point(aos: &[(u64, u64, u64)], addrs: &[u64], out: &mut [u64]) {
    for (q, &a) in addrs.iter().enumerate() {
        let i = aos.partition_point(|&(b, _, _)| b <= a);
        out[q] = if let Some(idx) = i.checked_sub(1) {
            let (b, e, d) = aos[idx];
            if a < e { d + (a - b) } else { RANGE_MISS }
        } else {
            RANGE_MISS
        };
    }
}

#[inline(never)]
fn rust_binary_search_by(aos: &[(u64, u64, u64)], addrs: &[u64], out: &mut [u64]) {
    for (q, &a) in addrs.iter().enumerate() {
        out[q] = match aos.binary_search_by(|&(b, e, _)| {
            if a < b {
                std::cmp::Ordering::Greater
            } else if a >= e {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) {
            Ok(idx) => {
                let (b, _, d) = aos[idx];
                d + (a - b)
            }
            Err(_) => RANGE_MISS,
        };
    }
}

#[inline(never)]
fn rust_btreemap(map: &BTreeMap<u64, (u64, u64)>, addrs: &[u64], out: &mut [u64]) {
    for (q, &a) in addrs.iter().enumerate() {
        out[q] = match map.range(..=a).next_back() {
            Some((&b, &(e, d))) if a < e => d + (a - b),
            _ => RANGE_MISS,
        };
    }
}

#[inline(never)]
fn rust_eytz_batch(e: &EytzRanges, addrs: &[u64], out: &mut [u64]) {
    let n = e.n;
    for (q, &a) in addrs.iter().enumerate() {
        let mut k = 1usize;
        while k <= n {
            k = (k << 1) | usize::from(e.e_bases[k] <= a);
        }
        let j = k >> (k.trailing_zeros() + 1);
        out[q] = if a < e.e_ends[j] { e.e_devs[j] + (a - e.e_bases[j]) } else { RANGE_MISS };
    }
}

#[inline(never)]
fn rust_bsearch_4way(f: &FlatRanges, addrs: &[u64], out: &mut [u64]) {
    let n = f.bases.len();
    if n <= 1 {
        return;
    }
    let hi_bit = 63 - (n - 1).leading_zeros();
    let step = 1usize << hi_bit;
    let tail = n - step;
    let b_tail = f.bases[tail];
    let mut q = 0usize;
    while q + 4 <= addrs.len() {
        let (a0, a1, a2, a3) = (addrs[q], addrs[q + 1], addrs[q + 2], addrs[q + 3]);
        let mut lo0 = if b_tail <= a0 { tail } else { 0 };
        let mut lo1 = if b_tail <= a1 { tail } else { 0 };
        let mut lo2 = if b_tail <= a2 { tail } else { 0 };
        let mut lo3 = if b_tail <= a3 { tail } else { 0 };
        let mut b = hi_bit;
        while b > 0 {
            b -= 1;
            let s = 1usize << b;
            lo0 += usize::from(f.bases[lo0 + s] <= a0) << b;
            lo1 += usize::from(f.bases[lo1 + s] <= a1) << b;
            lo2 += usize::from(f.bases[lo2 + s] <= a2) << b;
            lo3 += usize::from(f.bases[lo3 + s] <= a3) << b;
        }
        let (b0, e0) = (f.bases[lo0], f.ends[lo0]);
        let (b1, e1) = (f.bases[lo1], f.ends[lo1]);
        let (b2, e2) = (f.bases[lo2], f.ends[lo2]);
        let (b3, e3) = (f.bases[lo3], f.ends[lo3]);
        out[q] = if a0 >= b0 && a0 < e0 { f.devs[lo0] + (a0 - b0) } else { RANGE_MISS };
        out[q + 1] = if a1 >= b1 && a1 < e1 { f.devs[lo1] + (a1 - b1) } else { RANGE_MISS };
        out[q + 2] = if a2 >= b2 && a2 < e2 { f.devs[lo2] + (a2 - b2) } else { RANGE_MISS };
        out[q + 3] = if a3 >= b3 && a3 < e3 { f.devs[lo3] + (a3 - b3) } else { RANGE_MISS };
        q += 4;
    }
}

fn bench_fn<F: FnMut(&[u64], &mut [u64])>(
    queries: &[u64],
    batch: usize,
    rounds: usize,
    out: &mut [u64],
    mut f: F,
) -> (f64, u64) {
    // Warmup
    for chunk in queries.chunks_exact(batch) {
        f(chunk, out);
    }
    let mut best = f64::INFINITY;
    let mut checksum = 0u64;
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut sum = 0u64;
        for chunk in queries.chunks_exact(batch) {
            f(chunk, out);
            sum = sum.wrapping_add(black_box(out[0]));
        }
        let ns = t0.elapsed().as_nanos() as f64 / queries.len() as f64;
        if ns < best {
            best = ns;
        }
        checksum = sum;
    }
    (best, checksum)
}

fn main() {
    let sizes = [32usize, 128, 512, 2048, 8192];
    let batches = [4usize, 8, 16, 32];
    const TOTAL_QUERIES: usize = 65_536;
    const ROUNDS: usize = 12;

    println!("=== Blood vs Rust batch range-lookup (ns/lookup, best of {ROUNDS} x {TOTAL_QUERIES} random queries) ===");
    println!("Note: AoS = Vec<(u64,u64,u64)> (24 B/entry); SoA/Eytz = 3x Vec<u64> (24 B/entry, 8 bases/cacheline); BTreeMap ~48-64 B/entry\n");
    println!(
        "{:>6} {:>5} | {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} | {:>10}",
        "ranges", "batch", "BTreeMap", "Rust bs", "Rust bs4", "Rust pp", "Rust eytz", "Blood bs", "Blood eyz", "speedup"
    );
    println!("{}", "-".repeat(109));

    for &n in &sizes {
        let mut aos = Vec::with_capacity(n);
        let mut map = BTreeMap::new();
        for i in 0..n {
            let b = 0x10_0000_0000u64 + (i as u64) * 0x2_0000;
            let e = b + 0x1_0000;
            let d = 0xd0_0000_0000u64 + (i as u64) * 0x1_0000;
            aos.push((b, e, d));
            map.insert(b, (e, d));
        }
        let flat = FlatRanges::from_tuples(aos.clone());
        let eytz = EytzRanges::from_tuples(aos.clone());

        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ n as u64);
        let mut queries = Vec::with_capacity(TOTAL_QUERIES);
        for _ in 0..TOTAL_QUERIES {
            let idx = (rng.next() as usize) % n;
            let miss = (rng.next() & 7) == 0; // ~12.5% miss rate (gap between ranges)
            let off = if miss { 0x1_4000 } else { rng.next() & 0xfff8 };
            queries.push(aos[idx].0 + off);
        }

        let mut out = vec![0u64; 64];
        for &batch in &batches {
            let (bt_ns, c_bt) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| rust_btreemap(&map, q, o));
            let (bs_ns, c_bs) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| rust_binary_search_by(&aos, q, o));
            let (b4_ns, c_b4) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| rust_bsearch_4way(&flat, q, o));
            let (pp_ns, c_pp) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| rust_partition_point(&aos, q, o));
            let (re_ns, c_re) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| rust_eytz_batch(&eytz, q, o));
            let (bb_ns, c_bb) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| {
                black_box(flat.lookup_batch(q, o));
            });
            let (be_ns, c_be) = bench_fn(&queries, batch, ROUNDS, &mut out, |q, o| {
                black_box(eytz.lookup_batch(q, o));
            });
            assert_eq!(c_bt, c_bs);
            assert_eq!(c_bs, c_b4);
            assert_eq!(c_bs, c_pp);
            assert_eq!(c_pp, c_re);
            assert_eq!(c_re, c_bb);
            assert_eq!(c_bb, c_be);
            let best_blood = bb_ns.min(be_ns);
            println!(
                "{:>6} {:>5} | {:>8.2}n {:>8.2}n {:>8.2}n {:>8.2}n {:>8.2}n | {:>8.2}n {:>8.2}n | {:>4.2}x/pp {:>4.2}x/bt",
                n, batch, bt_ns, bs_ns, b4_ns, pp_ns, re_ns, bb_ns, be_ns, pp_ns / best_blood, bt_ns / best_blood
            );
        }
    }
}
