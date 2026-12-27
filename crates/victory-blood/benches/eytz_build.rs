//! Benchmark: `EytzRanges::from_sorted_spans` recursive Rust vs iterative Rust vs Blood
//! (`victory_blood_eytz_build`) across `N = 16, 57, 128, 512, 2048, 8192`.
//!
//! `scripts/shell cargo bench -j 4 -p victory-blood --bench eytz_build`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::range_scan::EytzRanges;

fn make_spans(n: usize) -> Vec<(u64, u64)> {
    (0..n)
        .map(|i| {
            let b = 0x10_0000_0000u64 + (i as u64) * 0x2_0000;
            (b, b + 0x1_0000)
        })
        .collect()
}

fn bench_ns<F: FnMut() -> EytzRanges>(iters: usize, rounds: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 8).max(4) {
        black_box(f());
    }
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        if ns < best {
            best = ns;
        }
    }
    best
}

fn main() {
    let cases = [
        (16usize, 4096usize),
        (57, 2048),
        (128, 2048),
        (512, 512),
        (2048, 256),
        (8192, 128),
    ];
    const ROUNDS: usize = 15;

    println!("=== EytzRanges::from_sorted_spans builder (ns/build, best of {ROUNDS} rounds) ===");
    println!(
        "{:>6} | {:>10} {:>10} {:>10} | {:>11} {:>11}",
        "N", "Rust rec", "Rust iter", "Blood iter", "vs rec", "vs iter"
    );
    println!("{}", "-".repeat(70));

    for (n, iters) in cases {
        let spans = make_spans(n);
        let r_rec = EytzRanges::from_sorted_spans_rust_rec(&spans);
        let r_iter = EytzRanges::from_sorted_spans_rust_iter(&spans);
        let r_blood = EytzRanges::from_sorted_spans_blood(&spans);
        assert_eq!(r_rec.e_bases, r_iter.e_bases, "rust_iter bases mismatch n={n}");
        assert_eq!(r_rec.e_ends, r_iter.e_ends, "rust_iter ends mismatch n={n}");
        assert_eq!(r_rec.e_bases, r_blood.e_bases, "blood bases mismatch n={n}");
        assert_eq!(r_rec.e_ends, r_blood.e_ends, "blood ends mismatch n={n}");

        let t_rec = bench_ns(iters, ROUNDS, || EytzRanges::from_sorted_spans_rust_rec(black_box(&spans)));
        let t_iter = bench_ns(iters, ROUNDS, || EytzRanges::from_sorted_spans_rust_iter(black_box(&spans)));
        let t_blood = bench_ns(iters, ROUNDS, || EytzRanges::from_sorted_spans_blood(black_box(&spans)));
        println!(
            "{:>6} | {:>9.1}n {:>9.1}n {:>9.1}n | {:>10.2}x {:>10.2}x",
            n, t_rec, t_iter, t_blood, t_rec / t_blood, t_iter / t_blood
        );
    }
}
