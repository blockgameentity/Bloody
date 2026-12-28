//! Head-to-head benchmark: Blood v0.0.25 `spirv_cost` (single-pass SPIR-V classifier +
//! exact analyser) and `packfile` (branchless pow2 `select_u64` binary search) vs live Rust
//! vs matched safe Rust.
//!
//! Run: `CARGO_BUILD_JOBS=2 scripts/shell cargo bench -j 2 -p victory-blood --bench spirv_cost`

mod analyse;
mod pack;
mod spirv;

use std::hint::black_box;
use std::time::Instant;

use analyse::{RustScratch, safe_rust_spirv_analyse};
use pack::{live_pack_get, make_packfile, safe_rust_pack_batch_u64, safe_rust_pack_bytes, safe_rust_pack_u64};
use spirv::{live_spirv_analyse, make_spirv_module, safe_rust_spirv_scan};
use victory_blood::spirv_cost::{self, AnalyseStatus, SpirvScratch};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}


fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time_us<T>(iters: usize, mut f: impl FnMut() -> T) -> f64 {
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(f());
    }
    t0.elapsed().as_nanos() as f64 / (iters as f64 * 1e3)
}

fn time_ns<T>(iters: usize, mut f: impl FnMut() -> T) -> f64 {
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(f());
    }
    t0.elapsed().as_nanos() as f64 / iters as f64
}

fn main() {
    const ROUNDS: usize = 15;
    println!("=== SPIR-V COST (us/module, median of {ROUNDS} alternating rounds) ===");
    println!(
        "{:>8} {:>7} | {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7} {:>7}",
        "words", "iters", "liveRust", "rsScan", "bScan", "rsAnlys", "bAnlys", "B/live", "B/rsAn", "B/rsSc"
    );
    let mut b_scratch = SpirvScratch::default();
    let mut r_scratch = RustScratch::default();
    for &target in &[10_000usize, 100_000, 500_000] {
        let words = make_spirv_module(target);
        let want = live_spirv_analyse(&words).unwrap();
        let rs_scan = safe_rust_spirv_scan(&words).unwrap();
        let b_scan = spirv_cost::scan(&words).unwrap();
        assert_eq!(rs_scan, b_scan, "scan parity mismatch at {target}");
        assert_eq!(rs_scan.insts, want.insts, "scan insts mismatch at {target}");
        assert_eq!(rs_scan.functions, want.functions as u64, "scan functions mismatch");
        assert_eq!(rs_scan.calls, want.calls as u64, "scan calls mismatch");

        let rs_an = safe_rust_spirv_analyse(&words, &mut r_scratch);
        let b_an = spirv_cost::analyse_with_scratch(&words, &mut b_scratch);
        assert_eq!(rs_an, AnalyseStatus::Ok(want), "rs analyse mismatch at {target}");
        assert_eq!(b_an, AnalyseStatus::Ok(want), "blood analyse mismatch at {target}");

        let iters = (500_000 / target).max(4);
        let mut t = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for r in 0..ROUNDS {
            for step in 0..5 {
                let arm = (r + step) % 5;
                let us = match arm {
                    0 => time_us(iters, || live_spirv_analyse(black_box(&words))),
                    1 => time_us(iters, || safe_rust_spirv_scan(black_box(&words))),
                    2 => time_us(iters, || spirv_cost::scan(black_box(&words))),
                    3 => time_us(iters, || safe_rust_spirv_analyse(black_box(&words), &mut r_scratch)),
                    _ => time_us(iters, || spirv_cost::analyse_with_scratch(black_box(&words), &mut b_scratch)),
                };
                t[arm].push(us);
            }
        }
        let [live, rs_s, b_s, rs_a, b_a] = t.map(median);
        println!(
            "{:>8} {:>7} | {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} | {:>6.2}x {:>6.2}x {:>6.2}x",
            words.len(),
            iters,
            live,
            rs_s,
            b_s,
            rs_a,
            b_a,
            live / b_a,
            rs_a / b_a,
            rs_s / b_s,
        );
    }

    println!();
    println!("=== PACKFILE SINGLE LOOKUP (ns/lookup, median of {ROUNDS} alternating rounds) ===");
    println!(
        "{:>7} {:>5} | {:>8} {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "entries", "case", "liveRust", "rsBytes", "rsU64", "bU64", "B/live", "B/rsU64"
    );
    for &count in &[4096usize, 16384, 26500] {
        let (buf, u64_view, hashes) = make_packfile(count);
        let mut rng = Rng(0xabcd_ef01_2345_6789 ^ count as u64);
        let q_hits: Vec<u64> = (0..1024).map(|_| hashes[(rng.next() as usize) % count]).collect();
        let q_miss: Vec<u64> = (0..1024).map(|_| rng.next() | 1).collect();
        for (name, qs) in [("HIT", &q_hits), ("MISS", &q_miss)] {
            for &k in qs.iter().take(64) {
                let want = live_pack_get(&buf, count, k);
                assert_eq!(safe_rust_pack_bytes(&buf, count, k), want);
                assert_eq!(safe_rust_pack_u64(&u64_view, buf.len(), count, k), want);
                assert_eq!(spirv_cost::packfile_lookup_u64(&u64_view, buf.len(), count, k), want);
            }
            let iters = 200usize;
            let mut t = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for r in 0..ROUNDS {
                for step in 0..4 {
                    let arm = (r + step) % 4;
                    let ns = match arm {
                        0 => time_ns(iters, || {
                            let mut s = 0usize;
                            for &k in qs {
                                s = s.wrapping_add(live_pack_get(&buf, count, black_box(k)).map_or(0, |x| x.0));
                            }
                            s
                        }) / qs.len() as f64,
                        1 => time_ns(iters, || {
                            let mut s = 0usize;
                            for &k in qs {
                                s = s.wrapping_add(safe_rust_pack_bytes(&buf, count, black_box(k)).map_or(0, |x| x.0));
                            }
                            s
                        }) / qs.len() as f64,
                        2 => time_ns(iters, || {
                            let mut s = 0usize;
                            for &k in qs {
                                s = s.wrapping_add(safe_rust_pack_u64(&u64_view, buf.len(), count, black_box(k)).map_or(0, |x| x.0));
                            }
                            s
                        }) / qs.len() as f64,
                        _ => time_ns(iters, || {
                            let mut s = 0usize;
                            for &k in qs {
                                s = s.wrapping_add(spirv_cost::packfile_lookup_u64(&u64_view, buf.len(), count, black_box(k)).map_or(0, |x| x.0));
                            }
                            s
                        }) / qs.len() as f64,
                    };
                    t[arm].push(ns);
                }
            }
            let [live, rs_b, rs_u, b_u] = t.map(median);
            println!(
                "{count:>7} {name:>5} | {live:>8.2} {rs_b:>9.2} {rs_u:>9.2} {b_u:>9.2} | {:>6.2}x {:>6.2}x",
                live / b_u,
                rs_u / b_u,
            );
        }
    }

    println!();
    println!("=== PACKFILE BATCH-16 LOOKUP (ns/lookup, median of {ROUNDS} alternating rounds) ===");
    println!(
        "{:>7} {:>5} | {:>8} {:>9} {:>9} | {:>7} {:>7}",
        "entries", "case", "liveRust", "rsBatU64", "bBatU64", "B/live", "B/rsBat"
    );
    for &count in &[4096usize, 16384, 26500] {
        let (buf, u64_view, hashes) = make_packfile(count);
        let mut rng = Rng(0x55aa_1122_3344_5566 ^ count as u64);
        let q_hits: Vec<u64> = (0..1024).map(|_| hashes[(rng.next() as usize) % count]).collect();
        let q_miss: Vec<u64> = (0..1024).map(|_| rng.next() | 1).collect();
        let mut r_off = vec![0u64; 16];
        let mut r_len = vec![0u64; 16];
        let mut b_off = vec![0u64; 16];
        let mut b_len = vec![0u64; 16];
        for (name, qs) in [("HIT", &q_hits), ("MISS", &q_miss)] {
            safe_rust_pack_batch_u64(&u64_view, buf.len(), count, &qs[..16], &mut r_off, &mut r_len);
            assert!(spirv_cost::packfile_lookup_batch_u64(&u64_view, buf.len(), count, &qs[..16], &mut b_off, &mut b_len));
            assert_eq!(r_off, b_off);
            assert_eq!(r_len, b_len);

            let iters = 200usize;
            let mut t = [Vec::new(), Vec::new(), Vec::new()];
            for r in 0..ROUNDS {
                for step in 0..3 {
                    let arm = (r + step) % 3;
                    let ns = match arm {
                        0 => time_ns(iters, || {
                            let mut s = 0usize;
                            for chunk in qs.as_chunks::<16>().0 {
                                for &k in chunk {
                                    s = s.wrapping_add(live_pack_get(&buf, count, black_box(k)).map_or(0, |x| x.0));
                                }
                            }
                            s
                        }) / qs.len() as f64,
                        1 => time_ns(iters, || {
                            let mut s = 0usize;
                            for chunk in qs.as_chunks::<16>().0 {
                                safe_rust_pack_batch_u64(&u64_view, buf.len(), count, black_box(chunk), &mut r_off, &mut r_len);
                                s = s.wrapping_add(r_off[0] as usize);
                            }
                            s
                        }) / qs.len() as f64,
                        _ => time_ns(iters, || {
                            let mut s = 0usize;
                            for chunk in qs.as_chunks::<16>().0 {
                                spirv_cost::packfile_lookup_batch_u64(&u64_view, buf.len(), count, black_box(chunk), &mut b_off, &mut b_len);
                                s = s.wrapping_add(b_off[0] as usize);
                            }
                            s
                        }) / qs.len() as f64,
                    };
                    t[arm].push(ns);
                }
            }
            let [live, rs_b, b_b] = t.map(median);
            println!(
                "{count:>7} {name:>5} | {live:>8.2} {rs_b:>9.2} {b_b:>9.2} | {:>6.2}x {:>6.2}x",
                live / b_b,
                rs_b / b_b,
            );
        }
    }
}
