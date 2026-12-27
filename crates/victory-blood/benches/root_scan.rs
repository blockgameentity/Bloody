//! Root address -> device address over a thread's 16 import ranges: the live loop of
//! `resource/import_cache.rs::lookup_root_last_in` (copied below), the same SoA table scanned by safe Rust with
//! `portable_simd` under `target_feature(avx2)`, and the Blood kernel. ns an address.
//!
//! `cargo bench -p victory-blood --bench root_scan`; once more with `RUSTFLAGS=-Ctarget-cpu=native`, where Rust may
//! inline its kernel (a caller built for plain x86-64 cannot).
#![feature(portable_simd)]

use std::arch::x86_64::{_mm256_castsi256_pd, _mm256_movemask_pd};
use std::hint::black_box;
use std::simd::prelude::*;
use std::time::Instant;
use victory_blood::root_scan::{RANGES, Table};

const TILE_TAG: u64 = 1 << 63;

#[derive(Clone, Copy)]
struct Last {
    mirrors_gen: u64,
    imports_gen: u64,
    tiles_tag: u64,
    start: u64,
    end: u64,
    device: u64,
}

#[derive(Clone, Copy)]
struct Now {
    tiles_on: bool,
    tiles_ro: bool,
    tiles_even: bool,
    tiles_gen: u64,
    mirrors_gen: u64,
    imports_gen: u64,
}

#[inline]
fn matches(l: Last, address: u64, n: Now) -> Option<(bool, u64)> {
    if !(l.start <= address && address < l.end) {
        return None;
    }
    if (l.tiles_tag & TILE_TAG) != 0 {
        (n.tiles_on && !n.tiles_ro && n.tiles_even && l.tiles_tag == (n.tiles_gen | TILE_TAG))
            .then(|| (true, l.device + (address - l.start)))
    } else {
        let host_ok = n.tiles_ro || !n.tiles_on || (n.tiles_even && l.tiles_tag == n.tiles_gen);
        (l.mirrors_gen == n.mirrors_gen && l.imports_gen == n.imports_gen && host_ok)
            .then(|| (false, l.device + (address - l.start)))
    }
}

/// The live loop: the last slot, then all in order, a hit moves one step to the front.
#[inline]
fn live(ranges: &mut [Last; RANGES], last: usize, address: u64, n: Now) -> Option<(usize, bool, u64)> {
    if last < RANGES
        && let Some((t, d)) = matches(ranges[last], address, n)
    {
        return Some((last, t, d));
    }
    for i in 0..RANGES {
        if i == last {
            continue;
        }
        if let Some((t, d)) = matches(ranges[i], address, n) {
            let at = if i > 0 {
                ranges.swap(i, i - 1);
                i - 1
            } else {
                0
            };
            return Some((at, t, d));
        }
    }
    None
}

/// The four lanes of a range check: the signs of the differences, as the Blood kernel has it. `S` = 0: `portable_simd`
/// alone, whose `to_bitmask` costs two shuffles; 1: the compares, 2: the signs, both with `_mm256_movemask_pd`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn hold4<const S: u8>(t: &[u64; 48], at: usize, a: Simd<i64, 4>) -> u32 {
    let lo = Simd::<u64, 4>::from_slice(&t[at..at + 4]).cast::<i64>();
    let hi = Simd::<u64, 4>::from_slice(&t[16 + at..20 + at]).cast::<i64>();
    let bits = |v: Simd<i64, 4>| _mm256_movemask_pd(_mm256_castsi256_pd(v.into())) as u32;
    match S {
        0 => (!(a - lo) & (a - hi)).simd_lt(Simd::splat(0)).to_bitmask() as u32,
        1 => bits((hi.simd_gt(a) & !lo.simd_gt(a)).to_simd()),
        _ => bits(!(a - lo) & (a - hi)),
    }
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn hold16<const S: u8>(t: &[u64; 48], addr: u64) -> u32 {
    let a = Simd::splat(addr as i64);
    hold4::<S>(t, 0, a) | hold4::<S>(t, 4, a) << 4 | hold4::<S>(t, 8, a) << 8 | hold4::<S>(t, 12, a) << 12
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_scan<const S: u8>(t: &[u64; 48], addr: u64) -> u32 {
    hold16::<S>(t, addr)
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_resolve<const S: u8>(t: &[u64; 48], valid: u32, addrs: &[u64], dev: &mut [u64], idx: &mut [u32]) -> usize {
    let n = addrs.len();
    let (dev, idx) = (&mut dev[..n], &mut idx[..n]);
    for i in 0..n {
        let m = hold16::<S>(t, addrs[i]) & valid;
        if m == 0 {
            return i;
        }
        let k = (m.trailing_zeros() & 15) as usize;
        dev[i] = addrs[i].wrapping_add(t[32 + k]);
        idx[i] = k as u32;
    }
    n
}

/// Fastest and median ns an address of `TURNS` turns over the whole address list.
const TURNS: usize = 151;

fn stat(mut t: Vec<f64>) -> (f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[0], t[t.len() / 2])
}

fn main() {
    let now = Now { tiles_on: true, tiles_ro: false, tiles_even: true, tiles_gen: 4, mirrors_gen: 3, imports_gen: 7 };
    // SAFETY of the calls below: AVX2, BMI1 and BMI2 are asked for here (the Blood library needs them too).
    assert!(victory_blood::root_scan::supported());
    println!("target-cpu has avx2 at compile time: {}", cfg!(target_feature = "avx2"));
    println!("ns/address, fastest (median) of {TURNS} turns, the five taking turns");
    println!(
        "{:<22} {:>14} {:>13} {:>13} {:>13} {:>13} {:>9} {:>9} {:>9}",
        "case", "live Rust", "Rust portable", "Rust compare", "Rust sign", "Blood sign", "vs live", "vs same", "vs best"
    );
    for used in [1usize, 4, 14, 16] {
        let mut table = Table::EMPTY;
        let mut start = [Last { mirrors_gen: 0, imports_gen: 0, tiles_tag: 0, start: 0, end: 0, device: 0 }; RANGES];
        for (i, l) in start.iter_mut().enumerate().take(used) {
            let lo = 0x2_0000_0000 + i as u64 * 0x1000_0000;
            let tag = if i % 4 == 3 { 4 | TILE_TAG } else { 4 };
            *l = Last { mirrors_gen: 3, imports_gen: 7, tiles_tag: tag, start: lo, end: lo + 0x800_0000, device: 0x5000_0000_0000 + lo };
            table.set(i, l.start, l.end, l.device);
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Long enough that the branch predictor does not learn the order.
        let addrs: Vec<u64> =
            (0..1 << 14).map(|_| 0x2_0000_0000 + (rng() % used as u64) * 0x1000_0000 + (rng() & 0x7ff_ff00)).collect();
        for batch in [0usize, 4, 8, 16, 32] {
            let mut t: [Vec<f64>; 5] = Default::default();
            let mut sums = [0u64; 5];
            let mut ranges = start;
            for _ in 0..TURNS {
                for (which, times) in t.iter_mut().enumerate() {
                    let (mut dev, mut idx) = ([0u64; 32], [0u32; 32]);
                    let mut sum = 0u64;
                    let w = table.words();
                    let begun = Instant::now();
                    for c in addrs.chunks_exact(batch.max(1)) {
                        match (which, batch) {
                            // One at a time: each answer is used before the next is asked.
                            (0, 0) => sum = sum.wrapping_add(live(black_box(&mut ranges), 0, c[0], now).map_or(0, |h| h.2)),
                            (1..=3, 0) => {
                                // SAFETY: the features were asked for above.
                                let m = unsafe {
                                    match which {
                                        1 => rust_scan::<0>(black_box(w), c[0]),
                                        2 => rust_scan::<1>(black_box(w), c[0]),
                                        _ => rust_scan::<2>(black_box(w), c[0]),
                                    }
                                };
                                sum = sum.wrapping_add(if m == 0 { 0 } else { c[0].wrapping_add(w[32 + (m.trailing_zeros() & 15) as usize]) });
                            }
                            (_, 0) => {
                                let m = black_box(&table).holding(c[0]);
                                sum = sum.wrapping_add(if m == 0 { 0 } else { c[0].wrapping_add(w[32 + (m.trailing_zeros() & 15) as usize]) });
                            }
                            (0, _) => {
                                let mut last = 0;
                                let r = black_box(&mut ranges);
                                for (i, &a) in c.iter().enumerate() {
                                    let Some((at, tile, d)) = live(r, last, a, now) else { break };
                                    last = at;
                                    dev[i] = d;
                                    idx[i] = u32::from(tile);
                                }
                            }
                            (1..=3, _) => {
                                // SAFETY: the features were asked for above.
                                black_box(unsafe {
                                    match which {
                                        1 => rust_resolve::<0>(black_box(w), 0xffff, c, &mut dev, &mut idx),
                                        2 => rust_resolve::<1>(black_box(w), 0xffff, c, &mut dev, &mut idx),
                                        _ => rust_resolve::<2>(black_box(w), 0xffff, c, &mut dev, &mut idx),
                                    }
                                });
                            }
                            _ => {
                                black_box(black_box(&table).resolve(0xffff, c, &mut dev, &mut idx));
                            }
                        }
                        if batch > 0 {
                            black_box((&dev, &idx));
                            sum = sum.wrapping_add(dev[batch - 1]);
                        }
                    }
                    times.push(begun.elapsed().as_nanos() as f64 / addrs.len() as f64);
                    sums[which] = black_box(sum);
                }
            }
            assert!(sums.iter().all(|s| *s == sums[0]), "answers differ: {sums:x?}");
            let s = t.map(stat);
            let rust = s[1].1.min(s[2].1).min(s[3].1);
            let name = if batch == 0 { format!("{used} ranges, single") } else { format!("{used} ranges, batch {batch}") };
            let cell = |s: (f64, f64)| format!("{:.2} ({:.2})", s.0, s.1);
            println!(
                "{name:<22} {:>14} {:>13} {:>13} {:>13} {:>13} {:>8.2}x {:>8.2}x {:>8.2}x",
                cell(s[0]), cell(s[1]), cell(s[2]), cell(s[3]), cell(s[4]), s[0].1 / s[4].1, s[3].1 / s[4].1, rust / s[4].1
            );
        }
    }
}
