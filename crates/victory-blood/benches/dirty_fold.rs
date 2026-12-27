//! `victory_devmem::dirty::fold` and `exec/alias.rs::merge`: the live Rust (copied below), the same flat algorithm in
//! safe Rust, and Blood. ns a call, median of alternating rounds. `cargo bench -p victory-blood --bench dirty_fold`.
#![feature(portable_simd)]

use std::collections::BTreeSet;
use std::hint::black_box;
use std::simd::prelude::*;
use std::time::Instant;
use victory_blood::dirty_fold;

const G: u64 = 64 << 10;
const PAGE: u64 = 4096;
type Hit = (usize, u64, u64);

fn live_fold(va: u64, views: &[(u64, u64)], dirty: impl IntoIterator<Item = Hit>) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for (i, start, end) in dirty {
        let Some(&(base, len)) = views.get(i) else { continue };
        let (start, end) = (start.max(base), end.min(base + len));
        if start >= end {
            continue;
        }
        let (a, b) = (va + (start - base), va + (end - base));
        out.extend((a / G)..=((b - 1) / G));
    }
    out
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_fold(va: u64, first: u64, views: &[[u64; 2]], hits: &[[u64; 3]], words: &mut [u64], out: &mut [u64]) -> Option<usize> {
    let bias = va.wrapping_sub(first << 16);
    let (mut cur, mut acc) = (0usize, 0u64);
    for &[view, start, end] in hits {
        let Some(&[base, len]) = views.get(view as usize) else { continue };
        let (s, e) = (start.max(base), end.min(base.wrapping_add(len)));
        if s >= e {
            continue;
        }
        let a = bias.wrapping_add(s - base) >> 16;
        let b = bias.wrapping_add(e - base).wrapping_sub(1) >> 16;
        let (wa, wb) = ((a >> 6) as usize, (b >> 6) as usize);
        if wa > wb || wb >= words.len() {
            return None;
        }
        let (from, to) = (u64::MAX << (a & 63), u64::MAX >> (63 - (b & 63)));
        if wa != cur {
            if let Some(w) = words.get_mut(cur) {
                *w |= acc;
            }
            (cur, acc) = (wa, 0);
        }
        if wa == wb {
            acc |= from & to;
        } else {
            words[wa] |= acc | from;
            words[wa + 1..wb].fill(u64::MAX);
            (cur, acc) = (wb, to);
        }
    }
    if let Some(w) = words.get_mut(cur) {
        *w |= acc;
    }
    let mut n = 0;
    for (i, &w) in words.iter().enumerate() {
        let g = first + ((i as u64) << 6);
        let mut w = w;
        while w != 0 {
            *out.get_mut(n)? = g + u64::from(w.trailing_zeros());
            n += 1;
            w &= w - 1;
        }
    }
    Some(n)
}

fn live_merge(starts: impl IntoIterator<Item = u64>) -> Vec<(u64, u64)> {
    let mut all: Vec<u64> = starts.into_iter().collect();
    all.sort_unstable();
    all.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for a in all {
        match out.last_mut() {
            Some((s, l)) if *s + *l == a => *l += G,
            _ => out.push((a, G)),
        }
    }
    out
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_merge(starts: &[u64], out: &mut [[u64; 2]]) -> Option<usize> {
    let n = starts.len();
    if n == 0 {
        return Some(0);
    }
    if out.len() < n {
        return None;
    }
    let (mut first, mut last, mut k, mut i) = (starts[0], starts[0], 0, 1);
    while i < n {
        if i + 4 <= n {
            let d = Simd::<u64, 4>::from_slice(&starts[i..i + 4]) - Simd::from_slice(&starts[i - 1..i + 3]);
            if d == Simd::splat(G) {
                last += 4 * G;
                i += 4;
                continue;
            }
        }
        let a = starts[i];
        i += 1;
        if a - last > G {
            out[k] = [first, last - first + G];
            k += 1;
            first = a;
        }
        last = a;
    }
    out[k] = [first, last - first + G];
    Some(k + 1)
}

/// What a wired `fold` would do on either side: same signature and answer as the live one.
fn flat_fold(rust: bool, va: u64, views: &[(u64, u64)], dirty: impl IntoIterator<Item = Hit>) -> BTreeSet<u64> {
    let hits: Vec<[u64; 3]> = dirty.into_iter().map(|(i, s, e)| [i as u64, s, e]).collect();
    let v: Vec<[u64; 2]> = views.iter().map(|&(a, l)| [a, l]).collect();
    let first = va / G;
    let count = views.iter().map(|&(_, l)| (va + l).div_ceil(G) - first).max().unwrap_or(0) as usize;
    let mut words = vec![0u64; count.div_ceil(64)];
    let mut out = vec![0u64; count];
    let n = if rust {
        // SAFETY: the features were asked for in `main`.
        unsafe { rust_fold(va, first, &v, &hits, &mut words, &mut out) }
    } else {
        dirty_fold::fold(va, first, &v, &hits, &mut words, &mut out)
    }
    .unwrap();
    out.truncate(n);
    out.into_iter().collect()
}

fn flat_merge(rust: bool, starts: impl IntoIterator<Item = u64>) -> Vec<(u64, u64)> {
    let mut all: Vec<u64> = starts.into_iter().collect();
    all.sort_unstable();
    let mut out = vec![[0u64; 2]; all.len()];
    // SAFETY: the features were asked for in `main`.
    let n = if rust { unsafe { rust_merge(&all, &mut out) } } else { dirty_fold::merge(&all, &mut out) }.unwrap();
    out.truncate(n);
    out.into_iter().map(|[a, l]| (a, l)).collect()
}

const ROUNDS: usize = 101;

/// Fastest ns a call of each side, the sides taking turns (the first one rotates).
fn race<const N: usize>(reps: usize, mut run: impl FnMut(usize)) -> [f64; N] {
    let mut t: [Vec<f64>; N] = std::array::from_fn(|_| Vec::new());
    for r in 0..ROUNDS {
        for k in 0..N {
            let side = (k + r) % N;
            let begun = Instant::now();
            for _ in 0..reps {
                run(side);
            }
            t[side].push(begun.elapsed().as_nanos() as f64 / reps as f64);
        }
    }
    t.map(|mut v| {
        v.sort_by(f64::total_cmp);
        v[0]
    })
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2"));
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rng = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    println!("fold, ns a call (fastest of {ROUNDS}); whole = tuples in, BTreeSet out; kernel = flat in, flat out");
    println!(
        "{:<26} {:>6} {:>10} {:>10} {:>10} {:>8} {:>8} | {:>9} {:>9} {:>8}",
        "case", "gran.", "live", "Rust flat", "Blood", "vs live", "vs Rust", "Rust krnl", "Blood", "vs Rust"
    );
    // `sparse`: the pages lie anywhere in a run 16 times their size; `dense`: in one of twice their size.
    for (name, spread) in [("sparse", 16u64), ("dense", 2)] {
        for pages in [16u64, 256, 4096, 32768] {
            for nviews in [1u64, 2, 8] {
                let len = (pages * spread * PAGE / nviews).next_multiple_of(G).max(4 * G);
                let va = 0x1_2340_0000u64;
                let views: Vec<(u64, u64)> = (0..nviews).map(|i| (va + i * 0x10_0000_0000, len)).collect();
                let mut hits: Vec<Hit> = Vec::new();
                for (i, &(base, len)) in views.iter().enumerate() {
                    // As PAGEMAP_SCAN reports: ascending, neighbouring pages one region.
                    let set: BTreeSet<u64> = (0..pages / nviews).map(|_| rng() % (len / PAGE)).collect();
                    for p in set {
                        let (s, e) = (base + p * PAGE, base + (p + 1) * PAGE);
                        match hits.last_mut() {
                            Some((v, _, le)) if *v == i && *le == s => *le = e,
                            _ => hits.push((i, s, e)),
                        }
                    }
                }
                let want = live_fold(va, &views, hits.iter().copied());
                assert_eq!(want, flat_fold(true, va, &views, hits.iter().copied()));
                assert_eq!(want, flat_fold(false, va, &views, hits.iter().copied()));
                let reps = (40_000 / pages as usize).max(1);
                let whole = race::<3>(reps, |side| {
                    let (views, hits) = (black_box(&views), black_box(&hits).iter().copied());
                    black_box(match side {
                        0 => live_fold(va, views, hits),
                        1 => flat_fold(true, va, views, hits),
                        _ => flat_fold(false, va, views, hits),
                    });
                });
                let fv: Vec<[u64; 2]> = views.iter().map(|&(a, l)| [a, l]).collect();
                let fh: Vec<[u64; 3]> = hits.iter().map(|&(i, s, e)| [i as u64, s, e]).collect();
                let mut words = vec![0u64; ((len / G) as usize).div_ceil(64)];
                let mut out = vec![0u64; (len / G) as usize];
                let kernel = race::<2>(reps * 4, |side| {
                    words.fill(0);
                    let (v, h) = (black_box(&fv), black_box(&fh));
                    black_box(if side == 0 {
                        // SAFETY: the features were asked for above.
                        unsafe { rust_fold(va, va / G, v, h, &mut words, &mut out) }
                    } else {
                        dirty_fold::fold(va, va / G, v, h, &mut words, &mut out)
                    });
                    black_box(&out);
                });
                println!(
                    "{:<26} {:>6} {:>10.0} {:>10.0} {:>10.0} {:>7.2}x {:>7.2}x | {:>9.0} {:>9.0} {:>7.2}x",
                    format!("{name} {pages}p x{nviews}"),
                    want.len(),
                    whole[0],
                    whole[1],
                    whole[2],
                    whole[0] / whole[2],
                    whole[1] / whole[2],
                    kernel[0],
                    kernel[1],
                    kernel[0] / kernel[1]
                );
            }
        }
    }
    println!("\nmerge, ns a call; whole = unsorted starts in, ranges out; kernel = sorted in");
    for granules in [4u64, 64, 512, 4096] {
        for (name, nviews, scatter) in [("one view", 1u64, false), ("8 views in a row", 8, false), ("8 views scattered", 8, true)] {
            // Granule by granule, its views ascending, as `starts.iter().flatten()` gives them.
            let mut starts = Vec::new();
            for g in 0..granules {
                for v in 0..nviews {
                    let at = if scatter && v > 0 { rng() % 0x4_0000 } else { g };
                    starts.push((v << 36) + 0x1_0000_0000 + at * G);
                }
            }
            let want = live_merge(starts.iter().copied());
            assert_eq!(want, flat_merge(true, starts.iter().copied()));
            assert_eq!(want, flat_merge(false, starts.iter().copied()));
            let reps = (20_000 / starts.len()).max(1);
            let whole = race::<3>(reps, |side| {
                let s = black_box(&starts).iter().copied();
                black_box(match side {
                    0 => live_merge(s),
                    1 => flat_merge(true, s),
                    _ => flat_merge(false, s),
                });
            });
            let mut sorted = starts.clone();
            sorted.sort_unstable();
            let mut out = vec![[0u64; 2]; sorted.len()];
            let kernel = race::<2>(reps * 4, |side| {
                let s = black_box(&sorted);
                // SAFETY: the features were asked for above.
                black_box(if side == 0 { unsafe { rust_merge(s, &mut out) } } else { dirty_fold::merge(s, &mut out) });
                black_box(&out);
            });
            println!(
                "{:<26} {:>6} {:>10.0} {:>10.0} {:>10.0} {:>7.2}x {:>7.2}x | {:>9.0} {:>9.0} {:>7.2}x",
                format!("{granules}g {name}"),
                want.len(),
                whole[0],
                whole[1],
                whole[2],
                whole[0] / whole[2],
                whole[1] / whole[2],
                kernel[0],
                kernel[1],
                kernel[0] / kernel[1]
            );
        }
    }
}
