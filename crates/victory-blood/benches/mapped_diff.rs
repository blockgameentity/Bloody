//! The changed span of a mapped texture: live Rust (`target/mapped.rs`), single-pass Rust, Blood AVX2.
//!
//! Single-pass Rust comes in two forms: `memcmp` a 4 KiB block (what the default target can do; libc picks
//! AVX2 itself), and the Blood kernel's own algorithm in safe AVX2 Rust (`rust avx2`), the matched one.
//!
//! `scripts/shell taskset -c 4 cargo bench -p victory-blood --bench mapped_diff`. ns a call, median (fastest).

#![feature(portable_simd)]

use std::arch::x86_64::*;
use std::hint::black_box;
use std::simd::prelude::*;
use std::time::Instant;
use victory_blood::mapped_diff;

type Span = Option<(usize, usize)>;

/// `victory-gpu::target::mapped::changed_span` before the port.
#[inline(never)]
fn live(now: &[u8], then: &[u8]) -> Span {
    const BLOCK: usize = 4096;
    let len = now.len().min(then.len());
    let (now, then) = (&now[..len], &then[..len]);
    if now == then {
        return None;
    }
    let first_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).position(|(a, b)| a != b)?;
    let last_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).rposition(|(a, b)| a != b)?;
    let within = |block: usize| (block * BLOCK, ((block + 1) * BLOCK).min(len));
    let (lo, hi) = within(first_block);
    let first = lo + now[lo..hi].iter().zip(&then[lo..hi]).position(|(a, b)| a != b)?;
    let (lo, hi) = within(last_block);
    let last = lo + now[lo..hi].iter().zip(&then[lo..hi]).rposition(|(a, b)| a != b)?;
    Some((first, last))
}

/// First and last differing byte of two short slices, 32 at a time.
#[inline]
fn narrow(a: &[u8], b: &[u8], back: bool) -> Option<usize> {
    let find = |(i, (x, y)): (usize, (&[u8], &[u8]))| {
        if x == y {
            return None;
        }
        let mut z = x.iter().zip(y);
        Some(i * 32 + if back { z.rposition(|(p, q)| p != q)? } else { z.position(|(p, q)| p != q)? })
    };
    let mut c = a.chunks(32).zip(b.chunks(32)).enumerate();
    if back { c.rev().find_map(find) } else { c.find_map(find) }
}

/// One pass with `memcmp` a block.
#[inline(never)]
fn rust_memcmp(now: &[u8], then: &[u8]) -> Span {
    const BLOCK: usize = 4096;
    let len = now.len().min(then.len());
    let (now, then) = (&now[..len], &then[..len]);
    let at = now.chunks(BLOCK).zip(then.chunks(BLOCK)).position(|(a, b)| a != b)? * BLOCK;
    let end = (at + BLOCK).min(len);
    let first = at + narrow(&now[at..end], &then[at..end], false)?;
    let (a, b) = (&now[first..], &then[first..]);
    let mut e = a.len();
    for (x, y) in a.rchunks(BLOCK).zip(b.rchunks(BLOCK)) {
        if x != y {
            return Some((first, first + e - x.len() + narrow(x, y, true)?));
        }
        e -= x.len();
    }
    Some((first, first))
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn mask32(a: &[u8], b: &[u8], at: usize) -> u32 {
    let (x, y) = (u8x32::from_slice(&a[at..at + 32]), u8x32::from_slice(&b[at..at + 32]));
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x.into(), y.into())) as u32)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn any128(a: &[u8; 128], b: &[u8; 128]) -> bool {
    let x = |i: usize| u8x32::from_slice(&a[i..i + 32]) ^ u8x32::from_slice(&b[i..i + 32]);
    let or: __m256i = ((x(0) | x(32)) | (x(64) | x(96))).into();
    _mm256_testz_si256(or, or) == 0
}

/// The Blood kernel's algorithm in safe Rust.
#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn rust_avx2(now: &[u8], then: &[u8]) -> Span {
    let n = now.len().min(then.len());
    let (a, b) = (&now[..n], &then[..n]);
    if n < 32 {
        let first = a.iter().zip(b).position(|(x, y)| x != y)?;
        return Some((first, a.iter().zip(b).rposition(|(x, y)| x != y).unwrap_or(first)));
    }
    let (ab, bb) = (a.as_chunks::<128>().0, b.as_chunks::<128>().0);
    let mut i = 0;
    for (x, y) in ab.iter().zip(bb) {
        if any128(x, y) {
            break;
        }
        i += 128;
    }
    let first = loop {
        if i + 32 > n {
            let m = if i < n { mask32(a, b, n - 32) } else { 0 };
            if m == 0 {
                return None;
            }
            break n - 32 + m.trailing_zeros() as usize;
        }
        let m = mask32(a, b, i);
        if m != 0 {
            break i + m.trailing_zeros() as usize;
        }
        i += 32;
    };
    let mut e = n;
    for (x, y) in a[first..].as_rchunks::<128>().1.iter().zip(b[first..].as_rchunks::<128>().1).rev() {
        if any128(x, y) {
            break;
        }
        e -= 128;
    }
    while e >= first + 32 {
        let m = mask32(a, b, e - 32);
        if m != 0 {
            return Some((first, e - 1 - m.leading_zeros() as usize));
        }
        e -= 32;
    }
    let at = first.min(n - 32);
    let m = mask32(a, b, at);
    Some((first, if m == 0 { first } else { (at + 31 - m.leading_zeros() as usize).max(first) }))
}

fn avx2(now: &[u8], then: &[u8]) -> Span {
    // SAFETY: `main` asked for the features.
    unsafe { rust_avx2(now, then) }
}

#[inline(never)]
fn blood(now: &[u8], then: &[u8]) -> Span {
    mapped_diff::changed_span(now, then)
}

const NAMES: [&str; 4] = ["live", "rust memcmp", "rust avx2", "blood"];
type DiffFn = fn(&[u8], &[u8]) -> Span;
const SIDES: [DiffFn; 4] = [live, rust_memcmp, avx2, blood];
const TURNS: usize = 41;

fn row(size: usize, name: &str, now: &[u8], then: &[u8]) {
    let answer = live(now, then);
    // About 60 us a sample, at least one call.
    let calls = (2_000_000 / (size + 64)).clamp(1, 4000);
    let mut t: [Vec<f64>; 4] = Default::default();
    for turn in 0..TURNS {
        for k in 0..4 {
            // Each side follows each other side in turn.
            let which = (turn + if turn % 2 == 0 { k } else { 4 - k }) % 4;
            let f = SIDES[which];
            assert_eq!(f(now, then), answer, "{}", NAMES[which]);
            let begun = Instant::now();
            for _ in 0..calls {
                black_box(f(black_box(now), black_box(then)));
            }
            t[which].push(begun.elapsed().as_nanos() as f64 / calls as f64);
        }
    }
    let s = t.map(|mut v| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0])
    });
    print!("{size:>8} {name:<11}");
    for x in s {
        print!(" {:>10.1} ({:>9.1})", x.0, x.1);
    }
    println!(" {:>6.2}x {:>6.2}x {:>6.2}x", s[0].0 / s[3].0, s[1].0 / s[3].0, s[2].0 / s[3].0);
}

fn main() {
    if !mapped_diff::supported() {
        println!("no AVX2 here");
        return;
    }
    let rounds = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    for round in 1..=rounds {
        println!("round {round}: ns a call, median (fastest); then blood's speedup over each");
        println!(
            "{:>8} {:<11} {:>22} {:>22} {:>22} {:>22} {:>7} {:>7} {:>7}",
            "bytes", "pattern", NAMES[0], NAMES[1], NAMES[2], NAMES[3], "live", "memcmp", "avx2"
        );
        for size in [64usize, 4096, 4099, 65536, 65537, 256 << 10, 1 << 20, 4 << 20] {
            let then: Vec<u8> = (0..size).map(|i| (i * 7 + i / 251) as u8).collect();
            let mid = size / 2;
            let patterns: [(&str, Vec<usize>); 5] = [
                ("equal", vec![]),
                ("glyph_mid", (mid..(mid + 64).min(size)).collect()),
                ("first_byte", vec![0]),
                ("last_byte", vec![size - 1]),
                ("two_ends", vec![size / 50 + 1, size - size / 50 - 2]),
            ];
            for (name, at) in patterns {
                let mut now = then.clone();
                for i in at {
                    now[i] ^= 0x5a;
                }
                row(size, name, &now, &then);
            }
        }
    }
}
