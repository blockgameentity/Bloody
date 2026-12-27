//! The XMA2 decoder's arithmetic: live Rust, the Blood algorithm in safe Rust with AVX2, and Blood. ns a call of each
//! loop, then ns a whole frame of `Decoder::decode`. The three take turns; all must give the same bits.
//!
//! `taskset -c 2 cargo bench -p victory-blood --bench xma_imdct`
#![feature(portable_simd)]

#[path = "xma_imdct/matched.rs"]
mod matched;

use std::hint::black_box;
use std::time::Instant;
use victory_formats::xma::{Decoder, Kernels, RUST};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct W(Vec<u8>, usize);
impl W {
    fn put(&mut self, n: usize, v: u32) {
        for i in (0..n).rev() {
            let m = 0x80 >> (self.1 % 8);
            let b = &mut self.0[self.1 / 8];
            *b = if v >> i & 1 != 0 { *b | m } else { *b & !m };
            self.1 += 1;
        }
    }
}

/// A frame whose header is written by hand and whose symbols are random bits, which is each code's own
/// distribution; frames that do not decode are thrown away.
fn frames(channels: usize, sub: usize, want: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (channels * 1000 + sub) as u64);
    let mut out = Vec::new();
    let mut tries = 0;
    while out.len() < want {
        tries += 1;
        assert!(tries < 5_000_000);
        let mut w = W((0..4000).map(|_| (rng.next() >> 32) as u8).collect(), 0);
        w.put(15, 31_900);
        w.put(1, 1);
        let mut at = 0;
        while at < 512 {
            if at != 384 {
                match sub {
                    512 => w.put(1, 0),
                    256 => w.put(2, 2),
                    _ => w.put(2, 3),
                }
            }
            at += sub;
        }
        if channels == 2 {
            w.put(1, 0);
        }
        w.put(9, 0);
        w.put(2, 0);
        if channels == 2 {
            w.put(3, 1);
        }
        w.put(channels, 3);
        w.put(1, 0);
        w.put(6, 0);
        if channels == 2 {
            w.put(5, 0);
        }
        let mut pcm = Vec::new();
        if Decoder::new(channels, 48_000).decode(&w.0, 32_000, &mut pcm).is_ok() {
            out.push(w.0);
        }
    }
    out
}

const TURNS: usize = 600;

/// Times `calls` calls of each side, the sides taking turns in a rotating order, and prints fastest (median).
fn race(name: &str, calls: usize, mut side: impl FnMut(usize)) {
    let mut t: [Vec<f64>; 3] = Default::default();
    for turn in 0..TURNS {
        for i in 0..3 {
            let which = (i + turn) % 3;
            let begun = Instant::now();
            side(which);
            t[which].push(begun.elapsed().as_nanos() as f64 / calls as f64);
        }
    }
    let s = t.map(|mut t| {
        t.sort_by(f64::total_cmp);
        (t[0], t[t.len() / 2])
    });
    let cell = |s: (f64, f64)| format!("{:.1} ({:.1})", s.0, s.1);
    println!(
        "{name:<16} {:>19} {:>19} {:>19} {:>8.2}x {:>8.2}x {:>8.2}x",
        cell(s[0]),
        cell(s[1]),
        cell(s[2]),
        s[0].1 / s[2].1,
        s[1].1 / s[2].1,
        s[1].0 / s[2].0
    );
}

fn main() {
    let blood = victory_blood::xma::kernels().expect("a processor with AVX2");
    let sides: [&'static Kernels; 3] = [&RUST, &matched::MATCHED, blood];
    println!("ns, fastest (median) of {TURNS} turns; target-cpu has avx2: {}", cfg!(target_feature = "avx2"));
    println!(
        "{:<16} {:>19} {:>19} {:>19} {:>9} {:>9} {:>9}",
        "", "live Rust", "matched Rust", "Blood", "vs live", "vs match", "(fastest)"
    );
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut noise = |n: usize, by: f32| -> Vec<f32> {
        (0..n).map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * by).collect()
    };
    for n in [128usize, 256, 512] {
        let inputs: Vec<Vec<f32>> = (0..32).map(|_| noise(n, 4000.0)).collect();
        let window = noise(n, 1.0);
        let mut outs = [(); 3].map(|()| vec![0f32; n]);
        race(&format!("imdct {n}"), 32, |s| {
            for i in &inputs {
                (black_box(sides[s]).imdct)(black_box(i), &mut outs[s], 1e-5);
                black_box(&outs[s]);
            }
        });
        assert!(outs[0] == outs[1] && outs[0] == outs[2]);
        let mut blocks = [(); 3].map(|()| inputs.clone());
        race(&format!("window {n}"), 32, |s| {
            for (b, i) in blocks[s].iter_mut().zip(&inputs) {
                b.copy_from_slice(i);
                (black_box(sides[s]).window)(b, black_box(&window));
                black_box(b);
            }
        });
        assert!(blocks[0] == blocks[1] && blocks[0] == blocks[2]);
    }
    let (l, r) = (noise(512, 2.2), noise(512, 2.2));
    for right in [None, Some(&r[..])] {
        let mut outs = [(); 3].map(|()| Vec::with_capacity(1024));
        race(if right.is_some() { "pcm stereo 512" } else { "pcm mono 512" }, 32, |s| {
            for _ in 0..32 {
                outs[s].clear();
                (black_box(sides[s]).pcm)(black_box(&l), black_box(right), &mut outs[s]);
                black_box(&outs[s]);
            }
        });
        assert!(outs[0] == outs[1] && outs[0] == outs[2]);
    }
    for channels in [1, 2] {
        for sub in [128, 256, 512] {
            let frames = frames(channels, sub, 32);
            let mut decoders = sides.map(|k| Decoder::with_kernels(channels, 48_000, k));
            let mut outs = [(); 3].map(|()| Vec::with_capacity(32 * 1024));
            race(&format!("frame {channels}ch/{sub}"), frames.len(), |s| {
                outs[s].clear();
                for f in &frames {
                    black_box(decoders[s].decode(black_box(f), 32_000, &mut outs[s])).unwrap();
                }
                black_box(&outs[s]);
            });
            assert!(outs[0] == outs[1] && outs[0] == outs[2]);
        }
    }
}
