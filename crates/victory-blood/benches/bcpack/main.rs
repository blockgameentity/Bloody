//! BCPack streams to BC blocks: the live decoder (`victory_formats::bcpack::decode`), the Blood kernel's design in safe
//! Rust (`matched.rs`), and Blood. ns a block, for whole decodes and for the lanes alone; the best and the median of
//! rounds that take turns, first place rotating.
//!
//! `taskset -c 4 cargo bench -p victory-blood --bench bcpack`; `ROUNDS=n`, default 41.
#![feature(portable_simd)]

mod matched;
mod synth;

use std::hint::black_box;
use std::time::Instant;
use victory_blood::bcpack::{LaneTables, decode, supported};
use victory_formats::bcpack::{self, Layout, Tables, decode_with, schedule};

const BLOCKS: usize = 4096;

fn main() {
    assert!(supported());
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(41);
    let t = Tables::builtin().unwrap();
    let lt = LaneTables::new(&t);
    println!("ns a block, best / median of {rounds} rounds; {BLOCKS} blocks a stream");
    let mut logs = [[0f64; 2]; 2];
    let mut cases = 0.0;
    for bc in [1u8, 3, 4, 5, 6, 7] {
        for (name, shapes) in [("flat", 0..=4), ("mixed", 0..=15), ("skewed", 11..=15)] {
            let src = synth::stream(&t, bc, BLOCKS, shapes, 3000, 0x1234_5678_9abc + u64::from(bc));
            let l = Layout::of(bc, 16).unwrap();
            let len = BLOCKS * l.block;
            let mut dst = [vec![0u8; len], vec![0; len], vec![0; len]];
            let mut rec = vec![0u8; BLOCKS * 16 * l.per];
            let mut times = [const { Vec::new() }; 6];
            for round in 0..rounds {
                for k in 0..3 {
                    let who = (k + round) % 3;
                    let out = black_box(&mut dst[who][..]);
                    let src = black_box(&src[..]);
                    let at = Instant::now();
                    match who {
                        0 => bcpack::decode(bc, src, out, &t),
                        1 => decode_with(bc, src, out, &t, |w, per, s, o| matched::rows(&lt, w, per, s, o)),
                        _ => decode(bc, src, out, &t, &lt),
                    }
                    .unwrap();
                    times[who].push(at.elapsed().as_nanos() as f64 / BLOCKS as f64);
                    let rec = black_box(&mut rec[..]);
                    let at = Instant::now();
                    match who {
                        0 => {
                            let mut next = src.iter().copied();
                            let n = BLOCKS * l.per * l.widths.len();
                            schedule(&t, l.widths, l.per, BLOCKS, |_| next.next(), &mut rec[..n]).unwrap();
                        }
                        1 => assert!(matched::rows(&lt, l.widths, l.per, src, rec)),
                        _ => assert!(lt.rows(l.widths, l.per, src, rec)),
                    }
                    times[3 + who].push(at.elapsed().as_nanos() as f64 / BLOCKS as f64);
                }
            }
            assert!(dst[0] == dst[1] && dst[0] == dst[2], "BC{bc} {name}: other bytes");
            let s: Vec<[f64; 2]> = times
                .iter_mut()
                .map(|v| {
                    v.sort_by(f64::total_cmp);
                    [v[0], v[v.len() / 2]]
                })
                .collect();
            for (part, s) in ["whole", "lanes"].iter().zip(s.chunks(3)) {
                println!(
                    "BC{bc} {name:<6} {part}  live {:6.1} / {:6.1}  rust {:6.1} / {:6.1}  blood {:6.1} / {:6.1}  | median: live/blood {:.2}x  rust/blood {:.2}x",
                    s[0][0], s[0][1], s[1][0], s[1][1], s[2][0], s[2][1], s[0][1] / s[2][1], s[1][1] / s[2][1],
                );
            }
            cases += 1.0;
            for (log, s) in logs.iter_mut().zip(s.chunks(3)) {
                log[0] += (s[0][1] / s[2][1]).ln();
                log[1] += (s[1][1] / s[2][1]).ln();
            }
        }
    }
    for (part, log) in ["whole", "lanes"].iter().zip(logs) {
        println!("geomean {part}: live/blood {:.2}x  rust/blood {:.2}x", (log[0] / cases).exp(), (log[1] / cases).exp());
    }
}
