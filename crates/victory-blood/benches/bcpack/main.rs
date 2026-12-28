//! BCPack streams to BC blocks: the live decoder (`victory_formats::bcpack::decode`), the Blood kernel's design in safe
//! Rust (`matched.rs`), and Blood. ns a block, for whole decodes and for the lanes alone; the best and the median of
//! rounds that take turns, first place rotating.
//!
//! `taskset -c 4 cargo bench -p victory-blood --bench bcpack`; `ROUNDS=n`, default 41.
#![feature(portable_simd)]

mod matched;
mod matched_bc67;
mod matched_blocks;
mod synth;

use std::hint::black_box;
use std::time::Instant;
use victory_blood::bcpack::{LaneTables, decode, supported};
use victory_blood::bcpack_blocks::{BlockScratch, BlockTables, decode_with_blocks, unpack_records};
use victory_formats::bcpack::{self, Layout, Tables, schedule, unpack_records_ref};

const BLOCKS: usize = 4096;

fn main() {
    assert!(supported());
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(41);
    let t = Tables::builtin().unwrap();
    let lt = LaneTables::new(&t);
    let bt = BlockTables::new(&t);
    let mut scratch = Box::new(BlockScratch::default());
    println!("ns a block, best / median of {rounds} rounds; {BLOCKS} blocks a stream");
    let mut logs = [[0f64; 2]; 3];
    let mut cases = 0.0;
    for bc in [1u8, 3, 4, 5, 6, 7] {
        for (name, shapes) in [("flat", 0..=4), ("mixed", 0..=15), ("skewed", 11..=15)] {
            let src = synth::stream(&t, bc, BLOCKS, shapes, 3000, 0x1234_5678_9abc + u64::from(bc));
            let l = Layout::of(bc, 16).unwrap();
            let len = BLOCKS * l.block;
            let stride = 16 * l.per;
            let mut dst = [vec![0u8; len], vec![0; len], vec![0; len], vec![0; len]];
            let mut rec = vec![0u8; BLOCKS * stride];
            assert!(lt.rows(l.widths, l.per, &src, &mut rec));
            let mut times = [const { Vec::new() }; 9];
            for round in 0..rounds {
                for k in 0..3 {
                    let who = (k + round) % 3;
                    let out = black_box(&mut dst[who][..]);
                    let src = black_box(&src[..]);
                    let at = Instant::now();
                    match who {
                        0 => bcpack::decode(bc, src, out, &t),
                        1 => decode(bc, src, out, &t, &lt),
                        _ => decode_with_blocks(bc, src, out, &lt, &bt),
                    }
                    .unwrap();
                    times[who].push(at.elapsed().as_nanos() as f64 / BLOCKS as f64);

                    let out = black_box(&mut dst[who][..]);
                    let rbuf = black_box(&rec[..]);
                    let at = Instant::now();
                    match who {
                        0 => unpack_records_ref(bc, rbuf, stride, out, &t).unwrap(),
                        1 => matched_blocks::unpack_records(bc, rbuf, stride, out, &bt, &mut scratch),
                        _ => unpack_records(bc, rbuf, stride, out, &bt).unwrap(),
                    }
                    times[3 + who].push(at.elapsed().as_nanos() as f64 / BLOCKS as f64);

                    let rbuf = black_box(&mut rec[..]);
                    let at = Instant::now();
                    match who {
                        0 => {
                            let mut next = src.iter().copied();
                            let n = BLOCKS * l.per * l.widths.len();
                            schedule(&t, l.widths, l.per, BLOCKS, |_| next.next(), &mut rbuf[..n]).unwrap();
                        }
                        1 => assert!(matched::rows(&lt, l.widths, l.per, src, rbuf)),
                        _ => assert!(lt.rows(l.widths, l.per, src, rbuf)),
                    }
                    times[6 + who].push(at.elapsed().as_nanos() as f64 / BLOCKS as f64);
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
            let bsz = l.block as f64;
            println!(
                "BC{bc} {name:<6} whole  live {:6.1}/{:6.1}  lanesB {:6.1}/{:6.1}  fullB {:6.1}/{:6.1}  | med: live/fullB {:.2}x  lanesB/fullB {:.2}x ({:.2} GiB/s)",
                s[0][0], s[0][1], s[1][0], s[1][1], s[2][0], s[2][1], s[0][1] / s[2][1], s[1][1] / s[2][1], bsz / s[2][1] * (1e9 / (1024.0 * 1024.0 * 1024.0)),
            );
            println!(
                "BC{bc} {name:<6} blocks live {:6.1}/{:6.1}  matchR {:6.1}/{:6.1}  blood {:6.1}/{:6.1}  | med: live/blood {:.2}x  matchR/blood {:.2}x ({:.2} GiB/s)",
                s[3][0], s[3][1], s[4][0], s[4][1], s[5][0], s[5][1], s[3][1] / s[5][1], s[4][1] / s[5][1], bsz / s[5][1] * (1e9 / (1024.0 * 1024.0 * 1024.0)),
            );
            println!(
                "BC{bc} {name:<6} lanes  live {:6.1}/{:6.1}  matchR {:6.1}/{:6.1}  blood {:6.1}/{:6.1}  | med: live/blood {:.2}x  matchR/blood {:.2}x",
                s[6][0], s[6][1], s[7][0], s[7][1], s[8][0], s[8][1], s[6][1] / s[8][1], s[7][1] / s[8][1],
            );
            cases += 1.0;
            for (log, s) in logs.iter_mut().zip(s.chunks(3)) {
                log[0] += (s[0][1] / s[2][1]).ln();
                log[1] += (s[1][1] / s[2][1]).ln();
            }
        }
    }
    for (part, log) in ["whole (live/fullB, lanesB/fullB)", "blocks (live/blood, matchR/blood)", "lanes (live/blood, matchR/blood)"].iter().zip(logs) {
        println!("geomean {part}: {:.2}x  {:.2}x", (log[0] / cases).exp(), (log[1] / cases).exp());
    }
}
