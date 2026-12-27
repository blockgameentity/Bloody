//! The Blood lane decoder gives the bytes and the refusals of `victory_formats::bcpack::decode`.

#[path = "../benches/bcpack/synth.rs"]
mod synth;

use synth::{Rng, stream};
use victory_blood::bcpack::{LaneTables, decode, supported};
use victory_formats::bcpack::{self, BUCKETS, MODELS, TABLES_SIZE, Tables};

const FORMATS: [u8; 6] = [1, 3, 4, 5, 6, 7];

fn both(bc: u8, src: &[u8], len: usize, t: &Tables, lanes: &LaneTables, what: &str) -> bool {
    let (mut want, mut got) = (vec![0xa5u8; len], vec![0xa5u8; len]);
    let live = bcpack::decode(bc, src, &mut want, t);
    let blood = decode(bc, src, &mut got, t, lanes);
    assert_eq!(live, blood, "BC{bc} {what}");
    let at = want.iter().zip(&got).position(|(a, b)| a != b);
    assert_eq!(at, None, "BC{bc} {what}: other bytes, {live:?}, {} in, {len} out", src.len());
    live.is_ok()
}

fn block(bc: u8) -> usize {
    if matches!(bc, 1 | 4) { 8 } else { 16 }
}

#[test]
fn made_streams_decode_alike() {
    if !supported() {
        return;
    }
    let t = Tables::builtin().unwrap();
    let lanes = LaneTables::new(&t);
    for bc in FORMATS {
        for (shapes, run) in [(0..=3, 700), (4..=11, 90), (12..=15, 4000), (0..=15, 6)] {
            for blocks in [1, 2, 17, 1000, 4099] {
                let src = stream(&t, bc, blocks, shapes.clone(), run, 0x9e37 + blocks as u64);
                assert!(both(bc, &src, blocks * block(bc), &t, &lanes, "whole"), "BC{bc}");
            }
        }
    }
}

#[test]
fn cut_short_and_damaged_streams_are_refused_alike() {
    if !supported() {
        return;
    }
    let t = Tables::builtin().unwrap();
    let lanes = LaneTables::new(&t);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut refused = 0;
    for bc in FORMATS {
        let src = stream(&t, bc, 60, 0..=15, 40, 11);
        let len = 60 * block(bc);
        for cut in 0..=src.len() {
            refused += usize::from(!both(bc, &src[..cut], len, &t, &lanes, "cut"));
        }
        for _ in 0..600 {
            let mut bad = src.clone();
            for _ in 0..1 + rng.next() % 4 {
                let at = rng.next() as usize % bad.len();
                bad[at] = rng.next() as u8;
            }
            both(bc, &bad, len, &t, &lanes, "damaged");
        }
        for (what, len) in [("empty output", 0), ("part of a block", len + 4)] {
            assert!(!both(bc, &src, len, &t, &lanes, what));
        }
    }
    assert!(refused > 100, "{refused}");
    assert!(!both(2, &[0; 64], 16, &t, &lanes, "unknown format"));
}

#[test]
fn noise_decodes_or_fails_alike() {
    if !supported() {
        return;
    }
    let t = Tables::builtin().unwrap();
    let lanes = LaneTables::new(&t);
    let mut rng = Rng(0xdead_beef_1234_5678);
    for round in 0..3000usize {
        let src: Vec<u8> = (0..round * 7 % 900).map(|_| rng.next() as u8).collect();
        for bc in FORMATS {
            both(bc, &src, block(bc) * (1 + round % 40), &t, &lanes, "noise");
        }
    }
}

/// Models with wide buckets, with one-slot buckets and the shipped ones: every slot of each gives the symbol and place
/// that division gives.
#[test]
fn the_short_reciprocals_divide_exactly() {
    let shipped = include_bytes!("../../victory-formats/src/bcpack-tables.bin");
    let (mut wide, mut narrow) = (shipped.to_vec(), shipped.to_vec());
    for m in 0..MODELS {
        let used = m / 16 + 2;
        let ones: u32 = (1..used).map(|b| 1 << (b - 1)).sum();
        for b in 0..BUCKETS {
            let at = (m * BUCKETS + b) * 2;
            let even = if b < used { 1u16 << (15 - m / 16) } else { 0 };
            let thin = if b == 0 { (65536 - ones) as u16 } else { u16::from(b < used) };
            wide[at..at + 2].copy_from_slice(&even.to_le_bytes());
            narrow[at..at + 2].copy_from_slice(&thin.to_le_bytes());
        }
    }
    assert_eq!(shipped.len(), TABLES_SIZE);
    for raw in [&shipped[..], &wide, &narrow] {
        let t = Tables::parse(raw).unwrap();
        let lanes = LaneTables::new(&t);
        for m in 0..MODELS {
            let (freq, start) = t.model(m);
            for slot in 1..1u32 << 16 {
                let b = lanes.starts[8 * m..][..8].iter().filter(|&&s| s as u32 <= slot).count();
                let e = lanes.ent[16 * m + b];
                let offset = slot - (e as u32 & 0xffff);
                let product = u64::from(offset) * (e >> 32);
                assert!(product < 1 << 32, "model {m} slot {slot}");
                let q = if b < 2 { 0 } else { (product >> (33 - b)) as u32 };
                if b > 0 {
                    assert_eq!((offset, e >> 16 & 0xffff), (slot - start[b], u64::from(freq[b])));
                    assert_eq!(q, offset / freq[b], "model {m} slot {slot}");
                }
            }
        }
    }
}
