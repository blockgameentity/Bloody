//! The Blood lane decoder gives the bytes and the refusals of `victory_formats::bcpack::decode`.

#[path = "../benches/bcpack/synth.rs"]
mod synth;

use synth::{Rng, stream};
use victory_blood::bcpack::{LaneTables, decode, supported};
use victory_blood::bcpack_blocks::{BlockTables, decode_with_blocks, unpack_records};
use victory_formats::bcpack::{self, BUCKETS, MODELS, TABLES_SIZE, Tables, unpack_records_ref};

const FORMATS: [u8; 6] = [1, 3, 4, 5, 6, 7];

fn both(bc: u8, src: &[u8], len: usize, t: &Tables, lanes: &LaneTables, bt: &BlockTables, what: &str) -> bool {
    let (mut want, mut got_lanes, mut got_full) = (vec![0xa5u8; len], vec![0xa5u8; len], vec![0xa5u8; len]);
    let live = bcpack::decode(bc, src, &mut want, t);
    let blood = decode(bc, src, &mut got_lanes, t, lanes);
    let full = decode_with_blocks(bc, src, &mut got_full, lanes, bt);
    assert_eq!(live, blood, "BC{bc} {what} (lanes)");
    assert_eq!(live.is_ok(), full.is_ok(), "BC{bc} {what} (full): {live:?} vs {full:?}");
    let at = want.iter().zip(&got_lanes).position(|(a, b)| a != b);
    assert_eq!(at, None, "BC{bc} {what} (lanes): other bytes, {live:?}, {} in, {len} out", src.len());
    if live.is_ok() {
        let at2 = want.iter().zip(&got_full).position(|(a, b)| a != b);
        assert_eq!(at2, None, "BC{bc} {what} (full): other bytes at {at2:?}, {} in, {len} out", src.len());
    }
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
    let bt = BlockTables::new(&t);
    for bc in FORMATS {
        for (shapes, run) in [(0..=3, 700), (4..=11, 90), (12..=15, 4000), (0..=15, 6)] {
            for blocks in [1, 2, 17, 254, 255, 256, 257, 1000, 4099] {
                let src = stream(&t, bc, blocks, shapes.clone(), run, 0x9e37 + blocks as u64);
                assert!(both(bc, &src, blocks * block(bc), &t, &lanes, &bt, "whole"), "BC{bc}");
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
    let bt = BlockTables::new(&t);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut refused = 0;
    for bc in FORMATS {
        let src = stream(&t, bc, 60, 0..=15, 40, 11);
        let len = 60 * block(bc);
        for cut in 0..=src.len() {
            refused += usize::from(!both(bc, &src[..cut], len, &t, &lanes, &bt, "cut"));
        }
        for _ in 0..600 {
            let mut bad = src.clone();
            for _ in 0..1 + rng.next() % 4 {
                let at = rng.next() as usize % bad.len();
                bad[at] = rng.next() as u8;
            }
            both(bc, &bad, len, &t, &lanes, &bt, "damaged");
        }
        for (what, len) in [("empty output", 0), ("part of a block", len + 4)] {
            assert!(!both(bc, &src, len, &t, &lanes, &bt, what));
        }
    }
    assert!(refused > 100, "{refused}");
    assert!(!both(2, &[0; 64], 16, &t, &lanes, &bt, "unknown format"));
}

#[test]
fn noise_decodes_or_fails_alike() {
    if !supported() {
        return;
    }
    let t = Tables::builtin().unwrap();
    let lanes = LaneTables::new(&t);
    let bt = BlockTables::new(&t);
    let mut rng = Rng(0xdead_beef_1234_5678);
    for round in 0..3000usize {
        let src: Vec<u8> = (0..round * 7 % 900).map(|_| rng.next() as u8).collect();
        for bc in FORMATS {
            both(bc, &src, block(bc) * (1 + round % 40), &t, &lanes, &bt, "noise");
        }
    }
}

/// Exhaustive parity for `bcpack_blocks::unpack_records` across all 6 formats, all 14 BC6H modes,
/// all 8 BC7 modes + all 4 rotations, dictionary refs (0..255), history refs (255..600), and invalid modes.
#[test]
fn all_block_modes_and_references_match_reference() {
    if !supported() {
        return;
    }
    let t = Tables::builtin().unwrap();
    let bt = BlockTables::new(&t);
    let mut rng = Rng(0xcafe_babe_1234_5678);
    let blocks = 600usize;
    let stride = 32usize;
    let mut rec = vec![0u8; blocks * stride];

    // 1. Plain formats BC1, BC3, BC4, BC5 with full random records (including dict refs & zero refs).
    for bc in [1u8, 3, 4, 5] {
        for r in rec.chunks_exact_mut(stride) {
            for b in r.iter_mut() {
                *b = rng.next() as u8;
            }
        }
        // Force a mix of zero, history, and dictionary refs in early blocks.
        for i in 0..blocks {
            if bc == 1 || bc == 4 {
                rec[i * stride] = if i % 7 == 0 { 0 } else { (rng.next() & 15) as u8 };
                rec[i * stride + 1] = if i % 5 == 0 { 0 } else { (rng.next() & 255) as u8 };
            }
        }
        let len = blocks * block(bc);
        let (mut want, mut got) = (vec![0u8; len], vec![0u8; len]);
        unpack_records_ref(bc, &rec, stride, &mut want, &t).unwrap();
        unpack_records(bc, &rec, stride, &mut got, &bt).unwrap();
        let diff = want.iter().zip(&got).position(|(a, b)| a != b);
        assert_eq!(diff, None, "BC{bc} mismatch at byte {diff:?} (block {:?})", diff.map(|d| d / block(bc)));
    }

    // 2. BC6H: cycle through ALL 14 modes (0..13 -> mode 1..=14) with random refs & residuals.
    for i in 0..blocks {
        let r = &mut rec[i * stride..(i + 1) * stride];
        for b in r.iter_mut() {
            *b = rng.next() as u8;
        }
        r[30] = (i % 14) as u8;
        r[31] = rng.next() as u8;
    }
    let (mut want, mut got) = (vec![0u8; blocks * 16], vec![0u8; blocks * 16]);
    unpack_records_ref(6, &rec, stride, &mut want, &t).unwrap();
    unpack_records(6, &rec, stride, &mut got, &bt).unwrap();
    for b in 0..blocks {
        assert_eq!(
            &want[b * 16..b * 16 + 16],
            &got[b * 16..b * 16 + 16],
            "BC6H block {b} (mode {}) mismatch",
            rec[b * stride + 30] + 1
        );
    }
    // Invalid BC6H mode refused.
    rec[30] = 14;
    assert!(unpack_records_ref(6, &rec[..stride], stride, &mut want[..16], &t).is_err());
    assert!(unpack_records(6, &rec[..stride], stride, &mut got[..16], &bt).is_err());

    // 3. BC7: cycle through ALL valid ctrl7 codes in the shipped tables (covering modes 0..=7 & rotations).
    let valid_codes: Vec<usize> = (0..512).filter(|&c| t.bc7_code(c)).collect();
    assert!(!valid_codes.is_empty());
    let bc7_blocks = valid_codes.len() * 3;
    let mut rec7 = vec![0u8; bc7_blocks * stride];
    for i in 0..bc7_blocks {
        let r = &mut rec7[i * stride..(i + 1) * stride];
        for b in r.iter_mut() {
            *b = rng.next() as u8;
        }
        let code = valid_codes[(i + (i / valid_codes.len()) * 7) % valid_codes.len()];
        r[30] = (code & 31) as u8;
        r[31] = ((code >> 5) & 15) as u8;
    }
    let (mut want7, mut got7) = (vec![0u8; bc7_blocks * 16], vec![0u8; bc7_blocks * 16]);
    unpack_records_ref(7, &rec7, stride, &mut want7, &t).unwrap();
    unpack_records(7, &rec7, stride, &mut got7, &bt).unwrap();
    for b in 0..bc7_blocks {
        assert_eq!(
            &want7[b * 16..b * 16 + 16],
            &got7[b * 16..b * 16 + 16],
            "BC7 block {b} (code {}) mismatch",
            ((rec7[b * stride + 31] & 15) as usize) << 5 | (rec7[b * stride + 30] & 31) as usize
        );
    }

    // 4. Synthetic BC7 tables covering ALL 8 modes (0..=7) and ALL 4 rotations (0..=3) for modes 4 & 5.
    const CTRL7_OFFSET: usize = MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64;
    let mut raw = include_bytes!("../../victory-formats/src/bcpack-tables.bin").to_vec();
    let ctrls: Vec<u16> = vec![
        (3 << 6) | 0, // mode 0
        (2 << 6) | 1, // mode 1
        (3 << 6) | 2, // mode 2
        (2 << 6) | 3, // mode 3
        (1 << 6) | (0 << 3) | 4, (1 << 6) | (1 << 3) | 4, (1 << 6) | (2 << 3) | 4, (1 << 6) | (3 << 3) | 4,
        (1 << 6) | (0 << 3) | (1 << 5) | 4, (1 << 6) | (3 << 3) | (1 << 5) | 4,
        (1 << 6) | (0 << 3) | 5, (1 << 6) | (1 << 3) | 5, (1 << 6) | (2 << 3) | 5, (1 << 6) | (3 << 3) | 5,
        (1 << 6) | 6, // mode 6
        (2 << 6) | 7, // mode 7
    ];
    for (c, &ctrl) in ctrls.iter().enumerate() {
        let off = CTRL7_OFFSET + c * 2;
        raw[off..off + 2].copy_from_slice(&ctrl.to_le_bytes());
    }
    let st = Tables::parse(&raw).unwrap();
    let sbt = BlockTables::new(&st);
    let mblocks = 512usize;
    let mut mrec = vec![0u8; mblocks * stride];
    for i in 0..mblocks {
        let r = &mut mrec[i * stride..(i + 1) * stride];
        for b in r.iter_mut() {
            *b = rng.next() as u8;
        }
        let code = i % ctrls.len();
        r[30] = code as u8;
        r[31] = 0;
    }
    let (mut mw, mut mg) = (vec![0u8; mblocks * 16], vec![0u8; mblocks * 16]);
    unpack_records_ref(7, &mrec, stride, &mut mw, &st).unwrap();
    unpack_records(7, &mrec, stride, &mut mg, &sbt).unwrap();
    for b in 0..mblocks {
        let ctrl = ctrls[b % ctrls.len()];
        assert_eq!(
            &mw[b * 16..b * 16 + 16],
            &mg[b * 16..b * 16 + 16],
            "BC7 synth block {b} (mode {} rot {} ctrl {ctrl:#x}) mismatch",
            ctrl & 7,
            (ctrl >> 3) & 3
        );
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
