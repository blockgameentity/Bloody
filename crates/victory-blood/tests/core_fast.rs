//! `core_fast::xxh3_128_long` gives the digests of the `xxhash-rust` crate.
use victory_blood::core_fast::{SHORT_MAX, available, xxh3_128_long};
use xxhash_rust::xxh3::xxh3_128;

fn noise(len: usize) -> Vec<u8> {
    let mut x = 0x9e3779b97f4a7c15u64;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

#[test]
fn every_length_over_four_blocks_matches() {
    let data = noise(4200 + 33);
    for len in 0..=4200 {
        let input = &data[len % 33..][..len];
        let got = xxh3_128_long(input);
        assert_eq!(got.is_some(), available() && len > SHORT_MAX, "len={len}");
        if let Some(got) = got {
            assert_eq!(got, xxh3_128(input), "len={len}");
        }
    }
}

#[test]
fn block_edges_alignments_and_extreme_bytes_match() {
    if !available() {
        return;
    }
    let len = (1 << 20) + 1100;
    for data in [noise(len), vec![0; len], vec![0xff; len]] {
        for at in [0, 1, 8, 31, 32, 63] {
            for blocks in [1, 2, 63, 64, 1024] {
                for n in [blocks * 1024 - 1, blocks * 1024, blocks * 1024 + 1, blocks * 1024 + 64, blocks * 1024 + 65] {
                    let input = &data[at..at + n];
                    assert_eq!(xxh3_128_long(input), Some(xxh3_128(input)), "at={at} n={n}");
                }
            }
        }
    }
}
