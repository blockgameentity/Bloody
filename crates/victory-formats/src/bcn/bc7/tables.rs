//! BC7's partition and weight tables, from the D3D block-compression
//! specification's BC7 format: the 2- and 3-subset partition tables and
//! `aWeight2`/`aWeight3`/`aWeight4`.
//!
//! A partition row is the subset each texel belongs to, with `0x80` set on that
//! subset's *anchor*: the texel whose index the block stores one bit short.
//! Texel 0 is always subset 0's anchor, which is why every row starts `0x80`,
//! and why a decoder that reads all sixteen indices at full width desynchronises
//! the whole plane at the first anchor rather than getting one texel wrong.

/// The interpolation weight of each index, out of 64: `aWeight2`, `aWeight3`
/// and `aWeight4`. Index 15 of a four-bit plane is 60/64 of the way, never all
/// of it, so the near endpoint's complement is not the far endpoint.
pub(super) const WEIGHT2: [u32; 4] = [0, 21, 43, 64];
pub(in crate::bcn) const WEIGHT3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
pub(in crate::bcn) const WEIGHT4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// The weight table an index plane of `width` bits reads.
pub(super) fn weights(width: u32) -> &'static [u32] {
    match width {
        2 => &WEIGHT2,
        3 => &WEIGHT3,
        _ => &WEIGHT4,
    }
}

/// The single subset every texel of a one-subset mode belongs to, with texel 0
/// as its anchor: even one subset stores its first index one bit short, which
/// is why mode 4's 47- and 31-bit planes fit 128 bits and 129 would not.
const ONE: [u8; 16] = [0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// The 16 texels' subsets of `partition`, a shape of `count` subsets.
pub(super) fn subsets(partition: usize, count: usize) -> &'static [u8; 16] {
    let table: &[[u8; 16]; 64] = match count {
        2 => &PARTITION2,
        3 => &PARTITION3,
        _ => return &ONE,
    };
    &table[partition % 64]
}

/// Which subset a texel belongs to, and whether it is that subset's anchor.
pub(super) fn subset_of(partition: usize, count: usize, texel: usize) -> (usize, bool) {
    let entry = subsets(partition, count)[texel];
    (usize::from(entry & 3), entry & 0x80 != 0)
}

/// The two-subset partition table: 64 shapes, each texel's subset with `0x80`
/// on the anchor of each subset after the first.
#[allow(clippy::identity_op)] // `0x80 | 0` marks subset 0 as an anchor texel
pub(in crate::bcn) const PARTITION2: [[u8; 16]; 64] = [
    [0x80 | 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0x80 | 1], // 0
    [0x80 | 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0x80 | 1], // 1
    [0x80 | 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0x80 | 1], // 2
    [0x80 | 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0x80 | 1], // 3
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0x80 | 1], // 4
    [0x80 | 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 5
    [0x80 | 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 6
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0x80 | 1], // 7
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0x80 | 1], // 8
    [0x80 | 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 9
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 10
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0x80 | 1], // 11
    [0x80 | 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 12
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 13
    [0x80 | 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x80 | 1], // 14
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0x80 | 1], // 15
    [0x80 | 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0x80 | 1], // 16
    [0x80 | 0, 1, 0x80 | 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], // 17
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 0x80 | 1, 0, 0, 0, 1, 1, 1, 0], // 18
    [0x80 | 0, 1, 0x80 | 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0], // 19
    [0x80 | 0, 0, 0x80 | 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], // 20
    [0x80 | 0, 0, 0, 0, 1, 0, 0, 0, 0x80 | 1, 1, 0, 0, 1, 1, 1, 0], // 21
    [0x80 | 0, 0, 0, 0, 0, 0, 0, 0, 0x80 | 1, 0, 0, 0, 1, 1, 0, 0], // 22
    [0x80 | 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0x80 | 1], // 23
    [0x80 | 0, 0, 0x80 | 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], // 24
    [0x80 | 0, 0, 0, 0, 1, 0, 0, 0, 0x80 | 1, 0, 0, 0, 1, 1, 0, 0], // 25
    [0x80 | 0, 1, 0x80 | 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0], // 26
    [0x80 | 0, 0, 0x80 | 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0], // 27
    [0x80 | 0, 0, 0, 1, 0, 1, 1, 1, 0x80 | 1, 1, 1, 0, 1, 0, 0, 0], // 28
    [0x80 | 0, 0, 0, 0, 1, 1, 1, 1, 0x80 | 1, 1, 1, 1, 0, 0, 0, 0], // 29
    [0x80 | 0, 1, 0x80 | 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0], // 30
    [0x80 | 0, 0, 0x80 | 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0], // 31
    [0x80 | 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0x80 | 1], // 32
    [0x80 | 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0x80 | 1], // 33
    [0x80 | 0, 1, 0, 1, 1, 0, 0x80 | 1, 0, 0, 1, 0, 1, 1, 0, 1, 0], // 34
    [0x80 | 0, 0, 1, 1, 0, 0, 1, 1, 0x80 | 1, 1, 0, 0, 1, 1, 0, 0], // 35
    [0x80 | 0, 0, 0x80 | 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], // 36
    [0x80 | 0, 1, 0, 1, 0, 1, 0, 1, 0x80 | 1, 0, 1, 0, 1, 0, 1, 0], // 37
    [0x80 | 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0x80 | 1], // 38
    [0x80 | 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0x80 | 1], // 39
    [0x80 | 0, 1, 0x80 | 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0], // 40
    [0x80 | 0, 0, 0, 1, 0, 0, 1, 1, 0x80 | 1, 1, 0, 0, 1, 0, 0, 0], // 41
    [0x80 | 0, 0, 0x80 | 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0], // 42
    [0x80 | 0, 0, 0x80 | 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0], // 43
    [0x80 | 0, 1, 0x80 | 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], // 44
    [0x80 | 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0x80 | 1], // 45
    [0x80 | 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0x80 | 1], // 46
    [0x80 | 0, 0, 0, 0, 0, 1, 0x80 | 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], // 47
    [0x80 | 0, 1, 0, 0, 1, 1, 0x80 | 1, 0, 0, 1, 0, 0, 0, 0, 0, 0], // 48
    [0x80 | 0, 0, 0x80 | 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0], // 49
    [0x80 | 0, 0, 0, 0, 0, 0, 0x80 | 1, 0, 0, 1, 1, 1, 0, 0, 1, 0], // 50
    [0x80 | 0, 0, 0, 0, 0, 1, 0, 0, 0x80 | 1, 1, 1, 0, 0, 1, 0, 0], // 51
    [0x80 | 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0x80 | 1], // 52
    [0x80 | 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0x80 | 1], // 53
    [0x80 | 0, 1, 0x80 | 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0], // 54
    [0x80 | 0, 0, 0x80 | 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0], // 55
    [0x80 | 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0x80 | 1], // 56
    [0x80 | 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0x80 | 1], // 57
    [0x80 | 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0x80 | 1], // 58
    [0x80 | 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0x80 | 1], // 59
    [0x80 | 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0x80 | 1], // 60
    [0x80 | 0, 0, 0x80 | 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], // 61
    [0x80 | 0, 0, 0x80 | 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0], // 62
    [0x80 | 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0x80 | 1], // 63
];

pub(super) use super::partitions::PARTITION3;
