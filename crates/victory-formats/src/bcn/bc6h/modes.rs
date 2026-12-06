//! BC6H's fourteen endpoint modes (0-13) and their bit layouts.
//!
//! Modes 0 and 1 carry a two-bit header (`00` and `01`). Modes 2-13 carry a
//! five-bit header (`00010`..`01111`), leaving four reserved codes (`10011`,
//! `10111`, `11011`, `11111`) that are refused by number rather than decoded
//! silently. Each mode's slices are listed in exact bit-stream order from bit
//! 2 (or 5) up to bit 81 (two-subset) or 64 (one-subset), and a self-test
//! verifies every bit of every field is covered once.

use super::super::bc7::Bits;

/// Which endpoint channel (or partition) a bit slice contributes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Target {
    Rw,
    Gw,
    Bw,
    Rx,
    Gx,
    Bx,
    Ry,
    Gy,
    By,
    Rz,
    Gz,
    Bz,
    D,
}

/// One contiguous range of bits in the block stream.
#[derive(Clone, Copy)]
pub(super) struct Slice {
    pub(super) target: Target,
    pub(super) lsb: u8,
    pub(super) width: u8,
    /// When true, the first bit read is the slice's MSB (`lsb + width - 1`)
    /// rather than its LSB (used for `bz[5:4]`, `bz[4:3]`, `rw/gw/bw[11:10]`,
    /// and `rw/gw/bw[15:10]`).
    pub(super) reversed: bool,
}

const fn s(target: Target, lsb: u8, width: u8) -> Slice {
    Slice { target, lsb, width, reversed: false }
}

const fn rev(target: Target, lsb: u8, width: u8) -> Slice {
    Slice { target, lsb, width, reversed: true }
}

/// Layout of one BC6H mode.
pub(super) struct Mode {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) id: u8,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) header_bits: u8,
    pub(super) subsets: u8,
    pub(super) transformed: bool,
    pub(super) base_bits: u8,
    pub(super) delta_bits: [u8; 3],
    pub(super) fields: &'static [Slice],
}

use Target::*;

const M0: &[Slice] = &[
    s(Gy, 4, 1), s(By, 4, 1), s(Bz, 4, 1),
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 5), s(Gz, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 5), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 5), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 5), s(Bz, 2, 1), s(Rz, 0, 5), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M1: &[Slice] = &[
    s(Gy, 5, 1), s(Gz, 4, 2),
    s(Rw, 0, 7), s(Bz, 0, 2), s(By, 4, 1),
    s(Gw, 0, 7), s(By, 5, 1), s(Bz, 2, 1), s(Gy, 4, 1),
    s(Bw, 0, 7), s(Bz, 3, 1), rev(Bz, 4, 2),
    s(Rx, 0, 6), s(Gy, 0, 4),
    s(Gx, 0, 6), s(Gz, 0, 4),
    s(Bx, 0, 6), s(By, 0, 4),
    s(Ry, 0, 6), s(Rz, 0, 6),
    s(D, 0, 5),
];

const M2: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 5), s(Rw, 10, 1), s(Gy, 0, 4),
    s(Gx, 0, 4), s(Gw, 10, 1), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 4), s(Bw, 10, 1), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 5), s(Bz, 2, 1), s(Rz, 0, 5), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M3: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 4), s(Rw, 10, 1), s(Gz, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 5), s(Gw, 10, 1), s(Gz, 0, 4),
    s(Bx, 0, 4), s(Bw, 10, 1), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 4), s(Bz, 0, 1), s(Bz, 2, 1), s(Rz, 0, 4), s(Gy, 4, 1), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M4: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 4), s(Rw, 10, 1), s(By, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 4), s(Gw, 10, 1), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 5), s(Bw, 10, 1), s(By, 0, 4),
    s(Ry, 0, 4), s(Bz, 1, 2), s(Rz, 0, 4), rev(Bz, 3, 2),
    s(D, 0, 5),
];

const M5: &[Slice] = &[
    s(Rw, 0, 9), s(By, 4, 1),
    s(Gw, 0, 9), s(Gy, 4, 1),
    s(Bw, 0, 9), s(Bz, 4, 1),
    s(Rx, 0, 5), s(Gz, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 5), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 5), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 5), s(Bz, 2, 1), s(Rz, 0, 5), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M6: &[Slice] = &[
    s(Rw, 0, 8), s(Gz, 4, 1), s(By, 4, 1),
    s(Gw, 0, 8), s(Bz, 2, 1), s(Gy, 4, 1),
    s(Bw, 0, 8), s(Bz, 3, 2),
    s(Rx, 0, 6), s(Gy, 0, 4),
    s(Gx, 0, 5), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 5), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 6), s(Rz, 0, 6),
    s(D, 0, 5),
];

const M7: &[Slice] = &[
    s(Rw, 0, 8), s(Bz, 0, 1), s(By, 4, 1),
    s(Gw, 0, 8), s(Gy, 5, 1), s(Gy, 4, 1),
    s(Bw, 0, 8), s(Gz, 5, 1), s(Bz, 4, 1),
    s(Rx, 0, 5), s(Gz, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 6), s(Gz, 0, 4),
    s(Bx, 0, 5), s(Bz, 1, 1), s(By, 0, 4),
    s(Ry, 0, 5), s(Bz, 2, 1), s(Rz, 0, 5), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M8: &[Slice] = &[
    s(Rw, 0, 8), s(Bz, 1, 1), s(By, 4, 1),
    s(Gw, 0, 8), s(By, 5, 1), s(Gy, 4, 1),
    s(Bw, 0, 8), rev(Bz, 4, 2),
    s(Rx, 0, 5), s(Gz, 4, 1), s(Gy, 0, 4),
    s(Gx, 0, 5), s(Bz, 0, 1), s(Gz, 0, 4),
    s(Bx, 0, 6), s(By, 0, 4),
    s(Ry, 0, 5), s(Bz, 2, 1), s(Rz, 0, 5), s(Bz, 3, 1),
    s(D, 0, 5),
];

const M9: &[Slice] = &[
    s(Rw, 0, 6), s(Gz, 4, 1), s(Bz, 0, 2), s(By, 4, 1),
    s(Gw, 0, 6), s(Gy, 5, 1), s(By, 5, 1), s(Bz, 2, 1), s(Gy, 4, 1),
    s(Bw, 0, 6), s(Gz, 5, 1), s(Bz, 3, 1), rev(Bz, 4, 2),
    s(Rx, 0, 6), s(Gy, 0, 4),
    s(Gx, 0, 6), s(Gz, 0, 4),
    s(Bx, 0, 6), s(By, 0, 4),
    s(Ry, 0, 6), s(Rz, 0, 6),
    s(D, 0, 5),
];

const M10: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 10), s(Gx, 0, 10), s(Bx, 0, 10),
];

const M11: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 9), s(Rw, 10, 1),
    s(Gx, 0, 9), s(Gw, 10, 1),
    s(Bx, 0, 9), s(Bw, 10, 1),
];

const M12: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 8), rev(Rw, 10, 2),
    s(Gx, 0, 8), rev(Gw, 10, 2),
    s(Bx, 0, 8), rev(Bw, 10, 2),
];

const M13: &[Slice] = &[
    s(Rw, 0, 10), s(Gw, 0, 10), s(Bw, 0, 10),
    s(Rx, 0, 4), rev(Rw, 10, 6),
    s(Gx, 0, 4), rev(Gw, 10, 6),
    s(Bx, 0, 4), rev(Bw, 10, 6),
];

pub(super) const MODES: [Mode; 14] = [
    Mode { id: 0, header_bits: 2, subsets: 2, transformed: true, base_bits: 10, delta_bits: [5, 5, 5], fields: M0 },
    Mode { id: 1, header_bits: 2, subsets: 2, transformed: true, base_bits: 7, delta_bits: [6, 6, 6], fields: M1 },
    Mode { id: 2, header_bits: 5, subsets: 2, transformed: true, base_bits: 11, delta_bits: [5, 4, 4], fields: M2 },
    Mode { id: 3, header_bits: 5, subsets: 2, transformed: true, base_bits: 11, delta_bits: [4, 5, 4], fields: M3 },
    Mode { id: 4, header_bits: 5, subsets: 2, transformed: true, base_bits: 11, delta_bits: [4, 4, 5], fields: M4 },
    Mode { id: 5, header_bits: 5, subsets: 2, transformed: true, base_bits: 9, delta_bits: [5, 5, 5], fields: M5 },
    Mode { id: 6, header_bits: 5, subsets: 2, transformed: true, base_bits: 8, delta_bits: [6, 5, 5], fields: M6 },
    Mode { id: 7, header_bits: 5, subsets: 2, transformed: true, base_bits: 8, delta_bits: [5, 6, 5], fields: M7 },
    Mode { id: 8, header_bits: 5, subsets: 2, transformed: true, base_bits: 8, delta_bits: [5, 5, 6], fields: M8 },
    Mode { id: 9, header_bits: 5, subsets: 2, transformed: false, base_bits: 6, delta_bits: [6, 6, 6], fields: M9 },
    Mode { id: 10, header_bits: 5, subsets: 1, transformed: false, base_bits: 10, delta_bits: [10, 10, 10], fields: M10 },
    Mode { id: 11, header_bits: 5, subsets: 1, transformed: true, base_bits: 11, delta_bits: [9, 9, 9], fields: M11 },
    Mode { id: 12, header_bits: 5, subsets: 1, transformed: true, base_bits: 12, delta_bits: [8, 8, 8], fields: M12 },
    Mode { id: 13, header_bits: 5, subsets: 1, transformed: true, base_bits: 16, delta_bits: [4, 4, 4], fields: M13 },
];

/// Parses the two- or five-bit mode header from `bits`.
pub(super) fn parse_mode(bits: &mut Bits) -> Result<&'static Mode, String> {
    let low = bits.get(2);
    let idx = match low {
        0 => 0,
        1 => 1,
        _ => {
            let code = low | (bits.get(3) << 2);
            match code {
                0x02 => 2,
                0x06 => 3,
                0x0a => 4,
                0x0e => 5,
                0x12 => 6,
                0x16 => 7,
                0x1a => 8,
                0x1e => 9,
                0x03 => 10,
                0x07 => 11,
                0x0b => 12,
                0x0f => 13,
                other => return Err(format!("BC6H mode {other:#04x} is reserved, not a block layout")),
            }
        }
    };
    Ok(&MODES[idx])
}

/// Reads raw `(w, x, y, z)` RGB values and the 5-bit partition index `d`.
pub(super) fn read_fields(mode: &Mode, bits: &mut Bits) -> ([[u32; 3]; 4], usize) {
    let mut raw = [[0u32; 3]; 4];
    let mut d = 0u32;
    for slice in mode.fields {
        let slot = match slice.target {
            Rw => &mut raw[0][0],
            Gw => &mut raw[0][1],
            Bw => &mut raw[0][2],
            Rx => &mut raw[1][0],
            Gx => &mut raw[1][1],
            Bx => &mut raw[1][2],
            Ry => &mut raw[2][0],
            Gy => &mut raw[2][1],
            By => &mut raw[2][2],
            Rz => &mut raw[3][0],
            Gz => &mut raw[3][1],
            Bz => &mut raw[3][2],
            D => &mut d,
        };
        let value = bits.get(u32::from(slice.width));
        for i in 0..u32::from(slice.width) {
            let bit = (value >> i) & 1;
            let dst = if slice.reversed {
                u32::from(slice.lsb) + u32::from(slice.width) - 1 - i
            } else {
                u32::from(slice.lsb) + i
            };
            *slot |= bit << dst;
        }
    }
    (raw, d as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mode_covers_every_header_and_endpoint_bit_exactly_once() {
        for mode in &MODES {
            let expected_total = if mode.subsets == 2 { 82 } else { 65 };
            let field_bits: u32 = mode.fields.iter().map(|s| u32::from(s.width)).sum();
            assert_eq!(
                u32::from(mode.header_bits) + field_bits,
                expected_total,
                "mode {} total header+endpoint bits",
                mode.id
            );

            let mut masks = [0u32; 13];
            let slot_of = |t: Target| match t {
                Rw => 0, Gw => 1, Bw => 2,
                Rx => 3, Gx => 4, Bx => 5,
                Ry => 6, Gy => 7, By => 8,
                Rz => 9, Gz => 10, Bz => 11,
                D => 12,
            };
            for slice in mode.fields {
                let mask = &mut masks[slot_of(slice.target)];
                for i in 0..slice.width {
                    let bit = 1u32 << (slice.lsb + i);
                    assert_eq!(*mask & bit, 0, "mode {} duplicate bit in {:?}", mode.id, slice.target);
                    *mask |= bit;
                }
            }
            let full = |w: u8| (1u32 << w) - 1;
            for ch in 0..3 {
                assert_eq!(masks[ch], full(mode.base_bits), "mode {} base ch {ch}", mode.id);
                assert_eq!(masks[3 + ch], full(mode.delta_bits[ch]), "mode {} x ch {ch}", mode.id);
                if mode.subsets == 2 {
                    assert_eq!(masks[6 + ch], full(mode.delta_bits[ch]), "mode {} y ch {ch}", mode.id);
                    assert_eq!(masks[9 + ch], full(mode.delta_bits[ch]), "mode {} z ch {ch}", mode.id);
                } else {
                    assert_eq!(masks[6 + ch], 0, "mode {} unexpected y ch {ch}", mode.id);
                    assert_eq!(masks[9 + ch], 0, "mode {} unexpected z ch {ch}", mode.id);
                }
            }
            assert_eq!(masks[12], if mode.subsets == 2 { full(5) } else { 0 }, "mode {} partition", mode.id);
        }
    }
}
