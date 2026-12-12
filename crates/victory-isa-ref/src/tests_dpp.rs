//! [`crate::lane::dpp16_read`] and [`crate::lane::dpp8_read`]: the word a DPP
//! lane reads once EXEC, `bound_ctrl`, `fi` and the masks are applied, against
//! hand-worked cases of the manual's DPP16/DPP8 rules.

use crate::lane::{DppRead, dpp8_read, dpp16_is_gfx10, dpp16_read};

const ALL: u64 = u64::MAX;

/// `row_shr:1` with every lane on: lane n reads n-1 inside its row; the row's
/// first lane is out of range, zero with `bound_ctrl`, unwritten without.
#[test]
fn row_shr_first_lane_of_each_row_is_invalid() {
    assert_eq!(dpp16_read(0x111, 5, ALL, 0xf, 0xf, false, false), Some(DppRead::Lane(4)));
    assert_eq!(dpp16_read(0x111, 16, ALL, 0xf, 0xf, false, false), Some(DppRead::Keep));
    assert_eq!(dpp16_read(0x111, 16, ALL, 0xf, 0xf, true, false), Some(DppRead::Zero));
    assert_eq!(dpp16_read(0x111, 48, ALL, 0xf, 0xf, true, false), Some(DppRead::Zero));
    // `row_shl:3`: lane 13 of a row would read lane 16 of it.
    assert_eq!(dpp16_read(0x103, 13, ALL, 0xf, 0xf, true, false), Some(DppRead::Zero));
    assert_eq!(dpp16_read(0x103, 12, ALL, 0xf, 0xf, true, false), Some(DppRead::Lane(15)));
}

/// A disabled source lane is invalid unless `fi`: zero with `bound_ctrl`,
/// unwritten without; with `fi` it is read like any other.
#[test]
fn a_disabled_source_lane_is_invalid_without_fi() {
    let exec = !(1u64 << 4);
    assert_eq!(dpp16_read(0x111, 5, exec, 0xf, 0xf, false, false), Some(DppRead::Keep));
    assert_eq!(dpp16_read(0x111, 5, exec, 0xf, 0xf, true, false), Some(DppRead::Zero));
    assert_eq!(dpp16_read(0x111, 5, exec, 0xf, 0xf, false, true), Some(DppRead::Lane(4)));
    assert_eq!(dpp16_read(0x111, 5, exec, 0xf, 0xf, true, true), Some(DppRead::Lane(4)));
    // `fi` does not bring an out-of-row source back.
    assert_eq!(dpp16_read(0x111, 0, ALL, 0xf, 0xf, false, true), Some(DppRead::Keep));
    // A one-lane EXEC (`exec = 1 << 9`): `quad_perm:[0,1,2,3]` reads the lane itself.
    assert_eq!(dpp16_read(0xE4, 9, 1 << 9, 0xf, 0xf, false, false), Some(DppRead::Lane(9)));
    // `row_ror:1` at lane 9 reads lane 8, disabled.
    assert_eq!(dpp16_read(0x121, 9, 1 << 9, 0xf, 0xf, false, false), Some(DppRead::Keep));
}

/// The masks come first: a lane outside `row_mask`/`bank_mask` is never
/// written, whatever its source.
#[test]
fn masks_leave_a_lane_unwritten_before_bound_ctrl() {
    // Row 2 masked off.
    assert_eq!(dpp16_read(0x111, 33, ALL, 0b1011, 0xf, true, false), Some(DppRead::Keep));
    // Bank 1 (lanes 4..8 of each row) masked off.
    assert_eq!(dpp16_read(0x140, 20, ALL, 0xf, 0b1101, true, false), Some(DppRead::Keep));
    // `row_mirror` at lane 19 (row 1, 3 within) reads 16 + 12.
    assert_eq!(dpp16_read(0x140, 19, ALL, 0xf, 0b1101, true, false), Some(DppRead::Lane(28)));
}

/// The controls RDNA2 has; GFX9's wave shifts and row broadcasts are not among them.
#[test]
fn gfx10_controls() {
    for ctrl in [0x000, 0x0FF, 0x101, 0x10F, 0x111, 0x11F, 0x121, 0x12F, 0x140, 0x141, 0x150, 0x15F, 0x160, 0x16F] {
        assert!(dpp16_is_gfx10(ctrl), "{ctrl:#x}");
    }
    for ctrl in [0x100, 0x110, 0x120, 0x130, 0x134, 0x138, 0x13C, 0x142, 0x143, 0x170, 0x1FF] {
        assert!(!dpp16_is_gfx10(ctrl), "{ctrl:#x}");
        assert_eq!(dpp16_read(ctrl, 3, ALL, 0xf, 0xf, true, true), None);
    }
    // `row_share:5`: every lane of row 3 reads lane 53; `row_xmask:7`: lane 50 reads 53.
    assert_eq!(dpp16_read(0x155, 60, ALL, 0xf, 0xf, false, false), Some(DppRead::Lane(53)));
    assert_eq!(dpp16_read(0x167, 50, ALL, 0xf, 0xf, false, false), Some(DppRead::Lane(53)));
    // `row_half_mirror` at lane 41 (row 2, 9 within): lane 32 + 8 + (7 - 1) = 46.
    assert_eq!(dpp16_read(0x141, 41, ALL, 0xf, 0xf, false, false), Some(DppRead::Lane(46)));
}

/// `row_half_mirror` stays in the lane's own half-row at every lane of a wave64
/// wave (it read row 0 for every lane past 15).
#[test]
fn row_half_mirror_keeps_the_row() {
    for n in 0..64 {
        assert_eq!(crate::lane::dpp16(0x141, n, false), Some((n & !7) | (7 - (n & 7))), "lane {n}");
    }
}

/// DPP8: a disabled source reads zero without `fi`, the lane itself with it.
#[test]
fn dpp8_reads_zero_from_a_disabled_lane_without_fi() {
    // Every lane of a group reads lane 7 of it: sel = 7 in all eight fields.
    let sel = (0..8).fold(0u32, |s, k| s | 7 << (3 * k));
    assert_eq!(dpp8_read(sel, 10, ALL, false), DppRead::Lane(15));
    assert_eq!(dpp8_read(sel, 10, !(1u64 << 15), false), DppRead::Zero);
    assert_eq!(dpp8_read(sel, 10, !(1u64 << 15), true), DppRead::Lane(15));
}
