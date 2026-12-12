//! Cross-lane permutations: which lane each lane reads.
//!
//! Written from the AMD RDNA2 ISA manual's `ds_swizzle_b32` and DPP16/DPP8
//! sections, as the reference the emitter's per-lane index expressions must
//! match. Each function takes a lane of a wave and answers the lane it reads.
//!
//! None of them knows the wave's width, because the permutations themselves do
//! not: a DPP row is 16 lanes, a DPP quad is 4, a DPP8 group is 8, and
//! `ds_swizzle_b32`'s bitmask mode works inside a group of 32 — in a wave32
//! program that group is the wave, in a wave64 one it is either half of it.
//! The two that do name a lane of the whole wave are `row_bcast31` (lane 31,
//! the last lane of the low half of a wave64 wave) and `v_readlane` (an index
//! an SGPR holds, so lanes 32-63 are reachable); the tests beside this file
//! are 64 lanes wide for exactly those.
//!
//! A `None` from [`dpp16`] means the control does not write the lane: a
//! `row_shl`/`row_shr` whose source leaves its row is not performed on that
//! lane unless `bound_ctrl` is set, and then the console reads **zero** there
//! rather than a neighbour of the row below — see [`dpp16`] and
//! `docs/decisions/0009-wave64-lane-width.md`.

use crate::reg::Mask;

/// The four 2-bit selectors of a `quad_perm`, applied inside the lane's quad.
///
/// `sel`'s low two bits are lane 0's source, the next two lane 1's, and so on.
pub fn quad_perm(sel: u8, lane: usize) -> usize {
    let shift = 2 * (lane & 3);
    (lane & !3) | usize::from(sel >> shift & 3)
}

/// `ds_swizzle_b32`'s 16-bit offset: the lane each lane reads.
///
/// Bit 15 selects the mode. Set: quad mode, the selectors in the low byte
/// ([`quad_perm`]). Clear: bitmask mode, `((lane & and) | or) ^ xor` with the
/// three five-bit fields in bits 4:0, 9:5 and 14:10 of the offset. All three
/// fields are five bits wide, so the permutation never leaves the lane's group
/// of 32 and the group itself is kept.
pub fn swizzle(offset: u16, lane: usize) -> usize {
    if offset & 0x8000 != 0 {
        return quad_perm(offset as u8, lane);
    }
    let and = usize::from(offset & 0x1F);
    let or = usize::from(offset >> 5 & 0x1F);
    let xor = usize::from(offset >> 10 & 0x1F);
    let moved = ((lane & and) | or) ^ xor;
    (lane & !31) | (moved & 31)
}

/// A DPP16 control word's source lane, `None` where it does not write.
///
/// `bound_ctrl` decides what a lane whose `row_shl`/`row_shr` source leaves
/// the row does. Clear: the lane is not written at all, which is `None`. Set:
/// the manual's DPP16 table keeps the source *inside the row* and gives that
/// lane zero instead of a neighbour's word — so the answer is the row's
/// clamped edge, lane 15 of the row for a shift left and lane 0 of it for a
/// shift right, and a caller that wants the value the console reads must zero
/// it there rather than read the edge lane's own word.
pub fn dpp16(ctrl: u16, lane: usize, bound_ctrl: bool) -> Option<usize> {
    let row = lane & !15;
    let within = lane & 15;
    Some(match ctrl {
        // Quad permutation: the same selection `quad_perm` makes.
        0x000..=0x0FF => quad_perm(ctrl as u8, lane),
        // Shift along the row. A source that leaves the row is out of bounds:
        // with `bound_ctrl` clear the lane is not written at all, and with it
        // set the table bounds the source to the row's edge and zeroes the
        // data there.
        0x101..=0x10F => {
            let step = usize::from(ctrl & 0xF);
            if within + step > 15 {
                return bound_ctrl.then_some(row | 15);
            }
            row | (within + step)
        }
        0x111..=0x11F => {
            let step = usize::from(ctrl & 0xF);
            return match within.checked_sub(step) {
                Some(at) => Some(row | at),
                None => bound_ctrl.then_some(row),
            };
        }
        // Rotate right inside the row: wraps, so it always writes.
        0x121..=0x12F => {
            let step = usize::from(ctrl & 0xF);
            row | (within.wrapping_sub(step) & 15)
        }
        // The row reversed, then each half of it reversed in place.
        0x140 => row | (15 - within),
        // Each half-row of 8 reversed in place. (It was `(lane & 8) | ..`, which
        // dropped the row: every lane past 15 read a lane of row 0.)
        0x141 => row | (within & 8) | (7 - (within & 7)),
        // `row_bcast15`: lane 15 of each row, to every lane of that row.
        0x142 => row | 15,
        // `row_bcast31`: lane 31 of the *wave* to every lane of it. This is
        // the one place a 31 is a lane number and not a group size: in a
        // wave64 wave lane 31 is the last lane of the low half.
        0x143 => 31,
        // `row_share`: lane `ctrl & 0xF` of each row.
        0x150..=0x15F => row | usize::from(ctrl & 0xF),
        // `row_xmask`: lane `n ^ mask` of each row.
        0x160..=0x16F => row | (within ^ usize::from(ctrl & 0xF)),
        _ => return None,
    })
}

/// A DPP8 selector: eight 3-bit lane numbers, one per lane of a group of eight.
///
/// Lane `n` reads `(n & ~7) | sel[n & 7]`, so a group never crosses a row of
/// 16 and nothing here depends on the wave's width.
pub fn dpp8(sel: u32, lane: usize) -> usize {
    let shift = 3 * (lane & 7);
    (lane & !7) | (sel >> shift & 7) as usize
}

/// Which lanes a DPP's `row_mask`/`bank_mask` let it write.
///
/// `row_mask` has one bit per row of 16 (four of them in a wave64 wave) and
/// `bank_mask` one bit per bank of 4.
pub fn dpp_writes(row_mask: u8, bank_mask: u8, lane: usize) -> bool {
    row_mask >> (lane >> 4) & 1 != 0 && bank_mask >> (lane >> 2 & 3) & 1 != 0
}

/// The lane a `v_readlane_b32` reads: the index its SGPR holds.
///
/// Masked to the widest wave (64 lanes) rather than to a particular one: a
/// wave32 program's index is in 0-31 by construction, and an index of 32 or
/// more in a wave32 wave names no lane, which the manual leaves undefined.
pub fn readlane(index: u32) -> usize {
    (index & 63) as usize
}

/// The lowest lane `exec` selects: `v_readfirstlane_b32`'s source lane.
///
/// A lane index, not a word: shifting it would stop at 31 if it were read as a
/// dword, which is the mistake this function exists to keep out of a wave64
/// program whose low half is disabled.
pub fn first_active(exec: Mask) -> usize {
    exec.trailing_zeros().min(63) as usize
}

/// The lane `v_permlanex16_b32` reads at `lane`: the opposite row of 16 of its
/// 32-lane half (rows 0/1 and 2/3 of a wave64 wave swap), at the position the
/// lane's 4-bit selector names. `lo` holds the selectors of lanes 0-7 of a row,
/// `hi` those of lanes 8-15 (the instruction's two SGPR operands).
pub fn permlanex16(lo: u32, hi: u32, lane: usize) -> usize {
    let word = if lane & 8 == 0 { lo } else { hi };
    let nibble = (word >> (4 * (lane & 7))) & 15;
    ((lane ^ 16) & !15) | nibble as usize
}

/// What one lane of a DPP instruction's first source reads, with EXEC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DppRead {
    /// The source register of this lane.
    Lane(usize),
    /// Zero: an invalid source lane with `bound_ctrl` set (DPP16), or a
    /// disabled source lane without `fi` (DPP8).
    Zero,
    /// The lane is not written: the row/bank masks leave it out, or its source
    /// is invalid with `bound_ctrl` clear. The destination keeps its word.
    Keep,
}

/// Whether `ctrl` is a DPP16 control GFX10 (RDNA, RDNA2) defines.
///
/// `quad_perm`, `row_shl`/`row_shr`/`row_ror` 1-15, `row_mirror`,
/// `row_half_mirror`, `row_share` and `row_xmask`. GFX9's `wave_shl`/`wave_rol`/
/// `wave_shr`/`wave_ror` (0x130-0x13C) and `row_bcast15`/`row_bcast31`
/// (0x142, 0x143) are gone from the encoding (their work is `v_permlanex16_b32`
/// and `row_share`), and a `row_*` shift of 0 is not a control.
pub fn dpp16_is_gfx10(ctrl: u16) -> bool {
    matches!(ctrl, 0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x16F)
}

/// The word lane `lane` of a DPP16 source reads, under `exec`.
///
/// A source lane is *invalid* when a `row_shl`/`row_shr` takes it out of the
/// lane's row, or when it is disabled in EXEC and `fi` (fetch inactive) is
/// clear; with `fi` set a disabled lane's register is read as it stands. An
/// invalid source reads zero when `bound_ctrl` is set and leaves the lane
/// unwritten when it is clear (LLVM's `llvm.amdgcn.update.dpp`: "old" for
/// such lanes). The row and bank masks decide first: a lane they leave out is
/// never written. `None` for a control GFX10 does not define
/// ([`dpp16_is_gfx10`]).
pub fn dpp16_read(
    ctrl: u16,
    lane: usize,
    exec: Mask,
    row_mask: u8,
    bank_mask: u8,
    bound_ctrl: bool,
    fi: bool,
) -> Option<DppRead> {
    if !dpp16_is_gfx10(ctrl) {
        return None;
    }
    if !dpp_writes(row_mask, bank_mask, lane) {
        return Some(DppRead::Keep);
    }
    let valid = match dpp16(ctrl, lane, false) {
        Some(from) if exec >> from & 1 != 0 || fi => Some(from),
        _ => None,
    };
    Some(match (valid, bound_ctrl) {
        (Some(from), _) => DppRead::Lane(from),
        (None, true) => DppRead::Zero,
        (None, false) => DppRead::Keep,
    })
}

/// The word lane `lane` of a DPP8 source reads, under `exec`: the selected
/// lane of its group of eight, or zero when that lane is disabled and `fi` is
/// clear. DPP8 has no masks and no `bound_ctrl`: every lane is written.
pub fn dpp8_read(sel: u32, lane: usize, exec: Mask, fi: bool) -> DppRead {
    let from = dpp8(sel, lane);
    if exec >> from & 1 != 0 || fi { DppRead::Lane(from) } else { DppRead::Zero }
}
