//! Data-parallel primitives: a source permuted across the lanes of one wave.
//!
//! DPP16's control word names the permutation in a dozen shapes — a per-quad
//! 2-bit selection, a shift or rotate within a row of 16, a mirror, a share, an
//! xor — and every one of them is a *lane index*, which
//! `OpGroupNonUniformShuffle` takes directly. So the control's only job here is
//! to compute that index per lane.
//!
//! `row_mask` and `bank_mask` then say which lanes are written; a lane outside
//! them keeps the destination's previous contents, which is a select against
//! the old value rather than a skip, because the register file is per lane.
//!
//! DPP8 (eight 3-bit lane selectors) is the same instruction with a different
//! control, and is refused until a title needs it: its selector picks a lane
//! *byte* and there are two encodings in the wild.

use victory_shader::gfx10::Valu;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

/// The first lane of the wave, which is the subgroup `OpGroupNonUniform*`
/// operations take.
pub(crate) const SUBGROUP: u32 = 3;

/// Whether a DPP16 control word is one [`Emitter::dpp_index`] computes.
pub(crate) fn known(ctrl: u16) -> bool {
    matches!(
        ctrl,
        0x000..=0x0FF | 0x101..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x15F
            | 0x142 | 0x143 | 0x160..=0x16F
    )
}

impl Emitter<'_> {
    /// The lane each lane reads from, for a DPP16 control word.
    ///
    /// Every arm computes the source lane from the reading lane, so the result
    /// is one index per lane and the shuffle is a single instruction. `None`
    /// for a control this does not know, which refuses rather than guesses.
    pub(crate) fn dpp_index(
        &mut self,
        b: &mut Builder,
        ctrl: u16,
        bound_ctrl: bool,
        lane: Id,
    ) -> Option<Id> {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        // `lane_index` is an `i32` (the register file's type) and every index
        // here is a `u32`, so `OpSelect`'s objects match the type it is given.
        let lane = b.bitcast(u32_, lane);
        // `lane & 0x30`: which row of 16 the lane is in.
        let row_base = {
            let mask = b.constant_u32(0x30);
            b.bitwise_and(u32_, lane, mask)
        };
        let within = {
            let mask = b.constant_u32(0xF);
            b.bitwise_and(u32_, lane, mask)
        };
        let quad_within = {
            let mask = b.constant_u32(0x3);
            b.bitwise_and(u32_, lane, mask)
        };
        let quad_start = {
            let mask = b.constant_u32(!0x3u32);
            b.bitwise_and(u32_, lane, mask)
        };
        Some(match ctrl {
            // `quad_perm`: two bits per lane of the quad, lane 0's selection
            // in the low two.
            0x000..=0x0FF => {
                let sel = u32::from(ctrl & 0xFF);
                // Shift the whole byte down by the lane's position in the
                // quad: the variable shift is what makes one index per lane.
                let by = {
                    let two = b.constant_u32(2);
                    b.imul(u32_, quad_within, two)
                };
                let byte = b.constant_u32(sel);
                let shifted = b.shift_right_logical(u32_, byte, by);
                let three = b.constant_u32(3);
                let picked = b.bitwise_and(u32_, shifted, three);
                b.bitwise_or(u32_, quad_start, picked)
            }
            // `row_shl`: read from `step` lanes further along the row. A lane
            // whose source would leave the row is the one the caller's write
            // mask drops (with `bound_ctrl` clear) or zeroes (`bound_ctrl`
            // set, the index is the row's last lane and the caller zeroes
            // the read), so the index here is clamped into the row: `lane`
            // when clear, the row's lane 15 when set.
            0x101..=0x10F => {
                // `lane + step`, and a lane whose source would leave the row
                // falls back rather than reading the lane of the *next* row it
                // would have reached (`row_base + lane + step` counted the
                // row twice and was off by a row above lane 15).
                let step_count = u32::from(ctrl & 0xF);
                let step = b.constant_u32(step_count);
                let moved = b.iadd(u32_, lane, step);
                let row_end = b.constant_u32(0x10 - step_count.min(15));
                let past = b.uge(bool_, within, row_end);
                let clamped = if bound_ctrl {
                    let fifteen = b.constant_u32(15);
                    b.bitwise_or(u32_, row_base, fifteen)
                } else {
                    lane
                };
                b.select(u32_, past, clamped, moved)
            }
            // `row_shr`: the same, backwards — never `lane - step`, which read
            // the row *below* when the source left this one. The row's lane 0
            // is the clamped source when bound and the caller zeroes it.
            0x111..=0x11F => {
                let step_count = u32::from(ctrl & 0xF);
                let step = b.constant_u32(step_count);
                let moved = b.isub(u32_, lane, step);
                let before = b.ult(bool_, within, step);
                let clamped = if bound_ctrl { row_base } else { lane };
                b.select(u32_, before, clamped, moved)
            }
            // `row_ror`: right within the row, wrapping to its start.
            0x121..=0x12F => {
                let step = b.constant_u32(u32::from(ctrl & 0xF));
                let shifted = b.isub(u32_, within, step);
                let mask = b.constant_u32(0xF);
                let wrapped = b.bitwise_and(u32_, shifted, mask);
                b.bitwise_or(u32_, row_base, wrapped)
            }
            // `row_mirror`: the row reversed.
            0x140 => {
                let fifteen = b.constant_u32(15);
                let reversed = b.isub(u32_, fifteen, within);
                b.bitwise_or(u32_, row_base, reversed)
            }
            // `row_bcast15`: lane 15 of each row, so a wave64 wave's four
            // rows read lanes 15, 31, 47 and 63.
            0x142 => {
                let fifteen = b.constant_u32(15);
                b.bitwise_or(u32_, row_base, fifteen)
            }
            // `row_bcast31`: lane 31 of the wave, which in a wave64 wave is
            // the last lane of the low half and not a row's end.
            0x143 if !self.ir.wave64 && self.host_lanes > 32 => {
                let end = b.constant_u32(31);
                b.bitwise_or(u32_, lane, end)
            }
            0x143 => b.constant_u32(31),
            // `row_half_mirror`: each half of the row reversed in place.
            0x141 => {
                let half = {
                    let mask = b.constant_u32(8);
                    b.bitwise_and(u32_, lane, mask)
                };
                let row_half = b.bitwise_or(u32_, row_base, half);
                let seven = b.constant_u32(7);
                let low = b.bitwise_and(u32_, lane, seven);
                let reversed = b.isub(u32_, seven, low);
                b.bitwise_or(u32_, row_half, reversed)
            }
            // `row_share`: every lane reads the same lane of its row.
            0x150..=0x15F => {
                let shared = b.constant_u32(u32::from(ctrl & 0xF));
                b.bitwise_or(u32_, row_base, shared)
            }
            // `row_xmask`: lane `n` reads lane `n ^ mask` of the row.
            0x160..=0x16F => {
                let mask = b.constant_u32(u32::from(ctrl & 0xF));
                let xored = b.bitwise_xor(u32_, within, mask);
                b.bitwise_or(u32_, row_base, xored)
            }
            _ => return None,
        })
    }

    /// The lane each lane reads from, for a DPP8 selector.
    ///
    /// `sel` holds eight 3-bit lane numbers, one per lane of a group of eight:
    /// lane `n` reads `(n & ~7) | sel[n & 7]`. A group is a whole row of 8, so
    /// a DPP8 never crosses one.
    pub(crate) fn dpp8_index(&mut self, b: &mut Builder, sel: u32, lane: Id) -> Id {
        let u32_ = self.types.u32_;
        let three = b.constant_u32(3);
        // The lane's position inside its group of eight, times three.
        let within = {
            let mask = b.constant_u32(0x7);
            b.bitwise_and(u32_, lane, mask)
        };
        let by = b.imul(u32_, within, three);
        let selectors = b.constant_u32(sel);
        let shifted = b.shift_right_logical(u32_, selectors, by);
        let seven = b.constant_u32(0x7);
        let picked = b.bitwise_and(u32_, shifted, seven);
        let base = {
            let mask = b.constant_u32(!0x7u32);
            b.bitwise_and(u32_, lane, mask)
        };
        b.bitwise_or(u32_, base, picked)
    }

    /// The lanes whose `row_shl`/`row_shr` source leaves the row, for a
    /// control that has one, or `None` for every control that always writes.
    ///
    /// The manual's DPP16 table bounds such a source to the row — the row's
    /// last lane for a shift left, its first for a shift right — and gives
    /// that lane **zero** data when `bound_ctrl` is set. With `bound_ctrl`
    /// clear the lane is not written at all. Both are this one predicate.
    pub(crate) fn dpp_bounded(&mut self, b: &mut Builder, ctrl: u16, lane: Id) -> Option<Id> {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let lane = b.bitcast(u32_, lane);
        let within = {
            let mask = b.constant_u32(0xF);
            b.bitwise_and(u32_, lane, mask)
        };
        match ctrl {
            0x101..=0x10F => {
                let step_count = u32::from(ctrl & 0xF);
                let row_end = b.constant_u32(0x10 - step_count.min(15));
                Some(b.uge(bool_, within, row_end))
            }
            0x111..=0x11F => {
                let step = b.constant_u32(u32::from(ctrl & 0xF));
                Some(b.ult(bool_, within, step))
            }
            _ => None,
        }
    }

    /// The word a DPP16 leaves in this lane: what the permutation read, zero
    /// in a lane `bound_ctrl` bounds out of the row, and the destination's old
    /// word in every lane the row/bank masks do not write.
    ///
    /// A lane is a register-file entry of its own, so "does not write" is a
    /// select against the old value. The row mask follows the console lane,
    /// while the shuffle uses a physical lane inside its host subgroup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dpp_write(
        &mut self,
        b: &mut Builder,
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        inst: &Inst,
        dst: Reg,
        result: Id,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        if self.dpp_writes_all(ctrl, row_mask, bank_mask, bound_ctrl) {
            return Ok(result);
        }
        let lane = self.lane_index(b)?;
        // Row masks are guest-relative, unlike the physical shuffle index.
        let row_lane = if self.split_wave() || self.packed_wave32() {
            self.console_lane(b).unwrap_or(lane)
        } else {
            lane
        };
        let mut writes = self.dpp_writes(b, row_mask, bank_mask, row_lane);
        if !bound_ctrl && let Some(bounded) = self.dpp_bounded(b, ctrl, lane) {
            let written = b.logical_not(bool_, bounded);
            writes = b.logical_and(bool_, writes, written);
        }
        let Some(old) = inst.read(dst).and_then(|value| self.load_i32(b, value)) else {
            return Ok(result);
        };
        Ok(b.select(i32_, writes, result, old))
    }

    /// Whether `lane` is one the control's masks let a DPP write.
    pub(crate) fn dpp_writes(
        &mut self,
        b: &mut Builder,
        row_mask: u8,
        bank_mask: u8,
        lane: Id,
    ) -> Id {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let lane = b.bitcast(u32_, lane);
        let one = b.constant_u32(1);
        // `row_mask` bit `lane >> 4`.
        let row_at = {
            let four = b.constant_u32(4);
            b.shift_right_logical(u32_, lane, four)
        };
        let row_bits = b.constant_u32(u32::from(row_mask));
        let row_bit = b.shift_right_logical(u32_, row_bits, row_at);
        let row_bit = b.bitwise_and(u32_, row_bit, one);
        let zero = b.constant_u32(0);
        let row_write = b.inotequal(bool_, row_bit, zero);
        // `bank_mask` bit `(lane >> 2) & 3`.
        let two = b.constant_u32(2);
        let bank_at = b.shift_right_logical(u32_, lane, two);
        let three = b.constant_u32(3);
        let bank_at = b.bitwise_and(u32_, bank_at, three);
        let bank_bits = b.constant_u32(u32::from(bank_mask));
        let bank_bit = b.shift_right_logical(u32_, bank_bits, bank_at);
        let bank_bit = b.bitwise_and(u32_, bank_bit, one);
        let bank_write = b.inotequal(bool_, bank_bit, zero);
        b.logical_and(bool_, row_write, bank_write)
    }

    /// `v_permlanex16_b32`: permute `src0` from the opposite 16-lane half of
    /// each 32-lane pair using 4-bit lane selectors from `src1` (lanes 0..7)
    /// and `src2` (lanes 8..15).
    pub(crate) fn permlanex16(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let value = self.src_bits(b, inst, v, 0);
        let src1_raw = self.src_bits(b, inst, v, 1);
        let src2_raw = self.src_bits(b, inst, v, 2);
        let lane_raw = self.lane_index(b)?;
        let src1 = b.bitcast(u32_, src1_raw);
        let src2 = b.bitcast(u32_, src2_raw);
        let lane = b.bitcast(u32_, lane_raw);
        let zero = b.constant_u32(0);
        let four = b.constant_u32(4);
        let seven = b.constant_u32(7);
        let eight = b.constant_u32(8);
        let fifteen = b.constant_u32(15);
        let sixteen = b.constant_u32(16);
        let hi_mask = b.constant_u32(!0xFu32);
        let half_tag = b.bitwise_and(u32_, lane, eight);
        let low_half = b.iequal(bool_, half_tag, zero);
        let word = b.select(u32_, low_half, src1, src2);
        let within_8 = b.bitwise_and(u32_, lane, seven);
        let shift = b.imul(u32_, within_8, four);
        let shifted = b.shift_right_logical(u32_, word, shift);
        let nibble = b.bitwise_and(u32_, shifted, fifteen);
        let flipped = b.bitwise_xor(u32_, lane, sixteen);
        let opp_base = b.bitwise_and(u32_, flipped, hi_mask);
        let index = b.bitwise_or(u32_, opp_base, nibble);
        let group = b.constant_u32(SUBGROUP);
        Ok(b.group_shuffle(i32_, group, value, index))
    }
}
