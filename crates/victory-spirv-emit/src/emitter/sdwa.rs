//! Sub-dword addressing: the SDWA operand form.
//!
//! SDWA lets one VOP instruction narrow a source and place its result in part
//! of the destination dword. Both halves are pure bit moves, and the compiler
//! emits the encoding whenever it has it to hand, so a large share of a
//! title's VALU instructions carry one even when the selection is the whole
//! dword.
//!
//! * `src_sel` picks the source's field: 0-3 a byte, 4-5 a word, 6 the whole
//!   dword. `sext` (one bit per source) sign-extends the field to 32 bits.
//! * `dst_sel` says where the result's low field goes, and `dst_unused` what
//!   the rest of the dword holds: zeros, the field's sign, or the destination's
//!   previous contents.
//!
//! A selection the emitter cannot express is refused rather than guessed: a
//! wrong byte is a wrong picture with no error anywhere.

use victory_shader::gfx10::Valu;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// Which field of a dword a selector names: `(shift, bits)`.
fn field(sel: u8) -> Option<(u32, u32)> {
    match sel {
        0..=3 => Some((u32::from(sel) * 8, 8)),
        4 => Some((0, 16)),
        5 => Some((16, 16)),
        // 6 is the whole dword; 7 is reserved.
        6 => None,
        _ => None,
    }
}

/// Whether one operand is named twice with two different selections, which a
/// read of "the operand's bits" cannot express.
pub(crate) fn conflicting(v: &Valu) -> bool {
    let Some(sdwa) = v.sdwa else {
        return false;
    };
    for i in 0..v.src.len().min(2) {
        for j in i + 1..v.src.len().min(2) {
            if v.src[i] == v.src[j] {
                let (a, b) = (sdwa.src_sel[i], sdwa.src_sel[j]);
                let (sa, sb) = (sdwa.sext >> i & 1, sdwa.sext >> j & 1);
                if a != b || sa != sb {
                    return true;
                }
            }
        }
    }
    false
}

impl Emitter<'_> {
    /// The value an SDWA source contributes, given its whole dword.
    pub(crate) fn sdwa_source(
        &mut self,
        b: &mut Builder,
        raw: Id,
        sel: u8,
        sext: bool,
    ) -> Id {
        let Some((shift, bits)) = field(sel) else {
            return raw;
        };
        let u32_ = self.types.u32_;
        let value = if shift == 0 {
            raw
        } else {
            let by = b.constant_u32(shift);
            b.shift_right_logical(u32_, raw, by)
        };
        let mask = b.constant_u32(if bits >= 32 { !0 } else { (1u32 << bits) - 1 });
        let masked = b.bitwise_and(u32_, value, mask);
        if !sext {
            return masked;
        }
        self.sign_extend(b, masked, bits)
    }

    /// The destination dword an SDWA result fills, given the result's field.
    pub(crate) fn sdwa_destination(
        &mut self,
        b: &mut Builder,
        v: &Valu,
        previous: Option<Id>,
        value: Id,
    ) -> Id {
        let Some(sdwa) = v.sdwa else {
            return value;
        };
        let Some((shift, bits)) = field(sdwa.dst_sel) else {
            return value;
        };
        let u32_ = self.types.u32_;
        let mask = b.constant_u32((1u32 << bits) - 1);
        let kept = b.bitwise_and(u32_, value, mask);
        let placed = if shift == 0 {
            kept
        } else {
            let by = b.constant_u32(shift);
            b.shift_left(u32_, kept, by)
        };
        match sdwa.dst_unused {
            // 0: the bytes around the field are zero, which the shift and mask
            // already leave them.
            0 => placed,
            // 1: they hold the field's sign, so the field sign-extended to 32
            // bits and then moved into place.
            1 => {
                let widened = self.sign_extend(b, kept, bits);
                if shift == 0 {
                    widened
                } else {
                    let by = b.constant_u32(shift);
                    b.shift_left(u32_, widened, by)
                }
            }
            // 2: they keep what the destination held. A destination the IR has
            // no earlier value for was undefined, and zero is what the console
            // reads from a register with no writer.
            _ => {
                let Some(previous) = previous else {
                    return placed;
                };
                let widened = b.constant_u32((1u32 << bits) - 1);
                let in_place = b.constant_u32((((1u64 << bits) - 1) << shift) as u32);
                let _ = widened;
                let keep = b.bitwise_not(u32_, in_place);
                let old = b.bitwise_and(u32_, previous, keep);
                b.bitwise_or(u32_, old, placed)
            }
        }
    }

}
