//! A typed buffer access: the descriptor's data format, and the conversion
//! out of it.
//!
//! MTBUF's `format` field selects a per-channel conversion, and the register
//! file holds one dword per channel. The formats whose channels are whole
//! dwords need no conversion at all (a register holds the buffer's own bits),
//! which `memory.rs` handles as the plain dword access. The rest pack several
//! channels into one dword — four bytes, two halves, or the 10-bit fields of a
//! packed colour — and each channel is extracted and scaled out of the dword
//! here, because only formats those can be stated exactly are worth
//! translating: an approximation would be a wrong picture with no error.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// How one channel of a data format is stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Unsigned, scaled to `0.0..=1.0`.
    Unorm,
    /// Signed, scaled to `-1.0..=1.0`.
    Snorm,
    /// Unsigned, converted to a float unchanged.
    Uint,
    /// Signed, converted to a float unchanged.
    Sint,
}

/// One channel: where it sits in the dword and how it converts.
#[derive(Clone, Copy)]
struct Field {
    offset: u32,
    bits: u32,
    kind: Kind,
}

/// A data format whose channels share one dword.
#[derive(Clone, Copy)]
pub(crate) struct Packed {
    fields: [Field; 4],
    count: u8,
}

impl Packed {
    /// The format, when its channels fit in one dword and every one of them
    /// converts to something a register can hold exactly.
    pub(crate) fn of(format: u8) -> Option<Packed> {
        let field = |offset: u32, bits: u32, kind: Kind| Field { offset, bits, kind };
        let four_bytes = |kind: Kind| Packed {
            fields: [
                field(0, 8, kind),
                field(8, 8, kind),
                field(16, 8, kind),
                field(24, 8, kind),
            ],
            count: 4,
        };
        let two_halves = |kind: Kind| Packed {
            fields: [field(0, 16, kind), field(16, 16, kind), field(0, 0, kind), field(0, 0, kind)],
            count: 2,
        };
        // The console names a packed colour from its most significant field to
        // its least, so `2_10_10_10` is a 2-bit alpha above three 10-bit
        // channels and `10_10_10_2` the other way round. In both, channel 0 is
        // the *low* bits, which is the layout DXGI gives R10G10B10A2 and the
        // one the title reads back as `x`.
        let packed_colour = |wide_bits: [u32; 3], narrow: u32, kind: Kind| Packed {
            fields: [
                field(0, wide_bits[0], kind),
                field(wide_bits[0], wide_bits[1], kind),
                field(wide_bits[0] + wide_bits[1], wide_bits[2], kind),
                field(wide_bits[0] + wide_bits[1] + wide_bits[2], narrow, kind),
            ],
            count: 4,
        };
        Some(match format {
            56 => four_bytes(Kind::Unorm),       // 8_8_8_8_UNORM
            57 => four_bytes(Kind::Snorm),       // 8_8_8_8_SNORM
            60 => four_bytes(Kind::Uint),        // 8_8_8_8_UINT
            61 => four_bytes(Kind::Sint),        // 8_8_8_8_SINT
            23 => two_halves(Kind::Unorm),       // 16_16_UNORM
            24 => two_halves(Kind::Snorm),       // 16_16_SNORM
            27 => two_halves(Kind::Uint),        // 16_16_UINT
            28 => two_halves(Kind::Sint),        // 16_16_SINT
            50 => packed_colour([10, 10, 10], 2, Kind::Unorm), // 2_10_10_10_UNORM
            51 => packed_colour([10, 10, 10], 2, Kind::Snorm), // 2_10_10_10_SNORM
            54 => packed_colour([10, 10, 10], 2, Kind::Uint),  // 2_10_10_10_UINT
            55 => packed_colour([10, 10, 10], 2, Kind::Sint),  // 2_10_10_10_SINT
            44 => packed_colour([10, 10, 10], 2, Kind::Unorm), // 10_10_10_2_UNORM
            45 => packed_colour([10, 10, 10], 2, Kind::Snorm), // 10_10_10_2_SNORM
            48 => packed_colour([10, 10, 10], 2, Kind::Uint),  // 10_10_10_2_UINT
            49 => packed_colour([10, 10, 10], 2, Kind::Sint),  // 10_10_10_2_SINT
            _ => return None,
        })
    }

    /// The channels this format holds in the dword.
    pub(crate) fn count(&self) -> u8 {
        self.count
    }
}

impl Emitter<'_> {
    /// Channel `k` of the dword `raw`, as the register value the shader reads.
    ///
    /// Each kind is exact: `unorm` divides by the field's maximum, `snorm`
    /// sign-extends and divides by the signed maximum (clamped at -1, which is
    /// what the console does to -32768/-512), and the integer kinds convert
    /// without scaling.
    pub(crate) fn packed_channel(
        &mut self,
        b: &mut Builder,
        raw: Id,
        packed: &Packed,
        k: u8,
    ) -> Id {
        let u32_ = self.types.u32_;
        let f32_ = self.types.f32_;
        let field = packed.fields[usize::from(k).min(3)];
        let mask_bits = if field.bits >= 32 { !0u32 } else { (1u32 << field.bits) - 1 };
        let raw = b.bitcast(u32_, raw);
        let shifted = if field.offset == 0 {
            raw
        } else {
            let by = b.constant_u32(field.offset);
            b.shift_right_logical(u32_, raw, by)
        };
        let mask = b.constant_u32(mask_bits);
        let value = b.bitwise_and(u32_, shifted, mask);
        match field.kind {
            Kind::Uint => b.convert_u_to_f(f32_, value),
            Kind::Unorm => {
                let float = b.convert_u_to_f(f32_, value);
                // Divide by the field's maximum: 255, 1023 or 3.
                let divisor = b.constant_f32(mask_bits as f32);
                b.fdiv(f32_, float, divisor)
            }
            Kind::Sint => {
                let signed = sign_extend(self, b, value, field.bits);
                b.convert_s_to_f(f32_, signed)
            }
            Kind::Snorm => {
                let signed = sign_extend(self, b, value, field.bits);
                let float = b.convert_s_to_f(f32_, signed);
                // The console divides by the signed maximum (127, 32767, 511)
                // and clamps the one value that would exceed -1.
                let max = (1i64 << (field.bits - 1)) - 1;
                let divisor = b.constant_f32(max as f32);
                let scaled = b.fdiv(f32_, float, divisor);
                let minus_one = b.constant_f32(-1.0);
                let below = b.ford_less_than(self.types.bool_, scaled, minus_one);
                b.select(f32_, below, minus_one, scaled)
            }
        }
    }
}

/// `value`'s `bits`-wide field as a signed dword.
fn sign_extend(emitter: &mut Emitter<'_>, b: &mut Builder, value: Id, bits: u32) -> Id {
    let i32_ = emitter.types.i32_;
    let shift = b.constant_u32(32 - bits);
    let left = b.shift_left(i32_, value, shift);
    b.shift_right_arithmetic(i32_, left, shift)
}
