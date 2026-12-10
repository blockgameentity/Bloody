//! A typed buffer access: the descriptor's data format, and the conversion
//! out of it.
//!
//! MTBUF's `format` field selects a per-channel conversion, and the register
//! file holds one dword per channel. The formats whose channels are whole
//! dwords need no conversion at all (a register holds the buffer's own bits),
//! which `memory.rs` handles as the plain dword access. The rest pack several
//! channels into fewer dwords — four bytes, two halves, or the 10-bit fields of
//! a packed colour — and each channel is extracted and scaled out of the dword
//! here.
//!
//! AMD names a format from its most significant component to its least, so
//! `10_10_10_2` puts R in the high bits and `2_10_10_10` puts A there. Both are
//! spelled out below as bit offsets of channel 0 (R), which is what a shader
//! reads as `x`; the two layouts are different and only an explicit offset
//! gets them right.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// How one channel is stored.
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

/// One channel: which dword of the value it is in, where in that dword, and
/// how it converts.
#[derive(Clone, Copy)]
struct Field {
    dword: u8,
    offset: u32,
    bits: u32,
    kind: Kind,
}

/// A data format whose channels share their dwords.
#[derive(Clone, Copy)]
pub(crate) struct Packed {
    fields: [Field; 4],
    count: u8,
    /// The dwords the whole value occupies, which is what the access reads.
    words: u8,
    /// Narrower than a dword: read the dword holding the element, shift it down.
    narrow: bool,
}

/// A field at `bit` of the value, counted from channel 0's least significant
/// bit across the value's dwords.
fn field(bit: u32, bits: u32, kind: Kind) -> Field {
    Field {
        dword: (bit / 32) as u8,
        offset: bit % 32,
        bits,
        kind,
    }
}

/// Four channels of `bits` each, laid end to end from bit 0.
fn even(bits: u32, kind: Kind) -> Packed {
    Packed {
        fields: [
            field(0, bits, kind),
            field(bits, bits, kind),
            field(bits * 2, bits, kind),
            field(bits * 3, bits, kind),
        ],
        count: 4,
        words: (bits * 4).div_ceil(32) as u8,
        narrow: false,
    }
}

/// One channel of `bits`, narrower than a dword.
fn single(bits: u32, kind: Kind) -> Packed {
    Packed {
        fields: [field(0, bits, kind); 4],
        count: 1,
        words: 1,
        narrow: true,
    }
}

/// Two channels of `bits` each: `16_16_*`.
fn pair(bits: u32, kind: Kind) -> Packed {
    Packed {
        fields: [
            field(0, bits, kind),
            field(bits, bits, kind),
            field(0, 0, kind),
            field(0, 0, kind),
        ],
        count: 2,
        words: 1,
        narrow: bits < 16,
    }
}

/// A 32-bit packed colour whose three 10-bit channels and 2-bit alpha are
/// laid out with `alpha_low` saying which end the alpha is at.
fn colour(alpha_low: bool, kind: Kind) -> Packed {
    // `10_10_10_2`: R is the most significant, so it starts at bit 2 and the
    // alpha is the low two bits. `2_10_10_10`: R starts at bit 0 and the alpha
    // is the top two bits.
    let base = if alpha_low { 2 } else { 0 };
    let alpha = if alpha_low { 0 } else { 30 };
    Packed {
        fields: [
            field(base, 10, kind),
            field(base + 10, 10, kind),
            field(base + 20, 10, kind),
            field(alpha, 2, kind),
        ],
        count: 4,
        words: 1,
        narrow: false,
    }
}

impl Packed {
    /// The format, when its channels are exactly convertible and it reads one
    /// or two dwords.
    ///
    /// A format is left out when its conversion is not stated here — the
    /// `USCALED`/`SSCALED` ones convert without scaling, `8_24_*` and `8_8_8`
    /// need a different stride — and the caller then refuses naming the
    /// format, so the tally keeps being a work list.
    pub(crate) fn of(format: u8) -> Option<Packed> {
        Some(match format {
            1 => single(8, Kind::Unorm),   // 8_UNORM
            2 => single(8, Kind::Snorm),   // 8_SNORM
            5 => single(8, Kind::Uint),    // 8_UINT
            6 => single(8, Kind::Sint),    // 8_SINT
            7 => single(16, Kind::Unorm),  // 16_UNORM
            8 => single(16, Kind::Snorm),  // 16_SNORM
            11 => single(16, Kind::Uint),  // 16_UINT
            12 => single(16, Kind::Sint),  // 16_SINT
            14 => pair(8, Kind::Unorm),    // 8_8_UNORM
            15 => pair(8, Kind::Snorm),    // 8_8_SNORM
            18 => pair(8, Kind::Uint),     // 8_8_UINT
            19 => pair(8, Kind::Sint),     // 8_8_SINT
            56 => even(8, Kind::Unorm),  // 8_8_8_8_UNORM
            57 => even(8, Kind::Snorm),  // 8_8_8_8_SNORM
            60 => even(8, Kind::Uint),   // 8_8_8_8_UINT
            61 => even(8, Kind::Sint),   // 8_8_8_8_SINT
            23 => pair(16, Kind::Unorm), // 16_16_UNORM
            24 => pair(16, Kind::Snorm), // 16_16_SNORM
            27 => pair(16, Kind::Uint),  // 16_16_UINT
            28 => pair(16, Kind::Sint),  // 16_16_SINT
            69 => even(16, Kind::Uint),  // 16_16_16_16_UINT
            70 => even(16, Kind::Sint),  // 16_16_16_16_SINT
            // `16_16_16_16_FLOAT` is half floats, which this emitter's f32
            // register model cannot hold without a real conversion, so it is
            // refused rather than read as integers.
            44 => colour(true, Kind::Unorm),  // 10_10_10_2_UNORM
            45 => colour(true, Kind::Snorm),  // 10_10_10_2_SNORM
            48 => colour(true, Kind::Uint),   // 10_10_10_2_UINT
            49 => colour(true, Kind::Sint),   // 10_10_10_2_SINT
            50 => colour(false, Kind::Unorm), // 2_10_10_10_UNORM
            51 => colour(false, Kind::Snorm), // 2_10_10_10_SNORM
            54 => colour(false, Kind::Uint),  // 2_10_10_10_UINT
            55 => colour(false, Kind::Sint),  // 2_10_10_10_SINT
            _ => return None,
        })
    }

    /// The channels this format holds.
    pub(crate) fn count(&self) -> u8 {
        self.count
    }

    /// The dwords the value occupies, so the caller reads that many.
    pub(crate) fn words(&self) -> u8 {
        self.words
    }

    pub(crate) fn narrow(&self) -> bool {
        self.narrow
    }

    /// The dwords holding the first `named` channels: an instruction naming
    /// fewer channels than the format has reads (and writes) only those.
    pub(crate) fn words_for(&self, named: u8) -> u8 {
        let last = named.min(self.count).max(1);
        self.fields[..usize::from(last)].iter().map(|f| f.dword + 1).max().unwrap_or(1).min(self.words)
    }
}

impl Emitter<'_> {
    /// Channel `k` of the dwords `raw`, as the register value a shader reads.
    ///
    /// Each kind is exact: `unorm` divides by the field's maximum, `snorm`
    /// sign-extends and divides by the signed maximum (clamped at -1, which is
    /// what the console does to -32768 and -512), and the integer kinds convert
    /// without scaling.
    pub(crate) fn packed_channel(
        &mut self,
        b: &mut Builder,
        raw: &[Id],
        packed: &Packed,
        k: u8,
    ) -> Id {
        let u32_ = self.types.u32_;
        let f32_ = self.types.f32_;
        let field = packed.fields[usize::from(k).min(3)];
        let source = raw.get(usize::from(field.dword)).copied().unwrap_or(raw[0]);
        let mask_bits = if field.bits >= 32 {
            !0u32
        } else {
            (1u32 << field.bits) - 1
        };
        let value = if field.offset == 0 {
            source
        } else {
            let by = b.constant_u32(field.offset);
            b.shift_right_logical(u32_, source, by)
        };
        let mask = b.constant_u32(mask_bits);
        let value = b.bitwise_and(u32_, value, mask);
        match field.kind {
            // Integer formats return the integer itself, not a float.
            Kind::Uint => value,
            Kind::Unorm => {
                let float = b.convert_u_to_f(f32_, value);
                // Divide by the field's maximum: 255, 1023 or 3.
                let divisor = b.constant_f32(mask_bits as f32);
                b.fdiv(f32_, float, divisor)
            }
            Kind::Sint => self.sign_extend(b, value, field.bits),
            Kind::Snorm => {
                let signed = self.sign_extend(b, value, field.bits);
                let float = b.convert_s_to_f(f32_, signed);
                // The console divides by the signed maximum (127, 32767, 511)
                // and clamps the one value that would exceed -1.
                let max = (1u32 << (field.bits - 1)) - 1;
                let divisor = b.constant_f32(max as f32);
                let scaled = b.fdiv(f32_, float, divisor);
                let minus_one = b.constant_f32(-1.0);
                let below = b.ford_less_than(self.types.bool_, scaled, minus_one);
                b.select(f32_, below, minus_one, scaled)
            }
        }
    }

    /// The value of a channel the instruction asks for and the format lacks:
    /// zero, and one for the fourth (`1.0` for a float or normalised format, `1`
    /// for an integer one).
    pub(crate) fn missing_channel(&mut self, b: &mut Builder, packed: &Packed, k: u8) -> Id {
        if k < 3 {
            return b.constant_u32(0);
        }
        match packed.fields[0].kind {
            Kind::Uint | Kind::Sint => b.constant_u32(1),
            Kind::Unorm | Kind::Snorm => b.constant_f32(1.0),
        }
    }

    /// `value`'s `bits`-wide field as a signed dword.
    pub(crate) fn sign_extend(&mut self, b: &mut Builder, value: Id, bits: u32) -> Id {
        let i32_ = self.types.i32_;
        let shift = b.constant_u32(32 - bits);
        let left = b.shift_left(i32_, value, shift);
        b.shift_right_arithmetic(i32_, left, shift)
    }
}
