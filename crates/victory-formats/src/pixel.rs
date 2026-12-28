//! The three packing questions a port of a console pixel format gets wrong
//! (PLAN §24 R6): what R11G11B10_FLOAT packs, what R9G9B9E5_SHAREDEXP means
//! by `1.0`, and what an sRGB *view* does to a UNORM format's bytes.
//!
//! [`crate::range_probe`] classifies the same DXGI numbers, and `victory-gpu`
//! decoded them inline, so these rules lived only in a decoder on the far side
//! of the Vulkan seam: nothing portable pinned them and nothing pinned them
//! against a plausible wrong reading. Decoding here is exact, because every
//! value either packed format holds is an `f32`; encoding rounds.

/// The largest finite channel of R11G11B10's 11-bit red and green: exponent
/// field 30, mantissa all ones.
pub const R11G11B10_MAX_11: f32 = 65_024.0;

/// The largest finite channel of R11G11B10's 10-bit blue (and of a 10-bit
/// exponent-30 field): one quarter less range in the last step, 31/32 of 2^15.
pub const R11G11B10_MAX_10: f32 = 64_512.0;

/// The smallest positive 11-bit channel: one step of a subnormal, 2^-20. Not
/// 2^-24: the step is `2^-14 / 2^mantissa`, and this format has 6 mantissa bits.
pub const R11G11B10_TINY_11: f32 = 9.536_743e-7;

/// The smallest positive 10-bit channel: 2^-19, its three fewer mantissa bits
/// below the same 2^-14 floor.
pub const R11G11B10_TINY_10: f32 = 1.907_348_6e-6;

/// R9G9B9E5's largest finite value (exponent field 30, mantissa 511):
/// `511 * 2^(30 - 24)`. There is no sign bit in either packed format.
pub const R9G9B9E5_MAX: f32 = 32_704.0;

/// The smallest positive R9G9B9E5 value: one step at exponent field 0, 2^-24.
pub const R9G9B9E5_TINY: f32 = 5.960_464_5e-8;

/// The canonical R9G9B9E5 encoding of `1.0`: exponent field 16 and the largest
/// mantissa (256) that still fits 9 bits. Deliberately not `0x3c00`, which is
/// `1.0` only as an IEEE half.
pub const R9G9B9E5_ONE: u32 = 0x8402_0100;

/// Exact `2^exp` for `-126 <= exp <= 127` as an `f32` without calling `powi`.
#[inline]
fn pow2_f32(exp: i32) -> f32 {
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// One channel of a float packed as `1.mantissa * 2^(exp - 15)`, `mantissa`
/// bits wide, unsigned: the shape both packed formats share, one exponent per
/// channel in R11G11B10 and one per texel in R9G9B9E5.
#[inline]
fn small_float(bits: u32, mantissa_bits: u32) -> f32 {
    let unit = (1u32 << mantissa_bits) as f32;
    let exp = (bits >> mantissa_bits) & 0x1f;
    let man = (bits & ((1 << mantissa_bits) - 1)) as f32;
    match exp {
        0 => man / unit * pow2_f32(-14),
        31 => f32::INFINITY,
        e => (1.0 + man / unit) * pow2_f32(e as i32 - 15),
    }
}

/// The inverse, saturating: a negative value and a NaN are the smallest
/// encodable value (this format has no sign bit and no NaN), an infinity or
/// anything past the largest finite one is exponent field 31, mantissa 0.
#[inline]
fn encode_small(value: f32, mantissa_bits: u32) -> u32 {
    let max_man = (1u32 << mantissa_bits) - 1;
    if !value.is_nan() && value.is_infinite() && value > 0.0 {
        return 31 << mantissa_bits;
    }
    if value.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0;
    }
    if value < pow2_f32(-14) {
        let step = pow2_f32(14 + mantissa_bits as i32);
        return (value * step).round().min(max_man as f32) as u32;
    }
    let mut e = -15i32;
    while e < 15 && value >= pow2_f32(e + 1) {
        e += 1;
    }
    let field = (e + 15) as u32;
    let m = ((value / pow2_f32(e) - 1.0) * (max_man + 1) as f32).round();
    if m > max_man as f32 {
        // Rounds up into the next exponent; field 30 is the last one, so
        // anything beyond it saturates at the largest finite value.
        if field >= 30 {
            30 << mantissa_bits | max_man
        } else {
            (field + 1) << mantissa_bits
        }
    } else {
        field << mantissa_bits | m as u32
    }
}

/// R11G11B10_FLOAT as three numbers: 11 bits of red, 11 of green, 10 of blue,
/// each unsigned with its own 5-bit exponent.
#[inline]
pub fn r11g11b10(packed: u32) -> [f32; 3] {
    [
        small_float(packed & 0x7ff, 6),
        small_float(packed >> 11 & 0x7ff, 6),
        small_float(packed >> 22, 5),
    ]
}

/// The encoding of three numbers as R11G11B10_FLOAT.
#[inline]
pub fn pack_r11g11b10(rgb: [f32; 3]) -> u32 {
    encode_small(rgb[0], 6) | encode_small(rgb[1], 6) << 11 | encode_small(rgb[2], 5) << 22
}

/// R9G9B9E5_SHAREDEXP as three numbers: three 9-bit mantissas with one 5-bit
/// exponent for the whole texel, `mantissa * 2^(field - 24)`. No sign bit, no
/// NaN, no infinity: the field is a scale, not a float's exponent.
#[inline]
pub fn r9g9b9e5(packed: u32) -> [f32; 3] {
    let scale = pow2_f32((packed >> 27) as i32 - 24);
    [
        (packed & 0x1ff) as f32 * scale,
        (packed >> 9 & 0x1ff) as f32 * scale,
        (packed >> 18 & 0x1ff) as f32 * scale,
    ]
}

/// The canonical encoding of three numbers as R9G9B9E5_SHAREDEXP: the smallest
/// exponent field whose largest mantissa still fills 9 bits, so a channel far
/// below the brightest one loses its bits — that is what sharing costs.
#[inline]
pub fn pack_r9g9b9e5(rgb: [f32; 3]) -> u32 {
    let brightest = rgb
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max);
    if brightest.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0;
    }
    let mut field = 0u32;
    while field < 30 && brightest * pow2_f32(24 - field as i32) > 511.0 {
        field += 1;
    }
    let scale = pow2_f32(24 - field as i32);
    let quantise = |v: f32| (v * scale).round().clamp(0.0, 511.0) as u32;
    field << 27 | quantise(rgb[0]) | quantise(rgb[1]) << 9 | quantise(rgb[2]) << 18
}

/// An 8-bit UNORM byte as the linear value the format names.
#[inline]
pub fn unorm8(byte: u8) -> f32 {
    f32::from(byte) / 255.0
}

/// The linear value an 8-bit *sRGB* view of those same bytes reads: the stored
/// byte is display-encoded, so it is decoded on the way out.
#[inline]
pub fn srgb8_decode(byte: u8) -> f32 {
    let v = unorm8(byte);
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A linear value written through an 8-bit sRGB view: encoded exactly once,
/// then quantised (saturating, so `1.0` is 255 and `-0.0` is 0).
#[inline]
pub fn srgb8_encode(linear: f32) -> u8 {
    let v = if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range_probe::Reduction;

    #[test]
    /// Catches a port that reads the three channels as equal-width fields
    /// (11/11/11 or 10/10/10), or that lets blue reach red's last step: the
    /// largest finite blue is 64,512, half a step below red's 65,024.
    fn r11g11b10_packs_eleven_eleven_and_ten_bits() {
        assert_eq!(pack_r11g11b10([R11G11B10_MAX_11, 0.0, 0.0]), 1983);
        assert_eq!(pack_r11g11b10([0.0, R11G11B10_MAX_11, 0.0]), 1983 << 11);
        assert_eq!(pack_r11g11b10([0.0, 0.0, R11G11B10_MAX_10]), 991 << 22);
        assert_eq!(r11g11b10(1983)[0], R11G11B10_MAX_11);
        assert_eq!(r11g11b10(991 << 22)[2], R11G11B10_MAX_10);
        // The 10-bit slot saturates rather than gaining an 11th bit.
        assert_eq!(pack_r11g11b10([0.0, 0.0, 65_024.0]), 991 << 22);
        assert!(r11g11b10(pack_r11g11b10([0.0, 0.0, 65_024.0]))[2] < R11G11B10_MAX_11);
    }

    #[test]
    /// Catches a port that shares one exponent across R11G11B10's channels,
    /// the way R9G9B9E5 really does: one channel going infinite must leave the
    /// others untouched, and 1.0 must sit at exponent field 15 in each slot,
    /// not at whatever field R9G9B9E5 would pick for the texel.
    fn r11g11b10_gives_each_channel_its_own_exponent() {
        let blue_only_infinite = r11g11b10((31 << 5) << 22);
        assert_eq!(blue_only_infinite[0], 0.0);
        assert_eq!(blue_only_infinite[1], 0.0);
        assert!(blue_only_infinite[2].is_infinite());
        // Red at 1.0 and blue at 1.0 are 0x3c0 and 0x1e0 in their own slots.
        assert_eq!(pack_r11g11b10([1.0, 0.0, 0.0]), 0x3c0);
        assert_eq!(pack_r11g11b10([0.0, 0.0, 1.0]), 480 << 22);
        assert_eq!(r11g11b10(pack_r11g11b10([1.0, 2.0, 0.5])), [1.0, 2.0, 0.5]);
    }

    #[test]
    /// Catches a port that copies IEEE half's tables (14-bit exponent bias and
    /// a 2^-24 subnormal step): here the bias is 15, the smallest step is
    /// 2^-20 in 11 bits and 2^-19 in 10, and a negative or `-0.0` value has no
    /// sign bit to land in.
    fn r11g11b10_boundaries_are_not_half_float_ones() {
        assert_eq!(r11g11b10(0), [0.0; 3]);
        assert_eq!(pack_r11g11b10([0.0, -0.0, -1.0]), 0);
        assert!(r11g11b10(pack_r11g11b10([-0.0, 0.0, 0.0]))[0].is_sign_positive());
        assert_eq!(r11g11b10(1)[0], R11G11B10_TINY_11);
        assert_eq!(r11g11b10(1 << 22)[2], R11G11B10_TINY_10);
        assert_eq!(R11G11B10_TINY_11, 2f32.powi(-20));
        assert_eq!(R11G11B10_TINY_10, 2f32.powi(-19));
        assert_eq!(pack_r11g11b10([R11G11B10_TINY_11, 0.0, 0.0]), 1);
        assert_eq!(pack_r11g11b10([f32::INFINITY, 0.0, 0.0]), 31 << 6);
        assert_eq!(pack_r11g11b10([f32::NAN, 0.0, 0.0]), 0);
        assert_eq!(
            pack_r11g11b10([R11G11B10_MAX_11, R11G11B10_MAX_11, R11G11B10_MAX_10]),
            1983 | 1983 << 11 | 991 << 22
        );
    }

    #[test]
    /// Catches the port that reads an R9G9B9E5 texel as an IEEE half: `1.0`
    /// is not `0x3c00` (which here decodes to 30 * 2^-24, a few millionths),
    /// and one texel has many encodings because the exponent field is a free
    /// scale, not a float's exponent.
    fn one_is_not_0x3c00_in_r9g9b9e5() {
        assert!((r9g9b9e5(0x3c00)[1] - 30.0 * 5.960_464_5e-8).abs() < 1e-12);
        assert!(r9g9b9e5(0x3c00)[1] < 2e-6);
        assert_eq!(pack_r9g9b9e5([1.0; 3]), R9G9B9E5_ONE);
        assert_eq!(r9g9b9e5(R9G9B9E5_ONE), [1.0; 3]);
        // A second, non-canonical encoding of the same value: field 24 with
        // mantissa 1. Both are 1.0, neither is a half.
        assert_eq!(r9g9b9e5(0xC000_0001), [1.0, 0.0, 0.0]);
        assert_ne!(R9G9B9E5_ONE, 0x3c00);
        assert_eq!(
            Reduction::of(67).expect("R9G9B9E5").geometry.bits,
            &[9, 9, 9, 5]
        );
    }

    #[test]
    /// Catches the port that gives each channel its own exponent while
    /// decoding R9G9B9E5: 0.001 beside a 1.0 quantises to zero here, and the
    /// boundaries are the packed ones (2^-24 below, 32,704 above), not half's.
    fn r9g9b9e5_shares_one_exponent_and_loses_the_smaller_channels() {
        assert_eq!(r9g9b9e5(0), [0.0; 3]);
        assert_eq!(r9g9b9e5(1), [R9G9B9E5_TINY, 0.0, 0.0]);
        assert_eq!(R9G9B9E5_TINY, 2f32.powi(-24));
        assert_eq!(
            r9g9b9e5(30 << 27 | 511 | 511 << 9 | 511 << 18),
            [R9G9B9E5_MAX; 3]
        );
        assert_eq!(
            r9g9b9e5(pack_r9g9b9e5([R9G9B9E5_MAX; 3])),
            [R9G9B9E5_MAX; 3]
        );
        // The shared scale is the brightest channel's: 1.0 sets it and the
        // 0.001 beside it has no bits left, where a per-channel exponent
        // would have kept it.
        assert_eq!(r9g9b9e5(pack_r9g9b9e5([1.0, 0.001, 0.0])), [1.0, 0.0, 0.0]);
        assert_eq!(pack_r9g9b9e5([0.0, -0.0, -1.0]), 0);
        assert!(r9g9b9e5(pack_r9g9b9e5([-0.0, 0.0, 0.0]))[0].is_sign_positive());
    }

    #[test]
    /// Catches the port that names sRGB as a numeric class and then reads its
    /// bytes as the linear value: the same byte is 0.5020 as UNORM and 0.2159
    /// through the sRGB view, and only the view's bytes are encoded.
    fn an_srgb_view_of_a_unorm_format_reads_a_different_value() {
        assert!((unorm8(128) - 0.501_960_8).abs() < 1e-7);
        assert!((srgb8_decode(128) - 0.215_860_5).abs() < 1e-7);
        assert!((srgb8_decode(128) - unorm8(128)).abs() > 0.28);
        let linear = Reduction::of(28).expect("R8G8B8A8_UNORM");
        let srgb = Reduction::of(29).expect("R8G8B8A8_UNORM_SRGB");
        // The bytes and the numeric class are the same; the encoding is not.
        assert_eq!(linear.numeric, srgb.numeric);
        assert_eq!(linear.geometry.bytes, srgb.geometry.bytes);
        assert!(!linear.is_srgb() && srgb.is_srgb());
        assert_eq!(Reduction::name_of(29), "R8G8B8A8_UNORM_SRGB");
    }

    #[test]
    /// Catches the port that encodes on write *and* again on read: a byte
    /// written through the view comes back as the linear value it stood for
    /// (128 -> 0.2159 -> 128), while encoding the stored byte's own UNORM
    /// value a second time gives 188 — a visibly washed-out picture.
    fn a_write_through_an_srgb_view_encodes_once() {
        assert_eq!(srgb8_encode(srgb8_decode(128)), 128);
        assert_eq!(srgb8_encode(unorm8(128)), 188);
        assert_ne!(srgb8_encode(unorm8(128)), 128);
        for byte in 0..=255u8 {
            assert_eq!(srgb8_encode(srgb8_decode(byte)), byte, "byte {byte}");
        }
    }

    #[test]
    /// Catches a port whose ends drift: both views must agree at 0 and at
    /// full scale, and `-0.0` must write as 0 rather than underflowing a
    /// signed clamp or wrapping round to 255.
    fn srgb_boundaries_keep_their_ends() {
        assert_eq!(srgb8_decode(0), 0.0);
        assert!(srgb8_decode(0).is_sign_positive());
        assert!((srgb8_decode(255) - 1.0).abs() < 1e-9);
        assert_eq!(unorm8(255), 1.0);
        assert!((srgb8_decode(1) - 0.000_303_5).abs() < 1e-6);
        assert_eq!(srgb8_encode(0.0), 0);
        assert_eq!(srgb8_encode(-0.0), 0);
        assert_eq!(srgb8_encode(-1.0), 0);
        assert_eq!(srgb8_encode(1.0), 255);
        assert_eq!(srgb8_encode(2.0), 255);
        assert_eq!(srgb8_encode(f32::NAN), 0);
    }
}
