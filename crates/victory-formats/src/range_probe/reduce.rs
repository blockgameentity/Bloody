//! The CPU half of the probe (PLAN §24 R4): one format's host-readable bytes
//! reduced per channel to a min, a max, a NaN count and an infinity count,
//! where the format's class decides what those numbers mean. [`probe`] is the
//! one call a harness makes on a readback; [`Probe::stats`] is the row a
//! report prints.
//!
//! By class: sRGB and UNORM cannot hold a NaN (all ones is 1.0, not a NaN),
//! UINT and SINT are skipped rather than ranged, a depth format reports depth
//! (its stored 0..1 value -- which end is nearest is
//! [`Reduction::depth_ends`], the reduction cannot know the projection),
//! R11G11B10 and the half formats count NaN and infinity, and R9G9B9E5's
//! shared exponent saturates at the largest finite texel instead of
//! overflowing into a value the format cannot hold.
//!
//! A BC format is not reduced here: its 16 texels decode through
//! [`crate::bcn`], which refuses the modes it lacks, so a byte count over a
//! block would be a guess.

use crate::pixel;

use super::{Numeric, Reduction, Stats};

/// What a reduction found in one channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Channel {
    /// The smallest and largest value that was not a NaN, in the format's own
    /// units. Both `None` when the channel never held a value (no whole unit
    /// in the buffer), so nothing prints as `inf`.
    pub min: Option<f32>,
    pub max: Option<f32>,
    /// Units whose value in this channel was a NaN, and units that held an
    /// infinity.
    pub nan: u64,
    pub inf: u64,
    /// The finite values' sum, and how many there were: a mean is the two, and
    /// a channel with none reads `None` rather than a zero that looks measured.
    pub sum: f64,
    pub finite: u64,
    /// Values that were not exactly zero: how much of the target was written.
    pub nonzero: u64,
}

impl Channel {
    /// A channel with nothing in it yet.
    pub const EMPTY: Channel = Channel {
        min: None,
        max: None,
        nan: 0,
        inf: 0,
        sum: 0.0,
        finite: 0,
        nonzero: 0,
    };

    /// The mean of the finite values, or `None` when the channel held none.
    pub fn mean(&self) -> Option<f32> {
        (self.finite > 0).then(|| (self.sum / self.finite as f64) as f32)
    }

    /// Folds one value in: a NaN only counts (it would poison min and max),
    /// an infinity counts and still ranges.
    fn push(&mut self, value: f32) {
        if value.is_nan() {
            self.nan += 1;
            return;
        }
        if value.is_infinite() {
            self.inf += 1;
        }
        if value != 0.0 {
            self.nonzero += 1;
        }
        self.sum += f64::from(value);
        self.finite += 1;
        self.min = Some(self.min.map_or(value, |min| min.min(value)));
        self.max = Some(self.max.map_or(value, |max| max.max(value)));
    }
}

/// One buffer reduced, one entry per channel of the format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probe {
    /// DXGI format number the buffer was read as.
    pub dxgi: u32,
    /// Whole units in the buffer; a trailing partial unit is ignored.
    pub units: u64,
    /// The format's channels in packing order. The slots past its channel
    /// count stay [`Channel::EMPTY`].
    pub channels: [Channel; 4],
}

impl Probe {
    /// Units whose value in any channel was a NaN.
    pub fn nan(&self) -> u64 {
        self.channels.iter().map(|channel| channel.nan).sum()
    }

    /// Units that held an infinity in any channel.
    pub fn inf(&self) -> u64 {
        self.channels.iter().map(|channel| channel.inf).sum()
    }

    /// The first channel that held a NaN. Which channel went wrong separates a
    /// bloom that divides by a zero alpha from a normal that normalises a zero
    /// vector.
    pub fn nan_channel(&self) -> Option<u8> {
        let at = self.channels.iter().position(|channel| channel.nan > 0)?;
        Some(at as u8)
    }

    /// The row of [`super::Report::table`]: the counts, and one min/max over
    /// every channel and every texel of a unit.
    pub fn stats(&self) -> Stats {
        let mut stats = Stats {
            units: self.units,
            nan: self.nan(),
            inf: self.inf(),
            min: 0.0,
            max: 0.0,
        };
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for channel in &self.channels {
            if let Some(low) = channel.min {
                min = min.min(low);
            }
            if let Some(high) = channel.max {
                max = max.max(high);
            }
        }
        if min <= max {
            stats.min = min;
            stats.max = max;
        }
        stats
    }
}

/// Reduces `bytes` of `dxgi` into per-channel extremes and NaN/infinity counts,
/// or `None` when a reduction has no numbers to report for that format: an
/// integer one, a BC block, or a number no reduction reads at all.
///
/// The harness calls this on a readback, so it is the whole CPU half:
/// `victory_formats::range_probe::probe(pass.dxgi, &bytes)`.
pub fn probe(dxgi: u32, bytes: &[u8]) -> Option<Probe> {
    let class = Reduction::of(dxgi)?;
    let shape = Shape::of(&class)?;
    let stride = class.geometry.bytes as usize;
    let mut probe = Probe {
        dxgi,
        units: 0,
        channels: [Channel::EMPTY; 4],
    };
    for unit in bytes.chunks_exact(stride) {
        probe.units += 1;
        shape.push(unit, &mut probe.channels);
    }
    Some(probe)
}

/// How one unit's bytes become channel values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Little-endian `f32` lanes.
    F32,
    /// Little-endian IEEE halves.
    F16,
    /// Three unsigned values, 11/11/10 bits, one exponent each.
    R11G11B10,
    /// Three values sharing the texel's 5-bit exponent.
    R9G9B9E5,
    /// Integer fields packed LSB first into the unit's little-endian word.
    Fields {
        /// Bit offset and width per channel; a zero width ends the list.
        fields: [(u8, u8); 4],
        signed: bool,
        srgb: bool,
    },
}

impl Shape {
    fn of(class: &Reduction) -> Option<Shape> {
        let geometry = class.geometry;
        let lanes = usize::from(class.channels);
        if geometry.texels > 1 || geometry.bytes == 0 {
            return None;
        }
        let signed = class.numeric == Numeric::Snorm;
        if !geometry.bits.is_empty() {
            return match class.numeric {
                Numeric::Float => Some(Shape::R11G11B10),
                Numeric::SharedExponent => Some(Shape::R9G9B9E5),
                Numeric::Unorm | Numeric::Snorm => Some(Shape::Fields {
                    fields: packed_fields(geometry.bits, lanes, 0),
                    signed,
                    srgb: class.is_srgb(),
                }),
                _ => None,
            };
        }
        let lane_bits = (geometry.bytes * 8 / u32::from(class.channels)) as u8;
        match class.numeric {
            Numeric::Uint | Numeric::Sint => None,
            Numeric::Depth { float: true } => Some(Shape::F32),
            Numeric::Depth { float: false } => {
                // D24_UNORM_S8_UINT keeps its 24-bit depth above an 8-bit
                // stencil in one word; D16_UNORM is 16 bits and nothing else.
                let width = if geometry.bytes >= 4 { 24 } else { 16 };
                let offset = (geometry.bytes * 8) as u8 - width;
                Some(Shape::Fields {
                    fields: packed_fields(&[width], 1, offset),
                    signed: false,
                    srgb: false,
                })
            }
            Numeric::Float => match lane_bits {
                32 => Some(Shape::F32),
                16 => Some(Shape::F16),
                _ => None,
            },
            Numeric::Unorm | Numeric::Snorm => Some(Shape::Fields {
                fields: packed_fields(&[lane_bits; 4], lanes, 0),
                signed,
                srgb: class.is_srgb(),
            }),
            Numeric::SharedExponent => None,
        }
    }

    /// Folds one unit's bytes into `channels`.
    fn push(&self, unit: &[u8], channels: &mut [Channel; 4]) {
        match *self {
            Shape::F32 => {
                for (at, lane) in unit.chunks_exact(4).take(4).enumerate() {
                    channels[at].push(f32::from_le_bytes([lane[0], lane[1], lane[2], lane[3]]));
                }
            }
            Shape::F16 => {
                for (at, lane) in unit.chunks_exact(2).take(4).enumerate() {
                    channels[at].push(half(u16::from_le_bytes([lane[0], lane[1]])));
                }
            }
            Shape::R11G11B10 => {
                for (at, value) in pixel::r11g11b10(le_word(unit) as u32).iter().enumerate() {
                    channels[at].push(*value);
                }
            }
            Shape::R9G9B9E5 => {
                let word = le_word(unit) as u32;
                // Exponent field 31 is not an exponent here: the largest
                // finite texel is field 30 with every mantissa set (32,704).
                // Reading 31 as 2^7 would report 65,408 -- a value the format
                // cannot hold, and an overflow that never happened.
                let clamped = word & 0x07ff_ffff | (word >> 27).min(30) << 27;
                for (at, value) in pixel::r9g9b9e5(clamped).iter().enumerate() {
                    channels[at].push(*value);
                }
            }
            Shape::Fields {
                fields,
                signed,
                srgb,
            } => {
                let word = le_word(unit);
                for (at, (offset, width)) in fields.iter().enumerate() {
                    if *width == 0 {
                        break;
                    }
                    let mask = (1u64 << *width) - 1;
                    let raw = word >> *offset & mask;
                    channels[at].push(field_value(raw, *width, mask, signed, srgb));
                }
            }
        }
    }
}

/// One packed integer channel as the number the format names.
fn field_value(raw: u64, width: u8, mask: u64, signed: bool, srgb: bool) -> f32 {
    if signed {
        let sign = 1i64 << (width - 1);
        let value = if raw & sign as u64 == 0 {
            raw as i64
        } else {
            raw as i64 - (1i64 << width)
        };
        // -128 and -127 both read as -1: the format clamps its bottom step, it
        // does not divide by 128.
        (value as f32 / (sign - 1) as f32).clamp(-1.0, 1.0)
    } else if srgb && width == 8 {
        // The stored byte is display-encoded, so the linear value is the
        // decoded one; every sRGB format here is 8 bits a channel.
        pixel::srgb8_decode(raw as u8)
    } else {
        raw as f32 / mask as f32
    }
}

/// Bit offset and width of each channel, LSB first, starting at `start`.
fn packed_fields(widths: &[u8], lanes: usize, start: u8) -> [(u8, u8); 4] {
    let mut fields = [(0u8, 0u8); 4];
    let mut at = start;
    for (index, width) in widths.iter().take(lanes.min(4)).enumerate() {
        fields[index] = (at, *width);
        at += *width;
    }
    fields
}

/// One unit's bytes as a little-endian word, for the packed integer formats.
fn le_word(unit: &[u8]) -> u64 {
    unit.iter()
        .enumerate()
        .fold(0u64, |word, (at, byte)| word | u64::from(*byte) << (at * 8))
}

/// IEEE half as an `f32`, exactly: every half is an `f32`, and a half's NaN
/// has to stay one for the count to mean anything.
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 0x1f;
    let man = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 if man == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        e => sign * (1.0 + man / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{pack_r11g11b10, pack_r9g9b9e5, R9G9B9E5_MAX};

    fn lanes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn halves(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    /// Catches a reduction that counts a NaN anywhere and reports it against
    /// the wrong channel, or that lets one channel's NaN poison its min/max.
    fn a_float_lane_reports_the_nan_in_the_channel_that_held_it() {
        let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .chain(&[-1.5, f32::NAN, 7.0, 4.0])
            .chain(&[0.0, -3.0, f32::INFINITY, 4.0])
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let found = probe(2, &bytes).expect("R32G32B32A32_FLOAT");
        assert_eq!(found.units, 3);
        assert_eq!(found.channels[0].min, Some(-1.5));
        assert_eq!(found.channels[0].max, Some(1.0));
        assert_eq!(found.channels[1].nan, 1);
        assert_eq!(found.nan_channel(), Some(1));
        assert_eq!(found.channels[1].min, Some(-3.0));
        assert_eq!(found.channels[1].max, Some(2.0));
        assert_eq!(found.channels[2].inf, 1);
        assert_eq!(found.channels[2].max, Some(f32::INFINITY));
        assert_eq!((found.nan(), found.inf()), (1, 1));
        let stats = found.stats();
        assert_eq!(stats.units, 3);
        assert_eq!(stats.nan, 1);
        assert_eq!(stats.min, -3.0);
        assert_eq!(stats.max, f32::INFINITY);
    }

    #[test]
    /// Catches a half decoded with single-precision tables: 0x7e00 must stay a
    /// NaN, 0x7c00 an infinity, and the subnormal step is 2^-24.
    fn half_lanes_count_nan_and_infinity_per_channel() {
        let found = probe(10, &halves(&[0x3c00, 0x7e00, 0x7c00, 0x8000])).expect("RGBA16_FLOAT");
        assert_eq!(found.channels[0].min, Some(1.0));
        assert_eq!(found.channels[1].nan, 1);
        assert_eq!(found.channels[1].min, None);
        assert_eq!(found.channels[2].inf, 1);
        assert_eq!(found.channels[2].max, Some(f32::INFINITY));
        assert!(found.channels[3].max.expect("a value").is_sign_negative());
        assert_eq!(found.nan_channel(), Some(1));
        let tiny = probe(54, &halves(&[1])).expect("R16_FLOAT");
        assert_eq!(tiny.channels[0].min, Some(2f32.powi(-24)));
        // Two lanes per texel, not four.
        let pair = probe(34, &halves(&[0x3c00, 0x4000])).expect("R16G16_FLOAT");
        assert_eq!(pair.units, 1);
        assert_eq!(pair.channels[1].max, Some(2.0));
    }

    #[test]
    /// Catches a reduction that reads R11G11B10's exponent fields as a NaN
    /// pattern, or that shares one exponent across its three channels.
    fn r11g11b10_counts_infinity_and_never_a_nan() {
        let bytes = lanes(&[pack_r11g11b10([1.0, 2.0, 0.5]), u32::MAX]);
        let found = probe(26, &bytes).expect("R11G11B10_FLOAT");
        assert_eq!(found.units, 2);
        assert_eq!(found.channels[0].min, Some(1.0));
        assert_eq!(found.channels[1].min, Some(2.0));
        assert_eq!(found.channels[2].min, Some(0.5));
        assert_eq!(found.nan(), 0);
        assert_eq!(found.inf(), 3);
        assert_eq!(found.channels[2].max, Some(f32::INFINITY));
    }

    #[test]
    /// Catches a port that reads a UNORM's bytes as a float (an all-ones byte
    /// is a NaN pattern in IEEE) or that gives a 10-bit channel 8 bits' scale.
    fn an_all_ones_unorm_is_one_and_never_a_nan() {
        let found = probe(28, &[0xff; 4]).expect("R8G8B8A8_UNORM");
        for channel in &found.channels {
            assert_eq!(channel.min, Some(1.0));
            assert_eq!(channel.max, Some(1.0));
            assert_eq!((channel.nan, channel.inf), (0, 0));
        }
        assert_eq!(found.nan(), 0);
        let half = probe(28, &[128, 0, 0, 0]).expect("UNORM").channels[0].max;
        assert!((half.expect("a value") - 0.501_960_8).abs() < 1e-6);
        // Packed 10/10/10/2 and B5G6R5: every field's full scale is 1.0, and
        // the narrow slots do not borrow bits from their neighbour.
        let packed = probe(24, &[0xff; 4]).expect("R10G10B10A2_UNORM");
        assert_eq!(packed.channels[3].max, Some(1.0));
        assert_eq!(packed.channels[0].max, Some(1.0));
        let b5g6r5 = probe(85, &[0xff, 0xff]).expect("B5G6R5_UNORM");
        assert_eq!(b5g6r5.channels[0].max, Some(1.0));
        assert_eq!(b5g6r5.channels[1].max, Some(1.0));
    }

    #[test]
    /// Catches an sRGB view reported as its stored bytes: the same 128 is
    /// 0.5020 as UNORM and 0.2159 decoded, and neither can be a NaN.
    fn an_srgb_view_reports_the_decoded_value() {
        let srgb = probe(29, &[128, 128, 128, 255]).expect("R8G8B8A8_UNORM_SRGB");
        let green = srgb.channels[1].max.expect("a value");
        assert!((green - 0.215_860_5).abs() < 1e-6, "{green}");
        let linear = probe(28, &[128, 128, 128, 255]).expect("R8G8B8A8_UNORM");
        let stored = linear.channels[1].max.expect("a value");
        assert!((stored - 0.501_960_8).abs() < 1e-6, "{stored}");
        assert!((stored - green) > 0.28);
        let black = probe(29, &[0; 4]).expect("sRGB");
        assert_eq!(black.channels[0].min, Some(0.0));
        assert_eq!(black.nan(), 0);
    }

    #[test]
    /// Catches a reduction that ranges an integer format's bits as floats, or
    /// that claims a BC block without decoding it.
    fn integer_and_block_formats_are_skipped() {
        for dxgi in [30, 32, 25, 42, 43, 50, 52, 57, 59, 62, 64] {
            assert_eq!(probe(dxgi, &[0xff; 16]), None, "{dxgi}");
        }
        for dxgi in [71, 74, 77, 80, 95, 98] {
            assert_eq!(probe(dxgi, &[0xff; 16]), None, "{dxgi}");
        }
        assert_eq!(probe(1, &[0; 4]), None);
        assert_eq!(probe(u32::MAX, &[0; 4]), None);
    }

    #[test]
    /// Catches a depth reduction that ranges the stencil byte beside the depth,
    /// or a D24 word read as one number: depth is the top 24 bits, so an
    /// all-ones word is 1.0 and the stencil never appears.
    fn depth_reports_the_depth_field_and_not_the_stencil() {
        let bytes: Vec<u8> = [0.25f32, 0.75, f32::NAN]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let d32 = probe(40, &bytes).expect("D32_FLOAT");
        assert_eq!(d32.channels[0].min, Some(0.25));
        assert_eq!(d32.channels[0].max, Some(0.75));
        assert_eq!(d32.nan(), 1);

        let d24 = probe(45, &[0xff; 4]).expect("D24_UNORM_S8_UINT");
        assert_eq!(d24.units, 1);
        assert_eq!(d24.channels[0].max, Some(1.0));
        assert_eq!(d24.channels[1], Channel::EMPTY);

        let d16 = probe(55, &[0xff, 0xff]).expect("D16_UNORM");
        assert_eq!(d16.channels[0].max, Some(1.0));

        // D32_FLOAT_S8X24_UINT is 8 bytes a texel: the stencil word beside the
        // depth must not double the unit count or widen the range.
        let mut paired = 0.5f32.to_le_bytes().to_vec();
        paired.extend_from_slice(&[0xff; 4]);
        let packed = probe(20, &paired).expect("D32_FLOAT_S8X24_UINT");
        assert_eq!(packed.units, 1);
        assert_eq!(packed.channels[0].max, Some(0.5));
    }

    #[test]
    /// Catches a shared exponent read as 2^(field-24) with field 31 allowed: an
    /// all-ones texel would report 65,408, a value the format cannot hold, and
    /// would count as an infinity that never happened.
    fn a_shared_exponent_saturates_instead_of_overflowing() {
        let found = probe(67, &[0xff; 4]).expect("R9G9B9E5_SHAREDEXP");
        assert_eq!(found.channels[0].max, Some(R9G9B9E5_MAX));
        assert_eq!(found.nan(), 0);
        assert_eq!(found.inf(), 0);
        assert!(found.channels[0].max.expect("a value") < 65_408.0);
        let normal = probe(67, &lanes(&[pack_r9g9b9e5([1.0, 0.5, 0.25])])).expect("shared exp");
        assert_eq!(normal.channels[0].max, Some(1.0));
        assert_eq!(normal.channels[2].min, Some(0.25));
    }

    #[test]
    /// Catches an SNORM lane divided by 128 (which never reaches -1) or a
    /// 16-bit signed lane read as two 8-bit ones.
    fn snorm_lanes_clamp_at_the_bottom() {
        // 0x80 is -128 and -127, 0x81 is -127 and so -1.0, 0xff is -1/127.
        let found = probe(31, &[0x80, 0x7f, 0x81, 0xff]).expect("R8G8B8A8_SNORM");
        assert_eq!(found.channels[0].min, Some(-1.0));
        assert_eq!(found.channels[1].max, Some(1.0));
        assert_eq!(found.channels[2].min, Some(-1.0));
        let low = found.channels[3].max.expect("a value");
        assert!((low + 1.0 / 127.0).abs() < 1e-7, "{low}");
        let wide = probe(58, &[0x00, 0x80]).expect("R16_SNORM");
        assert_eq!(wide.units, 1);
        assert_eq!(wide.channels[0].min, Some(-1.0));
    }

    #[test]
    /// Catches a walk that reads a partial trailing unit, or that reports
    /// `inf`/`-inf` for a buffer with no unit in it at all.
    fn a_short_buffer_reduces_whole_units_and_ignores_the_tail() {
        let found = probe(2, &[0; 17]).expect("R32G32B32A32_FLOAT");
        assert_eq!(found.units, 1);
        assert_eq!(found.channels[0].max, Some(0.0));
        let empty = probe(28, &[]).expect("R8G8B8A8_UNORM");
        assert_eq!(empty.units, 0);
        assert_eq!(empty.channels[0], Channel::EMPTY);
        assert_eq!(empty.nan_channel(), None);
        assert_eq!(empty.stats(), Stats::default());
    }
}
