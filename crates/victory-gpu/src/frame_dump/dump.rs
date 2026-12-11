//! The texels a per-pass dump reads, and the reduction over them.
//!
//! `plan` says which files a dump writes and how each target's values become
//! eight bits; `convert` is that arithmetic. What neither had was the texels:
//! `victory_vulkan::readback` decodes 8-bit RGBA and float RGBA and refuses
//! every other format by name, because a wrong decode is a picture that looks
//! plausible.
//!
//! So the readback is a *capability* here rather than a call: [`Texels`] is
//! what a dump asks for one target's texels, and a source that answers `None`
//! for a format leaves that pass `not probed` instead of zero-filling it. The
//! sweep in [`probe_inputs`] is the whole reduction: every texel through
//! `victory_formats::range_probe::probe`, which is the CPU half and needs no
//! device, so the numbers a report prints are measured ones.
//!
//! Nothing here creates an image or a buffer.

use victory_formats::range_probe::{probe, Reduction};

use super::plan::{PassInput, Stats};

/// One target's texels, as RGBA in row-major order.
pub type Rgba = (u32, u32, Vec<u8>);

/// Where a dump's texels come from: a readback, or a test's fixtures.
///
/// A target the source cannot decode answers `None`, which the pass table shows
/// as `not probed`. That is the contract
/// `victory_vulkan::readback::read_image_rgba` keeps for a format it will not
/// guess at, lifted to a trait so the sweep is testable without a device.
pub trait Texels {
    /// `width` x `height` texels of the target `image` (a raw `VkImage`), as
    /// RGBA, or `None` when this source cannot read that target's format.
    fn rgba(&self, image: u64, width: u32, height: u32) -> Option<Rgba>;
}

/// A source that reads nothing: every pass stays `not probed`. The default
/// while the readback's format list does not cover a target.
pub struct Unreadable;

impl Texels for Unreadable {
    fn rgba(&self, _image: u64, _width: u32, _height: u32) -> Option<Rgba> {
        None
    }
}

/// Every pass's target measured, where the source could read it.
///
/// A pass records its target's **Vulkan** format number, and
/// `Reduction::of` classifies **DXGI** numbers, so the caller names the DXGI
/// format its readback produced texels in (`dxgi`) and only the passes whose
/// recorded Vulkan format agrees are measured. Two numberings, one explicit
/// argument: guessing the correspondence is how a table reads `not probed`
/// for every row.
pub fn probe_inputs(
    inputs: Vec<PassInput>,
    dxgi_of: &dyn Fn(i32) -> Option<u32>,
    texels: &dyn Texels,
) -> Vec<PassInput> {
    inputs
        .into_iter()
        .map(|mut pass| {
            let Some(dxgi) = pass.format.and_then(dxgi_of) else {
                return pass;
            };
            if Reduction::of(dxgi).is_none() {
                return pass;
            }
            let Some(image) = pass.image else {
                return pass;
            };
            let Some((width, height, bytes)) = texels.rgba(image, pass.width, pass.height) else {
                return pass;
            };
            if width == 0 || height == 0 {
                return pass;
            }
            if let Some(measured) = probe(dxgi, &bytes) {
                pass.stats = Some(stats_of(&measured));
            }
            pass
        })
        .collect()
}

/// The plan's row for one reduced target: the NaN and infinity counts, the
/// first channel's range and mean, and how many texels were not zero -- the
/// numbers a table has room for.
///
/// Every one of them comes from the reduction. A channel that held no finite
/// value reads 0 for its range, which is what an empty target's row is, and
/// `nonzero` is the channel's own count: a pass that drew nothing shows 0 out
/// of `total` rather than a range that looks like content.
fn stats_of(measured: &victory_formats::range_probe::Probe) -> Stats {
    let row = measured.stats();
    let first = measured.channels[0];
    Stats {
        nan: row.nan,
        infinite: row.inf,
        min: first.min.unwrap_or(0.0),
        max: first.max.unwrap_or(0.0),
        mean: first.mean().unwrap_or(0.0),
        nonzero: first.nonzero,
        total: row.units,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::format::numbers;

    /// A source that answers one image and nothing else, so a test can tell a
    /// decoded pass from an undecoded one.
    struct One {
        image: u64,
        bytes: Vec<u8>,
    }

    impl Texels for One {
        fn rgba(&self, image: u64, _width: u32, _height: u32) -> Option<Rgba> {
            (image == self.image).then(|| (2, 1, self.bytes.clone()))
        }
    }

    /// Four little-endian `f32` a texel, which is `R32G32B32A32_SFLOAT`.
    fn float_texel(values: [f32; 4]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// One Vulkan format mapped to the DXGI format a readback of it is
    /// reduced as: `VK_FORMAT_R32G32B32A32_SFLOAT` is `DXGI_FORMAT_*_FLOAT` 2.
    const FLOAT: fn(i32) -> Option<u32> = |format| {
        (format == numbers::r32g32b32a32_sfloat()).then_some(2)
    };

    fn pass(index: usize, name: &str, image: u64, format: i32) -> PassInput {
        PassInput {
            image: Some(image),
            ..PassInput::color(index, name, 2, 1).with_format(format)
        }
    }

    #[test]
    fn a_pass_whose_target_decodes_gets_its_numbers() {
        let _serial = crate::test_serial::lock();
        let mut bytes = float_texel([0.0, 0.0, 0.0, 1.0]);
        bytes.extend(float_texel([8.0, -2.0, 0.5, 1.0]));
        let source = One { image: 0xaa, bytes };
        let out = probe_inputs(
            vec![pass(0, "PS_Bloom", 0xaa, numbers::r32g32b32a32_sfloat())],
            &FLOAT,
            &source,
        );
        let stats = out[0].stats.expect("a decoded target is measured");
        assert_eq!(stats.total, 2, "two texels were reduced");
        assert_eq!((stats.nan, stats.infinite), (0, 0));
        // The first channel runs 0.0 .. 8.0, with a mean of 4.0 over its two
        // texels and one of them not zero.
        assert_eq!((stats.min, stats.max), (0.0, 8.0));
        assert_eq!(stats.mean, 4.0);
        assert_eq!(stats.nonzero, 1, "the second texel is the written one");
    }

    #[test]
    fn a_nan_is_counted_and_does_not_become_a_range() {
        let _serial = crate::test_serial::lock();
        let mut bytes = float_texel([f32::NAN, 0.0, 0.0, 1.0]);
        bytes.extend(float_texel([1.0, 0.0, 0.0, 1.0]));
        let source = One { image: 7, bytes };
        let out = probe_inputs(
            vec![pass(0, "CS_Bloom_Down", 7, numbers::r32g32b32a32_sfloat())],
            &FLOAT,
            &source,
        );
        let stats = out[0].stats.expect("measured");
        assert_eq!(stats.nan, 1, "one texel held a NaN");
        assert_eq!(stats.infinite, 0);
    }

    /// A target the source will not decode, one whose format has no numbers to
    /// report, and one with no image or no format at all: all stay
    /// `not probed`, because a row with no number is `None` and never a zero
    /// that reads like a measurement.
    #[test]
    fn an_unread_or_unreadable_target_is_not_probed() {
        let _serial = crate::test_serial::lock();
        let source = One { image: 1, bytes: float_texel([0.0; 4]) };
        let unknown_image = pass(0, "PS_A", 2, numbers::r32g32b32a32_sfloat());
        let integer = pass(1, "CS_Opaque", 1, numbers::r32_uint());
        let no_format = pass(2, "PS_C", 1, 0);
        let no_image = PassInput::color(3, "PS_D", 2, 1);
        let out = probe_inputs(vec![unknown_image, integer, no_format, no_image], &FLOAT, &source);
        for row in &out {
            assert!(row.stats.is_none(), "{:?}", row.shader);
        }
    }

    /// The default source reads nothing, so a dump with no readback behind it
    /// says so on every row.
    #[test]
    fn the_default_source_reads_nothing() {
        let _serial = crate::test_serial::lock();
        let out = probe_inputs(
            vec![pass(0, "PS_A", 1, numbers::r32g32b32a32_sfloat())],
            &FLOAT,
            &Unreadable,
        );
        assert!(out[0].stats.is_none());
    }
}
