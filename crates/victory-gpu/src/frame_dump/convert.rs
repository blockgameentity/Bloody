//! A pass target's texels as an 8-bit picture: the half of a per-pass dump that
//! needs no device.
//!
//! Every function here is a pure value -> value map, so the reason a dump's
//! depth is readable, or a NaN is magenta rather than black, is a line in a
//! test rather than a claim about a run. The readback that produces the texels
//! is the other half (`victory_vulkan::readback::read_image_rgba`) and is not
//! wired yet: [`super::plan`] says what it still needs.

use victory_vulkan::format::TexelKind;

/// The colour of a pixel whose value is not a number: a pass that produced NaN
/// is a magenta patch, not the black that clamping NaN into 0..1 would give.
pub const NAN_COLOUR: [u8; 3] = [255, 0, 255];

/// The colour of an infinite pixel, distinct from NaN so the two are told
/// apart in the picture.
pub const INFINITE_COLOUR: [u8; 3] = [255, 128, 0];

/// The HDR value [`hdr`] maps to white by default: the sun in a scene is far
/// past it, and anything above saturates instead of wrapping.
pub const WHITE: f32 = 8.0;

/// The projection a depth pass is linearised against by default, in metres.
pub const NEAR: f32 = 0.1;
pub const FAR: f32 = 1000.0;

/// The colour a non-finite value is drawn in, or `None` when it is a number.
fn bad(value: f32) -> Option<[u8; 3]> {
    if value.is_nan() {
        Some(NAN_COLOUR)
    } else if value.is_infinite() {
        Some(INFINITE_COLOUR)
    } else {
        None
    }
}

/// The colour of the first non-finite channel of `pixel`, if there is one.
fn bad_pixel(pixel: [f32; 4]) -> Option<[u8; 3]> {
    pixel[..3].iter().find_map(|v| bad(*v))
}

/// `v` in 0..1 as an 8-bit channel, saturated and rounded: exactly 1.0 is 255
/// and exactly 0.0 is 0, with no wrap at either end.
fn quantise(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The sRGB transfer function, linear -> display: what a linear value is
/// written through to become the bytes of a picture.
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Linear colour to 8-bit sRGB.
pub fn srgb8(linear: [f32; 3]) -> [u8; 3] {
    let each = |v: f32| quantise(linear_to_srgb(v.max(0.0)));
    [each(linear[0]), each(linear[1]), each(linear[2])]
}

/// Reinhard's extended curve with a white point: `white` maps to exactly 1.0,
/// and anything above it goes past 1.0 to be saturated by [`srgb8`] rather
/// than wrapped to black.
pub fn reinhard(v: f32, white: f32) -> f32 {
    let v = v.max(0.0);
    // A white point of zero squares to a zero divisor, which makes the curve
    // infinity rather than a picture: floor it where `w * w` is still normal.
    let w = if white > 1e-3 { white } else { 1e-3 };
    v * (1.0 + v / (w * w)) / (1.0 + v)
}

/// An HDR pixel as an 8-bit picture: Reinhard to `white`, then sRGB.
pub fn hdr(pixel: [f32; 4], white: f32) -> [u8; 3] {
    if let Some(colour) = bad_pixel(pixel) {
        return colour;
    }
    srgb8([
        reinhard(pixel[0], white),
        reinhard(pixel[1], white),
        reinhard(pixel[2], white),
    ])
}

/// The distance a stored reversed-Z depth means, against `near` and `far`.
///
/// Reversed-Z stores the near plane at 1.0 and the far plane at 0.0; that is
/// what makes a float depth buffer worth having, and it is why the stored bits
/// are not a picture of distance.
pub fn linear_depth(stored: f32, near: f32, far: f32) -> f32 {
    far / (1.0 + stored * (far - near) / near)
}

/// A stored depth as an 8-bit picture: linearised, then ramped logarithmically
/// so near is white, far is black, and the metres between them stay apart
/// instead of collapsing into white.
pub fn depth(stored: f32, near: f32, far: f32) -> [u8; 3] {
    if let Some(colour) = bad(stored) {
        return colour;
    }
    if !(near > 0.0 && far > near && near.is_finite() && far.is_finite()) {
        // A range that is not one cannot be linearised, and a black picture of
        // it would hide the pass: mark it like a bad value.
        return NAN_COLOUR;
    }
    let z = linear_depth(stored.clamp(0.0, 1.0), near, far);
    let position = (z / near).ln() / (far / near).ln();
    let grey = quantise(1.0 - position.clamp(0.0, 1.0));
    [grey, grey, grey]
}

/// A normal out of a G-buffer, remapped from -1..1 to 0..1.
pub fn normal(pixel: [f32; 4]) -> [u8; 3] {
    if let Some(colour) = bad_pixel(pixel) {
        return colour;
    }
    let each = |v: f32| quantise(v * 0.5 + 0.5);
    [each(pixel[0]), each(pixel[1]), each(pixel[2])]
}

/// An integer texel as a false colour.
///
/// All-zero is black, so an integer target nothing wrote reads as empty, and
/// every other value is a stable colour lifted clear of black: a bad pass is
/// visible rather than an empty-looking sheet.
pub fn false_colour(values: &[u32]) -> [u8; 3] {
    if values.iter().all(|v| *v == 0) {
        return [0, 0, 0];
    }
    // FNV-1a over the fields, mixed: cheap, deterministic, no dependency.
    let mut h: u32 = 0x811c_9dc5;
    for v in values {
        h ^= *v;
        h = h.wrapping_mul(0x0100_0193);
        h ^= h >> 13;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 16;
    }
    // Seven bits a channel, lifted clear of black.
    let channel = |shift: u32| -> u8 { (((h >> shift) & 0x7f) + 96).min(255) as u8 };
    [channel(0), channel(9), channel(18)]
}

/// A one-channel texel as linear grey: not sRGB-encoded, so a pixel's value can
/// be read straight off the picture.
pub fn single(pixel: [f32; 4]) -> [u8; 3] {
    if let Some(colour) = bad_pixel(pixel) {
        return colour;
    }
    let grey = quantise(pixel[0]);
    [grey, grey, grey]
}

/// A texel of any other kind, shown clamped and linear.
pub fn clamp_color(pixel: [f32; 4]) -> [u8; 3] {
    if let Some(colour) = bad_pixel(pixel) {
        return colour;
    }
    [quantise(pixel[0]), quantise(pixel[1]), quantise(pixel[2])]
}

/// The picture of one float texel of a target of `kind`.
///
/// `white`, `near` and `far` are the [`super::plan::Options`] a dump was asked
/// for. An integer target has no float texel: that one goes through
/// [`false_colour`], which sees its fields.
pub fn pixel(kind: TexelKind, texel: [f32; 4], white: f32, near: f32, far: f32) -> [u8; 3] {
    match kind {
        TexelKind::Color => clamp_color(texel),
        TexelKind::ColorFloat => hdr(texel, white),
        TexelKind::SignedNormalizedColor => normal(texel),
        TexelKind::Depth => depth(texel[0], near, far),
        TexelKind::SingleChannel => single(texel),
        // An integer target reaches here only if its fields were never read, so
        // show them the way an empty one would look, not as a colour that says
        // something about the value.
        TexelKind::Integer => false_colour(&texel.map(|v| if v > 0.0 { v as u32 } else { 0 })),
        TexelKind::Other => clamp_color(texel),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_hdr_pixel_goes_through_reinhard_and_then_srgb() {
        let _serial = crate::test_serial::lock();
        // Black stays black and white is the white point, both ways round.
        assert_eq!(hdr([0.0, 0.0, 0.0, 1.0], WHITE), [0, 0, 0]);
        assert_eq!(hdr([WHITE, WHITE, WHITE, 1.0], WHITE), [255, 255, 255]);
        // Reinhard's own shape: below the white point it is monotone and under
        // one, above it it does not wrap.
        assert!(reinhard(1.0, WHITE) > 0.0 && reinhard(1.0, WHITE) < 1.0);
        assert!(reinhard(4.0, WHITE) > reinhard(1.0, WHITE));
        assert!(reinhard(WHITE, WHITE) >= 0.999_9);
        // Above the tonemap's white: saturated to 255, never wrapped to 0.
        assert_eq!(
            hdr([WHITE * 10.0, WHITE * 10.0, WHITE * 10.0, 1.0], WHITE),
            [255, 255, 255]
        );
        assert_eq!(hdr([f32::MAX, 0.0, 0.0, 1.0], WHITE)[0], 255);
        // A red-green-blue triple stays in its channel order and a neutral grey
        // is neutral: the curve is applied per channel, not to a luma.
        let grey = hdr([1.0, 1.0, 1.0, 1.0], WHITE);
        assert_eq!(grey[0], grey[1]);
        assert_eq!(grey[1], grey[2]);
        let red = hdr([1.0, 0.0, 0.0, 1.0], WHITE);
        assert!(red[0] > 0 && red[1] == 0 && red[2] == 0);
    }

    #[test]
    fn linear_to_srgb_is_the_transfer_function() {
        let _serial = crate::test_serial::lock();
        assert_eq!(srgb8([0.0, 0.0, 0.0]), [0, 0, 0]);
        // 1.0 exactly is the top of the range: 255, not 254 or 0.
        assert_eq!(srgb8([1.0, 1.0, 1.0]), [255, 255, 255]);
        // Half of the light is the sRGB midpoint, not 128: that is the curve.
        let half = srgb8([0.5, 0.5, 0.5])[0];
        assert!(half > 180 && half < 190, "{half}");
        // Below the knee it is the linear segment.
        assert!((linear_to_srgb(0.001) - 0.012_92).abs() < 1e-6);
        // Negative light is black; a value above one saturates.
        assert_eq!(srgb8([-1.0, -1.0, -1.0]), [0, 0, 0]);
        assert_eq!(srgb8([2.0, 2.0, 2.0]), [255, 255, 255]);
    }

    #[test]
    fn a_reversed_z_depth_is_linearised_against_near_and_far() {
        let _serial = crate::test_serial::lock();
        // 1.0 is the near plane and 0.0 the far one.
        assert_eq!(linear_depth(1.0, NEAR, FAR), NEAR);
        assert_eq!(linear_depth(0.0, NEAR, FAR), FAR);
        assert_eq!(depth(1.0, NEAR, FAR), [255, 255, 255]);
        assert_eq!(depth(0.0, NEAR, FAR), [0, 0, 0]);
        // Halfway through the reversed-Z range is 20 cm away, not 500 m: the
        // projection is why, and the linearisation is what shows it.
        let mid = linear_depth(0.5, NEAR, FAR);
        assert!((mid - 0.2).abs() < 1e-3, "{mid}");
        // The ramp is monotone and darker further away.
        let near_grey = depth(0.9, NEAR, FAR)[0];
        let far_grey = depth(0.1, NEAR, FAR)[0];
        assert!(near_grey > far_grey, "{near_grey} {far_grey}");
        // A depth outside 0..1 clamps rather than wrapping.
        assert_eq!(depth(2.0, NEAR, FAR), depth(1.0, NEAR, FAR));
        assert_eq!(depth(-1.0, NEAR, FAR), depth(0.0, NEAR, FAR));
    }

    #[test]
    fn a_normal_is_remapped_from_minus_one_to_one() {
        let _serial = crate::test_serial::lock();
        // -1..1 across the range lands on black and white exactly.
        assert_eq!(normal([-1.0, -1.0, -1.0, 1.0]), [0, 0, 0]);
        assert_eq!(normal([1.0, 1.0, 1.0, 1.0]), [255, 255, 255]);
        // A flat normal pointing at the camera is the mid grey of 0.5 in G and
        // B, with R at zero: (0, 0, 1) is the classic flat blue.
        assert_eq!(normal([0.0, 0.0, 1.0, 0.0]), [128, 128, 255]);
        // An unnormalised G-buffer value clamps instead of wrapping.
        assert_eq!(normal([2.0, -2.0, 0.0, 1.0]), [255, 0, 128]);
    }

    #[test]
    fn an_integer_is_a_false_colour_and_zero_is_empty() {
        let _serial = crate::test_serial::lock();
        // Nothing written reads as black, whatever the width of the field.
        assert_eq!(false_colour(&[0, 0]), [0, 0, 0]);
        assert_eq!(false_colour(&[]), [0, 0, 0]);
        // Any value is visible: lifted clear of black on every channel.
        let one = false_colour(&[1]);
        assert!(one.iter().all(|c| *c > 0), "{one:?}");
        // The same value twice is the same colour; a different one is not.
        assert_eq!(false_colour(&[7, 3]), false_colour(&[7, 3]));
        assert_ne!(false_colour(&[7]), false_colour(&[8]));
        // A value that hashes to black is not possible: the lift is why.
        for v in 1..512u32 {
            let c = false_colour(&[v]);
            assert!(c.iter().any(|c| *c > 0), "{v} {c:?}");
            assert!(c.iter().all(|c| *c >= 96), "{v} {c:?}");
        }
    }

    #[test]
    fn a_value_that_is_not_a_number_gets_a_colour_of_its_own() {
        let _serial = crate::test_serial::lock();
        // NaN and Inf are colours of their own, never black: a pass with a bad
        // value is seen rather than mistaken for an empty one.
        assert_eq!(hdr([f32::NAN, 0.0, 0.0, 1.0], WHITE), NAN_COLOUR);
        assert_eq!(hdr([0.0, f32::NAN, 0.0, 1.0], WHITE), NAN_COLOUR);
        assert_eq!(hdr([f32::INFINITY, 0.0, 0.0, 1.0], WHITE), INFINITE_COLOUR);
        assert_eq!(
            hdr([f32::NEG_INFINITY, 0.0, 0.0, 1.0], WHITE),
            INFINITE_COLOUR
        );
        assert_ne!(NAN_COLOUR, [0, 0, 0]);
        assert_ne!(INFINITE_COLOUR, [0, 0, 0]);
        assert_ne!(NAN_COLOUR, INFINITE_COLOUR);
        // And in every other map, not just the HDR one.
        assert_eq!(normal([f32::NAN, 0.0, 0.0, 1.0]), NAN_COLOUR);
        assert_eq!(single([f32::NAN, 0.0, 0.0, 1.0]), NAN_COLOUR);
        assert_eq!(clamp_color([f32::NAN, 0.0, 0.0, 1.0]), NAN_COLOUR);
        assert_eq!(depth(f32::NAN, NEAR, FAR), NAN_COLOUR);
        assert_eq!(depth(f32::INFINITY, NEAR, FAR), INFINITE_COLOUR);
        // -0.0 is a number: black, not NaN.
        assert_eq!(hdr([-0.0, -0.0, -0.0, 1.0], WHITE), [0, 0, 0]);
        assert_eq!(normal([-0.0, -0.0, -0.0, 1.0]), [128, 128, 128]);
        assert_eq!(depth(-0.0, NEAR, FAR), [0, 0, 0]);
    }

    #[test]
    fn a_range_that_is_not_a_range_is_visible_and_empty_targets_are_not_panics() {
        let _serial = crate::test_serial::lock();
        // A depth pass with no usable projection is marked, not drawn black.
        assert_eq!(depth(0.5, 0.0, FAR), NAN_COLOUR);
        assert_eq!(depth(0.5, NEAR, NEAR), NAN_COLOUR);
        assert_eq!(depth(0.5, 10.0, 1.0), NAN_COLOUR);
        assert_eq!(depth(0.5, f32::NAN, FAR), NAN_COLOUR);
        // A tonemap white of zero is a divide by zero, not a NaN picture.
        assert!(reinhard(1.0, 0.0).is_finite());
        // The kind dispatch reaches the right map, including the empty one.
        assert_eq!(
            pixel(TexelKind::Depth, [1.0; 4], WHITE, NEAR, FAR),
            [255, 255, 255]
        );
        assert_eq!(
            pixel(TexelKind::ColorFloat, [0.0; 4], WHITE, NEAR, FAR),
            [0, 0, 0]
        );
        assert_eq!(
            pixel(TexelKind::Integer, [0.0; 4], WHITE, NEAR, FAR),
            [0, 0, 0]
        );
    }
}
