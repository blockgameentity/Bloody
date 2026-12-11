//! Depth bias and the viewport's depth range as they cross from a D3D12
//! title's numbers to Vulkan's: the unit of a constant bias, the meaning of a
//! clamp of zero, and a reversed-Z viewport.
//!
//! What the tree does, and what these tests pin: a title's
//! `D3D12_RASTERIZER_DESC` reaches `victory_vulkan::raster::DepthBias` with
//! its three numbers unchanged (`pipeline::known` records exactly those
//! `f32`s), Vulkan's `depthBiasConstantFactor` is that number for a UNORM
//! depth format and for a float one alike — Vulkan does the UNORM scaling —
//! and a viewport's `min_depth`/`max_depth` are the title's own, so a
//! reversed-Z range is `min_depth` above `max_depth` rather than a range to
//! normalise.
//!
//! Gap this found, reported and pinned rather than papered over: no call
//! states a bias to Vulkan yet — neither `DEPTH_BIAS` nor its enable is dynamic
//! and the pipeline's rasterizer leaves all three numbers at zero — so a
//! title's `RSSetDepthBias` is recorded and has no effect on this host. The
//! numbers on the way there are right; the last step is missing.
//!
//! `victory_vulkan::raster::bias` is that translation as a function with a
//! table: a fixed-point target's unit, a float target's
//! `2^(exponent(max z) - 23)`, the slope scale and the clamp unscaled, the
//! exact representation `VK_EXT_depth_bias_control` enables and the assumed
//! `2^-24` fallback where it is absent, and the reversed-Z compare ops — with
//! `raster::shadow` for a comparison sampler's op and its opaque-white border.
//! `VK_EXT_depth_bias_control` is now reported by `device::Extensions`; nothing
//! calls `vkCmdSetDepthBias` or `vkSetDepthBiasModeEXT` yet, and wiring the
//! translation into the command stream is the next step (PLAN §24 R6).
//!
//! Tests only: this module has no code of its own.

use ash::vk;
use victory_vulkan::raster::{self, DepthBias, is_reversed};
use victory_vulkan::stream::handles;

/// A title's constant bias is a float of the format's unit, and the same
/// number for a UNORM depth target and a float one.
///
/// The wrong behaviour: reading D3D12's `DepthBias` as a UNORM texel count and
/// dividing it by the format's maximum before handing it to Vulkan, which
/// scales it again. A title's `-3` then biases by a few hundred-millionths of
/// a texel: the decal it lifted off its surface z-fights, and the polygon
/// offset its shadow pass asked for does nothing at all — a picture that looks
/// like a missing bias, not like a wrong number.
#[test]
fn a_titles_bias_is_one_float_unit_whatever_the_format() {
    let _serial = crate::test_serial::lock();
    use vk::Format as F;
    let bias = DepthBias::from_d3d12(-3.0, 0.0, 1.25);
    let unorm = F::D24_UNORM_S8_UINT.as_raw() as i32;
    let float = F::D32_SFLOAT.as_raw() as i32;
    assert!(raster::is_unorm_depth(unorm) && !raster::is_unorm_depth(float));
    assert_eq!(bias.constant_factor(unorm), -3.0, "a UNORM depth format");
    assert_eq!(bias.constant_factor(float), -3.0, "a float depth format");
    assert_eq!(bias.slope_factor(), 1.25, "the slope scale is a float in both");
    // The two formats' factors are one number, so a pipeline warm for a depth
    // target of one format is not a different bias from the other's.
    assert_eq!(bias.constant_factor(unorm), bias.constant_factor(float));
}

/// The viewport a title states is its own depth range, reversed-Z included.
///
/// The wrong behaviour: swapping a viewport's depth range into `0.0..1.0` (or
/// `min`-first) on the way to Vulkan, or flipping the protected `y` without
/// keeping `min_depth`/`max_depth` in the title's order. A reversed-Z
/// projection near at 1.0 gets a `0..1` viewport, every fragment lands on the
/// far plane of a buffer cleared to 0, the title's `GREATER` compare rejects
/// all of them, and a scene with a perfect depth buffer presents its sky.
#[test]
fn a_titles_viewport_keeps_its_reversed_depth_range() {
    let _serial = crate::test_serial::lock();
    // The rect the title states: 3840x2160 at the origin, near 1.0, far 0.0.
    let rectangle = [0.0, 0.0, 3840.0, 2160.0, 1.0, 0.0];
    let viewport = handles::viewport(rectangle);
    assert_eq!((viewport.min_depth, viewport.max_depth), (1.0, 0.0));
    assert!(is_reversed(&viewport), "near above far is this title's own range");
    // Flipped in y only, so the console's top-left stays the top-left.
    assert_eq!((viewport.width, viewport.height), (3840.0, -2160.0));
    assert_eq!(viewport.y, 2160.0);
    // An ordinary range is not the reversed one, and neither is reordered.
    let ordinary = handles::viewport([0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0]);
    assert!(!is_reversed(&ordinary));
    assert_eq!((ordinary.min_depth, ordinary.max_depth), (0.0, 1.0));
    // A partial range is kept as stated, both ways round.
    let upper = handles::viewport([0.0, 0.0, 1.0, 1.0, 0.5, 1.0]);
    assert_eq!((upper.min_depth, upper.max_depth), (0.5, 1.0));
    let lower = handles::viewport([0.0, 0.0, 1.0, 1.0, 0.0, 0.5]);
    assert_eq!((lower.min_depth, lower.max_depth), (0.0, 0.5));
    // A range Vulkan cannot take is refused; an inverted one is not.
    assert_eq!(raster::depth_range(1.0, 0.0), Some((1.0, 0.0)));
    assert_eq!(raster::depth_range(0.0, 1.0), Some((0.0, 1.0)));
    assert_eq!(raster::depth_range(1.5, 0.0), None);
    assert_eq!(raster::depth_range(1.0, -0.5), None);
    assert_eq!(raster::depth_range(f32::NAN, 0.0), None);
}
