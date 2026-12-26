//! The console's depth bias in Vulkan's numbers.
//!
//! Both APIs offset a fragment's depth by `constant * r + slope * m`, bounded by the clamp, with `m` the larger of
//! `|dz/dx|`, `|dz/dy|`, and both mean the same `r`:
//!
//! - **fixed point**: one unit of the format (`2^-16` for D16, `2^-24` for D24). Vulkan lets an implementation use up to
//!   twice that; it is not ours to correct.
//! - **float**: `2^(e - 23)`, `e` the exponent of the primitive's largest depth. D3D12 and Vulkan (chapter "Depth Bias") have
//!   the same rule and both take `e` per primitive. So the number passes through: a factor worked out here for an assumed
//!   `e` (this file did that until 2026-12-26, before it had a caller) is wrong by a power of two for every other primitive,
//!   and doubled the bias at `e = 0`.
//!
//! What does change the number is a **stand-in format**: the console's `D16_UNORM_S8_UINT` is `D24_UNORM_S8_UINT` here
//! (`format::from_console`), whose unit is 256 times smaller. Slope and clamp are depth values and never scale.
//!
//! Reversed Z changes nothing: the bias is added to the final depth in both APIs, whatever the viewport's range, and a
//! title that draws reversed states a negative bias itself. `m` is a magnitude, so the flipped `y` does not enter either.

use ash::vk;

use super::{DEPTH_RANGE, DEPTH_RANGE_REVERSED, DepthBias};

/// How big one unit of a title's `DepthBias` is on a given depth target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A fixed-point format: `2^-bits`.
    Unorm { bits: u32 },
    /// A float format: `2^(exponent(max z) - mantissa_bits)`, per primitive.
    Float { mantissa_bits: u32 },
}

/// Which unit a Vulkan depth format's bias is counted in; `None` for a format that is not a depth format.
pub fn unit(depth_format: vk::Format) -> Option<Unit> {
    use vk::Format as F;
    Some(match depth_format {
        F::D16_UNORM | F::D16_UNORM_S8_UINT => Unit::Unorm { bits: 16 },
        F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => Unit::Unorm { bits: 24 },
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Unit::Float { mantissa_bits: 23 },
        _ => return None,
    })
}

/// What a constant bias stated for the console's depth format `dxgi` is multiplied by on the format the host has for it.
/// 1 for every format but the 16-bit one with stencil, and for one that is not known.
pub fn constant_scale(dxgi: u32) -> f32 {
    // `D16_UNORM_S8_UINT`, `R16_UNORM_X8_TYPELESS`, `X16_TYPELESS_G8_UINT`.
    let title = matches!(dxgi, 118..=120).then_some(16);
    match (title, crate::format::from_console(dxgi).and_then(unit)) {
        (Some(stated), Some(Unit::Unorm { bits })) => 2f32.powi(bits as i32 - stated),
        _ => 1.0,
    }
}

/// A title's three numbers for a pipeline that draws into its depth format `dxgi`, as `vkCmdSetDepthBias` takes them on this
/// host; `None` when they bias nothing. A number that is not finite is taken as 0.
pub fn for_host(bias: DepthBias, dxgi: u32) -> Option<DepthBias> {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let host = DepthBias {
        constant: finite(bias.constant) * constant_scale(dxgi),
        clamp: bias.clamp_factor().unwrap_or(0.0),
        slope: finite(bias.slope),
    };
    host.enabled().then_some(host)
}

/// The depth range a pass takes: the title's, reversed-Z included.
pub fn range(reversed: bool) -> (f32, f32) {
    if reversed {
        DEPTH_RANGE_REVERSED
    } else {
        DEPTH_RANGE
    }
}

/// The compare op a title states, unchanged by reversal.
///
/// D3D12's numbering, 1 `NEVER` .. 8 `ALWAYS`, with 0 meaning "not stated",
/// which is less-or-equal. A reversed-Z pass keeps the function it states —
/// `GREATER` is what it already asked for — because the reversal lives in the
/// projection and the viewport's `min_depth`/`max_depth`. Flipping the op on
/// the way in inverts a compare that was already the reversed one: a scene
/// whose depth buffer is perfect keeps only its sky.
pub fn compare(d3d12: u32) -> Result<vk::CompareOp, String> {
    crate::translate::compare(d3d12)
}

/// Whether a fragment at depth `candidate` survives `op` against `stored`,
/// which is the truth table a comparison sampler and a depth test share.
pub fn passes(op: vk::CompareOp, candidate: f32, stored: f32) -> bool {
    match op {
        vk::CompareOp::NEVER => false,
        vk::CompareOp::LESS => candidate < stored,
        vk::CompareOp::EQUAL => candidate == stored,
        vk::CompareOp::LESS_OR_EQUAL => candidate <= stored,
        vk::CompareOp::GREATER => candidate > stored,
        vk::CompareOp::NOT_EQUAL => candidate != stored,
        vk::CompareOp::GREATER_OR_EQUAL => candidate >= stored,
        vk::CompareOp::ALWAYS => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Format as F;

    /// The unit is the format's own in both APIs: D16, D24 and D32F take the title's number as it is, whatever sign.
    #[test]
    fn a_constant_passes_through_unless_the_format_is_a_stand_in() {
        for (dxgi, host, unit_is) in [
            (55, F::D16_UNORM, Unit::Unorm { bits: 16 }),
            (45, F::D24_UNORM_S8_UINT, Unit::Unorm { bits: 24 }),
            (40, F::D32_SFLOAT, Unit::Float { mantissa_bits: 23 }),
            (20, F::D32_SFLOAT_S8_UINT, Unit::Float { mantissa_bits: 23 }),
        ] {
            assert_eq!(crate::format::from_console(dxgi), Some(host));
            assert_eq!(unit(host), Some(unit_is));
            for constant in [1.0, -3.0] {
                let bias = DepthBias::from_d3d12(constant, 0.0, 1.0);
                assert_eq!(for_host(bias, dxgi), Some(bias), "{host:?}");
            }
        }
        // 16 bits and stencil: one unit of D16 is 256 of the D24 that stands in for it.
        assert_eq!(crate::format::from_console(118), Some(F::D24_UNORM_S8_UINT));
        let bias = DepthBias::from_d3d12(-3.0, 0.00225, 1.8125);
        let scaled = for_host(bias, 118).unwrap();
        assert_eq!(scaled, DepthBias { constant: -768.0, ..bias }, "slope and clamp are depth values");
        assert_eq!(scaled.constant * 2f32.powi(-24), bias.constant * 2f32.powi(-16));
        // No format stated, a typeless or a colour one: as stated.
        for dxgi in [0, 39, 53, 28] {
            assert_eq!(for_host(bias, dxgi), Some(bias), "{dxgi}");
        }
        assert_eq!(unit(F::R8G8B8A8_UNORM), None);
    }

    /// The four value sets w3xx logged, and what biases nothing.
    #[test]
    fn the_logged_biases_reach_the_host_and_no_bias_is_none() {
        for [constant, slope, clamp] in
            [[1.0, 1.0, 0.0], [0.0, 1.8125, 0.00225], [0.0, 2.084, 0.003], [0.0, 2.266, 0.00375]]
        {
            let bias = DepthBias::from_d3d12(constant, clamp, slope);
            assert_eq!(for_host(bias, 55), Some(bias));
        }
        assert_eq!(for_host(DepthBias::NONE, 55), None);
        assert_eq!(for_host(DepthBias::from_d3d12(-0.0, 0.5, 0.0), 55), None, "a clamp alone is no bias");
        assert_eq!(for_host(DepthBias::from_d3d12(0.0, 0.0, f32::NAN), 55), None);
        let odd = for_host(DepthBias::from_d3d12(1.0, f32::INFINITY, f32::NAN), 55);
        assert_eq!(odd, Some(DepthBias { constant: 1.0, clamp: 0.0, slope: 0.0 }));
        // The clamp keeps its side.
        assert_eq!(for_host(DepthBias::from_d3d12(-1.0, -0.5, 0.0), 55).unwrap().clamp, -0.5);
    }

    /// The bias is added to the depth the test sees, so its sign and not the range decides who wins: a shadow caster is
    /// pushed away from the light by `+` under `LESS_OR_EQUAL` and by `-` under a reversed `GREATER_OR_EQUAL`.
    #[test]
    fn a_reversed_range_does_not_flip_the_sign() {
        use vk::CompareOp as O;
        let (surface, step) = (0.5f32, 2f32.powi(-16));
        let push = |constant: f32| surface + for_host(DepthBias::from_d3d12(constant, 0.0, 0.0), 55).unwrap().constant * step;
        assert!(passes(O::LESS_OR_EQUAL, surface, push(1.0)) && !passes(O::LESS_OR_EQUAL, surface, push(-1.0)));
        assert!(passes(O::GREATER_OR_EQUAL, surface, push(-1.0)) && !passes(O::GREATER_OR_EQUAL, surface, push(1.0)));
    }

    /// A reversed-Z buffer's cleared value is the far plane, so the console's
    /// `GREATER` family is what accepts a near fragment — and the op is not
    /// flipped on the way in.
    ///
    /// The table is the truth each function gives for a fragment at 0.9 and
    /// one at 0.1 against the cleared value, for the reversed range and the
    /// ordinary one. Reversal moves no function: what it moves is which depth
    /// the near plane is at, and so which column of the table a near fragment
    /// reads.
    #[test]
    fn a_reversed_range_takes_the_greater_family_and_the_op_is_not_flipped() {
        assert_eq!(range(true), DEPTH_RANGE_REVERSED);
        assert_eq!(range(false), DEPTH_RANGE);
        let (near, far) = range(true);
        assert_eq!((near, far), (1.0, 0.0));
        // `(D3D12_COMPARISON_FUNC, op, near over the reversed clear, near over
        // the ordinary clear)`.
        use vk::CompareOp as O;
        let table = [
            (1u32, O::NEVER, false, false),
            (2, O::LESS, false, true),
            (3, O::EQUAL, false, false),
            (4, O::LESS_OR_EQUAL, false, true),
            (5, O::GREATER, true, false),
            (6, O::NOT_EQUAL, true, true),
            (7, O::GREATER_OR_EQUAL, true, false),
            (8, O::ALWAYS, true, true),
        ];
        for (d3d, op, reversed, ordinary) in table {
            assert_eq!(compare(d3d).unwrap(), op, "D3D12 function {d3d}");
            assert_eq!(
                passes(op, 0.9, far),
                reversed,
                "{op:?} over a reversed clear"
            );
            assert_eq!(passes(op, 0.9, range(false).1), ordinary, "{op:?} over 1.0");
            // A far fragment is the near one's opposite only where the two
            // values straddle the stored one, which 0.1 and 0.9 both do.
            assert_eq!(passes(op, 0.1, far), passes(op, 0.9, 0.0), "{op:?}");
        }
        // What the console states for a reversed-Z shadow pass: `GREATER`
        // accepts the near plane, `LESS` accepts the far one.
        assert!(passes(O::GREATER, 0.9, far));
        assert!(!passes(O::LESS, 0.9, far));
        assert!(passes(O::LESS, 0.1, range(false).1));
        assert!(!passes(O::GREATER, 0.1, range(false).1));
        // A function D3D12 does not have is refused, and zero is "not
        // stated", which is less-or-equal.
        assert!(compare(9).is_err());
        assert_eq!(compare(0).unwrap(), O::LESS_OR_EQUAL);
    }
}
