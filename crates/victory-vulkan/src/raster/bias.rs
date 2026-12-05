//! The console's depth bias in Vulkan's numbers: the constant's unit, the
//! slope scale, the clamp, and the one place the two APIs cannot say the same
//! number.
//!
//! D3D12 biases a fragment's depth by
//!
//! ```text
//! DepthBias * unit + SlopeScaledDepthBias * max(|dz/dx|, |dz/dy|)
//! ```
//!
//! where `unit` is the depth format's own:
//!
//! - **A fixed-point (UNORM) format**: one least significant bit of the range,
//!   `2^-24`-style — `1/(2^24 - 1)` for `D24_UNORM_S8_UINT`, `1/65535` for
//!   `D16_UNORM`. Vulkan scales `depthBiasConstantFactor` by `r` for such a
//!   format itself, and `r` is that same minimum resolvable difference, so the
//!   console's number passes through unchanged ([`Unit::Unorm`],
//!   [`Representation::Format`]).
//! - **A float format**: `2^(exponent(max z) - 23)` — the last mantissa bit of
//!   the *largest* depth the primitive writes, which is a per-primitive value
//!   that neither a pipeline nor `vkCmdSetDepthBias` carries. That is the gap
//!   this module is about.
//!
//! ## The approximation, stated
//!
//! [`translate`] takes `max_z_exponent`, the exponent of the largest depth the
//! pass writes (0 for a reversed-Z near plane's 1.0, -1 for a `0.5..1.0`
//! range). A caller that knows it gets D3D12's own product; one that does not
//! passes 0 and is told so by [`Exactness::ExponentAssumed`], meaning the
//! answer is the console's up to a factor of two in the bias per unit of
//! exponent.
//!
//! For a float target the host then needs a way to *state* a depth-space
//! number, and core Vulkan has none: `r` for a float format is
//! implementation-defined, so a constant factor is scaled by an unknown. Two
//! cases:
//!
//! - `VK_EXT_depth_bias_control` with `depthBiasExact` ([`Support::exact`]):
//!   [`Representation::Float`] states the number in the depth range's own
//!   units and forbids the implementation that approximation, so the factor
//!   reaches the fragment as D3D12's product. This is the exact path.
//! - No such device ([`Exactness::UnormUnitAssumed`]): the depth-space number
//!   is divided by an assumed `r` of `2^-24`, the fixed-point unit the
//!   console's own UNORM rule uses, so the constant grows by a factor of
//!   `2^24` before the implementation multiplies it by its own `r`. An
//!   implementation whose `r` for a float format is `2^-23` therefore biases
//!   by **twice** the console's depth value, and one whose `r` is `2^-24` by
//!   exactly it: the fallback is between one and two times the console's
//!   bias, never less and never a scale factor away. Passing the console's
//!   number through untouched instead would be off by `2^23` when the
//!   implementation turned out to be `2^-23`, which is the failure this
//!   approximation exists to stay away from.
//!
//! The slope scale needs no translation: both APIs multiply it by the
//! fragment's slope in depth-range units. The clamp needs none either, and it
//! is **not** scaled with the constant: `D3D12_DEFAULT_DEPTH_BIAS_CLAMP` is
//! `0.0` and means "no clamp" in both APIs, and a non-zero clamp bounds the
//! finished bias, which is a depth value, not a count of units.
//!
//! Nothing here records a command. Whether a bias reaches Vulkan at all is
//! `raster`'s complaint and `docs/vulkan-dynamic-state.md`'s: no call states
//! one yet. This is the CPU side, table-tested, and the wiring is the named
//! next step.

use ash::vk;

use super::{DEPTH_RANGE, DEPTH_RANGE_REVERSED, DepthBias};

/// How big one unit of a title's `DepthBias` is on a given depth target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A fixed-point format: one unit is its least significant bit, so Vulkan
    /// states the number unchanged in [`Representation::Format`].
    Unorm {
        /// How many bits the format's depth value has (24, or 16).
        bits: u32,
    },
    /// A float format: one unit is `2^(exponent(max z) - mantissa)` of the
    /// range, a per-primitive number no state command carries.
    Float {
        /// The mantissa's width: 23 for `D32_SFLOAT`.
        mantissa_bits: u32,
    },
}

/// What the host device can say about a bias, from `device::Extensions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Support {
    /// `VK_EXT_depth_bias_control` was enabled (`depthBiasControl`).
    pub control: bool,
    /// ... with `depthBiasExact`, which forbids the implementation's own
    /// approximation of the number.
    pub exact: bool,
}

impl Support {
    /// A device with no bias control at all: Vulkan core, format-scaled.
    pub const NONE: Self = Self {
        control: false,
        exact: false,
    };

    /// What this device offers. `exact` needs the extension itself, so a
    /// feature bit without it is not an exact path.
    pub fn of(extensions: &crate::device::Extensions) -> Self {
        Self {
            control: extensions.depth_bias_control,
            exact: extensions.depth_bias_control && extensions.depth_bias_exact,
        }
    }
}

/// How the constant factor is read by the implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Representation {
    /// Scaled by the depth format's least representable value (Vulkan core).
    Format,
    /// `VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT`: the factor is a depth value
    /// already and is not rescaled.
    Float,
}

/// How close the answer is to the console's own number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exactness {
    /// The two APIs name the same quantity: a UNORM target's unit is the
    /// format's, and a float target's number is stated exactly.
    Exact,
    /// The console would scale by `2^(exponent(max z) - mantissa)`, and the
    /// caller's `max_z_exponent` was used: a wrong one is a factor of two.
    ExponentAssumed,
    /// The device cannot state a float-unit bias, so the depth-space number
    /// was divided by an assumed `r` of `2^-24` (see the module doc).
    UnormUnitAssumed,
}

/// A title's bias in the numbers a Vulkan call takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Translated {
    /// `vkCmdSetDepthBias`'s `depthBiasConstantFactor`.
    pub constant_factor: f32,
    /// ... `depthBiasSlopeFactor`: the console's own, unscaled.
    pub slope_factor: f32,
    /// ... `depthBiasClamp`, `None` for "no clamp".
    pub clamp: Option<f32>,
    /// What the constant factor's number means to the implementation.
    pub representation: Representation,
    /// How close to the console's number this is.
    pub exactness: Exactness,
    /// Whether an enable should say on: D3D12 biases when the constant or the
    /// slope is non-zero.
    pub enabled: bool,
}

/// Which unit a Vulkan depth format's bias is counted in.
///
/// A format that is not a depth format is refused by name: a colour target has
/// no bias, and reading one as depth would scale a title's number by a
/// quantity that means nothing.
pub fn unit(depth_format: i32) -> Result<Unit, String> {
    use ash::vk::Handle as _;
    use vk::Format as F;
    Ok(match vk::Format::from_raw(depth_format) {
        F::D16_UNORM | F::D16_UNORM_S8_UINT => Unit::Unorm { bits: 16 },
        F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => Unit::Unorm { bits: 24 },
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Unit::Float { mantissa_bits: 23 },
        other => {
            return Err(format!(
                "{other:?} is not a depth format: a bias is counted in a depth target's units"
            ));
        }
    })
}

/// A title's three bias numbers for a depth target, as Vulkan states them on a
/// device offering `support`.
///
/// `max_z_exponent` is the exponent of the largest depth the pass writes, which
/// D3D12's float-format rule scales by; it is ignored for a fixed-point format,
/// where the unit is the format's own.
pub fn translate(
    bias: DepthBias,
    depth_format: i32,
    max_z_exponent: i32,
    support: Support,
) -> Result<Translated, String> {
    let (constant_factor, representation, exactness) = match unit(depth_format)? {
        // Vulkan does the fixed-point scaling itself, with the same unit.
        Unit::Unorm { .. } => (bias.constant, Representation::Format, Exactness::Exact),
        Unit::Float { mantissa_bits } => {
            let mantissa = mantissa_bits as i32;
            // D3D12: `DepthBias * 2^(exponent(max z) - mantissa)` in depth
            // range units, which is what `FLOAT` representation adds as-is.
            let depth_units = bias.constant * 2f32.powi(max_z_exponent - mantissa);
            if support.exact {
                (
                    depth_units,
                    Representation::Float,
                    Exactness::ExponentAssumed,
                )
            } else {
                // Undo an assumed `r` of `2^-(mantissa + 1)`: the console's
                // fixed-point unit, so an exponent of -1 reproduces the
                // console's number unchanged.
                let factor = depth_units * 2f32.powi(mantissa + 1);
                (factor, Representation::Format, Exactness::UnormUnitAssumed)
            }
        }
    };
    Ok(Translated {
        constant_factor,
        slope_factor: bias.slope,
        clamp: bias.clamp_factor(),
        representation,
        exactness,
        enabled: bias.enabled(),
    })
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

    fn f(format: F) -> i32 {
        format.as_raw() as i32
    }

    /// A UNORM bias is one format unit, and a float one is the console's
    /// `2^(exponent - 23)`, through both the exact path and the fallback.
    #[test]
    fn a_bias_is_the_formats_unit_and_the_exponents_power() {
        let bias = DepthBias::from_d3d12(-3.0, 0.0, 1.25);
        let exact = Support {
            control: true,
            exact: true,
        };
        // Every fixed-point format: the number is the console's own.
        for format in [F::D16_UNORM, F::D24_UNORM_S8_UINT, F::X8_D24_UNORM_PACK32] {
            let t = translate(bias, f(format), 7, exact).unwrap();
            assert_eq!(t.constant_factor, -3.0, "{format:?}");
            assert_eq!(t.representation, Representation::Format);
            assert_eq!(t.exactness, Exactness::Exact);
            assert_eq!(t.slope_factor, 1.25);
            assert!(t.enabled);
        }
        assert_eq!(unit(f(F::D16_UNORM)), Ok(Unit::Unorm { bits: 16 }));
        assert_eq!(unit(f(F::D24_UNORM_S8_UINT)), Ok(Unit::Unorm { bits: 24 }));
        assert_eq!(
            unit(f(F::D32_SFLOAT)),
            Ok(Unit::Float { mantissa_bits: 23 })
        );

        // A float format, with the exponent known and the extension present:
        // D3D12's own product, stated in depth units.
        let t = translate(bias, f(F::D32_SFLOAT), 0, exact).unwrap();
        assert_eq!(t.constant_factor, -3.0 * 2f32.powi(-23));
        assert_eq!(t.representation, Representation::Float);
        assert_eq!(t.exactness, Exactness::ExponentAssumed);
        // ... and -1 is the fixed-point unit, a quarter of the depth value.
        let t = translate(bias, f(F::D32_SFLOAT), -1, exact).unwrap();
        assert_eq!(t.constant_factor, -3.0 * 2f32.powi(-24));

        // Without the extension: the depth-space number divided by the
        // assumed `r` of 2^-24, so an exponent of -1 is the console's number.
        let plain = translate(bias, f(F::D32_SFLOAT), -1, Support::NONE).unwrap();
        assert_eq!(
            plain.constant_factor, -3.0,
            "the console's number, unscaled"
        );
        assert_eq!(plain.representation, Representation::Format);
        assert_eq!(plain.exactness, Exactness::UnormUnitAssumed);
        let plain = translate(bias, f(F::D32_SFLOAT), 0, Support::NONE).unwrap();
        assert_eq!(
            plain.constant_factor, -6.0,
            "one exponent up, so twice the bias"
        );
        // The two paths differ by exactly the assumed unit, and neither is
        // the console's number passed through untouched.
        assert_eq!(
            translate(bias, f(F::D32_SFLOAT), 0, Support::NONE)
                .unwrap()
                .constant_factor
                / translate(bias, f(F::D32_SFLOAT), 0, exact)
                    .unwrap()
                    .constant_factor,
            2f32.powi(24)
        );
        // No bias at all is no bias on any format.
        let none = translate(DepthBias::NONE, f(F::D32_SFLOAT_S8_UINT), 0, exact).unwrap();
        assert_eq!(none.constant_factor, 0.0);
        assert!(!none.enabled);
    }

    /// The exact path is chosen from the device's reported support and nothing
    /// else, and a control bit without `depthBiasExact` is not exact.
    #[test]
    fn the_exact_path_needs_the_extension_and_its_exact_bit() {
        use crate::device::Extensions;
        assert_eq!(Support::of(&Extensions::default()), Support::NONE);
        let control = Extensions {
            depth_bias_control: true,
            ..Extensions::default()
        };
        assert_eq!(
            Support::of(&control),
            Support {
                control: true,
                exact: false
            }
        );
        let exact = Extensions {
            depth_bias_control: true,
            depth_bias_exact: true,
            ..Extensions::default()
        };
        assert_eq!(
            Support::of(&exact),
            Support {
                control: true,
                exact: true
            }
        );
        // A feature bit that claims exactness without the extension is not a
        // path this backend takes.
        let orphan = Extensions {
            depth_bias_exact: true,
            ..Extensions::default()
        };
        assert!(!Support::of(&orphan).exact);
    }

    /// The clamp is a depth value, so it is never scaled with the constant,
    /// and zero is "no clamp" (`D3D12_DEFAULT_DEPTH_BIAS_CLAMP`).
    #[test]
    fn the_clamp_and_the_slope_are_depth_values_not_units() {
        let exact = Support {
            control: true,
            exact: true,
        };
        let clamped = DepthBias::from_d3d12(-0.5, 0.25, 2.0);
        for format in [F::D24_UNORM_S8_UINT, F::D32_SFLOAT] {
            let t = translate(clamped, f(format), 0, exact).unwrap();
            assert_eq!(t.clamp, Some(0.25), "{format:?}: the clamp is unscaled");
            assert_eq!(
                t.slope_factor, 2.0,
                "{format:?}: the slope is a float in both"
            );
        }
        // The constant moved by 2^23 and the clamp did not.
        assert_ne!(
            translate(clamped, f(F::D32_SFLOAT), 0, exact)
                .unwrap()
                .constant_factor,
            clamped.constant
        );
        // Zero is no clamp; a negative clamp is its magnitude; a clamp that
        // is not a number is no clamp.
        assert_eq!(DepthBias::from_d3d12(0.0, 0.0, 0.0).clamp_factor(), None);
        assert_eq!(
            translate(clamped, f(F::D16_UNORM), 0, exact).unwrap().clamp,
            Some(0.25)
        );
        let negative = DepthBias::from_d3d12(1.0, -1.5, 0.0);
        assert_eq!(negative.clamp_factor(), Some(1.5));
        assert_eq!(bias_nan_clamp(), None);
    }

    fn bias_nan_clamp() -> Option<f32> {
        DepthBias::from_d3d12(1.0, f32::NAN, 0.0).clamp_factor()
    }

    /// A format that is not a depth target is refused by name.
    #[test]
    fn a_colour_format_has_no_bias_unit() {
        for format in [F::R8G8B8A8_UNORM, F::B8G8R8A8_SRGB, F::UNDEFINED] {
            assert!(unit(f(format)).is_err(), "{format:?}");
            assert!(translate(DepthBias::NONE, f(format), 0, Support::NONE).is_err());
        }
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
