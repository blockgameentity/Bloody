//! Depth bias and the viewport's depth range: the two pieces of rasterizer
//! state a D3D12 title states in numbers Vulkan reads differently.
//!
//! D3D12's `D3D12_RASTERIZER_DESC` biases a fragment's depth by
//! `DepthBias * unit + SlopeScaledDepthBias * slope`, where `unit` is the
//! depth format's own resolvable difference and `DepthBias` is an integer in
//! those units. Vulkan's `VkPipelineRasterizationStateCreateInfo` has the same
//! three numbers as floats: `depthBiasConstantFactor` is scaled by the
//! implementation for a UNORM depth format (by `r`, the format's maximum,
//! which is `2^24 - 1` for a 24-bit UNORM) and is already in float units for a
//! float format. Those are the *same* unit — a UNORM depth texel — so the
//! translation is `DepthBias` itself, and dividing it by 255, 65535 or
//! `2^24 - 1` (or multiplying a float format's factor by one) is the mistake
//! this module exists to make impossible to state.
//!
//! `DepthBias` above states the console's numbers as this host carries them,
//! which is the whole translation for a fixed-point target. A *float* target
//! needs one this host could not otherwise write down — the exponent of the
//! largest depth the pass writes — and that, with the approximation chosen
//! where it runs out and `VK_EXT_depth_bias_control`, is [`bias`]. The
//! comparison sampler a shadow atlas reads through is [`shadow`].
//!
//! The viewport's `min_depth`/`max_depth` are the other half: Vulkan takes the
//! depth range as given, so a reversed-Z projection (near at 1.0, far at 0.0)
//! is a viewport whose `min_depth` is greater than its `max_depth`, and the
//! range is inverted rather than refused.

use ash::vk;

pub mod bias;
pub mod shadow;

/// Whether a Vulkan depth format's texels are UNORM, which is the format for
/// which Vulkan scales the constant factor by the format's maximum.
///
/// Takes the format's number, not an `ash` type, so a caller that recorded the
/// number asks with it (`crate::format::texel_kind` takes one the same way).
pub fn is_unorm_depth(bits: i32) -> bool {
    use ash::vk::Handle as _;
    use vk::Format as F;
    matches!(
        vk::Format::from_raw(bits),
        F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT
    )
}

/// The console's cull mode (`D3D12_CULL_MODE`), as Vulkan's flags.
///
/// D3D12's numbering: 1 none, 2 front, 3 back. Both enumerations name the same
/// face and mean the same thing by it, so this is a straight reading and not a
/// swap. Zero is not "unstated" here — D3D12 has no zero — so a zero reaching
/// this is a description the title never filled, and it is refused by name
/// rather than read as "both faces": a cull mode silently taken as `NONE`
/// draws the inside of every model instead of failing where it can be seen.
pub fn cull(d3d: u32) -> Result<vk::CullModeFlags, String> {
    Ok(match d3d {
        1 => vk::CullModeFlags::NONE,
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        other => {
            return Err(format!(
                "cull mode {other} is not one of 1-3 (none, front, back)"
            ));
        }
    })
}

/// Which winding is a front face, given D3D12's `FrontCounterClockwise`.
///
/// The viewport here is flipped in y (`crate::stream::handles::viewport`, so the
/// console's top-left stays the top-left), and Vulkan decides facing from a
/// polygon's signed area in *framebuffer* coordinates: the flip reverses that
/// sign, so the console's clockwise front is counter-clockwise here and D3D12's
/// flag names the other winding. Reading the flag into `vk::FrontFace` as it
/// stands is the mistake this exists to prevent: once a cull mode is live,
/// every face is culled the wrong way round — a model showing its inside, or
/// nothing at all where a surface was meant to be.
pub fn front_face(counter_clockwise: bool) -> vk::FrontFace {
    match counter_clockwise {
        true => vk::FrontFace::CLOCKWISE,
        false => vk::FrontFace::COUNTER_CLOCKWISE,
    }
}

/// Whether Vulkan clamps a fragment outside the frustum, given D3D12's
/// `DepthClipEnable`.
///
/// Vulkan has no depth-clip switch: a pipeline has a depth *clamp*, and on is
/// the console's clip off (`false` in a `D3D12_RASTERIZER_DESC`, which a decal
/// and a shadow-volume trick both ask for). Handing `DepthClipEnable` to
/// `depthClampEnable` unchanged inverts it, so every pipeline clamps and a
/// title that asked for the clip has its geometry smeared along the far plane
/// instead of cut. The two are not quite each other: Vulkan's clamp covers z
/// only, where D3D12 also stops clipping x and y.
pub fn depth_clamp(depth_clip_enable: bool) -> bool {
    !depth_clip_enable
}

/// `D3D12_FILL_MODE` as a polygon mode.
///
/// 3 is SOLID and is every pipeline this tree makes. 2 is WIREFRAME, which
/// Vulkan has only under the device's `fillModeNonSolid` feature; it is refused
/// by name — and the name is the flag a caller must enable — rather than drawn
/// as a fill. A wireframe quietly filled paints over the frame it was meant to
/// outline, which looks like a shading bug and not like missing state.
pub fn polygon_mode(d3d: u32) -> Result<vk::PolygonMode, String> {
    match d3d {
        3 => Ok(vk::PolygonMode::FILL),
        2 => Err(
            "fill mode 2 (WIREFRAME) needs the device's fillModeNonSolid feature, which \
                  no pipeline here declares"
                .to_owned(),
        ),
        other => Err(format!(
            "fill mode {other} is not one of 2-3 (wireframe, solid)"
        )),
    }
}

/// The whole of a reversed-Z depth range: the near plane at 1.0, the far plane
/// at 0.0.
pub const DEPTH_RANGE_REVERSED: (f32, f32) = (1.0, 0.0);
/// The whole of an ordinary depth range.
pub const DEPTH_RANGE: (f32, f32) = (0.0, 1.0);

/// A rasterizer's three bias numbers, in D3D12's own spelling and Rust's
/// floats.
///
/// `clamp` is D3D12's `DepthBiasClamp` where `0.0` is "no clamp"
/// (`D3D12_DEFAULT_DEPTH_BIAS_CLAMP`), and a non-zero one bounds the bias's
/// magnitude in both directions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    /// D3D12 `DepthBias`: whole units of the depth format's fixed-point value.
    pub constant: f32,
    /// D3D12 `DepthBiasClamp`: the largest bias either way, `0.0` for none.
    pub clamp: f32,
    /// D3D12 `SlopeScaledDepthBias`: a float scale of the fragment's slope.
    pub slope: f32,
}

impl DepthBias {
    /// No bias at all: D3D12's own defaults.
    pub const NONE: Self = Self {
        constant: 0.0,
        clamp: 0.0,
        slope: 0.0,
    };

    /// A `D3D12_RASTERIZER_DESC`'s three numbers, as this host states them.
    pub fn from_d3d12(constant: f32, clamp: f32, slope: f32) -> Self {
        Self {
            constant,
            clamp,
            slope,
        }
    }

    /// `depthBiasConstantFactor` for a depth target in `depth_format`.
    ///
    /// The same number for a UNORM format and a float one: the UNORM case is
    /// what the constant's integer unit means, and Vulkan does that scaling
    /// itself. `depth_format` is taken so the answer is asked per target, not
    /// so the answer may differ.
    pub fn constant_factor(&self, depth_format: i32) -> f32 {
        let _ = is_unorm_depth(depth_format);
        self.constant
    }

    /// `depthBiasSlopeFactor`: a float in D3D12 and a float in Vulkan.
    pub fn slope_factor(&self) -> f32 {
        self.slope
    }

    /// `depthBiasClamp`, `None` where D3D12 says "no clamp".
    ///
    /// A negative clamp is the same clamp as its magnitude: the bound is on
    /// the bias's size, and D3D12 states it non-negative.
    pub fn clamp_factor(&self) -> Option<f32> {
        match self.clamp {
            0.0 => None,
            c if c.is_finite() => Some(c.abs()),
            _ => None,
        }
    }

    /// Whether a `vkCmdSetDepthBiasEnable` should say on: D3D12 applies bias
    /// when the constant or the slope is non-zero, and a clamp alone is not
    /// bias, it only bounds one.
    pub fn enabled(&self) -> bool {
        self.constant != 0.0 || self.slope != 0.0
    }

    /// The bias `offset` (constant plus slope-scaled part) as the clamp leaves
    /// it: bounded in both directions, or untouched with no clamp.
    pub fn within_clamp(&self, offset: f32) -> f32 {
        match self.clamp_factor() {
            None => offset,
            Some(clamp) => offset.clamp(-clamp, clamp),
        }
    }
}

/// Whether `viewport`'s depth range is inverted, which is a reversed-Z
/// projection's viewport rather than a mistake.
pub fn is_reversed(viewport: &vk::Viewport) -> bool {
    viewport.min_depth > viewport.max_depth
}

/// A depth range Vulkan can be given, or `None` for one it cannot: outside
/// `0.0..=1.0`, or not a number.
///
/// An inverted range is **not** refused. Vulkan defines the depth range as
/// `[minDepth, maxDepth]`, so `(1.0, 0.0)` is the whole of a reversed-Z
/// buffer, and turning it back into `(0.0, 1.0)` inverts every fragment's
/// depth against a reversed-Z projection: the far plane wins the compare
/// everywhere and the scene's near geometry disappears.
pub fn depth_range(min_depth: f32, max_depth: f32) -> Option<(f32, f32)> {
    let ok = |d: f32| d.is_finite() && (0.0..=1.0).contains(&d);
    (ok(min_depth) && ok(max_depth)).then_some((min_depth, max_depth))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    fn viewport(min_depth: f32, max_depth: f32) -> vk::Viewport {
        vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            min_depth,
            max_depth,
        }
    }

    /// A constant bias is a float of the depth format's own unit, not a UNORM
    /// texel to be rescaled.
    ///
    /// The wrong behaviour: dividing `DepthBias` by the format's maximum
    /// (`2^24 - 1` for `D24_UNORM_S8_UINT`, 255, 65535) on the way to
    /// `depthBiasConstantFactor`, which Vulkan already scales for a UNORM
    /// depth format. A title's `-3` then biases by three hundred-millionths
    /// of a texel — no bias at all — so the shadow decal it pushed a
    /// millimetre off its surface z-fights, or the polygon offset it asked
    /// for is invisible and the decal is rejected instead.
    #[test]
    fn a_constant_bias_is_the_float_the_title_stated() {
        use vk::Format as F;
        let bias = DepthBias::from_d3d12(-3.0, 0.0, 1.25);
        for format in [
            F::D32_SFLOAT,
            F::D24_UNORM_S8_UINT,
            F::D16_UNORM,
            F::D32_SFLOAT_S8_UINT,
        ] {
            assert_eq!(
                bias.constant_factor(format.as_raw() as i32),
                -3.0,
                "{format:?}: the same number, the format does the scaling"
            );
        }
        // A float format is not rescaled either, and the two do not diverge.
        assert_eq!(
            bias.constant_factor(F::D32_SFLOAT.as_raw() as i32),
            bias.constant_factor(F::D24_UNORM_S8_UINT.as_raw() as i32)
        );
        // Which formats are the UNORM ones, so the question above has an
        // answer that is not "whichever is passed in".
        assert!(is_unorm_depth(F::D24_UNORM_S8_UINT.as_raw() as i32));
        assert!(is_unorm_depth(F::D16_UNORM.as_raw() as i32));
        assert!(is_unorm_depth(F::X8_D24_UNORM_PACK32.as_raw() as i32));
        assert!(!is_unorm_depth(F::D32_SFLOAT.as_raw() as i32));
        assert!(!is_unorm_depth(F::D32_SFLOAT_S8_UINT.as_raw() as i32));
        // The slope scale is a float in both APIs and is passed through.
        assert_eq!(bias.slope_factor(), 1.25);
        // No bias at all is D3D12's default, and states nothing.
        assert!(!DepthBias::NONE.enabled());
        assert_eq!(DepthBias::NONE.clamp_factor(), None);
        assert!(bias.enabled());
        // A clamp alone does not turn bias on: it only bounds one.
        assert!(!DepthBias::from_d3d12(0.0, 0.5, 0.0).enabled());
    }

    /// A clamp of zero is "no clamp", and a clamp bounds the bias in both
    /// directions.
    ///
    /// The wrong behaviour: handing `0.0` to `depthBiasClamp` as a real bound,
    /// which clamps every fragment's bias to zero and turns the title's depth
    /// bias off without a word; or bounding only the positive side, so a
    /// negative bias (a decal pushed towards the camera) runs unbounded and
    /// punches through the geometry it sits on.
    #[test]
    fn a_clamp_of_zero_is_none_and_a_clamp_bounds_both_ways() {
        // Zero: no clamp, and the offset is untouched whatever its size.
        let none = DepthBias::from_d3d12(-3.0, 0.0, 1.25);
        assert_eq!(none.clamp_factor(), None);
        assert_eq!(none.within_clamp(-1e9), -1e9);
        assert_eq!(none.within_clamp(1e9), 1e9);
        assert_eq!(none.within_clamp(0.0), 0.0);

        // Non-zero: both directions, and the magnitude is the bound.
        let clamped = DepthBias::from_d3d12(-3.0, 0.5, 1.25);
        assert_eq!(clamped.clamp_factor(), Some(0.5));
        assert_eq!(clamped.within_clamp(2.0), 0.5);
        assert_eq!(clamped.within_clamp(-2.0), -0.5);
        assert_eq!(
            clamped.within_clamp(0.25),
            0.25,
            "inside the clamp is untouched"
        );
        assert_eq!(clamped.within_clamp(f32::NEG_INFINITY), -0.5);
        // A negative clamp is the same bound as its magnitude; a clamp that is
        // not a number is no clamp rather than a poisoned one.
        assert_eq!(
            DepthBias::from_d3d12(1.0, -0.5, 0.0).clamp_factor(),
            Some(0.5)
        );
        assert_eq!(
            DepthBias::from_d3d12(1.0, f32::NAN, 0.0).clamp_factor(),
            None
        );
    }

    /// A reversed-Z viewport keeps near at 1.0 and far at 0.0, and is not
    /// turned back into 0..1 nor swapped into an ordinary range.
    ///
    /// The wrong behaviour: normalising `min_depth`/`max_depth` with a swap,
    /// so a reversed-Z projection's whole range collapses onto 0..1 against a
    /// buffer cleared to 0: every fragment lands on the far plane, the
    /// `GREATER` compare the title uses rejects all of them, and a scene with
    /// its depth buffer perfect comes out with only its sky in it.
    #[test]
    fn a_reversed_z_viewport_is_the_title_range_not_a_normalised_one() {
        let range = DepthBias::NONE; // independent of bias: the range is the viewport's
        assert_eq!(range.clamp_factor(), None);
        let reversed = viewport(DEPTH_RANGE_REVERSED.0, DEPTH_RANGE_REVERSED.1);
        assert!(is_reversed(&reversed), "near at 1.0 is beyond far at 0.0");
        assert_eq!((reversed.min_depth, reversed.max_depth), (1.0, 0.0));
        let ordinary = viewport(DEPTH_RANGE.0, DEPTH_RANGE.1);
        assert!(!is_reversed(&ordinary));

        // The range the pass would take is the one the title stated, inverted
        // and all.
        assert_eq!(depth_range(1.0, 0.0), Some((1.0, 0.0)));
        assert_eq!(depth_range(0.0, 1.0), Some((0.0, 1.0)));
        // A partial reversed range is a title's own sub-range, kept as it is.
        assert_eq!(depth_range(1.0, 0.5), Some((1.0, 0.5)));
        assert_eq!(depth_range(0.5, 0.0), Some((0.5, 0.0)));
        // A range Vulkan cannot take is refused rather than inverted or
        // clamped into a picture of the wrong thing.
        for bad in [
            (-0.1, 1.0),
            (0.0, 1.1),
            (f32::NAN, 1.0),
            (0.0, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
        ] {
            assert_eq!(depth_range(bad.0, bad.1), None, "{bad:?}");
        }
        // A degenerate range (one plane) is legal and is not a refusal.
        assert_eq!(depth_range(0.5, 0.5), Some((0.5, 0.5)));
    }

    /// Bias is not static state here, and nothing turns it on: the gap, pinned.
    ///
    /// The wrong behaviour this guards: baking a bias into every pipeline (so a
    /// pass that wanted none still offset its depth and the title's overlay
    /// sinks behind the geometry it drew over), or declaring the bias dynamic
    /// without a recorder that sets it — Vulkan then takes the pipeline's zero
    /// and a title's `RSSetDepthBias` biases nothing at all. What the tree
    /// does: the three numbers are recorded per pipeline in the book
    /// (`pipeline::known`) and no call states them, so a title's bias has no
    /// effect on this host yet. When one does, this test is what changes.
    #[test]
    fn a_pipeline_states_no_bias_and_the_recorder_states_none_yet() {
        let raster = crate::pipeline::raster_state();
        assert_eq!(raster.depth_bias_enable, vk::FALSE);
        assert_eq!(raster.depth_bias_constant_factor, 0.0);
        assert_eq!(raster.depth_bias_slope_factor, 0.0);
        assert_eq!(raster.depth_bias_clamp, 0.0);
        let dynamic = crate::dynamic::PIPELINE_STATES;
        assert!(
            !dynamic.contains(&vk::DynamicState::DEPTH_BIAS),
            "no recorder sets it yet"
        );
        assert!(
            !dynamic.contains(&vk::DynamicState::DEPTH_BIAS_ENABLE),
            "nor does one enable it"
        );
    }
}
