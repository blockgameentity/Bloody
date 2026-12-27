//! Depth bias and the viewport's depth range: the two pieces of rasterizer
//! state a D3D12 title states in numbers Vulkan reads differently.
//!
//! D3D12's `D3D12_RASTERIZER_DESC` biases a fragment's depth by
//! `DepthBias * unit + SlopeScaledDepthBias * slope`, where `unit` is the
//! depth format's own resolvable difference and `DepthBias` is an integer in
//! those units. Vulkan's `VkPipelineRasterizationStateCreateInfo` has the same
//! three numbers as floats: `depthBiasConstantFactor` is scaled by the
//! implementation by `r`, the format's minimum resolvable difference: `2^-n` for
//! an n-bit UNORM format, `2^(e - 23)` for a float one with `e` the exponent of
//! the primitive's largest depth. Those are D3D12's own units, so the
//! translation is `DepthBias` itself, and dividing it by 255, 65535 or
//! `2^24 - 1` (or multiplying a float format's factor by one) is the mistake
//! this module exists to make impossible to state.
//!
//! The one number that does change is a constant on a depth format the host
//! stands in for with another ([`bias`]). The comparison sampler a shadow atlas
//! reads through is [`shadow`].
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
/// The same winding: the viewport is flipped in y (`crate::stream::handles::viewport`) so that the picture is upright,
/// and both APIs judge winding on the displayed picture (`raster_mode` tests it against the specification's area).
pub fn front_face(counter_clockwise: bool) -> vk::FrontFace {
    match counter_clockwise {
        true => vk::FrontFace::COUNTER_CLOCKWISE,
        false => vk::FrontFace::CLOCKWISE,
    }
}

/// Whether Vulkan clamps a fragment outside the frustum, given D3D12's
/// `DepthClipEnable`.
///
/// Without `VK_EXT_depth_clip_enable`, Vulkan has no separate depth-clip switch:
/// core spec "Primitive Clipping" states that `depthClampEnable = VK_TRUE` both
/// disables depth clipping against the near/far planes and clamps fragment depth
/// to `[min(minDepth, maxDepth), max(minDepth, maxDepth)]`; `VK_FALSE` enables
/// clipping and disables clamping. Handing `DepthClipEnable` to `depthClampEnable`
/// unchanged inverts it. The two are not quite each other on x/y: Vulkan's clamp
/// covers z only, where D3D12 also stops clipping x and y only with viewport-off
/// modes.
pub fn depth_clamp(depth_clip_enable: bool) -> bool {
    !depth_clip_enable
}

/// The Vulkan `(depthClampEnable, depthClipEnable)` pair for D3D12's
/// `DepthClipEnable` (`None` = old host state: clip on, clamp off).
///
/// D3D12 always clamps fragment depth to `[min(MinDepth, MaxDepth), max(MinDepth, MaxDepth)]`
/// after the pixel shader whether `DepthClipEnable` is `TRUE` or `FALSE`; `DepthClipEnable`
/// only controls near/far clipping (`0 <= z_c <= w_c`).
///
/// With `VK_EXT_depth_clip_enable`, Vulkan decouples clipping from clamping
/// (`VK_EXT_depth_clip_enable`: `depthClipEnable` controls depth clipping
/// independently of `depthClampEnable`), so when both `depthClamp` and
/// `depth_clip_enable` are available:
/// - `Some(true)` -> `(Some(true), Some(true))` (clip near/far AND clamp post-PS depth)
/// - `Some(false)` -> `(Some(true), Some(false))` (no near/far clip, clamp depth)
///
/// Without `VK_EXT_depth_clip_enable`, `depthClampEnable = VK_TRUE` disables
/// clipping as well as enabling clamping (Vulkan spec "Primitive Clipping"), so
/// `Some(true)` must keep `depthClampEnable = false` to preserve clipping.
/// Without `VkPhysicalDeviceFeatures::depthClamp`, `depthClampEnable` must be
/// `false` (`VUID-vkCmdSetDepthClampEnableEXT-depthClamp-07449`).
///
/// A `None` element means the device lacks that EDS3 dynamic state bit.
pub fn depth_clip_pair(
    d3d_depth_clip_enable: Option<bool>,
    has_clamp_dyn: bool,
    has_clamp_feat: bool,
    has_clip_dyn: bool,
) -> (Option<bool>, Option<bool>) {
    let Some(clip_on) = d3d_depth_clip_enable else {
        return (has_clamp_dyn.then_some(false), has_clip_dyn.then_some(true));
    };
    let clamp = has_clamp_dyn.then(|| {
        if !has_clamp_feat {
            false
        } else if has_clip_dyn {
            // D3D12 always clamps to the viewport depth range after the pixel shader.
            true
        } else {
            // Without `VK_EXT_depth_clip_enable`, depthClampEnable also turns clipping off.
            depth_clamp(clip_on)
        }
    });
    let clip = has_clip_dyn.then_some(clip_on);
    (clamp, clip)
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
/// (`D3D12_DEFAULT_DEPTH_BIAS_CLAMP`), a positive one is the largest bias and a
/// negative one the smallest, in both APIs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    /// D3D12 `DepthBias`: whole units of the depth format's fixed-point value.
    pub constant: f32,
    /// D3D12 `DepthBiasClamp`: the bound on its side of zero, `0.0` for none.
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
    /// The sign says which side it bounds (`min(bias, clamp)` above zero,
    /// `max(bias, clamp)` below) in D3D12 and in Vulkan, so it is kept.
    pub fn clamp_factor(&self) -> Option<f32> {
        match self.clamp {
            0.0 => None,
            c if c.is_finite() => Some(c),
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
    /// it, as both APIs define it: bounded on the clamp's side only.
    pub fn within_clamp(&self, offset: f32) -> f32 {
        match self.clamp_factor() {
            None => offset,
            Some(clamp) if clamp > 0.0 => offset.min(clamp),
            Some(clamp) => offset.max(clamp),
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

    /// A clamp of zero is "no clamp", and a clamp bounds the bias on its own side.
    ///
    /// D3D12: `if (DepthBiasClamp > 0) Bias = min(DepthBiasClamp, Bias) else if (DepthBiasClamp < 0)
    /// Bias = max(DepthBiasClamp, Bias)`; Vulkan's `o` is the same. Taking the magnitude would leave a
    /// negative bias with a negative clamp unbounded.
    #[test]
    fn a_clamp_of_zero_is_none_and_a_clamp_bounds_its_own_side() {
        let none = DepthBias::from_d3d12(-3.0, 0.0, 1.25);
        assert_eq!(none.clamp_factor(), None);
        assert_eq!([-1e9, 0.0, 1e9].map(|o| none.within_clamp(o)), [-1e9, 0.0, 1e9]);
        let up = DepthBias::from_d3d12(1.0, 0.5, 1.25);
        assert_eq!(up.clamp_factor(), Some(0.5));
        assert_eq!([2.0, 0.25, -2.0].map(|o| up.within_clamp(o)), [0.5, 0.25, -2.0]);
        let down = DepthBias::from_d3d12(-1.0, -0.5, -1.25);
        assert_eq!(down.clamp_factor(), Some(-0.5));
        assert_eq!([-2.0, -0.25, 2.0].map(|o| down.within_clamp(o)), [-0.5, -0.25, 2.0]);
        // Not a number is no clamp rather than a poisoned one.
        assert_eq!(DepthBias::from_d3d12(1.0, f32::NAN, 0.0).clamp_factor(), None);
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

    /// A pipeline bakes no bias: every list of dynamic states leaves both the enable and the numbers to the recorder,
    /// which states one or the other for every pass (`dynamic::DynamicState::DepthBias`).
    #[test]
    fn a_pipeline_bakes_no_bias_and_leaves_it_to_the_recorder() {
        let raster = crate::pipeline::raster_state();
        assert_eq!(raster.depth_bias_enable, vk::FALSE);
        assert_eq!(raster.depth_bias_constant_factor, 0.0);
        assert_eq!(raster.depth_bias_slope_factor, 0.0);
        assert_eq!(raster.depth_bias_clamp, 0.0);
        for state in [vk::DynamicState::DEPTH_BIAS_ENABLE, vk::DynamicState::DEPTH_BIAS] {
            assert!(crate::dynamic::PIPELINE_STATES.contains(&state));
        }
    }

    #[test]
    fn depth_clip_pair_respects_d3d12_and_vulkan_semantics() {
        // Both EDS3 depthClampEnable + core depthClamp + VK_EXT_depth_clip_enable:
        // D3D12 always clamps after the PS, and depthClipEnable independently controls clipping.
        assert_eq!(depth_clip_pair(Some(true), true, true, true), (Some(true), Some(true)));
        assert_eq!(depth_clip_pair(Some(false), true, true, true), (Some(true), Some(false)));
        assert_eq!(depth_clip_pair(None, true, true, true), (Some(false), Some(true)));
        // Without VK_EXT_depth_clip_enable, depthClampEnable=true also disables clipping.
        assert_eq!(depth_clip_pair(Some(true), true, true, false), (Some(false), None));
        assert_eq!(depth_clip_pair(Some(false), true, true, false), (Some(true), None));
        assert_eq!(depth_clip_pair(None, true, true, false), (Some(false), None));
        // Without core depthClamp feature, depthClampEnable must stay false (VUID-07449).
        assert_eq!(depth_clip_pair(Some(true), true, false, true), (Some(false), Some(true)));
        assert_eq!(depth_clip_pair(Some(false), true, false, true), (Some(false), Some(false)));
        assert_eq!(depth_clip_pair(Some(false), true, false, false), (Some(false), None));
        // Without EDS3 depthClampEnable dynamic state.
        assert_eq!(depth_clip_pair(Some(true), false, false, true), (None, Some(true)));
        assert_eq!(depth_clip_pair(Some(false), false, false, true), (None, Some(false)));
        assert_eq!(depth_clip_pair(Some(false), false, false, false), (None, None));
        assert_eq!(depth_clip_pair(None, false, false, false), (None, None));
    }
}
