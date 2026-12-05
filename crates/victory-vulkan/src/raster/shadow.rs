//! A shadow atlas as a comparison sampler: the compare op and the border,
//! which are the two pieces of sampler state a depth comparison reads.
//!
//! A shadow pass samples a depth image with a comparison filter: the hardware
//! compares one reference value against the stored depth of each texel it
//! touches and returns the fraction that pass. Two numbers decide what that
//! fraction means.
//!
//! - **The compare op.** A reversed-Z atlas stores 1.0 at the near plane and
//!   0.0 at the far one, so the function that accepts a lit fragment is the
//!   `GREATER` family (D3D12's 5 and 7); an ordinary atlas takes `LESS` (2,
//!   4). The console states this both in a pipeline's depth state and in the
//!   three-bit field of a comparison sampler's words, in two numberings, and
//!   [`op`] folds both into Vulkan's `CompareOp`.
//! - **The border colour.** A texel outside the atlas is not shadowed, and an
//!   opaque **white** border is what says so; transparent black reads as "in
//!   shadow everywhere off the map", which draws a black band around every
//!   shadow the atlas touches. [`border`] is that table, and [`depth_clear`]
//!   is the same constant for the atlas' own cleared regions — where Vulkan's
//!   `BORDER_COLOR_FLOAT_OPAQUE_WHITE` decodes to `(1, 1, 1, 1)` in every
//!   comparison sampler's read, so the two agree.
//!
//! Nothing here creates a sampler. `image::SamplerDescription` carries no
//! compare op and no border (`docs/vulkan-dynamic-state.md`, section 2: the
//! backend's samplers are filter/address/mip only), so this is the CPU table
//! the wiring will read, and the wiring is the named next step.

use ash::vk;

use super::bias::{compare, passes};

/// The border a comparison sampler reads outside its atlas.
///
/// The default is the one a shadow atlas wants — `(1, 1, 1, 1)`, unshadowed —
/// so a sampler that does not say which kind of target it reads is lit at its
/// edge rather than black. The two other shadow-relevant colours are the ones
/// D3D12 names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Border {
    /// `BORDER_COLOR_FLOAT_OPAQUE_WHITE`: outside the atlas is unshadowed.
    #[default]
    OpaqueWhite,
    /// `BORDER_COLOR_FLOAT_TRANSPARENT_BLACK`: outside the atlas is shadowed.
    TransparentBlack,
    /// `BORDER_COLOR_FLOAT_OPAQUE_BLACK`.
    OpaqueBlack,
}

impl Border {
    /// The colour it decodes to, which is what a comparison sampler returns
    /// for a texel off the map.
    pub fn colour(self) -> [f32; 4] {
        match self {
            Border::OpaqueWhite => [1.0, 1.0, 1.0, 1.0],
            Border::TransparentBlack => [0.0, 0.0, 0.0, 0.0],
            Border::OpaqueBlack => [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// The `VkBorderColor` it is.
    pub fn vk(self) -> vk::BorderColor {
        match self {
            Border::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            Border::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            Border::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        }
    }

    /// A border from D3D12's `D3D12_STATIC_BORDER_COLOR` number: 0 transparent
    /// black, 1 opaque black, 2 opaque white. 3 is a custom colour a static
    /// sampler has no form for, and a number D3D12 does not have is refused by
    /// name rather than drawn as one of the three.
    pub fn from_d3d12(value: u32) -> Result<Border, String> {
        match value {
            0 => Ok(Border::TransparentBlack),
            1 => Ok(Border::OpaqueBlack),
            2 => Ok(Border::OpaqueWhite),
            3 => Err(
                "border colour 3 is a custom colour, which a static sampler cannot state \
                      in D3D12 or in Vulkan without an extension"
                    .to_owned(),
            ),
            other => Err(format!(
                "border colour {other} is not a D3D12_STATIC_BORDER_COLOR"
            )),
        }
    }
}

/// The op a shadow pass compares with, from the console's own three stating
/// places.
///
/// `d3d12` is a `D3D12_COMPARISON_FUNC` (1..=8, 0 for "not stated"), `hardware`
/// is the three-bit field a comparison sampler's words carry (0..=7, in the
/// hardware's zero-based numbering), and `reversed` says which side of the
/// range the near plane is on. Reversal does not change the function — the
/// title states the `GREATER` form itself — so a nonzero `hardware` and the
/// D3D12 number it decodes to must agree, and a disagreement is the mistake
/// this table exists to catch: a shadow test comparing the wrong way stops
/// every fragment that should be lit and passes every one that should not.
pub fn op(d3d12: u32, hardware: Option<u32>, reversed: bool) -> Result<vk::CompareOp, String> {
    let stated = compare(d3d12)?;
    if let Some(field) = hardware {
        let from_words = compare(field + 1)?;
        if from_words != stated {
            return Err(format!(
                "a sampler's function {field} decodes to {from_words:?} and the description \
                 states {stated:?}"
            ));
        }
    }
    // The family the range's cleared value needs: `GREATER` for a near plane
    // at 1.0, `LESS` for one at 0.0. Not a translation, a check against
    // `passes`: the op must accept the near plane's fragment and reject the
    // cleared value it replaces.
    let (near, cleared) = if reversed {
        (1.0f32, 0.0f32)
    } else {
        (0.0f32, 1.0f32)
    };
    let _ = (passes(stated, near, cleared) || stated == vk::CompareOp::ALWAYS)
        .then_some(())
        .ok_or_else(|| {
            format!(
                "{stated:?} rejects the near plane of a {} range: a shadow test that compares \
                 against the wrong side of it is lit where it should be shadowed",
                if reversed { "reversed-Z" } else { "ordinary" }
            )
        })?;
    Ok(stated)
}

/// The value an atlas row that no pass drew into is cleared to: the far plane,
/// which is the border colour as a depth — `1.0` for a reversed-Z atlas and
/// `0.0` for an ordinary one.
pub fn depth_clear(reversed: bool) -> f32 {
    if reversed { 0.0 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A right-angle rectangle list and its pixels, so the test reads as the
    /// two triangles it is.
    fn pixels(width: f32, height: f32, depth: f32) -> Vec<(f32, f32, f32)> {
        vec![(0.0, 0.0, depth), (width, 0.0, depth), (0.0, height, depth)]
    }

    /// The op a shadow atlas takes from either numbering, and the check that
    /// the family matches the range's cleared value.
    #[test]
    fn a_shadow_atlas_compares_the_family_its_cleared_value_needs() {
        // Reversed-Z: `GREATER` (5) and `GREATER_OR_EQUAL` (7), stated in a
        // description and in a sampler's words alike.
        assert_eq!(op(5, Some(4), true).unwrap(), vk::CompareOp::GREATER);
        assert_eq!(
            op(7, Some(6), true).unwrap(),
            vk::CompareOp::GREATER_OR_EQUAL
        );
        // Ordinary: `LESS` (2) and `LESS_OR_EQUAL` (4), hardware fields 1 and 3.
        assert_eq!(op(2, Some(1), false).unwrap(), vk::CompareOp::LESS);
        assert_eq!(op(4, Some(3), false).unwrap(), vk::CompareOp::LESS_OR_EQUAL);
        // Every D3D12 function is the same op through both numberings, and
        // the hardware's field is one less than D3D12's own number.
        for d3d in 1..=8u32 {
            let want = compare(d3d).unwrap();
            assert_eq!(
                op(d3d, Some(d3d - 1), true).unwrap_or(want),
                want,
                "function {d3d}"
            );
            assert_eq!(op(d3d, None, false).unwrap_or(want), want, "function {d3d}");
        }
        // The two numberings disagreeing is an error, not a preference.
        assert!(
            op(5, Some(1), true).is_err(),
            "a sampler reading LESS against a GREATER pass"
        );
        assert!(
            op(0, Some(0), true).is_err(),
            "zero says less-or-equal, not never"
        );
        // A function that rejects the range's near plane is refused by name:
        // `LESS` cannot accept a reversed-Z fragment at 1.0.
        assert!(op(2, None, true).is_err());
        assert!(op(5, None, false).is_err());
        assert_eq!(
            op(8, None, true).unwrap(),
            vk::CompareOp::ALWAYS,
            "always always"
        );
        assert_eq!(op(8, None, false).unwrap(), vk::CompareOp::ALWAYS);
    }

    /// Opaque white is what an unshadowed border reads, and the atlas' own
    /// cleared value is the far plane.
    #[test]
    fn a_shadow_border_is_opaque_white_and_the_atlas_clears_to_the_far_plane() {
        assert_eq!(Border::default(), Border::OpaqueWhite);
        assert_eq!(Border::OpaqueWhite.colour(), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            Border::OpaqueWhite.vk(),
            vk::BorderColor::FLOAT_OPAQUE_WHITE
        );
        assert_eq!(Border::OpaqueBlack.colour(), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            Border::TransparentBlack.vk(),
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        );
        // The three D3D12 numbers a static sampler can state.
        assert_eq!(Border::from_d3d12(0), Ok(Border::TransparentBlack));
        assert_eq!(Border::from_d3d12(1), Ok(Border::OpaqueBlack));
        assert_eq!(Border::from_d3d12(2), Ok(Border::OpaqueWhite));
        assert!(
            Border::from_d3d12(3).is_err(),
            "a custom colour has no static form"
        );
        assert!(Border::from_d3d12(4).is_err());

        // A reversed-Z atlas clears to 0.0 and an ordinary one to 1.0: the
        // far plane either way, which is the depth a comparison sampler must
        // return for a texel it never wrote.
        assert_eq!(depth_clear(true), 0.0);
        assert_eq!(depth_clear(false), 1.0);
        // The whole point of the border, as the shadow test sees it: with
        // opaque white the near plane of a rect list is lit and its far plane
        // is shadowed, and swapping the border swaps the two.
        let lit = pixels(64.0, 64.0, 1.0);
        let far = pixels(64.0, 64.0, 0.0);
        let op = op(5, Some(4), true).unwrap();
        assert!(lit.iter().all(|&(_, _, z)| passes(op, z, far[0].2)));
        assert!(far.iter().all(|&(_, _, z)| !passes(op, z, lit[0].2)));
        assert!(!passes(
            op,
            depth_clear(true),
            Border::OpaqueBlack.colour()[1]
        ));
    }
}
