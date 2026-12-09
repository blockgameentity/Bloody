//! Which `OpTypeImage` a MIMG instruction reads, and the tag a descriptor
//! carries for it.
//!
//! The title's descriptors are one bindless array per set, aliased as several
//! `OpTypeImage`s; the instruction's own `dim` field decides which alias it
//! indexes (it is authoritative even when the T# is bindless), and the 3-bit
//! tag the host stamps into `s[rsrc + 6]` says what the bound `VkImageView`
//! really is, so an access never goes through a mismatched type
//! (`VUID-vkCmdDispatch-viewType-07752`).
//!
//! GFX10 MIMG `dim` (`SQ_RSRC_IMG_*`): 0 1D, 1 2D, 2 3D, 3 CUBE, 4 1D_ARRAY,
//! 5 2D_ARRAY, 6 2D_MSAA, 7 2D_MSAA_ARRAY. A **cube** is a layered 2D array
//! here (see [`ImageDim::from_gfx10`]).

use victory_spirv::enums::Dim;

use crate::module::ImageShape;

/// Two-bit-plus-one image-dimension tag in bits `28..=30` of `s[rsrc + 6]`.
/// Must match `victory_vulkan::pipeline::IMAGE_DIM_*`.
pub(crate) const IMAGE_DIM_SHIFT: u32 = 28;
pub(crate) const IMAGE_DIM_MASK: u32 = 7 << IMAGE_DIM_SHIFT;

/// What a MIMG instruction does, which decides the aliases it may use:
/// sampling and storing a multisampled image has no SPIR-V form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageOp {
    Sample,
    Load,
    Store,
    Query,
}

/// The descriptor alias an access indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageDim {
    OneD,
    TwoD,
    ThreeD,
    OneDArray,
    /// Also the alias of a cube and a cube array: layer = face (+ 6 x slice).
    TwoDArray,
    Ms,
    MsArray,
}

impl ImageDim {
    /// The alias for GFX10 MIMG `dim & 7`.
    ///
    /// Cube and cube-array accesses use the **2D-array alias with the face as
    /// the layer**, not an `OpTypeImage Cube`: the coordinates the hardware
    /// takes are already `(s, t, face)` from `v_cubeid`/`v_cubesc`/`v_cubetc`/
    /// `v_cubema`, so no direction vector needs rebuilding (the inverse of
    /// that arithmetic loses precision at face edges), the host needs one
    /// layered view kind instead of two, and a cube image is a 6-layer 2D
    /// image anyway. The price is no seamless filtering across face edges.
    pub(crate) fn from_gfx10(dim: u8) -> Self {
        match dim & 7 {
            0 => Self::OneD,
            1 => Self::TwoD,
            2 => Self::ThreeD,
            3 | 5 => Self::TwoDArray,
            4 => Self::OneDArray,
            6 => Self::Ms,
            _ => Self::MsArray,
        }
    }

    /// [`Self::from_gfx10`] with what `op` cannot do on a multisampled image
    /// folded back to the plain 2D alias.
    pub(crate) fn for_op(dim: u8, op: ImageOp) -> Self {
        let d = Self::from_gfx10(dim);
        match (d, op) {
            (Self::Ms | Self::MsArray, ImageOp::Sample | ImageOp::Store) => d.legacy(),
            _ => d,
        }
    }

    /// The alias every access used before arrays, cubes and multisampling had
    /// their own: 1D, 3D, or 2D for everything else. Kept as the fallback for
    /// a descriptor whose tag is still the plain 2D one.
    pub(crate) fn legacy(self) -> Self {
        match self {
            Self::OneD => Self::OneD,
            Self::ThreeD => Self::ThreeD,
            _ => Self::TwoD,
        }
    }

    /// Whether this alias is one of the new arrayed / multisampled ones.
    pub(crate) fn is_extended(self) -> bool {
        self.ext_index().is_some()
    }

    pub(crate) fn is_ms(self) -> bool {
        matches!(self, Self::Ms | Self::MsArray)
    }

    /// Index of an extended alias in `Types::ext_*` (before the uint bit).
    pub(crate) fn ext_index(self) -> Option<usize> {
        match self {
            Self::OneDArray => Some(0),
            Self::TwoDArray => Some(1),
            Self::Ms => Some(2),
            Self::MsArray => Some(3),
            _ => None,
        }
    }

    /// Index into `Types::ext_*` for this alias and texel type.
    pub(crate) fn ext_slot(self, uint: bool) -> usize {
        self.ext_index().map_or(0, |k| k * 2 + usize::from(uint))
    }

    pub(crate) const EXTENDED: [Self; 4] = [Self::OneDArray, Self::TwoDArray, Self::Ms, Self::MsArray];

    /// The SPIR-V shape of this alias.
    pub(crate) fn shape(self) -> ImageShape {
        let (dim, arrayed, multisampled) = match self {
            Self::OneD => (Dim::OneD, false, false),
            Self::TwoD => (Dim::TwoD, false, false),
            Self::ThreeD => (Dim::ThreeD, false, false),
            Self::OneDArray => (Dim::OneD, true, false),
            Self::TwoDArray => (Dim::TwoD, true, false),
            Self::Ms => (Dim::TwoD, false, true),
            Self::MsArray => (Dim::TwoD, true, true),
        };
        ImageShape {
            dim,
            arrayed,
            multisampled,
        }
    }

    /// Integer coordinate components an `OpImageFetch` / `OpImageWrite` takes
    /// (the multisample index is an operand, not a component).
    pub(crate) fn int_coords(self) -> usize {
        match self {
            Self::OneD => 1,
            Self::TwoD | Self::OneDArray | Self::Ms => 2,
            Self::ThreeD | Self::TwoDArray | Self::MsArray => 3,
        }
    }

    /// Matching tag in `s[rsrc + 6]` (`IMAGE_DIM_*`).
    pub(crate) fn encoded_bits(self) -> u32 {
        let n: u32 = match self {
            Self::TwoD => 0,
            Self::OneD => 1,
            Self::ThreeD => 2,
            Self::TwoDArray => 3,
            Self::OneDArray => 4,
            Self::Ms => 5,
            Self::MsArray => 6,
        };
        n << IMAGE_DIM_SHIFT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mimg_dim_has_an_alias_and_cube_is_a_layered_2d() {
        let all: Vec<_> = (0..8).map(ImageDim::from_gfx10).collect();
        assert_eq!(
            all,
            [
                ImageDim::OneD,
                ImageDim::TwoD,
                ImageDim::ThreeD,
                ImageDim::TwoDArray,
                ImageDim::OneDArray,
                ImageDim::TwoDArray,
                ImageDim::Ms,
                ImageDim::MsArray
            ]
        );
    }

    #[test]
    fn tags_match_the_host_literals() {
        // `victory_vulkan::view_kind` pins the same numbers.
        let v: Vec<u32> = [ImageDim::TwoD, ImageDim::OneD, ImageDim::ThreeD, ImageDim::TwoDArray, ImageDim::OneDArray, ImageDim::Ms, ImageDim::MsArray].iter().map(|d| d.encoded_bits()).collect();
        assert_eq!(v, [0, 0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0x6000_0000]);
    }

    #[test]
    fn tags_are_distinct_and_inside_the_mask() {
        let mut seen = std::collections::HashSet::new();
        for d in [ImageDim::OneD, ImageDim::TwoD, ImageDim::ThreeD]
            .into_iter()
            .chain(ImageDim::EXTENDED)
        {
            assert_eq!(d.encoded_bits() & !IMAGE_DIM_MASK, 0);
            assert!(seen.insert(d.encoded_bits()));
        }
        // The slot (18 bits) and the uint flag (bit 31) stay clear of the tag.
        assert_eq!(IMAGE_DIM_MASK & (super::super::SAMPLED_COUNT - 1), 0);
        assert_eq!(IMAGE_DIM_MASK & super::super::UINT_IMAGE_BIT, 0);
        // Tags of the three old kinds keep their meaning (2D is zero).
        assert_eq!(ImageDim::TwoD.encoded_bits(), 0);
    }

    #[test]
    fn multisampled_sample_and_store_fall_back_to_plain_2d() {
        assert_eq!(ImageDim::for_op(6, ImageOp::Sample), ImageDim::TwoD);
        assert_eq!(ImageDim::for_op(7, ImageOp::Store), ImageDim::TwoD);
        assert_eq!(ImageDim::for_op(6, ImageOp::Load), ImageDim::Ms);
        assert_eq!(ImageDim::for_op(7, ImageOp::Query), ImageDim::MsArray);
        assert_eq!(ImageDim::for_op(3, ImageOp::Sample), ImageDim::TwoDArray);
    }
}
