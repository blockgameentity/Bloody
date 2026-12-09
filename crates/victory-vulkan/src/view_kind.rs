//! Which `VkImageViewType` a descriptor's image-dimension tag asks for.
//!
//! Shaders index one bindless array through the `OpTypeImage` their MIMG
//! instruction names, and read the tag in `s[rsrc + 6]` to check the bound view
//! really is that kind. This module is the host's half of that contract, as
//! pure functions so it can be tested without a device: the tag a D3D12 SRV/UAV
//! `ViewDimension` stamps, and the view type a tag needs.

use ash::vk;

use crate::pipeline::{
    IMAGE_DIM_1D, IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_2D_MS,
    IMAGE_DIM_2D_MS_ARRAY, IMAGE_DIM_3D, IMAGE_DIM_MASK,
};

/// The tag for a D3D12 SRV / UAV `ViewDimension` (1 buffer, 2 `TEXTURE1D`,
/// 3 `1DARRAY`, 4 `2D`, 5 `2DARRAY`, 6 `2DMS`, 7 `2DMSARRAY`, 8 `3D`, 9
/// `CUBE`, 10 `CUBEARRAY`). Cubes are layered 2D arrays (see
/// `victory_spirv_emit::emitter::ImageDim::from_gfx10`).
pub fn tag_for_view_dimension(view_dimension: u32) -> u32 {
    match view_dimension {
        2 => IMAGE_DIM_1D,
        3 => IMAGE_DIM_1D_ARRAY,
        5 | 9 | 10 => IMAGE_DIM_2D_ARRAY,
        6 => IMAGE_DIM_2D_MS,
        7 => IMAGE_DIM_2D_MS_ARRAY,
        8 => IMAGE_DIM_3D,
        _ => IMAGE_DIM_2D,
    }
}

/// The `VkImageViewType` a view must have for the shader's `OpTypeImage` of
/// `tag`'s kind (a multisampled image is viewed as `2D`, with
/// `MS` in the image's sample count rather than in the view type).
pub fn view_type_for_tag(tag: u32) -> vk::ImageViewType {
    match tag & IMAGE_DIM_MASK {
        IMAGE_DIM_1D => vk::ImageViewType::TYPE_1D,
        IMAGE_DIM_1D_ARRAY => vk::ImageViewType::TYPE_1D_ARRAY,
        IMAGE_DIM_2D_ARRAY | IMAGE_DIM_2D_MS_ARRAY => vk::ImageViewType::TYPE_2D_ARRAY,
        IMAGE_DIM_3D => vk::ImageViewType::TYPE_3D,
        IMAGE_DIM_2D | IMAGE_DIM_2D_MS => vk::ImageViewType::TYPE_2D,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

/// Whether the view needs a multisampled image.
pub fn tag_is_multisampled(tag: u32) -> bool {
    matches!(tag & IMAGE_DIM_MASK, IMAGE_DIM_2D_MS | IMAGE_DIM_2D_MS_ARRAY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_dimensions_map_to_tags_and_view_types() {
        let cases = [
            (2, vk::ImageViewType::TYPE_1D, false),
            (3, vk::ImageViewType::TYPE_1D_ARRAY, false),
            (4, vk::ImageViewType::TYPE_2D, false),
            (5, vk::ImageViewType::TYPE_2D_ARRAY, false),
            (6, vk::ImageViewType::TYPE_2D, true),
            (7, vk::ImageViewType::TYPE_2D_ARRAY, true),
            (8, vk::ImageViewType::TYPE_3D, false),
            (9, vk::ImageViewType::TYPE_2D_ARRAY, false),
            (10, vk::ImageViewType::TYPE_2D_ARRAY, false),
        ];
        for (dim, view, ms) in cases {
            let tag = tag_for_view_dimension(dim);
            assert_eq!(view_type_for_tag(tag), view, "view dimension {dim}");
            assert_eq!(tag_is_multisampled(tag), ms, "view dimension {dim}");
            assert_eq!(tag & !IMAGE_DIM_MASK, 0);
        }
    }

    #[test]
    fn tags_match_the_emitter_literals() {
        // The emitter pins the same numbers in `image_dim::tests`.
        let v = [IMAGE_DIM_2D, IMAGE_DIM_1D, IMAGE_DIM_3D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D_MS, IMAGE_DIM_2D_MS_ARRAY];
        assert_eq!(v, [0, 0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0x6000_0000]);
    }

    #[test]
    fn a_tag_leaves_the_slot_and_uint_bits_alone() {
        let slot = crate::pipeline::SAMPLED_COUNT - 1;
        for tag in [IMAGE_DIM_1D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_2D_MS_ARRAY] {
            assert_eq!(tag & slot, 0);
            assert_eq!(tag & crate::pipeline::UINT_IMAGE_BIT, 0);
        }
    }
}
