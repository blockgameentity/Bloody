//! Array and cube views of an image: the view a descriptor stamped with an
//! array tag (`view_shape`) must name.

use ash::vk;

use super::{Image, ImageView};
use crate::device::Device;
use crate::view_shape::{ImageKind, ViewShape};

/// Which aspect of an image a sampled view reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewPlane {
    /// The image's colour (or depth-only) aspect; a combined depth-stencil
    /// image reads depth.
    Default,
    /// Depth.
    Depth,
    /// Stencil, swizzled as D3D12's `.g` / `.r` reads (`stencil_only`).
    Stencil,
}

impl ImageKind {
    /// The kind of `image_type`.
    pub fn of(image_type: vk::ImageType) -> ImageKind {
        match image_type {
            vk::ImageType::TYPE_1D => ImageKind::D1,
            vk::ImageType::TYPE_3D => ImageKind::D3,
            _ => ImageKind::D2,
        }
    }
}

impl ImageView {
    /// The view `shape` names (2D-array for 2D arrays and cubes, 1D-array)
    /// over the layers it says and the mips from `rel` on, or `Ok(None)` when
    /// the image cannot serve it (wrong kind, too few layers or mips, no
    /// storage usage for a `storage` view): the caller then stamps no tag.
    /// `view_dxgi` is the typed format (`0` = the image's own), as
    /// [`ImageView::cast_for_dxgi`] takes it.
    pub fn for_shape(
        device: &Device,
        image: &Image,
        rel: u32,
        plane: ViewPlane,
        view_dxgi: u32,
        storage: bool,
        shape: ViewShape,
    ) -> Result<Option<ImageView>, String> {
        let d = image.description();
        let kind = ImageKind::of(d.image_type);
        if rel >= d.mips || !shape.fits(kind, d.array_layers()) || (storage && !image.supports_storage()) {
            return Ok(None);
        }
        let mut aspect = image.whole().aspect_mask;
        let mut components = vk::ComponentMapping::default();
        let mut format = d.format;
        let mut usage = None;
        if crate::format::has_depth_and_stencil(d.format) {
            if plane == ViewPlane::Stencil {
                aspect = vk::ImageAspectFlags::STENCIL;
                components = vk::ComponentMapping {
                    r: vk::ComponentSwizzle::R,
                    g: vk::ComponentSwizzle::R,
                    b: vk::ComponentSwizzle::ZERO,
                    a: vk::ComponentSwizzle::ONE,
                };
            } else {
                aspect = vk::ImageAspectFlags::DEPTH;
            }
        } else if plane == ViewPlane::Default
            && let Some((cast, cast_usage)) = ImageView::cast_plan(device, image, rel, view_dxgi, storage)
        {
            format = cast;
            usage = Some(cast_usage);
        } else if !storage && d.block_view_compatible {
            usage = Some(d.usage & !vk::ImageUsageFlags::STORAGE);
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(rel)
            .level_count(d.mips - rel)
            .base_array_layer(shape.first_layer)
            .layer_count(shape.layers);
        ImageView::shaped(device, image, shape.view_type_for(kind), range, format, components, usage)
            .map(Some)
    }
}
