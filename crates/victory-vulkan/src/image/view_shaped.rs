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
    /// [`ImageView::cast_for_dxgi`] takes it. A plain shape with an SRV
    /// component mapping (`shape.swizzle`) is the image's own plain view with
    /// that mapping composed over the plane's ([`view_components`]). `shape.mips` ends
    /// the view early.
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
        let plain = shape.is_plain();
        if rel >= d.mips
            || (!plain && !shape.fits(kind, d.array_layers()))
            || (plain && (storage || !shape.own_view()))
            || (storage && !image.supports_storage())
        {
            return Ok(None);
        }
        let mut aspect = image.whole().aspect_mask;
        let mut format = d.format;
        let mut usage = None;
        if crate::format::has_depth_and_stencil(d.format) {
            aspect = if plane == ViewPlane::Stencil {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            };
        } else if plane == ViewPlane::Default
            && let Some((cast, cast_usage)) = ImageView::cast_plan(device, image, rel, view_dxgi, storage)
        {
            format = cast;
            usage = Some(cast_usage);
        } else if storage && d.linear_storage() {
            return Ok(None);
        } else if !storage && (d.block_view_compatible || d.linear_storage()) {
            usage = Some(d.usage & !vk::ImageUsageFlags::STORAGE);
        }
        // A storage view takes no swizzle (Vulkan requires the identity there).
        let stencil = aspect == vk::ImageAspectFlags::STENCIL && crate::format::has_depth_and_stencil(d.format);
        let depth = aspect == vk::ImageAspectFlags::DEPTH;
        let components = view_components(stencil, depth, if storage { 0 } else { shape.swizzle });
        // A mapped view is a sampled view only: keep `STORAGE` out of its usage
        // (a storage descriptor must name an identity-swizzled view).
        if !storage && (shape.swizzle != 0 || shape.mips != 0) && usage.is_none() {
            let sampled = d.usage & !vk::ImageUsageFlags::STORAGE;
            if !sampled.is_empty() && sampled != d.usage {
                usage = Some(sampled);
            }
        }
        let (view_type, first_layer, layers) = if plain {
            (d.view_type(), 0, 1)
        } else {
            (shape.view_type_for(kind), shape.first_layer, shape.layers)
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(rel)
            .level_count(shape.levels(d.mips - rel))
            .base_array_layer(first_layer)
            .layer_count(layers);
        let view = ImageView::shaped(device, image, view_type, range, format, components, usage)?;
        if !plain {
            crate::view_shape::note_shaped_view();
        }
        if shape.mips != 0 {
            crate::view_shape::note_ended_view();
        }
        if !storage && shape.swizzle != 0 {
            crate::component_mapping::note_view();
        }
        Ok(Some(view))
    }

    /// Like [`ImageView::of_subresource`], with an explicit compatible view format
    /// (for D3D12 RTV format casts such as `R8G8B8A8_UNORM` on an `R8G8B8A8_SRGB` target).
    pub fn of_subresource_with_format(
        device: &Device,
        image: &Image,
        mip: u32,
        layer: u32,
        depth_only: bool,
        format: vk::Format,
    ) -> Result<ImageView, String> {
        let aspect = if depth_only { vk::ImageAspectFlags::DEPTH } else { crate::format::aspect(format) };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(1);
        if format != image.description().format && !depth_only {
            return ImageView::with_range_and_usage(
                device,
                image,
                range,
                format,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            );
        }
        ImageView::with_range(device, image, range, format)
    }

    /// Creates `(storage_float_view, storage_uint_view)` typed as `TYPE_2D_ARRAY`
    /// over `twin.whole()` so a single-layer depth twin can satisfy a shader
    /// declaring a 2D-array UAV with matching descriptor tag.
    pub fn depth_twin_array_storage_views(
        device: &Device,
        twin: &Image,
        mode: crate::depth_copy::DepthCopyMode,
    ) -> Result<(ImageView, ImageView), String> {
        let (_, float_fmt, uint_fmt) = mode.twin_view_formats();
        let range = twin.whole();
        let storage = |format| {
            Self::shaped(device, twin, vk::ImageViewType::TYPE_2D_ARRAY, range, format, Default::default(), None)
        };
        Ok((storage(float_fmt)?, storage(uint_fmt)?))
    }
}

/// The swizzle of a sampled view (of the stencil plane of a depth-stencil
/// image, of a depth aspect, else colour) with the SRV mapping `swizzle`
/// (`component_mapping::code`) on top: stencil keeps D3D12's `.r`/`.g` reads
/// ([`component_mapping::STENCIL_BASE`]), a mapped depth view is `(d, 0, 0, 1)`
/// as in D3D12 before the mapping picks from it, colour is the identity. With
/// no mapping, the swizzle every view had before.
pub fn view_components(stencil: bool, depth: bool, swizzle: u16) -> vk::ComponentMapping {
    use crate::component_mapping as cm;
    let base = if stencil {
        cm::STENCIL_BASE
    } else if swizzle != 0 && depth {
        cm::DEPTH_BASE
    } else {
        vk::ComponentMapping::default()
    };
    if swizzle == 0 { base } else { cm::compose(base, cm::from_code(swizzle)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component_mapping::{STENCIL_BASE, code, parts};
    use vk::ComponentSwizzle as S;

    fn enc(r: u32, g: u32, b: u32, a: u32) -> u32 {
        r | g << 3 | b << 6 | a << 9 | 0x1000
    }

    #[test]
    fn without_a_mapping_views_keep_their_old_swizzle() {
        assert_eq!(parts(view_components(false, false, 0)), parts(vk::ComponentMapping::default()));
        assert_eq!(parts(view_components(false, true, 0)), parts(vk::ComponentMapping::default()));
        assert_eq!(parts(view_components(true, false, 0)), parts(STENCIL_BASE));
    }

    #[test]
    fn a_mapping_composes_over_the_plane() {
        let grey = code(enc(0, 0, 0, 5));
        assert_eq!(parts(view_components(false, false, grey)), [S::IDENTITY, S::R, S::R, S::ONE]);
        assert_eq!(parts(view_components(false, true, grey)), [S::IDENTITY, S::R, S::R, S::ONE]);
        let ggg1 = code(enc(1, 1, 1, 5));
        assert_eq!(parts(view_components(true, false, ggg1)), [S::IDENTITY, S::R, S::R, S::ONE]);
        let alpha = code(enc(4, 4, 4, 3));
        assert_eq!(parts(view_components(false, false, alpha)), [S::ZERO, S::ZERO, S::ZERO, S::IDENTITY]);
        assert_eq!(parts(view_components(false, true, alpha)), [S::ZERO, S::ZERO, S::ZERO, S::ONE]);
    }
}
