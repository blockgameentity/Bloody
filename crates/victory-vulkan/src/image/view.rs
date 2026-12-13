//! What a descriptor and a render pass name: a view of an image, and the
//! sampler that filters it.

use ash::vk;

use super::{Description, Image};
use crate::device::Device;

/// Normalizes a subresource range for non-arrayed `TYPE_1D` / `TYPE_2D` /
/// `TYPE_3D` image views so `vkCreateImageView` satisfies
/// `VUID-VkImageViewCreateInfo-imageViewType-04973` / `04974` (`layerCount == 1`)
/// and `VUID-VkImageViewCreateInfo-imageType-02720` (`baseArrayLayer == 0` for 3D).
fn view_subresource_range(
    d: &Description,
    mut range: vk::ImageSubresourceRange,
) -> vk::ImageSubresourceRange {
    range.layer_count = 1;
    if d.is_3d() {
        range.base_array_layer = 0;
    }
    range
}

/// A view of an image: what a descriptor and a rendering pass actually name.
pub struct ImageView {
    device: std::sync::Arc<ash::Device>,
    view: vk::ImageView,
}

impl ImageView {
    /// A view of `image` for `aspect`, over every mip and layer.
    pub fn new(
        device: &Device,
        image: &Image,
        aspect: vk::ImageAspectFlags,
    ) -> Result<ImageView, String> {
        let description = image.description();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(description.mip_levels())
            .layer_count(description.array_layers());
        ImageView::with_range(device, image, range, description.format)
    }

    /// A view with an explicit range and format.
    ///
    /// A separate format is how one image is sampled as two things: a depth
    /// image also readable as `R32_SFLOAT` needs two views, which is the
    /// only way a title's shadow sampling works.
    pub fn with_range(
        device: &Device,
        image: &Image,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
    ) -> Result<ImageView, String> {
        let d = image.description();
        if d.block_view_compatible && format == d.format {
            return ImageView::with_range_and_usage(
                device,
                image,
                range,
                format,
                d.usage & !vk::ImageUsageFlags::STORAGE,
            );
        }
        let info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(d.view_type())
            .format(format)
            .subresource_range(view_subresource_range(&d, range));
        // SAFETY: the image is live (borrowed) and the range is inside what
        // it was created with.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView: {e}"))?;
        crate::desc_heap::views::note(view, &info);
        Ok(ImageView {
            device: device.device_shared(),
            view,
        })
    }

    /// A view of one mip and one array slice, in the image's own format: every aspect of the
    /// format (what a rendering pass attaches), or the depth plane alone (`depth_only`, what a
    /// depth copy samples).
    pub fn of_subresource(
        device: &Device,
        image: &Image,
        mip: u32,
        layer: u32,
        depth_only: bool,
    ) -> Result<ImageView, String> {
        let format = image.description().format;
        let aspect = if depth_only { vk::ImageAspectFlags::DEPTH } else { crate::format::aspect(format) };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(1);
        ImageView::with_range(device, image, range, format)
    }

    /// A view with an explicit range, format, and component swizzle.
    pub fn with_range_and_swizzle(
        device: &Device,
        image: &Image,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
        components: vk::ComponentMapping,
    ) -> Result<ImageView, String> {
        let d = image.description();
        let info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(d.view_type())
            .format(format)
            .components(components)
            .subresource_range(view_subresource_range(&d, range));
        // SAFETY: the image is live (borrowed) and the range is inside what
        // it was created with.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView: {e}"))?;
        crate::desc_heap::views::note(view, &info);
        Ok(ImageView {
            device: device.device_shared(),
            view,
        })
    }

    /// A whole-image view with an explicit aspect mask and component swizzle.
    pub fn with_aspect_and_swizzle(
        device: &Device,
        image: &Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        components: vk::ComponentMapping,
    ) -> Result<ImageView, String> {
        let range = image.whole().aspect_mask(aspect);
        Self::with_range_and_swizzle(device, image, range, format, components)
    }

    /// Depth-only sampled view (`VK_IMAGE_ASPECT_DEPTH_BIT`, identity swizzle)
    /// for a combined depth-stencil image.
    pub fn depth_only(device: &Device, image: &Image) -> Result<ImageView, String> {
        Self::with_aspect_and_swizzle(
            device,
            image,
            image.description().format,
            vk::ImageAspectFlags::DEPTH,
            vk::ComponentMapping::default(),
        )
    }

    /// Creates `(read_view, storage_float_view, storage_uint_view)` for a
    /// companion colour storage twin created from [`Image::depth_twin_spec`].
    pub fn depth_twin_views(
        device: &Device,
        twin: &Image,
        mode: crate::depth_copy::DepthCopyMode,
    ) -> Result<(ImageView, ImageView, ImageView), String> {
        let (read_fmt, float_fmt, uint_fmt) = mode.twin_view_formats();
        let range = twin.whole();
        let read_view = Self::with_range(device, twin, range, read_fmt)?;
        let storage_float = Self::with_range(device, twin, range, float_fmt)?;
        let storage_uint = Self::with_range(device, twin, range, uint_fmt)?;
        Ok((read_view, storage_float, storage_uint))
    }

    /// Stencil-only sampled view (`VK_IMAGE_ASPECT_STENCIL_BIT`) with
    /// `r: R, g: R, b: ZERO, a: ONE` swizzle so D3D12 `X32_TYPELESS_G8X24_UINT`
    /// / `X24_TYPELESS_G8_UINT` `.g`/`.y` and `.r`/`.x` reads both get stencil.
    pub fn stencil_only(device: &Device, image: &Image) -> Result<ImageView, String> {
        let swizzle = vk::ComponentMapping {
            r: vk::ComponentSwizzle::R,
            g: vk::ComponentSwizzle::R,
            b: vk::ComponentSwizzle::ZERO,
            a: vk::ComponentSwizzle::ONE,
        };
        Self::with_aspect_and_swizzle(
            device,
            image,
            image.description().format,
            vk::ImageAspectFlags::STENCIL,
            swizzle,
        )
    }

    /// Depth-only view starting at `base_mip` for a combined depth-stencil image.
    pub fn depth_from_mip(
        device: &Device,
        image: &Image,
        base_mip: u32,
    ) -> Result<ImageView, String> {
        let d = image.description();
        let range = image
            .whole()
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .base_mip_level(base_mip)
            .level_count(d.mips - base_mip);
        Self::with_range_and_swizzle(device, image, range, d.format, vk::ComponentMapping::default())
    }

    /// Stencil-only view starting at `base_mip` with D3D12 `.g`/`.r` swizzle.
    pub fn stencil_from_mip(
        device: &Device,
        image: &Image,
        base_mip: u32,
    ) -> Result<ImageView, String> {
        let d = image.description();
        let range = image
            .whole()
            .aspect_mask(vk::ImageAspectFlags::STENCIL)
            .base_mip_level(base_mip)
            .level_count(d.mips - base_mip);
        let swizzle = vk::ComponentMapping {
            r: vk::ComponentSwizzle::R,
            g: vk::ComponentSwizzle::R,
            b: vk::ComponentSwizzle::ZERO,
            a: vk::ComponentSwizzle::ONE,
        };
        Self::with_range_and_swizzle(device, image, range, d.format, swizzle)
    }

    /// A view with an explicit range, format, and `VkImageViewUsageCreateInfo`
    /// subset (required by P5(b) `EXTENDED_USAGE` images so compressed views
    /// omit `STORAGE` and block-texel views carry only `STORAGE`).
    pub fn with_range_and_usage(
        device: &Device,
        image: &Image,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<ImageView, String> {
        let d = image.description();
        let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(d.view_type())
            .format(format)
            .subresource_range(view_subresource_range(&d, range));
        info.p_next = std::ptr::from_mut(&mut usage_info).cast();
        // SAFETY: the image is live (borrowed), `usage_info` outlives the call,
        // and the range is inside what the image was created with.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView: {e}"))?;
        crate::desc_heap::views::note(view, &info);
        Ok(ImageView {
            device: device.device_shared(),
            view,
        })
    }

    /// O14: A view with an explicit `min_lod` clamp (`VK_EXT_image_view_min_lod`),
    /// allowing mip-clamped residency promotion without recreating the image.
    pub fn with_min_lod(
        device: &Device,
        image: &Image,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        min_lod: f32,
    ) -> Result<ImageView, String> {
        let d = image.description();
        let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let mut min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(min_lod);
        min_lod_info.p_next = std::ptr::from_mut(&mut usage_info).cast();
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(d.view_type())
            .format(format)
            .subresource_range(view_subresource_range(&d, range));
        info.p_next = std::ptr::from_mut(&mut min_lod_info).cast();
        // SAFETY: `image` is live, both `p_next` locals outlive the call, and
        // `range` is inside the image's levels/layers.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView (min_lod): {e}"))?;
        crate::desc_heap::views::note(view, &info);
        Ok(ImageView {
            device: device.device_shared(),
            view,
        })
    }

    /// The view format and usage [`ImageView::cast_for_dxgi`] would build, or
    /// `None` when `view_dxgi` is the image's own format or cannot alias it.
    pub fn cast_plan(
        device: &Device,
        image: &Image,
        base_mip: u32,
        view_dxgi: u32,
        storage: bool,
    ) -> Option<(vk::Format, vk::ImageUsageFlags)> {
        if view_dxgi == 0 {
            return None;
        }
        let d = image.description();
        if base_mip >= d.mips {
            return None;
        }
        let vf = crate::format::from_console(view_dxgi)?;
        if vf == d.format {
            return None;
        }
        if !(d.mutable_format || d.block_view_compatible)
            || !crate::format::view_format_compatible(d.format, vf)
        {
            return None;
        }
        let features = device.optimal_format_features(vf);
        if storage {
            if !d.usage.contains(vk::ImageUsageFlags::STORAGE)
                || !features.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE)
            {
                return None;
            }
            Some((vf, vk::ImageUsageFlags::STORAGE))
        } else {
            if !features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE) {
                return None;
            }
            Some((vf, vk::ImageUsageFlags::SAMPLED))
        }
    }

    /// An arrayed (or otherwise explicitly typed) view: `view_type` over
    /// exactly `range` (aspect, mips and layers are the caller's, no
    /// normalisation), with an optional usage subset and swizzle. The caller
    /// has checked the range against the image and the view type against the
    /// tag it stamps (`view_shape::resolve`).
    pub fn shaped(
        device: &Device,
        image: &Image,
        view_type: vk::ImageViewType,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
        components: vk::ComponentMapping,
        usage: Option<vk::ImageUsageFlags>,
    ) -> Result<ImageView, String> {
        let mut usage_info = vk::ImageViewUsageCreateInfo::default();
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(view_type)
            .format(format)
            .components(components)
            .subresource_range(range);
        if let Some(usage) = usage {
            usage_info = usage_info.usage(usage);
            info.p_next = std::ptr::from_mut(&mut usage_info).cast();
        }
        // SAFETY: the image is live (borrowed), `usage_info` outlives the call
        // and the caller checked the range against the image's layers/mips.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView ({view_type:?}): {e}"))?;
        crate::desc_heap::views::note(view, &info);
        Ok(ImageView {
            device: device.device_shared(),
            view,
        })
    }

    /// Creates a format-cast view for a typed DXGI view format (`view_dxgi`) on
    /// a mutable color image, restricting view usage to `STORAGE` (when
    /// `storage == true`) or `SAMPLED` (when `storage == false`) so no VUIDs
    /// fire on format/usage mismatches. Returns `None` if `view_dxgi` matches
    /// the image's own format or cannot legally alias it.
    pub fn cast_for_dxgi(
        device: &Device,
        image: &Image,
        base_mip: u32,
        view_dxgi: u32,
        storage: bool,
    ) -> Option<ImageView> {
        if view_dxgi == 0 {
            return None;
        }
        let d = image.description();
        if base_mip >= d.mips {
            return None;
        }
        let vf = crate::format::from_console(view_dxgi)?;
        if vf == d.format {
            return None;
        }
        if !(d.mutable_format || d.block_view_compatible)
            || !crate::format::view_format_compatible(d.format, vf)
        {
            return None;
        }
        let features = device.optimal_format_features(vf);
        let usage = if storage {
            if !d.usage.contains(vk::ImageUsageFlags::STORAGE)
                || !features.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE)
            {
                return None;
            }
            vk::ImageUsageFlags::STORAGE
        } else {
            if !features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE) {
                return None;
            }
            vk::ImageUsageFlags::SAMPLED
        };
        let range = image
            .whole()
            .base_mip_level(base_mip)
            .level_count(d.mips - base_mip);
        Self::with_range_and_usage(device, image, range, vf, usage).ok()
    }

    /// The handle a descriptor or a rendering attachment names.
    pub fn handle(&self) -> vk::ImageView {
        self.view
    }

    /// The same handle as a number, for a caller without `ash`.
    pub fn raw(&self) -> u64 {
        use ash::vk::Handle as _;
        self.view.as_raw()
    }
}

impl Drop for ImageView {
    fn drop(&mut self) {
        crate::desc_heap::views::forget(self.view);
        // SAFETY: this object created the view and holds the device clone.
        unsafe { self.device.destroy_image_view(self.view, None) };
    }
}

/// How a texture is filtered: the sampler a title's descriptor carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerDescription {
    /// Magnification and minification, and mip selection.
    pub filter: vk::Filter,
    /// What happens outside the texels.
    pub address: vk::SamplerAddressMode,
    /// How mips blend, `None` for no blending.
    pub mipmap_mode: Option<vk::SamplerMipmapMode>,
}

impl Default for SamplerDescription {
    fn default() -> Self {
        SamplerDescription {
            filter: vk::Filter::LINEAR,
            address: vk::SamplerAddressMode::REPEAT,
            mipmap_mode: Some(vk::SamplerMipmapMode::LINEAR),
        }
    }
}

impl SamplerDescription {
    /// A point-sampled, clamped sampler: what a lookup table wants.
    pub fn nearest_clamp() -> SamplerDescription {
        SamplerDescription {
            filter: vk::Filter::NEAREST,
            address: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            mipmap_mode: None,
        }
    }

    /// The `VkSamplerCreateInfo` this states.
    ///
    /// Anisotropy is off: a console sampler has no anisotropic mode, and
    /// turning it on here would be this backend inventing a difference.
    pub fn create_info(&self) -> vk::SamplerCreateInfo<'static> {
        vk::SamplerCreateInfo::default()
            .mag_filter(self.filter)
            .min_filter(self.filter)
            .address_mode_u(self.address)
            .address_mode_v(self.address)
            .address_mode_w(self.address)
            .mipmap_mode(self.mipmap_mode.unwrap_or(vk::SamplerMipmapMode::NEAREST))
            .anisotropy_enable(false)
            .max_anisotropy(1.0)
            .min_lod(0.0)
            .max_lod(vk::LOD_CLAMP_NONE)
    }
}

/// A sampler, for a descriptor or a static one the pipeline declares.
pub struct Sampler {
    device: std::sync::Arc<ash::Device>,
    sampler: vk::Sampler,
}

impl Sampler {
    /// Creates `description`.
    pub fn new(device: &Device, description: SamplerDescription) -> Result<Sampler, String> {
        let info = description.create_info();
        // SAFETY: plain sampler creation on a live device.
        let sampler = unsafe { device.device().create_sampler(&info, None) }
            .map_err(|e| format!("vkCreateSampler: {e}"))?;
        Ok(Sampler {
            device: device.device_shared(),
            sampler,
        })
    }

    /// Creates a sampler from a ready create info (`sampler_state`).
    pub fn from_info(device: &Device, info: &vk::SamplerCreateInfo<'_>) -> Result<Sampler, String> {
        // SAFETY: plain sampler creation on a live device.
        let sampler = unsafe { device.device().create_sampler(info, None) }
            .map_err(|e| format!("vkCreateSampler: {e}"))?;
        Ok(Sampler { device: device.device_shared(), sampler })
    }

    /// The handle a descriptor names.
    pub fn handle(&self) -> vk::Sampler {
        self.sampler
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: this object created the sampler and holds the device clone.
        unsafe { self.device.destroy_sampler(self.sampler, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// b18: a `Target` held ~15 KiB because every view carried an `ash::Device` (~2 KiB of fn pointers).
    #[test]
    fn a_view_and_a_sampler_hold_a_shared_device_not_a_copy() {
        assert!(std::mem::size_of::<ImageView>() <= 32, "{}", std::mem::size_of::<ImageView>());
        assert!(std::mem::size_of::<Sampler>() <= 32, "{}", std::mem::size_of::<Sampler>());
    }

    #[test]
    fn view_subresource_range_enforces_vulkan_layer_rules() {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(1)
            .level_count(3)
            .base_array_layer(2)
            .layer_count(6);

        let d3 = Description::sampled_3d(vk::Format::R8G8B8A8_UNORM, 33, 33, 33);
        let r3 = view_subresource_range(&d3, range);
        assert_eq!(r3.base_array_layer, 0, "3D views require baseArrayLayer=0");
        assert_eq!(r3.layer_count, 1, "3D views require layerCount=1");
        assert_eq!((r3.base_mip_level, r3.level_count), (1, 3));

        let d2 = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 64, 64);
        let r2 = view_subresource_range(&d2, range);
        assert_eq!(r2.base_array_layer, 2, "2D single-layer views preserve slice");
        assert_eq!(r2.layer_count, 1, "TYPE_2D view requires layerCount=1");

        let d1 = Description::sampled_1d(vk::Format::R32_SFLOAT, 256);
        let r1 = view_subresource_range(&d1, range);
        assert_eq!(r1.base_array_layer, 2);
        assert_eq!(r1.layer_count, 1, "TYPE_1D view requires layerCount=1");
    }
}
