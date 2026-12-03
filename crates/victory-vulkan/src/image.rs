//! Images, views and samplers: the target of every texture the title makes.
//!
//! `victory-gpu`'s `host.rs` creates a texture with
//! `CreateCommittedResource` — an image with its own dedicated allocation —
//! then `CreateShaderResourceView` to bind it, and a sampler to filter it.
//! Those three are [`Image`], [`ImageView`] and [`Sampler`].
//!
//! A committed resource has no Vulkan equivalent by name, but it does by
//! shape: `vkCreateImage` plus `vkAllocateMemory` for that image alone, which
//! is what [`Image::new`] does. That is deliberately not the suballocation
//! [`crate::heap`] does for buffers: a texture's memory requirements are
//! unknown until the image exists, and a title creates textures rarely
//! enough that a dedicated allocation is the honest mapping.
//!
//! Nothing here guesses a format: the caller names the console's
//! [`crate::format`] and the translation to a `vk::Format` happens in one
//! place, so an unsupported one is an error rather than a black texture.

use ash::vk;

use crate::device::Device;

/// What to create: the fields a committed resource carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Description {
    /// The format of the texels.
    pub format: vk::Format,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Mip levels, at least one. A title's textures are usually mipmapped.
    pub mips: u32,
    /// Array layers, at least one.
    pub layers: u32,
    /// What the image is for. The default is what a sampled texture needs.
    pub usage: vk::ImageUsageFlags,
}

impl Description {
    /// A sampled, two-dimensional texture with one mip and one layer.
    ///
    /// The common case, and the one where a wrong `usage` is silent: a
    /// texture that is only sampled must still be a transfer destination,
    /// because that is how its bytes arrive.
    pub fn sampled_2d(format: vk::Format, width: u32, height: u32) -> Description {
        Description {
            format,
            width,
            height,
            mips: 1,
            layers: 1,
            usage: default_usage(),
        }
    }

    /// The mip levels, with the zero the caller may not mean to say.
    pub fn mip_levels(&self) -> u32 {
        self.mips.max(1)
    }

    /// The array layers, likewise.
    pub fn array_layers(&self) -> u32 {
        self.layers.max(1)
    }

    /// Whether this description can be created at all.
    ///
    /// Checked before any Vulkan call, so a zero-sized texture is a clear
    /// error at the call site rather than `vkCreateImage` refusing
    /// `extent` with a validation message.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "a {}x{} image has no texels",
                self.width, self.height
            ));
        }
        if self.format == vk::Format::UNDEFINED {
            return Err("an image needs a format".to_owned());
        }
        Ok(())
    }

    /// The `VkImageCreateInfo` this description states.
    pub fn create_info(&self) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(self.format)
            .extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            })
            // A mip chain cannot be longer than the extent allows: level N is
            // at most one texel wide, so a 4096x64 image has 13 levels and
            // asking for 14 is `VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251`.
            .mip_levels(clamp_mips(self.mip_levels(), self.width.max(self.height)))
            .array_layers(self.array_layers())
            .samples(vk::SampleCountFlags::TYPE_1)
            // `OPTIMAL` is the only tiling a sampled texture may use; a
            // linear image cannot be sampled, which is the one Vulkan rule a
            // committed-resource mapping has to respect.
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }
}

/// `mips`, cut to the levels an `extent` allows.
///
/// A chain of `n + 1` levels ends at one texel when the largest dimension is
/// `2^n`, so a texture's level count is bounded by its own size. A title that
/// states more is refused by `vkCreateImage` rather than silently corrected,
/// so the correction happens here, once, and is named.
fn clamp_mips(mips: u32, extent: u32) -> u32 {
    let levels = 32 - extent.max(1).leading_zeros();
    mips.clamp(1, levels)
}

/// `usage` without the attachment and storage bits `features` does not
/// carry: a title texture is asked for as a possible target and a compute
/// output, and a block-compressed, 5:6:5, 4:4:4:4 or `A8_UNORM` texture is
/// neither on most adapters -- `vkCreateImage` refuses the image outright
/// (`VUID-VkImageCreateInfo-usage-00964`-family) rather than dropping the bit.
fn supported_usage(usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags2) -> vk::ImageUsageFlags {
    use vk::{FormatFeatureFlags2 as F, ImageUsageFlags as U};
    let mut usage = usage;
    for (bit, needs) in [
        (U::COLOR_ATTACHMENT, F::COLOR_ATTACHMENT),
        (U::DEPTH_STENCIL_ATTACHMENT, F::DEPTH_STENCIL_ATTACHMENT),
        (U::STORAGE, F::STORAGE_IMAGE),
    ] {
        if !features.contains(needs) {
            usage &= !bit;
        }
    }
    usage
}

/// The optimal-tiling features of `format` on this adapter
/// (`VkFormatProperties3`, core since 1.3).
fn optimal_features(device: &Device, format: vk::Format) -> vk::FormatFeatureFlags2 {
    let mut props3 = vk::FormatProperties3::default();
    let mut props2 = vk::FormatProperties2::default();
    props2.p_next = std::ptr::from_mut(&mut props3).cast::<std::ffi::c_void>();
    // SAFETY: `device.physical()` belongs to `device.instance()` and both
    // output structs live for the duration of the call.
    unsafe {
        device
            .instance()
            .get_physical_device_format_properties2(device.physical(), format, &mut props2);
    }
    props3.optimal_tiling_features
}

/// What a sampled texture is used for, and what an upload needs.
pub fn default_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC
}

/// An image and the memory committed to it.
pub struct Image {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    description: Description,
}

impl Image {
    /// Creates `description` and its own memory.
    ///
    /// The memory type is the one the adapter says the image needs, picked
    /// by the requirement bits rather than by a guess: a depth target and a
    /// sampled colour texture ask for different things, and the driver is
    /// the authority on which index has them.
    pub fn new(device: &Device, mut description: Description) -> Result<Image, String> {
        description.validate()?;
        let features = optimal_features(device, description.format);
        if device.extensions.host_image_copy
            && features.contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER)
        {
            description.usage |= vk::ImageUsageFlags::HOST_TRANSFER;
        }
        description.usage = supported_usage(description.usage, features);
        let info = description.create_info();
        // SAFETY: the create info borrows nothing that does not outlive the
        // call, and the device is live.
        let image = unsafe { device.device().create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage: {e}"))?;
        // SAFETY: the image was created just above on this device.
        let requirements = unsafe { device.device().get_image_memory_requirements(image) };
        let properties = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let wanted = requirements.memory_type_bits;
        let Some(index) = (0..properties.memory_types.len() as u32)
            .find(|i| wanted & (1 << i) != 0 && is_device_local(&properties.memory_types[*i as usize]))
            .or_else(|| {
                // A machine with no device-local type at all (a software
                // driver) still has to work: the first allowed type is the
                // only answer there is.
                (0..properties.memory_types.len() as u32).find(|i| wanted & (1 << i) != 0)
            })
        else {
            // SAFETY: the image exists and nothing else refers to it.
            unsafe { device.device().destroy_image(image, None) };
            return Err(format!(
                "no memory type fits a {}x{} {:?} image",
                description.width, description.height, description.format
            ));
        };
        // A render target or depth image is critical; a sampled texture is not.
        let target = description.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let mut hint = crate::budget::Hint::new(if target {
            crate::budget::level::CRITICAL
        } else {
            crate::budget::level::NORMAL
        });
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index);
        allocate.p_next = hint.link(std::ptr::null());
        // SAFETY: the size and index came from the driver's own requirements
        // for this image.
        let memory = match unsafe { device.device().allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: the image exists and owns nothing yet.
                unsafe { device.device().destroy_image(image, None) };
                return Err(format!("vkAllocateMemory (image): {e}"));
            }
        };
        // SAFETY: the memory was allocated for exactly this image, and the
        // offset is zero because the allocation is its own.
        if let Err(e) = unsafe { device.device().bind_image_memory(image, memory, 0) } {
            // SAFETY: both were created above and nothing refers to them.
            unsafe {
                device.device().destroy_image(image, None);
                device.device().free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory: {e}"));
        }
        Ok(Image {
            device: device.device().clone(),
            image,
            memory,
            description,
        })
    }

    /// The aspects its format has: `COLOR`, or `DEPTH`/`STENCIL` — what a
    /// barrier's `subresourceRange.aspectMask` must be a subset of.
    pub fn aspects(&self) -> vk::ImageAspectFlags {
        crate::format::aspect(self.description.format)
    }

    /// The handle a view, a copy or a barrier names.
    pub fn handle(&self) -> vk::Image {
        self.image
    }

    /// The same handle as the number a caller without `ash` can hold
    /// (`victory-gpu` names a title texture's image by it, and
    /// `stream::handles::image` turns it back).
    pub fn raw(&self) -> u64 {
        use ash::vk::Handle as _;
        self.image.as_raw()
    }

    /// Its format as the number Vulkan gives it, likewise.
    pub fn format_bits(&self) -> i32 {
        use ash::vk::Handle as _;
        self.description.format.as_raw()
    }

    /// What it was created as.
    pub fn description(&self) -> Description {
        self.description
    }

    /// Its format, which a pipeline's rendering info has to match.
    pub fn format(&self) -> vk::Format {
        self.description.format
    }

    /// Its size in texels.
    pub fn extent(&self) -> vk::Extent2D {
        vk::Extent2D {
            width: self.description.width,
            height: self.description.height,
        }
    }

    /// The subresource range that is the whole image, for a barrier or a
    /// copy. The aspect follows from the format: a depth image has only a
    /// depth aspect, and passing `COLOR` for it is a validation error.
    pub fn whole(&self) -> vk::ImageSubresourceRange {
        // The aspects are `format::aspect`'s answer, not a second table here:
        // a combined depth-stencil view that names only DEPTH is refused by
        // `vkCreateImageView`, which is what a title's depth target is.
        vk::ImageSubresourceRange::default()
            .aspect_mask(crate::format::aspect(self.description.format))
            .level_count(self.description.mip_levels())
            .layer_count(self.description.array_layers())
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: this object created both and holds the device clone that
        // keeps them valid; the image goes before the memory that backs it.
        crate::target_layout::forget(self.image);
        unsafe {
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// Whether a memory type is device-local, which is where a texture belongs.
fn is_device_local(ty: &vk::MemoryType) -> bool {
    ty.property_flags
        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
}

/// A view of an image: what a descriptor and a rendering pass actually name.
pub struct ImageView {
    device: ash::Device,
    view: vk::ImageView,
}

impl ImageView {
    /// A view of `image` for `aspect`, over every mip and layer.
    pub fn new(device: &Device, image: &Image, aspect: vk::ImageAspectFlags) -> Result<ImageView, String> {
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
        let info = vk::ImageViewCreateInfo::default()
            .image(image.handle())
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(range);
        // SAFETY: the image is live (borrowed) and the range is inside what
        // it was created with.
        let view = unsafe { device.device().create_image_view(&info, None) }
            .map_err(|e| format!("vkCreateImageView: {e}"))?;
        Ok(ImageView {
            device: device.device().clone(),
            view,
        })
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
    device: ash::Device,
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
            device: device.device().clone(),
            sampler,
        })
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

    /// A sampled texture must be a transfer destination as well, or its
    /// bytes cannot arrive — the one default that is silent when wrong.
    #[test]
    fn the_default_usage_lets_a_texture_be_uploaded_and_sampled() {
        let usage = default_usage();
        assert!(usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
    }

    #[test]
    fn a_zero_sized_or_formatless_image_is_refused_before_vulkan_sees_it() {
        let ok = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 64, 64);
        assert_eq!(ok.validate(), Ok(()));
        let flat = Description {
            width: 0,
            ..ok
        };
        assert!(flat.validate().is_err());
        let undefined = Description {
            format: vk::Format::UNDEFINED,
            ..ok
        };
        assert!(undefined.validate().is_err());
    }

    /// The create info must not lie about the extent or the tiling: a
    /// sampled image may not be `LINEAR`.
    #[test]
    fn the_create_info_states_what_the_description_says() {
        let description = Description {
            mips: 0,
            layers: 0,
            ..Description::sampled_2d(vk::Format::B8G8R8A8_SRGB, 1280, 720)
        };
        let info = description.create_info();
        assert_eq!(info.extent.width, 1280);
        assert_eq!(info.extent.height, 720);
        assert_eq!(info.extent.depth, 1);
        assert_eq!(info.image_type, vk::ImageType::TYPE_2D);
        assert_eq!(info.tiling, vk::ImageTiling::OPTIMAL);
        assert_eq!(info.mip_levels, 1, "zero means one, not none");
        assert_eq!(info.array_layers, 1);
        assert_eq!(info.initial_layout, vk::ImageLayout::UNDEFINED);
    }

    /// A point-sampled lookup table is `NEAREST` and clamped, and its mip
    /// mode has to be spelled out because `VkSamplerCreateInfo` has no
    /// "none".
    #[test]
    fn a_nearest_clamp_sampler_states_itself() {
        let info = SamplerDescription::nearest_clamp().create_info();
        assert_eq!(info.mag_filter, vk::Filter::NEAREST);
        assert_eq!(info.min_filter, vk::Filter::NEAREST);
        assert_eq!(info.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!(info.anisotropy_enable, vk::FALSE);
        let linear = SamplerDescription::default().create_info();
        assert_eq!(linear.mag_filter, vk::Filter::LINEAR);
        assert_eq!(linear.address_mode_v, vk::SamplerAddressMode::REPEAT);
        assert_eq!(linear.max_lod, vk::LOD_CLAMP_NONE);
    }
}
