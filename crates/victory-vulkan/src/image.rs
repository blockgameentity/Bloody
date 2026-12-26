//! Images, views and samplers: the target of every texture the title makes.
//!
//! `victory-gpu`'s `host.rs` creates a texture with
//! `CreateCommittedResource` — an image with its own dedicated allocation —
//! then `CreateShaderResourceView` to bind it, and a sampler to filter it.
//! Those three are [`Image`], [`ImageView`] and [`Sampler`].
//!
//! A committed resource has no Vulkan equivalent by name, but it does by
//! shape: `vkCreateImage` plus memory for it. Which memory is now a choice
//! (`PLAN.md` §10): a range of a 256 MiB block shared with the other images
//! ([`crate::blocks`]), sizing itself from `maintenance4` when the device
//! offers it, or -- with `VICTORY_IMAGE_BLOCKS=0`, and always for an image
//! above 64 MiB or one that prefers it -- an allocation of its own, which is
//! what every image had before §10.
//!
//! Nothing here guesses a format: the caller names the console's
//! [`crate::format`] and the translation to a `vk::Format` happens in one
//! place, so an unsupported one is an error rather than a black texture.

use ash::vk;

use crate::MemoryMode;
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

pub mod array_twin;
mod description;
mod reqs_cache;
mod view;
mod view_shaped;

pub use description::{
    Description, block_view_format, default_usage, detile_view_bytes, detile_view_format,
};
pub use view::{ImageView, Sampler, SamplerDescription};
pub use view_shaped::{ViewPlane, view_components};



/// An image and the memory it is bound to.
///
/// With image blocks on -- the default -- that memory is a range of a shared
/// 256 MiB block, and [`Memory::Block`] says which (`PLAN.md` §10). With
/// `VICTORY_IMAGE_BLOCKS=0` it is an allocation of the image's own, which is
/// what every image did before §10 and what an image above 64 MiB or with
/// `prefers_dedicated` still does.
pub struct Image {
    device: std::sync::Arc<ash::Device>,
    image: vk::Image,
    memory: Memory,
    description: Description,
    transfer_concurrent: bool,
}

/// The memory an image is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// An allocation of this image alone.
    Dedicated(vk::DeviceMemory),
    /// A range of a block shared with other images: its memory, its offset in
    /// it, and the block's identity, which is what gives the range back.
    Block(crate::blocks::Placed),
}

impl Memory {
    /// The `VkDeviceMemory` behind the image, whether it is its own or a
    /// block's.
    pub fn handle(&self) -> vk::DeviceMemory {
        match self {
            Memory::Dedicated(memory) => *memory,
            Memory::Block(placed) => placed.memory,
        }
    }

    /// Where in that memory the image starts. Zero for an allocation of its
    /// own.
    pub fn offset(&self) -> u64 {
        match self {
            Memory::Dedicated(_) => 0,
            Memory::Block(placed) => placed.offset,
        }
    }

    /// Whether the image shares its memory with others.
    pub fn is_block(&self) -> bool {
        matches!(self, Memory::Block(_))
    }
}

/// `vkCreateImage`, the whole memory placement (block hit, new block or dedicated) and one
/// dedicated `vkAllocateMemory` (`dur.*` in `counters-*.json`: the `image_create` tail).
static CREATE_IMAGE: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("vk_create_image");
static PLACE_MEMORY: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("image_place_memory");
/// `vkBindImageMemory` of every image (`dur.vk_bind_image.*`).
static BIND_IMAGE: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("vk_bind_image");

/// `VICTORY_DCC_FORMAT_LIST=0` opts out of the format list (read once, not per image).
fn dcc_format_list() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_DCC_FORMAT_LIST").is_some_and(|v| v == "0"))
}

static DEDICATED_ALLOC: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("dedicated_alloc");

impl Image {
    /// Creates `description` and binds it to memory.
    ///
    /// The memory type is the one the adapter says the image needs, picked
    /// by the requirement bits rather than by a guess: a depth target and a
    /// sampled colour texture ask for different things, and the driver is
    /// the authority on which index has them.
    pub fn new(device: &Device, mut description: Description) -> Result<Image, String> {
        description.validate()?;
        description.mips = description.clamped_mips();
        description.layers = description.array_layers();
        let features = device.optimal_format_features(description.format);
        // Only when asked for (`VICTORY_HOST_IMAGE_COPY=1`): the usage puts
        // the image in the BAR1-charged memory type. Without it the image is
        // plain VRAM and its bytes arrive through `crate::staging`.
        if device.host_copy_images()
            && features.contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER)
        {
            description.usage |= vk::ImageUsageFlags::HOST_TRANSFER;
        }
        description.restrict_usage(device, features);
        // `maintenance4` sizes the image before it exists; without it the
        // image is created first and asked afterwards (`PLAN.md` §2.1).
        let mut info = description.create_info();
        let dedicated_transfer = device
            .has_dedicated_transfer_family()
            .then(|| device.transfer_family());
        let dedicated_compute = device
            .has_dedicated_compute_family()
            .then(|| device.compute_family());
        let (concurrent_families, concurrent_count, transfer_concurrent) =
            description::image_sharing_families(
                device.graphics_family(),
                dedicated_transfer,
                dedicated_compute,
                description.usage,
            );
        if concurrent_count > 1 {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&concurrent_families[..concurrent_count]);
        }
        // O13: whenever `MUTABLE_FORMAT` is set solely for P5(b) detile views
        // (not typeless color resources that may cast to arbitrary compatible
        // formats), chain `VkImageFormatListCreateInfo` listing only the detile
        // view format(s) so NVIDIA preserves hardware lossless DCC compression
        // (default ON; `VICTORY_DCC_FORMAT_LIST=0` opts out).
        let dcc_formats: [vk::Format; 2];
        let mut format_list = vk::ImageFormatListCreateInfo::default();
        let mut format_listed = false;
        if description.block_view_compatible
            && !description.mutable_format
            && dcc_format_list()
            && let Some(vf) = detile_view_format(description.format)
        {
            dcc_formats = [description.format, vf];
            let list_slice = if description.format == vf {
                &dcc_formats[..1]
            } else {
                &dcc_formats[..]
            };
            format_list = vk::ImageFormatListCreateInfo::default().view_formats(list_slice);
            info.p_next = std::ptr::from_mut(&mut format_list).cast();
            format_listed = true;
        }
        let sized = if device.has_maintenance4() {
            let families = if concurrent_count > 1 { concurrent_count } else { 1 };
            let key = reqs_cache::key(
                ash::vk::Handle::as_raw(device.device().handle()),
                &description,
                families,
                format_listed,
            );
            let sized = reqs_cache::get_or_query(key, || {
                let ask = vk::DeviceImageMemoryRequirements::default().create_info(&info);
                let mut dedicated = vk::MemoryDedicatedRequirements::default();
                let mut out = vk::MemoryRequirements2::default();
                out.p_next = std::ptr::from_mut(&mut dedicated).cast();
                // SAFETY: `ask` names a create info that outlives the call and
                // `out` (with `dedicated` behind it) is a local that does too.
                unsafe {
                    device
                        .device()
                        .get_device_image_memory_requirements(&ask, &mut out)
                };
                reqs_cache::Reqs {
                    requirements: out.memory_requirements,
                    dedicated: dedicated.prefers_dedicated_allocation == vk::TRUE
                        || dedicated.requires_dedicated_allocation == vk::TRUE,
                }
            });
            Some((sized.requirements, sized.dedicated))
        } else {
            None
        };
        // SAFETY: as above.
        let image = {
            let _t = CREATE_IMAGE.time();
            unsafe { device.device().create_image(&info, None) }
        }
            .map_err(|e| format!("vkCreateImage: {e}"))?;
        // SAFETY: the image was created just above on this device.
        let requirements = sized
            .map(|(requirements, _)| requirements)
            .unwrap_or_else(|| unsafe { device.device().get_image_memory_requirements(image) });
        // `requiresDedicatedAllocation` is only answered by a query that was
        // given the create info, which is the `maintenance4` one above; the
        // per-image call has no such field, and a driver that requires one
        // without `maintenance4` is a driver whose block binding fails
        // visibly in `vkBindImageMemory` rather than silently.
        let dedicated_allocation = sized.is_some_and(|(_, dedicated)| dedicated);
        let properties = device.memory_properties();
        let Some(index) = choose_type(properties, requirements.memory_type_bits) else {
            // SAFETY: the image exists and nothing else refers to it.
            unsafe { device.device().destroy_image(image, None) };
            return Err(format!(
                "no memory type fits a {}x{} {:?} image",
                description.width, description.height, description.format
            ));
        };
        let request = crate::blocks::Request {
            size: requirements.size,
            alignment: requirements.alignment,
            granularity: device.buffer_image_granularity(),
            // Every image this type creates is `OPTIMAL`-tiled, and a block
            // holds nothing else.
            kind: crate::blocks::Kind::Optimal,
            prefers_dedicated: description.prefers_dedicated,
            dedicated_allocation,
        };
        let placing = PLACE_MEMORY.time();
        let memory = match crate::image_blocks() {
            // `VICTORY_IMAGE_BLOCKS=0` or a dedicated image: one allocation of
            // its own, which is what every image did before §10.
            mode if mode == MemoryMode::Dedicated || request.dedicated() => {
                dedicated(device, image, &description, &requirements, index)
            }
            _ => match crate::blocks::place(device.device(), index, &request) {
                Ok(placed) => Ok(Memory::Block(placed)),
                // The allocator owns one `VkDeviceMemory` and one `Suballoc`
                // per block: a driver that refuses it refuses the image, and
                // saying so is better than a second path nothing exercises.
                Err(e) => Err(e),
            },
        };
        drop(placing);
        let memory = match memory {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: the image exists and owns nothing yet.
                unsafe { device.device().destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: the memory is a block range or an allocation for this
        // image, and the offset is inside it (`vkBindImageMemory2`'s own
        // rule, satisfied by the allocator's rounding).
        let binding = BIND_IMAGE.time();
        let bound = unsafe {
            device
                .device()
                .bind_image_memory(image, memory.handle(), memory.offset())
        };
        drop(binding);
        if let Err(e) = bound {
            // SAFETY: the image exists and nothing is bound to the memory.
            match memory {
                Memory::Dedicated(memory) => unsafe {
                    device.device().destroy_image(image, None);
                    device.device().free_counted(memory);
                },
                Memory::Block(placed) => {
                    unsafe { device.device().destroy_image(image, None) };
                    crate::blocks::release(device.device(), placed);
                }
            }
            return Err(format!("vkBindImageMemory: {e}"));
        }
        crate::target_layout::note_subresources(image, description.format, description.mips, description.layers);
        Ok(Image {
            device: device.device_shared(),
            image,
            memory,
            description,
            transfer_concurrent,
        })
    }

    /// Whether staging transfers on [`Device::transfer_queue`] may touch this image directly.
    pub fn is_transfer_concurrent(&self) -> bool {
        self.transfer_concurrent
    }

    /// Whether this image was created with `VK_IMAGE_USAGE_STORAGE_BIT`.
    pub fn supports_storage(&self) -> bool {
        self.description.usage.contains(vk::ImageUsageFlags::STORAGE)
    }

    /// Whether this image has a depth aspect (`D16_UNORM`, `D24_UNORM_S8_UINT`,
    /// `D32_SFLOAT`, `D32_SFLOAT_S8_UINT`, etc.).
    pub fn is_depth(&self) -> bool {
        self.aspects().contains(vk::ImageAspectFlags::DEPTH)
    }

    /// Description and depth-copy conversion mode for a companion colour
    /// storage-image twin mirroring this 2D depth image's depth plane.
    /// The `R8_UINT` twin a stencil-plane UAV writes through ([`crate::stencil_copy`]),
    /// or `None` for an image without a stencil aspect.
    pub fn stencil_twin_spec(&self) -> Option<(Description, crate::depth_copy::DepthCopyMode)> {
        if !crate::format::aspect(self.description.format).contains(vk::ImageAspectFlags::STENCIL) {
            return None;
        }
        let (mut desc, _) = self.depth_twin_spec()?;
        desc.format = vk::Format::R8_UINT;
        Some((desc, crate::depth_copy::DepthCopyMode::Stencil8))
    }

    pub fn depth_twin_spec(&self) -> Option<(Description, crate::depth_copy::DepthCopyMode)> {
        if !self.is_depth() || !self.description.is_2d() {
            return None;
        }
        let (format, mode) = match self.description.format {
            vk::Format::D16_UNORM
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT => {
                (vk::Format::R16_UNORM, crate::depth_copy::DepthCopyMode::Steps16)
            }
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {
                (vk::Format::R32_SFLOAT, crate::depth_copy::DepthCopyMode::Float)
            }
            _ => return None,
        };
        let desc = Description {
            image_type: vk::ImageType::TYPE_2D,
            format,
            width: self.description.width,
            height: self.description.height,
            depth: 1,
            mips: 1,
            layers: self.description.array_layers(),
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                // A frame capture reads it back.
                | vk::ImageUsageFlags::TRANSFER_SRC,
            prefers_dedicated: false,
            block_view_compatible: false,
            mutable_format: true,
        };
        Some((desc, mode))
    }

    /// Whether this image's tracked layout is currently `VK_IMAGE_LAYOUT_GENERAL`.
    pub fn is_general(&self) -> bool {
        crate::target_layout::get(self.image) == vk::ImageLayout::GENERAL
    }

    /// The memory it is bound to, and where in it.
    pub fn memory(&self) -> Memory {
        self.memory
    }

    /// The aspects its format has: `COLOR`, or `DEPTH`/`STENCIL` -- what a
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
        // SAFETY: this object created the image and holds the device clone
        // that keeps it valid; the image goes before the memory that backs
        // it, and a block range goes back to the allocator that placed it.
        crate::target_layout::forget(self.image);
        unsafe { self.device.destroy_image(self.image, None) };
        match self.memory {
            Memory::Dedicated(memory) => unsafe { self.device.free_counted(memory) },
            Memory::Block(placed) => crate::blocks::release(&self.device, placed),
        }
    }
}

/// An allocation of the image's own: what every image had before §10, and
/// what an image above 64 MiB or one that prefers it still gets.
fn dedicated(
    device: &Device,
    image: vk::Image,
    description: &Description,
    requirements: &vk::MemoryRequirements,
    index: u32,
) -> Result<Memory, String> {
    // `VUID-VkMemoryAllocateInfo-pNext-00639`: an allocation naming an image
    // is that image's alone, which is why `prefers_dedicated` and this path
    // are the same thing. The driver requires it for the images that would
    // otherwise be plain allocations of this size.
    let mut info = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(index);
    // A render target or depth image is critical; a sampled texture is not.
    let target = description.usage.intersects(
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let mut hint = crate::budget::Hint::new(if target {
        crate::budget::level::CRITICAL
    } else {
        crate::budget::level::NORMAL
    });
    allocate.p_next = hint.link(std::ptr::null());
    info.p_next = allocate.p_next.cast_mut();
    allocate.p_next = std::ptr::from_ref(&info).cast();
    let _t = DEDICATED_ALLOC.time();
    // SAFETY: the size and index came from the driver's own requirements for
    // this image, which is the one `info` names.
    unsafe { device.device().allocate_named(&allocate, if target { "image_dedicated_target" } else { "image_dedicated" }) }
        .map(Memory::Dedicated)
        .map_err(|e| format!("vkAllocateMemory (image): {e}"))
}

/// The memory type an image of `wanted` bits belongs in.
///
/// Device-local first: that is where a texture lives on a discrete host. A
/// `DEVICE_LOCAL | HOST_VISIBLE` type that is not a large BAR is the 256 MiB
/// window of an old card, which `PLAN.md` §2.1 rule 1 keeps a title's memory
/// out of -- so on a GTX 1060 the answer is the host type the driver allows,
/// a path rather than a refusal. A machine with no device-local type at all
/// (a software driver) is the same case with nothing preferred.
fn choose_type(properties: &vk::PhysicalDeviceMemoryProperties, wanted: u32) -> Option<u32> {
    let types = 0..properties.memory_types.len() as u32;
    let allowed = |i: &u32| wanted & (1 << i) != 0 && crate::blocks::homes_images(properties, *i);
    types
        .clone()
        .find(|i| allowed(i) && is_device_local(&properties.memory_types[*i as usize]))
        .or_else(|| types.clone().find(|i| allowed(i)))
        // The only type the driver allows is that small BAR, or a table this
        // call cannot read: the first allowed type is still an image.
        .or_else(|| types.into_iter().find(|i| wanted & (1 << i) != 0))
}

/// The device's `maintenance4` sizing, and the adapter's `bufferImageGranularity`
/// with it: what a caller deciding an image's memory needs to know.
pub fn memory_details(device: &Device) -> (bool, u64) {
    (device.has_maintenance4(), device.buffer_image_granularity())
}

/// Whether a memory type is device-local, which is where a texture belongs.
fn is_device_local(ty: &vk::MemoryType) -> bool {
    ty.property_flags
        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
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
        let flat = Description { width: 0, ..ok };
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

    #[test]
    fn image_sharing_families_combines_graphics_transfer_and_compute() {
        use vk::ImageUsageFlags as U;
        // Sampled upload texture on RTX 4090 (gfx=0, xfer=1, compute=2): shares all 3.
        let (f, n, xfer_ok) =
            description::image_sharing_families(0, Some(1), Some(2), U::SAMPLED | U::TRANSFER_DST);
        assert_eq!(&f[..n], &[0, 1, 2]);
        assert!(xfer_ok);

        // Color render target: excludes transfer, still shares [0, 2] with compute.
        let (f, n, xfer_ok) = description::image_sharing_families(
            0,
            Some(1),
            Some(2),
            U::COLOR_ATTACHMENT | U::SAMPLED | U::TRANSFER_DST,
        );
        assert_eq!(&f[..n], &[0, 2]);
        assert!(!xfer_ok);

        // Depth target: shares [0, 2] with compute.
        let (f, n, xfer_ok) = description::image_sharing_families(
            0,
            Some(1),
            Some(2),
            U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED,
        );
        assert_eq!(&f[..n], &[0, 2]);
        assert!(!xfer_ok);

        // Storage image with only dedicated compute: shares [0, 2].
        let (f, n, xfer_ok) =
            description::image_sharing_families(0, None, Some(2), U::STORAGE | U::SAMPLED);
        assert_eq!(&f[..n], &[0, 2]);
        assert!(xfer_ok);

        // Single family (no dedicated transfer or compute): EXCLUSIVE (count == 1).
        let (f, n, xfer_ok) =
            description::image_sharing_families(0, None, None, U::STORAGE | U::COLOR_ATTACHMENT);
        assert_eq!(&f[..n], &[0]);
        assert!(xfer_ok);
    }
}
