//! Descriptor sets and the stand-in image.

use super::*;

/// The descriptor sets a pipeline binds, and the pool they come from.
///
/// [`Layout`] says what a set looks like; this is a set that exists. One
/// pool per `Sets`, sized for exactly the sets it hands out: a console's
/// parameter block is one storage buffer, so a title's frame allocates one
/// set per in-flight frame and nothing else.
///
/// Updating a set is how a drawing caller hands the shader the console
/// memory it reads: the parameter block is a `VkBuffer` whose device address
/// `descriptor::Buffer` already writes, so pointing the set at it is the
/// whole of "bind the root parameters".
pub struct Sets {
    pub(super) device: crate::device::DeviceTable,
    pub(super) pool: vk::DescriptorPool,
    pub(super) sets: Vec<vk::DescriptorSet>,
}

impl Sets {
    /// `count` sets of `layout`, from a pool made for them.
    ///
    /// The pool takes `layout`'s bindings as its limits, so asking for a set
    /// the pool cannot give fails here rather than at the first bind.
    pub fn new(device: &Device, layout: &Layout, count: u32) -> Result<Sets, String> {
        if count == 0 {
            return Err("a descriptor pool needs at least one set".to_owned());
        }
        let wanted = bindings();
        let skip = usize::from(layout.uses_push_descriptor());
        let sizes: Vec<vk::DescriptorPoolSize> = wanted
            .iter()
            .skip(skip)
            .map(|b| {
                vk::DescriptorPoolSize::default()
                    .ty(b.descriptor_type)
                    .descriptor_count(b.descriptor_count * count)
            })
            .collect();
        let pooled_layouts = &layout.sets()[skip..];
        let mut info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count.saturating_mul(pooled_layouts.len() as u32))
            .pool_sizes(&sizes);
        if device.extensions.descriptor_indexing {
            info = info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        }
        // SAFETY: no set is allocated outside this pool, and the create info
        // borrows `sizes`, a local that outlives the call.
        let pool = unsafe { device.device().create_descriptor_pool(&info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
        let layouts: Vec<vk::DescriptorSetLayout> = (0..count)
            .flat_map(|_| pooled_layouts.iter().copied())
            .collect();
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: every layout in `layouts` was created from this device and
        // the pool has room for `count` sets of it.
        let sets = match unsafe { device.device().allocate_descriptor_sets(&allocate) } {
            Ok(sets) => sets,
            Err(e) => {
                // SAFETY: the pool was created just above and owns nothing
                // else.
                unsafe { device.device().destroy_descriptor_pool(pool, None) };
                return Err(format!("vkAllocateDescriptorSets: {e}"));
            }
        };
        Ok(Sets {
            device: crate::device::DeviceTable::of(device.device()),
            pool,
            sets,
        })
    }

    /// The sets, in the order they were allocated.
    pub fn all(&self) -> &[vk::DescriptorSet] {
        &self.sets
    }

    /// The set at `index`, for a frame that takes its own from a ring.
    pub fn get(&self, index: usize) -> Option<vk::DescriptorSet> {
        self.sets.get(index).copied()
    }

    /// How many sets the pool handed out.
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// Whether there are no sets, which `new` never makes.
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// Points `index`'s parameter block at `buffer`, whole.
    ///
    /// This is the one update the layout has a binding for, so it is named
    /// after the root parameters it carries rather than taking a generic
    /// `WriteDescriptorSet`: a caller cannot pass the wrong binding, and the
    /// range is the buffer's own.
    pub fn set_parameters(
        &self,
        index: usize,
        buffer: vk::Buffer,
        size: vk::DeviceSize,
    ) -> Result<(), String> {
        let Some(set) = self.get(index) else {
            return Err(format!(
                "no descriptor set at {index}: the pool holds {}",
                self.sets.len()
            ));
        };
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(size)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(PARAMETERS_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .buffer_info(&info)];
        // SAFETY: the write names a set this pool owns, a binding the layout
        // declares, and a buffer-info array that outlives the call.
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
        Ok(())
    }

    /// Points `index`'s sampled-image array at `image`: one descriptor, the
    /// rest of `SAMPLED_COUNT` deliberately unwritten.
    ///
    /// A draw samples whatever index its shader names, so a set whose array
    /// nobody wrote is `VUID-vkCmdDraw-None-08114` at the first draw. Writing
    /// entry zero to a real image and sampler makes the bind legal; the
    /// remaining entries are legal unwritten because the set-1 layout states
    /// `PARTIALLY_BOUND` (`Layout::new`). A null image view is not the same
    /// thing: it needs `nullDescriptor`, which this device has but which says
    /// the read is zero rather than that the descriptor exists.
    pub fn set_sampled_placeholder(
        &self,
        index: usize,
        image: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let Some(set) = self.get(index) else {
            return Err(format!(
                "no descriptor set at {index}: the pool holds {}",
                self.sets.len()
            ));
        };
        let one = vk::DescriptorImageInfo::default()
            .image_view(crate::image::array_twin::sampled(image))
            .sampler(sampler)
            .image_layout(layout);
        const CHUNK: u32 = 1024;
        let chunk = [one; CHUNK as usize];
        let mut offset = 0u32;
        while offset < SAMPLED_COUNT {
            let count = (SAMPLED_COUNT - offset).min(CHUNK);
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(SAMPLED_BINDING)
                .dst_array_element(offset)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&chunk[..count as usize])];
            // SAFETY: the write names a set this pool owns, a binding the layout
            // declares, and an image-info array that outlives the call; the view
            // and sampler belong to the caller and outlive the set.
            unsafe { self.device.update_descriptor_sets(&write, &[]) };
            offset += count;
        }
        Ok(())
    }
}

impl Drop for Sets {
    fn drop(&mut self) {
        // SAFETY: this object created the pool and holds the device clone
        // that keeps it valid; destroying a pool frees every set from it, so
        // the sets are not freed separately.
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: this object created both, in this order, and holds the
        // device clone that made them, so the device cannot be gone yet.
        unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            for set in &self.sets {
                self.device.destroy_descriptor_set_layout(*set, None);
            }
        }
    }
}

/// The image set 1's array points at until a title binds a texture: one
/// opaque white texel, sampled linearly and clamped.
///
/// A descriptor must name a real image: a `VK_NULL_HANDLE` view is only legal
/// with `nullDescriptor` and reads zero rather than proving the descriptor was
/// written, which is the whole of `VUID-vkCmdDraw-None-08114`.
pub struct StandIn {
    /// Taken before the image it views, which is why it is declared first.
    pub(super) view: ImageView,
    pub(super) sampler: Sampler,
    /// Dropped after the view: a `VkImageView` over freed memory is the
    /// use-after-free validation reports.
    pub(super) _image: Image,
    /// 1x1 `R8G8B8A8_UNORM` storage-capable stand-in in `GENERAL` layout used
    /// to clear retired Set 2 (`STORAGE_IMAGE`) descriptor slots safely.
    pub(super) storage_view: ImageView,
    pub(super) _storage_image: Image,
}

impl StandIn {
    /// A `1x1` `R8G8B8A8_UNORM` image filled zero (matching D3D12 null SRV `(0,0,0,0)`),
    /// its view, and a clamped sampler — the layout the upload leaves it in.
    pub(super) fn new(device: &Device) -> Result<StandIn, String> {
        let description = crate::image::Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let image = Image::new(device, description)?;
        // `upload` submits and waits, so the texel is there before the
        // descriptor can name it and the layout is `SHADER_READ_ONLY_OPTIMAL`.
        // `VICTORY_STAND_IN=RRGGBBAA` tints it: a draw that samples the
        // stand-in (no texture resolved for its slot) then shows in that
        // colour instead of passing for transparent black content.
        let texel = std::env::var("VICTORY_STAND_IN")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim_start_matches('#'), 16).ok())
            .map_or([0x00; 4], u32::to_be_bytes);
        crate::upload::upload(device, &image, &texel)?;
        let view = ImageView::new(device, &image, vk::ImageAspectFlags::COLOR)?;
        let sampler = Sampler::new(
            device,
            crate::image::SamplerDescription {
                filter: vk::Filter::LINEAR,
                address: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                mipmap_mode: Some(vk::SamplerMipmapMode::LINEAR),
            },
        )?;
        let mut storage_desc =
            crate::image::Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 1, 1);
        storage_desc.usage |= vk::ImageUsageFlags::STORAGE;
        let storage_image = Image::new(device, storage_desc)?;
        crate::upload::transition_to_general(device, &storage_image)?;
        let storage_view = ImageView::new(device, &storage_image, vk::ImageAspectFlags::COLOR)?;
        Ok(StandIn {
            view,
            sampler,
            _image: image,
            storage_view,
            _storage_image: storage_image,
        })
    }

    /// The view a descriptor names.
    pub(super) fn view(&self) -> vk::ImageView {
        self.view.handle()
    }

    /// The `GENERAL`-layout storage view used when clearing retired Set 2 slots.
    pub(super) fn storage_view(&self) -> vk::ImageView {
        self.storage_view.handle()
    }

    /// The sampler that descriptor carries.
    pub(super) fn sampler(&self) -> vk::Sampler {
        self.sampler.handle()
    }

    /// The layout `upload` left the image in.
    pub(super) fn layout() -> vk::ImageLayout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}
