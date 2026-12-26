//! Descriptor writes.

use super::*;

impl Mirror {
    /// Writes a storage-buffer descriptor at `index`, for a caller in another
    /// crate that should not need `ash` to name the descriptor type.
    pub fn write_storage_buffer(
        &mut self,
        index: u32,
        address: u64,
        bytes: u64,
    ) -> Result<(), String> {
        self.write_buffer(index, vk::DescriptorType::STORAGE_BUFFER, address, bytes)
    }

    /// Writes a buffer descriptor at `index`: a device address and a size, and
    /// no `VkBuffer` in the descriptor.
    ///
    /// `ty` is the descriptor's kind: G4 proved `STORAGE_BUFFER` (a shader's
    /// `OpBufferPointerEXT`); `UNIFORM_BUFFER` is the other a title heap holds.
    pub fn write_buffer(
        &mut self,
        index: u32,
        ty: vk::DescriptorType,
        address: u64,
        bytes: u64,
    ) -> Result<(), String> {
        let dest = self.resource_dest(index, self.sizes.buffer)?;
        let span = vk::DeviceAddressRangeKHR {
            address,
            size: bytes,
        };
        let mut info = vk::ResourceDescriptorInfoEXT::default().ty(ty);
        info.data = vk::ResourceDescriptorDataEXT {
            p_address_range: &span,
        };
        // SAFETY: `dest` is inside the bound resource heap's user range, and
        // `span` outlives the call.
        unsafe { self.api.write_resource_descriptors(&[info], &[dest]) }
            .map_err(|e| format!("vkWriteResourceDescriptorsEXT(index {index}): {e}"))?;
        self.note(index, Want::buffer(address, bytes));
        Ok(())
    }

    /// Writes a sampled-image descriptor at `index`, from the create info a
    /// `VkImageView` would have been made from: no view object is created.
    pub fn write_image(
        &mut self,
        index: u32,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        self.write_image_as(index, vk::DescriptorType::SAMPLED_IMAGE, view, layout)
    }

    /// [`Mirror::write_image`] for a descriptor of kind `ty` (`SAMPLED_IMAGE` or
    /// `STORAGE_IMAGE`). Change-only: a write naming what the index already
    /// names is skipped.
    pub fn write_image_as(
        &mut self,
        index: u32,
        ty: vk::DescriptorType,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let want = Want::image(view);
        if self.record.wants(index, want) {
            return Ok(());
        }
        let dest = self.resource_dest(index, self.sizes.image)?;
        let image = vk::ImageDescriptorInfoEXT::default()
            .view(view)
            .layout(layout);
        let mut info =
            vk::ResourceDescriptorInfoEXT::default().ty(ty);
        info.data = vk::ResourceDescriptorDataEXT { p_image: &image };
        // SAFETY: `dest` is inside the bound resource heap's user range, and
        // every pointee outlives the call.
        unsafe { self.api.write_resource_descriptors(&[info], &[dest]) }
            .map_err(|e| format!("vkWriteResourceDescriptorsEXT(index {index}): {e}"))?;
        self.note(index, want);
        Ok(())
    }

    /// Writes `count` consecutive slots starting at `start_index` with the same image view,
    /// batching `vkWriteResourceDescriptorsEXT` in stack chunks (used by Set 1/2 stand-in prefill).
    pub(in crate::desc_heap) fn write_images_repeat(
        &mut self,
        start_index: u32,
        count: u32,
        ty: vk::DescriptorType,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let end = start_index
            .checked_add(count)
            .ok_or_else(|| format!("descriptor heap range {start_index}+{count} overflows u32"))?;
        if u64::from(end) > self.resources.layout.slots() {
            return Err(format!(
                "descriptor heap range {start_index}..{end} is past the last slot ({} slots of {STRIDE} bytes)",
                self.resources.layout.slots()
            ));
        }
        let want = Want::image(view);
        self.record.reserve_to(end as usize);
        let image = vk::ImageDescriptorInfoEXT::default()
            .view(view)
            .layout(layout);
        let mut proto = vk::ResourceDescriptorInfoEXT::default().ty(ty);
        proto.data = vk::ResourceDescriptorDataEXT { p_image: &image };

        const CHUNK: usize = 256;
        let infos = [proto; CHUNK];
        let mut dests = [range(std::ptr::null_mut(), 0); CHUNK];
        let mut written_indices = [0u32; CHUNK];
        let mut pending = 0usize;
        let size = self.sizes.image;

        for index in start_index..end {
            if self.record.wants(index, want) {
                continue;
            }
            let off = super::super::index_offset(index) as usize;
            // SAFETY: `index < end <= self.resources.layout.slots()`, so `off + size` is in the user range.
            dests[pending] = range(unsafe { self.resources.mapped.add(off) }, size);
            written_indices[pending] = index;
            pending += 1;
            if pending == CHUNK {
                // SAFETY: all `dests[..pending]` lie inside the user range and `image` outlives the call.
                unsafe { self.api.write_resource_descriptors(&infos[..pending], &dests[..pending]) }
                    .map_err(|e| format!("vkWriteResourceDescriptorsEXT(batch {start_index}..{end}): {e}"))?;
                for &idx in &written_indices[..pending] {
                    self.note(idx, want);
                }
                pending = 0;
            }
        }
        if pending > 0 {
            // SAFETY: all `dests[..pending]` lie inside the user range and `image` outlives the call.
            unsafe { self.api.write_resource_descriptors(&infos[..pending], &dests[..pending]) }
                .map_err(|e| format!("vkWriteResourceDescriptorsEXT(batch {start_index}..{end}): {e}"))?;
            for &idx in &written_indices[..pending] {
                self.note(idx, want);
            }
        }
        Ok(())
    }

    /// Writes a sampler descriptor into the sampler heap: a sampler descriptor
    /// is a `VkSamplerCreateInfo`, not a `VkSampler`.
    pub fn write_sampler(
        &mut self,
        index: u32,
        sampler: &vk::SamplerCreateInfo<'_>,
    ) -> Result<(), String> {
        let dest = self
            .samplers
            .dest(index, self.sizes.sampler)
            .ok_or_else(|| {
                format!(
                    "sampler heap index {index} is past the last slot ({} slots)",
                    self.samplers.layout.slots()
                )
            })?;
        // SAFETY: `dest` is inside the bound sampler heap's user range, and
        // the create info outlives the call.
        unsafe { self.api.write_sampler_descriptors(&[*sampler], &[dest]) }
            .map_err(|e| format!("vkWriteSamplerDescriptorsEXT(index {index}): {e}"))?;
        Ok(())
    }
}
