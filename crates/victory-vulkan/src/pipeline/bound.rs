//! Updates of the bound sets.

use super::*;

impl Bound {
    /// The sets, in set order, which is what a bind takes.
    pub fn all(&self) -> &[vk::DescriptorSet] {
        self.sets.as_ref().map_or(&[], Sets::all)
    }

    /// The set index the bind starts at: set 0, the parameters.
    pub fn first_set(&self) -> u32 {
        PARAMETERS_SET
    }

    /// Whether set 0 uses Vulkan 1.4 `pushDescriptor`.
    pub fn uses_push_descriptor(&self) -> bool {
        self.push_parameters
    }

    /// Whether Set 0 / Set 1 / Set 2 are backed by `VK_EXT_descriptor_buffer`.
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.desc_buffers.is_some()
    }

    /// The parameters ring `VkBuffer` handle (for `vkCmdPushDescriptorSet`).
    pub fn parameters_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Set 2 (the storage-image descriptor set).
    pub fn storage_set(&self) -> Option<vk::DescriptorSet> {
        let index = if self.push_parameters {
            STORAGE_SET as usize - 1
        } else {
            STORAGE_SET as usize
        };
        self.sets.as_ref().and_then(|sets| sets.get(index))
    }

    /// Set 1 (the sampled-image descriptor set).
    pub fn sampled_set(&self) -> Option<vk::DescriptorSet> {
        let index = if self.push_parameters {
            0
        } else {
            SAMPLED_SET as usize
        };
        self.sets.as_ref().and_then(|sets| sets.get(index))
    }

    /// The stand-in sampler, usable for binding real title textures into Set 1.
    pub fn stand_in_sampler(&self) -> vk::Sampler {
        self._stand_in.sampler()
    }

    /// Writes a real title texture into slot `slot` (`0..SAMPLED_COUNT`) of Set 1.
    pub fn update_sampled(&self, slot: u32, image: vk::ImageView, layout: vk::ImageLayout) {
        if slot >= SAMPLED_COUNT {
            return;
        }
        if crate::capture::shadow::armed() {
            use ash::vk::Handle as _;
            let stand_in = image == self._stand_in.view();
            crate::capture::shadow::note_sampled(slot, if stand_in { 0 } else { image.as_raw() }, layout.as_raw());
        }
        crate::desc_heap::sets::sampled(slot, ash::vk::Handle::as_raw(image), layout);
        if let Some(ref db) = self.desc_buffers {
            db.write_sampled(slot, crate::image::array_twin::sampled(image), self._stand_in.sampler(), layout);
            return;
        }
        self.write_sampled_descriptor(slot, image, layout);
    }

    pub(super) fn write_sampled_descriptor(&self, slot: u32, image: vk::ImageView, layout: vk::ImageLayout) {
        let Some(set) = self.sampled_set() else {
            return;
        };
        let info = [vk::DescriptorImageInfo::default()
            .image_view(crate::image::array_twin::sampled(image))
            .sampler(self._stand_in.sampler())
            .image_layout(layout)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(SAMPLED_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        // SAFETY: `set` belongs to `self.sets` on `self.device`, `slot < SAMPLED_COUNT`,
        // and `image` is a live `VkImageView` whose layout matches `layout`.
        let _guard = self.update_lock.lock();
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
    }

    /// Resets `slot` (`1..SAMPLED_COUNT`) back to the stand-in texture so a
    /// retired `VkImageView` is never left dangling in Set 1.
    pub fn clear_sampled(&self, slot: u32) {
        if slot == 0 || slot >= SAMPLED_COUNT {
            return;
        }
        crate::capture::shadow::note_sampled(slot, 0, 0);
        crate::desc_heap::sets::sampled(slot, ash::vk::Handle::as_raw(self._stand_in.view()), StandIn::layout());
        if let Some(ref db) = self.desc_buffers {
            db.clear_sampled(slot);
            return;
        }
        self.write_sampled_descriptor(slot, self._stand_in.view(), StandIn::layout());
    }

    /// Writes a UAV into slot `slot` (`1..SAMPLED_COUNT`) of Set 2, in the
    /// image's `GENERAL` layout. Slot zero is deliberately left unwritten and
    /// guarded in SPIR-V.
    pub fn update_storage_raw(&self, slot: u32, view_raw: u64) {
        use ash::vk::Handle as _;
        if slot == 0 || slot >= SAMPLED_COUNT || view_raw == 0 {
            return;
        }
        if crate::capture::shadow::armed() {
            crate::capture::shadow::note_storage(slot, if view_raw == self._stand_in.storage_view().as_raw() { 0 } else { view_raw });
        }
        crate::desc_heap::sets::storage(slot, view_raw);
        if let Some(ref db) = self.desc_buffers {
            db.write_storage(slot, vk::ImageView::from_raw(view_raw));
            return;
        }
        self.write_storage_descriptor(slot, view_raw);
    }

    pub(super) fn write_storage_descriptor(&self, slot: u32, view_raw: u64) {
        use ash::vk::Handle as _;
        let Some(set) = self.storage_set() else { return };
        let info = [vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::from_raw(view_raw))
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(STORAGE_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&info)];
        // SAFETY: `set` belongs to this bound pipeline and the caller owns a
        // live whole-resource colour view of a storage-capable image.
        let _guard = self.update_lock.lock();
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
    }

    /// Resets Set 2 `slot` (`1..SAMPLED_COUNT`) back to the storage stand-in
    /// image in `GENERAL` layout so a retired `VkImageView` is never left
    /// dangling in Set 2.
    pub fn clear_storage(&self, slot: u32) {
        use ash::vk::Handle as _;
        if slot == 0 || slot >= SAMPLED_COUNT {
            return;
        }
        let stand_in_raw = self._stand_in.storage_view().as_raw();
        crate::capture::shadow::note_storage(slot, 0);
        if let Some(ref db) = self.desc_buffers {
            db.clear_storage(slot);
            return;
        }
        crate::desc_heap::sets::storage(slot, stand_in_raw);
        self.write_storage_descriptor(slot, stand_in_raw);
    }

    /// Learns the console sampler words `words` (`VICTORY_SAMPLER_STATE=1`): the
    /// host writes the Vulkan sampler into Set 1 binding 1 where a shader that
    /// hashes the same words will look. Returns the number of samplers made.
    pub fn learn_sampler(&self, words: [u32; 4], literal: bool) -> u32 {
        self.desc_buffers.as_ref().map_or(0, |db| db.learn_sampler(words, literal))
    }

    /// `(samplers made, bucket collisions)` of the S# registry.
    pub fn sampler_stats(&self) -> (usize, u32) {
        self.desc_buffers.as_ref().map_or((0, 0), |db| db.sampler_stats())
    }

    /// Raw-handle form of [`update_sampled`](Self::update_sampled) for callers
    /// that do not depend on `ash` directly.
    pub fn update_sampled_raw(&self, slot: u32, view_raw: u64, shader_read_only: bool) {
        use ash::vk::Handle as _;
        let layout = if shader_read_only {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::GENERAL
        };
        self.update_sampled(slot, vk::ImageView::from_raw(view_raw), layout);
    }

    /// The set the parameters block lives in, already written.
    pub fn parameters(&self) -> Option<vk::DescriptorSet> {
        if self.push_parameters {
            return None;
        }
        self.sets
            .as_ref()
            .and_then(|sets| sets.get(PARAMETERS_SET as usize))
    }
}
