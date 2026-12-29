//! The command pool.

use super::*;

/// A command pool on a device's one queue family.
pub struct Pool<'a> {
    pub(super) device: &'a Device,
    pub(super) pool: vk::CommandPool,
}

impl<'a> Pool<'a> {
    /// A pool on `device`'s one queue family, whose buffers can be reset.
    pub fn new(device: &'a Device) -> Result<Pool<'a>, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: the family index came from this device's adapter, and the
        // pool is created before anything can allocate from it.
        let pool = unsafe { device.device().create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        Ok(Pool { device, pool })
    }

    /// The raw handle, for a caller that must hand one to another layer.
    pub fn raw(&self) -> vk::CommandPool {
        self.pool
    }

    /// The device the pool belongs to.
    pub fn device(&self) -> &'a Device {
        self.device
    }

    /// Returns unused driver-held memory from this pool to the system
    /// (`vkTrimCommandPool`, Vulkan 1.1 core).
    pub fn trim(&self) {
        // SAFETY: `self.pool` belongs to `self.device` and external sync is
        // guaranteed by `&self` ownership matching `Pool`'s single-thread use.
        unsafe {
            self.device
                .device()
                .trim_command_pool(self.pool, vk::CommandPoolTrimFlags::empty());
        }
    }

    /// Calls [`Self::trim`] only when `VICTORY_RECLAIM_ZERO` is enabled.
    pub fn trim_if_reclaim_zero(&self) {
        if should_trim(victory_core::pagecache::reclaim_zero()) {
            self.trim();
        }
    }

    /// Releases every command buffer's memory back to the pool and trims the
    /// pool back to the driver/OS.
    ///
    /// Caller must ensure no command buffer allocated from this pool is pending
    /// execution on the GPU.
    pub fn reset_and_trim(&self) -> Result<(), String> {
        // SAFETY: caller guarantees no buffer from this pool is in flight.
        unsafe {
            self.device
                .device()
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::RELEASE_RESOURCES)
        }
        .map_err(|e| format!("vkResetCommandPool: {e}"))?;
        self.trim();
        Ok(())
    }

    /// One primary buffer, ready to be recorded.
    pub fn buffer(&self) -> Result<CommandBuffer<'a>, String> {
        // `buffers(1)` allocates exactly one or fails; the first is the one.
        self.buffers(1)?
            .into_iter()
            .next()
            .ok_or_else(|| "vkAllocateCommandBuffers returned nothing".to_owned())
    }

    /// `count` primary buffers, in the order Vulkan allocated them.
    ///
    /// A count of zero asks for nothing and answers an empty list, so a
    /// swapchain with no images is not a failure at this level.
    pub fn buffers(&self, count: u32) -> Result<Vec<CommandBuffer<'a>>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool is alive, ours, and this thread is the only one
        // allocating from it.
        let buffers = unsafe { self.device.device().allocate_command_buffers(&info) }
            .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?;
        Ok(buffers
            .into_iter()
            .map(|buffer| CommandBuffer {
                compute_only: false,
                device: self.device,
                buffer,
                recording: false,
                pass_open: std::cell::Cell::new(false),
                graphics_pipeline: std::cell::Cell::new(false),
                mesh_pipeline: std::cell::Cell::new(false),
                compute_pipeline: std::cell::Cell::new(false),
                heap_compute: std::cell::Cell::new(false),
                quad_mask: std::cell::Cell::new(None),
                fold: std::cell::Cell::new(None),
                index_buffer: std::cell::Cell::new(false),
                state: std::cell::RefCell::new(super::super::state_cache::StateCache::new()),
            })
            .collect())
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        // SAFETY: no buffer from this pool can outlive it — every
        // `CommandBuffer` borrows it through `'a` — so nothing is pending.
        unsafe { self.device.device().destroy_command_pool(self.pool, None) };
    }
}

/// Pure gating policy for optional command-pool trimming.
#[inline]
pub fn should_trim(reclaim_zero: bool) -> bool {
    reclaim_zero
}

#[cfg(test)]
mod tests {
    use super::should_trim;

    #[test]
    fn command_pool_trim_follows_reclaim_zero_flag() {
        assert!(!should_trim(false));
        assert!(should_trim(true));
    }
}
