//! Access to the selected Vulkan device and its handles.

use super::{Device, adapter, vk};

impl Device {
    /// `VK_KHR_acceleration_structure`'s device functions, when the
    /// extension was enabled (`accel.rs`); `None` on a card without it.
    pub fn accel(&self) -> Option<&ash::khr::acceleration_structure::Device> {
        self.accel
            .get_or_init(|| {
                self.extensions.ray_tracing.acceleration_structure.then(|| {
                    ash::khr::acceleration_structure::Device::load(&self.instance, &self.device)
                })
            })
            .as_ref()
    }

    /// The logical device, for everything that creates or submits.
    /// The logical device as a shared handle (same device, one pointer to hold).
    pub fn device_shared(&self) -> std::sync::Arc<ash::Device> {
        std::sync::Arc::clone(&self.device)
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// `VK_EXT_mesh_shader` device loader when the extension is active.
    pub fn mesh_shader_ext(&self) -> Option<ash::ext::mesh_shader::Device> {
        self.extensions
            .mesh_shader
            .then(|| ash::ext::mesh_shader::Device::load(&self.instance, &self.device))
    }

    /// The adapter this device runs on.
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// The instance the device and its adapter came from.
    ///
    /// Needed for everything asked of the adapter rather than the device:
    /// its memory types, its limits, and the query a heap makes.
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// The instance as a raw `VkInstance`, for a caller that only knows C
    /// handles and takes the number.
    pub fn instance_handle(&self) -> u64 {
        use ash::vk::Handle;
        self.instance.handle().as_raw()
    }

    /// A window surface on our own Wayland surface.
    ///
    /// `display` and `surface` are `wl_display`/`wl_surface` handles; the
    /// extension is loaded here so a caller that never makes a surface never
    /// touches it.
    pub fn wayland_surface(&self, display: u64, surface: u64) -> Result<u64, String> {
        use ash::vk::Handle;
        let loader =
            ash::khr::wayland_surface::Instance::load(crate::loader::entry()?, &self.instance);
        let info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(display as *mut vk::wl_display)
            .surface(surface as *mut vk::wl_surface);
        // SAFETY: both handles are a live `wl_display` and its `wl_surface`
        // (the window layer keeps them for the process's life), and the
        // instance had `VK_KHR_wayland_surface` enabled.
        unsafe { loader.create_wayland_surface(&info, None) }
            .map(|s| s.as_raw())
            .map_err(|e| format!("vkCreateWaylandSurfaceKHR: {e}"))
    }

    /// The one queue every submission goes through.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The family [`queue`](Self::queue) belongs to.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The adapter's default subgroup width (`VkPhysicalDeviceSubgroupProperties::subgroupSize`).
    pub fn subgroup_size(&self) -> u32 {
        self.subgroup_size
    }

    /// The adapter's name, as the driver reports it.
    ///
    /// The one line a bug report needs: which GPU the backend actually chose
    /// decides what a rendering fault even means.
    pub fn name(&self) -> String {
        // SAFETY: the adapter belongs to the instance this device came from.
        let props = unsafe { self.instance.get_physical_device_properties(self.physical) };
        adapter::device_name(&props)
    }

    /// Whether sparse buffers guarantee `residencyNonResidentStrict` (unbound reads 0, writes drop).
    pub fn sparse_strict(&self) -> bool {
        self.extensions.sparse_strict
    }

    /// Queried physical device sparse limits and residency capabilities.
    pub fn sparse_caps(&self) -> crate::device::SparseCaps {
        self.extensions.sparse
    }
}
