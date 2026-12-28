//! Immutable per-device properties cached at device creation (split out of `queue.rs`).

use std::collections::HashMap;

use ash::vk;
use parking_lot::RwLock;

/// Immutable physical-device properties and format feature cache for fast image creation.
pub(super) struct DeviceCache {
    pub(super) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(super) buffer_image_granularity: u64,
    pub(super) has_maintenance4: bool,
    pub(super) host_import_limits: Option<(u64, u64)>,
    pub(super) get_host_ptr_props: Option<vk::PFN_vkGetMemoryHostPointerPropertiesEXT>,
    pub(super) format_features: RwLock<HashMap<vk::Format, vk::FormatFeatureFlags2>>,
}

impl DeviceCache {
    pub(super) fn query(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        logical: &ash::Device,
        extensions: &super::Extensions,
    ) -> Self {
        let ext_maintenance4 = extensions.maintenance4;
        let ext_external_memory_host = extensions.external_memory_host;
        // SAFETY: `physical` was enumerated from `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical) };
        // SAFETY: as above.
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let buffer_image_granularity = props.limits.buffer_image_granularity.max(1);
        let has_maintenance4 = if ext_maintenance4 {
            let mut four = vk::PhysicalDeviceMaintenance4Features::default();
            let mut query = vk::PhysicalDeviceFeatures2 {
                p_next: std::ptr::from_mut(&mut four).cast::<std::ffi::c_void>(),
                ..Default::default()
            };
            // SAFETY: `physical` belongs to `instance` and `four` outlives the call.
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            four.maintenance4 == vk::TRUE
        } else {
            false
        };
        let (host_import_limits, get_host_ptr_props) = if ext_external_memory_host {
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
            host.p_next = std::ptr::from_mut(&mut v11).cast();
            let mut query = vk::PhysicalDeviceProperties2 {
                p_next: std::ptr::from_mut(&mut host).cast(),
                ..Default::default()
            };
            // SAFETY: locals outlive the call; `ext_external_memory_host` is enabled.
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            let max_size = if v11.max_memory_allocation_size == 0 {
                1 << 30
            } else {
                v11.max_memory_allocation_size
            };
            let ext = ash::ext::external_memory_host::Device::load(instance, logical);
            (
                Some((host.min_imported_host_pointer_alignment.max(4096), max_size)),
                Some(ext.fp().get_memory_host_pointer_properties_ext),
            )
        } else {
            (None, None)
        };
        Self {
            memory_properties,
            buffer_image_granularity,
            has_maintenance4,
            host_import_limits,
            get_host_ptr_props,
            format_features: RwLock::new(HashMap::new()),
        }
    }
}

