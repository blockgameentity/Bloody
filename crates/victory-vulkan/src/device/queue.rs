//! Queue families: which ones the device asks for, queue priorities, and
//! per-device cached properties.
//!
//! Graphics and compute together are required for the primary queue; when the
//! adapter offers a dedicated `TRANSFER`-only queue family (or a second queue
//! on the graphics family), texture staging uploads run on it asynchronously
//! and synchronize via the staging timeline semaphore.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::{Mutex, RwLock};

/// The flags the chosen family must have.
pub fn wanted() -> vk::QueueFlags {
    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE
}

/// The first family that can do graphics and compute, if the adapter has
/// one. Vulkan makes no promise about the order, so this is simply the
/// lowest index that qualifies, which keeps the choice stable per machine.
pub fn family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families
        .iter()
        .position(|f| f.queue_flags.contains(wanted()))
        .map(|index| index as u32)
}

/// How an async texture-staging queue should be allocated at `vkCreateDevice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferPlan {
    pub family: u32,
    pub queue_index: u32,
    pub dedicated_family: bool,
}

/// Chooses an async queue for staging texture uploads when available:
/// 1. First dedicated `TRANSFER && !GRAPHICS && !COMPUTE` family (`queue_index = 0`).
/// 2. Otherwise a second queue (`queue_index = 1`) on `graphics_family` if `queue_count >= 2`.
/// 3. `None` when the adapter exposes only one queue.
pub fn transfer_plan(
    families: &[vk::QueueFamilyProperties],
    graphics_family: u32,
) -> Option<TransferPlan> {
    if let Some((idx, _)) = families.iter().enumerate().find(|(i, f)| {
        *i as u32 != graphics_family
            && f.queue_count > 0
            && f.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    }) {
        return Some(TransferPlan {
            family: idx as u32,
            queue_index: 0,
            dedicated_family: true,
        });
    }
    let gfx_count = families
        .get(graphics_family as usize)
        .map_or(0, |f| f.queue_count);
    if gfx_count >= 2 {
        return Some(TransferPlan {
            family: graphics_family,
            queue_index: 1,
            dedicated_family: false,
        });
    }
    None
}

/// The priority of the primary graphics/compute queue.
pub const PRIORITY: f32 = 1.0;

/// The priority of the async texture-staging transfer queue.
pub const TRANSFER_PRIORITY: f32 = 0.5;

/// The create info for that one queue.
///
/// `priority` must outlive the `vkCreateDevice` call that reads it, because
/// the create info only borrows it.
pub fn create_info(queue_family: u32, priority: &[f32]) -> vk::DeviceQueueCreateInfo<'_> {
    vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(priority)
}

/// Optional dedicated/secondary transfer queue owned by [`super::create::Device`].
pub(super) struct TransferQueue {
    pub(super) family: u32,
    pub(super) queue: vk::Queue,
    pub(super) dedicated_family: bool,
    pub(super) access: Mutex<()>,
}

/// Lock-free timeline tracker bridging async staging uploads -> primary queue.
#[derive(Default)]
pub(super) struct TransferSync {
    pub(super) semaphore: AtomicU64,
    pub(super) submitted: AtomicU64,
    pub(super) waited: AtomicU64,
}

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
            let mut query = vk::PhysicalDeviceFeatures2::default();
            query.p_next = std::ptr::from_mut(&mut four).cast::<std::ffi::c_void>();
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
            let mut query = vk::PhysicalDeviceProperties2::default();
            query.p_next = std::ptr::from_mut(&mut host).cast();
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

impl super::create::Device {
    /// O12: Discovers dedicated async compute (`COMPUTE && !GRAPHICS`) and
    /// dedicated DMA transfer (`TRANSFER && !GRAPHICS && !COMPUTE`) queue
    /// families on this adapter, if present.
    pub fn async_queue_families(&self) -> (Option<u32>, Option<u32>) {
        // SAFETY: `physical` belongs to `instance`.
        let families = unsafe {
            self.instance()
                .get_physical_device_queue_family_properties(self.physical())
        };
        let mut compute = None;
        let mut transfer = None;
        for (i, props) in families.iter().enumerate() {
            if props.queue_count == 0 {
                continue;
            }
            let f = props.queue_flags;
            if compute.is_none()
                && f.contains(vk::QueueFlags::COMPUTE)
                && !f.contains(vk::QueueFlags::GRAPHICS)
            {
                compute = Some(i as u32);
            }
            if transfer.is_none()
                && f.contains(vk::QueueFlags::TRANSFER)
                && !f.contains(vk::QueueFlags::GRAPHICS)
                && !f.contains(vk::QueueFlags::COMPUTE)
            {
                transfer = Some(i as u32);
            }
        }
        (compute, transfer)
    }

    /// The primary queue's external-synchronisation lock. `VkQueue` is externally
    /// synchronized (`vkQueueSubmit`, `vkQueueWaitIdle`, `vkQueuePresentKHR`
    /// and `vkDeviceWaitIdle` all name it) and the device owns the queue, so
    /// the device owns the lock: every host call that touches the queue holds
    /// it for that call and no longer. It is not re-entrant, so nothing may
    /// hold it while calling a function that takes it.
    pub fn queue_access(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.queue_access.lock()
    }

    /// The queue used for async texture staging transfers, or the primary queue
    /// when the adapter only exposed one queue.
    pub fn transfer_queue(&self) -> vk::Queue {
        self.transfer.as_ref().map_or(self.queue(), |t| t.queue)
    }

    /// The queue family index of [`Self::transfer_queue`].
    pub fn transfer_family(&self) -> u32 {
        self.transfer
            .as_ref()
            .map_or(self.queue_family(), |t| t.family)
    }

    /// Whether [`Self::transfer_queue`] is a separate `VkQueue` from [`Self::queue`].
    pub fn has_async_transfer(&self) -> bool {
        self.transfer.is_some()
    }

    /// Whether [`Self::transfer_queue`] belongs to a distinct dedicated transfer family.
    pub fn has_dedicated_transfer_family(&self) -> bool {
        self.transfer
            .as_ref()
            .is_some_and(|t| t.dedicated_family)
    }

    /// External-synchronization lock for [`Self::transfer_queue`]. Shares
    /// [`Self::queue_access`] when no separate transfer queue exists.
    pub fn transfer_access(&self) -> parking_lot::MutexGuard<'_, ()> {
        match &self.transfer {
            Some(t) => t.access.lock(),
            None => self.queue_access.lock(),
        }
    }

    /// Registers the staging ring's timeline semaphore handle so primary-queue
    /// submissions wait on any un-synchronized async uploads.
    pub(crate) fn register_transfer_timeline(&self, semaphore: vk::Semaphore) {
        self.transfer_sync
            .semaphore
            .store(semaphore.as_raw(), Ordering::Release);
    }

    /// Notes that async staging upload `value` was submitted to [`Self::transfer_queue`].
    pub(crate) fn note_transfer_submitted(&self, value: u64) {
        self.transfer_sync
            .submitted
            .fetch_max(value, Ordering::Release);
    }

    /// Returns `(semaphore, value)` if an async transfer submission has not yet
    /// been awaited by the primary queue.
    pub(crate) fn pending_transfer_wait(&self) -> Option<(vk::Semaphore, u64)> {
        let submitted = self.transfer_sync.submitted.load(Ordering::Acquire);
        let waited = self.transfer_sync.waited.load(Ordering::Relaxed);
        if submitted <= waited {
            return None;
        }
        let raw = self.transfer_sync.semaphore.load(Ordering::Acquire);
        if raw == 0 {
            return None;
        }
        Some((vk::Semaphore::from_raw(raw), submitted))
    }

    /// Records that the primary queue submitted a wait up to `value`.
    pub(crate) fn mark_transfer_waited(&self, value: u64) {
        self.transfer_sync
            .waited
            .fetch_max(value, Ordering::Release);
    }

    /// Cached physical-device memory properties.
    pub fn memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.device_cache.memory_properties
    }

    /// Cached `VkPhysicalDeviceLimits::bufferImageGranularity.max(1)`.
    pub fn buffer_image_granularity(&self) -> u64 {
        self.device_cache.buffer_image_granularity
    }

    /// Whether `maintenance4` (`vkGetDeviceImageMemoryRequirements`) is enabled.
    pub fn has_maintenance4(&self) -> bool {
        self.device_cache.has_maintenance4
    }

    /// Cached `(min_imported_host_pointer_alignment, max_memory_allocation_size)`.
    pub fn host_import_limits_raw(&self) -> Option<(u64, u64)> {
        self.device_cache.host_import_limits
    }

    /// Cached `vkGetMemoryHostPointerPropertiesEXT` function pointer.
    pub fn host_pointer_props_fp(&self) -> Option<vk::PFN_vkGetMemoryHostPointerPropertiesEXT> {
        self.device_cache.get_host_ptr_props
    }

    /// Cached optimal-tiling format features (`VkFormatProperties3`).
    pub fn optimal_format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags2 {
        if let Some(&cached) = self.device_cache.format_features.read().get(&format) {
            return cached;
        }
        let mut props3 = vk::FormatProperties3::default();
        let mut props2 = vk::FormatProperties2::default();
        props2.p_next = std::ptr::from_mut(&mut props3).cast::<std::ffi::c_void>();
        // SAFETY: `self.physical` belongs to `self.instance` and both output
        // structs live for the duration of the call.
        unsafe {
            self.instance()
                .get_physical_device_format_properties2(self.physical(), format, &mut props2);
        }
        let features = props3.optimal_tiling_features;
        self.device_cache
            .format_features
            .write()
            .insert(format, features);
        features
    }
}
