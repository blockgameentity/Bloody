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

/// How an async compute queue should be allocated at `vkCreateDevice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputePlan {
    pub family: u32,
    pub queue_index: u32,
    pub dedicated_family: bool,
}

/// Chooses an async compute queue when available:
/// 1. First dedicated `COMPUTE && !GRAPHICS` family (`queue_index = 0`).
/// 2. Otherwise a second queue (`queue_index = 1`) on `graphics_family` if `queue_count >= 2`.
/// 3. `None` when the adapter exposes only one queue.
pub fn compute_plan(
    families: &[vk::QueueFamilyProperties],
    graphics_family: u32,
) -> Option<ComputePlan> {
    if let Some((idx, _)) = families.iter().enumerate().find(|(i, f)| {
        *i as u32 != graphics_family
            && f.queue_count > 0
            && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    }) {
        return Some(ComputePlan {
            family: idx as u32,
            queue_index: 0,
            dedicated_family: true,
        });
    }
    let gfx_count = families
        .get(graphics_family as usize)
        .map_or(0, |f| f.queue_count);
    if gfx_count >= 2 {
        return Some(ComputePlan {
            family: graphics_family,
            queue_index: 1,
            dedicated_family: false,
        });
    }
    None
}

/// Resolves [`compute_plan`] without colliding with `transfer` on `graphics_family`.
pub fn resolve_compute_plan(
    families: &[vk::QueueFamilyProperties],
    graphics_family: u32,
    transfer: Option<TransferPlan>,
) -> Option<ComputePlan> {
    let plan = compute_plan(families, graphics_family)?;
    if plan.dedicated_family {
        return Some(plan);
    }
    let transfer_on_gfx =
        transfer.is_some_and(|t| !t.dedicated_family && t.family == graphics_family);
    if !transfer_on_gfx {
        return Some(plan);
    }
    let gfx_count = families
        .get(graphics_family as usize)
        .map_or(0, |f| f.queue_count);
    (gfx_count >= 3).then_some(ComputePlan {
        family: graphics_family,
        queue_index: 2,
        dedicated_family: false,
    })
}

/// The priority of the primary graphics/compute queue.
pub const PRIORITY: f32 = 1.0;

/// The priority of the async compute queue.
pub const COMPUTE_PRIORITY: f32 = 0.75;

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

/// Owned priority storage backing `VkDeviceQueueCreateInfo` for graphics plus
/// optional async transfer and async compute queues (up to 3 unique families).
pub(super) struct QueueCreatePlan {
    graphics_family: u32,
    gfx_prios: [f32; 3],
    pub(super) gfx_len: usize,
    dedicated_transfer: Option<u32>,
    dedicated_compute: Option<u32>,
    transfer_prio: [f32; 2],
    transfer_len: usize,
    compute_prio: [f32; 1],
}

impl QueueCreatePlan {
    pub(super) fn new(
        graphics_family: u32,
        transfer: Option<TransferPlan>,
        compute: Option<ComputePlan>,
    ) -> Self {
        let mut gfx_prios = [PRIORITY, 0.0, 0.0];
        let mut gfx_len = 1usize;
        let mut dedicated_transfer = None;
        let mut dedicated_compute = None;
        if let Some(t) = transfer {
            if t.dedicated_family {
                dedicated_transfer = Some(t.family);
            } else {
                gfx_prios[t.queue_index as usize] = TRANSFER_PRIORITY;
                gfx_len = gfx_len.max(t.queue_index as usize + 1);
            }
        }
        if let Some(c) = compute {
            if c.dedicated_family {
                dedicated_compute = Some(c.family);
            } else {
                gfx_prios[c.queue_index as usize] = COMPUTE_PRIORITY;
                gfx_len = gfx_len.max(c.queue_index as usize + 1);
            }
        }
        Self {
            graphics_family,
            gfx_prios,
            gfx_len,
            dedicated_transfer,
            dedicated_compute,
            transfer_prio: [TRANSFER_PRIORITY; 2],
            transfer_len: 1,
            compute_prio: [COMPUTE_PRIORITY],
        }
    }

    /// Asks for a second queue of the dedicated transfer family (`tile_queue::wanted`).
    pub(super) fn with_tile_queue(mut self, on: bool) -> Self {
        if on && self.dedicated_transfer.is_some() {
            self.transfer_len = 2;
        }
        self
    }

    pub(super) fn infos(&self) -> Vec<vk::DeviceQueueCreateInfo<'_>> {
        let mut out = Vec::with_capacity(3);
        out.push(create_info(
            self.graphics_family,
            &self.gfx_prios[..self.gfx_len],
        ));
        if let Some(family) = self.dedicated_transfer {
            out.push(create_info(family, &self.transfer_prio[..self.transfer_len]));
        }
        if let Some(family) = self.dedicated_compute {
            out.push(create_info(family, &self.compute_prio));
        }
        out
    }
}

/// Fetches the optional async transfer and async compute queues from `device`
/// matching the plans passed to `vkCreateDevice`.
pub(super) fn fetch_async_queues(
    device: &ash::Device,
    families: &[vk::QueueFamilyProperties],
    transfer_plan: Option<TransferPlan>,
    compute_plan: Option<ComputePlan>,
    tile_queue: bool,
) -> (Option<TransferQueue>, Option<ComputeQueue>) {
    let transfer = transfer_plan.map(|p| {
        // SAFETY: queue matches the `VkDeviceQueueCreateInfo` passed to `vkCreateDevice`.
        let q = unsafe { device.get_device_queue(p.family, p.queue_index) };
        tracing::info!(
            transfer_family = p.family,
            queue_index = p.queue_index,
            dedicated_family = p.dedicated_family,
            "async transfer queue enabled (VICTORY_ASYNC_TRANSFER=0 to disable)"
        );
        TransferQueue {
            family: p.family,
            queue: q,
            dedicated_family: p.dedicated_family,
            access: Mutex::new(()),
            tile: (tile_queue && p.dedicated_family).then(|| {
                // SAFETY: index 1 of the family was asked for by `QueueCreatePlan::with_tile_queue`.
                let queue = unsafe { device.get_device_queue(p.family, 1) };
                tracing::info!(family = p.family, "tile copy queue enabled (VICTORY_TILE_COPY_QUEUE=0 to disable)");
                super::tile_queue::TileLane { queue, access: Mutex::new(()) }
            }),
        }
    });
    let compute = compute_plan.map(|p| {
        // SAFETY: queue matches the `VkDeviceQueueCreateInfo` passed to `vkCreateDevice`.
        let q = unsafe { device.get_device_queue(p.family, p.queue_index) };
        let timestamps_supported = families
            .get(p.family as usize)
            .is_some_and(|f| f.timestamp_valid_bits > 0);
        tracing::info!(
            compute_family = p.family,
            queue_index = p.queue_index,
            dedicated_family = p.dedicated_family,
            timestamps_supported,
            "async compute queue enabled (VICTORY_ASYNC_COMPUTE=0 to disable)"
        );
        ComputeQueue {
            family: p.family,
            queue: q,
            dedicated_family: p.dedicated_family,
            timestamps_supported,
            access: Mutex::new(()),
        }
    });
    (transfer, compute)
}

/// Optional dedicated/secondary transfer queue owned by [`super::create::Device`].
pub(super) struct TransferQueue {
    pub(super) family: u32,
    pub(super) queue: vk::Queue,
    pub(super) dedicated_family: bool,
    pub(super) access: Mutex<()>,
    pub(super) tile: Option<super::tile_queue::TileLane>,
}

/// Optional dedicated/secondary async compute queue owned by [`super::create::Device`].
pub(super) struct ComputeQueue {
    pub(super) family: u32,
    pub(super) queue: vk::Queue,
    pub(super) dedicated_family: bool,
    pub(super) timestamps_supported: bool,
    pub(super) access: Mutex<()>,
}

/// Lock-free timeline tracker bridging async staging uploads -> graphics/compute queues.
#[derive(Default)]
pub(super) struct TransferSync {
    pub(super) semaphore: AtomicU64,
    pub(super) submitted: AtomicU64,
    pub(super) waited: AtomicU64,
    pub(super) compute_waited: AtomicU64,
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
        static WAIT: crate::waitstat::Stat = crate::waitstat::Stat::lock_named("queue_access");
        WAIT.lock(&self.queue_access)
    }

    /// The primary graphics/compute queue family index (alias for [`Self::queue_family`]).
    pub fn graphics_family(&self) -> u32 {
        self.queue_family()
    }

    /// The queue used for async compute dispatches, or the primary queue when
    /// no separate compute queue was created.
    pub fn compute_queue(&self) -> vk::Queue {
        self.compute.as_ref().map_or(self.queue(), |c| c.queue)
    }

    /// The queue family index of [`Self::compute_queue`].
    pub fn compute_family(&self) -> u32 {
        self.compute
            .as_ref()
            .map_or(self.queue_family(), |c| c.family)
    }

    /// Whether [`Self::compute_queue`] is a separate `VkQueue` from [`Self::queue`].
    pub fn has_async_compute(&self) -> bool {
        self.compute.is_some()
    }

    /// Whether [`Self::compute_queue`] belongs to a distinct dedicated compute family.
    pub fn has_dedicated_compute_family(&self) -> bool {
        self.compute.as_ref().is_some_and(|c| c.dedicated_family)
    }

    /// Whether [`Self::compute_family`] supports timestamp queries (`timestampValidBits > 0`).
    pub fn compute_timestamps_supported(&self) -> bool {
        self.compute
            .as_ref()
            .is_some_and(|c| c.timestamps_supported)
    }

    /// Queue family indices `[graphics, compute]` when async compute runs on a
    /// distinct family, or `None` when graphics and compute share one family.
    pub fn compute_sharing_families(&self) -> Option<[u32; 2]> {
        self.has_dedicated_compute_family()
            .then_some([self.graphics_family(), self.compute_family()])
    }

    /// External-synchronization lock for [`Self::compute_queue`]. Shares
    /// [`Self::queue_access`] when no separate compute queue exists.
    pub fn compute_access(&self) -> parking_lot::MutexGuard<'_, ()> {
        match &self.compute {
            Some(c) => c.access.lock(),
            None => self.queue_access.lock(),
        }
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

    /// Returns `(semaphore, value)` if an async transfer submission has not yet
    /// been awaited by [`Self::compute_queue`].
    pub(crate) fn pending_transfer_wait_compute(&self) -> Option<(vk::Semaphore, u64)> {
        let submitted = self.transfer_sync.submitted.load(Ordering::Acquire);
        let waited = self.transfer_sync.compute_waited.load(Ordering::Relaxed);
        if submitted <= waited {
            return None;
        }
        let raw = self.transfer_sync.semaphore.load(Ordering::Acquire);
        if raw == 0 {
            return None;
        }
        Some((vk::Semaphore::from_raw(raw), submitted))
    }

    /// Records that [`Self::compute_queue`] submitted a wait up to `value`.
    pub(crate) fn mark_transfer_waited_compute(&self, value: u64) {
        self.transfer_sync
            .compute_waited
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
