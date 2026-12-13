//! Creating the device: an instance, the first usable adapter, and one
//! queue.
//!
//! The instance is owned here because a `VkDevice` cannot outlive it, and
//! dropping this type closes both in the reverse of the order they were
//! opened.

use std::ffi::CStr;

use ash::vk;

use super::Chosen;
use super::adapter;
use super::caps::{self, CapsMask};
use super::dynamic_state;
use super::extras;
use super::features::{Extensions, available_extensions, available_features};
#[path = "ngx.rs"]
mod ngx;
use super::queue;
use super::ray_tracing;

/// `VK_EXT_robustness2`'s name, as a literal: this fork's `ash` generates a
/// module only for the extensions in its table, and the older ones are not.
const ROBUSTNESS_2_NAME: &std::ffi::CStr = c"VK_EXT_robustness2";

use crate::loader::entry;

/// A logical device, its one queue, and the instance they came from.
pub struct Device {
    /// Which optional device extensions were enabled.
    pub extensions: Extensions,
    instance: ash::Instance,
    /// Shared: `ash::Device` is ~2 KiB of function pointers; a clone per image, view and sampler cost b18
    /// ~15 KiB inline per `Target` (4 views + twins).
    device: std::sync::Arc<ash::Device>,
    physical: vk::PhysicalDevice,
    queue_family: u32,
    queue: vk::Queue,
    subgroup_size: u32,
    pub(super) queue_access: parking_lot::Mutex<()>,
    pub(crate) uploads: std::sync::OnceLock<Result<crate::staging::Uploads, String>>,
    pub(super) transfer: Option<queue::TransferQueue>,
    pub(super) compute: Option<queue::ComputeQueue>,
    pub(super) transfer_sync: queue::TransferSync,
    pub(super) device_cache: queue::DeviceCache,
    ngx: ngx::Offered,
    /// `VK_KHR_acceleration_structure`'s functions, loaded at the first ask
    /// (`accel.rs`); `None` without the extension.
    accel: std::sync::OnceLock<Option<ash::khr::acceleration_structure::Device>>,
}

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
        super::adapter::device_name(&props)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // The staging ring's command pool, buffers and timeline go before the
        // device they were made on.
        drop(self.uploads.take());
        // SAFETY: `device` was created by `vkCreateDevice` on `instance` and
        // nothing has destroyed it since; it is the only device this struct
        // made, so no second destroy can race or repeat.
        unsafe { self.device.destroy_device(None) };
        // SAFETY: every device created from the instance is gone just above,
        // which is what `vkDestroyInstance` requires, and no handle from it
        // is used afterwards.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Creates an instance, picks the first adapter with a graphics and compute
/// queue family, and creates the device with that one queue at priority 1.0.
///
/// `request` names the application in the instance, and `required` lists the
/// instance extensions to enable (the surface ones the window layer needs).
///
/// `Ok(None)` means there is no loader or no suitable adapter: the machine
/// cannot run the backend, which is an answer rather than an error. `Err`
/// means Vulkan was there and refused something.
pub fn create(request: &CStr, required: &[&CStr]) -> Result<Option<Device>, String> {
    let Ok(entry) = entry() else {
        // No loader installed: nothing to create, and nothing wrong.
        return Ok(None);
    };

    // 1.2 is the floor, not 1.1: `vkGetBufferDeviceAddress` and its KHR
    // spelling are the *same* entry point, and `ash` resolves the 1.2 tables
    // only when the instance asked for 1.2 or later. Asking for 1.1 while
    // enabling the KHR extension gave an `ash` panic on a real driver.
    let app = vk::ApplicationInfo::default()
        .application_name(request)
        .application_version(1)
        .engine_name(c"victory")
        .engine_version(1)
        // `min(loader, ash's headers)`, negotiated in one place: 1.4 on a
        // machine whose loader has it, never more than the pinned `ash`
        // (master, generated from the 1.4.352 headers) can name.
        .api_version(crate::instance::requested_version());
    // `VUID-vkCreateDevice-ppEnabledExtensionNames-01387`: `VK_KHR_swapchain`
    // is a device extension whose dependency, `VK_KHR_surface`, is an
    // *instance* one. The window layer may not have asked for a surface (a
    // headless soak has none), so it is added here when the loader offers it.
    let mut wanted = required.to_vec();
    if let Some(surface) = adapter::surface_offered(&entry)
        && !wanted.iter().any(|name| *name == surface)
    {
        wanted.push(surface);
    }
    for name in extras::instance_extensions() {
        if !wanted.contains(&name) {
            wanted.push(name); // the swapchain maintenance pair (`device/extras.rs`)
        }
    }
    // Vulkan wants the extension names as a slice of raw pointers.
    let extensions: Vec<*const std::os::raw::c_char> =
        wanted.iter().map(|name| name.as_ptr()).collect();
    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&extensions);
    // SAFETY: `create_info` describes a valid instance, the strings it
    // borrows outlive the call, and the loader is open for the process's
    // life.
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(instance) => instance,
        // No driver behind the loader (Windows answers `INCOMPATIBLE_DRIVER`; Linux
        // makes an instance with zero devices): "cannot run", not a failure.
        Err(e) if crate::instance::is_no_driver(e) => {
            tracing::info!("the Vulkan loader found no driver: {e}");
            return Ok(None);
        }
        Err(e) => return Err(format!("vkCreateInstance failed: {e}")),
    };
    tracing::debug!(
        required = required.len(),
        "instance created; looking for an adapter"
    );
    let chosen = match adapter::pick(&instance) {
        Ok(Some(chosen)) => chosen,
        // No adapter can take the backend: close what we opened and say so.
        Ok(None) => {
            tracing::warn!("no adapter has a graphics and compute queue family");
            adapter::close(&instance);
            return Ok(None);
        }
        Err(e) => {
            adapter::close(&instance);
            return Err(e);
        }
    };

    // Whether a validation layer is in force, said out loud.
    //
    // The layer changes the run more than it is credited for: a run under
    // `VK_LAYER_KHRONOS_validation` stalls at frame 170 where the same build
    // without it presents every frame the clock allows. So "no stall" means
    // nothing unless the report says which of the two it was, and the only
    // place that can say it is here, where the instance exists.
    let validation = adapter::layer_in_force();
    if validation {
        tracing::warn!(
            "a validation layer is enabled: this run is slower and stops where a plain one does not"
        );
    } else {
        tracing::info!("no validation layer: this run cannot see a VUID, and cannot reproduce one");
    }

    let (logical, queue, transfer, compute, extensions, ngx) = match open(&instance, &chosen) {
        Ok(opened) => opened,
        Err(e) => {
            adapter::close(&instance);
            return Err(e);
        }
    };

    let subgroup_size = crate::subgroup::query_size(&instance, chosen.physical);
    let device_cache = queue::DeviceCache::query(&instance, chosen.physical, &logical, &extensions);

    Ok(Some(Device {
        extensions,
        instance,
        device: std::sync::Arc::new(logical),
        physical: chosen.physical,
        queue_family: chosen.family,
        queue,
        subgroup_size,
        queue_access: parking_lot::Mutex::new(()),
        uploads: std::sync::OnceLock::new(),
        transfer,
        compute,
        transfer_sync: queue::TransferSync::default(),
        device_cache,
        ngx,
        accel: std::sync::OnceLock::new(),
    }))
}

/// The logical device with its primary queue and optional async queues.
type OpenedDevice = (
    ash::Device,
    vk::Queue,
    Option<queue::TransferQueue>,
    Option<queue::ComputeQueue>,
    Extensions,
    ngx::Offered,
);

fn open(instance: &ash::Instance, chosen: &Chosen) -> Result<OpenedDevice, String> {
    // SAFETY: `chosen.physical` was enumerated from `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(chosen.physical) };
    let transfer_plan = if std::env::var_os("VICTORY_ASYNC_TRANSFER").is_some_and(|v| v == "0") {
        None
    } else {
        queue::transfer_plan(&families, chosen.family)
    };
    let compute_plan = if std::env::var_os("VICTORY_ASYNC_COMPUTE").is_some_and(|v| v == "1") {
        queue::resolve_compute_plan(&families, chosen.family, transfer_plan)
    } else {
        None
    };
    let queue_plan = queue::QueueCreatePlan::new(chosen.family, transfer_plan, compute_plan);
    let mut queue_info = queue_plan.infos();
    // `VICTORY_SPARSE_WINDOW`: one more queue of the graphics family for sparse
    // binds, when the adapter can (`sparse_window::offered`).
    let (sparse_index, family) = (queue_plan.gfx_len, &families[chosen.family as usize]);
    let sparse = crate::sparse_window::offered(instance, chosen.physical, family, sparse_index);
    let sparse_priorities = [queue::PRIORITY; 4];
    if sparse {
        queue_info[0] = queue::create_info(chosen.family, &sparse_priorities[..sparse_index + 1]);
    }

    // The backend asks for two extensions, and *asks for them here*: a
    // function ash only resolves when the extension is enabled is a hard
    // panic if it is called anyway, which is exactly the bug a real driver
    // found (`vkGetBufferDeviceAddress` on a device that had enabled
    // nothing). Both are optional, so each is enabled only when the adapter
    // reports it, and `Device::extensions` records which came back.
    let available = available_extensions(instance, chosen.physical);
    let wanted = [
        vk::KHR_SWAPCHAIN_NAME,
        vk::KHR_BUFFER_DEVICE_ADDRESS_NAME,
        vk::EXT_BUFFER_DEVICE_ADDRESS_NAME,
        vk::EXT_DESCRIPTOR_BUFFER_NAME,
        // P1's fast path: `VK_EXT_descriptor_heap`. Wanted only when the
        // adapter lists it; `Device::extensions.descriptor_heap` records
        // whether it came back, and `VICTORY_CAPS_MASK` can hide it.
        vk::EXT_DESCRIPTOR_HEAP_NAME,
        // P1's shader side: `SPV_KHR_untyped_pointers` is what a heap-index
        // access is written with.
        vk::KHR_SHADER_UNTYPED_POINTERS_NAME,
        // P12: mesh shaders (`VK_EXT_mesh_shader`).
        vk::EXT_MESH_SHADER_NAME,
        vk::KHR_PIPELINE_BINARY_NAME,
        vk::EXT_MULTI_DRAW_NAME,
        vk::EXT_CONDITIONAL_RENDERING_NAME,
        ROBUSTNESS_2_NAME,
        // The kernel's shared GPU memory: what a console heap becomes when
        // the host's compositor, a decoder or another process wants it. On
        // Linux only, because `VK_EXT_external_memory_dma_buf` is.
        // The title's own memory as device memory: a console title allocates
        // its geometry through `VirtualAlloc`, and these pages are inside the
        // host's address space with no `VkDeviceMemory` behind them.
        vk::EXT_EXTERNAL_MEMORY_HOST_NAME,
        #[cfg(target_os = "linux")]
        vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
        #[cfg(target_os = "linux")]
        vk::KHR_EXTERNAL_MEMORY_FD_NAME,
        // Windows: application-controlled exclusive full screen (swapchain/fullscreen.rs).
        // Enabling the extension changes nothing until a swapchain chains its info.
        #[cfg(windows)]
        vk::EXT_FULL_SCREEN_EXCLUSIVE_NAME,
    ];
    // Kept as `&'static CStr` so the pointers below live as long as the
    // create info that borrows them. The two buffer-device-address extensions
    // may not both be enabled
    // (`VUID-VkDeviceCreateInfo-ppEnabledExtensionNames-03328`); the KHR one
    // is kept, because the emitter declares `SPV_KHR_physical_storage_buffer`.
    let mut enabled: Vec<&'static CStr> = wanted
        .into_iter()
        .filter(|name| available.iter().any(|a| name.to_string_lossy() == *a))
        .filter(|name| *name != vk::EXT_BUFFER_DEVICE_ADDRESS_NAME)
        .collect();
    // Dynamic state, pipeline libraries, shader objects: each group only when
    // the adapter reports its extension and its feature bit.
    let dynamic_offered = dynamic_state::query(instance, chosen.physical, &available);
    enabled.extend(dynamic_offered.extensions());
    let extras_offered = extras::plan(
        instance,
        chosen.physical,
        &available,
        enabled.contains(&ROBUSTNESS_2_NAME),
    );
    enabled.extend(extras_offered.extensions());
    // SAFETY: `chosen.physical` was enumerated from `instance`.
    let vendor_id = unsafe { instance.get_physical_device_properties(chosen.physical) }.vendor_id;
    // The interlock: the console's primitive-ordered pixel programs (`device/interlock.rs`).
    let interlock_offered = super::interlock::query(instance, chosen.physical, &available);
    enabled.extend(super::interlock::extension(&interlock_offered));
    let ngx_offered = ngx::query(instance, chosen.physical, vendor_id, &available);
    enabled.extend(ngx_offered.extensions());
    let offered = available_features(instance, chosen.physical);
    // Ray tracing (`device/ray_tracing.rs`): each group only when the
    // adapter listed its extension *and* its feature bit came back.
    enabled.extend(offered.ray_tracing.extensions());
    let enabled_ptrs: Vec<*const std::os::raw::c_char> =
        enabled.iter().map(|name| name.as_ptr()).collect();
    // `vkCmdPipelineBarrier2` without the feature is a null dispatch -- a
    // SIGSEGV, not a validation message -- and `CommandBuffer::barrier` uses
    // it, so it is on whenever the adapter offers it.
    let has_sync2 = offered.synchronization2;
    let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default();
    if has_sync2 {
        sync2 = sync2.synchronization2(true);
    }
    // Dynamic rendering is not optional: `vkCmdBeginRendering` is what the
    // recording layer calls and what `crate::pipeline` creates against.
    // Asking for the feature here is what makes those calls defined.
    let mut dynamic = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    if offered.dynamic_rendering {
        dynamic = dynamic.dynamic_rendering(true);
    }
    // `vkGetDeviceImageMemoryRequirements` is a `maintenance4` entry point and
    // calling it unenabled is a null dispatch; the image allocator uses it to
    // size an image before creating it (`PLAN.md` §10).
    let mut sizing = vk::PhysicalDeviceMaintenance4Features::default();
    if offered.maintenance4 {
        sizing = sizing.maintenance4(true);
    }
    // The console's robustness rules from the driver rather than the emitted
    // shader: a null descriptor reads zero and an out-of-range buffer access
    // is clamped. Both together, or the backend may claim neither.
    let want_robust = offered.robustness2 && enabled.contains(&ROBUSTNESS_2_NAME);
    let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    if want_robust {
        // `robustBufferAccess2` implies `robustBufferAccess`
        // (`VUID-VkPhysicalDeviceRobustness2FeaturesKHR-robustBufferAccess2-04000`),
        // and the core bit is in `pEnabledFeatures` rather than this chain.
        robust = robust
            .null_descriptor(true)
            .robust_buffer_access2(true)
            .robust_image_access2(extras_offered.robust_image_access2);
    }
    // The console's heaps are indexed directly, so the rules that make a
    // runtime-sized array of heap descriptors legal are required, not
    // optional.
    let mut indexing = vk::PhysicalDeviceVulkan12Features::default();
    // `timelineSemaphore` is not a nicety here: `crate::sync::Timeline` is
    // what every `ID3D12Fence` becomes, and creating a timeline semaphore on
    // a device that did not enable the feature is `VUID-...-03252` -- the
    // driver may fault, and this machine's does (the device is lost on the
    // first submission that names it). Validation reported it, so it is
    // enabled whenever the adapter offers it.
    if offered.timeline_semaphore {
        indexing = indexing.timeline_semaphore(true);
    }
    if offered.shader_float16 {
        indexing = indexing.shader_float16(true);
    }
    // `VUID-VkDeviceCreateInfo-pNext-02830`: once Vulkan12Features is in the chain
    // the promoted buffer-device-address struct must not be -- the same bit lives here.
    let want_bda = enabled.contains(&vk::KHR_BUFFER_DEVICE_ADDRESS_NAME);
    if want_bda {
        indexing = indexing.buffer_device_address(true);
    }
    // The EXT feature and extension are not asked for (`VUID-VkDeviceCreateInfo-pNext-04748`
    // and `-ppEnabledExtensionNames-03328` forbid pairing them with KHR); promoted SPIR-V
    // does not need them.
    let mut ext_bda = vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT::default();
    let want_ext_bda = false;
    if want_ext_bda {
        ext_bda = ext_bda.buffer_device_address(true);
    }
    if offered.descriptor_indexing {
        indexing = indexing
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_uniform_buffer_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_variable_descriptor_count(true)
            .descriptor_binding_sampled_image_update_after_bind(true);
    }
    let mut core = offered.core_features(want_robust);
    if sparse {
        core = core.sparse_binding(true).sparse_residency_buffer(true);
    }
    let mut vk14 = offered.vulkan_1_4_features();
    // P1: the heap extension's feature bit, in a chain node of its own. Asked
    // for exactly when the extension's name was enabled; `extensions.descriptor_heap`
    // then says whether the device has it, and `VICTORY_CAPS_MASK` can hide it
    // from every phase without the device changing.
    let mut desc_buf_features = offered.descriptor_buffer_features();
    let mut heap_features = offered.descriptor_heap_features();
    let mut binary_features = offered.pipeline_binary_features();
    let mut mesh_features = offered.mesh_shader_features();
    let mut create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_info)
        .enabled_extension_names(&enabled_ptrs)
        .enabled_features(&core);
    // The `p_next` chain, built from the tail forward: each node's `p_next`
    // is written once, so it is acyclic, and every struct is a local of this
    // function that outlives the `vkCreateDevice` call below.
    let mut chain: *mut std::ffi::c_void = std::ptr::null_mut();
    if offered.vulkan_1_4 {
        vk14.p_next = chain;
        chain = std::ptr::from_mut(&mut vk14).cast::<std::ffi::c_void>();
    }
    if offered.descriptor_indexing {
        indexing.p_next = chain;
        chain = std::ptr::from_mut(&mut indexing).cast::<std::ffi::c_void>();
    }
    if want_ext_bda {
        ext_bda.p_next = chain;
        chain = std::ptr::from_mut(&mut ext_bda).cast::<std::ffi::c_void>();
    }
    if want_robust {
        robust.p_next = chain;
        chain = std::ptr::from_mut(&mut robust).cast::<std::ffi::c_void>();
    }
    if offered.dynamic_rendering {
        dynamic.p_next = chain;
        chain = std::ptr::from_mut(&mut dynamic).cast::<std::ffi::c_void>();
    }
    if has_sync2 {
        sync2.p_next = chain;
        chain = std::ptr::from_mut(&mut sync2).cast::<std::ffi::c_void>();
    }
    if offered.maintenance4 {
        sizing.p_next = chain;
        chain = std::ptr::from_mut(&mut sizing).cast::<std::ffi::c_void>();
    }
    let mut dynamic_chain = dynamic_state::Chain::default();
    chain = dynamic_chain.link(&dynamic_offered, chain);
    let mut extras_chain = extras::Chain::default();
    chain = extras_chain.link(&extras_offered, chain);
    let mut interlock_chain = super::interlock::Chain::default();
    chain = interlock_chain.link(&interlock_offered, chain);
    let mut ngx_chain = ngx::Chain::default();
    chain = ngx_chain.link(&ngx_offered, chain);
    let mut ray_chain = ray_tracing::Chain::default();
    chain = ray_chain.link(&offered.ray_tracing, chain);
    if enabled.contains(&vk::KHR_PIPELINE_BINARY_NAME) && offered.pipeline_binary {
        binary_features.p_next = chain;
        chain = std::ptr::from_mut(&mut binary_features).cast::<std::ffi::c_void>();
    }
    if enabled.contains(&vk::EXT_MESH_SHADER_NAME) && offered.mesh_shader {
        mesh_features.p_next = chain;
        chain = std::ptr::from_mut(&mut mesh_features).cast::<std::ffi::c_void>();
    }
    if enabled.contains(&vk::EXT_DESCRIPTOR_BUFFER_NAME) && offered.descriptor_buffer {
        desc_buf_features.p_next = chain;
        chain = std::ptr::from_mut(&mut desc_buf_features).cast::<std::ffi::c_void>();
    }
    if enabled.contains(&vk::EXT_DESCRIPTOR_HEAP_NAME) {
        heap_features.p_next = chain;
        chain = std::ptr::from_mut(&mut heap_features).cast::<std::ffi::c_void>();
    }
    create_info.p_next = chain;

    // SAFETY: `create_info` names one family that exists on this adapter, a
    // priority list and an extension-name list that outlive the call, and a
    // feature struct that outlives it too. Every extension named was
    // reported by this adapter.
    let device = unsafe { instance.create_device(chosen.physical, &create_info, None) }
        .map_err(|e| format!("vkCreateDevice failed: {e}"))?;
    let extensions = Extensions {
        // Either spelling of the feature lets a heap hand out an address, and
        // a heap that asks for none while its buffers carry
        // `SHADER_DEVICE_ADDRESS` is `VUID-vkBindBufferMemory-bufferDeviceAddress-03339`.
        buffer_device_address: want_bda || want_ext_bda,
        descriptor_buffer: offered.descriptor_buffer
            && enabled.contains(&vk::EXT_DESCRIPTOR_BUFFER_NAME),
        descriptor_heap: enabled.contains(&vk::EXT_DESCRIPTOR_HEAP_NAME),
        shader_untyped_pointers: enabled.contains(&vk::KHR_SHADER_UNTYPED_POINTERS_NAME),
        multi_draw: enabled.contains(&vk::EXT_MULTI_DRAW_NAME),
        conditional_rendering: enabled.contains(&vk::EXT_CONDITIONAL_RENDERING_NAME),
        robustness2: want_robust,
        descriptor_indexing: offered.descriptor_indexing,
        dma_buf: cfg!(target_os = "linux")
            && enabled.contains(&vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME)
            && enabled.contains(&vk::KHR_EXTERNAL_MEMORY_FD_NAME),
        external_memory_host: enabled.contains(&vk::EXT_EXTERNAL_MEMORY_HOST_NAME),
        full_screen_exclusive: enabled.contains(&vk::EXT_FULL_SCREEN_EXCLUSIVE_NAME),
        swapchain: enabled.contains(&vk::KHR_SWAPCHAIN_NAME),
        synchronization2: has_sync2,
        dynamic_rendering: offered.dynamic_rendering,
        vulkan_1_4: offered.vulkan_1_4,
        push_descriptor: offered.push_descriptor,
        host_image_copy: offered.host_image_copy,
        dynamic_rendering_local_read: offered.dynamic_rendering_local_read,
        maintenance4: offered.maintenance4,
        maintenance5: offered.maintenance5,
        maintenance6: offered.maintenance6,
        index_type_uint8: offered.index_type_uint8,
        vertex_attribute_instance_rate_divisor: offered.vertex_attribute_instance_rate_divisor,
        shader_subgroup_rotate: offered.shader_subgroup_rotate,
        pipeline_robustness: offered.pipeline_robustness,
        pipeline_binary: offered.pipeline_binary && enabled.contains(&vk::KHR_PIPELINE_BINARY_NAME),
        mesh_shader: offered.mesh_shader && enabled.contains(&vk::EXT_MESH_SHADER_NAME), shader_float16: offered.shader_float16, fragment_shader_interlock: interlock_offered.pixel,
        ray_tracing: offered.ray_tracing,
        dual_src_blend: offered.dual_src_blend,
        ..Extensions::default()
    }
    .with_dynamic(&dynamic_offered)
    .with_extras(extras_offered);
    // `VICTORY_CAPS_MASK` (§2.1 rule 3): the fast paths this run is told to do
    // without, hidden from the one value every phase asks, here and once. A
    // name this build does not know is loud rather than ignored -- a fallback
    // run that silently masked nothing would read as a baseline. Nothing is
    // created differently: a hidden feature is not *promised*, and the phase
    // that would use it takes the table's fallback row.
    let extensions = match CapsMask::from_env() {
        Ok(mask) => {
            tracing::info!(mask = %mask.describe(), "VICTORY_CAPS_MASK");
            caps::hide(mask, extensions)
        }
        Err(e) => {
            // SAFETY: the device was created above and nothing else holds it.
            unsafe { device.destroy_device(None) };
            return Err(e.to_string());
        }
    };
    if !extensions.swapchain {
        // A device that cannot present is not one this backend can use; say
        // it here rather than panicking inside the first swapchain call.
        // SAFETY: the device was created above and nothing else holds it.
        unsafe { device.destroy_device(None) };
        return Err("the adapter does not offer VK_KHR_swapchain".to_owned());
    }
    if !extensions.dynamic_rendering {
        // `vkCmdBeginRendering` with the feature off is undefined behaviour
        // rather than an error, so such a device cannot be handed on.
        // SAFETY: the device was created above and nothing else holds it.
        unsafe { device.destroy_device(None) };
        return Err("the adapter does not offer dynamic rendering (Vulkan 1.3)".to_owned());
    }
    extensions.log();
    // SAFETY: the queues belong to the device just created and match the
    // `VkDeviceQueueCreateInfo` slice passed to `vkCreateDevice`.
    let queue = unsafe { device.get_device_queue(chosen.family, 0) };
    if sparse {
        // SAFETY: index `sparse_index` was asked for by the same create info.
        crate::sparse_window::set_queue(unsafe {
            device.get_device_queue(chosen.family, sparse_index as u32)
        });
    }
    let (transfer, compute) =
        queue::fetch_async_queues(&device, &families, transfer_plan, compute_plan);
    Ok((device, queue, transfer, compute, extensions, ngx_offered))
}
