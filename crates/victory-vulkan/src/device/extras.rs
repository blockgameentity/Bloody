//! Device extensions `docs/vulkan-1.4.md` steps 2-4 add, apart from
//! `dynamic_state.rs` so the two plans' device-creation edits stay disjoint:
//! memory budget / priority / pageable, `device_fault`, the address binding
//! report, and `swapchain_maintenance1`.
//!
//! Same shape as `dynamic_state`: ask the adapter once, enable a group only
//! when the extension is listed *and* its feature bit is true, and record
//! what came back in [`Extras`].

use std::ffi::{CStr, c_void};

use ash::vk;

/// `VK_KHR_present_id2` and `VK_KHR_present_wait2`: written out because the
/// pinned `ash` has constants for neither.
pub const PRESENT_ID2_NAME: &CStr = c"VK_KHR_present_id2";
pub const PRESENT_WAIT2_NAME: &CStr = c"VK_KHR_present_wait2";

/// What came back, on [`super::Extensions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extras {
    /// `rayQuery` with `accelerationStructure`, as `ray_tracing` answers it:
    /// here too for the translator's feature bits.
    pub ray_query: bool,
    /// `VK_EXT_memory_budget`: `heapBudget`/`heapUsage` per heap.
    pub memory_budget: bool,
    /// `VK_EXT_memory_priority`: `VkMemoryPriorityAllocateInfoEXT`.
    pub memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory`: `vkSetDeviceMemoryPriorityEXT`
    /// and demotion under pressure.
    pub pageable_device_local_memory: bool,
    /// `VK_EXT_device_fault` or `VK_KHR_device_fault`: the driver's account
    /// of a device loss (`device_fault_khr` says which form).
    pub device_fault: bool,
    /// `VK_KHR_device_fault`, preferred over the EXT form when listed
    /// (`vkGetDeviceFaultReportsKHR`: a group id and flags per report).
    pub device_fault_khr: bool,
    /// `VK_EXT_device_address_binding_report` (only with
    /// `VICTORY_ADDRESS_BINDING_REPORT=1`: it is a debug-messenger source).
    pub address_binding_report: bool,
    /// `VK_EXT_swapchain_maintenance1`: present fences, per-present modes.
    pub swapchain_maintenance1: bool,
    /// `VK_KHR_present_id2`: an id on every present of a swapchain made with
    /// `PRESENT_ID_2`.
    pub present_id2: bool,
    /// `VK_KHR_present_wait2`: wait until present `id` is on the screen
    /// (needs [`present_id2`](Self::present_id2)).
    pub present_wait2: bool,
    /// `VK_KHR_present_mode_fifo_latest_ready`: FIFO that replaces a stale
    /// queued image with the newest.
    pub fifo_latest_ready: bool,
    /// `robustness2`'s `robustImageAccess2`: an out-of-range texel reads 0.
    pub robust_image_access2: bool,
    /// `VK_KHR_pipeline_executable_properties` (only with `VICTORY_SHADER_STATS=1`):
    /// the driver's compiled-code statistics per pipeline (`crate::shader_stats`).
    pub shader_stats: bool,
    /// `VK_AMD_buffer_marker`: the started/finished markers that name the command a stuck submission is in
    /// (`crate::breadcrumbs`). Enabled with `VICTORY_BREADCRUMBS=0` too: NVIDIA's pipeline keys follow the device's
    /// extensions, and w347 (switch off, extension off) found 826 of 1,668 stored pipelines missing.
    pub buffer_marker: bool,
    /// `VK_KHR_shader_maximal_reconvergence`: `MaximallyReconvergesKHR` (see
    /// `victory_shader::spv_features`).
    pub maximal_reconvergence: bool,
    /// `VK_KHR_shader_quad_control` (needs maximal reconvergence).
    pub quad_control: bool,
    /// `VK_KHR_compute_shader_derivatives`, linear group.
    pub compute_derivative_linear: bool,
    /// `VK_KHR_compute_shader_derivatives`, 2x2 group.
    pub compute_derivative_quads: bool,
    /// Core Vulkan shaderResourceMinLod, enabled in Offered::core_features.
    pub shader_resource_min_lod: bool,
    /// Storage widths used for byte and halfword typed UAV writes.
    pub narrow_stores: bool,
    /// `VK_KHR_maintenance8`: image copies between a colour and a stencil aspect (`crate::stencil_copy`).
    pub maintenance8: bool,
    /// `vulkanMemoryModel` with `vulkanMemoryModelDeviceScope`, asked for only under
    /// `VICTORY_VK_MEMORY_MODEL=1`; enabled in the Vulkan 1.2 struct (`create.rs`).
    pub vulkan_memory_model: bool,
}

impl Extras {
    /// The SPIR-V features this device takes, as the translator's bits
    /// (`victory_shader::spv_features`).
    pub fn spv_feature_bits(&self) -> u32 {
        use victory_shader::spv_features::support as s;
        let flag = |on: bool, bit: u32| if on { bit } else { 0 };
        s::STATED
            | flag(self.narrow_stores, s::NARROW_STORES)
            | flag(self.maximal_reconvergence, s::MAXIMAL_RECONVERGENCE)
            | flag(self.shader_resource_min_lod, s::MIN_LOD)
            | flag(self.quad_control, s::QUAD_CONTROL)
            | flag(self.compute_derivative_linear, s::DERIVATIVES_LINEAR)
            | flag(self.compute_derivative_quads, s::DERIVATIVES_QUADS)
            | flag(self.ray_query, s::RAY_QUERY)
            | flag(self.vulkan_memory_model, s::VULKAN_MEMORY_MODEL)
    }

    /// The line the device logs.
    pub fn describe(&self) -> String {
        let f = |on: bool| if on { "yes" } else { "NO" };
        format!(
            "memory_budget={} memory_priority={} pageable_device_local_memory={} device_fault={}{} \
             address_binding_report={} swapchain_maintenance1={} robust_image_access2={} present_id2={} \
             present_wait2={} fifo_latest_ready={} buffer_marker={} maximal_reconvergence={} quad_control={} \
             compute_derivatives={}/{} maintenance8={} vulkan_memory_model={}",
            f(self.memory_budget),
            f(self.memory_priority),
            f(self.pageable_device_local_memory),
            f(self.device_fault),
            if self.device_fault_khr {
                "(khr)"
            } else {
                "(ext)"
            },
            f(self.address_binding_report),
            f(self.swapchain_maintenance1),
            f(self.robust_image_access2),
            f(self.present_id2),
            f(self.present_wait2),
            f(self.fifo_latest_ready),
            f(self.buffer_marker),
            f(self.maximal_reconvergence),
            f(self.quad_control),
            f(self.compute_derivative_linear),
            f(self.compute_derivative_quads),
            f(self.maintenance8),
            f(self.vulkan_memory_model),
        )
    }
}

/// The instance extensions `VK_EXT_swapchain_maintenance1` depends on and the
/// binding report's debug messenger needs, when the loader lists them.
fn instance_extensions_in(available: &[String]) -> Vec<&'static CStr> {
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let mut out = Vec::new();
    if has(vk::EXT_SURFACE_MAINTENANCE1_NAME) && has(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME) {
        out.push(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME);
        out.push(vk::EXT_SURFACE_MAINTENANCE1_NAME);
    }
    // `VK_EXT_full_screen_exclusive` (device, Windows) depends on this one.
    if cfg!(windows)
        && has(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME)
        && !out.contains(&vk::KHR_GET_SURFACE_CAPABILITIES2_NAME)
    {
        out.push(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME);
    }
    if binding_report_asked() && has(vk::EXT_DEBUG_UTILS_NAME) {
        out.push(vk::EXT_DEBUG_UTILS_NAME);
    }
    // A window's surface: the platform extension of whichever display server
    // winit ends up on. Not in a headless run (no window), where they would
    // only be loaded to be unused. Without them `vkCreate*SurfaceKHR` is an
    // unresolved ash entry point and a panic, not an error (measured:
    // `victory frames` aborted with "Unable to load create_wayland_surface_khr").
    if !crate::surface::headless() {
        for name in platform_surface_extensions() {
            if has(name) {
                out.push(name);
            }
        }
    }
    out
}

/// The window-system surface extensions a build can make a surface with.
pub(super) fn platform_surface_extensions() -> [&'static CStr; 4] {
    [
        vk::KHR_WAYLAND_SURFACE_NAME,
        vk::KHR_XCB_SURFACE_NAME,
        vk::KHR_XLIB_SURFACE_NAME,
        vk::KHR_WIN32_SURFACE_NAME,
    ]
}

/// The instance extensions to enable, from what the loader lists.
pub(super) fn instance_extensions() -> Vec<&'static CStr> {
    instance_extensions_in(&crate::instance::instance_extensions().unwrap_or_default())
}

/// What the adapter offers of this group, with `robustImageAccess2` decided
/// (it also needs `VK_EXT_robustness2` enabled: `robustness2`).
pub(super) fn plan(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    available: &[String],
    robustness2: bool,
) -> Extras {
    let mut offered = query(instance, physical, available, &instance_extensions());
    offered.robust_image_access2 = robustness2 && robust_image_access2(instance, physical);
    offered
}

/// Whether a shader may trace a ray query here.
fn ray_query(instance: &ash::Instance, physical: vk::PhysicalDevice, available: &[String]) -> bool {
    let rt = super::ray_tracing::query(instance, physical, available, false);
    rt.ray_query && rt.acceleration_structure
}

/// `VICTORY_ADDRESS_BINDING_REPORT=1`.
pub fn binding_report_asked() -> bool {
    std::env::var_os("VICTORY_ADDRESS_BINDING_REPORT").is_some_and(|v| v == "1")
}

/// Asks the adapter, once. `instance_enabled` lists the instance extensions
/// that were enabled (the swapchain pair needs its instance half).
pub(super) fn query(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    available: &[String],
    instance_enabled: &[&CStr],
) -> Extras {
    // `VICTORY_EXTRAS=0`: none of these groups, for an A/B against a plain device.
    if std::env::var_os("VICTORY_EXTRAS").is_some_and(|v| v == "0") {
        return Extras::default();
    }
    let ray_query = ray_query(instance, physical, available);
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let mut narrow8 = vk::PhysicalDevice8BitStorageFeatures::default();
    let mut narrow16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut pageable = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
    let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut fault_khr = vk::PhysicalDeviceFaultFeaturesKHR::default();
    let mut binding = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
    let mut maint = vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR::default();
    let mut id2 = vk::PhysicalDevicePresentId2FeaturesKHR::default();
    let mut wait2 = vk::PhysicalDevicePresentWait2FeaturesKHR::default();
    let mut latest = vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR::default();
    let mut exec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
    let mut deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR::default();
    let mut m8 = vk::PhysicalDeviceMaintenance8FeaturesKHR::default();
    let mut memory_model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut tail: *mut c_void = std::ptr::null_mut();
    macro_rules! link {
        ($on:expr, $node:ident) => {
            if $on {
                $node.p_next = tail;
                tail = std::ptr::from_mut(&mut $node).cast::<c_void>();
            }
        };
    }
    let debug_utils = instance_enabled.contains(&vk::EXT_DEBUG_UTILS_NAME);
    let maint_ok = has(vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME)
        && instance_enabled.contains(&vk::EXT_SURFACE_MAINTENANCE1_NAME);
    link!(true, narrow8);
    link!(true, narrow16);
    link!(has(vk::EXT_MEMORY_PRIORITY_NAME), priority);
    link!(
        has(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME) && has(vk::EXT_MEMORY_PRIORITY_NAME),
        pageable
    );
    // `VICTORY_FAULT_FORM=ext` keeps the older form, to compare what each says.
    let khr = has(vk::KHR_DEVICE_FAULT_NAME)
        && !std::env::var_os("VICTORY_FAULT_FORM").is_some_and(|v| v == "ext");
    link!(khr, fault_khr);
    link!(has(vk::EXT_DEVICE_FAULT_NAME) && !khr, fault);
    link!(
        has(vk::EXT_DEVICE_ADDRESS_BINDING_REPORT_NAME) && debug_utils,
        binding
    );
    link!(maint_ok, maint);
    // The present ids and waits are the surface's own capability too (asked per
    // swapchain); here only the device features. `get_surface_capabilities2`
    // is the instance half, which the maintenance pair already asks for.
    let present_ok = has(PRESENT_ID2_NAME)
        && has(PRESENT_WAIT2_NAME)
        && instance_enabled.contains(&vk::KHR_GET_SURFACE_CAPABILITIES2_NAME);
    link!(present_ok, id2);
    link!(present_ok, wait2);
    link!(
        has(vk::KHR_PRESENT_MODE_FIFO_LATEST_READY_NAME) && maint_ok,
        latest
    );
    let stats_asked = std::env::var_os("VICTORY_SHADER_STATS").is_some_and(|v| v == "1")
        && has(vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME);
    link!(stats_asked, exec);
    link!(has(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME), reconv);
    link!(has(vk::KHR_SHADER_QUAD_CONTROL_NAME) && has(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME), quad);
    link!(has(vk::KHR_COMPUTE_SHADER_DERIVATIVES_NAME), deriv);
    link!(has(vk::KHR_MAINTENANCE8_NAME), m8);
    link!(victory_shader::emit::vk_memory_model(), memory_model);
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: tail,
        ..Default::default()
    };
    // SAFETY: a physical device the caller's instance listed; the chain is
    // locals that outlive the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    let on = |b: vk::Bool32| b == vk::TRUE;
    Extras {
        narrow_stores: on(narrow8.storage_buffer8_bit_access) && on(narrow16.storage_buffer16_bit_access),
        shader_resource_min_lod: on(query.features.shader_resource_min_lod),
        ray_query,
        memory_budget: has(vk::EXT_MEMORY_BUDGET_NAME),
        memory_priority: on(priority.memory_priority),
        pageable_device_local_memory: on(pageable.pageable_device_local_memory)
            && on(priority.memory_priority),
        device_fault: on(fault.device_fault) || on(fault_khr.device_fault),
        device_fault_khr: on(fault_khr.device_fault),
        address_binding_report: binding_report_asked()
            && debug_utils
            && on(binding.report_address_binding),
        swapchain_maintenance1: maint_ok && on(maint.swapchain_maintenance1),
        present_id2: present_ok && on(id2.present_id2),
        present_wait2: present_ok && on(id2.present_id2) && on(wait2.present_wait2),
        fifo_latest_ready: has(vk::KHR_PRESENT_MODE_FIFO_LATEST_READY_NAME)
            && maint_ok
            && on(latest.present_mode_fifo_latest_ready),
        robust_image_access2: false,
        shader_stats: stats_asked && on(exec.pipeline_executable_info),
        buffer_marker: has(vk::AMD_BUFFER_MARKER_NAME),
        maximal_reconvergence: on(reconv.shader_maximal_reconvergence),
        quad_control: on(quad.shader_quad_control) && on(reconv.shader_maximal_reconvergence),
        compute_derivative_linear: on(deriv.compute_derivative_group_linear),
        compute_derivative_quads: on(deriv.compute_derivative_group_quads),
        maintenance8: on(m8.maintenance8),
        vulkan_memory_model: on(memory_model.vulkan_memory_model)
            && on(memory_model.vulkan_memory_model_device_scope),
    }
}

impl Extras {
    /// The device extensions to enable: one per group that came back whole.
    pub(super) fn extensions(&self) -> Vec<&'static CStr> {
        let mut names = Vec::new();
        let mut add = |on: bool, name: &'static CStr| {
            if on {
                names.push(name);
            }
        };
        add(self.memory_budget, vk::EXT_MEMORY_BUDGET_NAME);
        add(
            self.memory_priority || self.pageable_device_local_memory,
            vk::EXT_MEMORY_PRIORITY_NAME,
        );
        add(
            self.pageable_device_local_memory,
            vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME,
        );
        add(
            self.device_fault && !self.device_fault_khr,
            vk::EXT_DEVICE_FAULT_NAME,
        );
        add(self.device_fault_khr, vk::KHR_DEVICE_FAULT_NAME);
        add(
            self.address_binding_report,
            vk::EXT_DEVICE_ADDRESS_BINDING_REPORT_NAME,
        );
        add(
            self.swapchain_maintenance1,
            vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME,
        );
        add(self.present_id2 || self.present_wait2, PRESENT_ID2_NAME);
        add(self.present_wait2, PRESENT_WAIT2_NAME);
        add(
            self.fifo_latest_ready,
            vk::KHR_PRESENT_MODE_FIFO_LATEST_READY_NAME,
        );
        add(self.shader_stats, vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME);
        add(self.buffer_marker, vk::AMD_BUFFER_MARKER_NAME);
        add(self.maximal_reconvergence || self.quad_control, vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME);
        add(self.quad_control, vk::KHR_SHADER_QUAD_CONTROL_NAME);
        add(
            self.compute_derivative_linear || self.compute_derivative_quads,
            vk::KHR_COMPUTE_SHADER_DERIVATIVES_NAME,
        );
        add(self.maintenance8, vk::KHR_MAINTENANCE8_NAME);
        names
    }
}

/// The enabling structs, owned in one place so the `p_next` pointers into
/// them stay valid while this value is neither moved nor dropped.
#[derive(Default)]
pub(super) struct Chain {
    narrow16: vk::PhysicalDevice16BitStorageFeatures<'static>,
    priority: vk::PhysicalDeviceMemoryPriorityFeaturesEXT<'static>,
    pageable: vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT<'static>,
    fault: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    fault_khr: vk::PhysicalDeviceFaultFeaturesKHR<'static>,
    binding: vk::PhysicalDeviceAddressBindingReportFeaturesEXT<'static>,
    maint: vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR<'static>,
    id2: vk::PhysicalDevicePresentId2FeaturesKHR<'static>,
    wait2: vk::PhysicalDevicePresentWait2FeaturesKHR<'static>,
    latest: vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR<'static>,
    exec: vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR<'static>,
    reconv: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    quad: vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static>,
    deriv: vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR<'static>,
    m8: vk::PhysicalDeviceMaintenance8FeaturesKHR<'static>,
}

impl Chain {
    /// Puts the groups on `tail` and returns the new head.
    pub(super) fn link(&mut self, o: &Extras, mut tail: *mut c_void) -> *mut c_void {
        macro_rules! link {
            ($on:expr, $node:ident) => {
                if $on {
                    self.$node.p_next = tail;
                    tail = std::ptr::from_mut(&mut self.$node).cast::<c_void>();
                }
            };
        }
        self.priority.memory_priority = vk::Bool32::from(o.memory_priority);
        self.pageable.pageable_device_local_memory =
            vk::Bool32::from(o.pageable_device_local_memory);
        self.fault.device_fault = vk::Bool32::from(o.device_fault && !o.device_fault_khr);
        self.fault_khr.device_fault = vk::Bool32::from(o.device_fault_khr);
        self.binding.report_address_binding = vk::Bool32::from(o.address_binding_report);
        self.maint.swapchain_maintenance1 = vk::Bool32::from(o.swapchain_maintenance1);
        link!(o.memory_priority, priority);
        link!(o.pageable_device_local_memory, pageable);
        link!(o.device_fault && !o.device_fault_khr, fault);
        link!(o.device_fault_khr, fault_khr);
        link!(o.address_binding_report, binding);
        self.id2.present_id2 = vk::Bool32::from(o.present_id2 || o.present_wait2);
        self.wait2.present_wait2 = vk::Bool32::from(o.present_wait2);
        self.latest.present_mode_fifo_latest_ready = vk::Bool32::from(o.fifo_latest_ready);
        link!(o.swapchain_maintenance1, maint);
        link!(o.present_id2 || o.present_wait2, id2);
        link!(o.present_wait2, wait2);
        link!(o.fifo_latest_ready, latest);
        self.exec.pipeline_executable_info = vk::Bool32::from(o.shader_stats);
        link!(o.shader_stats, exec);
        self.narrow16.storage_buffer16_bit_access = vk::Bool32::from(o.narrow_stores);
        link!(o.narrow_stores, narrow16);
        self.reconv.shader_maximal_reconvergence = vk::Bool32::from(o.maximal_reconvergence || o.quad_control);
        self.quad.shader_quad_control = vk::Bool32::from(o.quad_control);
        self.deriv.compute_derivative_group_linear = vk::Bool32::from(o.compute_derivative_linear);
        self.deriv.compute_derivative_group_quads = vk::Bool32::from(o.compute_derivative_quads);
        link!(o.maximal_reconvergence || o.quad_control, reconv);
        link!(o.quad_control, quad);
        link!(o.compute_derivative_linear || o.compute_derivative_quads, deriv);
        self.m8.maintenance8 = vk::Bool32::from(o.maintenance8);
        link!(o.maintenance8, m8);
        tail
    }
}

/// Whether the adapter offers `robustImageAccess2` (an out-of-range texel
/// fetch reads zero), asked of `VK_EXT_robustness2`'s feature struct.
pub(super) fn robust_image_access2(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut robust).cast::<c_void>(),
        ..Default::default()
    };
    // SAFETY: a physical device the caller's instance listed; `robust` is a
    // local that outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    robust.robust_image_access2 == vk::TRUE
        && !std::env::var_os("VICTORY_EXTRAS").is_some_and(|v| v == "0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_offered_enables_nothing() {
        let none = Extras::default();
        assert!(none.extensions().is_empty());
        let mut chain = Chain::default();
        assert!(chain.link(&none, std::ptr::null_mut()).is_null());
    }

    #[test]
    fn the_memory_model_is_stated_to_the_translator_only_when_offered() {
        use victory_shader::spv_features::support::VULKAN_MEMORY_MODEL;
        let some = Extras { vulkan_memory_model: true, ..Extras::default() };
        assert_ne!(some.spv_feature_bits() & VULKAN_MEMORY_MODEL, 0);
        assert_eq!(Extras::default().spv_feature_bits() & VULKAN_MEMORY_MODEL, 0);
    }

    #[test]
    fn pageable_brings_the_priority_extension() {
        let some = Extras {
            pageable_device_local_memory: true,
            ..Extras::default()
        };
        let names = some.extensions();
        assert!(names.contains(&vk::EXT_MEMORY_PRIORITY_NAME));
        assert!(names.contains(&vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME));
    }
}
