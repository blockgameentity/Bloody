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

/// What came back, on [`super::Extensions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extras {
    /// `VK_EXT_memory_budget`: `heapBudget`/`heapUsage` per heap.
    pub memory_budget: bool,
    /// `VK_EXT_memory_priority`: `VkMemoryPriorityAllocateInfoEXT`.
    pub memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory`: `vkSetDeviceMemoryPriorityEXT`
    /// and demotion under pressure.
    pub pageable_device_local_memory: bool,
    /// `VK_EXT_device_fault`: `vkGetDeviceFaultInfoEXT` after a device loss.
    pub device_fault: bool,
    /// `VK_EXT_device_address_binding_report` (only with
    /// `VICTORY_ADDRESS_BINDING_REPORT=1`: it is a debug-messenger source).
    pub address_binding_report: bool,
    /// `VK_EXT_swapchain_maintenance1`: present fences, per-present modes.
    pub swapchain_maintenance1: bool,
    /// `robustness2`'s `robustImageAccess2`: an out-of-range texel reads 0.
    pub robust_image_access2: bool,
}

impl Extras {
    /// The line the device logs.
    pub fn describe(&self) -> String {
        let f = |on: bool| if on { "yes" } else { "NO" };
        format!(
            "memory_budget={} memory_priority={} pageable_device_local_memory={} device_fault={} \
             address_binding_report={} swapchain_maintenance1={} robust_image_access2={}",
            f(self.memory_budget),
            f(self.memory_priority),
            f(self.pageable_device_local_memory),
            f(self.device_fault),
            f(self.address_binding_report),
            f(self.swapchain_maintenance1),
            f(self.robust_image_access2),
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
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut pageable = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
    let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut binding = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
    let mut maint = vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR::default();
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
    link!(has(vk::EXT_MEMORY_PRIORITY_NAME), priority);
    link!(
        has(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME) && has(vk::EXT_MEMORY_PRIORITY_NAME),
        pageable
    );
    link!(has(vk::EXT_DEVICE_FAULT_NAME), fault);
    link!(has(vk::EXT_DEVICE_ADDRESS_BINDING_REPORT_NAME) && debug_utils, binding);
    link!(maint_ok, maint);
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = tail;
    // SAFETY: a physical device the caller's instance listed; the chain is
    // locals that outlive the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    let on = |b: vk::Bool32| b == vk::TRUE;
    Extras {
        memory_budget: has(vk::EXT_MEMORY_BUDGET_NAME),
        memory_priority: on(priority.memory_priority),
        pageable_device_local_memory: on(pageable.pageable_device_local_memory)
            && on(priority.memory_priority),
        device_fault: on(fault.device_fault),
        address_binding_report: binding_report_asked()
            && debug_utils
            && on(binding.report_address_binding),
        swapchain_maintenance1: maint_ok && on(maint.swapchain_maintenance1),
        robust_image_access2: false,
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
        add(self.memory_priority || self.pageable_device_local_memory, vk::EXT_MEMORY_PRIORITY_NAME);
        add(self.pageable_device_local_memory, vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME);
        add(self.device_fault, vk::EXT_DEVICE_FAULT_NAME);
        add(self.address_binding_report, vk::EXT_DEVICE_ADDRESS_BINDING_REPORT_NAME);
        add(self.swapchain_maintenance1, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        names
    }
}

/// The enabling structs, owned in one place so the `p_next` pointers into
/// them stay valid while this value is neither moved nor dropped.
#[derive(Default)]
pub(super) struct Chain {
    priority: vk::PhysicalDeviceMemoryPriorityFeaturesEXT<'static>,
    pageable: vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT<'static>,
    fault: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    binding: vk::PhysicalDeviceAddressBindingReportFeaturesEXT<'static>,
    maint: vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR<'static>,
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
        self.fault.device_fault = vk::Bool32::from(o.device_fault);
        self.binding.report_address_binding = vk::Bool32::from(o.address_binding_report);
        self.maint.swapchain_maintenance1 = vk::Bool32::from(o.swapchain_maintenance1);
        link!(o.memory_priority, priority);
        link!(o.pageable_device_local_memory, pageable);
        link!(o.device_fault, fault);
        link!(o.address_binding_report, binding);
        link!(o.swapchain_maintenance1, maint);
        tail
    }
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

/// Whether the adapter offers `robustImageAccess2` (an out-of-range texel
/// fetch reads zero), asked of `VK_EXT_robustness2`'s feature struct.
pub(super) fn robust_image_access2(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = std::ptr::from_mut(&mut robust).cast::<c_void>();
    // SAFETY: a physical device the caller's instance listed; `robust` is a
    // local that outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    robust.robust_image_access2 == vk::TRUE && !std::env::var_os("VICTORY_EXTRAS").is_some_and(|v| v == "0")
}
