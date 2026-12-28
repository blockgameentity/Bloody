//! What `VK_EXT_swapchain_maintenance1` and the present id/wait extensions add
//! to a swapchain (`docs/vulkan-1.4.md` steps 4 and 7), apart from `object.rs`
//! so the base swapchain stays what it was.
//!
//! Three surface questions, each a pNext chain on
//! `vkGetPhysicalDeviceSurfaceCapabilities2KHR`: which present modes can be
//! switched between without a new swapchain (`VkSurfacePresentModeCompatibility`),
//! and whether the surface supports present ids and present waits at all.
//! And one thing per present: a fence that signals when the present has
//! released its semaphore and image, a mode, an id.

use ash::vk;

/// What the surface supports of present id2/wait2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceSupport {
    pub present_id2: bool,
    pub present_wait2: bool,
}

/// The surface query, with `mode` chained on by hand (the fork's `ash` has no
/// `push_next`).
fn info(
    surface: vk::SurfaceKHR,
    mode: Option<&vk::SurfacePresentModeKHR<'_>>,
) -> vk::PhysicalDeviceSurfaceInfo2KHR<'static> {
    let mut base = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(surface);
    if let Some(mode) = mode {
        base.p_next = std::ptr::from_ref(mode).cast();
    }
    base
}

/// Whether `surface` takes present ids and present waits.
pub fn surface_support(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> SurfaceSupport {
    let Ok(entry) = crate::loader::entry() else {
        return SurfaceSupport::default();
    };
    let loader = ash::khr::get_surface_capabilities2::Instance::load(entry, instance);
    let mut id = vk::SurfaceCapabilitiesPresentId2KHR::default();
    let mut wait = vk::SurfaceCapabilitiesPresentWait2KHR::default();
    id.p_next = std::ptr::from_mut(&mut wait).cast();
    let mut caps = vk::SurfaceCapabilities2KHR {
        p_next: std::ptr::from_mut(&mut id).cast(),
        ..Default::default()
    };
    let query = info(surface, None);
    // SAFETY: the surface and adapter belong to `instance`, and the chain is
    // locals that outlive the call.
    if unsafe { loader.get_physical_device_surface_capabilities2(physical, &query, &mut caps) }
        .is_err()
    {
        return SurfaceSupport::default();
    }
    SurfaceSupport {
        present_id2: id.present_id2_supported == vk::TRUE,
        present_wait2: wait.present_wait2_supported == vk::TRUE,
    }
}

/// The present modes a swapchain made for `mode` can switch between without
/// being recreated, `mode` included. Empty when the question cannot be asked.
pub fn compatible_modes(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    mode: vk::PresentModeKHR,
) -> Vec<vk::PresentModeKHR> {
    let Ok(entry) = crate::loader::entry() else {
        return Vec::new();
    };
    let loader = ash::khr::get_surface_capabilities2::Instance::load(entry, instance);
    let ask = |compat: &mut vk::SurfacePresentModeCompatibilityKHR<'_>| -> bool {
        let which = vk::SurfacePresentModeKHR::default().present_mode(mode);
        let query = info(surface, Some(&which));
        let mut caps = vk::SurfaceCapabilities2KHR {
            p_next: std::ptr::from_mut(compat).cast(),
            ..Default::default()
        };
        // SAFETY: as `surface_support`.
        unsafe { loader.get_physical_device_surface_capabilities2(physical, &query, &mut caps) }
            .is_ok()
    };
    let mut count = vk::SurfacePresentModeCompatibilityKHR::default();
    if !ask(&mut count) || count.present_mode_count == 0 {
        return Vec::new();
    }
    let mut modes = vec![vk::PresentModeKHR::FIFO; count.present_mode_count as usize];
    let mut filled = vk::SurfacePresentModeCompatibilityKHR {
        present_mode_count: count.present_mode_count,
        p_present_modes: modes.as_mut_ptr(),
        ..Default::default()
    };
    if !ask(&mut filled) {
        return Vec::new();
    }
    modes.truncate(filled.present_mode_count as usize);
    modes
}

/// What one present carries beyond the image.
#[derive(Clone, Copy, Debug, Default)]
pub struct PresentExtras {
    /// Signalled when the present has released the semaphore and the image.
    pub fence: Option<vk::Fence>,
    /// The mode for this present, from the swapchain's compatible set.
    pub mode: Option<vk::PresentModeKHR>,
    /// The id the swapchain's present waits name (`PRESENT_ID_2` swapchains).
    pub id: Option<u64>,
}

/// The most images any of `modes` asks for as a minimum, from the surface's
/// capabilities *for that mode*: a swapchain that may switch between modes in
/// place has to be made with enough images for the hungriest of them (MAILBOX
/// wants more than FIFO), or the switch leaves it short.
pub fn min_images_for(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    modes: &[vk::PresentModeKHR],
) -> u32 {
    let Ok(entry) = crate::loader::entry() else {
        return 0;
    };
    let loader = ash::khr::get_surface_capabilities2::Instance::load(entry, instance);
    let mut most = 0;
    for &mode in modes {
        let which = vk::SurfacePresentModeKHR::default().present_mode(mode);
        let query = info(surface, Some(&which));
        let mut caps = vk::SurfaceCapabilities2KHR::default();
        // SAFETY: as `surface_support`.
        if unsafe { loader.get_physical_device_surface_capabilities2(physical, &query, &mut caps) }
            .is_ok()
        {
            most = most.max(caps.surface_capabilities.min_image_count);
        }
    }
    most
}
