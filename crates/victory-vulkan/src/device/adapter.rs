//! Which adapter the backend runs on, and how it is named.
//!
//! `create` opens the instance and the device; this is the part of that
//! decision that is a pure function of what the driver reports, kept apart so
//! it can be read and tested without a device: the rank an adapter's type
//! earns, the name the driver gives it, whether a validation layer arrived
//! through the loader's own variables, and the surface extension.

use std::ffi::CStr;

use ash::vk;

use super::Chosen;
use super::queue;

/// Whether the environment asked the loader for a validation layer.
///
/// The layer is not enabled by any call of ours -- `vkCreateInstance` names
/// none -- so it can only arrive through the loader's own variables, which is
/// exactly what a `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` prefix sets.
pub(super) fn layer_in_force() -> bool {
    const ASKED: [&str; 3] = [
        "VK_INSTANCE_LAYERS",
        "VK_LOADER_LAYERS_ENABLE",
        "VK_LOADER_LAYERS_FORCE_ENABLE",
    ];
    ASKED
        .iter()
        .any(|name| std::env::var(name).is_ok_and(|v| v.to_uppercase().contains("VALIDATION")))
}

/// Closes an instance no device was created from.
pub(super) fn close(instance: &ash::Instance) {
    // SAFETY: the caller holds the only reference to an instance this module
    // created, and no device made from it is alive at this point.
    unsafe { instance.destroy_instance(None) };
}

/// The first adapter with a graphics and compute queue family.
pub(super) fn pick(instance: &ash::Instance) -> Result<Option<Chosen>, String> {
    // SAFETY: an instance this function's caller created; the call only
    // fills an output list of handles.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
    // Enumerating in order and taking the first usable adapter would take
    // whatever the driver happened to list first, and on a laptop or a
    // desktop with an iGPU that is the iGPU. A console's GPU is a
    // discrete-class part, so the console's work belongs on one: rank the
    // candidates and keep the best instead of the first.
    let mut best: Option<(u8, Chosen)> = None;
    for physical in devices {
        // SAFETY: a physical device the instance just listed, and the
        // properties are a plain output structure.
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let rank = rank_of(props.device_type);
        // SAFETY: as above, for the queue families.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let Some(family) = queue::family(&families) else {
            tracing::debug!(
                name = %device_name(&props),
                "adapter has no graphics+compute family; skipped"
            );
            continue;
        };
        let name = device_name(&props);
        tracing::debug!(%name, kind = crate::instance::device_type_name(props.device_type), rank, "adapter considered");
        if best.as_ref().is_some_and(|(chosen, _)| *chosen <= rank) {
            continue;
        }
        best = Some((rank, Chosen { physical, family }));
    }
    match best {
        Some((rank, chosen)) => {
            tracing::info!(
                name = %device_name(&unsafe {
                    // SAFETY: an adapter the instance listed above.
                    instance.get_physical_device_properties(chosen.physical)
                }),
                rank,
                family = chosen.family,
                "adapter chosen"
            );
            Ok(Some(chosen))
        }
        None => Ok(None),
    }
}

/// How much this backend prefers an adapter of `kind`: lower is better.
///
/// The ordering is the console's, not the desktop's. A discrete GPU is what
/// a console has. An integrated one is a real GPU and has unified memory,
/// which the console's memory model actually matches, so it is next. A
/// virtual or CPU adapter runs the code correctly and slowly, so it is the
/// last resort rather than a failure — a machine with no GPU still runs the
/// tests, which is what makes them usable in CI.
pub(crate) fn rank_of(kind: vk::PhysicalDeviceType) -> u8 {
    match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 3,
        _ => 4,
    }
}

/// An adapter's name, as the driver reports it, without the trailing NULs.
pub(crate) fn device_name(props: &vk::PhysicalDeviceProperties) -> String {
    let end = props
        .device_name
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(props.device_name.len());
    String::from_utf8_lossy(unsafe {
        // SAFETY: `device_name` is a `[c_char; 256]` this function owns a
        // reference to, and `end` is bounded by its length.
        std::slice::from_raw_parts(props.device_name.as_ptr().cast::<u8>(), end)
    })
    .into_owned()
}

/// `VK_KHR_surface` when the loader offers it: the instance extension
/// `VK_KHR_swapchain` depends on.
pub(super) fn surface_offered(entry: &ash::Entry) -> Option<&'static CStr> {
    // SAFETY: the loader is open for the process's life and the call fills an
    // output list.
    let available = unsafe { entry.enumerate_instance_extension_properties(None) }.ok()?;
    let wanted = vk::KHR_SURFACE_NAME.to_bytes();
    available
        .iter()
        .any(|p| {
            // SAFETY: the loader fills `extension_name` with a NUL-terminated
            // name, which is what `CStr::from_ptr` requires.
            unsafe { CStr::from_ptr(p.extension_name.as_ptr()) }.to_bytes() == wanted
        })
        .then_some(vk::KHR_SURFACE_NAME)
}
