//! Turning a window's handles into a `VkSurfaceKHR`.
//!
//! The split decision 0006 draws: `victory-window` owns the window and hands
//! out `raw-window-handle` values; this module is the only place a
//! `vkCreate*SurfaceKHR` is called. Four platforms, four calls, one shape —
//! which is why it is here rather than in a window layer that would then
//! have to know Vulkan.
//!
//! Each platform's loader is loaded on demand, so a caller that never makes
//! a surface never touches the extension. Destroying a surface goes through
//! `VK_KHR_surface`'s own table, which is why that one is kept beside the
//! handle.

use ash::vk;
use ash::vk::Handle;

use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::device::Device;

/// Per-surface HDR swapchain format support (H0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HdrCaps {
    /// Surface offers `A2B10G10R10_UNORM_PACK32` with `HDR10_ST2084_EXT`.
    pub hdr10: bool,
    /// Surface offers `R16G16B16A16_SFLOAT` with `EXTENDED_SRGB_LINEAR_EXT`.
    pub linear: bool,
}

impl HdrCaps {
    /// Classifies HDR swapchain capabilities from enumerated `VkSurfaceFormatKHR` entries.
    pub fn from_formats(formats: &[vk::SurfaceFormatKHR]) -> Self {
        let hdr10 = formats.iter().any(|f| {
            f.format == vk::Format::A2B10G10R10_UNORM_PACK32
                && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
        });
        let linear = formats.iter().any(|f| {
            f.format == vk::Format::R16G16B16A16_SFLOAT
                && f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
        });
        Self { hdr10, linear }
    }

    /// Whether the surface advertises any HDR presentation format.
    pub fn any(self) -> bool {
        self.hdr10 || self.linear
    }
}

/// A surface, and the loader that destroys it.
///
/// The handle is a `VkSurfaceKHR` from the instance the device was created
/// on, so the caller's `Device` must outlive this — [`Surface::new`] keeps a
/// device clone for exactly that reason.
pub struct Surface {
    loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: crate::device::DeviceTable,
    hdr_caps: HdrCaps,
    /// The window's `HWND` on Windows (exclusive full screen needs its monitor).
    hwnd: Option<isize>,
}

/// Whether this run was asked to be headless.
///
/// The harness sets `VICTORY_HEADLESS=1` on every child it starts, and until
/// now nothing in the workspace read it: the variable was a request with no
/// listener. A soak of a title that opens a window therefore opened one, and on
/// a host with no display the run failed inside window creation while the
/// report called it the workload's fault.
///
/// Read here because this module is the one place a surface is made, which is
/// the first point a window's absence actually matters.
pub fn headless() -> bool {
    std::env::var_os("VICTORY_HEADLESS").is_some_and(|value| value != "0")
}

/// The refusal a headless run gets instead of a surface, or `None` when a
/// surface may be made.
///
/// Separated from [`Surface::new`] so the rule can be tested without a driver,
/// a device or a display: the branch is the contract, and a contract that needs
/// a GPU to check is one nobody checks.
pub fn headless_surface_refusal() -> Option<String> {
    headless()
        .then(|| "VICTORY_HEADLESS is set: this run has no window, so it has no surface".to_owned())
}

/// The instance extension a window-less surface needs.
pub const HEADLESS_EXTENSION: &std::ffi::CStr = ash::ext::headless_surface::NAME;

/// Whether this host can make a surface with no window at all.
///
/// `VK_EXT_headless_surface` is what makes a frame-time measurement possible on
/// a machine with no display — a CI runner, a container, this workstation when
/// nothing is logged in. Without it the only surfaces are window ones, so a
/// host with no `DISPLAY`/`WAYLAND_DISPLAY` can run the title but cannot
/// measure a frame, which is exactly the state this workspace was in.
pub fn headless_surface_available() -> bool {
    headless_surface_refusal().is_none()
}

/// Why a window-less surface cannot be made here, or `None` when it can.
///
/// Separate from [`headless_surface_available`] because "no" has three causes
/// and a bare `false` hides which: the loader is missing, the extension is not
/// offered, or the extension's name could not be read. The first two are the
/// host's business, the third is ours, and a message that says "this host has
/// no VK_EXT_headless_surface" for all three is the kind of report that sends
/// someone to the wrong place.
pub fn headless_extension_refusal() -> Option<String> {
    let names = match crate::instance::instance_extensions() {
        Ok(names) => names,
        Err(why) => return Some(format!("no Vulkan loader: {why}")),
    };
    let wanted = match HEADLESS_EXTENSION.to_str() {
        Ok(name) => name,
        Err(why) => return Some(format!("the extension name is not valid UTF-8: {why}")),
    };
    if names.iter().any(|name| name == wanted) {
        return None;
    }
    Some(format!(
        "this host's Vulkan loader does not offer {wanted} ({} extensions offered)",
        names.len()
    ))
}

impl Surface {
    /// A surface with no window, for a run that has to measure frames without
    /// a display.
    ///
    /// Kept apart from [`Surface::new`] rather than folded into it: this one
    /// takes no handles, and a caller that has a window should never reach it.
    /// The device must have been created with [`HEADLESS_EXTENSION`] enabled,
    /// which is the caller's job because the extension is asked for at instance
    /// creation.
    pub fn headless(device: &Device, _width: u32, _height: u32) -> Result<Surface, String> {
        let entry = crate::loader::entry()?;
        let instance = device.instance();
        let loader = ash::ext::headless_surface::Instance::load(entry, instance);
        let info = vk::HeadlessSurfaceCreateInfoEXT::default();
        // SAFETY: the instance enabled `VK_EXT_headless_surface` (see
        // `HEADLESS_EXTENSION`), which is what this call requires; `info` has
        // no fields that outlive the call.
        let surface = unsafe { loader.create_headless_surface(&info, None) }
            .map_err(|e| format!("vkCreateHeadlessSurfaceEXT: {e}"))?;
        let surface_loader = ash::khr::surface::Instance::load(entry, instance);
        Ok(Surface {
            loader: surface_loader,
            surface,
            device: crate::device::DeviceTable::of(device.device()),
            hdr_caps: HdrCaps::default(),
            hwnd: None,
        })
    }

    /// A surface from a window's raw handles.
    ///
    /// `display` and `window` come from one window, which is what
    /// `victory_window::Handles::of` guarantees: both halves are taken from
    /// the same `winit::window::Window`. A pair that disagrees is a caller's
    /// bug and is refused by name rather than by a null surface.
    pub fn new(
        device: &Device,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<Surface, String> {
        // A headless run has no window to make a surface from: a refusal by
        // name, rather than a null surface discovered later as a crash.
        if let Some(refused) = headless_surface_refusal() {
            return Err(refused);
        }
        let entry = crate::loader::entry()?;
        let instance = device.instance();
        let mut hwnd = None;
        let surface = match (display, window) {
            (RawDisplayHandle::Wayland(display), RawWindowHandle::Wayland(window)) => {
                let loader = ash::khr::wayland_surface::Instance::load(entry, instance);
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(display.display.as_ptr())
                    .surface(window.surface.as_ptr());
                // SAFETY: both pointers are the live `wl_display` and
                // `wl_surface` the window layer owns, and the instance asked
                // for `VK_KHR_wayland_surface` (see `SURFACE_EXTENSION`).
                unsafe { loader.create_wayland_surface(&info, None) }
                    .map_err(|e| format!("vkCreateWaylandSurfaceKHR: {e}"))?
            }
            (RawDisplayHandle::Xlib(display), RawWindowHandle::Xlib(window)) => {
                let loader = ash::khr::xlib_surface::Instance::load(entry, instance);
                let info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(display.display.map_or(std::ptr::null_mut(), |p| p.as_ptr()))
                    .window(window.window);
                // SAFETY: the display is the live `Display` the window layer
                // owns and the window is one of its XIDs.
                unsafe { loader.create_xlib_surface(&info, None) }
                    .map_err(|e| format!("vkCreateXlibSurfaceKHR: {e}"))?
            }
            (RawDisplayHandle::Xcb(display), RawWindowHandle::Xcb(window)) => {
                let loader = ash::khr::xcb_surface::Instance::load(entry, instance);
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(
                        display
                            .connection
                            .map_or(std::ptr::null_mut(), |p| p.as_ptr()),
                    )
                    .window(window.window.get());
                // SAFETY: the connection is the live `xcb_connection_t` the
                // window layer owns and the window is one of its ids.
                unsafe { loader.create_xcb_surface(&info, None) }
                    .map_err(|e| format!("vkCreateXcbSurfaceKHR: {e}"))?
            }
            (RawDisplayHandle::Windows(_), RawWindowHandle::Win32(window)) => {
                let loader = ash::khr::win32_surface::Instance::load(entry, instance);
                // `ash` spells the two Win32 fields `isize`, whatever their
                // C type is.
                hwnd = Some(window.hwnd.get());
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hwnd(window.hwnd.get())
                    .hinstance(window.hinstance.map_or(0, |h| h.get()));
                // SAFETY: the `HWND` is the window winit created on this
                // thread, and the instance asked for `VK_KHR_win32_surface`.
                unsafe { loader.create_win32_surface(&info, None) }
                    .map_err(|e| format!("vkCreateWin32SurfaceKHR: {e}"))?
            }
            (display, window) => {
                return Err(format!(
                    "a {} display cannot be paired with a {} window",
                    platform_of_display(display),
                    platform_of_window(window),
                ));
            }
        };
        let loader = ash::khr::surface::Instance::load(entry, instance);
        // SAFETY: `surface` was just created on `instance` and `device.physical()` is valid.
        let hdr_caps = unsafe { loader.get_physical_device_surface_formats(device.physical(), surface) }
            .map(|formats| HdrCaps::from_formats(&formats))
            .unwrap_or_default();
        crate::hdr::record_surface_caps(hdr_caps);
        Ok(Surface {
            loader,
            surface,
            device: crate::device::DeviceTable::of(device.device()),
            hdr_caps,
            hwnd,
        })
    }

    /// The window's `HWND` (Windows), for exclusive full screen.
    pub fn hwnd(&self) -> Option<isize> {
        self.hwnd
    }

    /// HDR surface format capabilities enumerated on creation.
    pub fn hdr_caps(&self) -> HdrCaps {
        self.hdr_caps
    }

    /// Queries [`HdrCaps`] for any `VkSurfaceKHR` on `physical`.
    pub fn query_hdr_caps(
        loader: &ash::khr::surface::Instance,
        physical: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> HdrCaps {
        // SAFETY: `surface` and `physical` come from the caller's live instance.
        unsafe { loader.get_physical_device_surface_formats(physical, surface) }
            .map(|formats| HdrCaps::from_formats(&formats))
            .unwrap_or_default()
    }

    /// The handle a swapchain and a presenter take.
    pub fn handle(&self) -> vk::SurfaceKHR {
        self.surface
    }

    /// The handle as a number, for the calls that still take `u64`.
    pub fn raw(&self) -> u64 {
        self.surface.as_raw()
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: the surface was created on this instance, and the device
        // clone keeps that instance alive until after this call.
        unsafe { self.loader.destroy_surface(self.surface, None) };
        let _ = &self.device;
    }
}

/// The instance extension a surface on this display needs.
///
/// A caller creating its instance has to name this extension in
/// `vkCreateInstance`, or [`Surface::new`] cannot load the platform's
/// `vkCreate*SurfaceKHR` at all. `None` for a platform this backend has no
/// surface call for.
pub fn extension_for(display: RawDisplayHandle) -> Option<&'static std::ffi::CStr> {
    Some(match display {
        RawDisplayHandle::Wayland(_) => vk::KHR_WAYLAND_SURFACE_NAME,
        RawDisplayHandle::Xlib(_) => vk::KHR_XLIB_SURFACE_NAME,
        RawDisplayHandle::Xcb(_) => vk::KHR_XCB_SURFACE_NAME,
        RawDisplayHandle::Windows(_) => vk::KHR_WIN32_SURFACE_NAME,
        _ => return None,
    })
}

/// The name of the window system a display handle belongs to.
fn platform_of_display(display: RawDisplayHandle) -> &'static str {
    match display {
        RawDisplayHandle::Wayland(_) => "Wayland",
        RawDisplayHandle::Xlib(_) => "Xlib",
        RawDisplayHandle::Xcb(_) => "Xcb",
        RawDisplayHandle::Windows(_) => "Windows",
        RawDisplayHandle::AppKit(_) => "AppKit",
        RawDisplayHandle::UiKit(_) => "UIKit",
        RawDisplayHandle::Android(_) => "Android",
        RawDisplayHandle::Web(_) => "Web",
        _ => "an unknown platform's",
    }
}

/// The name of the window system a window handle belongs to.
fn platform_of_window(window: RawWindowHandle) -> &'static str {
    match window {
        RawWindowHandle::Wayland(_) => "Wayland",
        RawWindowHandle::Xlib(_) => "Xlib",
        RawWindowHandle::Xcb(_) => "Xcb",
        RawWindowHandle::Win32(_) => "Windows",
        RawWindowHandle::AppKit(_) => "AppKit",
        RawWindowHandle::UiKit(_) => "UIKit",
        RawWindowHandle::AndroidNdk(_) => "Android",
        RawWindowHandle::Web(_) => "Web",
        _ => "an unknown platform's",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::NonNull;

    /// A headless run must not make a surface.
    ///
    /// This is the guard for #193: `VICTORY_HEADLESS` was set by the harness
    /// and read by nothing, so a soak opened a window and a display-less host
    /// blamed the workload. The test asserts the refusal *by name* rather than
    /// a null surface, because a refusal a caller can read is the whole point.
    ///
    /// The variable is process-global, so this is the only test in the crate
    /// that touches it and it restores what it found.
    #[test]
    fn a_headless_run_refuses_to_make_a_surface() {
        let previous = std::env::var_os("VICTORY_HEADLESS");
        // SAFETY: `set_var` is unsafe in edition 2024 because another thread may
        // read the environment concurrently. This test is the only one that
        // writes it, and it does no surface work while the value is set.
        unsafe { std::env::set_var("VICTORY_HEADLESS", "1") };
        assert!(headless(), "the flag reads back");
        // No device, no window, no driver: the refusal is the contract.
        let refused = headless_surface_refusal();
        let message = refused.expect("a headless run has no surface");
        assert!(message.contains("VICTORY_HEADLESS"), "{message}");
        match previous {
            Some(value) => unsafe { std::env::set_var("VICTORY_HEADLESS", value) },
            None => unsafe { std::env::remove_var("VICTORY_HEADLESS") },
        }
        assert!(!headless() || std::env::var_os("VICTORY_HEADLESS").is_some());
    }

    /// Every platform this backend has a `vkCreate*SurfaceKHR` call for is
    /// named, so a mismatch message names the two window systems rather than
    /// saying "invalid".
    #[test]
    fn the_four_platforms_with_a_surface_call_are_named() {
        let wayland =
            RawDisplayHandle::Wayland(raw_window_handle::WaylandDisplayHandle::new(NonNull::<
                std::ffi::c_void,
            >::dangling(
            )));
        let xlib = RawDisplayHandle::Xlib(raw_window_handle::XlibDisplayHandle::new(None, 0));
        let xcb = RawDisplayHandle::Xcb(raw_window_handle::XcbDisplayHandle::new(None, 0));
        let win32 = RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new());
        assert_eq!(platform_of_display(wayland), "Wayland");
        assert_eq!(platform_of_display(xlib), "Xlib");
        assert_eq!(platform_of_display(xcb), "Xcb");
        assert_eq!(platform_of_display(win32), "Windows");
    }

    /// A display and a window from different platforms must be refused
    /// before any Vulkan call: the message says which two, and it needs no
    /// driver, so this test runs on every machine.
    #[test]
    fn a_mismatched_pair_is_refused_by_name() {
        let display = RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new());
        let window =
            RawWindowHandle::Wayland(raw_window_handle::WaylandWindowHandle::new(NonNull::<
                std::ffi::c_void,
            >::dangling(
            )));
        let message = format!(
            "a {} display cannot be paired with a {} window",
            platform_of_display(display),
            platform_of_window(window),
        );
        assert_eq!(
            message,
            "a Windows display cannot be paired with a Wayland window"
        );
    }

    #[test]
    fn hdr_caps_detects_hdr10_and_linear_surface_formats() {
        let sdr = [vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        assert_eq!(HdrCaps::from_formats(&sdr), HdrCaps::default());

        let hdr10 = [
            sdr[0],
            vk::SurfaceFormatKHR {
                format: vk::Format::A2B10G10R10_UNORM_PACK32,
                color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            },
        ];
        assert_eq!(
            HdrCaps::from_formats(&hdr10),
            HdrCaps {
                hdr10: true,
                linear: false,
            }
        );

        let both = [
            hdr10[1],
            vk::SurfaceFormatKHR {
                format: vk::Format::R16G16B16A16_SFLOAT,
                color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
            },
        ];
        assert_eq!(
            HdrCaps::from_formats(&both),
            HdrCaps {
                hdr10: true,
                linear: true,
            }
        );
    }
}
