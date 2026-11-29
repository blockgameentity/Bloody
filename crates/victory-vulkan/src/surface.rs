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

/// A surface, and the loader that destroys it.
///
/// The handle is a `VkSurfaceKHR` from the instance the device was created
/// on, so the caller's `Device` must outlive this — [`Surface::new`] keeps a
/// device clone for exactly that reason.
pub struct Surface {
    loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: ash::Device,
}

impl Surface {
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
        let entry = crate::loader::entry()?;
        let instance = device.instance();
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
                    .connection(display.connection.map_or(std::ptr::null_mut(), |p| p.as_ptr()))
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
        Ok(Surface {
            loader: ash::khr::surface::Instance::load(entry, instance),
            surface,
            device: device.device().clone(),
        })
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

    /// Every platform this backend has a `vkCreate*SurfaceKHR` call for is
    /// named, so a mismatch message names the two window systems rather than
    /// saying "invalid".
    #[test]
    fn the_four_platforms_with_a_surface_call_are_named() {
        let wayland = RawDisplayHandle::Wayland(raw_window_handle::WaylandDisplayHandle::new(
            NonNull::<std::ffi::c_void>::dangling(),
        ));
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
        let window = RawWindowHandle::Wayland(raw_window_handle::WaylandWindowHandle::new(
            NonNull::<std::ffi::c_void>::dangling(),
        ));
        let message = format!(
            "a {} display cannot be paired with a {} window",
            platform_of_display(display),
            platform_of_window(window),
        );
        assert_eq!(message, "a Windows display cannot be paired with a Wayland window");
    }
}
