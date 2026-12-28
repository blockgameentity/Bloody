//! `VK_EXT_full_screen_exclusive` (Windows): the application-controlled
//! exclusive full screen that takes a swapchain out of the compositor.
//!
//! On Linux the compositor already scans a fullscreen surface out directly
//! (Wayland direct scan-out), so there is nothing to ask for. On Windows the
//! DWM composes a windowed or borderless swapchain unless the driver promotes
//! it to independent flip, and only exclusive full screen is guaranteed to
//! skip the compositor (lowest latency, a real mode switch). It costs alt-tab
//! speed and can lose the swapchain (`ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`
//! out of a present), so it is **off unless `VICTORY_FULLSCREEN_EXCLUSIVE`
//! asks**: `app` (or `1`, `on`) = application controlled, `allowed`, `default`,
//! `disallowed`. Unset or `off` = the swapchain says nothing and the driver
//! decides as it always did.
//!
//! [`parse`] and [`plan`] are pure (tested everywhere); the structs and the
//! acquire/release calls are portable too, only the monitor lookup is
//! `cfg(windows)`.

use std::ffi::c_void;

use ash::vk;

/// How a swapchain asks for exclusive full screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The driver decides (`VK_FULL_SCREEN_EXCLUSIVE_DEFAULT_EXT`).
    Default,
    /// The driver may pick it when the window covers a monitor.
    Allowed,
    /// Never: stay with the compositor even when the window is fullscreen.
    Disallowed,
    /// Only after [`acquire`], and until [`release`].
    ApplicationControlled,
}

impl Mode {
    fn raw(self) -> vk::FullScreenExclusiveEXT {
        match self {
            Mode::Default => vk::FullScreenExclusiveEXT::DEFAULT,
            Mode::Allowed => vk::FullScreenExclusiveEXT::ALLOWED,
            Mode::Disallowed => vk::FullScreenExclusiveEXT::DISALLOWED,
            Mode::ApplicationControlled => vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED,
        }
    }
}

/// What a swapchain is asked to do: the window's `HWND` (as the number
/// `raw-window-handle` gives) and the mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub hwnd: isize,
    pub mode: Mode,
}

/// `VICTORY_FULLSCREEN_EXCLUSIVE`'s value as a mode; `None` for unset, `off`,
/// `0` and anything unknown (an unknown word is not a reason to take the
/// display away from the compositor).
pub fn parse(value: Option<&str>) -> Option<Mode> {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("app" | "application" | "1" | "on" | "true") => Some(Mode::ApplicationControlled),
        Some("allowed") => Some(Mode::Allowed),
        Some("default") => Some(Mode::Default),
        Some("disallowed") => Some(Mode::Disallowed),
        _ => None,
    }
}

/// The request to make, from the switch, whether the device enabled the
/// extension, and the window's handle (`None` on a headless surface).
pub fn plan(asked: Option<&str>, device_has_extension: bool, hwnd: Option<isize>) -> Option<Request> {
    let mode = parse(asked)?;
    if !device_has_extension {
        return None;
    }
    Some(Request { hwnd: hwnd?, mode })
}

/// [`plan`] with the process environment.
pub fn plan_from_env(device_has_extension: bool, hwnd: Option<isize>) -> Option<Request> {
    plan(
        std::env::var("VICTORY_FULLSCREEN_EXCLUSIVE").ok().as_deref(),
        device_has_extension,
        hwnd,
    )
}

/// The create-info structs, linked into `VkSwapchainCreateInfoKHR`'s chain.
/// Keep it alive (and unmoved after [`Chain::link`]) until the create call returns.
pub(super) struct Chain {
    info: vk::SurfaceFullScreenExclusiveInfoEXT<'static>,
    win32: vk::SurfaceFullScreenExclusiveWin32InfoEXT<'static>,
    pub(super) mode: Mode,
}

impl Chain {
    /// `None` when the window's monitor cannot be found (not Windows, or a dead `HWND`).
    pub(super) fn new(request: Request) -> Option<Chain> {
        let monitor = monitor_of(request.hwnd)?;
        let win32 = vk::SurfaceFullScreenExclusiveWin32InfoEXT {
            hmonitor: monitor,
            ..Default::default()
        };
        let info = vk::SurfaceFullScreenExclusiveInfoEXT {
            full_screen_exclusive: request.mode.raw(),
            ..Default::default()
        };
        Some(Chain { info, win32, mode: request.mode })
    }

    /// Puts both structs in front of `next` and returns the new head.
    pub(super) fn link(&mut self, next: *const c_void) -> *const c_void {
        self.win32.p_next = next;
        self.info.p_next = std::ptr::from_mut(&mut self.win32).cast::<c_void>();
        std::ptr::from_ref(&self.info).cast::<c_void>()
    }
}

/// The `HMONITOR` the window is mostly on.
#[cfg(windows)]
fn monitor_of(hwnd: isize) -> Option<vk::HMONITOR> {
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    // SAFETY: `MonitorFromWindow` only reads the handle value; a stale `HWND`
    // gets the nearest monitor, which is what `DEFAULTTONEAREST` is for.
    let monitor = unsafe { MonitorFromWindow(hwnd as *mut c_void, MONITOR_DEFAULTTONEAREST) };
    (!monitor.is_null()).then_some(monitor as vk::HMONITOR)
}

#[cfg(not(windows))]
fn monitor_of(_hwnd: isize) -> Option<vk::HMONITOR> {
    None
}

/// `vkAcquireFullScreenExclusiveModeEXT`. `true` when the swapchain now owns
/// the display; a refusal (another window is exclusive, the window is not
/// foreground) is logged and the swapchain keeps working through the compositor.
pub(super) fn acquire(instance: &ash::Instance, device: &ash::Device, swapchain: vk::SwapchainKHR) -> bool {
    let ext = ash::ext::full_screen_exclusive::Device::load(instance, device);
    // SAFETY: the swapchain was created with application-controlled exclusive
    // full screen on this device, which enabled the extension.
    match unsafe { ext.acquire_full_screen_exclusive_mode(swapchain) } {
        Ok(()) => {
            tracing::info!("exclusive full screen acquired");
            true
        }
        Err(e) => {
            tracing::warn!("vkAcquireFullScreenExclusiveModeEXT: {e}; staying on the compositor");
            false
        }
    }
}

/// `vkReleaseFullScreenExclusiveModeEXT`, best effort before the swapchain dies.
pub(super) fn release(instance: &ash::Instance, device: &ash::Device, swapchain: vk::SwapchainKHR) {
    let ext = ash::ext::full_screen_exclusive::Device::load(instance, device);
    // SAFETY: a swapchain this process acquired exclusive mode on.
    let _ = unsafe { ext.release_full_screen_exclusive_mode(swapchain) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_it_names_a_mode() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("banana")), None, "an unknown word never takes the display");
        assert_eq!(parse(Some("APP")), Some(Mode::ApplicationControlled));
        assert_eq!(parse(Some("1")), Some(Mode::ApplicationControlled));
        assert_eq!(parse(Some("allowed")), Some(Mode::Allowed));
        assert_eq!(parse(Some("disallowed")), Some(Mode::Disallowed));
        assert_eq!(parse(Some(" default ")), Some(Mode::Default));
    }

    #[test]
    fn a_request_needs_the_extension_and_a_window() {
        assert_eq!(plan(Some("app"), false, Some(7)), None, "no extension on the device");
        assert_eq!(plan(Some("app"), true, None), None, "a headless surface has no window");
        assert_eq!(plan(None, true, Some(7)), None, "not asked");
        assert_eq!(
            plan(Some("app"), true, Some(7)),
            Some(Request { hwnd: 7, mode: Mode::ApplicationControlled })
        );
    }

    #[test]
    fn the_raw_modes_are_the_vulkan_ones() {
        assert_eq!(Mode::ApplicationControlled.raw(), vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED);
        assert_eq!(Mode::Disallowed.raw(), vk::FullScreenExclusiveEXT::DISALLOWED);
    }

    #[cfg(not(windows))]
    #[test]
    fn off_windows_there_is_no_monitor_so_no_chain() {
        assert!(Chain::new(Request { hwnd: 1, mode: Mode::Allowed }).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn a_window_handle_of_zero_still_finds_the_nearest_monitor() {
        let chain = Chain::new(Request { hwnd: 0, mode: Mode::ApplicationControlled });
        // Headless CI sessions may have no monitor at all; when there is one the chain links both structs.
        if let Some(mut chain) = chain {
            let head = chain.link(std::ptr::null());
            assert!(!head.is_null());
            assert_eq!(chain.info.full_screen_exclusive, vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED);
        }
    }
}
