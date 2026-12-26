//! The window, and nothing else.
//!
//! [`progress`] is the one thing built on it: a small window whose title says
//! what a long first-boot task is doing, for a desktop with no terminal.
//!
//! Decision 0006: the host window is `winit`'s, and `winit` is not allowed
//! to have an opinion about graphics. Nothing here mentions Vulkan. A
//! window's job is to exist, report its size and its close button, and hand
//! back the platform handles (`wl_display`/`wl_surface`, `xcb_connection`/
//! `xcb_window`, `HWND`/`HINSTANCE`) as typed `raw-window-handle` values.
//!
//! Turning those into a `VkSurfaceKHR` is `victory-vulkan`'s
//! [`victory_vulkan::surface`] — one call per platform, on the handles this
//! crate produces — so the two halves can be built and tested apart: this
//! crate's tests need no driver, and the driver's need no window.
//!
//! `winit` is built with `wayland-dlopen` and `x11-dlopen` (decision 0006),
//! so a machine with neither library's development files still builds and
//! tests this crate; opening a window there is what needs the library.
//!
//! The shape is `winit`'s own, deliberately unabstracted: an
//! [`ApplicationHandler`] and a [`winit::event_loop::EventLoop`], because
//! wrapping an event loop in our own traits buys nothing a caller cannot get
//! by matching on `WindowEvent`. [`Window::open`] is the convenience for a
//! caller that wants a window and has no events of its own to handle.

use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

/// The handles a `VkSurfaceKHR` is created from, and the size it starts at.
///
/// Everything a host needs to make a surface is here, in a shape that does
/// not name a graphics API.
#[derive(Clone, Copy, Debug)]
pub struct Handles {
    /// The platform display: `wl_display`, `xcb_connection_t` or `HWND`.
    pub display: RawDisplayHandle,
    /// The platform window: `wl_surface`, `xcb_window_t` or `HWND`.
    pub window: RawWindowHandle,
    /// The size the surface should start at.
    pub size: (u32, u32),
}

impl Handles {
    /// The handles and size of `window`.
    ///
    /// A window winit has not mapped yet has no surface: it answers `Err`
    /// rather than a null handle, so a caller can wait for the first
    /// `Resized` event instead of creating a surface that dies.
    pub fn of(window: &winit::window::Window) -> Result<Handles, String> {
        let window_handle = window
            .window_handle()
            .map_err(|e| format!("this window has no platform handle: {e}"))?
            .as_raw();
        let display_handle = window
            .display_handle()
            .map_err(|e| format!("this display has no platform handle: {e}"))?
            .as_raw();
        let size = window.inner_size();
        Ok(Handles {
            display: display_handle,
            window: window_handle,
            size: (size.width, size.height),
        })
    }
}

mod fit;
pub mod keys;
pub mod progress;
pub mod title;

/// The event loop, with nothing of ours on top of it.
pub use winit::event_loop::EventLoop;

pub use winit::application::ApplicationHandler;
pub use winit::dpi::LogicalSize;
/// The traits an [`ApplicationHandler`](winit::application::ApplicationHandler)
/// implementation needs, re-exported so a caller does not depend on `winit`.
///
/// The event loop's own argument types are re-exported too, for the same
/// reason: an `ApplicationHandler` implementation has to name
/// `ActiveEventLoop`, `WindowId` and `WindowEvent` in its signatures, so a
/// caller that had to depend on `winit` for three type names would defeat the
/// point of this crate. `apps/victory` is the caller that made that concrete —
/// adding `winit` to it would have leaked the windowing library into the
/// command-line front end to write one file.
pub use winit::event::{KeyEvent, WindowEvent};
pub use winit::event_loop::ActiveEventLoop;
pub use winit::window::{Window, WindowId};

/// Whether the process is running headless (`VICTORY_HEADLESS` set and not `"0"`).
///
/// Set by `victory-soak` so soak runs skip window creation on machines without a display.
pub fn headless() -> bool {
    std::env::var_os("VICTORY_HEADLESS").is_some_and(|v| v != "0")
}

/// The event loop's entry point: runs `handler` until the loop exits.
pub fn run<H>(event_loop: EventLoop<()>, mut handler: H) -> Result<(), winit::error::EventLoopError>
where
    H: ApplicationHandler,
{
    event_loop.run_app(&mut handler)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The re-exports are the point of the module: if they moved, a caller
    /// that names only this crate stops building.
    #[test]
    fn the_loop_types_are_the_ones_a_caller_uses() {
        fn takes_handler<T: ApplicationHandler>() {}
        takes_handler::<Idle>();
        let _ = EventLoop::<()>::with_user_event;
    }

    struct Idle;

    impl ApplicationHandler for Idle {
        fn resumed(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {}
        fn window_event(
            &mut self,
            _event_loop: &winit::event_loop::ActiveEventLoop,
            _id: winit::window::WindowId,
            _event: winit::event::WindowEvent,
        ) {
        }
    }
}
