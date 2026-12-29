//! The title's window: opened on the main thread, shared with the thread that
//! presents into it.
//!
//! winit wants its event loop on the main thread and the title runs on its own
//! threads, so [`host`] runs the loop here and the title's whole run (`body`)
//! on a thread it starts. What the title's threads need from the window is in
//! [`Shared`]: the platform handles to make a surface from, the current size,
//! whether the window was closed. Nothing here names Vulkan (decision 0006).
//!
//! The window outlives every use of its handles: it is owned by the event
//! loop's handler, which lives until [`host`] returns, and `host` returns only
//! after the body has finished or the window was closed.

use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use parking_lot::Mutex;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{Window, WindowId};

use crate::Handles;

/// The window as the title's threads see it.
#[derive(Default)]
pub struct Shared {
    handles: Mutex<Option<Wrapped>>,
    /// Client size in pixels, `width << 32 | height`.
    size: AtomicU64,
    /// Bumped on every `Resized`: a presenter notices a change without
    /// comparing sizes.
    generation: AtomicU64,
    closed: AtomicBool,
    focused: AtomicBool,
    /// The physical keys held down while the window has focus.
    keys: Mutex<Vec<KeyCode>>,
    /// Latest pointer position in physical pixels inside the client area.
    cursor: Mutex<Option<(f32, f32)>>,
    /// Most recent unconsumed left mouse click in physical pixels.
    pending_click: Mutex<Option<(f32, f32)>>,
    /// Mouse wheel notches since the last [`Shared::take_scroll`] (up is positive).
    scroll: AtomicI32,
    /// Accumulated raw relative mouse motion (`dx`, `dy` * 1e6) for Reflex 2 Frame Warp.
    motion_x_micro: AtomicI64,
    motion_y_micro: AtomicI64,
    /// Whether the first key press was said in the log.
    heard: AtomicBool,
}

use crate::keys::{KeyCode, scan_and_vk};

/// [`Handles`] holds raw pointers (`wl_display`, `wl_surface`), which are not
/// `Send`. They are plain addresses of objects owned by the window, which stays
/// alive for the whole run ([`host`]), and Vulkan's WSI is what uses them from
/// another thread, as it is designed to.
struct Wrapped(Handles);
// SAFETY: see `Wrapped`.
unsafe impl Send for Wrapped {}

impl Shared {
    /// The handles to make a surface from, once the window exists.
    pub fn handles(&self) -> Option<Handles> {
        self.handles.lock().as_ref().map(|w| w.0)
    }

    /// The client area in pixels (zero while minimised).
    pub fn size(&self) -> (u32, u32) {
        let packed = self.size.load(Acquire);
        ((packed >> 32) as u32, packed as u32)
    }

    /// A counter that changes whenever the size does.
    pub fn generation(&self) -> u64 {
        self.generation.load(Acquire)
    }

    /// Whether the window's close button was pressed.
    pub fn closed(&self) -> bool {
        self.closed.load(Acquire)
    }

    /// Whether the window has keyboard focus.
    pub fn focused(&self) -> bool {
        self.focused.load(Acquire)
    }

    /// Atomically drains raw relative mouse motion `(dx, dy)` accumulated while
    /// the window had focus (for NVIDIA Reflex 2 Frame Warp late input sampling).
    pub fn take_mouse_motion(&self) -> (f64, f64) {
        let x = self.motion_x_micro.swap(0, Relaxed);
        let y = self.motion_y_micro.swap(0, Relaxed);
        (x as f64 / 1_000_000.0, y as f64 / 1_000_000.0)
    }

    /// The keys held now as `(scan code, virtual key)`, for the title'"'"'s keyboard
    /// device and its stand-in pad ([`crate::keys`]). Empty without focus.
    pub fn held_keys(&self) -> Vec<(u32, u8)> {
        if !self.focused() {
            return Vec::new();
        }
        self.keys
            .lock()
            .iter()
            .filter_map(|code| scan_and_vk(*code))
            .collect()
    }

    /// Latest cursor position in physical pixels, if known while focused.
    pub fn cursor_position(&self) -> Option<(f32, f32)> {
        if !self.focused() {
            return None;
        }
        *self.cursor.lock()
    }

    /// Takes the most recent left-button click position in physical pixels, if any.
    pub fn take_left_click(&self) -> Option<(f32, f32)> {
        self.pending_click.lock().take()
    }

    /// Takes the mouse wheel notches turned since the last call (up is positive).
    pub fn take_scroll(&self) -> i32 {
        self.scroll.swap(0, AcqRel)
    }

    /// A key went down or up. A key that has no entry in [`crate::keys`] is
    /// still tracked (it may be one a later table carries) but never read.
    fn key(&self, code: KeyCode, down: bool) {
        let mut keys = self.keys.lock();
        let at = keys.iter().position(|k| *k == code);
        match (down, at) {
            (true, None) => {
                keys.push(code);
                if !self.heard.swap(true, Release) {
                    tracing::info!(key = ?code, mapped = scan_and_vk(code).is_some(), "first keyboard input");
                }
            }
            (false, Some(at)) => {
                keys.remove(at);
            }
            _ => {}
        }
    }

    fn set_size(&self, width: u32, height: u32) {
        self.size
            .store(u64::from(width) << 32 | u64::from(height), Release);
        self.generation.fetch_add(1, Release);
    }
}

static SHARED: std::sync::OnceLock<Shared> = std::sync::OnceLock::new();

/// The process's window state. Empty until [`host`] has opened the window.
pub fn shared() -> &'static Shared {
    SHARED.get_or_init(Shared::default)
}

/// What [`host`] needs to open the window.
#[derive(Clone, Debug)]
pub struct Options {
    pub title: String,
    /// The first client size, in logical pixels.
    pub size: (f64, f64),
    /// The title's output size in pixels (`VICTORY_OUTPUT`): the window opens at
    /// it, scaled down to fit the monitor, instead of at `size`.
    pub output: Option<(u32, u32)>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            title: "VIctory".to_owned(),
            size: (1280.0, 720.0),
            output: None,
        }
    }
}

/// How a hosted run ended.
#[derive(Debug)]
pub enum Outcome<R> {
    /// The body returned.
    Finished(R),
    /// The window was closed first; the body is still running and is left to
    /// the process's exit.
    Closed,
}

/// The loop's own event: the body is done.
#[derive(Debug)]
struct Done;

struct App {
    options: Options,
    window: Option<Window>,
    /// `VICTORY_WINDOW_RESIZE`: the sizes to ask the window for, and when.
    resizes: Vec<(std::time::Duration, (u32, u32))>,
    opened: Option<std::time::Instant>,
    failed: Option<String>,
}

impl ApplicationHandler<Done> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (width, height) = match self.options.output {
            Some(output) => output_size(event_loop, output),
            None => self.options.size,
        };
        let attributes = Window::default_attributes()
            .with_title(self.options.title.clone())
            .with_inner_size(LogicalSize::new(width, height));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => window,
            Err(why) => {
                self.failed = Some(format!("no window: {why}"));
                event_loop.exit();
                return;
            }
        };
        match Handles::of(&window) {
            Ok(handles) => {
                let shared = shared();
                shared.set_size(handles.size.0, handles.size.1);
                *shared.handles.lock() = Some(Wrapped(handles));
                tracing::info!(
                    width = handles.size.0,
                    height = handles.size.1,
                    "the title's window is open"
                );
            }
            Err(why) => {
                self.failed = Some(format!("the window has no platform handles: {why}"));
                event_loop.exit();
                return;
            }
        }
        self.opened = Some(std::time::Instant::now());
        self.window = Some(window);
        // No event need follow `resumed`, so the first wake-up for the resize
        // script is set here rather than left to `about_to_wait`.
        self.about_to_wait(event_loop);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let (Some(window), Some(opened)) = (&self.window, self.opened) else {
            return;
        };
        while let Some(&(at, (width, height))) = self.resizes.first() {
            if opened.elapsed() < at {
                event_loop.set_control_flow(ControlFlow::WaitUntil(opened + at));
                return;
            }
            self.resizes.remove(0);
            tracing::info!(
                width,
                height,
                "asking the window for a new size (VICTORY_WINDOW_RESIZE)"
            );
            // Some platforms (Wayland) answer with the size they applied and
            // send no `Resized` for it; others answer `None` and send one.
            if let Some(applied) = window.request_inner_size(PhysicalSize::new(width, height)) {
                shared().set_size(applied.width, applied.height);
            }
        }
        event_loop.set_control_flow(ControlFlow::Wait);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let shared = shared();
        match event {
            WindowEvent::CloseRequested => {
                shared.closed.store(true, Release);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                shared.set_size(size.width, size.height);
                tracing::debug!(
                    width = size.width,
                    height = size.height,
                    "the title's window was resized"
                );
            }
            WindowEvent::Focused(focused) => {
                shared.focused.store(focused, Release);
                // A key released while another window had focus never reports
                // here: forget them all, or it stays pressed.
                if !focused {
                    shared.keys.lock().clear();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && !event.repeat
                {
                    shared.key(code, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                *shared.cursor.lock() = Some((position.x as f32, position.y as f32));
            }
            WindowEvent::MouseWheel { delta, .. } if shared.focused() => {
                let notches = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                shared.scroll.fetch_add(notches.round() as i32, AcqRel);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } if shared.focused() => {
                if let Some(pos) = *shared.cursor.lock() {
                    *shared.pending_click.lock() = Some(pos);
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let shared = shared();
            if shared.focused() && dx.is_finite() && dy.is_finite() {
                let mx = (dx.clamp(-4096.0, 4096.0) * 1_000_000.0).round() as i64;
                let my = (dy.clamp(-4096.0, 4096.0) * 1_000_000.0).round() as i64;
                shared.motion_x_micro.fetch_add(mx, Relaxed);
                shared.motion_y_micro.fetch_add(my, Relaxed);
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, _event: Done) {
        event_loop.exit();
    }
}

/// The first client size, in logical pixels, for a title that renders at `output`.
fn output_size(event_loop: &ActiveEventLoop, output: (u32, u32)) -> (f64, f64) {
    let facts = |m: winit::monitor::MonitorHandle| ((m.size().width, m.size().height), m.scale_factor());
    let monitor = event_loop
        .primary_monitor()
        .map(facts)
        .or_else(|| crate::fit::best(output, event_loop.available_monitors().map(facts)));
    let (size, scale) = monitor.unwrap_or(((0, 0), 1.0));
    let (width, height) = crate::fit::fit(output, size);
    tracing::info!(?output, monitor = ?size, scale, width, height, "the window takes the output's aspect");
    (f64::from(width) / scale, f64::from(height) / scale)
}

/// Opens the window on this thread (which must be the process's main thread),
/// runs `body` on another, and returns when the body finishes or the window
/// is closed.
///
/// `Err` when there is no display to open a window on, or the window could not
/// be made: the caller says so and falls back to a headless run rather than
/// guessing.
pub fn host<R: Send + 'static>(
    options: Options,
    body: impl FnOnce() -> R + Send + 'static,
) -> Result<Outcome<R>, String> {
    let event_loop = EventLoop::<Done>::with_user_event()
        .build()
        .map_err(|e| format!("the event loop would not open: {e}"))?;
    let proxy = event_loop.create_proxy();
    let result = std::sync::Arc::new(Mutex::new(None));
    let slot = std::sync::Arc::clone(&result);
    // The body's thread starts once the window exists: a title that asks for
    // its surface in its first frame must find the handles there. The loop
    // runs `resumed` first; the thread is started from `about_to_wait`-free
    // code by waiting on the handles here, so the body starts after.
    let started = std::sync::Arc::new(AtomicBool::new(false));
    let waiter = std::sync::Arc::clone(&started);
    let spawner = std::thread::Builder::new()
        .name("title-host".into())
        .spawn(move || {
            // Wait for the window (at most a few seconds; a failure to open it
            // ends the loop, and `started` stays false, so the body never runs).
            let waited = std::time::Instant::now();
            while shared().handles().is_none() && waited.elapsed().as_secs() < 10 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if shared().handles().is_none() {
                return;
            }
            waiter.store(true, Release);
            *slot.lock() = Some(body());
            let _ = proxy.send_event(Done);
        })
        .map_err(|e| format!("cannot start the title's thread: {e}"))?;
    let mut app = App {
        options,
        window: None,
        resizes: resize_script(),
        opened: None,
        failed: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("the event loop stopped: {e}"))?;
    if let Some(why) = app.failed {
        return Err(why);
    }
    if let Some(value) = result.lock().take() {
        let _ = spawner.join();
        return Ok(Outcome::Finished(value));
    }
    if !started.load(Acquire) {
        return Err("the window never opened".to_owned());
    }
    Ok(Outcome::Closed)
}

/// `VICTORY_WINDOW_RESIZE=<seconds>:<w>x<h>,...`: a script of window sizes, from
/// the moment the window opens. A resize needs a hand on the window or a
/// compositor that answers one; this is the hand a soak has. Entries that do
/// not parse are skipped.
pub fn parse_resizes(text: &str) -> Vec<(std::time::Duration, (u32, u32))> {
    let mut out: Vec<_> = text
        .split(',')
        .filter_map(|entry| {
            let (at, size) = entry.trim().split_once(':')?;
            let (w, h) = size.split_once('x')?;
            let at: f64 = at.trim().parse().ok()?;
            Some((
                std::time::Duration::try_from_secs_f64(at).ok()?,
                (w.trim().parse().ok()?, h.trim().parse().ok()?),
            ))
        })
        .collect();
    out.sort_by_key(|(at, _)| *at);
    out
}

fn resize_script() -> Vec<(std::time::Duration, (u32, u32))> {
    std::env::var("VICTORY_WINDOW_RESIZE")
        .map(|t| parse_resizes(&t))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_keys_follow_presses_and_are_empty_without_focus() {
        let shared = Shared::default();
        shared.key(KeyCode::KeyW, true);
        shared.key(KeyCode::Enter, true);
        // No focus yet: the title sees no keys, as on a window that is behind.
        assert!(shared.held_keys().is_empty());
        shared.focused.store(true, Release);
        assert_eq!(shared.held_keys(), vec![(0x11, b'W'), (0x1C, 0x0D)]);
        // A repeat of a held key is one key; a release removes it.
        shared.key(KeyCode::KeyW, true);
        shared.key(KeyCode::KeyW, false);
        assert_eq!(shared.held_keys(), vec![(0x1C, 0x0D)]);
        // A key the table does not carry is tracked but never read.
        shared.key(KeyCode::F13, true);
        assert_eq!(shared.held_keys().len(), 1);
    }

    #[test]
    fn a_resize_script_parses_in_time_order() {
        let script = parse_resizes("10:800x600, 2.5:1600x900,bad,3:x");
        assert_eq!(
            script,
            vec![
                (std::time::Duration::from_millis(2500), (1600, 900)),
                (std::time::Duration::from_secs(10), (800, 600)),
            ]
        );
        assert!(parse_resizes("").is_empty());
    }
}
