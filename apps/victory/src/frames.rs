//! A window, a surface, and frames: the smallest path from "the title runs" to
//! "there is a picture", and the thing `--for 60` measures.
//!
//! Nothing in the workspace did this before: `victory-window` existed and was
//! imported by nobody, `victory-vulkan`'s [`Presenter`] took a `surface: u64`
//! that no code produced, and `apps/victory` did not depend on the window
//! crate at all. So `victory-soak --for 60 -- victory run <title>` could not
//! produce a frame on any host, whatever the title did.
//!
//! `VICTORY_HEADLESS` is honoured here and in [`victory_vulkan::surface`]:
//! a headless run has no window, so it never reaches `Presenter::open`.

use std::time::Instant;

use victory_vulkan::surface::{Surface, headless, headless_surface_refusal};
use victory_vulkan::{Device, Presenter};
use victory_window::{ApplicationHandler, EventLoop};

/// What a run of the frame loop saw, for the caller to report.
#[derive(Debug, Clone, Copy, Default)]
pub struct Frames {
    /// Frames actually presented.
    pub presented: u64,
    /// How long the loop ran.
    pub ran: std::time::Duration,
    /// The size the swapchain was built at.
    pub size: (u32, u32),
}

impl Frames {
    /// Frames per second, or zero when nothing was presented.
    #[must_use]
    pub fn per_second(&self) -> f64 {
        let seconds = self.ran.as_secs_f64();
        if seconds <= 0.0 {
            return 0.0;
        }
        self.presented as f64 / seconds
    }
}

/// Presents frames into a window for `for_seconds`, or says why it could not.
///
/// A headless run is refused by name rather than by a null surface, which is
/// the contract `victory_vulkan::surface` owns; this function adds the window
/// side of it.
pub fn present_for(for_seconds: f64, clear: [f32; 4]) -> Result<Frames, String> {
    if let Some(refused) = headless_surface_refusal() {
        return Err(refused);
    }
    if headless() {
        return Err("VICTORY_HEADLESS is set: no window, so no frames".to_owned());
    }
    let event_loop = EventLoop::new().map_err(|e| format!("the event loop would not open: {e}"))?;
    let mut run = Run {
        for_seconds,
        clear,
        frames: Frames::default(),
        presenter: None,
        began: None,
        window: None,
    };
    victory_window::run(event_loop, &mut run)
        .map_err(|e| format!("the event loop stopped: {e}"))?;
    if let Some(presenter) = run.presenter.as_mut() {
        let size = presenter.size();
        presenter.stats.flush(size);
        print!("present stats  {}", presenter.stats.json(size));
    }
    Ok(run.frames)
}

/// Presents frames with no window and no display, when the host can.
///
/// This is the path that makes a frame-time measurement possible on a CI
/// runner or a workstation nobody is logged into. `VK_EXT_headless_surface`
/// gives a real swapchain with no compositor behind it, so the timing is the
/// driver's and ours — the same work a window would ask for, minus the present
/// to a screen (which is the part a headless host cannot do anyway).
///
/// The loop is a plain one on purpose: no event loop, because there are no
/// events. What it measures is the cost of a frame, which is the number
/// `frame-time` names.
pub fn present_headless(
    for_seconds: f64,
    clear: [f32; 4],
    size: (u32, u32),
) -> Result<Frames, String> {
    if let Some(refused) = victory_vulkan::surface::headless_surface_refusal() {
        return Err(format!(
            "cannot measure a frame without a display: {refused}"
        ));
    }
    let device = victory_vulkan::create(
        c"victory frames",
        &[
            victory_vulkan::SURFACE_EXTENSION,
            victory_vulkan::surface::HEADLESS_EXTENSION,
        ],
    )?
    .ok_or_else(|| "no Vulkan device on this host".to_owned())?;
    let surface = Surface::headless(&device, size.0, size.1)?;
    let mut presenter =
        Presenter::open_window(std::sync::Arc::new(device), surface, size.0, size.1)?;
    let began = Instant::now();
    let mut frames = Frames {
        presented: 0,
        ran: std::time::Duration::ZERO,
        size,
    };
    loop {
        presenter.frame(clear)?;
        frames.presented += 1;
        frames.ran = began.elapsed();
        if frames.ran.as_secs_f64() >= for_seconds {
            break;
        }
    }
    Ok(frames)
}

/// The handler the event loop drives: it makes the surface on the first
/// `resumed`, then presents until its own clock runs out.
struct Run {
    for_seconds: f64,
    clear: [f32; 4],
    frames: Frames,
    presenter: Option<Presenter>,
    began: Option<Instant>,
    /// Kept for the run: a dropped winit window is a destroyed one, which is
    /// what this loop did before (it opened and closed inside `resumed`, and
    /// no redraw was ever requested).
    window: Option<victory_window::Window>,
}

impl ApplicationHandler for Run {
    fn resumed(&mut self, event_loop: &victory_window::ActiveEventLoop) {
        // The window is made here rather than in `new`: on Wayland a window's
        // surface only exists once the compositor has resumed the app, which is
        // exactly what `Handles::of` refuses to guess at.
        let window = match event_loop.create_window(
            victory_window::Window::default_attributes()
                .with_title("victory frames")
                .with_inner_size(victory_window::LogicalSize::new(1280.0, 720.0)),
        ) {
            Ok(window) => window,
            Err(why) => {
                eprintln!("no window: {why}");
                event_loop.exit();
                return;
            }
        };
        let handles: victory_window::Handles = match victory_window::Handles::of(&window) {
            Ok(handles) => handles,
            Err(why) => {
                eprintln!("the window has no platform handles: {why}");
                event_loop.exit();
                return;
            }
        };
        // A device is made against the instance this run asks for; `create`
        // answers `Ok(None)` on a machine with no driver rather than lying
        // about it, so the absence is reported by name.
        let device = match victory_vulkan::create(c"victory frames", &[c"VK_KHR_surface"]) {
            Ok(Some(device)) => device,
            Ok(None) => {
                eprintln!("no Vulkan device on this host: no frames");
                event_loop.exit();
                return;
            }
            Err(why) => {
                eprintln!("no Vulkan device: {why}");
                event_loop.exit();
                return;
            }
        };
        let device = std::sync::Arc::new(device);
        let created = Surface::new(&device, handles.display, handles.window).and_then(|surface| {
            Presenter::open_window(device, surface, handles.size.0, handles.size.1)
        });
        match created {
            Ok(presenter) => {
                self.frames.size = handles.size;
                self.began = Some(Instant::now());
                self.presenter = Some(presenter);
                window.request_redraw();
                self.window = Some(window);
            }
            Err(why) => {
                eprintln!("no surface or swapchain: {why}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &victory_window::ActiveEventLoop,
        _id: victory_window::WindowId,
        event: victory_window::WindowEvent,
    ) {
        use victory_window::WindowEvent;
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(presenter) = self.presenter.as_mut()
                    && let Err(why) = presenter.resize(size.width, size.height)
                {
                    eprintln!("resize failed: {why}");
                    event_loop.exit();
                }
            }
            WindowEvent::RedrawRequested => {
                let Some(presenter) = self.presenter.as_mut() else {
                    return;
                };
                match presenter.frame(self.clear) {
                    Ok(_) => self.frames.presented += 1,
                    Err(why) => {
                        eprintln!("a frame failed: {why}");
                        event_loop.exit();
                    }
                }
                let began = self.began.unwrap_or_else(Instant::now);
                self.frames.ran = began.elapsed();
                if self.frames.ran.as_secs_f64() >= self.for_seconds {
                    event_loop.exit();
                } else if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}
