//! `victory run` with a window: the title's frames shown in it.
//!
//! The title's `Present` has no swapchain (`victory_gpu::window`), so this is
//! the host side of it: a [`victory_gpu::window::Sink`] that makes a Vulkan
//! presenter on the window's surface the first time a frame arrives, and blits
//! every present into it. The window itself is `victory_window::title`'s, opened
//! on the main thread while the title runs on its own.

use std::sync::Arc;

use parking_lot::Mutex;
use victory_gpu::window::Sink;
use victory_vulkan::device::Device;
use victory_vulkan::presenter::{Presenter, Source};
use victory_vulkan::surface::Surface;
use victory_window::title;

/// Whether this run was asked to open a window: not under `VICTORY_HEADLESS`
/// (which `victory-soak` sets unless it is given `--window`).
pub fn requested() -> bool {
    !victory_window::headless()
}

/// Presents the title's frames into the title's window.
pub struct WindowSink {
    presenter: Mutex<Option<Presenter>>,
    /// Consecutive failures: a presenter that keeps failing is dropped and the
    /// run goes on without a picture rather than logging every frame.
    failures: std::sync::atomic::AtomicU32,
}

impl WindowSink {
    pub fn new() -> WindowSink {
        WindowSink { presenter: Mutex::new(None), failures: 0.into() }
    }

    fn open(device: &Arc<Device>) -> Result<Presenter, String> {
        let shared = title::shared();
        let handles = shared.handles().ok_or("the window is not open yet")?;
        let surface = Surface::new(device, handles.display, handles.window)?;
        let (width, height) = shared.size();
        let presenter = Presenter::open_window(Arc::clone(device), surface, width.max(1), height.max(1))?;
        tracing::info!(
            width,
            height,
            mode = %presenter.stats.mode,
            format = ?presenter.format().format,
            "the title's frames go to the window"
        );
        Ok(presenter)
    }
}

impl Sink for WindowSink {
    fn present(&self, device: &Arc<Device>, source: Source, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slot = self.presenter.lock();
        if slot.is_none() {
            match WindowSink::open(device) {
                Ok(presenter) => *slot = Some(presenter),
                Err(why) => {
                    // Before the window maps this is expected, a few frames at
                    // most; a refusal that lasts is worth one line.
                    if frame % 600 == 1 {
                        tracing::warn!(frame, %why, "no window to present into");
                    }
                    return;
                }
            }
        }
        let Some(presenter) = slot.as_mut() else {
            return;
        };
        match presenter.present_image(source, title::shared().size()) {
            Ok(_) => self.failures.store(0, Relaxed),
            Err(why) => {
                let failed = self.failures.fetch_add(1, Relaxed) + 1;
                if failed == 1 || failed % 600 == 0 {
                    tracing::warn!(frame, failed, %why, "a frame could not be presented to the window");
                }
            }
        }
    }
}

/// The title's thread, and what it returned.
pub type Main = std::thread::JoinHandle<anyhow::Result<u32>>;

/// How a hosted run ended.
pub enum Hosted {
    /// The title finished (or died) while the window was open.
    Done(std::thread::Result<anyhow::Result<u32>>),
    /// The window's close button was pressed first.
    Closed,
    /// There was no window to be had: the title is handed back, still running.
    Unavailable(Main, String),
}

/// Runs the window's event loop on this (the main) thread until the title
/// ends or the window is closed, with the title's frames going into it.
pub fn host(main: Main) -> Hosted {
    victory_gpu::window::install(Box::new(WindowSink::new()));
    let slot = Arc::new(Mutex::new(Some(main)));
    let taken = Arc::clone(&slot);
    let hosted = title::host(title::Options::default(), move || taken.lock().take().map(|m| m.join()));
    match hosted {
        Ok(title::Outcome::Finished(Some(joined))) => Hosted::Done(joined),
        Ok(title::Outcome::Finished(None)) | Ok(title::Outcome::Closed) => Hosted::Closed,
        Err(why) => match slot.lock().take() {
            Some(main) => Hosted::Unavailable(main, why),
            None => {
                eprintln!("the window's event loop failed: {why}");
                Hosted::Closed
            }
        },
    }
}
