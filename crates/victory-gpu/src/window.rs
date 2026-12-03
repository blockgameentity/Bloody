//! Where a title's presented frames go when the run has a window.
//!
//! This crate has no window and must not grow one: it is the half that faces
//! the title. A host that has a window (`apps/victory`, with `victory-window`)
//! installs a [`Sink`] before the title starts; the title's `Present` then
//! hands it the frame it shows, on the title's own thread, and the sink blits
//! it into its swapchain. With no sink installed (every headless run) a
//! present does nothing here.

use std::sync::{Arc, OnceLock};

use victory_vulkan::device::Device;
use victory_vulkan::presenter::Source;

/// A host's way of showing a frame.
pub trait Sink: Send + Sync {
    /// `source` is the frame the title's present `frame` shows. Called on the
    /// presenting thread; blocking here (a vsynced present) paces the title.
    /// The image stays the title's: use it only within the call.
    fn present(&self, device: &Arc<Device>, source: Source, frame: u64);
}

static SINK: OnceLock<Box<dyn Sink>> = OnceLock::new();

/// Installs the process's sink. `false` when one was installed already.
pub fn install(sink: Box<dyn Sink>) -> bool {
    SINK.set(sink).is_ok()
}

/// Whether a window is attached.
pub fn attached() -> bool {
    SINK.get().is_some()
}

/// Called from the title's present: shows frame `frame` (the resource it
/// named, when it named one) in the window.
pub(crate) fn on_present(frame: u64, shown: Option<usize>) {
    let Some(sink) = SINK.get() else {
        return;
    };
    let Some(queue) = crate::record::shared() else {
        return;
    };
    // Before any pass has drawn there is nothing to show; the window keeps
    // whatever it had (black, at first).
    let Some(source) = crate::target::shown_source(shown) else {
        return;
    };
    sink.present(&queue.device_arc(), source, frame);
}
