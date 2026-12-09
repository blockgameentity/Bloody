//! A frame of a console title's stream, drawn into a window.
//!
//! Milestone 8 of `docs/vulkan-backend.md` is "the menus render": a pass over
//! the swapchain image whose contents are what the console recorded. The
//! pieces exist separately — [`crate::presenter::Presenter`] acquires,
//! submits and presents; [`crate::stream::Stream`] is the recording — so what
//! is left is the weld, and that is this module: a [`Window`] that owns a
//! presenter and the run's pipeline cache, and a [`Window::frame`] that takes
//! a title's recorded stream from list to pixels.
//!
//! Why it is its own module: the presenter is a milestone-2 object and knows
//! nothing of a console list, and a console list knows nothing of a
//! swapchain. A type that knows both is exactly the seam between them, and
//! keeping it here is what lets each half stay testable on its own — the
//! presenter with no title, the stream with no driver.

use std::ffi::CStr;

use ash::vk;

use crate::cache::Cache;
use crate::device::{self, Device};
use crate::presenter::Presenter;
use crate::stream::Stream;
use crate::swapchain::Status;

/// A window's frames, the console's stream, and the pipeline cache between
/// runs.
pub struct Window {
    presenter: Presenter,
    /// The pipeline cache: the driver's compiled code, across runs.
    cache: Cache,
}

impl Window {
    /// Opens a window `width` x `height` on the surface `surface`.
    ///
    /// `cache_directory` is where the pipeline cache lives; `None` means a
    /// run that does not persist one, which is what a test wants.
    pub fn open(
        request: &CStr,
        required: &[&CStr],
        surface: u64,
        width: u32,
        height: u32,
        cache_directory: Option<&std::path::Path>,
    ) -> Result<Option<Window>, String> {
        let Some(device) = device::create(request, required)? else {
            return Ok(None);
        };
        Window::new(device, surface, width, height, cache_directory).map(Some)
    }

    /// A window over an existing device.
    pub fn new(
        device: Device,
        surface: u64,
        width: u32,
        height: u32,
        cache_directory: Option<&std::path::Path>,
    ) -> Result<Window, String> {
        let cache = match cache_directory {
            Some(directory) => Cache::open(&device, directory)?,
            None => Cache::none(&device)?,
        };
        let presenter = Presenter::open(device, surface, width, height)?;
        Ok(Window { presenter, cache })
    }

    /// The pipeline cache handle every pipeline of this run is created
    /// against ([`crate::pipeline::Pipeline::graphics`]), which is what makes
    /// the second run cheaper than the first.
    pub fn cache(&self) -> vk::PipelineCache {
        self.cache.handle()
    }

    /// Writes the pipeline cache out: what a run does before it exits, so the
    /// next one starts with the driver's compiled code.
    pub fn save_cache(&self) -> Result<bool, String> {
        self.cache.save()
    }

    /// Whether this run's cache came back from a previous one.
    pub fn cached(&self) -> bool {
        self.cache.from_disk()
    }

    /// The device the window draws on.
    pub fn device(&self) -> &Device {
        self.presenter.device()
    }

    /// The presenter, for a caller that must resize or read the last status.
    pub fn presenter(&mut self) -> &mut Presenter {
        &mut self.presenter
    }

    /// Draws one frame of `stream` and presents it.
    ///
    /// The stream's commands run inside the pass over the acquired image, so
    /// what the window shows is what the console recorded — and a stream that
    /// records nothing shows the pass's clear, which is the "menus render"
    /// baseline: a frame that is present, with the clear colour and no title
    /// drawing yet.
    pub fn frame(&mut self, stream: &Stream) -> Result<Status, String> {
        self.presenter.frame_stream(stream)
    }

    /// Draws one frame of one clear colour, which is what a run with no
    /// title yet shows.
    ///
    /// The colour goes to the presenter's pass rather than into the stream: a
    /// clear is a transfer, a transfer inside a rendering pass is not legal,
    /// and the pass already has to clear the image it acquired.
    pub fn clear(&mut self, color: [f32; 4]) -> Result<Status, String> {
        self.presenter.recolor(color);
        self.presenter.frame_stream(&Stream::new())
    }
}

/// What a frame recorded: the counts a run reports, which is what makes "the
/// menus render" checkable rather than watched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recorded {
    /// How many commands of each kind.
    pub counts: std::collections::BTreeMap<&'static str, usize>,
    /// How many of them do work, rather than set state.
    pub work: usize,
}

impl Recorded {
    /// The counts of `stream`.
    pub fn of(stream: &Stream) -> Recorded {
        Recorded {
            counts: stream.counts(),
            work: stream.commands().iter().filter(|c| c.is_work()).count(),
        }
    }

    /// The commands of each kind that a frame drew with, in the order they
    /// first appear: what a run logs for a frame.
    pub fn kinds(&self) -> Vec<&'static str> {
        self.counts.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::Command;

    #[test]
    fn an_empty_frame_records_nothing_and_draws_nothing() {
        let recorded = Recorded::of(&Stream::new());
        assert!(recorded.counts.is_empty());
        assert_eq!(recorded.work, 0);
        assert!(recorded.kinds().is_empty());
    }

    #[test]
    fn a_frames_work_is_counted_apart_from_its_state() {
        let mut stream = Stream::new();
        stream.push(Command::SetViewport(vec![vk::Viewport::default()]));
        stream.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        stream.push(Command::DrawIndexed {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        let recorded = Recorded::of(&stream);
        assert_eq!(recorded.work, 2);
        assert_eq!(recorded.counts.get("draw"), Some(&1));
        assert_eq!(recorded.counts.get("draw_indexed"), Some(&1));
        assert_eq!(recorded.counts.get("set_viewport"), Some(&1));
    }

    /// The kinds come out in a stable order, so two runs of the same frame
    /// report the same line.
    #[test]
    fn the_kinds_are_ordered_and_stable() {
        let mut stream = Stream::new();
        stream.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        // A real barrier: an empty barrier list is not a command and the
        // stream drops it (`stream.rs`, "an empty barrier list is not a command").
        stream.push(Command::Barrier(vec![crate::command::Barrier::Memory {
            src_access: crate::command::ALL_WRITES,
            dst_access: crate::command::ALL_READS,
        }]));
        stream.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let first = Recorded::of(&stream).kinds();
        let second = Recorded::of(&stream).kinds();
        assert_eq!(first, second);
        // `BTreeMap`'s order, so a frame's report is the same line every run
        // — and the barrier is listed even though it does no work.
        assert_eq!(first, vec!["barrier", "dispatch", "draw"]);
    }
}
