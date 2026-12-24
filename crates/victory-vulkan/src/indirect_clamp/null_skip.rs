//! `VICTORY_CLAMP_SKIP_NULL` (default on, `=0` = the old plan): no clamp batch for an indirect draw
//! or dispatch whose pipeline bind is null.
//!
//! A bind of a pipeline that is not made yet (async compiling, refused) is recorded as a null
//! `BindPipeline`, and the recorder drops every draw and dispatch after it until the next real bind
//! (`command::record::next_bind_state`). The plan used to ignore that: it still put a clamp batch in
//! front of the dropped command, which closed an open render pass (and reopened it later), drained
//! the GPU against earlier work, ran the clamp dispatch and put a barrier behind it, all for records
//! nothing reads. On a world load 114 binds per frame are null (w123 `(no pipeline bound)`, 3.0 ms
//! per frame, 26 us per bind), the interval a null bind opens being where such work is charged.
//!
//! The decision is made on the command list, as the recorder's is: a bind whose handle is null.
//! A stream that has bound nothing yet is *not* treated as null (unchanged behaviour: the first
//! command of a list that inherits a pipeline from the previous list is not known to be dropped).

use ash::vk;

use crate::stream::Command;

/// Whether dropped commands get no batch (`VICTORY_CLAMP_SKIP_NULL=0` turns it off).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_SKIP_NULL").is_none_or(|v| v != "0"))
}

/// Whether the last bind of each bind point in the list so far was a null one.
#[derive(Default)]
pub(crate) struct Null {
    graphics: bool,
    compute: bool,
}

impl Null {
    /// Notes `command` (only binds change the state).
    pub(crate) fn note(&mut self, command: &Command) {
        if let Command::BindPipeline {
            point, pipeline, ..
        } = command
        {
            let null = *pipeline == vk::Pipeline::null();
            match *point {
                vk::PipelineBindPoint::GRAPHICS => self.graphics = null,
                vk::PipelineBindPoint::COMPUTE => self.compute = null,
                _ => {}
            }
        }
    }

    /// Whether a draw recorded now is dropped.
    pub(crate) fn graphics(&self) -> bool {
        self.graphics
    }

    /// Whether a dispatch recorded now is dropped.
    pub(crate) fn compute(&self) -> bool {
        self.compute
    }

    /// Whether the recorder drops `command` (`false` when `VICTORY_CLAMP_SKIP_NULL=0`).
    pub(crate) fn drops(&self, command: &Command) -> bool {
        let null = match command {
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => self.compute,
            c => self.graphics && crate::stream_opt::is_draw(c),
        };
        null && enabled()
    }
}
