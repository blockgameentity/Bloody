//! What the interval a null pipeline bind opens holds (`null_interval.*` in `gpu-stats-*.json`).
//!
//! GPU timestamps ([`crate::timestamps`]) mark every `BindPipeline`, null ones included, and charge
//! the time to the handle bound: `0` is `(no pipeline bound)` in `perf gpu` (w123: 114 binds a frame,
//! 26 us each, 3.0 ms a frame). The recorder drops a draw or a dispatch after a null bind, so what is
//! left in such an interval is everything else: barriers, render pass opens and closes, clears,
//! copies, the clamp batch of an indirect command, and the mark's own `ALL_COMMANDS` drain. This
//! counts the commands of each kind that fall inside one, so the 3 ms can be named instead of guessed.
//! Only while GPU timestamps are on (it explains their label); a few adds per command otherwise off.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::stream::Command;

const KINDS: [&str; 10] = [
    "barrier",
    "pass_open",
    "pass_close",
    "clear",
    "copy",
    "clamp_batch",
    "dropped_draw",
    "dropped_dispatch",
    "state",
    "other",
];

static OPENED: AtomicU64 = AtomicU64::new(0);
static TALLY: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];

/// The class of `command` inside a null interval, an index into [`KINDS`].
fn kind(command: &Command) -> usize {
    match command {
        Command::Barrier(_) => 0,
        Command::BeginTarget { .. } | Command::BeginRendering { .. } => 1,
        Command::EndRendering => 2,
        Command::ClearTarget { .. } => 3,
        Command::CopyBuffer { .. }
        | Command::CopyBufferToImage { .. }
        | Command::CopyImage { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyDepthFromImage(_)
        | Command::CopyMemory(_)
        | Command::CopyImageToBuffer(_) => 4,
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. } => 6,
        Command::Dispatch { .. } | Command::DispatchIndirect { .. } => 7,
        c if crate::stream_opt::is_pure_state(c) => 8,
        _ => 9,
    }
}

/// One stream's tally, flushed into the process counters when it is dropped.
pub struct Census {
    on: bool,
    in_null: bool,
    opened: u64,
    local: [u64; KINDS.len()],
}

impl Census {
    /// A census that counts only while GPU timestamps are on.
    pub fn new() -> Self {
        Census {
            on: crate::timestamps::enabled(),
            in_null: false,
            opened: 0,
            local: [0; KINDS.len()],
        }
    }

    /// One command about to be recorded; `clamp_batch` says a clamp batch goes in front of it.
    pub fn step(&mut self, command: &Command, clamp_batch: bool) {
        if !self.on {
            return;
        }
        if let Command::BindPipeline { pipeline, .. } = command {
            self.in_null = *pipeline == vk::Pipeline::null();
            self.opened += u64::from(self.in_null);
            return;
        }
        if self.in_null {
            self.local[kind(command)] += 1;
            self.local[5] += u64::from(clamp_batch);
        }
    }
}

impl Default for Census {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Census {
    fn drop(&mut self) {
        if self.opened != 0 {
            OPENED.fetch_add(self.opened, Relaxed);
            for (total, n) in TALLY.iter().zip(self.local) {
                total.fetch_add(n, Relaxed);
            }
        }
    }
}

/// `null_interval.opened` and one row per kind of command seen inside them.
pub fn fields() -> Vec<(String, u64)> {
    let mut out = vec![("null_interval.opened".to_owned(), OPENED.load(Relaxed))];
    out.extend(
        KINDS
            .iter()
            .zip(&TALLY)
            .map(|(k, c)| (format!("null_interval.{k}"), c.load(Relaxed))),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind(raw: u64) -> Command {
        use ash::vk::Handle as _;
        Command::BindPipeline {
            point: vk::PipelineBindPoint::COMPUTE,
            pipeline: vk::Pipeline::from_raw(raw),
            layout: vk::PipelineLayout::null(),
        }
    }

    #[test]
    fn only_commands_after_a_null_bind_and_before_the_next_bind_count() {
        let mut c = Census {
            on: true,
            in_null: false,
            opened: 0,
            local: [0; KINDS.len()],
        };
        let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
        for (cmd, clamp) in [
            (bind(7), false),
            (Command::Barrier(Vec::new()), false), // real interval: not counted
            (bind(0), false),
            (Command::Barrier(Vec::new()), false),
            (Command::EndRendering, false),
            (dispatch, true),
            (bind(9), false),
            (Command::Barrier(Vec::new()), false), // real again
            (bind(0), false),
            (Command::SetStencilReference(1), false),
        ] {
            c.step(&cmd, clamp);
        }
        assert_eq!(c.opened, 2);
        assert_eq!(
            (c.local[0], c.local[2], c.local[5], c.local[7], c.local[8]),
            (1, 1, 1, 1, 1)
        );
        assert_eq!(
            c.local.iter().sum::<u64>(),
            5,
            "the clamp batch is counted besides its command"
        );
        c.on = false;
        c.step(&Command::EndRendering, false);
        assert_eq!(c.local[2], 1, "off: nothing counted");
        std::mem::forget(c);
    }
}
