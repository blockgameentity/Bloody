//! Breadcrumbs: which command a submission the GPU never finishes is stuck in.
//!
//! A frozen timeline is not a lost device, so `VK_NV_device_diagnostic_checkpoints`
//! ([`crate::checkpoints`], read only after `ERROR_DEVICE_LOST`) says nothing; but host-visible
//! memory can still be read while the GPU spins. So every tracked command of a recorded list
//! is bracketed by two `vkCmdWriteBufferMarker2AMD` writes (`VK_AMD_buffer_marker`, NVIDIA
//! exposes it; `vkCmdWriteBufferMarkerAMD` on a device without `synchronization2`) into the
//! list's ring slot of a host-visible, coherent buffer ([`marks::Crumbs`]):
//!
//! - word [`TAG`]: the submission's timeline value (low 32 bits), written by the CPU when the
//!   slot is armed, with the other three words zeroed (a slot is armed only after the
//!   submission that last used it has finished: the recorder's slot wait);
//! - word [`ENTERED`]: the same value, by the GPU at `TOP_OF_PIPE` before the list's first
//!   command;
//! - word [`TOP`]: `command index + 1` at `TOP_OF_PIPE` before each tracked command ("started");
//! - word [`BOTTOM`]: `command index + 1` at `ALL_COMMANDS`/`BOTTOM_OF_PIPE` after it, written
//!   once every earlier command of the list has completed ("finished").
//!
//! [`decode`] turns the four words and the list's tracked command indices into finished /
//! started-but-not-finished / never-started; `victory-gpu`'s `record::crumbs` keeps the
//! command index -> (pipeline, kind, size) table and prints it when a timeline wait runs long.
//!
//! `VICTORY_BREADCRUMBS`: off by default since 2026-12-26 (w358, paired in one load: without them a frame is
//! 6.5 % shorter, 95 % interval 2.8 to 10.0). `1`/`all`: draws, dispatches, pass open/close, clears, copies,
//! acceleration-structure builds; `coarse` leaves draws out. Turn them on to name a stuck command. Nothing here touches a pipeline, a shader or a translation key.
//! `CopyMemory` runs are recorded later than their place in the stream (gathered between
//! draws) and are not tracked.

pub mod decode;
pub mod marks;

use std::cell::Cell;
use std::sync::OnceLock;

use ash::vk;

use crate::stream::Command;

pub use decode::{ListState, Slot, decode};
pub use marks::Crumbs;

/// Words per ring slot.
pub const WORDS: usize = 4;
/// The CPU's tag: the submission's value when the slot was armed.
pub const TAG: usize = 0;
/// The GPU reached the list (same value as [`TAG`]).
pub const ENTERED: usize = 1;
/// The last command started, `index + 1`.
pub const TOP: usize = 2;
/// The last command finished (with everything before it), `index + 1`.
pub const BOTTOM: usize = 3;

/// Which commands carry markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Draws, dispatches, passes, clears, copies, acceleration builds.
    All,
    /// [`Mode::All`] without draws.
    Coarse,
}

/// `VICTORY_BREADCRUMBS`, read once.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_BREADCRUMBS").ok().as_deref()))
}

/// The switch's value as a [`Mode`] (unset = off; anything unknown = [`Mode::All`]).
pub fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "0" | "off" | "none") => Mode::Off,
        Some("coarse" | "dispatch" | "dispatches") => Mode::Coarse,
        _ => Mode::All,
    }
}

/// Whether breadcrumbs are wanted at all.
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Whether `command` carries markers under `mode`.
pub fn tracked_in(mode: Mode, command: &Command) -> bool {
    match mode {
        Mode::Off => false,
        _ if matches!(command, Command::CopyMemory(_)) => false,
        Mode::Coarse if crate::stream_opt::is_draw(command) => false,
        _ => {
            command.is_work()
                || matches!(
                    command,
                    Command::BeginTarget { .. }
                        | Command::BeginRendering { .. }
                        | Command::EndRendering
                        | Command::ClearTarget { .. }
                )
        }
    }
}

/// Whether the command at `index` carries markers in this run: [`mode`], and replayed at all
/// (`VICTORY_BISECT` drops some).
pub fn tracked_at(command: &Command, index: usize) -> bool {
    tracked_in(mode(), command) && crate::bisect::enabled(command, index)
}

/// The marker entry point the device has.
#[derive(Clone, Copy)]
pub(crate) enum Fp {
    V1(vk::PFN_vkCmdWriteBufferMarkerAMD),
    V2(vk::PFN_vkCmdWriteBufferMarker2AMD),
}

/// What one list writes its markers with: the function, the buffer and its slot's offset.
#[derive(Clone, Copy)]
pub struct Writer {
    fp: Fp,
    buffer: vk::Buffer,
    offset: u64,
    value: u32,
}

impl Writer {
    fn write(&self, cb: vk::CommandBuffer, top: bool, word: usize, marker: u32) {
        let at = self.offset + (word * 4) as u64;
        // SAFETY: `cb` is recording (only `Stream::record_with` calls this, inside a
        // recording), the buffer was made with `TRANSFER_DST` and outlives every submission
        // that writes it (the recorder holds it), `at` is 4-aligned and inside the slot.
        unsafe {
            match self.fp {
                Fp::V1(f) => {
                    let stage = if top { vk::PipelineStageFlags::TOP_OF_PIPE } else { vk::PipelineStageFlags::BOTTOM_OF_PIPE };
                    f(cb, stage, self.buffer, at, marker);
                }
                Fp::V2(f) => {
                    let stage = if top { vk::PipelineStageFlags2::TOP_OF_PIPE } else { vk::PipelineStageFlags2::ALL_COMMANDS };
                    f(cb, stage, self.buffer, at, marker);
                }
            }
        }
    }

    /// The GPU reached the list.
    pub fn entered(&self, cb: vk::CommandBuffer) {
        self.write(cb, true, ENTERED, self.value);
    }

    /// The command at `index` was reached.
    pub fn started(&self, cb: vk::CommandBuffer, index: usize) {
        self.write(cb, true, TOP, index as u32 + 1);
    }

    /// The command at `index` and everything before it completed.
    pub fn finished(&self, cb: vk::CommandBuffer, index: usize) {
        self.write(cb, false, BOTTOM, index as u32 + 1);
    }

    /// One step of a replay: closes the command still open, opens `command` when tracked.
    pub fn step(&self, cb: vk::CommandBuffer, open: &mut Option<usize>, index: usize, command: &Command) {
        if let Some(prev) = open.take() {
            self.finished(cb, prev);
        }
        if tracked_at(command, index) {
            self.started(cb, index);
            *open = Some(index);
        }
    }

    /// The end of a replay: closes the command still open.
    pub fn close(&self, cb: vk::CommandBuffer, open: Option<usize>) {
        if let Some(prev) = open {
            self.finished(cb, prev);
        }
    }
}

thread_local! {
    static CURRENT: Cell<Option<Writer>> = const { Cell::new(None) };
}

/// The writer of the list this thread is recording, if any.
pub fn current() -> Option<Writer> {
    CURRENT.with(Cell::get)
}

/// Runs `f` (a `Stream::record_with`) with `writer` as this thread's [`current`].
pub fn with<R>(writer: Option<Writer>, f: impl FnOnce() -> R) -> R {
    let before = CURRENT.with(|c| c.replace(writer));
    let out = f();
    CURRENT.with(|c| c.set(before));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_defaults_off() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::All);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some("coarse")), Mode::Coarse);
    }

    #[test]
    fn work_and_passes_are_tracked_state_is_not() {
        let draw = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
        for (c, all, coarse) in [
            (&draw, true, false),
            (&dispatch, true, true),
            (&Command::EndRendering, true, true),
            (&Command::SetStencilReference(1), false, false),
        ] {
            assert_eq!(tracked_in(Mode::All, c), all, "{}", c.name());
            assert_eq!(tracked_in(Mode::Coarse, c), coarse, "{}", c.name());
            assert!(!tracked_in(Mode::Off, c));
        }
    }

    #[test]
    fn with_restores_the_writer_before_it() {
        assert!(current().is_none());
        with(None, || assert!(current().is_none()));
        assert!(current().is_none());
    }
}
