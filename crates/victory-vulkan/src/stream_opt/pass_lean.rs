//! Passes that need not open (`VICTORY_PASS_SKIP_EMPTY=1`, default off, runtime, no warm).
//!
//! `OMSetRenderTargets` opens a pass at once. When the title binds targets and then only sets state,
//! puts barriers or runs compute and copies before it binds others, that pass loads and stores what it
//! found: a `vkCmdBeginRendering`, a `vkCmdEndRendering` and a layout round trip of every attachment for
//! nothing. With the switch such a bind only ends the pass before it.
//!
//! The recorder (`Stream::record_with`), the layout plan (`Stream::trace_layouts`) and the model the
//! ordering tests check (`title_barrier::hb_live`) all ask [`empty`] and [`filled`], behind the close of the
//! pass before, so they agree. A pass over an image without contents (`UNDEFINED`) clears it and is
//! always opened. `barrier_empty_pass_{seen,skipped}`; `seen` counts with the switch off too.

use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk;

use crate::stream::Command;

use super::is_pure_state;

static ON: AtomicU8 = AtomicU8::new(0);

/// Whether empty passes are left out. The recorder must run dispatches of a pass outside it
/// (`VICTORY_DISPATCH_REOPEN`), or it would now run what it drops.
pub fn enabled() -> bool {
    let on = match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let set = std::env::var_os("VICTORY_PASS_SKIP_EMPTY").is_some_and(|v| v == "1");
            ON.store(if set { 2 } else { 1 }, Ordering::Relaxed);
            set
        }
    };
    on && crate::stream::dispatch_reopen_enabled()
}

/// The switch for a test (one process a test).
#[cfg(test)]
pub fn force(on: bool) {
    ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether nothing up to the end of the pass `commands[begin]` opens is recorded inside it. Whatever is
/// not known to run outside a pass counts as inside. `on`: which commands are replayed at all.
pub fn empty(commands: &[Command], begin: usize, on: impl Fn(&Command, usize) -> bool) -> bool {
    for (index, command) in commands.iter().enumerate().skip(begin + 1) {
        if !on(command, index) {
            continue;
        }
        match command {
            Command::EndRendering | Command::BeginTarget { .. } | Command::BeginRendering { .. } => return true,
            // Inside a pass a bind takes at once, outside it waits for the next one: another state for a
            // bind of no pipeline behind it.
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, .. } => return false,
            Command::Barrier(_)
            | Command::CopyMemory(_)
            | Command::Dispatch { .. }
            | Command::DispatchIndirect { .. }
            | Command::CopyImageRegion(_)
            | Command::CopyDepthFromImage(_)
            | Command::CopyImageToBuffer(_) => {}
            c if is_pure_state(c) => {}
            _ => return false,
        }
    }
    true
}

/// Fast path using compact 1-byte command tags + Blood Patch #13 `u8x32.movemask`
/// when `bisect` is off (4.77x faster on pinned core 0).
pub(crate) fn empty_with_tags(
    commands: &[Command],
    tags: Option<&[u8]>,
    begin: usize,
    on: impl Fn(&Command, usize) -> bool,
) -> bool {
    if let Some(t) = tags
        && t.len() == commands.len()
        && victory_blood::stream_opt_v2::enabled()
    {
        return victory_blood::stream_opt_v2::pass_lean_empty(t, begin);
    }
    empty(commands, begin, on)
}

/// Whether every target of `begin` holds something already: the pass would only load and store it.
pub fn filled(begin: &Command, layout: impl Fn(vk::Image) -> vk::ImageLayout) -> bool {
    let Command::BeginTarget { color, depth, .. } = begin else { return false };
    color.iter().chain(depth).all(|(image, ..)| layout(*image) == vk::ImageLayout::GENERAL)
}

#[cfg(test)]
#[path = "pass_lean_tests.rs"]
mod tests;
