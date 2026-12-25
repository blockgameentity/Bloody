//! `VICTORY_GPU_MARKS=kinds` (a diagnostic, with `VICTORY_GPU_TIMESTAMPS=1`): besides the mark at every pipeline bind, one
//! in front of each command that does work outside a pass and one between its barriers and itself. The time of a bind is
//! otherwise charged to the pipeline whole, whatever was recorded between the bind and the dispatch.

use std::sync::OnceLock;

use crate::stream::Command;

/// Set in the label of such a mark; pipelines are user-space pointers and [`crate::repeat_probe`] uses 1 to 4.
const KIND: u64 = 5 << 60;

const NAMES: [&str; 15] = [
    "barriers of the command", "the command itself", "indirect clamp", "copy run", "dispatch", "dispatch indirect", "accel",
    "copy buffer", "copy buffer to image", "copy image", "copy image region", "copy depth", "copy image to buffer",
    "clear colour image", "clear target",
];
const BEGIN: u64 = KIND | 15;
const END: u64 = KIND | 16;

pub const BARRIER: u64 = KIND;
pub const WORK: u64 = KIND | 1;
pub const CLAMP: u64 = KIND | 2;
pub const COPY_RUN: u64 = KIND | 3;

/// Whether the marks are on.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_MARKS").is_some_and(|v| v == "kinds"))
}

/// The label of `command`'s mark; `None` for one that does no work of its own.
pub fn of(command: &Command) -> Option<u64> {
    let k = match command {
        Command::Dispatch { .. } => 4,
        Command::DispatchIndirect { .. } => 5,
        Command::Accel(_) => 6,
        Command::CopyBuffer { .. } => 7,
        Command::CopyBufferToImage { .. } => 8,
        Command::CopyImage { .. } => 9,
        Command::CopyImageRegion(_) => 10,
        Command::CopyDepthFromImage(_) => 11,
        Command::CopyImageToBuffer(_) => 12,
        Command::ClearColorImage { .. } => 13,
        Command::ClearTarget { .. } => 14,
        Command::BeginTarget { .. } => return Some(BEGIN),
        Command::EndRendering => return Some(END),
        _ => return None,
    };
    Some(KIND | k)
}

/// What a label of this module says; `None` for any other.
pub fn name(label: u64) -> Option<&'static str> {
    match label {
        BEGIN => Some("begin target"),
        END => Some("end rendering"),
        _ if label & !0xf == KIND => NAMES.get((label & 0xf) as usize).copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_label_has_a_name_and_no_pipeline_does() {
        for label in [BARRIER, WORK, CLAMP, COPY_RUN, BEGIN, END] {
            assert!(name(label).is_some(), "{label:x}");
        }
        assert_eq!(of(&Command::EndRendering).and_then(name), Some("end rendering"));
        assert_eq!(name(0x59fc_aeca_64c0), None);
        assert_eq!(name(crate::timestamps::START), None);
    }
}
