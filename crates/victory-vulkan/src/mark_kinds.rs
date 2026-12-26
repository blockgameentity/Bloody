//! `VICTORY_GPU_MARKS=kinds` (a diagnostic, with `VICTORY_GPU_TIMESTAMPS=1`): besides the mark at every pipeline bind, one
//! in front of each command that does work outside a pass and one between its barriers and itself. The time of a bind is
//! otherwise charged to the pipeline whole, whatever was recorded between the bind and the dispatch.
//!
//! `VICTORY_GPU_MARKS=copies`: only the copies of depth and stencil twins get a mark ([`Copies`]), two a run of them. The title
//! binds `CS_ClearShaderBins` before the barrier that ends the material mask's UAV writes, so 90 % of that program's
//! "70 us a bind" was two such copies (w309). Off by default: a pipeline with copies behind its bind counts one bind more a run.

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

/// Whether only the twin copies are marked.
pub fn copies_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_MARKS").is_some_and(|v| v == "copies"))
}

/// Takes the depth and stencil twin copies out of the time of the pipeline bound before them.
#[derive(Default)]
pub(crate) struct Copies {
    /// The pipeline bound last, by handle; 0 = none yet.
    charged: u64,
    /// The last mark is a copy's.
    away: bool,
}

impl Copies {
    /// The mark to write in front of `command`. A bind has its own, written by the caller.
    pub(crate) fn step(&mut self, command: &Command) -> Option<u64> {
        match command {
            Command::BindPipeline { pipeline, .. } => {
                self.charged = ash::vk::Handle::as_raw(*pipeline);
                self.away = false;
                None
            }
            Command::CopyDepthFromImage(_) if self.away => None,
            Command::CopyDepthFromImage(_) => {
                self.away = true;
                of(command)
            }
            // Before the first bind there is no pipeline to go back to.
            _ if self.away && self.charged != 0 => {
                self.away = false;
                Some(self.charged)
            }
            _ => None,
        }
    }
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
    use crate::depth_copy::{DepthCopy, DepthCopyMode};
    use crate::stream::handles;

    const RUN: Command = Command::Dispatch { x: 257, y: 1, z: 1 };

    fn bind(raw: u64) -> Command {
        Command::BindPipeline { point: handles::compute(), pipeline: handles::pipeline(raw), layout: handles::no_layout() }
    }

    fn copy() -> Command {
        Command::CopyDepthFromImage(DepthCopy {
            src_image: handles::image(1),
            src_view: handles::image_view(1),
            src_format: ash::vk::Format::R8_UINT,
            dst_image: handles::image(2),
            dst_view: handles::image_view(2),
            dst_format: ash::vk::Format::D24_UNORM_S8_UINT,
            src_offset: (0, 0),
            dst_offset: (0, 0),
            extent: (2560, 1440),
            mode: DepthCopyMode::Stencil8,
        })
    }

    fn steps(commands: &[Command]) -> Vec<Option<u64>> {
        let mut copies = Copies::default();
        commands.iter().map(|c| copies.step(c)).collect()
    }

    #[test]
    fn copies_behind_a_bind_are_not_charged_to_its_pipeline() {
        let depth = of(&copy());
        assert_eq!(depth.and_then(name), Some("copy depth"));
        // w301: bind of the clear, both planes' copies, the clear, the next clear.
        assert_eq!(steps(&[bind(7), copy(), copy(), RUN, RUN]), [None, depth, None, Some(7), None]);
        // A bind after the copies brings its own mark.
        assert_eq!(steps(&[bind(7), copy(), bind(8), RUN]), [None, depth, None, None]);
        assert_eq!(steps(&[copy(), RUN, bind(7), RUN]), [depth, None, None, None]);
        assert_eq!(steps(&[bind(7), RUN, RUN]), [None; 3], "a list without copies has no more marks than before");
    }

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
