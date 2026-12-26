//! Which planes of a depth resource the programs between two barriers wrote (`VICTORY_TWIN_WINDOW=1`; off by default: it never skipped a copy in w309..w322, and a window that is opened again forgets the writers before it).
//!
//! The title's `CS_MaterialTilesInitial` rewrites the depth plane of the 2560x1440 material mask through a UAV, and both its barriers name the
//! whole resource (range `ffffffff`), so [`super::barrier_planes`] cannot leave the stencil out: the stencil twin, unchanged since
//! `CS_GenerateMaterialMasks`, was copied a second time, 0.25 ms a frame on the RTX 4090 (w308). A resource is written through a UAV only while
//! it is in that state, so the writers are the dispatches between the barrier that begins it and the one that ends it, in one list. When all
//! of them are known to write depth alone, the stencil has nothing to sync. Anything else in between (another program, an indirect
//! dispatch, a draw, a window that began in another list) syncs both planes, as before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::stream::{Command, handles};

/// Programs whose only storage image is the depth plane (read from the console program: one image descriptor, table offset 0xa0, is stored to).
const DEPTH_ONLY: [&str; 1] = ["9c6a0916b376a83f"];

static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TWIN_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether `commands`, a whole UAV window, wrote no more than the depth plane. `label`: a pipeline's `compute:<hash>(...)`.
fn depth_only(commands: &[Command], label: impl Fn(u64) -> Option<String>) -> bool {
    let (mut known, mut any) = (false, false);
    for c in commands {
        match c {
            Command::BindPipeline { point, pipeline, .. } => {
                if *point == handles::compute() {
                    known = label(handles::pipeline_raw(*pipeline))
                        .and_then(|l| l.strip_prefix("compute:").map(|h| DEPTH_ONLY.iter().any(|d| h.starts_with(d))))
                        .unwrap_or(false);
                }
            }
            Command::Dispatch { .. } if known => any = true,
            Command::Barrier(_)
            | Command::PushConstants { .. }
            | Command::BindHeaps(_)
            | Command::SetDescriptorOffsets { .. }
            | Command::BindDescriptorSets { .. }
            | Command::PushDescriptorBuffer { .. }
            | Command::DispatchHint(_)
            | Command::WriteTimestamp { .. } => {}
            _ => return false,
        }
    }
    any
}

/// The window of `resource` on a list ended; its commands: whether the stencil twin can be left out.
pub(crate) fn stencil_untouched(window: Option<&[Command]>) -> bool {
    let out = enabled() && window.is_some_and(|w| depth_only(w, crate::frame_dump::pipeline_label));
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    if out {
        LEFT_OUT.fetch_add(1, Relaxed);
    }
    out
}

fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("twin_window.stencil_left_out".into(), LEFT_OUT.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::Stream;

    fn bind(raw: u64) -> Command {
        Command::BindPipeline { point: handles::compute(), pipeline: handles::pipeline(raw), layout: ash::vk::PipelineLayout::from_raw(1) }
    }

    fn label(raw: u64) -> Option<String> {
        match raw {
            1 => Some("compute:9c6a0916b376a83f(tiled_lighting:CS_MaterialTilesInitial)".into()),
            2 => Some("compute:8a807bf7cf216f60(tiled_lighting:CS_GenerateMaterialMasks)".into()),
            _ => None,
        }
    }

    const RUN: Command = Command::Dispatch { x: 160, y: 90, z: 1 };

    #[test]
    fn only_a_window_of_known_programs_leaves_the_stencil_out() {
        let of = |c: Vec<Command>| depth_only(&c, label);
        assert!(of(vec![bind(1), RUN]));
        assert!(!of(vec![bind(2), RUN]), "it writes the stencil");
        assert!(!of(vec![bind(1), RUN, bind(2), RUN]));
        assert!(!of(vec![RUN]), "bound before the window");
        assert!(!of(vec![bind(3), RUN]), "no name");
        assert!(!of(vec![bind(1)]), "nothing ran: nothing is known");
        assert!(!of(vec![bind(1), RUN, Command::EndRendering]));
    }

    #[test]
    fn a_window_is_of_one_list_and_one_recording() {
        let mut s = Stream::new();
        s.push(bind(2));
        s.open_window(0x10);
        s.push(bind(1));
        s.push(RUN);
        assert!(s.close_window(0x20).is_none(), "another resource");
        assert_eq!(s.close_window(0x10).map(<[Command]>::len), Some(2));
        assert!(s.close_window(0x10).is_none(), "closed");
        s.open_window(0x10);
        s.clear();
        s.push(RUN);
        assert!(s.close_window(0x10).is_none(), "the list was reset");
    }
}
