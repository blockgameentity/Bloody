//! The title's primitive topology, as the Vulkan pipelines are built for it.
//!
//! The console states its topology on the list (`IASetPrimitiveTopology`),
//! title-wide like the rest of its draw state; a Vulkan pipeline is fixed to
//! one. So the topology in force is kept here, it is part of a pipeline's key
//! ([`super::vulkan`]), and a change of it re-binds the pipeline in force.
//!
//! The one the host has no primitive for is the rectangle list (17,
//! `DI_PT_RECTLIST`): three corners per rectangle and a fourth the hardware
//! completes. Drawn as a triangle list it covers half the rectangle --
//! measured: `VICTORY_FRAGMENT_TEST=1,0,0,1` painted exactly the top-left
//! half of every full-screen pass. A pipeline built for it gets a geometry
//! stage that completes the fourth corner ([`victory_spirv_emit::rect_gs`]).

use std::sync::atomic::{AtomicU32, Ordering};

/// The console's rectangle list.
pub(crate) const RECTANGLES: u32 = 17;

/// The title's topology in force; the console's default is a triangle list.
static TOPOLOGY: AtomicU32 = AtomicU32::new(4);

/// The topology in force, as the class a pipeline is built for: one Vulkan
/// knows (1-5), the rectangle list, or a triangle list for anything else.
pub(crate) fn current() -> u32 {
    normal(TOPOLOGY.load(Ordering::Relaxed))
}

/// Records the title's topology, answering whether the class a pipeline is
/// built for changed (and so the pipeline in force needs re-binding).
pub(crate) fn set(topology: u32) -> bool {
    super::probe::wrote(5);
    normal(TOPOLOGY.swap(topology, Ordering::Relaxed)) != normal(topology)
}

fn normal(topology: u32) -> u32 {
    match topology {
        1..=5 | RECTANGLES => topology,
        _ => 4,
    }
}

/// What a pipeline of topology class `topology` is built with.
///
/// `VICTORY_RECT_TEST=triangles` draws a rectangle list as the bare triangle
/// of its three corners, without the completing stage: half of each
/// rectangle, which says which way up the picture is (the title's
/// full-screen corners are top left, bottom left, bottom right).
pub(crate) fn of(topology: u32) -> Topology {
    static BARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let bare = *BARE.get_or_init(|| {
        std::env::var_os("VICTORY_RECT_TEST").is_some_and(|v| v == "triangles")
    });
    match topology {
        RECTANGLES => Topology { vulkan: 4, rects: !bare },
        1..=5 => Topology { vulkan: topology, rects: false },
        _ => Topology { vulkan: 4, rects: false },
    }
}

/// A pipeline's topology without naming `ash` in this crate: the console
/// number `victory_vulkan::translate::topology` takes, and whether a
/// rectangle stage completes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Topology {
    pub(crate) vulkan: u32,
    pub(crate) rects: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangles_are_triangles_with_a_stage() {
        assert_eq!(of(RECTANGLES), Topology { vulkan: 4, rects: true });
        assert_eq!(of(5), Topology { vulkan: 5, rects: false });
        assert_eq!(of(99), Topology { vulkan: 4, rects: false });
    }

    #[test]
    fn unknown_topologies_are_one_class() {
        assert_eq!(normal(9), normal(4));
        assert_ne!(normal(RECTANGLES), normal(4));
    }
}
