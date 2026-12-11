//! The title's primitive topology, as the Vulkan pipelines are built for it.
//!
//! The console states its topology on the list (`IASetPrimitiveTopology`),
//! title-wide like the rest of its draw state; a Vulkan pipeline is fixed to
//! one. So the topology in force is kept here. It is dynamic state
//! (`super::dynamic`), and only what the *pipeline* must know of it is part of
//! the key ([`key_class`]); a change of that re-binds the pipeline in force.
//!
//! The one the host has no primitive for is the rectangle list (17,
//! `DI_PT_RECTLIST`): three corners per rectangle and a fourth the hardware
//! completes. Drawn as a triangle list it covers half the rectangle --
//! measured: `VICTORY_FRAGMENT_TEST=1,0,0,1` painted exactly the top-left
//! half of every full-screen pass. A pipeline built for it gets a geometry
//! stage that completes the fourth corner ([`victory_spirv_emit::rect_gs`]).

/// The console's rectangle list.
pub(crate) const RECTANGLES: u32 = 17;

/// The console's default topology: a triangle list.
pub(crate) const DEFAULT: u32 = 4;

/// Records the title's topology on list `this`, answering `(rebind, changed)`:
/// whether the class a pipeline is keyed on changed (and so the pipeline in
/// force needs re-binding), and whether the topology is not the one it was.
pub(crate) fn set(this: crate::object::This, topology: u32) -> (bool, bool) {
    super::draw_state::edit(this, |d| {
        let (class, was) = (d.topology_class(), d.topology);
        d.topology = Some(topology);
        (class != d.topology_class(), was != Some(topology))
    })
}

/// The class a pipeline is built for: one Vulkan knows (1-5), the rectangle
/// list, or a triangle list for anything else.
pub(crate) fn normal(topology: u32) -> u32 {
    match topology {
        1..=5 | RECTANGLES => topology,
        _ => 4,
    }
}

/// The topology class a pipeline is *keyed* on: the topology is dynamic state
/// (`pipeline::dynamic`), so only what the pipeline itself has to know is left.
/// That is whether a rectangle stage completes it, and -- on a device whose
/// dynamic topology is restricted to one class (`dynamicPrimitiveTopologyUnrestricted`
/// false) -- the class of the primitive.
pub(crate) fn key_class(topology: u32) -> u32 {
    let class = normal(topology);
    if class == RECTANGLES || !unrestricted() {
        class
    } else {
        DEFAULT
    }
}

/// Whether the device lets a dynamic topology change class. Unknown (no device
/// yet) reads as no, which keys by class: never wrong, only more pipelines.
fn unrestricted() -> bool {
    static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(answer) = ANSWER.get() {
        return *answer;
    }
    match crate::record::shared() {
        Some(queue) => *ANSWER.get_or_init(|| queue.device().extensions.dynamic_primitive_topology_unrestricted),
        None => false,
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
        let _serial = crate::test_serial::lock();
        assert_eq!(of(RECTANGLES), Topology { vulkan: 4, rects: true });
        assert_eq!(of(5), Topology { vulkan: 5, rects: false });
        assert_eq!(of(99), Topology { vulkan: 4, rects: false });
    }

    #[test]
    fn unknown_topologies_are_one_class() {
        let _serial = crate::test_serial::lock();
        assert_eq!(normal(9), normal(4));
        assert_ne!(normal(RECTANGLES), normal(4));
    }
}
