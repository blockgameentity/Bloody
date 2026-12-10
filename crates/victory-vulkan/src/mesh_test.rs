//! `VICTORY_MESH_TEST=scissor` on the Vulkan path: every mesh draw runs its
//! mesh and task work as recorded but rasterises one pixel (a 1x1 scissor in
//! front of it, the stream's own scissors restored after it).
//!
//! It tells GPU time spent *in* a mesh shader from time spent on what its
//! primitives cover (rasterisation, depth, pixel shading, render-target
//! writes): with `VICTORY_GPU_TIMESTAMPS=1`, a mesh pipeline whose time stays
//! is geometry-bound, one whose time collapses was bound by its coverage.
//! The D3D12 path has its own (`victory-gpu`'s `draw::mesh_test`). A
//! diagnostic: the picture is wrong while it is on.

use std::cell::RefCell;
use std::sync::OnceLock;

use ash::vk;

use crate::command::CommandBuffer;

/// Whether the switch is on (`VICTORY_MESH_TEST=scissor`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var("VICTORY_MESH_TEST").ok().as_deref()))
}

fn switch(v: Option<&str>) -> bool {
    v == Some("scissor")
}

thread_local! {
    /// The scissors the stream being recorded on this thread set last: a
    /// stream records on one thread, in order.
    static LAST: RefCell<Vec<vk::Rect2D>> = const { RefCell::new(Vec::new()) };
}

/// Remembers the scissors a stream sets (`CommandBuffer::set_scissor` calls it for every
/// scissor it records, a pass's default included).
pub fn note_scissor(scissors: &[vk::Rect2D]) {
    if enabled() {
        LAST.with(|l| l.replace(scissors.to_vec()));
    }
}

/// One-pixel scissors, as many as the stream had (at least one).
fn one_pixel(count: usize) -> Vec<vk::Rect2D> {
    let one = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } };
    vec![one; count.max(1)]
}

/// Records `draw` (a mesh draw) under a one-pixel scissor when the switch is
/// on, and restores the stream's scissors after it; records it plainly when off.
pub fn around(commands: &CommandBuffer<'_>, draw: impl FnOnce()) {
    if !enabled() {
        draw();
        return;
    }
    // `set_scissor` notes the one-pixel rect too; restoring notes `last` again.
    let last = LAST.with(|l| l.borrow().clone());
    commands.set_scissor(&one_pixel(last.len()));
    draw();
    commands.set_scissor(&last);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_scissor_turns_it_on() {
        assert!(switch(Some("scissor")));
        assert!(!switch(None));
        assert!(!switch(Some("skip")));
        assert!(!switch(Some("")));
    }

    #[test]
    fn one_pixel_keeps_the_scissor_count() {
        assert_eq!(one_pixel(0).len(), 1);
        assert_eq!(one_pixel(3).len(), 3);
        let r = one_pixel(1)[0];
        assert_eq!((r.offset.x, r.offset.y, r.extent.width, r.extent.height), (0, 0, 1, 1));
    }
}
