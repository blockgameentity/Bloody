//! The layouts and barriers of one [`super::depth_copy`] pass, decided without a device.
//!
//! The old plan samples and renders in `GENERAL`. With `VICTORY_DEPTH_COPY_LAYOUTS=1` the source is sampled in a
//! read-only layout, the destination is rendered in the attachment layout, and one dependency after the pass takes
//! both back to the layouts `target_layout` (and the streams planned against it) hold for them.

use ash::vk;
use ash::vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::{SmallVec, smallvec};

use crate::command::Barrier;
use crate::depth_copy::DepthCopy;
use crate::target_layout::TargetWriter;

const DEPTH_TESTS: S = S::from_raw(S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw());

/// `VICTORY_DEPTH_COPY_LAYOUTS=1`: attachment and read-only layouts in the depth copy pass. Off by default. Asked once a copy, whose
/// last dependency brings both images back to the tracked layouts: the in-run A/B may flip it between copies.
fn asked() -> bool {
    use victory_core::ab::live::{Live, get};
    if let Some(on) = get(Live::DepthCopyLayouts) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DEPTH_COPY_LAYOUTS").is_ok_and(|v| v.trim() == "1"))
}

/// Whether `copy` may leave `GENERAL`: a barrier must reach every subresource its views name, or the ones it
/// leaves behind would be sampled or rendered in another layout than the descriptor and the attachment say.
pub(crate) fn optimal(copy: &DepthCopy) -> bool {
    asked() && eligible(copy)
}

fn eligible(copy: &DepthCopy) -> bool {
    copy.src_image != copy.dst_image
        && crate::target_layout::barriers_cover(copy.src_image)
        && crate::target_layout::barriers_cover(copy.dst_image)
}

/// What [`super::depth_copy::record`] records around its draw.
#[derive(Debug)]
pub(crate) struct Plan {
    /// The source's layout while it is sampled: what its descriptor must say.
    pub(crate) src_layout: L,
    /// The destination's layout while it is rendered, for both attachment planes.
    pub(crate) dst_layout: L,
    pub(crate) stencil_load: vk::AttachmentLoadOp,
    /// One dependency before the pass.
    pub(crate) before: [Barrier; 2],
    /// One dependency after it. The destination ends in `GENERAL`.
    pub(crate) after: SmallVec<[Barrier; 2]>,
}

/// What the attachment ops do to a destination found in `dst_was`. The fullscreen
/// triangle overwrites every pixel's depth in the render area, so only a stencil plane that is kept is read.
pub(crate) fn dst_access(dst_was: L, has_stencil: bool) -> A {
    if has_stencil && dst_was != L::UNDEFINED {
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    } else {
        A::DEPTH_STENCIL_ATTACHMENT_WRITE
    }
}

/// The plan of `copy` for images tracked as `src` and `dst`. `trace` is the ray tracing shader stage on a device
/// that has it, else none.
pub(crate) fn plan(copy: &DepthCopy, src: (L, TargetWriter), dst: (L, TargetWriter), optimal: bool, trace: S) -> Plan {
    let (src_was, src_writer) = src;
    let (dst_was, dst_writer) = dst;
    let src_aspect = crate::format::aspect(copy.src_format);
    let dst_aspect = crate::format::aspect(copy.dst_format);
    let has_stencil = crate::format::has_depth_and_stencil(copy.dst_format);
    // An untracked source is one the runtime made in `GENERAL` without saying so.
    let src_from = if src_was == L::UNDEFINED { L::GENERAL } else { src_was };
    let src_is_colour = src_aspect == vk::ImageAspectFlags::COLOR;
    let (src_layout, dst_layout) = match (optimal, src_is_colour) {
        (false, _) => (L::GENERAL, L::GENERAL),
        (true, true) => (L::SHADER_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        // Nothing says what layout an untracked depth image is really in: it stays where the old plan has it.
        (true, false) if src_was == L::UNDEFINED => (L::GENERAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        (true, false) => (L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    };
    let (mut src_stage, src_access) = if src_was == L::UNDEFINED || src_writer.is_empty() {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        src_writer.src_scope()
    };
    let (mut dst_stage, dst_src_access) = dst_writer.src_scope();
    // A layout change is a write: it also waits for earlier reads. The tracker counts draws and dispatches as
    // possible users of an image, but not copies out of it or traces.
    let readers = S::ALL_TRANSFER | trace;
    if src_layout != L::GENERAL {
        src_stage |= readers;
    }
    if dst_layout != L::GENERAL && dst_was != L::UNDEFINED {
        dst_stage |= readers;
    }
    let before = [
        Barrier::Image {
            image: copy.src_image,
            aspect: src_aspect,
            from: src_from,
            to: src_layout,
            src: src_stage,
            dst: S::FRAGMENT_SHADER,
            src_access,
            dst_access: A::SHADER_SAMPLED_READ,
        },
        Barrier::Image {
            image: copy.dst_image,
            aspect: dst_aspect,
            from: dst_was,
            to: dst_layout,
            src: dst_stage,
            dst: DEPTH_TESTS,
            src_access: dst_src_access,
            dst_access: dst_access(dst_was, has_stencil),
        },
    ];
    let users = S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    let depth_rw = A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let mut after = smallvec![Barrier::Image {
        image: copy.dst_image,
        aspect: dst_aspect,
        from: dst_layout,
        to: L::GENERAL,
        src: DEPTH_TESTS,
        dst: if optimal { users | trace } else { users },
        src_access: A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access: depth_rw
            | A::SHADER_READ
            | A::TRANSFER_READ
            | if optimal { A::TRANSFER_WRITE } else { A::NONE },
    }];
    if src_layout != L::GENERAL {
        // The copy only read it: no write to make available, but the change back must come before its next user,
        // the title's next UAV write to the twin included.
        after.push(Barrier::Image {
            image: copy.src_image,
            aspect: src_aspect,
            from: src_layout,
            to: src_from,
            src: S::FRAGMENT_SHADER,
            dst: users | trace,
            src_access: A::NONE,
            dst_access: A::SHADER_READ
                | A::SHADER_WRITE
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE
                | if src_is_colour { A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE } else { depth_rw },
        });
    }
    let stencil_load = if dst_was == L::UNDEFINED { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD };
    Plan { src_layout, dst_layout, stencil_load, before, after }
}

#[cfg(test)]
#[path = "depth_copy_plan_tests.rs"]
mod tests;
