//! `VICTORY_ATTACHMENTS_GENERAL=1` (default off, runtime, no warm): attachments stay in `GENERAL`.
//!
//! A target is in `GENERAL` between passes and went to `*_ATTACHMENT_OPTIMAL` and back around each. `GENERAL`
//! is valid for an attachment, so both transitions can be plain memory dependencies, which one global
//! barrier says for all targets of a pass.
//!
//! The recorder goes on tracking the attachment layouts, so load ops, the layout plan and every ordering
//! rule stay as they are. Only what the driver is told changes, in the three places that name such a
//! layout for a title's target: `CommandBuffer::barrier`, `CommandBuffer::begin_rendering_loads_split` and
//! `depth_copy`. Those must agree, so the switch is read once and is not one to flip in a run. The presenter's
//! passes have their own raw barriers and keep their layouts.
//!
//! Whether it is faster is the driver's business: AMD before RDNA3 may read or write a target in `GENERAL` with
//! less compression. Judge it by GPU time.

use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk::{self, ImageLayout as L};

static ON: AtomicU8 = AtomicU8::new(0);

pub(crate) fn enabled() -> bool {
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let set = std::env::var_os("VICTORY_ATTACHMENTS_GENERAL").is_none_or(|v| v != "0");
            ON.store(if set { 2 } else { 1 }, Ordering::Relaxed);
            set
        }
    }
}

/// The switch for a test (one process a test).
#[cfg(test)]
pub(crate) fn force(on: bool) {
    ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The layout the driver is told where the recorder tracks `layout`.
pub(crate) fn driver_layout(layout: L) -> L {
    match layout {
        L::COLOR_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL if enabled() => L::GENERAL,
        l => l,
    }
}

/// [`driver_layout`] for the image barriers of a call. Returns whether any changed.
pub(super) fn rewrite(images: &mut [vk::ImageMemoryBarrier2<'_>]) -> bool {
    if !enabled() {
        return false;
    }
    let mut changed = false;
    for i in images {
        let (old, new) = (driver_layout(i.old_layout), driver_layout(i.new_layout));
        changed |= (old, new) != (i.old_layout, i.new_layout);
        (i.old_layout, i.new_layout) = (old, new);
    }
    changed
}

/// Like [`rewrite`], also recording in `was_att` which entries originally named
/// an attachment layout (`COLOR_ATTACHMENT_OPTIMAL` or `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`).
pub(super) fn rewrite_tagged(
    images: &mut [vk::ImageMemoryBarrier2<'_>],
    was_att: &mut smallvec::SmallVec<[bool; 4]>,
) -> bool {
    let on = enabled();
    let mut changed = false;
    for i in images {
        let is_att = matches!(
            i.old_layout,
            L::COLOR_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        ) || matches!(
            i.new_layout,
            L::COLOR_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        was_att.push(is_att);
        if on {
            let (old, new) = (driver_layout(i.old_layout), driver_layout(i.new_layout));
            changed |= (old, new) != (i.old_layout, i.new_layout);
            (i.old_layout, i.new_layout) = (old, new);
        }
    }
    changed
}
