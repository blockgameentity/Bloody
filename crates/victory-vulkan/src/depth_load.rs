//! The load op of a depth/stencil attachment at a pass open (`target_layout::depth_load_op`).

use ash::vk;

use crate::target_layout::load_op;

/// The same for a depth/stencil attachment: any defined layout holds the
/// title's depth, and D3D12 never discards it between passes. (A pass close
/// used to leave depth in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, which `load_op`
/// cleared: that wiped the depth prepass and the G-buffer's depth at every
/// later pass open and every reopen around a dispatch, so the tiled
/// lighting's depth slices and its `EQUAL` material-depth test read 0. A close
/// now moves depth to `GENERAL` like colour, `open_pass`; the rule stays for
/// any other defined layout a depth image is found in.)
pub fn depth_load_op(layout: vk::ImageLayout) -> vk::AttachmentLoadOp {
    if matches!(layout, vk::ImageLayout::UNDEFINED | vk::ImageLayout::PREINITIALIZED) || !depth_load_kept() {
        load_op(layout)
    } else {
        vk::AttachmentLoadOp::LOAD
    }
}

/// `VICTORY_DEPTH_LOAD=0`: the old rule (depth loads only from `GENERAL`).
fn depth_load_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DEPTH_LOAD").map_or(true, |v| v != "0"))
}
