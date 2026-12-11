//! Depth-plane UAV twins (`victory-gpu` `target::depth_twin`) in a capture.
//!
//! A twin is a colour storage image the replay's own code made beside a depth
//! target (Vulkan has no storage depth images); the title's compute writes it
//! through storage views and a `CopyDepthFromImage` rasterises it into the depth
//! plane. Captures before twins were described (`wcap-1`) name the twin only in
//! those copies. [`recreate`] rebuilds such a twin from its copy: format and
//! read view from the command, size from the destination depth image.

use std::collections::BTreeSet;

use ash::vk;

use super::cmd::CmdRec;
use super::model::{ImageRec, Meta, ViewRec};
use crate::depth_copy::DepthCopyMode;

/// `STORAGE | SAMPLED | TRANSFER_DST`, as `Image::depth_twin_spec` makes a twin.
pub const TWIN_USAGE: u32 =
    vk::ImageUsageFlags::STORAGE.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw();

/// A twin's label starts with this (the replay zero-fills a twin with no contents).
pub const LABEL: &str = "depth twin";

/// The gaps a capture writer records for handles the commands name and no table holds.
const IMAGE_GAP: &str = "image(s) the commands name are not title targets";
const VIEW_GAP: &str = "view(s) the commands name are unknown";

/// The mode a copy's raw `mode` field names.
pub fn mode_of(raw: u32) -> DepthCopyMode {
    match raw {
        1 => DepthCopyMode::Steps16,
        2 => DepthCopyMode::Stencil8,
        _ => DepthCopyMode::Float,
    }
}

/// Adds every twin a `CopyDepthFromImage` reads and the tables lack, with the
/// view the copy reads it through; then, if no command names an unknown image
/// or view any more, drops the writer's two "commands name ..." gaps and
/// recomputes `complete`. Returns what it did, one line each (empty: nothing).
pub fn recreate(meta: &mut Meta, submissions: &[Vec<CmdRec>]) -> Vec<String> {
    let mut images: BTreeSet<u64> = meta.images.iter().map(|i| i.handle).collect();
    let mut views: BTreeSet<u64> = meta.views.iter().map(|v| v.handle).collect();
    let (mut made_images, mut made_views) = (0usize, 0usize);
    for c in submissions.iter().flatten() {
        let CmdRec::CopyDepthFromImage { src_image, src_view, src_format, dst_image, mode, .. } = c else { continue };
        if !images.contains(src_image) {
            let Some(dst) = meta.images.iter().find(|i| i.handle == *dst_image) else { continue };
            let rec = ImageRec {
                handle: *src_image,
                format: *src_format,
                width: dst.width,
                height: dst.height,
                kind: "2d".into(),
                depth: 1,
                mips: 1,
                layers: 1,
                usage: TWIN_USAGE,
                layout: 0,
                phase: String::new(),
                label: format!("{LABEL} of image {dst_image:#x} (recreated from its copy)"),
                content: None,
            };
            meta.images.push(rec);
            images.insert(*src_image);
            made_images += 1;
        }
        if !views.contains(src_view) {
            let format = mode_of(*mode).twin_view_formats().0.as_raw();
            meta.views.push(twin_view(*src_view, *src_image, format));
            views.insert(*src_view);
            made_views += 1;
        }
    }
    if made_images + made_views == 0 {
        return Vec::new();
    }
    let mut out = vec![format!(
        "recreated {made_images} depth twin image(s) and {made_views} view(s) from the copies that read them (an older capture did not describe them); they start zeroed"
    )];
    if all_named(meta, submissions) {
        let before = meta.not_captured.len();
        meta.not_captured.retain(|g| !g.contains(IMAGE_GAP) && !g.contains(VIEW_GAP));
        if meta.not_captured.len() != before {
            out.push(format!("dropped {} gap(s) about unknown command handles: every handle now resolves", before - meta.not_captured.len()));
        }
        meta.complete = meta.not_captured.is_empty() && meta.unsupported_commands.is_empty();
    }
    let twins: BTreeSet<u64> = meta.images.iter().filter(|i| i.label.starts_with(LABEL)).map(|i| i.handle).collect();
    let unwired = !meta.storage_slots.iter().any(|s| meta.views.iter().any(|v| v.handle == s.1 && twins.contains(&v.image)));
    if unwired {
        out.push("WARNING: no storage slot names a twin, so the compute writes that fill them in the frame are not replayed: the depth planes they are copied into read zero".into());
    }
    out
}

/// A twin view: every mip and layer of `image`, read as `format`.
pub fn twin_view(handle: u64, image: u64, format: i32) -> ViewRec {
    ViewRec { handle, image, role: "cast".into(), format, base_mip: 0, mips: 1, base_layer: 0, layers: 1, aspect: vk::ImageAspectFlags::COLOR.as_raw() }
}

/// Whether every image and view the commands name is in the tables.
fn all_named(meta: &Meta, submissions: &[Vec<CmdRec>]) -> bool {
    let refs = super::decode::Refs::default();
    refs.note(submissions.iter().flatten());
    let images: BTreeSet<u64> = meta.images.iter().map(|i| i.handle).collect();
    let views: BTreeSet<u64> = meta.views.iter().map(|v| v.handle).collect();
    refs.images.borrow().iter().all(|i| images.contains(i)) && refs.views.borrow().iter().all(|v| views.contains(v))
}
