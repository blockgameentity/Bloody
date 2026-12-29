//! `CopyTextureRegion` from a texture whose image is keyed by its address
//! (`VICTORY_COPY_PLACED=1`, off by default).
//!
//! The title compresses textures on the GPU: `texturecompression:CS_Compress*`
//! (`CS_CompressBC1Mip0Fast` 586bfc5ab2fef008, `CS_CompressBC7Mip0` 521df83f655726e1, ...)
//! write each 4x4 block as one texel of a `R16G16B16A16_UINT` / `R32G32B32A32_UINT` scratch
//! texture with `image_store` through a *placed* UAV, then `CopyTextureRegion` puts the
//! blocks into the BC texture, mip by mip, or as a rectangle inside a larger atlas
//! (330x330 blocks at an offset of a 5808x5808 BC1 texture). D3D12 copies between formats of
//! one block size natively; so does `vkCmdCopyImage`, with the extent in source texels.
//!
//! The UAV's writes are in the image keyed by the scratch texture's address
//! (`target::storage_placed_view`), while the copy names the resource object over that
//! memory, which has no image of its own: [`super::copy_images`] took the source for one
//! whose texels are only in memory and left the copy out (or, with `VICTORY_COPY_MEMORY=1`,
//! snapshotted memory nobody wrote: "every snapshot read back all zero"). Here the source
//! is found by its address ([`crate::target::copied`]) and the copy is one stream command,
//! GPU only: no host retile, nothing on the submitting thread but the record. Rectangles
//! inside a larger mip are the same command with a destination offset.
//!
//! vodka (GPL-3.0, D3D12 host) does the same thing natively: every title texture is a host
//! texture and `copy_texture_region` (`crates/larp-gpu/src/list.rs`) records the title's
//! `CopyTextureRegion` on it as is, marking the destination host-written.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use victory_vulkan::copy_region::ImageRegion;
use victory_vulkan::stream::{Command, handles};

use super::copies::CopyLocation;
use crate::object::This;
use crate::target::copied::{self, CopySide};

#[cold]
fn init_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_COPY_PLACED").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// `VICTORY_COPY_PLACED=1`: find a copy's source image by its address. Off by default.
#[inline]
pub(super) fn on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_on(&ON),
    }
}

/// One side of a copy as the title states it: subresource `(mip, layer)` and that mip's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sub {
    pub(super) mip: u32,
    pub(super) layer: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// The `vkCmdCopyImage` region for a copy of `boxed` (`[left, top, right, bottom]` in
/// source texels) of `src` to `at` (destination texels) of `dst`, or why it cannot be one.
pub(super) fn plan(
    from: &CopySide,
    to: &CopySide,
    src: Sub,
    dst: Sub,
    [left, top, right, bottom]: [u32; 4],
    (x, y): (u32, u32),
) -> Result<ImageRegion, &'static str> {
    let ((sbw, sbh), (dbw, dbh)) = victory_vulkan::copy_region::size_compatible(from.format, to.format)
        .ok_or("formats of different texel-block sizes")?;
    let rel = |side: &CopySide, sub: Sub| -> Option<u32> {
        let rel = sub.mip.checked_sub(side.mip_shift)?;
        let fits = rel < side.mips
            && sub.layer < side.layers
            && (side.width >> rel).max(1) == sub.width
            && (side.height >> rel).max(1) == sub.height;
        fits.then_some(rel)
    };
    let s_rel = rel(from, src).ok_or("the source image is not the shape of the source")?;
    let d_rel = rel(to, dst).ok_or("the destination image is not the shape of the destination")?;
    if right <= left || bottom <= top || right > src.width || bottom > src.height {
        return Err("an empty or outside source box");
    }
    let (w, h) = (right - left, bottom - top);
    let edge_or_whole = |offset: u32, size: u32, block: u32, end: u32| {
        offset.is_multiple_of(block) && (size.is_multiple_of(block) || offset + size == end)
    };
    if !edge_or_whole(left, w, sbw, src.width) || !edge_or_whole(top, h, sbh, src.height) {
        return Err("a source box off the source's block grid");
    }
    // The destination texels the copy covers: whole blocks of the destination's format.
    let (span_x, span_y) = (w.div_ceil(sbw) * dbw, h.div_ceil(sbh) * dbh);
    if !x.is_multiple_of(dbw) || !y.is_multiple_of(dbh) {
        return Err("a destination offset off the destination's block grid");
    }
    if x + span_x > dst.width.next_multiple_of(dbw) || y + span_y > dst.height.next_multiple_of(dbh) {
        return Err("the rectangle is outside the destination mip");
    }
    Ok(ImageRegion {
        from: handles::image(from.image),
        to: handles::image(to.image),
        from_format: handles::format(from.format),
        to_format: handles::format(to.format),
        from_sub: (s_rel, src.layer),
        to_sub: (d_rel, dst.layer),
        from_offset: (left, top),
        to_offset: (x, y),
        extent: (w, h),
    })
}

/// The destination rectangle `(x, y, w, h)` in destination texels for a planned region,
/// scaled by source/destination block dimensions and clamped to the destination mip size.
pub(super) fn dst_rect(
    from_format: i32,
    to_format: i32,
    boxed: [u32; 4],
    at: (u32, u32),
    dst_size: (u32, u32),
) -> (u32, u32, u32, u32) {
    let (sw, sh) = (boxed[2] - boxed[0], boxed[3] - boxed[1]);
    let (dw, dh) = match (
        victory_vulkan::footprint::block_size(handles::format(from_format)),
        victory_vulkan::footprint::block_size(handles::format(to_format)),
    ) {
        (Some((sbx, sby, _)), Some((dbx, dby, _))) => (
            sw.div_ceil(sbx as u32) * dbx as u32,
            sh.div_ceil(sby as u32) * dby as u32,
        ),
        _ => (sw, sh),
    };
    (at.0, at.1, dw.min(dst_size.0.saturating_sub(at.0)), dh.min(dst_size.1.saturating_sub(at.1)))
}

/// Copies recorded by `(source format, destination format)`, and refusals by reason.
static RECORDED: Mutex<Option<rustc_hash::FxHashMap<(i32, i32), u64>>> = Mutex::new(None);
static TOTAL: AtomicU64 = AtomicU64::new(0);

/// Records the copy when the source has an image under its address, reusing
/// `texture_memory` pointers already fetched by the caller. `Ok(None)`: it has
/// none there either (the caller goes on as before).
#[allow(clippy::too_many_arguments)] // the copy's own parts
pub(super) fn record_with(
    list: This,
    dst: &CopyLocation,
    dst_ptr: *const u8,
    dst_desc: &crate::resource::ResourceDesc,
    at: (u32, u32),
    src: &CopyLocation,
    src_ptr: *const u8,
    src_desc: &crate::resource::ResourceDesc,
    subs: (Sub, Sub),
    boxed: [u32; 4],
) -> Result<Option<&'static str>, &'static str> {
    let Some(from_key) = copied::existing_key(src.resource, src_ptr as u64, src_desc) else {
        return Ok(None);
    };
    let queue = crate::record::shared().ok_or("no recorder")?;
    let to_key = copied::destination_key(queue.device(), dst.resource, dst_ptr as u64, dst_desc)
        .ok_or("the destination has no Vulkan image")?;
    if to_key == from_key {
        return Err("a copy inside one image");
    }
    let _held = copied::begin_key(to_key, dst.resource, dst_ptr as u64, dst_desc);
    let from = copied::side(from_key).ok_or("the source image went away")?;
    let to = copied::side(to_key).ok_or("the destination image went away")?;
    let region = plan(&from, &to, subs.0, subs.1, boxed, at)?;
    let mut recorded = super::vulkan(list).ok_or("no list")?;
    recorded.stream_mut().push(Command::CopyImageRegion(region));
    drop(recorded);
    copied::mark_copy_dst(to_key, dst_ptr as u64, dst_desc, "copy_placed_dst");
    drop(_held);
    let memory = (dst_ptr as u64, dst_ptr as u64 + crate::resource::texture_layout(dst_desc).map_or(0, |l| l.size));
    let rect = dst_rect(from.format, to.format, boxed, at, (subs.1.width, subs.1.height));
    super::bake_witness::copied(list, to_key as This, memory, from_key as This, region.to_sub.0, rect);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let n = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let first_of_pair = {
        let mut seen = RECORDED.lock();
        let k = seen.get_or_insert_default().entry((from.format, to.format)).or_default();
        *k += 1;
        *k == 1
    };
    if first_of_pair || n.is_power_of_two() {
        tracing::info!(
            n,
            source_key = format_args!("{from_key:#x}"),
            destination_key = format_args!("{to_key:#x}"),
            source_by_address = from_key != src.resource as usize,
            destination_by_address = to_key != dst.resource as usize,
            region = ?(region.from_sub, region.to_sub, region.from_offset, region.to_offset, region.extent),
            source = crate::resource::summary(src.resource),
            destination = crate::resource::summary(dst.resource),
            "copy_placed: a texture copy from an image found by its address is recorded"
        );
    }
    Ok(Some("texture to texture (placed image)"))
}

/// Records the copy when the source has an image under its address. `Ok(None)`: it has
/// none there either (the caller goes on as before).
#[allow(dead_code, clippy::too_many_arguments)] // the copy's own parts
pub(super) fn record(
    list: This,
    dst: &CopyLocation,
    at: (u32, u32),
    src: &CopyLocation,
    subs: (Sub, Sub),
    boxed: [u32; 4],
    src_desc: &crate::resource::ResourceDesc,
    dst_desc: &crate::resource::ResourceDesc,
) -> Result<Option<&'static str>, &'static str> {
    let (src_ptr, _) = crate::resource::texture_memory(src.resource).ok_or("the source is no texture")?;
    let (dst_ptr, _) = crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    record_with(list, dst, dst_ptr, dst_desc, at, src, src_ptr, src_desc, subs, boxed)
}

/// `copy_placed.recorded` and `copy_placed.recorded.<from>-><to>` (raw `VkFormat`s) for the counters file.
fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("copy_placed.recorded".into(), TOTAL.load(Ordering::Relaxed)));
    if let Some(map) = RECORDED.lock().as_ref() {
        let mut entries: Vec<_> = map.iter().map(|(&k, &v)| (k, v)).collect();
        entries.sort_unstable_by_key(|&(k, _)| k);
        for ((a, b), n) in entries {
            out.push((format!("copy_placed.recorded.{a}->{b}"), n));
        }
    }
}

#[cfg(test)]
#[path = "copy_placed_tests.rs"]
mod tests;
