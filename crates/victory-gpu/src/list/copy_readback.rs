//! `CopyTextureRegion` from a texture into a buffer: a read back.
//!
//! The title copies a render target into a buffer it will read once its
//! fence says the card is past the copy (the exposure the next frame is
//! computed from, a GPU-built histogram, a screenshot). On this host the
//! buffer is title memory the queue imported, and the copy is a
//! `vkCmdCopyImageToBuffer` into it, in the stream where the title recorded
//! it: ordered after the pass that drew the target, done by the time the
//! queue's timeline reaches the title's fence, and no host wait of ours.
//!
//! Only an image the GPU owns is read back this way. A texture with no
//! image holds its texels in console memory in the console's tiled layout,
//! which the card cannot untile into rows here; an image made *from* memory
//! is a copy of what the memory holds, not the other way round.

use victory_vulkan::copy_memory::{ImageToBuffer, row_length};
use victory_vulkan::stream::{
    Command,
    handles::{buffer, format, image},
};

use super::copies::CopyLocation;
use crate::object::This;

#[cold]
fn init_readbacks_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_COPY_READBACK").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether `CopyTextureRegion` GPU-image-to-buffer readbacks are enabled
/// (default ON so exposure/histogram readbacks reach the title's buffers;
/// set `VICTORY_COPY_READBACK=0` to disable).
#[inline]
fn readbacks_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_readbacks_on(&ON),
    }
}

/// Records the read back into `list`'s stream, or says why not.
pub(super) fn record(
    list: This,
    dst: &CopyLocation,
    (x, y, z): (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    if !readbacks_on() {
        return Err("off via VICTORY_COPY_READBACK=0");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a read back to a corner other than the footprint's");
    }
    let (_, src_desc) = crate::resource::texture_memory(src.resource).ok_or("the source is no texture")?;
    let (mip, layer, s_w, s_h) = src_desc
        .subresource(src.footprint.offset as u32)
        .ok_or("a source subresource out of range")?;
    let [left, top, _, right, bottom, _] = source_box.copied().unwrap_or([0, 0, 0, s_w, s_h, 1]);
    if right <= left || bottom <= top || right > s_w || bottom > s_h {
        return Err("an empty or outside source box");
    }
    let (w, h) = (right - left, bottom - top);
    super::stamp_late::settle(super::stamp_late::Why::Copy);
    let Some((raw, _, bits, ..)) = crate::target::handles(src.resource) else {
        return Err("the source has no Vulkan image: its texels are in console memory");
    };
    if crate::target::made_from_memory(src.resource) {
        return Err("the source image was made from memory: the memory is the answer, not the image");
    }
    let vk_format = format(bits);
    let (block_w, block_h, element) =
        victory_vulkan::footprint::block_size(vk_format).ok_or("a source format with no size (depth or video)")?;
    let (fmt, width, height, depth, pitch) = dst.footprint.parts();
    let (foot_element, foot_block) = crate::resource::element(fmt).ok_or("a footprint format with no size")?;
    if (u64::from(block_w), u64::from(block_h), element) != (foot_block, foot_block, foot_element) {
        return Err("a footprint of another element size than the image");
    }
    if depth > 1 || width < w || height < h {
        return Err("a footprint smaller than the rectangle, or a volume");
    }
    let row = row_length(u64::from(pitch), element, block_w, w).ok_or("a row pitch that is not whole blocks")?;
    let at = crate::resource::buffer_address(dst.resource).ok_or("the destination is no buffer")?;
    let rows = u64::from(h.div_ceil(block_h));
    let needed = u64::from(pitch) * (rows - 1) + u64::from(w.div_ceil(block_w)) * element;
    let dst_va = at.checked_add(dst.footprint.offset).ok_or("the destination offset overflowed")?;
    crate::phys::vram_tiles_wait::note_view(dst_va, needed);
    crate::phys::vram_tiles::written::note_range(dst_va, needed);
    crate::gpu_writes::note(dst_va, needed);
    let place = crate::resource::device_span(dst_va)
        .ok_or("the destination is in no mirrored heap or importable range")?;
    if place.2 < needed {
        return Err("the destination's buffer ends before the read back does");
    }
    let copy = ImageToBuffer::rect(image(raw), vk_format, (w, h), buffer(place.0), place.1)
        .sub(mip, layer)
        .at(left, top)
        .row_length(row);
    super::vulkan(list).ok_or("no list")?.stream_mut().push(Command::CopyImageToBuffer(copy));
    Ok(())
}
