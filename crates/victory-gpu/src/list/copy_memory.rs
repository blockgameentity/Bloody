//! `CopyTextureRegion` between two textures that live in title memory.
//!
//! The title's GPU texture compressor writes BC blocks as the texels of a
//! UAV texture (by address, in the card's work) and copies each mip into the
//! BC texture. Neither side has a Vulkan image, so [`copy_images`] cannot
//! copy them, and the two are tiled by different swizzle modes (the UAV
//! texture `256B_D`, the BC texture `4KB_S`), so a copy of bytes would put
//! them in the wrong places.
//!
//! What the card can do in order with the work that wrote the source is
//! snapshot it: a `vkCmdCopyBuffer` of the source's memory, up to the mip,
//! into a staging buffer, recorded into the list's stream where the title
//! called the copy. The snapshot is taken then, not later, because the title
//! writes the next texture into the same scratch texture right after. The
//! rest is the host's, once the queue has completed the submission
//! ([`crate::texcopy`]): detile the snapshot, tile it into the destination's
//! memory, copy the rows into its image. No host wait is added to the title's
//! path.
//!
//! [`copy_images`]: super::copy_images

use victory_vulkan::copy_memory::MemoryCopy;
use victory_vulkan::stream::{Command, handles::buffer};

use super::copies::CopyLocation;
use crate::object::This;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    All,
    Import,
    Take,
    Gpu,
    Host,
}

#[inline]
fn part_mode() -> Part {
    static PART: std::sync::OnceLock<Part> = std::sync::OnceLock::new();
    *PART.get_or_init(|| match std::env::var("VICTORY_COPY_MEMORY_PART").ok().as_deref() {
        Some("import") => Part::Import,
        Some("take") => Part::Take,
        Some("gpu") => Part::Gpu,
        Some("host") => Part::Host,
        _ => Part::All,
    })
}

/// Records the snapshot of `src`'s subresource for `dst`'s, reusing metadata
/// already fetched by `copy_images`, or says why the two are not the same rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_with(
    list: This,
    dst: &CopyLocation,
    dst_ptr: *const u8,
    dst_desc: crate::resource::ResourceDesc,
    (d_mip, d_layer): (u32, u32),
    (x, y, z): (u32, u32, u32),
    src_ptr: *const u8,
    src_desc: crate::resource::ResourceDesc,
    (s_mip, s_layer, s_w, s_h): (u32, u32, u32, u32),
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    if !super::copy_vulkan::memory_copies_on() {
        return Err("off unless VICTORY_COPY_MEMORY=1");
    }
    // Only a whole mip is rows `Layout::tile` can place.
    if (x, y, z) != (0, 0, 0) {
        return Err("a rectangle inside a larger mip");
    }
    let [left, top, _, right, bottom, _] = source_box.copied().unwrap_or([0, 0, 0, s_w, s_h, 1]);
    if (left, top, right, bottom) != (0, 0, s_w, s_h) {
        return Err("part of the source mip");
    }
    if src_ptr.is_null() || dst_ptr.is_null() {
        return Err("a texture with no memory");
    }
    let layout = |desc: &crate::resource::ResourceDesc| crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
    let (Some(src_layout), Some(dst_layout)) = (layout(&src_desc), layout(&dst_desc)) else {
        return Err("a texture whose layout is not known");
    };
    let plan = super::copy_plan::plan(&src_layout.planes[0].layout, (s_mip, s_layer), &dst_layout.planes[0].layout, (d_mip, d_layer))?;
    let queue = crate::record::shared().ok_or("no recorder")?;
    // `VICTORY_COPY_MEMORY_PART=import|take|gpu|host` runs one part only, to say which
    // part a difference in a run comes from.
    let part = part_mode();
    if part == Part::Import {
        let _ = crate::resource::device_span(src_ptr as u64);
        return Err("probe: import only");
    }
    if part == Part::Take {
        let staging = crate::texcopy::take(queue.device(), plan.snapshot)?;
        crate::texcopy::give(staging);
        return Err("probe: take only");
    }
    let staging = crate::texcopy::take(queue.device(), plan.snapshot)?;
    let mut pieces = match pieces(src_ptr as u64, plan.snapshot, &staging) {
        Ok(pieces) => pieces,
        Err(why) => {
            crate::texcopy::give(staging);
            return Err(why);
        }
    };
    if part == Part::Gpu {
        crate::texcopy::give(staging);
        let mut recorded = super::vulkan(list).ok_or("no list")?;
        let stream = recorded.stream_mut();
        for piece in pieces {
            stream.push(Command::CopyMemory(piece));
        }
        return Ok(());
    }
    if part == Part::Host {
        pieces.clear();
        pieces.push(MemoryCopy { src: buffer(0), src_offset: 0, dst: buffer(0), dst_offset: 0, size: 0, note: 0 });
    }
    // The last piece carries what the submission path needs to put the mip in
    // place once the card has run it.
    if let Some(last) = pieces.last_mut() {
        last.note = crate::texcopy::register(crate::texcopy::Job {
            staging,
            snapshot: plan.snapshot,
            src_desc,
            src_sub: (s_mip, s_layer),
            dst_resource: dst.resource as usize,
            dst_memory: dst_ptr as usize,
            dst_desc,
            dst_sub: (d_mip, d_layer),
        });
    }
    let mut recorded = super::vulkan(list).ok_or("no list")?;
    let stream = recorded.stream_mut();
    for piece in pieces {
        stream.push(Command::CopyMemory(piece));
    }
    Ok(())
}

/// Records the snapshot of `src`'s subresource for `dst`'s, or says why the
/// two are not the same rows.
#[allow(dead_code)]
pub(super) fn record(
    list: This,
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    let (dst_index, src_index) = (dst.footprint.offset as u32, src.footprint.offset as u32);
    let (dst_ptr, dst_desc) = crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    let (src_ptr, src_desc) = crate::resource::texture_memory(src.resource).ok_or("the source is no texture")?;
    let (d_mip, d_layer, ..) = dst_desc.subresource(dst_index).ok_or("a destination subresource out of range")?;
    let src_sub = src_desc.subresource(src_index).ok_or("a source subresource out of range")?;
    record_with(list, dst, dst_ptr, dst_desc, (d_mip, d_layer), at, src_ptr, src_desc, src_sub, source_box)
}

/// `bytes` of the title memory at `from`, as copies into `staging`: one,
/// unless the range crosses the end of an import.
fn pieces(
    from: u64,
    bytes: u64,
    staging: &victory_vulkan::copy_memory::Staging,
) -> Result<smallvec::SmallVec<[MemoryCopy; 2]>, &'static str> {
    let mut out = smallvec::SmallVec::new();
    let mut done = 0;
    while done < bytes {
        let a = crate::resource::device_span(from + done).ok_or("the source is in no mirrored heap or importable range")?;
        let size = (bytes - done).min(a.2);
        if size == 0 {
            return Err("a buffer with no room left");
        }
        out.push(MemoryCopy { src: buffer(a.0), src_offset: a.1, dst: staging.buffer(), dst_offset: done, size, note: 0 });
        done += size;
    }
    Ok(out)
}
