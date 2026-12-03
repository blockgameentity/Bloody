//! `CopyTextureRegion` on the Vulkan host: a buffer's rows into a texture.
//!
//! On Linux this call did nothing at all, and Scaleform fills its glyph
//! cache (a 2048x2048 `A8_UNORM` texture) exactly this way: each new glyph is
//! rasterised into an upload buffer and copied into its cell. The cache's
//! image was made once, at the first draw that sampled it, so every glyph
//! added later was missing and the text drew as boxes.
//!
//! The copy is done the console's way: into the texture's own memory, which
//! is what this backend uploads a sampled texture from (mip 0, tightly
//! packed). The rectangle is then copied into the texture's image if one was
//! already made from memory ([`crate::target::refresh`]); an image made later
//! reads the memory whole. It runs when the title records the copy: the
//! source rows are the ones the title wrote before recording, which is the
//! only order a title can rely on for an upload buffer it fills itself.
//!
//! Only a buffer (placed footprint) to subresource 0 is done here; a texture
//! to texture copy is a stream command (`copy_images`); a read back is
//! counted and left out.

use std::sync::atomic::{AtomicU64, Ordering};

use super::copies::CopyLocation;
use crate::object::This;

/// `D3D12_TEXTURE_COPY_TYPE`: a subresource index, or a placed footprint.
const SUBRESOURCE: u32 = 0;
const FOOTPRINT: u32 = 1;

/// Copies done, and copies left out (by why, the first few).
static DONE: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// `CopyTextureRegion` for the Vulkan host.
pub(super) fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null is tolerated), and a box
    // when it copies part of the source.
    let (dst, src, source_box) = unsafe { (dst.as_ref(), src.as_ref(), source_box.as_ref()) };
    let (Some(dst), Some(src)) = (dst, src) else {
        return;
    };
    let done = match (dst.kind, src.kind) {
        (SUBRESOURCE, SUBRESOURCE) => super::copy_images::texture_to_texture(this, dst, (x, y, z), src, source_box),
        (SUBRESOURCE, FOOTPRINT) => buffer_to_texture(dst, (x, y, z), src, source_box),
        (FOOTPRINT, _) => Err("a read back (texture to buffer)"),
        _ => Err("an unknown copy location type"),
    };
    if let Err(why) = done {
        let n = LEFT_OUT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                why,
                destination_kind = dst.kind,
                source_kind = src.kind,
                destination = crate::resource::summary(dst.resource),
                source = crate::resource::summary(src.resource),
                destination_image = crate::target::has(dst.resource),
                source_image = crate::target::has(src.resource),
                "a texture copy left out"
            );
        }
        return;
    }
    let n = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(n, "buffer to texture copies done");
    }
}

/// The copy, or why it is not done.
fn buffer_to_texture(
    dst: &CopyLocation,
    (x, y, z): (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    if dst.kind != SUBRESOURCE || src.kind != FOOTPRINT {
        return Err("not a buffer to texture copy");
    }
    // A subresource location's index is the union's first dword.
    if dst.footprint.offset as u32 != 0 || z != 0 {
        return Err("a subresource other than mip 0 of layer 0");
    }
    let (texture, desc) =
        crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    let image = desc.vulkan_image().map_err(|_| "the destination has no Vulkan shape")?;
    let buffer = crate::resource::buffer_address(src.resource).ok_or("the source is no buffer")?;
    let (format, width, height, _depth, pitch) = src.footprint.parts();
    let (element, block) = crate::resource::element(format).ok_or("a format with no size")?;
    let block = block as u32;
    let [left, top, _front, right, bottom, _back] =
        source_box.copied().unwrap_or([0, 0, 0, width, height, 1]);
    if right <= left || bottom <= top || right > width || bottom > height {
        return Err("an empty or outside source box");
    }
    let (w, h) = (right - left, bottom - top);
    if x + w > image.width || y + h > image.height {
        return Err("the rectangle is outside the destination");
    }
    // Rows of blocks, on both sides.
    let rows = u64::from(h.div_ceil(block));
    let row_bytes = u64::from(w.div_ceil(block)) * element;
    let dst_row = u64::from(image.width.div_ceil(block)) * element;
    let mip0 = dst_row * u64::from(image.height.div_ceil(block));
    let from = buffer + src.footprint.offset + u64::from(top / block) * u64::from(pitch)
        + u64::from(left / block) * element;
    let to = texture as u64 + u64::from(y / block) * dst_row + u64::from(x / block) * element;
    let last = (rows - 1) * u64::from(pitch) + row_bytes;
    if crate::resource::readable_end(from).is_none_or(|end| from + last > end) {
        return Err("the source rows are not readable");
    }
    if crate::resource::readable_end(texture as u64).is_none_or(|end| texture as u64 + mip0 > end) {
        return Err("the destination's mip 0 is not mapped");
    }
    for r in 0..rows {
        // SAFETY: both ranges were checked above: the source rows lie in
        // readable memory, the destination rows inside mip 0 of the
        // texture's own memory, and the two are different resources.
        unsafe {
            std::ptr::copy(
                (from + r * u64::from(pitch)) as *const u8,
                (to + r * dst_row) as *mut u8,
                row_bytes as usize,
            );
        }
    }
    let Some(queue) = crate::record::shared() else {
        return Ok(());
    };
    let keys = [dst.resource as usize, texture as usize];
    // SAFETY: `texture` is readable for the whole of mip 0 (checked above).
    let refreshed = unsafe {
        crate::target::refresh(queue.device(), &keys, texture, (x, y, w, h))
    };
    if let Some(Err(why)) = refreshed {
        tracing::warn!(%why, "a copied rectangle did not reach its image");
    }
    Ok(())
}
