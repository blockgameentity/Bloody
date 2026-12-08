//! `CopyTextureRegion`, texture to texture, recorded into the list's stream.
//!
//! A copy between two textures is GPU work: the source holds what passes and
//! compute wrote, which is not in console memory when the title records the
//! call. So it is a stream command ([`victory_vulkan::copy_region`]) and runs
//! in order on the card. Only a source that already is a Vulkan image can be
//! copied that way; a source whose texels live in console memory (a compute
//! pass wrote them by address) is refused by name.

use std::collections::HashMap;

use parking_lot::Mutex;
use victory_vulkan::copy_region::ImageRegion;
use victory_vulkan::stream::{Command, handles};

use super::copies::CopyLocation;
use crate::object::This;

/// Copies recorded, by `(source format, destination format)`.
static SEEN: Mutex<Option<HashMap<(i32, i32), u64>>> = Mutex::new(None);

/// Records the copy into `list`'s stream, or says why not.
pub(super) fn texture_to_texture(
    list: This,
    dst: &CopyLocation,
    (x, y, z): (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<&'static str, &'static str> {
    if z != 0 {
        return Err("a texture copy into a slice of a volume");
    }
    // A subresource location's index is the union's first dword.
    let (dst_index, src_index) = (dst.footprint.offset as u32, src.footprint.offset as u32);
    let (_, dst_desc) = crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    let (_, src_desc) = crate::resource::texture_memory(src.resource).ok_or("the source is no texture")?;
    let (d_mip, d_layer, ..) = dst_desc.subresource(dst_index).ok_or("a destination subresource out of range")?;
    let (s_mip, s_layer, s_w, s_h) =
        src_desc.subresource(src_index).ok_or("a source subresource out of range")?;
    let [left, top, _, right, bottom, _] = source_box.copied().unwrap_or([0, 0, 0, s_w, s_h, 1]);
    if right <= left || bottom <= top || right > s_w || bottom > s_h {
        return Err("an empty or outside source box");
    }
    if !crate::target::has(src.resource) {
        // Its texels are in console memory (a compute pass wrote them by
        // address): the card copies the bytes, when they are the same bytes.
        return super::copy_memory::record(list, dst, (x, y, z), src, source_box).map(|()| "texture to texture (memory)");
    }
    if !crate::target::has(dst.resource) {
        // The destination is made now, as the GPU's: it is not filled from
        // its memory (`target::sampled_view` returns an existing image as is).
        let queue = crate::record::shared().ok_or("no recorder")?;
        crate::target::image(queue.device(), dst.resource, &dst_desc)
            .ok_or("the destination has no Vulkan shape")?;
    }
    let (from, _, from_format, ..) = crate::target::handles(src.resource).ok_or("the source has no image")?;
    let (to, _, to_format, ..) = crate::target::handles(dst.resource).ok_or("the destination has no image")?;
    if !victory_vulkan::format::copy_image_formats_compatible(from_format, to_format) {
        let Some(copy) = crate::target::cross_format_depth_copy(
            src.resource,
            dst.resource,
            (s_mip, s_layer),
            (d_mip, d_layer),
            (left, top),
            (x, y),
            (right - left, bottom - top),
        ) else {
            return Err("a cross-format depth copy needs a staging pass");
        };
        let mut recorded = super::vulkan(list).ok_or("no list")?;
        recorded.stream_mut().push(Command::CopyDepthFromImage(copy));
        return Ok("depth to depth (pass)");
    }
    let region = ImageRegion {
        from: handles::image(from),
        to: handles::image(to),
        from_format: handles::format(from_format),
        to_format: handles::format(to_format),
        from_sub: (s_mip, s_layer),
        to_sub: (d_mip, d_layer),
        from_offset: (left, top),
        to_offset: (x, y),
        extent: (right - left, bottom - top),
    };
    let mut recorded = super::vulkan(list).ok_or("no list")?;
    recorded.stream_mut().push(Command::CopyImageRegion(region));
    drop(recorded);
    let n = {
        let mut seen = SEEN.lock();
        let n = seen.get_or_insert_default().entry((from_format, to_format)).or_default();
        *n += 1;
        *n
    };
    if n == 1 {
        tracing::info!(
            source = crate::resource::summary(src.resource),
            destination = crate::resource::summary(dst.resource),
            "a texture to texture copy is recorded"
        );
    }
    Ok("texture to texture (image)")
}
