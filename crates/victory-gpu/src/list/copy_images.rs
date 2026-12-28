//! `CopyTextureRegion`, texture to texture, recorded into the list's stream.
//!
//! A copy between two textures is GPU work: the source holds what passes and
//! compute wrote, which is not in console memory when the title records the
//! call. So it is a stream command ([`victory_vulkan::copy_region`]) and runs
//! in order on the card. Only a source that already is a Vulkan image can be
//! copied that way; a source whose texels live in console memory (a compute
//! pass wrote them by address) is refused by name.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use victory_vulkan::copy_region::ImageRegion;
use victory_vulkan::stream::{Command, handles};

use super::copies::CopyLocation;
use crate::object::This;

/// Copy `(source format, destination format)` pairs already logged once.
static SEEN: Mutex<Option<FxHashSet<(i32, i32)>>> = Mutex::new(None);
/// Single-slot lock-free cache for the most recently logged format pair.
static LAST_SEEN_PAIR: AtomicU64 = AtomicU64::new(u64::MAX);

#[inline]
fn pack_pair(a: i32, b: i32) -> u64 {
    (a as u32 as u64) | ((b as u32 as u64) << 32)
}

#[inline]
fn first_seen_pair(from_format: i32, to_format: i32) -> bool {
    let packed = pack_pair(from_format, to_format);
    if LAST_SEEN_PAIR.load(Ordering::Relaxed) == packed {
        return false;
    }
    let inserted = SEEN.lock().get_or_insert_default().insert((from_format, to_format));
    LAST_SEEN_PAIR.store(packed, Ordering::Relaxed);
    inserted
}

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
    super::stamp_late::settle(super::stamp_late::Why::Copy);
    let (dst_index, src_index) = (dst.footprint.offset as u32, src.footprint.offset as u32);
    let (dst_ptr, dst_desc) = crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    let (src_ptr, src_desc) = crate::resource::texture_memory(src.resource).ok_or("the source is no texture")?;
    let (d_mip, d_layer, d_w, d_h) =
        dst_desc.subresource(dst_index).ok_or("a destination subresource out of range")?;
    let (s_mip, s_layer, s_w, s_h) =
        src_desc.subresource(src_index).ok_or("a source subresource out of range")?;
    let [left, top, _, right, bottom, _] = source_box.copied().unwrap_or([0, 0, 0, s_w, s_h, 1]);
    if right <= left || bottom <= top || right > s_w || bottom > s_h {
        return Err("an empty or outside source box");
    }
    let Some((from, _, from_format, ..)) = crate::target::handles(src.resource) else {
        if super::copy_placed::on() {
            // Its texels may be in the image of a placed view of its memory (the
            // compressor's UAV): then the card copies image to image.
            use super::copy_placed::Sub;
            let subs = (
                Sub { mip: s_mip, layer: s_layer, width: s_w, height: s_h },
                Sub { mip: d_mip, layer: d_layer, width: d_w, height: d_h },
            );
            let boxed = [left, top, right, bottom];
            if let Some(done) = super::copy_placed::record_with(
                list, dst, dst_ptr, &dst_desc, (x, y), src, src_ptr, &src_desc, subs, boxed,
            )? {
                return Ok(done);
            }
        }
        // Its texels are in console memory (a compute pass wrote them by
        // address): the card copies the bytes, when they are the same bytes.
        return super::copy_memory::record_with(
            list,
            dst,
            dst_ptr,
            dst_desc,
            (d_mip, d_layer),
            (x, y, z),
            src_ptr,
            src_desc,
            (s_mip, s_layer, s_w, s_h),
            source_box,
        )
        .map(|()| "texture to texture (memory)");
    };
    let _held = crate::target::copied::begin(dst.resource);
    let (to, _, to_format, ..) = match crate::target::handles(dst.resource) {
        Some(h) => h,
        None => {
            // The destination is made now, as the GPU's: it is not filled from
            // its memory (`target::sampled_view` returns an existing image as is).
            let queue = crate::record::shared().ok_or("no recorder")?;
            crate::target::image(queue.device(), dst.resource, &dst_desc)
                .ok_or("the destination has no Vulkan shape")?;
            crate::target::handles(dst.resource).ok_or("the destination has no image")?
        }
    };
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
    drop(_held);
    crate::target::copied::mark_copy_dst(dst.resource as usize, dst_ptr as u64, &dst_desc, "copy_dst");
    let memory = (dst_ptr as u64, dst_ptr as u64 + crate::resource::texture_layout(&dst_desc).map_or(0, |l| l.size));
    let (sw, sh) = (right - left, bottom - top);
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
    let rect = (x, y, dw.min(d_w.saturating_sub(x)), dh.min(d_h.saturating_sub(y)));
    super::bake_witness::copied(list, dst.resource, memory, src.resource, d_mip, rect);
    if first_seen_pair(from_format, to_format) {
        tracing::info!(
            source = crate::resource::summary(src.resource),
            destination = crate::resource::summary(dst.resource),
            "a texture to texture copy is recorded"
        );
    }
    Ok("texture to texture (image)")
}

/// `CopyResource` / `CopyResourceX` on the Vulkan host: copies a whole buffer
/// or every `(mip, layer)` subresource of a 2D texture on the GPU.
pub(super) fn copy_resource(list: This, dst: This, src: This) {
    if dst.is_null() || src.is_null() || dst == src {
        return;
    }
    if let (Some((to, to_len)), Some((from, from_len))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) {
        let size = to_len.min(from_len);
        if size > 0 && to != from {
            super::record_call::copy_buffer(list, to as u64, 0, from as u64, 0, size);
            static BUF_N: AtomicU64 = AtomicU64::new(0);
            let n = BUF_N.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(n, size, "CopyResource (buffer) recorded");
            }
        }
        return;
    }
    let (Some((dst_ptr, dst_desc)), Some((_, src_desc))) = (
        crate::resource::texture_memory(dst),
        crate::resource::texture_memory(src),
    ) else {
        return;
    };
    super::stamp_late::settle(super::stamp_late::Why::Copy);
    let Some((from, _, from_format, ..)) = crate::target::handles(src) else {
        static NO_SRC: AtomicU64 = AtomicU64::new(0);
        let n = NO_SRC.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            tracing::warn!(
                n,
                source = crate::resource::summary(src),
                destination = crate::resource::summary(dst),
                "CopyResource source texture has no Vulkan image yet"
            );
        }
        return;
    };
    let _held = crate::target::copied::begin(dst);
    let (to, _, to_format, ..) = match crate::target::handles(dst) {
        Some(h) => h,
        None => {
            let Some(queue) = crate::record::shared() else {
                return;
            };
            if crate::target::image(queue.device(), dst, &dst_desc).is_none() {
                return;
            }
            let Some(h) = crate::target::handles(dst) else {
                return;
            };
            h
        }
    };
    if from == to {
        return;
    }
    if src_desc.dimension() != 3 || dst_desc.dimension() != 3 {
        static NON_2D: AtomicU64 = AtomicU64::new(0);
        let n = NON_2D.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            tracing::warn!(
                n,
                source = crate::resource::summary(src),
                destination = crate::resource::summary(dst),
                "CopyResource non-2D texture copy skipped"
            );
        }
        return;
    }
    let compatible = victory_vulkan::format::copy_image_formats_compatible(from_format, to_format);
    let mut sub_count = 0u32;
    if compatible {
        let Some(mut rec) = super::vulkan(list) else {
            return;
        };
        let stream = rec.stream_mut();
        let from_img = handles::image(from);
        let to_img = handles::image(to);
        let from_fmt = handles::format(from_format);
        let to_fmt = handles::format(to_format);
        for index in 0u32..4096 {
            let (Some((s_mip, s_layer, sw, sh)), Some((d_mip, d_layer, dw, dh))) =
                (src_desc.subresource(index), dst_desc.subresource(index))
            else {
                break;
            };
            if s_mip != d_mip || s_layer != d_layer {
                continue;
            }
            stream.push(Command::CopyImageRegion(ImageRegion {
                from: from_img,
                to: to_img,
                from_format: from_fmt,
                to_format: to_fmt,
                from_sub: (s_mip, s_layer),
                to_sub: (d_mip, d_layer),
                from_offset: (0, 0),
                to_offset: (0, 0),
                extent: (sw.min(dw), sh.min(dh)),
            }));
            sub_count += 1;
        }
    } else {
        let mut copies = smallvec::SmallVec::<[_; 8]>::new();
        for index in 0u32..4096 {
            let (Some((s_mip, s_layer, sw, sh)), Some((d_mip, d_layer, dw, dh))) =
                (src_desc.subresource(index), dst_desc.subresource(index))
            else {
                break;
            };
            if s_mip != d_mip || s_layer != d_layer {
                continue;
            }
            let extent = (sw.min(dw), sh.min(dh));
            if let Some(copy) = crate::target::cross_format_depth_copy(
                src,
                dst,
                (s_mip, s_layer),
                (d_mip, d_layer),
                (0, 0),
                (0, 0),
                extent,
            ) {
                copies.push(Command::CopyDepthFromImage(copy));
            } else {
                static UNSUP: Mutex<Option<FxHashSet<(i32, i32)>>> = Mutex::new(None);
                let first = UNSUP.lock().get_or_insert_default().insert((from_format, to_format));
                if first {
                    tracing::warn!(
                        from_format,
                        to_format,
                        source = crate::resource::summary(src),
                        destination = crate::resource::summary(dst),
                        "CopyResource cross-format texture copy unsupported"
                    );
                }
            }
        }
        if !copies.is_empty()
            && let Some(mut rec) = super::vulkan(list)
        {
            sub_count = copies.len() as u32;
            let stream = rec.stream_mut();
            for cmd in copies {
                stream.push(cmd);
            }
        }
    }
    if sub_count > 0 {
        drop(_held);
        crate::target::copied::mark_copy_dst(dst as usize, dst_ptr as u64, &dst_desc, "copy_resource_dst");
        static TEX_N: AtomicU64 = AtomicU64::new(0);
        let n = TEX_N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                n,
                from_format,
                to_format,
                sub_count,
                source = crate::resource::summary(src),
                destination = crate::resource::summary(dst),
                "CopyResource (texture) recorded"
            );
        }
    }
}
