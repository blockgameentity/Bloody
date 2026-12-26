//! One level of a sampled image, made again after the GPU wrote that level
//! of its texture's memory.
//!
//! A sampled image is made from its texture's memory at its first bind, mip 0
//! only (`super::sampled_view`). When a copy on the card then fills the
//! texture's memory (`crate::texcopy`), the image keeps what the memory held
//! when it was made. This puts the rows the copy wrote into the image where
//! they go, with a host copy: no queue work, no transition, the other levels
//! keep what they have.

use victory_vulkan::device::Device;

use super::{TARGETS, UPLOADED};
use crate::resource::ResourceDesc;

/// What a refresh found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// The level reached the image: bytes copied.
    Done(u64),
    /// No image made from this memory: it will read the memory when it is
    /// made, which is after the copy, or it is not this texture's.
    NoImage,
    /// The rows are not the level's.
    Unreadable(&'static str),
    /// The driver refused.
    Refused(String),
}

/// Copies `rows` (the whole of mip `mip`, layer `layer`, tightly packed rows
/// of elements) into the image kept under the first of `keys` that has one
/// made from memory, if it is the image of `desc`.
pub(crate) fn refresh(
    device: &Device,
    keys: &[usize],
    desc: &ResourceDesc,
    (mip, layer): (u32, u32),
    rows: &[u8],
) -> Level {
    let Some(key) = keys.iter().copied().find(|&k| UPLOADED.contains(k)) else {
        return Level::NoImage;
    };
    let Ok(wanted) = desc.vulkan_image() else {
        return Level::NoImage;
    };
    let Some(image) = TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t.image)) else {
        return Level::NoImage;
    };
    let have = image.description();
    if (have.width, have.height, have.depth, have.format, have.mips)
        != (wanted.width, wanted.height, wanted.depth, wanted.format, wanted.mips)
    {
        return Level::NoImage;
    }
    let Some(level) = victory_vulkan::upload::level_bytes_3d(
        have.format,
        have.width,
        have.height,
        have.depth,
        mip,
    ) else {
        return Level::Unreadable("a format with no size");
    };
    if level != rows.len() as u64 {
        return Level::Unreadable("rows that are not the level's size");
    }
    match victory_vulkan::upload::refresh_level(device, &image, mip, layer, rows) {
        Ok(()) => Level::Done(level),
        Err(why) => Level::Refused(why),
    }
}

/// Copies the texels `(x, y, width, height)` of `mip0` (all of mip 0 of `desc` as packed rows; only the
/// rectangle is read) into the image kept under the first of `keys` that has one made from memory, if its
/// mip 0 has `desc`'s size.
///
/// # Safety
///
/// `mip0` must be readable for the whole of mip 0 of `desc`.
pub(crate) unsafe fn refresh_rect(
    device: &Device,
    keys: &[usize],
    desc: &ResourceDesc,
    mip0: *const u8,
    rect: (u32, u32, u32, u32),
) -> Level {
    use victory_vulkan::upload::byte_size;
    let Some(key) = keys.iter().copied().find(|&k| UPLOADED.contains(k)) else {
        return Level::NoImage;
    };
    let Some(image) = TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t.image)) else {
        return Level::NoImage;
    };
    let have = image.description();
    let bytes = byte_size(have.format, have.width, have.height);
    let same = desc.vulkan_image().is_ok_and(|w| {
        (w.width, w.height) == (have.width, have.height) && byte_size(w.format, w.width, w.height) == bytes
    });
    let Some(bytes) = bytes.filter(|_| same) else {
        return Level::NoImage;
    };
    // SAFETY: the image's mip 0 takes as many bytes as `desc`'s, which the caller vouches for.
    match unsafe { victory_vulkan::upload::refresh_region(device, &image, mip0, rect) } {
        Ok(()) => Level::Done(bytes),
        Err(why) => Level::Refused(why),
    }
}
