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
    let key = {
        let uploaded = UPLOADED.lock();
        let Some(set) = uploaded.as_ref() else {
            return Level::NoImage;
        };
        match keys.iter().copied().find(|k| set.contains(k)) {
            Some(key) => key,
            None => return Level::NoImage,
        }
    };
    let Ok(wanted) = desc.vulkan_image() else {
        return Level::NoImage;
    };
    let targets = TARGETS.lock();
    let Some(target) = targets.as_ref().and_then(|t| t.get(&key)) else {
        return Level::NoImage;
    };
    let have = target.image.description();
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
    match victory_vulkan::upload::refresh_level(device, &target.image, mip, layer, rows) {
        Ok(()) => Level::Done(level),
        Err(why) => Level::Refused(why),
    }
}
