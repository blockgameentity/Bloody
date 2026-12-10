//! What the texture-release path (`devmem::texrel`) may ask of the target table: read-only uploaded
//! textures with their image, shape and title-memory span. Kept apart from `target.rs` (line cap).

use std::collections::HashSet;
use std::sync::Arc;

use victory_vulkan::image::Image;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};
use crate::resource::ResourceDesc;

pub(crate) struct Source {
    pub key: usize,
    pub desc: ResourceDesc,
    pub image: Arc<Image>,
    /// First level whose content came from memory / mips dropped from the image's front.
    pub from: u32,
    pub mip_shift: u32,
    /// The resource's title-memory span.
    pub start: u64,
    pub end: u64,
}

/// Up to `max` uploaded read-only textures not in `seen`.
pub(crate) fn sources(seen: &HashSet<usize>, max: usize) -> Vec<Source> {
    let targets = TARGETS.lock();
    let uploaded = UPLOADED.lock();
    let descs = DESCRIPTIONS.lock();
    let (Some(targets), Some(uploaded), Some(descs)) = (targets.as_ref(), uploaded.as_ref(), descs.as_ref()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &key in uploaded {
        if out.len() >= max {
            break;
        }
        if seen.contains(&key) {
            continue;
        }
        let (Some(t), Some(&desc)) = (targets.get(&key), descs.get(&key)) else { continue };
        if desc.gpu_writable() {
            continue;
        }
        let Some((start, end)) = super::made::span_of(key) else { continue };
        out.push(Source { key, desc, image: Arc::clone(&t.image), from: t.from, mip_shift: t.mip_shift, start, end });
    }
    out
}
