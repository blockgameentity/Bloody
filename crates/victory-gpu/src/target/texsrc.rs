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
    let candidates: Vec<(usize, ResourceDesc)> = {
        let uploaded = UPLOADED.lock();
        let descs = DESCRIPTIONS.lock();
        let (Some(uploaded), Some(descs)) = (uploaded.as_ref(), descs.as_ref()) else {
            return Vec::new();
        };
        uploaded
            .iter()
            .filter(|&&key| !seen.contains(&key))
            .filter_map(|&key| {
                let &desc = descs.get(&key)?;
                (!desc.gpu_writable()).then_some((key, desc))
            })
            .collect()
    };
    let mut out = Vec::new();
    for (key, desc) in candidates {
        if out.len() >= max {
            break;
        }
        let Some((image, from, mip_shift)) = TARGETS.with_ref(key, |t| (Arc::clone(&t.image), t.from, t.mip_shift)) else {
            continue;
        };
        let Some((start, end)) = super::made::span_of(key) else { continue };
        out.push(Source { key, desc, image, from, mip_shift, start, end });
    }
    out
}
