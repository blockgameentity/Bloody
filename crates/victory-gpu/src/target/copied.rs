//! The images a texture-to-texture copy reads and writes, found by the memory
//! they stand for (`VICTORY_COPY_PLACED=1`, `list/copy_placed.rs`).
//!
//! A title texture's image is keyed by its resource object (committed views,
//! `View::Shader` / `View::Unordered`) or by its address (the console's placed
//! views, `View::Placed`, name memory and no object). The title's GPU texture
//! compressor writes BC blocks through a *placed* UAV, so they land in the
//! image keyed by the scratch texture's address, then copies each mip with
//! `CopyTextureRegion`, which names the *resource object* over that memory:
//! asked by the object, the source "had no Vulkan image" and every copy was
//! left out (AGENTS.md, "GPU work the recorder dropped").

use std::sync::atomic::Ordering;

use victory_vulkan::view_shape::ViewShape;

use super::{Plane, TARGETS, This, UPLOADED};
use crate::pipeline::placed_volatile;
use crate::resource::ResourceDesc;

/// What a copy needs of one side's image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopySide {
    pub(crate) key: usize,
    pub(crate) image: u64,
    pub(crate) format: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    /// Console mips the image does not hold (it starts at console mip `mip_shift`).
    pub(crate) mip_shift: u32,
}

fn has_key(key: usize) -> bool {
    key != 0 && TARGETS.contains(key)
}

/// The candidate keys of a texture at `addr`, in the order a copy asks them:
/// the resource object, then a GPU-written image starting at its memory with
/// its shape ([`crate::hazard::placed_owner`]), then the address itself.
pub(crate) fn keys_of(resource: This, addr: u64, desc: &ResourceDesc) -> [usize; 3] {
    if addr < 0x10000 {
        return [resource as usize, 0, 0];
    }
    [resource as usize, crate::hazard::placed_owner(addr, desc), addr as usize]
}

/// The key of the image holding `resource`'s texels now, if any.
pub(crate) fn existing_key(resource: This, addr: u64, desc: &ResourceDesc) -> Option<usize> {
    keys_of(resource, addr, desc).into_iter().find(|&k| has_key(k))
}

/// The key a copy's destination is written under: the image it already has,
/// else a new one, made the way the texture's views would make it so they
/// find it -- filled from its memory, so the levels and texels the copy does
/// not write keep what memory holds. Memory the title placed itself is read
/// through placed views (by address); anything else through its object.
pub(crate) fn destination_key(
    device: &victory_vulkan::device::Device,
    resource: This,
    addr: u64,
    desc: &ResourceDesc,
) -> Option<usize> {
    if let Some(key) = existing_key(resource, addr, desc) {
        return Some(key);
    }
    if addr >= 0x10000 && crate::resource::at_title_address(resource) {
        let seen = placed_volatile::seen(addr);
        let mut uploaded = false;
        super::sampled_placed_view(device, addr, desc, 0, Plane::Default, 0, ViewShape::PLAIN, &mut uploaded)?;
        if uploaded {
            // The copy goes into a new image: a record of the one before must not call it rewritten.
            placed_volatile::forget(addr, seen);
        }
        return has_key(addr as usize).then_some(addr as usize);
    }
    super::sampled_view(device, resource, 0, Plane::Default, 0, ViewShape::PLAIN)?;
    has_key(resource as usize).then_some(resource as usize)
}

/// One side's image, as a copy names it.
pub(crate) fn side(key: usize) -> Option<CopySide> {
    TARGETS.with_ref(key, |target| {
        target
            .last_used_frame
            .store(crate::frame::current(), Ordering::Relaxed);
        let d = target.image.description();
        CopySide {
            key,
            image: target.image.raw(),
            format: target.image.format_bits(),
            width: d.width,
            height: d.height,
            mips: d.mips,
            layers: d.layers,
            mip_shift: target.mip_shift,
        }
    })
}

/// After a copy into `key`'s image: its content is the GPU's now, not its
/// memory's, so it leaves the set of images made from memory (`UPLOADED`:
/// the LRU eviction would free it and the next bind would make it again from
/// memory that never held the copy; a mapped refresh would copy memory over
/// it). It stays in `MADE_FROM`, so a real change of that memory (the title
/// streams another texture into it) still makes it again.
pub(crate) fn written_by_copy(key: usize) {
    let was = UPLOADED.remove(key);
    if was {
        super::mapped::forget_shadow(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_addresses_have_only_the_object_key() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(71, 64, 64);
        let object = 0x1234_5000usize as This;
        assert_eq!(keys_of(object, 0x8000, &desc), [0x1234_5000, 0, 0]);
    }

    #[test]
    fn a_placed_texture_is_asked_by_object_then_address() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(71, 64, 64);
        let object = 0x1234_5000usize as This;
        let addr = 0x7f00_0010_0000u64;
        // No GPU-written alias tracked: the owner of a placed view is its address.
        assert_eq!(keys_of(object, addr, &desc), [0x1234_5000, addr as usize, addr as usize]);
        assert_eq!(existing_key(object, addr, &desc), None);
        assert_eq!(side(addr as usize), None);
    }
}
