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
        filled(addr, |uploaded| {
            super::sampled_placed_view(device, addr, desc, 0, Plane::Default, 0, ViewShape::PLAIN, uploaded)
        })?;
        return has_key(addr as usize).then_some(addr as usize);
    }
    super::sampled_view(device, resource, 0, Plane::Default, 0, ViewShape::PLAIN)?;
    has_key(resource as usize).then_some(resource as usize)
}

/// Runs `make` for the texture at `addr`. If it filled a new image, the record of the one before is
/// forgotten (it must not call the copy's image rewritten), but not one another thread made meanwhile.
fn filled<R>(addr: u64, make: impl FnOnce(&mut bool) -> Option<R>) -> Option<R> {
    let seen = placed_volatile::seen(addr);
    let mut uploaded = false;
    let made = make(&mut uploaded)?;
    if uploaded {
        placed_volatile::forget(addr, seen);
    }
    Some(made)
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

/// A texture held for a copy ([`begin`]).
#[must_use]
pub(crate) struct Held {
    _claim: super::prep::Claim,
}

/// Call before a copy into the committed texture `resource` is recorded, and hold the answer until the copy is in the list: no other thread
/// makes or judges the image meanwhile, an upload into it that was running is over, and what the texture's memory went through before
/// the copy cannot undo it later (`made_copied.rs`).
pub(crate) fn begin(resource: This) -> Option<Held> {
    begin_with(resource as usize, || {
        if let Some(recorder) = crate::record::shared() {
            // Filled from its memory: the levels the copy does not write show it.
            super::sampled_view(recorder.device(), resource, 0, Plane::Default, 0, ViewShape::PLAIN);
        }
    })
}

/// Returns the recorded title memory span `(start, end)` behind `key`'s image, if known.
pub(crate) fn memory_span(key: usize) -> Option<(u64, u64)> {
    super::made::span_of_made(key)
}

/// Calls [`begin_with`] for a copy destination identified by image key `key` (either a
/// resource object or a placed address), settling any older memory marks before the copy
/// and keeping the texture claimed until the returned [`Held`] drops.
pub(crate) fn begin_key(
    key: usize,
    resource: This,
    addr: u64,
    desc: &ResourceDesc,
) -> Option<Held> {
    begin_with(key, || {
        if let Some(recorder) = crate::record::shared() {
            if key as u64 == addr && addr >= 0x10000 {
                filled(addr, |uploaded| {
                    super::sampled_placed_view(
                        recorder.device(),
                        addr,
                        desc,
                        0,
                        Plane::Default,
                        0,
                        ViewShape::PLAIN,
                        uploaded,
                    )
                });
            } else {
                super::sampled_view(
                    recorder.device(),
                    resource,
                    0,
                    Plane::Default,
                    0,
                    ViewShape::PLAIN,
                );
            }
        }
    })
}

/// [`begin`] with the step that makes the image again (`remake`) apart, for the tests.
pub(super) fn begin_with(key: usize, remake: impl FnOnce()) -> Option<Held> {
    if !super::made::copied::enabled() {
        super::made::copied::note_only(key);
        return None;
    }
    let mut held = super::prep::claim(key);
    for _ in 0..3 {
        if !matches!(held, super::prep::Claim::Waited) {
            break;
        }
        held = super::prep::claim(key);
    }
    // Checks an image a worker made ahead now, not at the first bind after the copy.
    super::prep::settle(key);
    super::made::copied::settle(key, || {
        crate::hazard::retiring(key, crate::hazard::Reason::Stale);
        super::retire(key);
        remake();
        // Descriptors stamped with the old image are stamped again.
        crate::list::heap_owners::reopen_for(key as u64);
    });
    Some(Held { _claim: held })
}

/// After a copy into `key`'s image: its content is the GPU's now, not its
/// memory's, so it leaves the set of images made from memory (`UPLOADED`:
/// the LRU eviction would free it and the next bind would make it again from
/// memory that never held the copy; a mapped refresh would copy memory over
/// it). It stays in `MADE_FROM`, so a real change of that memory (the title
/// streams another texture into it) still makes it again.
pub(crate) fn written_by_copy(key: usize) {
    super::mapped::gpu_writes(key);
    let was = UPLOADED.remove(key);
    if was {
        super::mapped::forget_shadow(key);
    }
}

/// Records that a GPU texture copy just wrote `key` at title memory `addr` with `desc`.
/// Drops `key` from `UPLOADED` (matching `copy_region`'s `GENERAL` layout and preventing
/// eviction/mapped overwrite) and registers it as GPU-written in `crate::hazard` so
/// same-shape placed SRVs at `addr` alias to the copied/baked image instead of uploading
/// stale CPU memory.
pub(crate) fn mark_copy_dst(key: usize, addr: u64, desc: &ResourceDesc, via: &str) {
    written_by_copy(key);
    if addr < 0x10000 {
        return;
    }
    if key as u64 != addr {
        crate::hazard::note_committed_storage_bind(key, addr, desc, via);
    } else {
        crate::hazard::note_bind(crate::hazard::Side::Storage, key, addr, desc, via);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The make step is the hook: another thread notes its image of the texture while it runs.
    #[test]
    fn a_copy_forgets_only_the_record_it_saw() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(71, 256, 256);
        let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
        let memory = vec![0u8; size];
        let addr = memory.as_ptr() as u64;
        let note = || placed_volatile::made(addr, &desc, &placed_volatile::before(addr, &desc), true);

        note();
        let first = placed_volatile::seen(addr);
        assert!(first.is_some());
        filled(addr, |uploaded| {
            note();
            *uploaded = true;
            Some(())
        });
        let second = placed_volatile::seen(addr);
        assert!(second.is_some() && second != first, "the other thread's record is kept");

        // Nobody else: the record of the image before goes, and stays when the image was reused.
        filled(addr, |_| Some(()));
        assert_eq!(placed_volatile::seen(addr), second);
        filled(addr, |uploaded| {
            *uploaded = true;
            Some(())
        });
        assert_eq!(placed_volatile::seen(addr), None);
    }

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

    #[test]
    fn mark_copy_dst_drops_uploaded_and_aliases_same_shape_placed_views_only() {
        let _serial = crate::test_serial::lock();
        let committed_key = 0x2007_cf32_d80usize;
        let addr = 0x742a_2c00_00u64;
        let baked_desc = ResourceDesc::sampled(71, 256, 256).with_mips_and_flags(9, 0);
        let placed_same_shape = ResourceDesc::sampled(71, 256, 256).with_mips_and_flags(7, 0);
        let placed_lut = ResourceDesc::sampled(10, 16, 10).with_mips_and_flags(1, 0);
        let placed_small_bc1 = ResourceDesc::sampled(71, 128, 128).with_mips_and_flags(6, 0);

        UPLOADED.insert(committed_key);
        mark_copy_dst(committed_key, addr, &baked_desc, "copy_dst");

        assert!(!UPLOADED.contains(committed_key), "copied image must leave UPLOADED");
        assert!(crate::hazard::gpu_written(committed_key), "copied image must be tracked as GPU-written");
        assert!(super::super::made::copied::must_stay(committed_key), "copied image must not be evicted or freshened");
        assert_eq!(
            crate::hazard::written_alias(addr, &placed_same_shape),
            Some(committed_key),
            "placed SRV with same dim/size/format aliases to baked image"
        );
        assert_eq!(crate::hazard::written_alias(addr, &placed_lut), None);
        assert_eq!(crate::hazard::written_alias(addr, &placed_small_bc1), None);

        crate::hazard::forget(committed_key);
        assert!(!crate::hazard::gpu_written(committed_key));
    }

    #[test]
    fn mark_copy_dst_for_placed_target_tracks_gpu_written() {
        let _serial = crate::test_serial::lock();
        let addr = 0x742a_3000_00u64;
        let placed_key = addr as usize;
        let desc = ResourceDesc::sampled(98, 256, 256).with_mips_and_flags(9, 0);

        UPLOADED.insert(placed_key);
        mark_copy_dst(placed_key, addr, &desc, "copy_placed_dst");

        assert!(!UPLOADED.contains(placed_key));
        assert!(crate::hazard::gpu_written(placed_key));
        assert!(super::super::made::copied::must_stay(placed_key));

        crate::hazard::forget(placed_key);
        assert!(!crate::hazard::gpu_written(placed_key));
    }

    #[test]
    fn begin_key_holds_claim_across_mark_copy_dst_and_exposes_memory_span() {
        let _serial = crate::test_serial::lock();
        let mut memory = vec![5u8; 0x4000];
        let addr = memory.as_mut_ptr() as u64;
        let key = addr as usize;
        let desc = ResourceDesc::sampled(77, 128, 128);
        super::super::made::uploaded_with_phys(key, addr, 0x4000, &desc, None, false);
        assert_eq!(memory_span(key), Some((addr, addr + 0x4000)));

        UPLOADED.insert(key);
        let held = begin_key(key, 0 as This, addr, &desc);
        assert!(held.is_some());
        assert!(!std::thread::scope(|s| s.spawn(|| super::super::prep::quiet(key)).join().unwrap()));

        mark_copy_dst(key, addr, &desc, "copy_placed_dst");
        assert!(!UPLOADED.contains(key));
        assert!(crate::hazard::gpu_written(key));
        assert!(!std::thread::scope(|s| s.spawn(|| super::super::prep::quiet(key)).join().unwrap()));

        drop(held);
        assert!(super::super::prep::quiet(key));
        super::super::made::retire(key);
        crate::hazard::forget(key);
    }
}
