//! Images retired, touched and bound.

use super::*;

static MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a target handle that named no view record and logs the first few.
pub(crate) fn missed(handle: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let seen = MISSED.fetch_add(1, Relaxed) + 1;
    if seen <= 4 {
        let mut words = [0u32; 8];
        // SAFETY: the handle is a descriptor slot the title passed back (>= 128 bytes).
        if handle != 0 {
            unsafe { std::ptr::copy_nonoverlapping(handle as *const u32, words.as_mut_ptr(), 8) };
        }
        tracing::warn!(
            handle = format_args!("{handle:x}"),
            words = format_args!("{words:x?}"),
            "a target handle names no view record"
        );
    }
}

/// How many target handles resolved to no view record at all.
pub(crate) fn missed_count() -> u64 {
    MISSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Wrapper dropped after GPU retirement margin: clears Set 1 slots back to
/// the stand-in texture immediately before destroying `Target`'s `ImageView`s.
struct RetiredTarget(pub(super) super::super::Target);

impl Drop for RetiredTarget {
    fn drop(&mut self) {
        super::super::twin_stencil::plane_gone(&self.0.image);
        let whole_raw = self.0.view.raw();
        let depth_raw = self.0.depth_view().map(|v| v.raw());
        let stencil_raw = self.0.stencil_view().map(|v| v.raw());
        for &slot in &self.0.bound_slots {
            crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, whole_raw);
            if let Some(raw) = depth_raw {
                crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, raw);
            }
            if let Some(raw) = stencil_raw {
                crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, raw);
            }
            for &(_, _, ref view) in self.0.firsts() {
                crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, view.raw());
            }
            for (key, view) in self.0.shaped() {
                if !key.2 {
                    crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, view.raw());
                }
            }
            for &(_, storage, _, ref view) in self.0.format_views() {
                if !storage {
                    crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, view.raw());
                }
            }
            for (_, view) in self.0.stencil_uav_twin.iter().flat_map(|t| &t.sampled) {
                crate::pipeline::vulkan::clear_sampled_slot_retired_if(slot, view.raw());
            }
        }
        for &slot in self.0.bound_storage_slots() {
            crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, whole_raw);
            for &(_, _, ref view) in self.0.firsts() {
                crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, view.raw());
            }
            for (key, view) in self.0.shaped() {
                if key.2 {
                    crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, view.raw());
                }
            }
            for &(_, storage, _, ref view) in self.0.format_views() {
                if storage {
                    crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, view.raw());
                }
            }
            for twin in [&self.0.depth_uav_twin, &self.0.stencil_uav_twin].into_iter().flatten() {
                crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, twin.storage_float_view.raw());
                crate::pipeline::vulkan::clear_storage_slot_retired_if(slot, twin.storage_uint_view.raw());
            }
        }
    }
}

/// Forgets the image for `key`, so the next bind makes a new one from the
/// memory as it is now. The old image may still be named by a list in flight,
/// so it is handed to `crate::remap` and freed once the GPU is past it.
pub(crate) fn span_of(key: usize) -> Option<(u64, u64)> {
    span_of_made(key)
}

pub(crate) fn retire(key: usize) {
    crate::list::bake_witness::retiring(key);
    super::super::gpu_detile::wait_if_pending_owner(key);
    crate::hazard::forget(key);
    super::super::depth_twin::unregister_depth_uav_twin(key);
    UPLOADED.remove(key);
    if let Some(pk) = remove_made(key) {
        phys_cache::detach_va(&pk, key, false);
    }
    super::super::dirty::forget(key);
    super::super::DESCRIPTIONS.remove(key);
    super::super::mapped::forget_shadow(key);
    let target = TARGETS.remove(key);
    if let Some(target) = target {
        crate::pipeline::vulkan::forget_texture_slots(key);
        // Cached root tables may hold this texture's slots: stamp them again.
        crate::list::table_cache::bump_texture(key);
        crate::remap::retire(Box::new(RetiredTarget(target)));
    }
}

/// Updates `last_used_frame` on `key` when a cached descriptor or image is reused.
/// Returns whether `key` still has an image.
pub(crate) fn touch(key: usize) -> bool {
    let frame = crate::frame::current();
    TARGETS
        .with_ref(key, |target| {
            target.touch_frame(frame);
        })
        .is_some()
}

/// Records that Set 1 `slot` now holds `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    match TARGETS.with_ref(key, |target| {
        if !target.owns_view(view_raw) {
            Some(false)
        } else if target.bound_slots.contains(&slot) {
            Some(true)
        } else {
            None
        }
    }) {
        Some(Some(res)) => return res,
        None => return false,
        Some(None) => {}
    }
    TARGETS
        .with_mut(key, |target| {
            if !target.owns_view(view_raw) {
                return false;
            }
            if !target.bound_slots.contains(&slot) {
                target.bound_slots.push(slot);
            }
            true
        })
        .unwrap_or(false)
}

/// Records that Set 2 `slot` now holds storage `view_raw` belonging to `key`.
/// Returns `false` if `key` was already retired or replaced before binding.
pub(crate) fn note_bound_storage_slot(key: usize, slot: u32, view_raw: u64) -> bool {
    match TARGETS.with_ref(key, |target| {
        if !target.owns_view(view_raw) {
            Some(false)
        } else if target.bound_storage_slots().contains(&slot) {
            Some(true)
        } else {
            None
        }
    }) {
        Some(Some(res)) => return res,
        None => return false,
        Some(None) => {}
    }
    TARGETS
        .with_mut(key, |target| {
            if !target.owns_view(view_raw) {
                return false;
            }
            let slots = &mut target.extra_mut().bound_storage_slots;
            if !slots.contains(&slot) {
                slots.push(slot);
            }
            true
        })
        .unwrap_or(false)
}

/// Retires all GPU/target state for a released `Resource` (`Box<Resource>`).
pub(crate) fn retire_resource(key: usize) {
    crate::list::bake_witness::released(key);
    retire(key);
    super::super::shown::forget(key);
    super::super::mapped::forget_mapped(key);
    crate::list::map_readback::forget(key);
}
