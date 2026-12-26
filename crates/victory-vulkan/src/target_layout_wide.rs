//! The images whose barriers cover more than mip 0 of slice 0.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;

use super::HandleMap;

/// Images whose barriers must cover every mip and slice, because passes draw
/// into sub-views of them (`VICTORY_TARGET_SUBVIEWS`): `image -> (mips, layers)`.
/// A barrier over mip 0 / slice 0 only would leave the other subresources in
/// `UNDEFINED`, and a transition from `UNDEFINED` on re-open discards them.
static WIDE: LazyLock<Mutex<HandleMap<(u32, u32)>>> = LazyLock::new(Mutex::default);

/// Set once an image was widened: until then no barrier has to take `WIDE`'s lock.
static ANY_WIDE: AtomicBool = AtomicBool::new(false);

/// Makes every later barrier of `image` cover its `mips` x `layers`.
pub fn widen_barriers(image: vk::Image, mips: u32, layers: u32) {
    if mips > 1 || layers > 1 {
        let extent = (mips.max(1), layers.max(1));
        if WIDE.lock().insert(image.as_raw(), extent) != Some(extent) {
            super::ahead::world_changed();
        }
        // After the insert: whoever sees the flag finds the entry.
        ANY_WIDE.store(true, Ordering::Release);
    }
}

/// Depth images with more than one mip or slice: `image -> (mips, layers)`.
static MANY: LazyLock<Mutex<HandleMap<(u32, u32)>>> = LazyLock::new(Mutex::default);
static ANY_MANY: AtomicBool = AtomicBool::new(false);

/// A new image of `mips` x `layers`, so that [`barriers_cover`] knows a depth image its barriers reach in part.
/// Colour images are left out: the only ones asked about are depth twins, which are widened when they are made.
pub fn note_subresources(image: vk::Image, format: vk::Format, mips: u32, layers: u32) {
    if (mips > 1 || layers > 1) && crate::format::aspect(format).contains(vk::ImageAspectFlags::DEPTH) {
        MANY.lock().insert(image.as_raw(), (mips.max(1), layers.max(1)));
        ANY_MANY.store(true, Ordering::Release);
    }
}

/// Whether a barrier of `image` reaches every subresource it has.
pub fn barriers_cover(image: vk::Image) -> bool {
    if !ANY_MANY.load(Ordering::Acquire) {
        return true;
    }
    let many = MANY.lock().get(&image.as_raw()).copied();
    many.is_none_or(|(mips, layers)| {
        let covered = barrier_extent(image);
        covered.0 >= mips && covered.1 >= layers
    })
}

/// `image` is gone, and its handle with it.
pub(super) fn forget(image: vk::Image) {
    if ANY_MANY.load(Ordering::Acquire) {
        MANY.lock().remove(&image.as_raw());
    }
    if ANY_WIDE.load(Ordering::Acquire) {
        WIDE.lock().remove(&image.as_raw());
    }
}

#[cfg(test)]
pub(super) fn reset() {
    WIDE.lock().clear();
    MANY.lock().clear();
}

/// `(mips, layers)` a barrier of `image` covers: `(1, 1)` unless widened.
pub fn barrier_extent(image: vk::Image) -> (u32, u32) {
    if !ANY_WIDE.load(Ordering::Acquire) {
        return (1, 1);
    }
    WIDE.lock().get(&image.as_raw()).copied().unwrap_or((1, 1))
}
