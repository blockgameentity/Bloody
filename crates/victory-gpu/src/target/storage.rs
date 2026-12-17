//! Storage-image (`STORAGE_IMAGE`, Set 2) views and typed format-cast views
//! for typeless color targets (split out of `target.rs` for the line cap).

use std::sync::atomic::Ordering;

use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;
use victory_vulkan::view_shape::ViewShape;

use super::plane::Plane;
use super::{TARGETS, Target, This, image};
use crate::resource::ResourceDesc;

// A storage descriptor and its paired sampled descriptor must see the
// same bytes, even when the title inherits an sRGB resource format.
fn uav_format(target: &Target, requested: u32) -> u32 {
    let d = target.image.description();
    if requested == 0 || victory_vulkan::format::from_console(requested) == Some(d.format) {
        d.linear_uav_dxgi().unwrap_or(requested)
    } else {
        requested
    }
}

/// Returns a `VkImageView` raw handle for `target` at relative mip `rel_mip`,
/// creating and caching a format-cast view when `view_dxgi` differs from the
/// image's own format and is legally compatible.
pub(super) fn cast_or_default_view(
    device: &Device,
    target: &mut Target,
    rel_mip: u32,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<u64> {
    let shape = if storage { shape.with_swizzle(0) } else { shape };
    let view_dxgi = if storage { uav_format(target, view_dxgi) } else { view_dxgi };
    if shape.own_view() {
        return super::shaped::shaped_view(device, target, rel_mip, Plane::Default, view_dxgi, storage, shape);
    }
    if storage && !target.image.supports_storage() {
        return None;
    }
    if view_dxgi != 0 {
        if let Some((_, _, _, view)) = target
            .format_views
            .iter()
            .find(|(m, s, f, _)| *m == rel_mip && *s == storage && *f == view_dxgi)
        {
            return Some(view.raw());
        }
        if let Some(view) =
            ImageView::cast_for_dxgi(device, &target.image, rel_mip, view_dxgi, storage)
        {
            let raw = view.raw();
            target.format_views.push((rel_mip, storage, view_dxgi, view));
            return Some(raw);
        }
        // The default sRGB view excludes STORAGE and cannot serve as a fallback.
        if storage && target.image.description().linear_uav_dxgi().is_some() {
            return None;
        }
        refused_cast(&target.image, view_dxgi, storage);
    }
    if rel_mip == 0 {
        return Some(if storage {
            target.view.raw()
        } else {
            target.view_for_plane(Plane::Default)
        });
    }
    super::placed::view_from_rel(device, target, rel_mip, Plane::Default)
}

/// Logs (first 16, then powers of two) a view asking for another format than its image's that
/// [`ImageView::cast_for_dxgi`] refused: the view handed out is the image's own format, so a float
/// sample of an integer image reads raw bits (the tiled-lighting red-only target, 2026-12-12).
fn refused_cast(image: &victory_vulkan::image::Image, view_dxgi: u32, storage: bool) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let d = image.description();
    let Some(want) = victory_vulkan::format::from_console(view_dxgi) else { return };
    if want == d.format {
        return;
    }
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(
            n, view_dxgi, ?want, image_format = ?d.format, mutable = d.mutable_format, storage,
            "a view's format cast was refused: the image's own format is viewed instead"
        );
    }
}

/// Returns a `STORAGE_IMAGE` `VkImageView` raw handle in `GENERAL` layout for
/// a committed/reserved resource `resource` viewed with DXGI format `view_dxgi`
/// (`0` = inherit the resource's format).
pub(crate) fn storage_view(
    device: &Device,
    resource: This,
    first: u32,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    let frame = crate::frame::current();
    let existing = {
        let targets = TARGETS.lock();
        targets.as_ref().and_then(|t| t.get(&key)).map(|target| {
            target.last_used_frame.store(frame, Ordering::Relaxed);
            std::sync::Arc::clone(&target.image)
        })
    };
    let img = if let Some(img) = existing {
        img
    } else {
        let desc = crate::resource::description_of(resource)?;
        image(device, resource, &desc)?;
        let targets = TARGETS.lock();
        std::sync::Arc::clone(&targets.as_ref()?.get(&key)?.image)
    };
    if !img.supports_storage() {
        if !shape.is_plain() {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(resource = format_args!("{key:#x}"), view_dxgi, ?shape, "a UAV of a depth image with a non-plain shape: no twin, no slot");
            }
            return None;
        }
        return super::depth_twin::storage_view_for_depth(device, key, &img, view_dxgi);
    }
    if let Some((ptr, desc)) = crate::resource::texture_memory(resource) {
        crate::hazard::note_bind(crate::hazard::Side::Storage, key, ptr as u64, &desc, "uav_committed");
    }
    if let Err(why) = victory_vulkan::upload::transition_to_general(device, &img) {
        tracing::warn!(
            resource = format_args!("{key:#x}"),
            %why,
            "transition_to_general failed for storage view"
        );
        return None;
    }
    let mut targets = TARGETS.lock();
    let target = targets.as_mut()?.get_mut(&key)?;
    target.last_used_frame.store(frame, Ordering::Relaxed);
    let rel = first.saturating_sub(target.mip_shift);
    cast_or_default_view(device, target, rel, view_dxgi, true, shape)
}

/// Returns a `STORAGE_IMAGE` `VkImageView` raw handle in `GENERAL` layout for
/// a placed 2D texture at `addr` (`View::Placed(true, ...)`) viewed with DXGI
/// format `view_dxgi`, avoiding read-only `phys_cache` aliasing.
pub(crate) fn storage_placed_view(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
    first: u32,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    if addr < 0x10000 {
        return None;
    }
    let key = addr as usize;
    let frame = crate::frame::current();
    let existing = {
        let targets = TARGETS.lock();
        targets.as_ref().and_then(|t| t.get(&key)).map(|target| {
            target.last_used_frame.store(frame, Ordering::Relaxed);
            std::sync::Arc::clone(&target.image)
        })
    };
    let img = if let Some(img) = existing {
        img
    } else {
        // `image()` uses `want_read_only = Some(false)`, avoiding read-only
        // `phys_cache` aliasing and O14 mip shifts.
        image(device, key as This, desc)?;
        let targets = TARGETS.lock();
        std::sync::Arc::clone(&targets.as_ref()?.get(&key)?.image)
    };
    if !img.supports_storage() {
        if !shape.is_plain() {
            return None;
        }
        return super::depth_twin::storage_view_for_depth(device, key, &img, view_dxgi);
    }
    crate::hazard::note_bind(crate::hazard::Side::Storage, key, addr, desc, "uav_placed");
    if let Err(why) = victory_vulkan::upload::transition_to_general(device, &img) {
        tracing::warn!(
            addr = format_args!("{addr:#x}"),
            %why,
            "transition_to_general failed for placed storage view"
        );
        return None;
    }
    let mut targets = TARGETS.lock();
    let target = targets.as_mut()?.get_mut(&key)?;
    target.last_used_frame.store(frame, Ordering::Relaxed);
    let rel = first.saturating_sub(target.mip_shift);
    cast_or_default_view(device, target, rel, view_dxgi, true, shape)
}

/// Resolve a sampled alias on the exact image used for a storage operation.
/// Cast and shaped storage views may restrict usage to STORAGE, so ask the
/// same target for its sampled variant. Twin views inherit both usages.
pub(crate) fn storage_read_view(
    device: &Device,
    key: usize,
    first: u32,
    view_dxgi: u32,
    shape: ViewShape,
    storage: u64,
) -> Option<u64> {
    let mut targets = TARGETS.lock();
    let target = targets.as_mut()?.get_mut(&key)?;
    if !target.owns_view(storage) {
        return None;
    }
    if !target.image.supports_storage() {
        return Some(storage);
    }
    let rel = first.saturating_sub(target.mip_shift);
    let view_dxgi = uav_format(target, view_dxgi);
    cast_or_default_view(device, target, rel, view_dxgi, false, shape.with_swizzle(0))
}
