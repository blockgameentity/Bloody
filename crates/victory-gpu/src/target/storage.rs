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

fn same_or_stand_in(dxgi: u32, format: ash::vk::Format) -> bool {
    victory_vulkan::format::from_console(dxgi) == Some(format) || super::stand_in::stands_in(dxgi, format)
}

/// Read-only probe for a cached view on `target` matching [`cast_or_default_view`].
///
/// Returns:
/// - `Some(Some(raw))` on a guaranteed cache/default hit under a shared read lock.
/// - `Some(None)` when the mutating path is guaranteed to return `None` without side effects.
/// - `None` when the caller must fall back to `TARGETS.with_mut(...)` to create or cast a view.
pub(super) fn cached_cast_or_default_view(
    target: &Target,
    rel_mip: u32,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<Option<u64>> {
    let d = target.image.description();
    let default_view = target.view.raw();
    let default_sampled_view = target.view_for_plane(Plane::Default);
    cached_cast_probe(
        |dxgi| same_or_stand_in(dxgi, d.format),
        d.mips,
        target.image.supports_storage(),
        d.linear_uav_dxgi(),
        default_view,
        default_sampled_view,
        target.firsts.iter().map(|(m, p, v)| (*m, *p, v.raw())),
        target.format_views.iter().map(|(m, s, f, v)| (*m, *s, *f, v.raw())),
        target.shaped.iter().map(|(k, v)| (*k, v.raw())),
        rel_mip,
        view_dxgi,
        storage,
        shape,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cached_cast_probe(
    is_same_dxgi: impl Fn(u32) -> bool,
    mips: u32,
    supports_storage: bool,
    linear_uav_dxgi: Option<u32>,
    default_view: u64,
    default_sampled_view: u64,
    firsts: impl Iterator<Item = (u32, Plane, u64)>,
    mut format_views: impl Iterator<Item = (u32, bool, u32, u64)>,
    shaped: impl Iterator<Item = (super::shaped::ShapedKey, u64)>,
    rel_mip: u32,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<Option<u64>> {
    let shape = if storage { shape.with_swizzle(0).with_mips(0) } else { shape };
    let view_dxgi = if storage {
        if view_dxgi == 0 || is_same_dxgi(view_dxgi) {
            linear_uav_dxgi.unwrap_or(view_dxgi)
        } else {
            view_dxgi
        }
    } else {
        view_dxgi
    };
    if shape.own_view() {
        let key = super::shaped::shaped_key(
            rel_mip,
            Plane::Default,
            storage,
            view_dxgi,
            shape,
        );
        return super::shaped::cached_shaped_lookup(shaped, key).map(Some);
    }
    if storage && !supports_storage {
        return Some(None);
    }
    if view_dxgi != 0 {
        if let Some((_, _, _, raw)) =
            format_views.find(|(m, s, f, _)| *m == rel_mip && *s == storage && *f == view_dxgi)
        {
            return Some(Some(raw));
        }
        if !is_same_dxgi(view_dxgi) || (storage && linear_uav_dxgi.is_some()) {
            return None;
        }
        // `ImageView::cast_for_dxgi` returns `None` and `refused_cast` is a no-op
        // when `view_dxgi` equals the image's own format: fall through to default.
    }
    if rel_mip == 0 {
        return Some(Some(if storage {
            default_view
        } else {
            default_sampled_view
        }));
    }
    super::placed::cached_view_from_rel_iter(mips, default_sampled_view, firsts, rel_mip, Plane::Default)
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
    let shape = if storage { shape.with_swizzle(0).with_mips(0) } else { shape };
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
        if !super::stand_in::stands_in(view_dxgi, target.image.description().format) {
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
    if want == d.format || super::stand_in::stands_in(view_dxgi, d.format) {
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

/// Retires any non-GPU-written placed SRV target keyed at `addr` and asks
/// `reopen_dead` to stamp its heap descriptor slots again before a committed
/// UAV (`storage_key`) binds that same GPU VA. Otherwise `hazard::note_bind`
/// records a `uav_after_srv` `stale_image_read` hazard before retiring it, and
/// live descriptor heap entries keep pointing to the stale placed SRV image.
pub(crate) fn prepare_committed_storage_bind(addr: u64, storage_key: usize) -> bool {
    if addr < 0x10000 || addr as usize == storage_key {
        return false;
    }
    let placed_key = addr as usize;
    let has_placed = TARGETS.contains(placed_key)
        || super::DESCRIPTIONS.contains(placed_key)
        || crate::hazard::has_unwritten_sampled(placed_key);
    if !has_placed || crate::hazard::gpu_written(placed_key) {
        return false;
    }
    super::made::retire(placed_key);
    super::reopen_dead::reopen(&[placed_key]);
    true
}

/// Retires any non-GPU-written placed SRV targets overlapping `[addr, addr + span(desc))`
/// before a committed UAV binds that memory.
fn prepare_committed_storage_bind_desc(addr: u64, storage_key: usize, desc: &ResourceDesc) -> bool {
    let mut retired = prepare_committed_storage_bind(addr, storage_key);
    if addr < 0x10000 {
        return retired;
    }
    let size = crate::hazard::span(desc);
    let mut overlaps = crate::hazard::unwritten_placed_overlaps(addr, size, storage_key);
    overlaps.retain(|&pk| pk != addr as usize && !crate::hazard::gpu_written(pk));
    if !overlaps.is_empty() {
        for &pk in &overlaps {
            super::made::retire(pk);
        }
        super::reopen_dead::reopen(&overlaps);
        retired = true;
    }
    retired
}

/// Read-first helper shared by [`storage_view`] and [`storage_placed_view`].
fn resolve_storage_view(
    device: &Device,
    key: usize,
    frame: u64,
    first: u32,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let probed = TARGETS.with_ref(key, |target| {
        target.touch_frame(frame);
        let rel = first.saturating_sub(target.mip_shift);
        cached_cast_or_default_view(target, rel, view_dxgi, true, shape)
    })?;
    if let Some(hit) = probed {
        return hit;
    }
    TARGETS
        .with_mut(key, |target| {
            target.touch_frame(frame);
            let rel = first.saturating_sub(target.mip_shift);
            cast_or_default_view(device, target, rel, view_dxgi, true, shape)
        })
        .flatten()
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
    if !crate::hazard::gpu_written(key) {
        crate::list::stamp_late::before_first_write();
    }
    let frame = crate::frame::current();
    let existing = TARGETS.with_ref(key, |target| {
        target.touch_frame(frame);
        std::sync::Arc::clone(&target.image)
    });
    let img = if let Some(img) = existing {
        img
    } else {
        let desc = crate::resource::description_of(resource)?;
        image(device, resource, &desc)?;
        TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t.image))?
    };
    if !img.supports_storage() {
        if !img.is_depth() {
            warn_no_storage(key, &img, view_dxgi, first, crate::resource::description_of(resource), false);
            return None;
        }
        return super::depth_twin::storage_view_for_depth(device, key, &img, view_dxgi, first, shape);
    }
    if let Some((ptr, desc)) = crate::resource::texture_memory(resource) {
        prepare_committed_storage_bind_desc(ptr as u64, key, &desc);
        crate::hazard::note_committed_storage_bind(key, ptr as u64, &desc, "uav_committed");
    }
    if let Err(why) = victory_vulkan::upload::transition_to_general(device, &img) {
        tracing::warn!(
            resource = format_args!("{key:#x}"),
            %why,
            "transition_to_general failed for storage view"
        );
        return None;
    }
    resolve_storage_view(device, key, frame, first, view_dxgi, shape)
}

fn warn_no_storage(key: usize, img: &victory_vulkan::image::Image, view_dxgi: u32, first: u32, desc: Option<ResourceDesc>, placed: bool) {
    static NO_STORAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NO_STORAGE.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        let d = img.description();
        let (cfmt, flags) = desc.map_or((0, 0), |x| (x.console_format(), x.console_flags()));
        let thread = std::thread::current().name().unwrap_or("?").to_owned();
        tracing::warn!(n, resource = format_args!("{key:#x}"), format = ?d.format, w = d.width, h = d.height,
            console_format = cfmt, flags = format_args!("{flags:#x}"), view_dxgi, first, placed, thread,
            "storage view requested on non-depth image without STORAGE usage (program hash/name not passed to stamp)");
    }
}

pub(super) fn parse_placed_uav_phys_cache(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|v| v != "0")
}

#[inline]
fn placed_uav_phys_cache_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Acquire) {
        2 => true,
        1 => false,
        _ => {
            let on = parse_placed_uav_phys_cache(
                std::env::var("VICTORY_PHYS_CACHE_PLACED_UAV").ok().as_deref(),
            );
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
            on
        }
    }
}

fn placed_uav_phys_info(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
) -> (Option<(u64, u64, super::phys_cache::PhysKey)>, Option<(victory_vulkan::image::Description, u64)>) {
    if !desc.gpu_writable() || !placed_uav_phys_cache_enabled() {
        return (None, None);
    }
    let (precomputed, console_mip0) = match desc.vulkan_image().ok() {
        Some(mut d) => {
            let console_mip0 = victory_vulkan::upload::byte_size_3d(d.format, d.width, d.height, d.depth).unwrap_or(0);
            super::stand_in::apply(device, desc, &mut d);
            let mip0 = victory_vulkan::upload::byte_size_3d(d.format, d.width, d.height, d.depth).unwrap_or(0);
            (Some((d, mip0)), console_mip0)
        }
        None => (None, 0),
    };
    let span_bytes = super::span(desc, console_mip0);
    let phys_info = crate::phys::backing_of(addr, span_bytes).map(|backing| {
        let pk = super::phys_cache::PhysKey { backing, desc: super::phys_cache::PhysDescKey::from_desc(desc) };
        (addr, span_bytes, pk)
    });
    (phys_info, precomputed)
}

/// Returns a `STORAGE_IMAGE` `VkImageView` raw handle in `GENERAL` layout for
/// a placed 2D texture at `addr` (`View::Placed(true, ...)`) viewed with DXGI
/// format `view_dxgi`, avoiding read-only `phys_cache` aliasing while allowing
/// compatible `gpu_writable` physical-backing deduplication.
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
    if !crate::hazard::gpu_written(key) {
        crate::list::stamp_late::before_first_write();
    }
    let frame = crate::frame::current();
    let existing = TARGETS.with_ref(key, |target| {
        target.touch_frame(frame);
        std::sync::Arc::clone(&target.image)
    });
    let img = if let Some(img) = existing {
        img
    } else {
        let (phys_info, precomputed) = placed_uav_phys_info(device, addr, desc);
        // `want_read_only = Some(false)` keeps writable UAVs strictly separated
        // from read-only SRV entries in `phys_cache` and skips O14 mip shifts.
        let created = super::image_placed(device, addr, desc, phys_info, precomputed, Some(false), 0, 0, true)?;
        match created {
            Some(c) => std::sync::Arc::clone(&c.tracked.image),
            None => TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t.image))?,
        }
    };
    if !img.supports_storage() {
        if !img.is_depth() {
            warn_no_storage(key, &img, view_dxgi, first, Some(*desc), true);
            return None;
        }
        return super::depth_twin::storage_view_for_depth(device, key, &img, view_dxgi, first, shape);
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
    resolve_storage_view(device, key, frame, first, view_dxgi, shape)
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
    let probed = TARGETS.with_ref(key, |target| {
        if !target.owns_view(storage) {
            return Some(None);
        }
        if !target.image.supports_storage() {
            return Some(Some(storage));
        }
        let rel = first.saturating_sub(target.mip_shift);
        let view_dxgi = uav_format(target, view_dxgi);
        cached_cast_or_default_view(target, rel, view_dxgi, false, shape.with_swizzle(0))
    })?;
    if let Some(hit) = probed {
        return hit;
    }
    TARGETS
        .with_mut(key, |target| {
            if !target.owns_view(storage) {
                return None;
            }
            if !target.image.supports_storage() {
                return Some(storage);
            }
            let rel = first.saturating_sub(target.mip_shift);
            let view_dxgi = uav_format(target, view_dxgi);
            cast_or_default_view(device, target, rel, view_dxgi, false, shape.with_swizzle(0))
        })
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hazard::{Side, gpu_written, note_bind, written_alias};

    fn counter(name: &str) -> u64 {
        crate::counters::fields()
            .into_iter()
            .find_map(|(k, v)| (k == name).then_some(v))
            .unwrap_or(0)
    }

    #[test]
    fn placed_uav_phys_cache_defaults_on_and_disables_with_zero() {
        assert!(parse_placed_uav_phys_cache(None));
        assert!(parse_placed_uav_phys_cache(Some("")));
        assert!(parse_placed_uav_phys_cache(Some("1")));
        assert!(!parse_placed_uav_phys_cache(Some("0")));
        assert!(!parse_placed_uav_phys_cache(Some(" 0 ")));
    }

    #[test]
    fn placed_srv_is_retired_and_reopened_before_committed_uav_bind() {
        let _serial = crate::test_serial::lock();
        let addr = 0xf3_892f_0000u64;
        let placed_key = addr as usize;
        let committed_key = 0x200_0106_a800usize;
        let desc = ResourceDesc::sampled(42, 2560, 1440).with_mips_and_flags(1, 0x30_0005);

        super::super::DESCRIPTIONS.insert(placed_key, desc);
        note_bind(Side::Sampled, placed_key, addr, &desc, "srv_placed");
        crate::list::heap_owners::note(0x9000_1000, addr);

        let before = counter("hazard.stale_image_read.uav_after_srv");
        assert!(prepare_committed_storage_bind(addr, committed_key));
        assert!(!super::super::DESCRIPTIONS.contains(placed_key));
        assert_eq!(
            crate::list::heap_owners::reopen_for(addr),
            0,
            "heap owner slot was already reopened by prepare_committed_storage_bind"
        );

        note_bind(Side::Storage, committed_key, addr, &desc, "uav_committed");
        let after = counter("hazard.stale_image_read.uav_after_srv");
        assert_eq!(after, before, "committed UAV bind after retired placed SRV must not log uav_after_srv");
        assert_eq!(written_alias(addr, &desc), Some(committed_key));

        super::super::made::retire(committed_key);
    }

    #[test]
    fn gpu_written_placed_target_is_not_retired_by_committed_uav_bind() {
        let _serial = crate::test_serial::lock();
        let addr = 0xf3_893f_0000u64;
        let placed_key = addr as usize;
        let committed_key = 0x200_0106_b000usize;
        let desc = ResourceDesc::sampled(42, 128, 128).with_mips_and_flags(1, 0x30_0004);

        super::super::DESCRIPTIONS.insert(placed_key, desc);
        note_bind(Side::Storage, placed_key, addr, &desc, "uav_placed");
        crate::list::heap_owners::note(0x9000_2000, addr);

        assert!(!prepare_committed_storage_bind(addr, committed_key));
        assert!(gpu_written(placed_key));
        assert!(super::super::DESCRIPTIONS.contains(placed_key));

        super::super::made::retire(placed_key);
        let _ = crate::list::heap_owners::reopen_for(addr);
    }

    /// Reproduces the w248 frame-14767 `uav_after_srv` regression:
    /// `this_key=0x2006e85f000 this=[0x70e2900000,0x70e2c90000) other_key=0x70e2900000 other_gpu_written=false dim=3 fmt=42 2048x456 mips=1 flags=0x300004`.
    #[test]
    fn orphan_overlapping_and_raced_placed_srvs_do_not_trigger_uav_after_srv_on_committed_uav() {
        let _serial = crate::test_serial::lock();
        let addr = 0x70_e290_0000u64;
        let sub_addr = 0x70_e2a0_0000u64;
        let committed_key = 0x200_6e85_f000usize;
        let desc = ResourceDesc::sampled(42, 2048, 456).with_mips_and_flags(1, 0x30_0004);
        let sub_desc = ResourceDesc::sampled(42, 512, 256).with_mips_and_flags(1, 0x30_0004);

        let before = counter("hazard.stale_image_read.uav_after_srv");

        // 1. Orphaned placed SRV at exact address (in hazard only, absent from TARGETS/DESCRIPTIONS).
        note_bind(Side::Sampled, addr as usize, addr, &desc, "srv_placed");
        // 2. Overlapping placed SRV at a sub-offset within [addr, addr + 0x390000).
        note_bind(Side::Sampled, sub_addr as usize, sub_addr, &sub_desc, "srv_placed");
        crate::list::heap_owners::note(0x9000_3000, addr);
        crate::list::heap_owners::note(0x9000_3020, sub_addr);

        assert!(prepare_committed_storage_bind_desc(addr, committed_key, &desc));
        assert!(!crate::hazard::has_unwritten_sampled(addr as usize));
        assert!(!crate::hazard::has_unwritten_sampled(sub_addr as usize));
        assert_eq!(crate::list::heap_owners::reopen_for(addr), 0);
        assert_eq!(crate::list::heap_owners::reopen_for(sub_addr), 0);

        // 3. Simulate a concurrent tex-make finishing placed SRV right between prepare and committed bind.
        note_bind(Side::Sampled, addr as usize, addr, &desc, "srv_placed");
        crate::list::heap_owners::note(0x9000_3040, addr);
        crate::hazard::note_committed_storage_bind(committed_key, addr, &desc, "uav_committed");

        let after = counter("hazard.stale_image_read.uav_after_srv");
        assert_eq!(after, before, "superseded placed SRVs must not raise uav_after_srv");
        assert_eq!(written_alias(addr, &desc), Some(committed_key));
        assert!(!crate::hazard::has_unwritten_sampled(addr as usize));
        assert_eq!(crate::list::heap_owners::reopen_for(addr), 0);

        // 4. A committed SRV overlapping the same range MUST still raise uav_after_srv.
        let other_committed = 0x200_6e85_f800usize;
        note_bind(Side::Sampled, other_committed, addr, &desc, "srv_committed");
        crate::hazard::note_committed_storage_bind(committed_key, addr, &desc, "uav_committed");
        let after_real = counter("hazard.stale_image_read.uav_after_srv");
        assert_eq!(after_real, before + 1, "real committed-SRV overlap must still trigger uav_after_srv");

        super::super::made::retire(other_committed);
        super::super::made::retire(committed_key);
    }

    #[test]
    fn stand_in_hits_cached_default_view_probe() {
        let same = |dxgi| same_or_stand_in(dxgi, ash::vk::Format::R8G8B8A8_UNORM);
        let probe = |dxgi, storage| {
            cached_cast_probe(same, 1, true, None, 11, 22, [].into_iter(), [].into_iter(), [].into_iter(), 0, dxgi, storage, ViewShape::PLAIN)
        };
        assert_eq!((probe(86, true), probe(86, false), probe(115, true), probe(42, true)), (Some(Some(11)), Some(Some(22)), Some(Some(11)), None));
    }
}
