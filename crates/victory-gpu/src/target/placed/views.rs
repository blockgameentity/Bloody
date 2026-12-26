//! Views of a placed target.

use super::*;

#[cold]
fn init_alias_inherit(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_ALIAS_INHERIT").map_or(true, |v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// The view format to ask of a GPU-written alias image for a placed SRV whose view format is
/// `view_dxgi` (`0` = the SRV's own resource format, `resource_dxgi`). "Inherit" means the placed
/// resource's format, not the alias owner's: a null-desc SRV of a placed `R9G9B9E5_SHAREDEXP` texture
/// over memory an `R32_UINT` UAV writes must be a cast view (`MUTABLE_FORMAT`, 0e46f07d), or the float
/// sample of the `R32_UINT` view gives the packed bits in red and 0 in green and blue (red-only lit
/// target, b13 at-120). `VICTORY_ALIAS_INHERIT=0` = old (the owner's own format).
#[inline]
fn alias_inherit_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_alias_inherit(&ON),
    }
}

/// Lock-free / counter-free version of [`alias_view_dxgi`] for shared read hits.
#[inline]
pub(super) fn alias_view_dxgi_quiet(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane)
}

pub(super) fn alias_view_dxgi(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    let dxgi = alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane);
    if dxgi != view_dxgi {
        // First 16, then powers of two: which formats a null-desc alias SRV inherited.
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(n, resource_dxgi, "alias SRV with no view format inherits the placed resource's format (cast view of the GPU-written image)");
        }
    }
    dxgi
}

pub(super) fn alias_view_dxgi_with(on: bool, view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    if on && view_dxgi == 0 && plane == Plane::Default { resource_dxgi } else { view_dxgi }
}

/// Read-only probe for [`view_from`]:
/// - `Some(Some(raw))` = cached/default view hit under a shared read lock.
/// - `Some(None)` = guaranteed `None` (e.g. `rel >= d.mips`) without creating a view.
/// - `None` = cache miss; caller must fall back to `TARGETS.with_mut(...)` + [`view_from`].
pub(in crate::target) fn cached_view_from(
    target: &Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<Option<u64>> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::super::shaped::cached_shaped_view(target, rel, plane, view_dxgi, false, shape)
            .map(Some);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::super::storage::cached_cast_or_default_view(target, rel, view_dxgi, false, shape);
    }
    cached_view_from_rel(target, rel, plane)
}

/// Read-only probe for [`view_from_rel`].
pub(in crate::target) fn cached_view_from_rel(target: &Target, rel: u32, plane: Plane) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(target.view_for_plane(plane)));
    }
    cached_view_from_rel_iter(
        target.image.description().mips,
        0,
        target.firsts.iter().map(|(b, p, v)| (*b, *p, v.raw())),
        rel,
        plane,
    )
}

/// Shared non-zero-mip read-only lookup for [`cached_view_from_rel`] and unit tests.
pub(in crate::target) fn cached_view_from_rel_iter(
    mips: u32,
    default_raw: u64,
    mut firsts: impl Iterator<Item = (u32, Plane, u64)>,
    rel: u32,
    plane: Plane,
) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(default_raw));
    }
    if let Some((_, _, raw)) = firsts.find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(Some(raw));
    }
    if rel >= mips {
        return Some(None);
    }
    None
}

/// The view of `target` that starts at mip `base` for `(plane, view_dxgi)`.
pub(in crate::target) fn view_from(
    device: &Device,
    target: &mut Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::super::shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::super::storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape);
    }
    view_from_rel(device, target, rel, plane)
}

/// The view of `target` starting at already-shifted mip `rel` for `plane`.
pub(in crate::target) fn view_from_rel(
    device: &Device,
    target: &mut Target,
    rel: u32,
    plane: Plane,
) -> Option<u64> {
    if rel == 0 {
        return Some(target.view_for_plane(plane));
    }
    if let Some((_, _, view)) = target.firsts.iter().find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(view.raw());
    }
    let d = target.image.description();
    if rel >= d.mips {
        return None;
    }
    let view = if victory_vulkan::format::has_depth_and_stencil(d.format) {
        match plane {
            Plane::Stencil => ImageView::stencil_from_mip(device, &target.image, rel).ok()?,
            Plane::Depth | Plane::Default => {
                ImageView::depth_from_mip(device, &target.image, rel).ok()?
            }
        }
    } else {
        let range = target.image.whole().base_mip_level(rel).level_count(d.mips - rel);
        ImageView::with_range(device, &target.image, range, d.format).ok()?
    };
    let raw = view.raw();
    target.firsts.push((rel, plane, view));
    Some(raw)
}
