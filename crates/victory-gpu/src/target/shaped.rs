//! Array and cube views of a title texture, the views a shader that reads a
//! 2D-array / 1D-array image through the descriptor tag (`view_shape`) gets,
//! and views carrying an SRV's component mapping (`VICTORY_SRV_SWIZZLE=1`,
//! `ViewShape::swizzle`; plain or arrayed).
//!
//! A tag is stamped only for a slot built from one of these views, keyed by
//! `(mip, plane, storage, shape.key(format))` so a cube view, an array view of
//! the same layers and a plain view never share a slot or a cache entry, and
//! neither do two mappings of one image (the mapping is in `shape.key`).

use victory_vulkan::device::Device;
use victory_vulkan::image::{ImageView, ViewPlane};
use victory_vulkan::view_shape::ViewShape;

use super::Target;
use super::plane::Plane;

/// `(first mip, plane, storage, shape.key(view_dxgi))`.
pub(crate) type ShapedKey = (u32, Plane, bool, u64);

/// Normalises `(storage, view_dxgi, shape)` into the `Target::shaped` cache key.
fn shaped_key_for(
    rel: u32,
    plane: Plane,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> (ViewShape, ShapedKey) {
    let shape = if storage { shape.with_swizzle(0).with_mips(0) } else { shape };
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    (shape, shaped_key(rel, plane, storage, cache_dxgi, shape))
}

/// Read-only probe for a previously cached shaped view on `target`.
pub(super) fn cached_shaped_view(
    target: &Target,
    rel: u32,
    plane: Plane,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<u64> {
    let (_, key) = shaped_key_for(rel, plane, view_dxgi, storage, shape);
    cached_shaped_lookup(target.shaped().iter().map(|(k, v)| (*k, v.raw())), key)
}

pub(super) fn cached_shaped_lookup(
    mut entries: impl Iterator<Item = (ShapedKey, u64)>,
    key: ShapedKey,
) -> Option<u64> {
    entries.find(|(k, _)| *k == key).map(|(_, raw)| raw)
}

/// The `VkImageView` raw handle of `target` for a `shape` that needs a view of
/// its own (`ViewShape::own_view`), from the mip `rel` on, for `plane` and
/// `view_dxgi` (`0` = the image's own format), made once and kept. `None` (so
/// the slot stays the stand-in and no tag is stamped) when the image cannot
/// serve the shape. A storage view never takes a mapping.
pub(super) fn shaped_view(
    device: &Device,
    target: &mut Target,
    rel: u32,
    plane: Plane,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<u64> {
    let (shape, key) = shaped_key_for(rel, plane, view_dxgi, storage, shape);
    if let Some(raw) = cached_shaped_lookup(target.shaped().iter().map(|(k, v)| (*k, v.raw())), key) {
        return Some(raw);
    }
    let sel = match plane {
        Plane::Default => ViewPlane::Default,
        Plane::Depth => ViewPlane::Depth,
        Plane::Stencil => ViewPlane::Stencil,
    };
    let view = ImageView::for_shape(device, &target.image, rel, sel, view_dxgi, storage, shape)
        .map_err(|why| tracing::warn!(%why, ?shape, "an array or mapped view of a title texture was refused"))
        .ok()??;
    let raw = view.raw();
    target.extra_mut().shaped.push((key, view));
    Some(raw)
}

/// The key of a view in `Target::shaped`.
pub(super) fn shaped_key(rel: u32, plane: Plane, storage: bool, cache_dxgi: u32, shape: ViewShape) -> ShapedKey {
    (rel, plane, storage, shape.key(cache_dxgi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mappings_of_one_image_get_their_own_entries() {
        let enc = |r: u32, g: u32, b: u32, a: u32| r | g << 3 | b << 6 | a << 9 | 0x1000;
        let code = victory_vulkan::component_mapping::code;
        let grey = ViewShape::PLAIN.with_swizzle(code(enc(0, 0, 0, 5)));
        let alpha = ViewShape::PLAIN.with_swizzle(code(enc(4, 4, 4, 3)));
        let keys = [
            shaped_key(0, Plane::Default, false, 61, grey),
            shaped_key(0, Plane::Default, false, 61, alpha),
            shaped_key(1, Plane::Default, false, 61, grey),
            shaped_key(0, Plane::Default, false, 0, grey),
            shaped_key(0, Plane::Depth, false, 0, grey),
            shaped_key(0, Plane::Stencil, false, 0, grey),
        ];
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // Same image, mip, plane, format and mapping: one entry.
        assert_eq!(keys[0], shaped_key(0, Plane::Default, false, 61, grey));
    }
}
