//! Array and cube views of a title texture, the views a shader that reads a
//! 2D-array / 1D-array image through the descriptor tag (`view_shape`) gets.
//!
//! A tag is stamped only for a slot built from one of these views, keyed by
//! `(mip, plane, storage, shape.key(format))` so a cube view, an array view of
//! the same layers and a plain view never share a slot or a cache entry.

use victory_vulkan::device::Device;
use victory_vulkan::image::{ImageView, ViewPlane};
use victory_vulkan::view_shape::ViewShape;

use super::Target;
use super::plane::Plane;

/// `(first mip, plane, storage, shape.key(view_dxgi))`.
pub(crate) type ShapedKey = (u32, Plane, bool, u64);

/// The `VkImageView` raw handle of `target` for a non-plain `shape`, from the
/// mip `rel` on, for `plane` and `view_dxgi` (`0` = the image's own format),
/// made once and kept. `None` (so the slot stays the stand-in and no tag is
/// stamped) when the image cannot serve the shape.
pub(super) fn shaped_view(
    device: &Device,
    target: &mut Target,
    rel: u32,
    plane: Plane,
    view_dxgi: u32,
    storage: bool,
    shape: ViewShape,
) -> Option<u64> {
    let cache_dxgi = if plane == Plane::Default { view_dxgi } else { 0 };
    let key: ShapedKey = (rel, plane, storage, shape.key(cache_dxgi));
    if let Some((_, view)) = target.shaped.iter().find(|(k, _)| *k == key) {
        return Some(view.raw());
    }
    let sel = match plane {
        Plane::Default => ViewPlane::Default,
        Plane::Depth => ViewPlane::Depth,
        Plane::Stencil => ViewPlane::Stencil,
    };
    let view = ImageView::for_shape(device, &target.image, rel, sel, view_dxgi, storage, shape)
        .map_err(|why| tracing::warn!(%why, ?shape, "an array view of a title texture was refused"))
        .ok()??;
    let raw = view.raw();
    target.shaped.push((key, view));
    Some(raw)
}
