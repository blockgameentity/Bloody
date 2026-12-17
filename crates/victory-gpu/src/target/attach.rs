//! The attachment view of a pass over one mip and array slice of a title
//! resource (`VICTORY_TARGET_SUBVIEWS`): cascade and cube-face shadow maps,
//! mip chains drawn level by level.
//!
//! A pass names the view the title's RTV/DSV description describes
//! (`D3D12_*_VIEW_DESC`: `MipSlice`, `FirstArraySlice`, `ArraySize`). Rendering
//! with layer count 1 at `FirstArraySlice` is what a pass that does not write
//! `SV_RenderTargetArrayIndex` means (the translator emits no `Layer` output),
//! so the view is one mip and one slice; its size is the mip's.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::clear_area::mip_extent;
use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;

use super::{TARGETS, This};

/// The mip and array range a view description names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewSub {
    pub(crate) mip: u32,
    pub(crate) first: u32,
    /// `ArraySize` (`u32::MAX` = to the end).
    pub(crate) size: u32,
}

/// Decodes the six words of a `D3D12_RENDER_TARGET_VIEW_DESC` (`depth` false:
/// format, dimension, union) or `D3D12_DEPTH_STENCIL_VIEW_DESC` (format,
/// dimension, flags, union). Unknown dimensions name the base subresource.
pub(crate) fn view_sub(w: [u32; 6], depth: bool) -> ViewSub {
    let f = if depth { &w[3..] } else { &w[2..] };
    let at = |i: usize| f.get(i).copied().unwrap_or(0);
    let (mip, first, size) = if depth {
        match w[1] {
            1 | 3 => (at(0), 0, 1),
            2 | 4 => (at(0), at(1), at(2)),
            6 => (0, at(0), at(1)),
            _ => (0, 0, 1),
        }
    } else {
        match w[1] {
            2 | 4 | 8 => (at(0), 0, 1),
            3 | 5 => (at(0), at(1), at(2)),
            7 => (0, at(0), at(1)),
            _ => (0, 0, 1),
        }
    };
    ViewSub { mip, first, size }
}

impl ViewSub {
    /// The `(mip, slice)` a pass draws into on an image of `mips` x `layers`,
    /// or `None` when it names a range outside the image (then the whole-resource
    /// view stands). Slice and size are clamped; only the first slice is drawn.
    pub(crate) fn resolve(self, mips: u32, layers: u32) -> Option<(u32, u32)> {
        (self.mip < mips.max(1) && self.first < layers.max(1)).then_some((self.mip, self.first))
    }

    /// Whether this is what the whole-resource view already is: it views mip 0, slice 0
    /// (a view of one layer, as a pass without a `Layer` output draws).
    pub(crate) fn is_base(self, layers: u32) -> bool {
        let _ = layers;
        self.mip == 0 && self.first == 0
    }
}

/// A pass attachment: the handles `OMSetRenderTargets` records.
pub(crate) struct Attach {
    pub(crate) image: u64,
    pub(crate) view: u64,
    pub(crate) format: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
}

static SUBVIEWS: AtomicU64 = AtomicU64::new(0);
static BASE: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

/// Counts for `counters-*.json`-style reports: `(sub-views made or reused for
/// a pass, base views, ranges that fell back to the whole view)`.
pub(crate) fn counts() -> (u64, u64, u64) {
    (SUBVIEWS.load(Ordering::Relaxed), BASE.load(Ordering::Relaxed), FALLBACK.load(Ordering::Relaxed))
}

/// The raw view of one mip and slice of `target`, made once and kept: the pass attachment
/// (`depth_plane` false: every aspect of the format) or a depth-only sampled view of a
/// combined depth image (the source of a depth copy). Making one widens the image's
/// barriers to all its subresources.
pub(super) fn sub_view(
    device: &Device,
    target: &mut super::Target,
    mip: u32,
    layer: u32,
    depth_plane: bool,
) -> Option<u64> {
    let key = (mip, layer, depth_plane);
    if let Some((_, _, _, v)) = target.attach.iter().find(|(m, l, p, _)| (*m, *l, *p) == key) {
        return Some(v.raw());
    }
    let image = std::sync::Arc::clone(&target.image);
    let d = image.description();
    let view = ImageView::of_subresource(device, &image, mip, layer, depth_plane).ok()?;
    let raw = view.raw();
    target.attach.push((mip, layer, depth_plane, view));
    // Every transition of this image must now cover all its subresources.
    victory_vulkan::target_layout::widen_barriers(image.handle(), d.mip_levels(), d.array_layers());
    Some(raw)
}

/// The attachment view of `resource` for `sub` (made once per `(mip, slice)`
/// and kept, like `firsts`), with its size and subresource. With
/// `VICTORY_TARGET_SUBVIEWS=0`, or a base range, the whole-resource view
/// (`super::handles`).
pub(crate) fn attachment(device: &Device, resource: This, sub: ViewSub) -> Option<Attach> {
    TARGETS
        .with_mut(resource as usize, |target| {
            target
                .last_used_frame
                .store(crate::frame::current(), Ordering::Relaxed);
            let image = std::sync::Arc::clone(&target.image);
            let d = image.description();
            let base = |target: &super::Target| Attach {
                image: image.raw(),
                view: target.view.raw(),
                format: image.format_bits(),
                width: d.width,
                height: d.height,
                mip: 0,
                layer: 0,
            };
            if !victory_vulkan::clear_area::subviews_enabled() {
                if !sub.is_base(d.array_layers()) {
                    let n = FALLBACK.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        tracing::warn!(?sub, n, "a pass target names a mip or array slice of its resource: drawn into the whole-resource view (VICTORY_TARGET_SUBVIEWS=0)");
                    }
                }
                return base(target);
            }
            if sub.is_base(d.array_layers()) {
                BASE.fetch_add(1, Ordering::Relaxed);
                return base(target);
            }
            let Some((mip, layer)) = sub.resolve(d.mip_levels(), d.array_layers()) else {
                FALLBACK.fetch_add(1, Ordering::Relaxed);
                return base(target);
            };
            let Some(view) = sub_view(device, target, mip, layer, false) else {
                FALLBACK.fetch_add(1, Ordering::Relaxed);
                return base(target);
            };
            SUBVIEWS.fetch_add(1, Ordering::Relaxed);
            let extent = mip_extent(d.width, d.height, mip);
            Attach {
                image: image.raw(),
                view,
                format: image.format_bits(),
                width: extent.width,
                height: extent.height,
                mip,
                layer,
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_views_decode_by_dimension() {
        // TEXTURE2D: mip, plane.
        assert_eq!(view_sub([37, 4, 3, 0, 0, 0], false), ViewSub { mip: 3, first: 0, size: 1 });
        // TEXTURE2DARRAY: mip, first slice, size, plane.
        assert_eq!(view_sub([37, 5, 1, 2, 4, 0], false), ViewSub { mip: 1, first: 2, size: 4 });
        // TEXTURE2DMSARRAY: first slice, size.
        assert_eq!(view_sub([37, 7, 5, 2, 0, 0], false), ViewSub { mip: 0, first: 5, size: 2 });
        // Unknown / buffer: the base.
        assert_eq!(view_sub([37, 0, 9, 9, 9, 9], false), ViewSub { mip: 0, first: 0, size: 1 });
    }

    #[test]
    fn depth_views_decode_by_dimension_after_the_flags_word() {
        // TEXTURE2D (3): flags, mip.
        assert_eq!(view_sub([45, 3, 0, 2, 0, 0], true), ViewSub { mip: 2, first: 0, size: 1 });
        // TEXTURE2DARRAY (4): flags, mip, first slice, size: a cascade.
        assert_eq!(view_sub([45, 4, 0, 0, 3, 1], true), ViewSub { mip: 0, first: 3, size: 1 });
        // TEXTURE2DMSARRAY (6): first slice, size.
        assert_eq!(view_sub([45, 6, 0, 4, 2, 0], true), ViewSub { mip: 0, first: 4, size: 2 });
    }

    #[test]
    fn the_base_range_is_the_whole_resource_view() {
        assert!(ViewSub { mip: 0, first: 0, size: 1 }.is_base(1));
        assert!(ViewSub { mip: 0, first: 0, size: u32::MAX }.is_base(6));
        assert!(ViewSub { mip: 0, first: 0, size: 1 }.is_base(6), "slice 0, mip 0 is what the whole view shows");
        assert!(!ViewSub { mip: 1, first: 0, size: 1 }.is_base(1));
        assert!(!ViewSub { mip: 0, first: 2, size: 1 }.is_base(6));
    }

    #[test]
    fn resolve_refuses_ranges_outside_the_image() {
        let s = ViewSub { mip: 2, first: 3, size: 1 };
        assert_eq!(s.resolve(4, 6), Some((2, 3)));
        assert_eq!(s.resolve(2, 6), None);
        assert_eq!(s.resolve(4, 3), None);
    }
}
