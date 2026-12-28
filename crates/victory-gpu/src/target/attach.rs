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

/// The mip, array range, and optional DXGI view format a view description names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewSub {
    pub(crate) mip: u32,
    pub(crate) first: u32,
    /// `ArraySize` (`u32::MAX` = to the end).
    pub(crate) size: u32,
    /// `D3D12_RENDER_TARGET_VIEW_DESC::Format` (`0` = resource's own format, or depth).
    pub(crate) format: u32,
}

impl ViewSub {
    pub(crate) const BASE: Self = Self { mip: 0, first: 0, size: 1, format: 0 };
}

fn rtv_view_format_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_RTV_VIEW_FORMAT").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false")
        )
    })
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
    ViewSub { mip, first, size, format: if depth { 0 } else { w[0] } }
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

static SUBVIEWS: crate::sharded::Sharded = crate::sharded::Sharded::new();
static BASE: crate::sharded::Sharded = crate::sharded::Sharded::new();
static FALLBACK: AtomicU64 = AtomicU64::new(0);

/// Counts for `counters-*.json`-style reports: `(sub-views made or reused for
/// a pass, base views, ranges that fell back to the whole view)`.
pub(crate) fn counts() -> (u64, u64, u64) {
    (SUBVIEWS.get(), BASE.get(), FALLBACK.load(Ordering::Relaxed))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttachHit {
    /// Whole-resource view returned quietly (`VICTORY_TARGET_SUBVIEWS=0` on a base subrange).
    QuietBase,
    /// Whole-resource view returned for a base subrange.
    Base,
    /// Cached non-base sub-view hit.
    SubView,
    /// `VICTORY_TARGET_SUBVIEWS=0` on a non-base subrange.
    FallbackDisabled,
    /// Subrange lies outside image mip/layer bounds.
    FallbackOutOfRange,
    /// Non-base sub-view must be created under the shard write lock.
    MissingSubView,
}

#[inline]
fn touch_frame(target: &super::Target) {
    let frame = crate::frame::current();
    if target.last_used_frame.load(Ordering::Relaxed) != frame {
        target.last_used_frame.store(frame, Ordering::Relaxed);
    }
}

#[inline]
fn base_attach(target: &super::Target) -> Attach {
    let d = target.image.description();
    Attach {
        image: target.image.raw(),
        view: target.view.raw(),
        format: target.image.format_bits(),
        width: d.width,
        height: d.height,
        mip: 0,
        layer: 0,
    }
}

fn record_hit(kind: AttachHit, sub: ViewSub) {
    match kind {
        AttachHit::QuietBase | AttachHit::MissingSubView => {}
        AttachHit::Base => BASE.add(1),
        AttachHit::SubView => SUBVIEWS.add(1),
        AttachHit::FallbackDisabled => {
            let n = FALLBACK.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(?sub, n, "a pass target names a mip or array slice of its resource: drawn into the whole-resource view (VICTORY_TARGET_SUBVIEWS=0)");
            }
        }
        AttachHit::FallbackOutOfRange => {
            FALLBACK.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Target view format for a color RTV when `sub.format` casts the image's own
/// format (for example `DXGI 28` `R8G8B8A8_UNORM` on a `DXGI 29` `R8G8B8A8_SRGB` target).
fn cast_format(target: &super::Target, sub: ViewSub) -> Option<ash::vk::Format> {
    if !rtv_view_format_enabled() || sub.format == 0 {
        return None;
    }
    let d = target.image.description();
    let vf = victory_vulkan::format::from_console(sub.format)?;
    if vf == d.format {
        return None;
    }
    if !(d.mutable_format || d.block_view_compatible)
        || !victory_vulkan::format::view_format_compatible(d.format, vf)
    {
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 {
            tracing::warn!(
                n,
                rtv_dxgi = sub.format,
                want = ?vf,
                image_format = ?d.format,
                mutable = d.mutable_format,
                "an RTV format cast was refused: rendering with the image's own format"
            );
        }
        return None;
    }
    Some(vf)
}

fn resolve_read(target: &super::Target, sub: ViewSub) -> (Option<Attach>, AttachHit) {
    touch_frame(target);
    let d = target.image.description();
    let cast = cast_format(target, sub);
    if cast.is_none() && !victory_vulkan::clear_area::subviews_enabled() {
        let kind = if sub.is_base(d.array_layers()) {
            AttachHit::QuietBase
        } else {
            AttachHit::FallbackDisabled
        };
        return (Some(base_attach(target)), kind);
    }
    if cast.is_none() && sub.is_base(d.array_layers()) {
        return (Some(base_attach(target)), AttachHit::Base);
    }
    let (mip, layer) = if victory_vulkan::clear_area::subviews_enabled() {
        let Some(pair) = sub.resolve(d.mip_levels(), d.array_layers()) else {
            return (Some(base_attach(target)), AttachHit::FallbackOutOfRange);
        };
        pair
    } else {
        (0, 0)
    };
    let vk_fmt = cast.unwrap_or(d.format);
    let key = (mip, layer, false, vk_fmt.as_raw());
    let Some((_, _, _, _, v)) = target.attach().iter().find(|(m, l, p, f, _)| (*m, *l, *p, *f) == key) else {
        return (None, AttachHit::MissingSubView);
    };
    let extent = mip_extent(d.width, d.height, mip);
    (
        Some(Attach {
            image: target.image.raw(),
            view: v.raw(),
            format: vk_fmt.as_raw(),
            width: extent.width,
            height: extent.height,
            mip,
            layer,
        }),
        AttachHit::SubView,
    )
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
    sub_view_with_format(device, target, mip, layer, depth_plane, target.image.description().format)
}

fn sub_view_with_format(
    device: &Device,
    target: &mut super::Target,
    mip: u32,
    layer: u32,
    depth_plane: bool,
    format: ash::vk::Format,
) -> Option<u64> {
    let key = (mip, layer, depth_plane, format.as_raw());
    if let Some((_, _, _, _, v)) = target.attach().iter().find(|(m, l, p, f, _)| (*m, *l, *p, *f) == key) {
        return Some(v.raw());
    }
    let image = std::sync::Arc::clone(&target.image);
    let d = image.description();
    if format != d.format {
        let features = device.optimal_format_features(format);
        if !features.contains(ash::vk::FormatFeatureFlags2::COLOR_ATTACHMENT) {
            return None;
        }
        static CASTS: AtomicU64 = AtomicU64::new(0);
        let n = CASTS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 {
            tracing::info!(
                n,
                image_format = ?d.format,
                view_format = ?format,
                width = d.width,
                height = d.height,
                mip,
                layer,
                "RTV format cast view created"
            );
        }
    }
    let view = ImageView::of_subresource_with_format(device, &image, mip, layer, depth_plane, format).ok()?;
    let raw = view.raw();
    target.extra_mut().attach.push((mip, layer, depth_plane, format.as_raw(), view));
    if d.mip_levels() > 1 || d.array_layers() > 1 {
        // Every transition of this image must now cover all its subresources.
        victory_vulkan::target_layout::widen_barriers(image.handle(), d.mip_levels(), d.array_layers());
    }
    Some(raw)
}

/// Shared control flow for [`ensure_and_attach`]: checks the read-locked fast
/// path first, validates `desc` after dropping the shard lock, and falls back
/// only on a missing sub-view (write lock) or missing/replaced image.
#[inline]
fn ensure_and_attach_with<T>(
    key: usize,
    read_attach: impl FnOnce() -> Option<(Option<T>, AttachHit)>,
    verify_desc: impl FnOnce() -> bool,
    on_hit: impl FnOnce(AttachHit),
    attach_miss: impl FnOnce() -> Option<T>,
    ensure_then_attach: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if key == 0 {
        return None;
    }
    if let Some((attached, kind)) = read_attach()
        && verify_desc()
    {
        if let Some(attach) = attached {
            on_hit(kind);
            return Some(attach);
        }
        return attach_miss();
    }
    // A table set earlier may be about to make this image, from the title's memory.
    crate::list::stamp_late::settle(crate::list::stamp_late::Why::Target);
    ensure_then_attach()
}

/// Whether `resource` has the image its description asks for: nothing set earlier can still make it.
pub(crate) fn has_image(resource: This) -> bool {
    let key = resource as usize;
    TARGETS.with_ref(key, |_| ()).is_some()
        && crate::resource::description_of(resource).is_some_and(|d| super::DESCRIPTIONS.get(key).as_ref() == Some(&d))
}

/// Tests: an attachment asked for whose image is there, or has to be made by `make`.
#[cfg(test)]
pub(crate) fn test_attach(there: bool, make: impl FnOnce()) {
    let hit = || there.then_some((Some(1u64), AttachHit::Base));
    let made = || {
        make();
        Some(1)
    };
    assert_eq!(ensure_and_attach_with(0x1000, hit, || true, |_| {}, || None, made), Some(1));
}

/// Ensures `resource` has an image matching `desc` and resolves its attachment
/// view for `sub`. On the hit path (base view or cached sub-view), locks the
/// `TARGETS` shard once for reading instead of calling `target::image` and then
/// write-locking `TARGETS` in [`attachment`].
pub(crate) fn ensure_and_attach(
    device: &Device,
    resource: This,
    desc: &crate::resource::ResourceDesc,
    sub: ViewSub,
) -> Option<Attach> {
    let key = resource as usize;
    ensure_and_attach_with(
        key,
        || TARGETS.with_ref(key, |target| resolve_read(target, sub)),
        || super::DESCRIPTIONS.get(key).as_ref() == Some(desc),
        |kind| record_hit(kind, sub),
        || attachment_write(device, resource, sub),
        || {
            super::image(device, resource, desc)?;
            attachment(device, resource, sub)
        },
    )
}

/// The attachment view of `resource` for `sub` (made once per `(mip, slice)`
/// and kept, like `firsts`), with its size and subresource. With
/// `VICTORY_TARGET_SUBVIEWS=0`, or a base range, the whole-resource view
/// (`super::handles`).
pub(crate) fn attachment(device: &Device, resource: This, sub: ViewSub) -> Option<Attach> {
    let (attached, kind) = TARGETS.with_ref(resource as usize, |target| resolve_read(target, sub))?;
    if let Some(attach) = attached {
        record_hit(kind, sub);
        return Some(attach);
    }
    attachment_write(device, resource, sub)
}

fn attachment_write(device: &Device, resource: This, sub: ViewSub) -> Option<Attach> {
    TARGETS
        .with_mut(resource as usize, |target| {
            touch_frame(target);
            let d = target.image.description();
            let cast = cast_format(target, sub);
            if cast.is_none() && !victory_vulkan::clear_area::subviews_enabled() {
                if !sub.is_base(d.array_layers()) {
                    record_hit(AttachHit::FallbackDisabled, sub);
                }
                return base_attach(target);
            }
            if cast.is_none() && sub.is_base(d.array_layers()) {
                BASE.add(1);
                return base_attach(target);
            }
            let (mip, layer) = if victory_vulkan::clear_area::subviews_enabled() {
                let Some(pair) = sub.resolve(d.mip_levels(), d.array_layers()) else {
                    FALLBACK.fetch_add(1, Ordering::Relaxed);
                    return base_attach(target);
                };
                pair
            } else {
                (0, 0)
            };
            let vk_fmt = cast.unwrap_or(d.format);
            let Some(view) = sub_view_with_format(device, target, mip, layer, false, vk_fmt) else {
                FALLBACK.fetch_add(1, Ordering::Relaxed);
                return base_attach(target);
            };
            SUBVIEWS.add(1);
            let extent = mip_extent(d.width, d.height, mip);
            Attach {
                image: target.image.raw(),
                view,
                format: vk_fmt.as_raw(),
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
        assert_eq!(view_sub([28, 4, 3, 0, 0, 0], false), ViewSub { mip: 3, first: 0, size: 1, format: 28 });
        // TEXTURE2DARRAY: mip, first slice, size, plane.
        assert_eq!(view_sub([29, 5, 1, 2, 4, 0], false), ViewSub { mip: 1, first: 2, size: 4, format: 29 });
        // TEXTURE2DMSARRAY: first slice, size.
        assert_eq!(view_sub([28, 7, 5, 2, 0, 0], false), ViewSub { mip: 0, first: 5, size: 2, format: 28 });
        // Unknown / buffer: the base.
        assert_eq!(view_sub([28, 0, 9, 9, 9, 9], false), ViewSub { mip: 0, first: 0, size: 1, format: 28 });
    }

    #[test]
    fn depth_views_decode_by_dimension_after_the_flags_word() {
        // TEXTURE2D (3): flags, mip.
        assert_eq!(view_sub([45, 3, 0, 2, 0, 0], true), ViewSub { mip: 2, first: 0, size: 1, format: 0 });
        // TEXTURE2DARRAY (4): flags, mip, first slice, size: a cascade.
        assert_eq!(view_sub([45, 4, 0, 0, 3, 1], true), ViewSub { mip: 0, first: 3, size: 1, format: 0 });
        // TEXTURE2DMSARRAY (6): first slice, size.
        assert_eq!(view_sub([45, 6, 0, 4, 2, 0], true), ViewSub { mip: 0, first: 4, size: 2, format: 0 });
    }

    #[test]
    fn the_base_range_is_the_whole_resource_view() {
        assert!(ViewSub { mip: 0, first: 0, size: 1, format: 0 }.is_base(1));
        assert!(ViewSub { mip: 0, first: 0, size: u32::MAX, format: 0 }.is_base(6));
        assert!(ViewSub { mip: 0, first: 0, size: 1, format: 0 }.is_base(6), "slice 0, mip 0 is what the whole view shows");
        assert!(!ViewSub { mip: 1, first: 0, size: 1, format: 0 }.is_base(1));
        assert!(!ViewSub { mip: 0, first: 2, size: 1, format: 0 }.is_base(6));
    }

    #[test]
    fn resolve_refuses_ranges_outside_the_image() {
        let s = ViewSub { mip: 2, first: 3, size: 1, format: 0 };
        assert_eq!(s.resolve(4, 6), Some((2, 3)));
        assert_eq!(s.resolve(2, 6), None);
        assert_eq!(s.resolve(4, 3), None);
    }

    #[test]
    fn ensure_and_attach_matches_image_then_attachment_across_all_paths() {
        // 1. Key 0 returns None immediately without touching any lock or fallback.
        let zero: Option<u64> = ensure_and_attach_with(
            0,
            || panic!("must not read key 0"),
            || panic!("must not verify key 0"),
            |_| panic!("must not count key 0"),
            || panic!("must not write-attach key 0"),
            || panic!("must not ensure key 0"),
        );
        assert_eq!(zero, None);

        // 2. Hit path (base or cached sub-view): single read + desc verify, no write or ensure.
        let mut hit_kind = None;
        let hit = ensure_and_attach_with(
            0x1000,
            || Some((Some(42u64), AttachHit::Base)),
            || true,
            |k| hit_kind = Some(k),
            || panic!("must not write-attach on hit"),
            || panic!("must not ensure on hit"),
        );
        assert_eq!(hit, Some(42));
        assert_eq!(hit_kind, Some(AttachHit::Base));

        // 3. Matching image, missing sub-view: falls back to write-locked attachment, skips image().
        let sub_miss = ensure_and_attach_with(
            0x1000,
            || Some((None, AttachHit::MissingSubView)),
            || true,
            |_| panic!("must not record hit on missing sub-view"),
            || Some(77u64),
            || panic!("must not recreate image when desc matches"),
        );
        assert_eq!(sub_miss, Some(77));

        // 4. Description mismatch: rejects read result without bumping counters, calls ensure+attach.
        let replaced = ensure_and_attach_with(
            0x1000,
            || Some((Some(42u64), AttachHit::Base)),
            || false,
            |_| panic!("must not record hit when desc changed"),
            || panic!("must not call attach_miss when desc changed"),
            || Some(99u64),
        );
        assert_eq!(replaced, Some(99));

        // 5. Missing target: skips desc verify and calls ensure+attach.
        let created = ensure_and_attach_with(
            0x1000,
            || None,
            || panic!("must not verify desc when target is absent"),
            |_| panic!("must not record hit when target is absent"),
            || panic!("must not call attach_miss when target is absent"),
            || Some(123u64),
        );
        assert_eq!(created, Some(123));
    }
}
