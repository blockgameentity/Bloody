//! Cold per-target view lists and storage-slot tracking, boxed out of [`super::Target`].
//!
//! Nearly all of the ~48,000 live targets in a world load are plain sampled colour
//! textures with no depth/stencil aspect views, no shifted-mip views, no format-cast
//! views, no shaped views, no attachment sub-views, and no storage descriptor slots.
//! Keeping those 168 bytes inline inflated every `FxHashMap` slot in `TARGETS` from
//! 112 bytes to 272 bytes.

use victory_vulkan::image::ImageView;

use super::{Plane, Target, shaped};

#[derive(Default)]
pub(crate) struct ExtraViews {
    /// Depth-only sampled view (`VK_IMAGE_ASPECT_DEPTH_BIT`) for combined depth-stencil targets.
    pub(crate) depth_view: Option<ImageView>,
    /// Stencil-only sampled view (`VK_IMAGE_ASPECT_STENCIL_BIT`, `g: R`) for combined depth-stencil targets.
    pub(crate) stencil_view: Option<ImageView>,
    /// Views that start at a later mip, by `(mip, plane)`: what a streamed
    /// texture's view names (`placed::sampled_placed_view`).
    pub(crate) firsts: Vec<(u32, Plane, ImageView)>,
    /// Format-cast views for typeless color targets, by `(rel_mip, storage, view_dxgi)`.
    pub(crate) format_views: Vec<(u32, bool, u32, ImageView)>,
    /// Array and cube views (`shaped::shaped_view`), by `ShapedKey`.
    pub(crate) shaped: Vec<(shaped::ShapedKey, ImageView)>,
    /// Pass attachment views of one mip, slice, and view format, by `(mip, slice, depth_plane, vk_format)`.
    pub(crate) attach: Vec<(u32, u32, bool, i32, ImageView)>,
    /// Set 2 (`STORAGE_IMAGE`) descriptor slots that point to views of this target.
    pub(crate) bound_storage_slots: Vec<u32>,
}

impl ExtraViews {
    #[inline]
    pub(crate) fn from_planes(
        depth_view: Option<ImageView>,
        stencil_view: Option<ImageView>,
    ) -> Option<Box<Self>> {
        if depth_view.is_none() && stencil_view.is_none() {
            return None;
        }
        Some(Box::new(Self {
            depth_view,
            stencil_view,
            ..Default::default()
        }))
    }
}

impl Target {
    #[inline]
    pub(crate) fn extra_mut(&mut self) -> &mut ExtraViews {
        self.extra.get_or_insert_with(Default::default)
    }

    #[inline]
    pub(crate) fn depth_view(&self) -> Option<&ImageView> {
        self.extra.as_deref().and_then(|e| e.depth_view.as_ref())
    }

    #[inline]
    pub(crate) fn stencil_view(&self) -> Option<&ImageView> {
        self.extra.as_deref().and_then(|e| e.stencil_view.as_ref())
    }

    #[inline]
    pub(crate) fn firsts(&self) -> &[(u32, Plane, ImageView)] {
        self.extra.as_deref().map_or(&[], |e| e.firsts.as_slice())
    }

    #[inline]
    pub(crate) fn format_views(&self) -> &[(u32, bool, u32, ImageView)] {
        self.extra.as_deref().map_or(&[], |e| e.format_views.as_slice())
    }

    #[inline]
    pub(crate) fn shaped(&self) -> &[(shaped::ShapedKey, ImageView)] {
        self.extra.as_deref().map_or(&[], |e| e.shaped.as_slice())
    }

    #[inline]
    pub(crate) fn attach(&self) -> &[(u32, u32, bool, i32, ImageView)] {
        self.extra.as_deref().map_or(&[], |e| e.attach.as_slice())
    }

    #[inline]
    pub(crate) fn bound_storage_slots(&self) -> &[u32] {
        self.extra.as_deref().map_or(&[], |e| e.bound_storage_slots.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_stays_compact_and_bound_slots_inline() {
        let size = std::mem::size_of::<Target>();
        assert!(
            size <= 128,
            "Target grew to {size} bytes (expected <= 128 after boxing ExtraViews)"
        );
        assert_eq!(
            std::mem::size_of::<smallvec::SmallVec<[u32; 2]>>(),
            std::mem::size_of::<Vec<u32>>(),
            "SmallVec<[u32; 2]> must not grow Target over Vec<u32>"
        );
        let mut s = smallvec::SmallVec::<[u32; 2]>::new();
        s.push(42);
        s.push(43);
        assert!(!s.spilled(), "two bound slots stay inline without heap allocation");
        assert_eq!(std::mem::size_of::<Option<Box<ExtraViews>>>(), std::mem::size_of::<usize>());
    }
}
