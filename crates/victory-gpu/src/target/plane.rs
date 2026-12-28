//! Depth/stencil plane selection for sampled descriptor views.
//!
//! Vulkan forbids binding a combined `DEPTH | STENCIL` `VkImageView` to a
//! sampled descriptor (`VUID-VkDescriptorImageInfo-imageView-01976`). Each
//! combined depth-stencil [`Target`](super::Target) therefore keeps separate
//! single-aspect `depth_view` and `stencil_view` handles beside its combined
//! attachment `view`.

use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};

/// Which plane of a resource an SRV samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Plane {
    /// Normal color or depth-only view (falls back to depth-only on combined
    /// depth-stencil targets so `DEPTH | STENCIL` is never bound to Set 1).
    Default,
    /// Depth plane (`VK_IMAGE_ASPECT_DEPTH_BIT`).
    Depth,
    /// Stencil plane (`VK_IMAGE_ASPECT_STENCIL_BIT` with `g: R` swizzle).
    Stencil,
}

impl Plane {
    /// Classifies a D3D12 SRV DXGI format code (`desc[0]` / `view_words[0]`).
    pub(crate) fn from_dxgi(dxgi: u32) -> Self {
        if victory_vulkan::format::is_stencil_srv(dxgi) {
            Plane::Stencil
        } else if victory_vulkan::format::is_depth_srv(dxgi) {
            Plane::Depth
        } else {
            Plane::Default
        }
    }
}

/// Creates `(depth_view, stencil_view)` for combined depth-stencil images, or
/// `(None, None)` for color and depth-only images.
pub(super) fn plane_views(
    device: &Device,
    image: &Image,
) -> (Option<ImageView>, Option<ImageView>) {
    if !victory_vulkan::format::has_depth_and_stencil(image.description().format) {
        return (None, None);
    }
    (
        ImageView::depth_only(device, image).ok(),
        ImageView::stencil_only(device, image).ok(),
    )
}

impl super::Target {
    /// Returns the sampled `VkImageView` raw handle for `plane`, never handing
    /// out a combined `DEPTH | STENCIL` view when single-aspect views exist.
    pub(crate) fn view_for_plane(&self, plane: Plane) -> u64 {
        match plane {
            Plane::Stencil => self
                .stencil_view()
                .or_else(|| self.depth_view())
                .unwrap_or(&self.view)
                .raw(),
            Plane::Depth | Plane::Default => {
                self.depth_view().unwrap_or(&self.view).raw()
            }
        }
    }

    /// Whether `view_raw` matches any `ImageView` owned by this target.
    pub(crate) fn owns_view(&self, view_raw: u64) -> bool {
        self.view.raw() == view_raw
            || self.extra.as_deref().is_some_and(|e| {
                e.depth_view.as_ref().is_some_and(|v| v.raw() == view_raw)
                    || e.stencil_view.as_ref().is_some_and(|v| v.raw() == view_raw)
                    || e.firsts.iter().any(|(_, _, v)| v.raw() == view_raw)
                    || e.shaped.iter().any(|(_, v)| v.raw() == view_raw)
                    || e.attach.iter().any(|(_, _, _, _, v)| v.raw() == view_raw)
                    || e.format_views.iter().any(|(_, _, _, v)| v.raw() == view_raw)
            })
            // A depth or stencil plane UAV is a storage view of its twin, not of this image:
            // without these a twin's bind was refused and its descriptor kept slot 0, so
            // `CS_GenerateMaterialMasks` wrote the material mask into whatever slot 0 held.
            || [&self.depth_uav_twin, &self.stencil_uav_twin].into_iter().flatten().any(|t| {
                t.storage_float_view.raw() == view_raw
                    || t.storage_uint_view.raw() == view_raw
                    || t.array_storage_views
                        .as_ref()
                        .is_some_and(|(f, u)| f.raw() == view_raw || u.raw() == view_raw)
                    || t.sampled.iter().any(|(_, v)| v.raw() == view_raw)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_dxgi_classifies_depth_and_stencil_srvs() {
        let _serial = crate::test_serial::lock();
        assert_eq!(Plane::from_dxgi(21), Plane::Depth); // R32_FLOAT_X8X24_TYPELESS
        assert_eq!(Plane::from_dxgi(46), Plane::Depth); // R24_UNORM_X8_TYPELESS
        assert_eq!(Plane::from_dxgi(20), Plane::Depth); // D32_FLOAT_S8X24_UINT
        assert_eq!(Plane::from_dxgi(40), Plane::Depth); // D32_FLOAT
        assert_eq!(Plane::from_dxgi(45), Plane::Depth); // D24_UNORM_S8_UINT
        assert_eq!(Plane::from_dxgi(55), Plane::Depth); // D16_UNORM
        assert_eq!(Plane::from_dxgi(22), Plane::Stencil); // X32_TYPELESS_G8X24_UINT
        assert_eq!(Plane::from_dxgi(47), Plane::Stencil); // X24_TYPELESS_G8_UINT
        assert_eq!(Plane::from_dxgi(28), Plane::Default); // R8G8B8A8_UNORM
        assert_eq!(Plane::from_dxgi(19), Plane::Default); // R32G8X24_TYPELESS
        assert_eq!(Plane::from_dxgi(0), Plane::Default); // UNKNOWN
    }
}
