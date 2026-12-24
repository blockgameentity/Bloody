//! Where a title clear lands inside its view: the subresource the view names
//! and the rectangles `ClearRenderTargetView` / `ClearDepthStencilView` were
//! given (D3D12: rectangles are in texels of the view's mip, are not clipped
//! by the scissor, and an empty list clears the whole view).
//!
//! A [`ClearArea`] rides on `Command::ClearTarget`; a clear without one is the
//! old whole-image clear (`VICTORY_CLEAR_RECTS=0` / `VICTORY_TARGET_SUBVIEWS=0`
//! never build one).

use ash::vk;

/// `VICTORY_CLEAR_RECTS=0` clears the whole view whatever rectangles the
/// title gave (the old behaviour).
pub fn rects_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CLEAR_RECTS").as_deref() != Ok("0"))
}

/// `VICTORY_TARGET_SUBVIEWS=0` draws every pass into the whole-resource view
/// (mip 0, slice 0), whatever mip or array slice the title's view names.
pub fn subviews_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TARGET_SUBVIEWS").as_deref() != Ok("0"))
}

/// The part of an image a clear touches.
#[derive(Clone, Debug, PartialEq)]
pub struct ClearArea {
    /// The attachment view of the cleared subresource (what a pass over it
    /// names), so a clear only lands in an open pass that draws into the
    /// same mip and slice.
    pub view: vk::ImageView,
    /// The subresource's size in texels.
    pub extent: vk::Extent2D,
    /// The mip level the view names.
    pub mip: u32,
    /// The array slice the view names.
    pub layer: u32,
    /// Rectangles clipped to `extent`; empty = the whole view.
    pub rects: Vec<vk::Rect2D>,
}

impl ClearArea {
    /// Whether the clear covers the whole view (no rectangles).
    pub fn is_full(&self) -> bool {
        self.rects.is_empty()
    }

    /// Whether this clear is the whole mip 0 / slice 0 of its image with no
    /// rectangles: what a clear without an area always was.
    pub fn is_plain(&self) -> bool {
        self.is_full() && self.mip == 0 && self.layer == 0
    }
}

/// What a title's rectangle list means for a view of `extent` texels.
#[derive(Clone, Debug, PartialEq)]
pub enum Clipped {
    /// No rectangles, or one that covers the view: clear everything.
    Whole,
    /// These rectangles (clipped, none empty).
    Rects(Vec<vk::Rect2D>),
    /// Rectangles were given and none has area inside the view: clear nothing.
    Nothing,
}

/// Clips D3D12 rectangles `[left, top, right, bottom]` to a view of `extent`.
pub fn clip_rects(rects: &[[i32; 4]], extent: vk::Extent2D) -> Clipped {
    if rects.is_empty() {
        return Clipped::Whole;
    }
    let (w, h) = (i64::from(extent.width), i64::from(extent.height));
    let mut out = Vec::new();
    for &[l, t, r, b] in rects {
        let (l, t) = (i64::from(l).clamp(0, w), i64::from(t).clamp(0, h));
        let (r, b) = (i64::from(r).clamp(0, w), i64::from(b).clamp(0, h));
        if r <= l || b <= t {
            continue;
        }
        if l == 0 && t == 0 && r == w && b == h {
            return Clipped::Whole;
        }
        if out.is_empty() {
            out.reserve(rects.len());
        }
        out.push(vk::Rect2D {
            offset: vk::Offset2D { x: l as i32, y: t as i32 },
            extent: vk::Extent2D { width: (r - l) as u32, height: (b - t) as u32 },
        });
    }
    if out.is_empty() { Clipped::Nothing } else { Clipped::Rects(out) }
}

/// What the title's rectangles came to (for counters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// No rectangles given: a whole-view clear.
    Plain,
    /// Rectangles given and kept (clipped).
    Rects,
    /// Rectangles given that cover the whole view.
    Covering,
    /// Rectangles given, none inside the view: nothing is cleared.
    Nothing,
    /// Rectangles given but `VICTORY_CLEAR_RECTS=0`: the whole view is cleared.
    Ignored,
}

/// The area a title clear of `rects` on the view `view` (raw handle) of
/// `extent` texels at `(mip, layer)` records, and what it came to. `None` for
/// the area = the old whole-image clear (both switches off).
pub fn plan_area(view: u64, extent: (u32, u32), sub: (u32, u32), rects: &[[i32; 4]]) -> (Outcome, Option<ClearArea>) {
    use ash::vk::Handle;
    let size = vk::Extent2D { width: extent.0, height: extent.1 };
    let (outcome, kept) = if rects_enabled() {
        match clip_rects(rects, size) {
            Clipped::Nothing => return (Outcome::Nothing, None),
            Clipped::Whole if rects.is_empty() => (Outcome::Plain, Vec::new()),
            Clipped::Whole => (Outcome::Covering, Vec::new()),
            Clipped::Rects(r) => (Outcome::Rects, r),
        }
    } else if rects.is_empty() {
        (Outcome::Plain, Vec::new())
    } else {
        (Outcome::Ignored, Vec::new())
    };
    if !rects_enabled() && !subviews_enabled() {
        return (outcome, None);
    }
    let area = ClearArea { view: vk::ImageView::from_raw(view), extent: size, mip: sub.0, layer: sub.1, rects: kept };
    (outcome, Some(area))
}

/// The size of mip `mip` of a `width` x `height` image (`>> mip`, at least 1).
pub fn mip_extent(width: u32, height: u32, mip: u32) -> vk::Extent2D {
    vk::Extent2D { width: (width >> mip.min(31)).max(1), height: (height >> mip.min(31)).max(1) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: vk::Extent2D = vk::Extent2D { width: 512, height: 256 };

    #[test]
    fn no_rects_or_a_covering_one_is_the_whole_view() {
        assert_eq!(clip_rects(&[], E), Clipped::Whole);
        assert_eq!(clip_rects(&[[0, 0, 512, 256]], E), Clipped::Whole);
        assert_eq!(clip_rects(&[[-5, -5, 9000, 9000]], E), Clipped::Whole);
        assert_eq!(clip_rects(&[[0, 0, 10, 10], [0, 0, 512, 256]], E), Clipped::Whole);
    }

    #[test]
    fn a_half_is_clipped_and_kept() {
        let Clipped::Rects(r) = clip_rects(&[[0, 0, 256, 256], [256, -4, 700, 128]], E) else { panic!() };
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].offset.x, r[0].extent.width, r[0].extent.height), (0, 256, 256));
        assert_eq!((r[1].offset.x, r[1].offset.y, r[1].extent.width, r[1].extent.height), (256, 0, 256, 128));
    }

    #[test]
    fn empty_rects_clear_nothing() {
        assert_eq!(clip_rects(&[[10, 10, 10, 20]], E), Clipped::Nothing);
        assert_eq!(clip_rects(&[[600, 0, 700, 10]], E), Clipped::Nothing);
        assert_eq!(clip_rects(&[[5, 5, 1, 1]], E), Clipped::Nothing);
    }

    #[test]
    fn mips_halve_down_to_one_texel() {
        assert_eq!(mip_extent(512, 256, 0), E);
        assert_eq!(mip_extent(512, 256, 2), vk::Extent2D { width: 128, height: 64 });
        assert_eq!(mip_extent(512, 256, 9), vk::Extent2D { width: 1, height: 1 });
    }

    #[test]
    fn plain_means_whole_mip0_slice0() {
        let area = |mip, layer, rects: Vec<vk::Rect2D>| ClearArea { view: vk::ImageView::null(), extent: E, mip, layer, rects };
        assert!(area(0, 0, vec![]).is_plain());
        assert!(!area(1, 0, vec![]).is_plain());
        assert!(!area(0, 2, vec![]).is_plain());
        assert!(!area(0, 0, vec![vk::Rect2D::default()]).is_plain());
    }
}
