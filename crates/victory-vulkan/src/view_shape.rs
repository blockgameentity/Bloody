//! From a D3D12 SRV / UAV description to the tag a shader checks, the
//! `VkImageViewType` that matches it and the layers the view covers.
//!
//! The emitter picks an `OpTypeImage` from the MIMG `dim` field and checks the
//! 3-bit tag in the descriptor (`view_kind`); a view whose type disagrees with
//! the tag it was stamped under is undefined and can hang the GPU. Everything
//! here is pure: the host asks [`resolve`] once per view, builds the view the
//! answer names, and stamps `shape.tag_for(kind)`, so the two cannot differ.
//! Cubes are layered 2D arrays (face = layer; cube arrays at `6 * cube + face`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::pipeline::{
    IMAGE_DIM_1D, IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_2D_MS,
    IMAGE_DIM_2D_MS_ARRAY, IMAGE_DIM_3D, IMAGE_DIM_MASK,
};
use crate::view_kind::{tag_for_view_dimension, view_type_for_tag};

/// The kind of image behind a view (`VkImageType`), as far as view shapes care.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageKind {
    /// `TYPE_1D`.
    D1,
    /// `TYPE_2D`.
    D2,
    /// `TYPE_3D`.
    D3,
}

impl ImageKind {
    /// From a D3D12 resource dimension (`2` 1D, `3` 2D, `4` 3D; else 2D).
    pub fn from_resource_dimension(dimension: u32) -> ImageKind {
        match dimension {
            2 => ImageKind::D1,
            4 => ImageKind::D3,
            _ => ImageKind::D2,
        }
    }

    /// The tag a plain (non-arrayed) view of this kind carries.
    pub fn plain_tag(self) -> u32 {
        match self {
            ImageKind::D1 => IMAGE_DIM_1D,
            ImageKind::D2 => IMAGE_DIM_2D,
            ImageKind::D3 => IMAGE_DIM_3D,
        }
    }

    /// The view type a plain view of this kind has (`Description::view_type`).
    pub fn plain_view_type(self) -> vk::ImageViewType {
        match self {
            ImageKind::D1 => vk::ImageViewType::TYPE_1D,
            ImageKind::D2 => vk::ImageViewType::TYPE_2D,
            ImageKind::D3 => vk::ImageViewType::TYPE_3D,
        }
    }
}

/// What a view is asked to be, read from the D3D12 SRV / UAV description.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Request {
    /// The D3D12 `ViewDimension`.
    pub view_dimension: u32,
    /// First array slice (SRV cube array: `First2DArrayFace`).
    pub first: u32,
    /// Array size in slices (cubes count 6 per cube); `0` for non-arrayed views.
    pub count: u32,
}

/// The shape of a view a descriptor slot names: the tag the shader checks and
/// the layers the `VkImageView` covers. [`ViewShape::PLAIN`] is the view every
/// image always had (its own type, one layer); arrays and cubes are the rest.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ViewShape {
    /// Tag in bits 28..=30 (`IMAGE_DIM_MASK`); `0` for [`ViewShape::PLAIN`].
    pub tag: u32,
    /// First array layer of the view.
    pub first_layer: u32,
    /// Layers of the view (cube: 6 per cube, face-major).
    pub layers: u32,
    /// The SRV's component mapping as a `component_mapping::code` (`0` =
    /// identity, always `0` unless `VICTORY_SRV_SWIZZLE=1`). Independent of
    /// the layers: a plain view can carry one ([`ViewShape::own_view`]).
    pub swizzle: u16,
    /// Levels the view shows, from its first: `0` = every level the image has from there on. Set only for an SRV
    /// whose `MipLevels` ends before the image does ([`ViewShape::with_mips`]); a sample past it reads its last level.
    pub mips: u8,
}

/// Limits of [`ViewShape::key`]'s packing.
const KEY_FIRST_BITS: u32 = 13;
const KEY_LAYER_BITS: u32 = 16;
/// Width of [`ViewShape::swizzle`] and its place in [`ViewShape::key`].
const SWIZZLE_MASK: u16 = 0xfff;
const KEY_SWIZZLE_SHIFT: u32 = 16;
/// [`ViewShape::mips`] in [`ViewShape::key`]: above every DXGI format (at most 191), below the mapping.
const KEY_MIP_BITS: u32 = 5;
const KEY_MIP_SHIFT: u32 = 8;

impl ViewShape {
    /// The image's own view of its first layer, tagged as before.
    pub const PLAIN: ViewShape = ViewShape { tag: 0, first_layer: 0, layers: 0, swizzle: 0, mips: 0 };

    /// Whether this is the plain view (its layers; see [`ViewShape::own_view`]
    /// for whether the image's own views serve it).
    pub fn is_plain(self) -> bool {
        self.layers == 0
    }

    /// Whether a view of this shape is one of its own (an array/cube range, a
    /// component mapping or an end before the image's last level), not one of the image's own views.
    pub fn own_view(self) -> bool {
        !self.is_plain() || self.swizzle != 0 || self.mips != 0
    }

    /// This shape with the SRV component mapping `code` (`component_mapping::code`).
    pub fn with_swizzle(self, code: u16) -> ViewShape {
        ViewShape { swizzle: code & SWIZZLE_MASK, ..self }
    }

    /// This shape ending after `mips` levels (`0`, or more than the key holds: the image's last).
    pub fn with_mips(self, mips: u32) -> ViewShape {
        ViewShape { mips: if mips < 1 << KEY_MIP_BITS { mips as u8 } else { 0 }, ..self }
    }

    /// How many of the `rest` levels an image has from the view's first on the view covers.
    pub fn levels(self, rest: u32) -> u32 {
        if self.mips == 0 { rest } else { u32::from(self.mips).min(rest) }
    }

    /// The tag to stamp for a view of `kind`: this shape's, or the image's own.
    pub fn tag_for(self, kind: ImageKind) -> u32 {
        if self.is_plain() { kind.plain_tag() } else { self.tag & IMAGE_DIM_MASK }
    }

    /// The `VkImageViewType` the view of `kind` must have.
    pub fn view_type_for(self, kind: ImageKind) -> vk::ImageViewType {
        if self.is_plain() { kind.plain_view_type() } else { view_type_for_tag(self.tag) }
    }

    /// Whether a view of this shape can be built over an image of `kind` with
    /// `layers` layers: a non-plain shape, the image type its tag names, and a
    /// layer range inside the image.
    pub fn fits(self, kind: ImageKind, layers: u32) -> bool {
        !self.is_plain()
            && self.first_layer.saturating_add(self.layers) <= layers
            && match self.view_type_for(kind) {
                vk::ImageViewType::TYPE_2D_ARRAY => kind == ImageKind::D2,
                vk::ImageViewType::TYPE_1D_ARRAY => kind == ImageKind::D1,
                _ => false,
            }
    }

    /// One cache key for `(view_dxgi, shape)`: just `view_dxgi` when plain and
    /// unswizzled, so a cache that has only ever held such views keys exactly
    /// as before. An own end takes bits 8..=12, a mapping bits 16..=27 (formats are far below them,
    /// and `bind_sampled_texture` keeps the first mip at 28..=31); the array
    /// range takes 32..=63.
    pub fn key(self, view_dxgi: u32) -> u64 {
        let swizzle = u64::from(self.swizzle & SWIZZLE_MASK) << KEY_SWIZZLE_SHIFT;
        let dxgi = if swizzle == 0 { u64::from(view_dxgi) } else { u64::from(view_dxgi & 0xffff) | swizzle };
        let dxgi = if self.mips == 0 { dxgi } else { dxgi & !0xff00 | u64::from(self.mips) << KEY_MIP_SHIFT };
        if self.is_plain() {
            return dxgi;
        }
        let tag = u64::from(self.tag >> 28) & 7;
        let first = u64::from(self.first_layer) & ((1 << KEY_FIRST_BITS) - 1);
        let layers = u64::from(self.layers) & ((1 << KEY_LAYER_BITS) - 1);
        dxgi
            | first << 32
            | layers << (32 + KEY_FIRST_BITS)
            | tag << (32 + KEY_FIRST_BITS + KEY_LAYER_BITS)
    }
}

/// Reads the shape a D3D12 SRV (`unordered = false`) or UAV description asks
/// for. Word 0 is the format, word 1 the `ViewDimension`; the union starts at
/// word 4 for an SRV (after `Shader4ComponentMapping` and padding) and word 2
/// for a UAV. A description too short to say is a plain 2D view.
pub fn request(unordered: bool, view: &[u32]) -> Request {
    let at = |i: usize| view.get(i).copied();
    let dimension = at(1).unwrap_or(4);
    let (first, count) = match (unordered, dimension) {
        (false, 3 | 5) => (at(6), at(7)),
        (false, 7) => (at(4), at(5)),
        (false, 9) => (Some(0), Some(6)),
        (false, 10) => (at(6), at(7).map(|n| n.saturating_mul(6))),
        (true, 3 | 5) => (at(3), at(4)),
        _ => (Some(0), Some(0)),
    };
    match (first, count) {
        (Some(first), Some(count)) => Request { view_dimension: dimension, first, count },
        // An array view whose fields are missing cannot be trusted.
        _ => Request { view_dimension: 4, first: 0, count: 0 },
    }
}

/// Whether the SRV `ViewDimension` `dimension` has a `MostDetailedMip` in word 4 and a `MipLevels` in word 5: every
/// texture view but the multisampled ones (D3D12 lays all of them out alike).
pub fn has_mips(dimension: u32) -> bool {
    matches!(dimension, 2..=5 | 8..=10)
}

/// The levels a D3D12 SRV description limits its view to, for [`ViewShape::with_mips`]: `0` for a UAV, for a view
/// that reaches the last of the image's `mips` levels, and for a buffer or multisampled view; for any non-2D mipped
/// view (1D, 3D, array, cube) only when `layered`. Word 4 is `MostDetailedMip`, word 5 `MipLevels` (all ones = to the end).
///
/// The console's descriptor holds the last level, so a sample past it reads that one. The title's mip generator
/// (`CS_Texture2DMipmap*`) counts on it: it views one level and passes that level's number in the *image* as LOD.
pub fn requested_mips(unordered: bool, view: &[u32], mips: u32, layered: bool) -> u32 {
    match *view {
        [_, dimension, _, _, first, count, ..]
            if !unordered && (dimension == 4 || layered && has_mips(dimension)) && count != 0 && first.saturating_add(count) < mips => count,
        _ => 0,
    }
}

/// Why a requested shape became the plain view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fallback {
    /// Multisampled view: this backend's images are single-sampled.
    Multisampled,
    /// The image has too few layers (or the range does not fit the key).
    Layers,
    /// The image is not of the kind the view needs (a 2D array view of a 1D or
    /// 3D image, a 1D array view of a 2D image).
    Kind,
}

/// Resolves a request against the image that will back it: the shape to build
/// and stamp, and why it fell back to [`ViewShape::PLAIN`] when it did. The
/// shape returned is always one the image can serve, so a stamped tag and the
/// created view type cannot disagree.
pub fn resolve(req: Request, kind: ImageKind, image_layers: u32) -> (ViewShape, Option<Fallback>) {
    let tag = tag_for_view_dimension(req.view_dimension);
    let layers_ok = |first: u32, count: u32| -> Option<ViewShape> {
        let rest = image_layers.saturating_sub(first);
        // `0` and `-1` sizes mean "to the end" for the plain array dimensions.
        let count = if matches!(req.view_dimension, 3 | 5) && (count == 0 || count == u32::MAX) {
            rest
        } else {
            count
        };
        (count > 0
            && first < image_layers
            && count <= rest
            && first < 1 << KEY_FIRST_BITS
            && count < 1 << KEY_LAYER_BITS)
            .then_some(ViewShape { tag, first_layer: first, layers: count, swizzle: 0, mips: 0 })
    };
    match tag {
        IMAGE_DIM_2D_MS | IMAGE_DIM_2D_MS_ARRAY => (ViewShape::PLAIN, Some(Fallback::Multisampled)),
        IMAGE_DIM_2D_ARRAY | IMAGE_DIM_1D_ARRAY => {
            let needs = if tag == IMAGE_DIM_1D_ARRAY { ImageKind::D1 } else { ImageKind::D2 };
            if kind != needs {
                return (ViewShape::PLAIN, Some(Fallback::Kind));
            }
            match layers_ok(req.first, req.count) {
                Some(shape) => (shape, None),
                None => (ViewShape::PLAIN, Some(Fallback::Layers)),
            }
        }
        _ => (ViewShape::PLAIN, None),
    }
}

static FALLBACKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SHAPED_VIEWS: AtomicU64 = AtomicU64::new(0);
static STAMPED_SHAPES: AtomicU64 = AtomicU64::new(0);
static ENDED_VIEWS: AtomicU64 = AtomicU64::new(0);

/// Counts a fallback ([`resolve`]'s second answer).
pub fn note_fallback(why: Fallback) {
    FALLBACKS[why as usize].fetch_add(1, Relaxed);
}

/// Counts an array / cube `VkImageView` made.
pub fn note_shaped_view() {
    SHAPED_VIEWS.fetch_add(1, Relaxed);
}

/// Counts a view made that ends before its image's last level ([`ViewShape::mips`]).
pub fn note_ended_view() {
    ENDED_VIEWS.fetch_add(1, Relaxed);
}

/// Counts a non-plain tag stamped into a descriptor.
pub fn note_stamped_shape() {
    STAMPED_SHAPES.fetch_add(1, Relaxed);
}

/// `(name, value)` of the `imgview.*` counters.
pub fn counts() -> [(&'static str, u64); 6] {
    [
        ("fallback_ms", FALLBACKS[Fallback::Multisampled as usize].load(Relaxed)),
        ("fallback_layers", FALLBACKS[Fallback::Layers as usize].load(Relaxed)),
        ("fallback_kind", FALLBACKS[Fallback::Kind as usize].load(Relaxed)),
        ("ended_views", ENDED_VIEWS.load(Relaxed)),
        ("shaped_views", SHAPED_VIEWS.load(Relaxed)),
        ("stamped_shapes", STAMPED_SHAPES.load(Relaxed)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view_kind::tag_is_multisampled;

    fn srv(dim: u32, tail: &[u32]) -> Vec<u32> {
        let mut v = vec![0, dim, 0x1688, 0];
        v.extend_from_slice(tail);
        v
    }

    #[test]
    fn requests_read_the_srv_and_uav_unions() {
        let r = request(false, &srv(5, &[0, 5, 2, 3]));
        assert_eq!((r.view_dimension, r.first, r.count), (5, 2, 3));
        let r = request(false, &srv(9, &[0, 5]));
        assert_eq!((r.first, r.count), (0, 6));
        let r = request(false, &srv(10, &[0, 5, 6, 2]));
        assert_eq!((r.first, r.count), (6, 12));
        let r = request(false, &srv(3, &[0, 1, 1, 4]));
        assert_eq!((r.first, r.count), (1, 4));
        let r = request(false, &srv(7, &[2, 2]));
        assert_eq!((r.first, r.count), (2, 2));
        let r = request(true, &[0, 5, 1, 4, 3, 0]);
        assert_eq!((r.view_dimension, r.first, r.count), (5, 4, 3));
        assert_eq!(request(false, &[0, 5, 0, 0, 0]).view_dimension, 4, "too short");
        assert_eq!(request(false, &[]).view_dimension, 4);
    }

    #[test]
    fn views_that_end_early_key_apart_and_are_their_own() {
        let mut keys = std::collections::HashSet::new();
        for fmt in [0u32, 28, 191] {
            for swizzle in [0, 0x111] {
                for mips in 0..=16 {
                    let s = ViewShape::PLAIN.with_swizzle(swizzle).with_mips(mips);
                    assert_eq!(s.own_view(), swizzle != 0 || mips != 0);
                    assert_eq!(s.key(fmt) >> 28, 0, "bits 28..=31 are the first level's");
                    assert!(keys.insert(s.key(fmt)), "{fmt} {s:?}");
                }
            }
        }
        assert_eq!(ViewShape::PLAIN.with_mips(3).levels(2), 2);
    }

    #[test]
    fn resolve_builds_array_and_cube_shapes_and_falls_back_when_it_cannot() {
        let cube = request(false, &srv(9, &[0, 5]));
        let (s, f) = resolve(cube, ImageKind::D2, 6);
        assert_eq!((s.tag, s.first_layer, s.layers, f), (IMAGE_DIM_2D_ARRAY, 0, 6, None));
        assert_eq!(resolve(cube, ImageKind::D2, 5), (ViewShape::PLAIN, Some(Fallback::Layers)));
        assert_eq!(resolve(cube, ImageKind::D2, 1), (ViewShape::PLAIN, Some(Fallback::Layers)));
        assert_eq!(resolve(cube, ImageKind::D3, 6), (ViewShape::PLAIN, Some(Fallback::Kind)));
        let ca = request(false, &srv(10, &[0, 5, 6, 2]));
        assert_eq!(resolve(ca, ImageKind::D2, 18).0.layers, 12);
        assert_eq!(resolve(ca, ImageKind::D2, 17).1, Some(Fallback::Layers));
        let arr = request(false, &srv(5, &[0, 1, 1, 0xffff_ffff]));
        let (s, _) = resolve(arr, ImageKind::D2, 4);
        assert_eq!((s.first_layer, s.layers), (1, 3), "-1 means to the end");
        let out = request(false, &srv(5, &[0, 1, 3, 2]));
        assert_eq!(resolve(out, ImageKind::D2, 4).1, Some(Fallback::Layers));
        let a1 = request(false, &srv(3, &[0, 1, 0, 2]));
        assert_eq!(resolve(a1, ImageKind::D1, 2).0.tag, IMAGE_DIM_1D_ARRAY);
        assert_eq!(resolve(a1, ImageKind::D2, 2).1, Some(Fallback::Kind));
        let ms = request(false, &srv(6, &[0]));
        assert_eq!(resolve(ms, ImageKind::D2, 1), (ViewShape::PLAIN, Some(Fallback::Multisampled)));
        let ms_array = request(false, &srv(7, &[0, 2]));
        assert_eq!(resolve(ms_array, ImageKind::D2, 2).1, Some(Fallback::Multisampled));
        for dim in [2, 4, 8] {
            let r = request(false, &srv(dim, &[0, 1]));
            assert_eq!(resolve(r, ImageKind::D2, 9), (ViewShape::PLAIN, None));
        }
    }

    #[test]
    fn a_resolved_shape_always_agrees_with_its_view_type() {
        let ranges = [(0u32, 0u32), (0, 1), (1, 1), (0, 6), (6, 12), (3, u32::MAX), (9000, 3)];
        for dim in 0..=11u32 {
            for kind in [ImageKind::D1, ImageKind::D2, ImageKind::D3] {
                for layers in [1u32, 2, 5, 6, 7, 12, 18, 2048] {
                    for (first, count) in ranges {
                        let req = Request { view_dimension: dim, first, count };
                        let (shape, _) = resolve(req, kind, layers);
                        let tag = shape.tag_for(kind);
                        assert_eq!(view_type_for_tag(tag), shape.view_type_for(kind), "{dim} {kind:?}");
                        assert!(!tag_is_multisampled(tag));
                        if shape.is_plain() {
                            assert_eq!(tag, kind.plain_tag());
                        } else {
                            assert!(matches!(
                                shape.view_type_for(kind),
                                vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::TYPE_1D_ARRAY
                            ));
                            assert!(shape.first_layer + shape.layers <= layers);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn keys_tell_shapes_ranges_and_formats_apart() {
        let arr = |tag, first_layer, layers| ViewShape { tag, first_layer, layers, swizzle: 0, mips: 0 };
        let a = arr(IMAGE_DIM_2D_ARRAY, 0, 6);
        let keys = [
            ViewShape::PLAIN.key(0),
            a.key(0),
            arr(IMAGE_DIM_2D_ARRAY, 6, 6).key(0),
            arr(IMAGE_DIM_2D_ARRAY, 0, 12).key(0),
            arr(IMAGE_DIM_1D_ARRAY, 0, 6).key(0),
            a.key(42),
            ViewShape::PLAIN.key(42),
        ];
        for (i, x) in keys.iter().enumerate() {
            for y in &keys[i + 1..] {
                assert_ne!(x, y);
            }
        }
        assert_eq!(ViewShape::PLAIN.key(42), 42, "a plain key is the format, as before");
        assert!(ViewShape::PLAIN.is_plain() && !a.is_plain());
    }

    #[test]
    fn swizzles_key_apart_and_identity_keys_as_before() {
        use crate::component_mapping::code;
        let enc = |r: u32, g: u32, b: u32, a: u32| r | g << 3 | b << 6 | a << 9 | 0x1000;
        let a = ViewShape { tag: IMAGE_DIM_2D_ARRAY, first_layer: 0, layers: 6, swizzle: 0, mips: 0 };
        // Identity: the key, the plainness and the own-view answer are unchanged.
        for s in [ViewShape::PLAIN, a] {
            let id = s.with_swizzle(code(0x1688));
            assert_eq!(id, s);
            assert_eq!(id.key(71), s.key(71));
            assert_eq!(id.own_view(), !s.is_plain());
        }
        let grey = code(enc(0, 0, 0, 5));
        let bgra = code(enc(2, 1, 0, 3));
        let p_grey = ViewShape::PLAIN.with_swizzle(grey);
        assert!(p_grey.is_plain() && p_grey.own_view(), "a mapped plain view is a view of its own");
        let mut keys = std::collections::HashSet::new();
        for fmt in [0u32, 61, 71, 191] {
            for s in [ViewShape::PLAIN, a] {
                for sw in [0, grey, bgra] {
                    let k = s.with_swizzle(sw).key(fmt);
                    assert!(keys.insert(k), "{fmt} {s:?} {sw:#x} collides");
                    // Room for `bind_sampled_texture`'s first mip at bits 28..=31.
                    assert_eq!(k & (0xf << 28), 0);
                }
            }
        }
        // Every one of the 1296 mappings gets its own key per format.
        let all: std::collections::HashSet<u64> = (0..6u32)
            .flat_map(|r| (0..6u32).flat_map(move |g| (0..36u32).map(move |ba| enc(r, g, ba % 6, ba / 6))))
            .map(|m| ViewShape::PLAIN.with_swizzle(code(m)).key(61))
            .collect();
        assert_eq!(all.len(), 1296);
    }

    #[test]
    fn plain_tags_follow_the_resource_dimension() {
        assert_eq!(ImageKind::from_resource_dimension(2).plain_tag(), IMAGE_DIM_1D);
        assert_eq!(ImageKind::from_resource_dimension(3).plain_tag(), IMAGE_DIM_2D);
        assert_eq!(ImageKind::from_resource_dimension(4).plain_tag(), IMAGE_DIM_3D);
    }

    /// vodka's `cube_views_require_valid_mips_and_complete_faces` table (`0baee1c`,
    /// `in_texture_desc`): which SRV cube / cube-array requests an image of `depth` faces serves.
    /// Rows with a "to the end" count (vodka's `u32::MAX`) are not a D3D12 view and are left out;
    /// the others agree with `resolve` (a request overflowing `first + layers` saturates).
    #[test]
    fn cube_requests_are_served_like_vodkas_validation() {
        let served = |dim: u32, depth: u32, first: u32, cubes: u32| {
            let req = request(false, &srv(dim, &[1, 1, first, cubes]));
            let (shape, why) = resolve(req, ImageKind::D2, depth);
            assert_eq!(!shape.is_plain(), why.is_none(), "a plain answer says why");
            !shape.is_plain()
        };
        // TextureCube: six faces needed.
        assert!(!served(9, 5, 0, 0));
        assert!(served(9, 6, 0, 0));
        assert!(served(9, 12, 0, 0), "a cube of an image of two cubes shows the first");
        // TextureCubeArray: (depth, First2DArrayFace, NumCubes, served).
        for (depth, first, cubes, ok) in [
            (11, 0, 2, false), (12, 0, 2, true), (11, 6, 1, false), (12, 6, 1, true),
            (12, 12, 1, false), (12, u32::MAX, 1, false), (12, 0, 0, false), (7, 1, 1, true),
            (6, 1, 1, false), (12, 0, u32::MAX - 1, false), (12, 0, 1, true),
        ] {
            assert_eq!(served(10, depth, first, cubes), ok, "depth {depth} first {first} cubes {cubes}");
        }
    }
}

#[cfg(test)]
mod fits_tests {
    use super::*;

    #[test]
    fn a_shape_fits_only_the_image_kind_its_tag_names_and_its_own_layers() {
        let s = |tag, first_layer, layers| ViewShape { tag, first_layer, layers, swizzle: 0, mips: 0 };
        let a2 = s(IMAGE_DIM_2D_ARRAY, 0, 6);
        assert!(a2.fits(ImageKind::D2, 6));
        assert!(!a2.fits(ImageKind::D2, 5), "too few layers");
        assert!(!a2.fits(ImageKind::D1, 6) && !a2.fits(ImageKind::D3, 6));
        assert!(s(IMAGE_DIM_2D_ARRAY, 6, 6).fits(ImageKind::D2, 12));
        assert!(!s(IMAGE_DIM_2D_ARRAY, 7, 6).fits(ImageKind::D2, 12));
        let a1 = s(IMAGE_DIM_1D_ARRAY, 1, 2);
        assert!(a1.fits(ImageKind::D1, 3) && !a1.fits(ImageKind::D2, 3));
        assert!(!ViewShape::PLAIN.fits(ImageKind::D2, 9), "plain views are not shaped");
    }

    #[test]
    fn every_resolved_shape_fits_its_image() {
        for dim in 0..=11u32 {
            for kind in [ImageKind::D1, ImageKind::D2, ImageKind::D3] {
                for layers in [1u32, 6, 12] {
                    let (shape, _) = resolve(Request { view_dimension: dim, first: 0, count: 6 }, kind, layers);
                    assert!(shape.is_plain() || shape.fits(kind, layers));
                }
            }
        }
    }
}
