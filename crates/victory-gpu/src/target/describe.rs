//! What a frame capture needs to know about the images a stream names: their
//! creation parameters, and which of their views exist and how each was made.

use std::collections::BTreeSet;

use victory_vulkan::capture::model::{ImageRec, ViewRec};

use super::TARGETS;

/// Every target holding one of `images` or `views`: its image and all its
/// views. A view the capture cannot say the range of is `role: "other"`.
pub(crate) fn describe(images: &BTreeSet<u64>, views: &BTreeSet<u64>) -> (Vec<ImageRec>, Vec<ViewRec>) {
    let (mut out_images, mut out_views) = (Vec::new(), Vec::new());
    TARGETS.for_each(|key, t| {
        let image_raw = t.image.raw();
        if let Some(twin) = &t.depth_uav_twin {
            twin_records(key, image_raw, twin, images, views, &mut out_images, &mut out_views);
        }
        let mut mine: Vec<(u64, String, i32)> = vec![(t.view.raw(), "whole".into(), t.image.format_bits())];
        if let Some(v) = t.depth_view() {
            mine.push((v.raw(), "depth".into(), t.image.format_bits()));
        }
        if let Some(v) = t.stencil_view() {
            mine.push((v.raw(), "stencil".into(), t.image.format_bits()));
        }
        for (mip, plane, v) in t.firsts() {
            mine.push((v.raw(), format!("first:{mip}:{plane:?}"), t.image.format_bits()));
        }
        for (mip, _storage, _dxgi, v) in t.format_views() {
            mine.push((v.raw(), format!("other:cast-from-mip-{mip}"), 0));
        }
        if !images.contains(&image_raw) && !mine.iter().any(|(v, _, _)| views.contains(v)) {
            return;
        }
        let d = t.image.description();
        out_images.push(ImageRec {
            handle: image_raw,
            format: t.image.format_bits(),
            width: d.width,
            height: d.height,
            kind: victory_vulkan::capture::build::kind_of(&d).into(),
            depth: d.depth,
            mips: d.mips,
            layers: d.layers,
            usage: d.usage.as_raw(),
            label: format!("target key {key:#x} mip_shift {}", t.mip_shift),
            layout: 0,
            phase: String::new(),
            content: None,
        });
        for (handle, role, format) in mine {
            let (role, other) = match role.strip_prefix("other:") {
                Some(why) => ("other".to_owned(), Some(why.to_owned())),
                None => (role, None),
            };
            let _ = other;
            out_views.push(ViewRec {
                handle,
                image: image_raw,
                role,
                format,
                base_mip: 0,
                mips: d.mips,
                base_layer: 0,
                layers: d.layers,
                aspect: 0,
            });
        }
    });
    (out_images, out_views)
}

/// What an image dump needs of a target's image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageInfo {
    pub raw: u64,
    /// The Vulkan format number.
    pub bits: i32,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    /// Z slices of a 3D image (`1` for anything else).
    pub depth: u32,
}

/// The z slices of a 3D image (`1` for 1D and 2D).
fn slices_of(d: &victory_vulkan::image::Description) -> u32 {
    if d.image_type == ash::vk::ImageType::TYPE_3D { d.depth.max(1) } else { 1 }
}

/// The image of the target `key` stands for, with its shape.
pub(crate) fn info_of_key(key: usize) -> Option<ImageInfo> {
    TARGETS.with_ref(key, |t| {
        let d = t.image.description();
        ImageInfo { raw: t.image.raw(), bits: t.image.format_bits(), width: d.width, height: d.height, mips: d.mips, layers: d.layers, depth: slices_of(&d) }
    })
}

/// The storage twin (`depth_twin.rs`) behind a UAV of depth target `key`'s depth (`stencil` false) or
/// stencil plane: what a compute shader's UAV writes land in before the barrier syncs them into the
/// depth image. `None` when the target has no such twin (yet).
pub(crate) fn twin_info_of_key(key: usize, stencil: bool) -> Option<ImageInfo> {
    TARGETS
        .with_ref(key, |t| {
            let twin = if stencil { t.stencil_uav_twin.as_deref() } else { t.depth_uav_twin.as_deref() }?;
            let d = twin.image.description();
            Some(ImageInfo { raw: twin.image.raw(), bits: twin.image.format_bits(), width: d.width, height: d.height, mips: d.mips, layers: d.layers, depth: slices_of(&d) })
        })
        .flatten()
}

/// The raw image of the target `key` stands for.
pub(crate) fn image_of_key(key: usize) -> Option<u64> {
    TARGETS.with_ref(key, |t| t.image.raw())
}

/// Live storage image handle, view, and `[width, height, depth]` for `VICTORY_AMBIENT`.
/// When `require_r32ui` is true, returns an `R32_UINT` storage view (matching `uimage2D r32ui`
/// over `R9G9B9E5` aliases) or `None` if no compatible view exists.
pub(crate) fn ambient_storage_image(
    key: usize,
    view_dxgi: u32,
    require_r32ui: bool,
) -> Option<(u64, u64, [u32; 3])> {
    TARGETS
        .with_ref(key, |t| {
            if !t.image.supports_storage() {
                return None;
            }
            let d = t.image.description();
            let extent = [d.width, d.height, slices_of(&d)];
            let r32ui = victory_vulkan::format::numbers::r32_uint();
            let view = if require_r32ui {
                if t.image.format_bits() == r32ui {
                    t.view.raw()
                } else {
                    t.extra.as_deref().and_then(|e| {
                        e.format_views
                            .iter()
                            .find(|&&(mip, storage, fmt, _)| mip == 0 && storage && fmt == 42)
                            .map(|v| v.3.raw())
                    })?
                }
            } else if view_dxgi != 0 {
                t.extra
                    .as_deref()
                    .and_then(|e| {
                        e.format_views
                            .iter()
                            .find(|&&(mip, storage, fmt, _)| mip == 0 && storage && fmt == view_dxgi)
                            .map(|v| v.3.raw())
                    })
                    .unwrap_or_else(|| t.view.raw())
            } else {
                t.view.raw()
            };
            Some((t.image.raw(), view, extent))
        })
        .flatten()
}

/// Live sampled depth image handle, depth-aspect view, and `[width, height, depth]` for `VICTORY_AMBIENT`.
pub(crate) fn ambient_depth_image(key: usize) -> Option<(u64, u64, [u32; 3])> {
    TARGETS
        .with_ref(key, |t| {
            let d = t.image.description();
            let extent = [d.width, d.height, slices_of(&d)];
            // Prefer the explicit depth-aspect view (required for combined depth-stencil images);
            // fall back to `t.view` only for pure depth-only formats (e.g. D32_SFLOAT / D16_UNORM).
            let view = if let Some(v) = t.depth_view() {
                v.raw()
            } else if matches!(t.image.format_bits(), 124..=126) {
                t.view.raw()
            } else {
                return None;
            };
            Some((t.image.raw(), view, extent))
        })
        .flatten()
}

/// An image a capture may read back.
pub(crate) struct Candidate {
    pub raw: u64,
    pub image: std::sync::Arc<victory_vulkan::image::Image>,
    /// Sampled, bound or created at `min_frame` or later.
    pub recent: bool,
    /// A render target, depth target or UAV: the GPU writes it, so what it
    /// held before the frame matters (history buffers).
    pub writable: bool,
}

/// Every target, with whether it was used since `min_frame`.
pub(crate) fn candidates(min_frame: u64) -> Vec<Candidate> {
    use std::sync::atomic::Ordering;
    const WRITABLE: u32 = 0x8 | 0x10 | 0x20; // STORAGE | COLOR_ATTACHMENT | DEPTH_STENCIL_ATTACHMENT
    let mut out = Vec::new();
    TARGETS.for_each(|_, t| {
        let recent = t.last_used_frame.load(Ordering::Relaxed) >= min_frame;
        let of = |image: &std::sync::Arc<victory_vulkan::image::Image>| Candidate {
            raw: image.raw(),
            image: std::sync::Arc::clone(image),
            recent,
            writable: image.description().usage.as_raw() & WRITABLE != 0,
        };
        out.push(of(&t.image));
        // A depth twin is the title's UAV view of the depth plane: read with its depth target.
        if let Some(twin) = &t.depth_uav_twin {
            out.push(of(&twin.image));
        }
    });
    out
}

/// The depth-plane UAV twin of target `key` (image `depth`), when the commands name it or one
/// of its views (a `CopyDepthFromImage` source, a storage slot the title's UAV writes through).
fn twin_records(
    key: usize,
    depth: u64,
    twin: &super::depth_twin::DepthUavTwin,
    images: &BTreeSet<u64>,
    views: &BTreeSet<u64>,
    out_images: &mut Vec<ImageRec>,
    out_views: &mut Vec<ViewRec>,
) {
    let parts = TwinParts {
        key,
        depth,
        image: twin.image.raw(),
        format: twin.image.format_bits(),
        description: twin.image.description(),
        mode: twin.mode,
        views: [twin.read_view.raw(), twin.storage_float_view.raw(), twin.storage_uint_view.raw()],
    };
    if let Some((image, mut mine)) = parts.records(images, views) {
        if image.layers > 1 {
            for rec in &mut mine[1..] {
                rec.role = "depth-twin-array".into();
                rec.layers = image.layers;
            }
            for (i, (read, dst)) in twin.slices.iter().enumerate() {
                let base_layer = i as u32 + 1;
                let mut src = victory_vulkan::capture::twins::twin_view(read.raw(), image.handle, mine[0].format);
                src.base_layer = base_layer;
                src.role = "depth-twin-slice".into();
                out_views.push(src);
                out_views.push(ViewRec {
                    handle: dst.raw(), image: depth, base_layer, layers: 1, mips: 1,
                    role: "depth-twin-attachment".into(), ..Default::default()
                });
            }
        }
        out_images.push(image);
        out_views.extend(mine);
    }
}

/// What a capture records of a depth twin, apart from the live objects.
pub(crate) struct TwinParts {
    pub key: usize,
    /// The depth target's image.
    pub depth: u64,
    pub image: u64,
    pub format: i32,
    pub description: victory_vulkan::image::Description,
    pub mode: victory_vulkan::depth_copy::DepthCopyMode,
    /// `(read, storage float, storage uint)` views.
    pub views: [u64; 3],
}

impl TwinParts {
    /// The twin's image and its three views (each a whole-range "cast" in its own format), or
    /// `None` when neither the image nor a view is among the named ones.
    pub(crate) fn records(&self, images: &BTreeSet<u64>, views: &BTreeSet<u64>) -> Option<(ImageRec, Vec<ViewRec>)> {
        use victory_vulkan::capture::twins;
        if !images.contains(&self.image) && !self.views.iter().any(|v| views.contains(v)) {
            return None;
        }
        let d = &self.description;
        let (read, float, uint) = self.mode.twin_view_formats();
        let image = ImageRec {
            handle: self.image,
            format: self.format,
            width: d.width,
            height: d.height,
            kind: victory_vulkan::capture::build::kind_of(d).into(),
            depth: d.depth,
            mips: d.mips,
            layers: d.layers,
            usage: d.usage.as_raw(),
            label: format!("{} of image {:#x} (target key {:#x})", twins::LABEL, self.depth, self.key),
            layout: 0,
            phase: String::new(),
            content: None,
        };
        let formats = [read, float, uint];
        let mine = self.views.iter().zip(formats).map(|(v, f)| twins::twin_view(*v, self.image, f.as_raw())).collect();
        Some((image, mine))
    }
}
