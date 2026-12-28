//! Classification and counters for depth-plane and stencil-plane UAV twins.
//!
//! Keeps [`super::depth_twin`] under the file-size cap and exports exact
//! served / refused-by-reason / copy-byte totals to `counters-*.json`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::depth_copy::{DepthCopy, DepthCopyMode};
use victory_vulkan::view_shape::{ImageKind, ViewShape};

/// Whether a depth/stencil UAV view is a plain 2D view or a full-image 2D array view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DepthUavKind {
    Plain,
    Array,
}

/// Why a depth/stencil UAV view could not be routed to a twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefuseReason {
    SwitchOff,
    Stencil,
    Mips,
    PartialArray,
    SingleFace,
    WrongKind,
    NoSpec,
    CreateFailed,
}

impl RefuseReason {
    pub(super) const ALL: [RefuseReason; 8] = [
        Self::SwitchOff,
        Self::Stencil,
        Self::Mips,
        Self::PartialArray,
        Self::SingleFace,
        Self::WrongKind,
        Self::NoSpec,
        Self::CreateFailed,
    ];

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::SwitchOff => "switch_off",
            Self::Stencil => "stencil",
            Self::Mips => "mips",
            Self::PartialArray => "partial_array",
            Self::SingleFace => "single_face",
            Self::WrongKind => "wrong_kind",
            Self::NoSpec => "no_spec",
            Self::CreateFailed => "create_failed",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::SwitchOff => 0,
            Self::Stencil => 1,
            Self::Mips => 2,
            Self::PartialArray => 3,
            Self::SingleFace => 4,
            Self::WrongKind => 5,
            Self::NoSpec => 6,
            Self::CreateFailed => 7,
        }
    }
}

static SERVED_PLAIN: AtomicU64 = AtomicU64::new(0);
static SERVED_ARRAY: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static COPIES: AtomicU64 = AtomicU64::new(0);
static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static ARRAY_COPIES: AtomicU64 = AtomicU64::new(0);
static ARRAY_COPY_BYTES: AtomicU64 = AtomicU64::new(0);

/// Classifies a depth/stencil UAV view request against its target image.
///
/// Plain single-layer depth UAVs retain the existing twin path (including
/// mip-chained images that skip copy-back). Any non-plain shape or multi-layer
/// target is refused with `VICTORY_DEPTH_ARRAY_TWIN=0` and must cover all layers of a
/// single-mip, non-stencil 2D image as `TYPE_2D_ARRAY` so a whole-resource
/// barrier never overwrites unwritten slices with stale twin contents.
pub(super) fn classify_depth_uav(
    shape: ViewShape,
    layers: u32,
    mip: u32,
    mips: u32,
    stencil: bool,
    arrays_on: bool,
) -> Result<DepthUavKind, RefuseReason> {
    if shape.is_plain() && layers == 1 {
        return Ok(DepthUavKind::Plain);
    }
    if !arrays_on {
        return Err(RefuseReason::SwitchOff);
    }
    if stencil {
        return Err(RefuseReason::Stencil);
    }
    if mip != 0 || mips != 1 {
        return Err(RefuseReason::Mips);
    }
    if !shape.is_plain() && !shape.fits(ImageKind::D2, layers) {
        return Err(RefuseReason::WrongKind);
    }
    if shape.is_plain() || (shape.layers == 1 && layers > 1) {
        return Err(RefuseReason::SingleFace);
    }
    if shape.first_layer != 0 || shape.layers != layers || layers == 0 {
        return Err(RefuseReason::PartialArray);
    }
    Ok(DepthUavKind::Array)
}

/// Whether `kind` needs dedicated `TYPE_2D_ARRAY` storage views alongside the
/// primary `TYPE_2D` storage views created for a single-layer twin image.
///
/// Multi-layer twins already store `TYPE_2D_ARRAY` handles in their primary
/// `storage_float_view` / `storage_uint_view` slots.
pub(super) const fn needs_extra_array_view(kind: DepthUavKind, image_layers: u32) -> bool {
    matches!(kind, DepthUavKind::Array) && image_layers == 1
}

/// Bytes per texel of the companion twin image read by `mode`.
pub(super) const fn twin_bytes_per_texel(mode: DepthCopyMode) -> u64 {
    match mode {
        DepthCopyMode::Stencil8 => 1,
        DepthCopyMode::Steps16 => 2,
        DepthCopyMode::Float => 4,
    }
}

pub(super) fn note_served(kind: DepthUavKind) {
    match kind {
        DepthUavKind::Plain => SERVED_PLAIN.fetch_add(1, Relaxed),
        DepthUavKind::Array => SERVED_ARRAY.fetch_add(1, Relaxed),
    };
}

pub(super) fn note_refused(reason: RefuseReason) -> u64 {
    REFUSED[reason.index()].fetch_add(1, Relaxed) + 1
}

/// Records the slice copies actually emitted on a UAV barrier exit (not the
/// read-only inspection calls from logging or stencil window tracking).
pub(crate) fn note_sync_copies(copies: &[DepthCopy]) {
    let depth_count = copies.iter().filter(|c| c.mode != DepthCopyMode::Stencil8).count();
    let stencil_count = copies.len() - depth_count;
    let mut total_bytes = 0u64;
    let mut array_copies = 0u64;
    let mut array_bytes = 0u64;
    for copy in copies {
        let bytes = u64::from(copy.extent.0) * u64::from(copy.extent.1) * twin_bytes_per_texel(copy.mode);
        total_bytes = total_bytes.saturating_add(bytes);
        let layered = if copy.mode == DepthCopyMode::Stencil8 { stencil_count > 1 } else { depth_count > 1 };
        if layered {
            array_copies += 1;
            array_bytes = array_bytes.saturating_add(bytes);
        }
    }
    if !copies.is_empty() {
        COPIES.fetch_add(copies.len() as u64, Relaxed);
        COPY_BYTES.fetch_add(total_bytes, Relaxed);
    }
    if array_copies > 0 {
        ARRAY_COPIES.fetch_add(array_copies, Relaxed);
        ARRAY_COPY_BYTES.fetch_add(array_bytes, Relaxed);
    }
}

/// Exports cumulative `depth_twin.*` counters for `counters-*.json`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    let mut out = Vec::with_capacity(14);
    out.push(("depth_twin.served.plain".to_owned(), SERVED_PLAIN.load(Relaxed)));
    out.push(("depth_twin.served.array".to_owned(), SERVED_ARRAY.load(Relaxed)));
    for reason in RefuseReason::ALL {
        out.push((
            format!("depth_twin.refused.{}", reason.as_str()),
            REFUSED[reason.index()].load(Relaxed),
        ));
    }
    out.push(("depth_twin.copies".to_owned(), COPIES.load(Relaxed)));
    out.push(("depth_twin.bytes".to_owned(), COPY_BYTES.load(Relaxed)));
    out.push(("depth_twin.array_copies".to_owned(), ARRAY_COPIES.load(Relaxed)));
    out.push(("depth_twin.array_bytes".to_owned(), ARRAY_COPY_BYTES.load(Relaxed)));
    out
}

/// Builds a [`DepthCopy`] for a cross-format depth-to-depth copy (e.g.
/// `D32_SFLOAT_S8_UINT` -> `D32_SFLOAT`, DXGI 19 -> 39) of the given `(mip, slice)`
/// of each side: the source's depth plane at that subresource is sampled into the
/// destination's attachment view of its own (`attach::sub_view`).
/// `VICTORY_TARGET_SUBVIEWS=0` = only mip 0 / slice 0 of single-subresource images.
pub(crate) fn cross_format_depth_copy(
    src: super::This,
    dst: super::This,
    src_sub: (u32, u32),
    dst_sub: (u32, u32),
    src_offset: (u32, u32),
    dst_offset: (u32, u32),
    extent: (u32, u32),
) -> Option<DepthCopy> {
    use super::TARGETS;
    use victory_vulkan::stream::handles;

    let subviews = victory_vulkan::clear_area::subviews_enabled();
    if !subviews && (src_sub != (0, 0) || dst_sub != (0, 0)) {
        return None;
    }
    let queue = crate::record::shared()?;
    let cached_attach_view = |target: &super::Target, sub: (u32, u32), depth_plane: bool| {
        let fmt = target.image.format_bits();
        target
            .attach
            .iter()
            .find(|(m, l, p, f, _)| (*m, *l, *p, *f) == (sub.0, sub.1, depth_plane, fmt))
            .map(|(_, _, _, _, v)| v.raw())
    };
    let src_probed = TARGETS.with_ref(src as usize, |from| {
        if !from.image.is_depth() {
            return Some(None);
        }
        let view = if src_sub == (0, 0) {
            from.depth_view.as_ref().unwrap_or(&from.view).raw()
        } else {
            let Some(view) = cached_attach_view(from, src_sub, true) else {
                return None;
            };
            view
        };
        Some(Some((from.image.raw(), from.image.format_bits(), view)))
    })?;
    let (src_image, src_format, src_view) = match src_probed {
        Some(res) => res?,
        None => TARGETS
            .with_mut(src as usize, |from| {
                if !from.image.is_depth() {
                    return None;
                }
                let view = if src_sub == (0, 0) {
                    from.depth_view.as_ref().unwrap_or(&from.view).raw()
                } else {
                    super::attach::sub_view(queue.device(), from, src_sub.0, src_sub.1, true)?
                };
                Some((from.image.raw(), from.image.format_bits(), view))
            })
            .flatten()?,
    };
    let dst_probed = TARGETS.with_ref(dst as usize, |to| {
        if !to.image.is_depth() {
            return Some(None);
        }
        let to_desc = to.image.description();
        let view = if dst_sub == (0, 0) {
            if !subviews && (to_desc.mip_levels() != 1 || to_desc.array_layers() != 1) {
                return Some(None);
            }
            to.view.raw()
        } else {
            let Some(view) = cached_attach_view(to, dst_sub, false) else {
                return None;
            };
            view
        };
        Some(Some((to.image.raw(), to.image.format_bits(), view)))
    })?;
    let (dst_image, dst_format, dst_view) = match dst_probed {
        Some(res) => res?,
        None => TARGETS
            .with_mut(dst as usize, |to| {
                if !to.image.is_depth() {
                    return None;
                }
                let to_desc = to.image.description();
                let view = if dst_sub == (0, 0) {
                    if !subviews && (to_desc.mip_levels() != 1 || to_desc.array_layers() != 1) {
                        return None;
                    }
                    to.view.raw()
                } else {
                    super::attach::sub_view(queue.device(), to, dst_sub.0, dst_sub.1, false)?
                };
                Some((to.image.raw(), to.image.format_bits(), view))
            })
            .flatten()?,
    };
    Some(DepthCopy {
        src_image: handles::image(src_image),
        src_view: handles::image_view(src_view),
        src_format: handles::format(src_format),
        dst_image: handles::image(dst_image),
        dst_view: handles::image_view(dst_view),
        dst_format: handles::format(dst_format),
        src_offset,
        dst_offset,
        extent,
        mode: DepthCopyMode::Float,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use victory_vulkan::pipeline::{IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D_ARRAY};

    fn array_shape(first_layer: u32, layers: u32) -> ViewShape {
        ViewShape { tag: IMAGE_DIM_2D_ARRAY, first_layer, layers, swizzle: 0, mips: 0 }
    }

    fn field_value(name: &str) -> u64 {
        fields().into_iter().find_map(|(k, v)| (k == name).then_some(v)).unwrap()
    }

    fn dummy_copy(mode: DepthCopyMode, extent: (u32, u32)) -> DepthCopy {
        DepthCopy {
            src_image: vk::Image::null(),
            src_view: vk::ImageView::null(),
            src_format: vk::Format::UNDEFINED,
            dst_image: vk::Image::null(),
            dst_view: vk::ImageView::null(),
            dst_format: vk::Format::UNDEFINED,
            src_offset: (0, 0),
            dst_offset: (0, 0),
            extent,
            mode,
        }
    }

    #[test]
    fn classifies_plain_and_full_array_views_including_one_layer_arrays() {
        assert_eq!(classify_depth_uav(ViewShape::PLAIN, 1, 0, 1, false, false), Ok(DepthUavKind::Plain));
        assert_eq!(classify_depth_uav(ViewShape::PLAIN, 1, 0, 4, false, false), Ok(DepthUavKind::Plain));
        assert_eq!(classify_depth_uav(ViewShape::PLAIN, 1, 0, 1, true, false), Ok(DepthUavKind::Plain));

        for layers in [1, 3, 6] {
            let full = array_shape(0, layers);
            assert_eq!(classify_depth_uav(full, layers, 0, 1, false, true), Ok(DepthUavKind::Array));
            assert_eq!(classify_depth_uav(full, layers, 0, 1, false, false), Err(RefuseReason::SwitchOff));
            assert_eq!(classify_depth_uav(full, layers, 0, 1, true, true), Err(RefuseReason::Stencil));
            assert_eq!(classify_depth_uav(full, layers, 1, 1, false, true), Err(RefuseReason::Mips));
            assert_eq!(classify_depth_uav(full, layers, 0, 2, false, true), Err(RefuseReason::Mips));
        }

        assert!(needs_extra_array_view(DepthUavKind::Array, 1));
        assert!(!needs_extra_array_view(DepthUavKind::Array, 3));
        assert!(!needs_extra_array_view(DepthUavKind::Plain, 1));
    }

    #[test]
    fn classifies_partial_single_face_and_wrong_kind_refusals() {
        assert_eq!(classify_depth_uav(ViewShape::PLAIN, 6, 0, 1, false, true), Err(RefuseReason::SingleFace));
        assert_eq!(classify_depth_uav(array_shape(0, 1), 6, 0, 1, false, true), Err(RefuseReason::SingleFace));
        assert_eq!(classify_depth_uav(array_shape(2, 1), 6, 0, 1, false, true), Err(RefuseReason::SingleFace));
        assert_eq!(classify_depth_uav(array_shape(1, 5), 6, 0, 1, false, true), Err(RefuseReason::PartialArray));
        assert_eq!(classify_depth_uav(array_shape(0, 3), 6, 0, 1, false, true), Err(RefuseReason::PartialArray));
        assert_eq!(classify_depth_uav(array_shape(0, 7), 6, 0, 1, false, true), Err(RefuseReason::WrongKind));
        let d1 = ViewShape { tag: IMAGE_DIM_1D_ARRAY, first_layer: 0, layers: 6, swizzle: 0, mips: 0 };
        assert_eq!(classify_depth_uav(d1, 6, 0, 1, false, true), Err(RefuseReason::WrongKind));
    }

    #[test]
    fn counters_track_served_refused_and_copy_bytes() {
        let _serial = crate::test_serial::lock();
        let before_plain = field_value("depth_twin.served.plain");
        let before_array = field_value("depth_twin.served.array");
        let before_switch = field_value("depth_twin.refused.switch_off");
        let before_partial = field_value("depth_twin.refused.partial_array");
        let before_copies = field_value("depth_twin.copies");
        let before_bytes = field_value("depth_twin.bytes");
        let before_acopies = field_value("depth_twin.array_copies");
        let before_abytes = field_value("depth_twin.array_bytes");

        note_served(DepthUavKind::Plain);
        note_served(DepthUavKind::Array);
        note_served(DepthUavKind::Array);
        note_refused(RefuseReason::SwitchOff);
        note_refused(RefuseReason::PartialArray);

        // One single-layer stencil copy (1 B/texel) + three layered Steps16 copies (2 B/texel).
        let copies = [
            dummy_copy(DepthCopyMode::Stencil8, (64, 32)),
            dummy_copy(DepthCopyMode::Steps16, (256, 256)),
            dummy_copy(DepthCopyMode::Steps16, (256, 256)),
            dummy_copy(DepthCopyMode::Steps16, (256, 256)),
        ];
        note_sync_copies(&copies);

        let stencil_bytes = 64 * 32;
        let array_bytes = 3 * 256 * 256 * 2;
        assert_eq!(field_value("depth_twin.served.plain") - before_plain, 1);
        assert_eq!(field_value("depth_twin.served.array") - before_array, 2);
        assert_eq!(field_value("depth_twin.refused.switch_off") - before_switch, 1);
        assert_eq!(field_value("depth_twin.refused.partial_array") - before_partial, 1);
        assert_eq!(field_value("depth_twin.copies") - before_copies, 4);
        assert_eq!(field_value("depth_twin.bytes") - before_bytes, stencil_bytes + array_bytes);
        assert_eq!(field_value("depth_twin.array_copies") - before_acopies, 3);
        assert_eq!(field_value("depth_twin.array_bytes") - before_abytes, array_bytes);
    }
}
