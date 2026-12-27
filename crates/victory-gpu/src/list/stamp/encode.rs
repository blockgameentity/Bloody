//! The texture slot word of a stamp.

use super::*;

/// Encodes a Set 1 / Set 2 texture slot for word `+24` (`s[rsrc + 6]`), setting
/// [`victory_vulkan::pipeline::UINT_IMAGE_BIT`] when `plane == Plane::Stencil`,
/// when `view_dxgi` (non-zero typed SRV/UAV format) resolves to an unsigned or signed
/// integer Vulkan format (`*_UINT`), or when `desc` itself does, and stamping
/// the image dimension tag: the resolved `shape`'s (array, cube) or the
/// plain one of `desc.dimension` (`IMAGE_DIM_1D` / `IMAGE_DIM_2D` / `IMAGE_DIM_3D`).
/// `VICTORY_SAMPLER_STATE=1` is read once per process by `victory_vulkan::sampler_state`; a test
/// flips this under `test_serial` instead of setting the variable (only the first reader in a
/// process would honour that).
#[cfg(test)]
pub(in crate::list) static SAMPLER_STATE_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn sampler_state_on() -> bool {
    #[cfg(test)]
    if SAMPLER_STATE_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    victory_vulkan::sampler_state::enabled()
}

pub(in crate::list) fn encode_tex_slot(
    slot: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    plane: crate::target::Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> u32 {
    encode_tex_slot_for(slot, desc, plane, view_dxgi, shape, ViewUse::Sampled(None))
}

/// What the stamped slot is for, as far as `DEPTH_IMAGE_BIT` cares.
#[derive(Clone, Copy)]
pub(in crate::list) enum ViewUse {
    /// An SRV, with the key of the target that owns the image it shows when the caller knows it.
    Sampled(Option<usize>),
    /// A UAV: always a colour view (a depth resource's is its colour twin, `depth_twin`).
    Storage,
}

/// [`encode_tex_slot`] for a caller that knows the view's use.
pub(super) fn encode_tex_slot_for(
    slot: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    plane: crate::target::Plane,
    view_dxgi: u32,
    shape: ViewShape,
    used: ViewUse,
) -> u32 {
    if slot == 0 {
        return 0;
    }
    let view_fmt = (view_dxgi != 0)
        .then(|| victory_vulkan::format::from_console(view_dxgi))
        .flatten();
    let is_uint = plane == crate::target::Plane::Stencil
        || match view_fmt {
            Some(fmt) => victory_vulkan::format::is_integer(fmt),
            None => desc.is_some_and(|d| {
                d.vulkan_image()
                    .ok()
                    .is_some_and(|img| victory_vulkan::format::is_integer(img.format))
            }),
        };
    let kind = ImageKind::from_resource_dimension(desc.map_or(3, crate::resource::ResourceDesc::dimension));
    let dim_bits = shape.tag_for(kind);
    if !shape.is_plain() {
        victory_vulkan::view_shape::note_stamped_shape();
    }
    let image_fmt = desc.and_then(|d| d.vulkan_image().ok()).map(|i| i.format.as_raw());
    super::super::stamp_census::note(
        view_dxgi,
        image_fmt,
        if plane == crate::target::Plane::Stencil {
            "stencil"
        } else if is_uint {
            "uint"
        } else {
            "float"
        },
    );
    let mut encoded = slot | dim_bits;
    if sampler_state_on() && depth_bit(desc, image_fmt, plane, view_dxgi, shape, used) {
        encoded |= victory_vulkan::pipeline::DEPTH_IMAGE_BIT;
    }
    if is_uint {
        encoded |= victory_vulkan::pipeline::UINT_IMAGE_BIT;
    }
    encoded
}

/// `VICTORY_VIEW_MIP_COUNT` (default on, `=0` = old: an SRV shows every level from its first on). Runtime, no warm.
fn view_mip_count_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MIP_COUNT").is_none_or(|v| v != "0"))
}

/// The shape of the view `view` (a D3D12 SRV or UAV description) asks for of the
/// image `desc` becomes: an array, cube or 1D-array view when the image can
/// serve it, else [`ViewShape::PLAIN`] (counted in `imgview.fallback_*`), so the
/// tag stamped and the view built always agree. Under `VICTORY_SRV_SWIZZLE=1`
/// an SRV's shape also carries its `Shader4ComponentMapping` (word 2), so the
/// view built for it applies the mapping and keys apart from other mappings.
/// An SRV that ends before the image does carries its number of levels (`ViewShape::mips`).
pub(in crate::list) fn resolved_shape(
    unordered: bool,
    view: Option<&[u32]>,
    desc: Option<&crate::resource::ResourceDesc>,
) -> ViewShape {
    let shape = array_shape(unordered, view, desc);
    let mips = match (view, desc) {
        (Some(view), Some(desc)) if view_mip_count_on() => {
            view_shape::requested_mips(unordered, view, desc.mip_count(), crate::resource::view_first::arrays_on())
        }
        _ => 0,
    };
    with_mapping(shape, unordered, view, victory_vulkan::component_mapping::enabled()).with_mips(mips)
}

/// The level a committed SRV's view starts at, and its shape. A view of a depth or stencil plane (and every view under
/// `VICTORY_VIEW_MIP=0|uav`) starts at level 0 whatever it asks for.
pub(super) fn committed_sampled(
    view: Option<&[u32]>,
    plane: crate::target::Plane,
    desc: Option<&crate::resource::ResourceDesc>,
) -> (u32, ViewShape) {
    let asked = view.map_or(0, crate::resource::first_mip);
    let first = if plane == crate::target::Plane::Default { super::committed_mip(asked, false) } else { 0 };
    let shape = resolved_shape(false, view, desc);
    // Its number of levels counts from the level it asked for: from another one it would end too early.
    (first, if first == asked { shape } else { shape.with_mips(0) })
}

/// `shape` with the SRV mapping of `view` when `on` (a UAV takes none: a
/// storage view must keep the identity).
pub(in crate::list) fn with_mapping(shape: ViewShape, unordered: bool, view: Option<&[u32]>, on: bool) -> ViewShape {
    if !on || unordered {
        return shape;
    }
    let code = view.and_then(|v| v.get(2)).map_or(0, |&m| victory_vulkan::component_mapping::code(m));
    victory_vulkan::component_mapping::note_shape(code);
    shape.with_swizzle(code)
}

/// [`resolved_shape`]'s array / cube part.
pub(super) fn array_shape(
    unordered: bool,
    view: Option<&[u32]>,
    desc: Option<&crate::resource::ResourceDesc>,
) -> ViewShape {
    let (Some(view), Some(desc)) = (view, desc) else {
        return ViewShape::PLAIN;
    };
    let req = view_shape::request(unordered, view);
    if !matches!(req.view_dimension, 3 | 5 | 6 | 7 | 9 | 10) {
        return ViewShape::PLAIN;
    }
    let kind = ImageKind::from_resource_dimension(desc.dimension());
    let (shape, why) = view_shape::resolve(req, kind, desc.array_layers());
    if let Some(why) = why {
        view_shape::note_fallback(why);
        if why != Fallback::Multisampled {
            tracing::debug!(?why, ?req, "an array view falls back to the plain 2D one");
        }
    }
    shape
}

#[cfg(test)]
mod tests {
    use super::*;

    /// w410: a ped's bake made its lower mips from level 3 of its 2048x2048 target, viewed alone, and got zeros.
    #[test]
    fn a_view_of_one_level_ends_there() {
        let target = crate::resource::ResourceDesc::sampled(28, 2048, 2048).with_mips_and_flags(12, 5);
        let srv = |first, count| [28, 4, 0x1688, 0, first, count, 0, 0, 0, 0];
        let levels = |view: &[u32], unordered| resolved_shape(unordered, Some(view), Some(&target)).levels(12 - view[4].min(11));
        assert_eq!(levels(&srv(3, 1), false), 1, "LOD 3 of it is level 3, not 6");
        assert_eq!(levels(&srv(0, 1), false), 1);
        assert_eq!(levels(&srv(4, 5), false), 5);
        // To the end, said or counted: the image's own views, as before.
        for whole in [srv(3, u32::MAX), srv(3, 9), srv(0, 12)] {
            assert!(!resolved_shape(false, Some(&whole), Some(&target)).own_view());
        }
        assert_eq!(resolved_shape(true, Some(&[28, 4, 3, 0, 0, 1, 0, 0]), Some(&target)), ViewShape::PLAIN, "a UAV");
    }

    /// A layered view keeps its layers, its first and its last level, and never shares a slot key with the whole one.
    #[test]
    fn an_array_view_ends_at_its_last_level() {
        let array = crate::resource::ResourceDesc::sampled(98, 1024, 1024).with_mips_and_flags(9, 0).with_depth_or_array(3);
        let shape = |first, count| resolved_shape(false, Some(&[98, 5, 0x1688, 0, first, count, 0, 3, 0, 0]), Some(&array));
        assert_eq!((shape(2, 3).layers, shape(2, 3).levels(7)), (3, 3));
        assert_eq!(shape(2, 7).levels(7), 7);
        assert_ne!(shape(2, 3).key(98), shape(2, 7).key(98));
        assert_eq!(shape(2, 3).key(98) >> 28 & 0xf, 0, "bits 28..=31 are the first level's");
    }

    /// A view of level 3 of a depth plane starts at level 0 here: an end one level on from there hides level 3 from a LOD of 3.
    #[test]
    fn the_end_of_a_view_counts_from_the_level_it_asked_for() {
        use crate::target::Plane;
        let depth = crate::resource::ResourceDesc::sampled(19, 2048, 2048).with_mips_and_flags(12, 2);
        for (plane, format) in [(Plane::Default, 28), (Plane::Depth, 21), (Plane::Stencil, 22)] {
            for (asked, count) in [(0, 1), (3, 1), (2, 5)] {
                let (first, shape) = committed_sampled(Some(&[format, 4, 0x1688, 0, asked, count, 0, 0, 0, 0]), plane, Some(&depth));
                let end = first + shape.levels(12 - first);
                if first == asked {
                    assert_eq!(end, asked + count, "{plane:?} {asked}+{count}");
                } else {
                    assert_eq!((first, end), (0, 12), "{plane:?} {asked}+{count}: every level, as before");
                }
            }
        }
    }
}
