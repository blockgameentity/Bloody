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

/// The shape of the view `view` (a D3D12 SRV or UAV description) asks for of the
/// image `desc` becomes: an array, cube or 1D-array view when the image can
/// serve it, else [`ViewShape::PLAIN`] (counted in `imgview.fallback_*`), so the
/// tag stamped and the view built always agree. Under `VICTORY_SRV_SWIZZLE=1`
/// an SRV's shape also carries its `Shader4ComponentMapping` (word 2), so the
/// view built for it applies the mapping and keys apart from other mappings.
pub(in crate::list) fn resolved_shape(
    unordered: bool,
    view: Option<&[u32]>,
    desc: Option<&crate::resource::ResourceDesc>,
) -> ViewShape {
    let shape = array_shape(unordered, view, desc);
    with_mapping(shape, unordered, view, victory_vulkan::component_mapping::enabled())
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
