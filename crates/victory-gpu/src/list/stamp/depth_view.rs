//! Whether a view reads a depth image.

use super::*;

/// `VICTORY_DEPTH_VIEW_BACKING` (default on): `DEPTH_IMAGE_BIT` follows the format
/// of the image the view shows, not the SRV's colour spelling of it (`R16_UNORM`
/// of a `D16_UNORM` shadow map). `0`/`off`/`false`: [`is_depth_view`] alone.
fn depth_view_backing_on() -> bool {
    #[cfg(test)]
    if DEPTH_VIEW_BACKING_OFF_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| depth_view_backing_from(std::env::var("VICTORY_DEPTH_VIEW_BACKING").ok().as_deref()))
}

pub(super) fn depth_view_backing_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

#[cfg(test)]
pub(in crate::list) static DEPTH_VIEW_BACKING_OFF_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Depth flags stamped (whole stamps only, memo hits not counted); those the old
/// rule would not have set; those it set that the image refuses.
static DEPTH_VIEWS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn count_depth_view(flag: bool, old: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        crate::counters::register_provider(|out| {
            let names = ["stamp.depth_view_total", "stamp.depth_view_from_backing", "stamp.depth_view_refused_by_backing"];
            out.extend(names.iter().zip(&DEPTH_VIEWS).map(|(name, n)| ((*name).to_owned(), n.load(Relaxed))));
        });
    });
    for (n, hit) in DEPTH_VIEWS.iter().zip([flag, flag && !old, old && !flag]) {
        if hit {
            n.fetch_add(1, Relaxed);
        }
    }
}

/// Whether the slot gets `DEPTH_IMAGE_BIT`. `desc_fmt` is the raw `VkFormat` of
/// the image `desc` becomes, the answer when no target says otherwise.
pub(super) fn depth_bit(
    desc: Option<&crate::resource::ResourceDesc>,
    desc_fmt: Option<i32>,
    plane: crate::target::Plane,
    view_dxgi: u32,
    shape: ViewShape,
    used: ViewUse,
) -> bool {
    let old = is_depth_view(desc, plane, view_dxgi);
    if !depth_view_backing_on() {
        if old {
            count_depth_view(true, true);
        }
        return old;
    }
    let flag = match used {
        // Only these formats spell a view of a depth image: no lookup for the rest.
        ViewUse::Sampled(owner) if matches!(view_dxgi, 0 | 19..=22 | 39..=47 | 53..=59 | 118..=120) => owner
            .and_then(crate::target::info_of_key)
            .map(|info| info.bits)
            .or(desc_fmt)
            .map_or(old, |bits| {
                backing_is_depth(ash::vk::Format::from_raw(bits), plane, view_dxgi, shape.swizzle)
            }),
        ViewUse::Sampled(_) | ViewUse::Storage => false,
    };
    if flag || old {
        count_depth_view(flag, old);
    }
    flag
}

/// Whether a sampled view of an image in `format` has the depth aspect a
/// comparison sampler needs: not the stencil plane, and red still the depth
/// (an SRV mapping that moves it keeps the software compare).
pub(super) fn backing_is_depth(format: ash::vk::Format, plane: crate::target::Plane, view_dxgi: u32, swizzle: u16) -> bool {
    victory_vulkan::format::has_depth_aspect(format)
        && plane != crate::target::Plane::Stencil
        && !victory_vulkan::format::is_stencil_srv(view_dxgi)
        && matches!(swizzle & 7, 0 | 1)
}

/// The rule of `VICTORY_DEPTH_VIEW_BACKING=0`: the view's format as spelled, and
/// the image's only when the view names none.
fn is_depth_view(
    desc: Option<&crate::resource::ResourceDesc>,
    plane: crate::target::Plane,
    view_dxgi: u32,
) -> bool {
    use victory_vulkan::format;
    if plane == crate::target::Plane::Stencil || format::is_stencil_srv(view_dxgi) {
        return false;
    }
    if plane == crate::target::Plane::Depth || format::is_depth_srv(view_dxgi) {
        return true;
    }
    let from_view = (view_dxgi != 0).then(|| format::from_console(view_dxgi)).flatten();
    match from_view {
        Some(f) => format::has_depth_aspect(f),
        None => desc
            .and_then(|d| d.vulkan_image().ok())
            .is_some_and(|img| format::has_depth_aspect(img.format)),
    }
}
