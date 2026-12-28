//! `VICTORY_SAMPLED_ARRAYS=1` (off by default): every `TYPE_2D` view gets a one-layer `TYPE_2D_ARRAY`
//! twin over the same range, and Set 1 holds the twin. A shader can then read a plain 2D view and a
//! 2D-array view through one image type (`victory-spirv-emit`, `emitter/sampled_array.rs`: the same
//! variable, translation-keyed; the two sides must agree).
//!
//! The twin is made with its view and destroyed with it, so it lives exactly as long. Everything but
//! Set 1 (attachments, Set 2, the descriptor heap, captures) keeps the view itself.

use std::sync::OnceLock;

use ash::vk;
use ash::vk::Handle as _;

use crate::descriptor::fx::FxHashMap;

/// Whether these variables ask for twins (`var` answers a variable's value). `VICTORY_DESC_HEAP=1`
/// wins: the heap mirrors Set 1 with the plain views.
pub fn asked<'a>(var: impl Fn(&str) -> Option<&'a str>) -> bool {
    var("VICTORY_SAMPLED_ARRAYS").is_some_and(|v| v.trim() == "1") && var("VICTORY_DESC_HEAP") != Some("1")
}

/// Whether this process holds array twins in Set 1.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let [arrays, heap] = ["VICTORY_SAMPLED_ARRAYS", "VICTORY_DESC_HEAP"].map(|v| std::env::var(v).ok());
        asked(|name| if name == "VICTORY_DESC_HEAP" { heap.as_deref() } else { arrays.as_deref() })
    })
}

/// View -> twin.
#[derive(Default)]
struct Twins(FxHashMap<u64, u64>);

impl Twins {
    fn of(&self, view: vk::ImageView) -> vk::ImageView {
        self.0.get(&view.as_raw()).map_or(view, |twin| vk::ImageView::from_raw(*twin))
    }

    fn take(&mut self, view: vk::ImageView) -> Option<vk::ImageView> {
        self.0.remove(&view.as_raw()).map(vk::ImageView::from_raw)
    }
}

static TWINS: parking_lot::RwLock<Option<Twins>> = parking_lot::RwLock::new(None);

/// The create info of the twin of a view made with `info`; `None` for a view that is not plain 2D.
fn info_of<'a>(info: &vk::ImageViewCreateInfo<'a>) -> Option<vk::ImageViewCreateInfo<'a>> {
    (info.view_type == vk::ImageViewType::TYPE_2D)
        .then_some(vk::ImageViewCreateInfo { view_type: vk::ImageViewType::TYPE_2D_ARRAY, ..*info })
}

/// Makes and remembers the twin of `view`, just made with `info`. The caller holds the view gate.
///
/// # Safety
/// As `vkCreateImageView` with `info`; `view` must be given to [`forget`] before it is destroyed.
pub(super) unsafe fn make(
    device: &ash::Device,
    view: vk::ImageView,
    info: &vk::ImageViewCreateInfo<'_>,
) -> Result<(), vk::Result> {
    if !on() {
        return Ok(());
    }
    let Some(info) = info_of(info) else { return Ok(()) };
    // SAFETY: the caller's contract; only the view type differs, and a 2D view has one layer.
    let twin = unsafe { device.create_image_view(&info, None) }?;
    TWINS.write().get_or_insert_default().0.insert(view.as_raw(), twin.as_raw());
    Ok(())
}

/// What Set 1 holds for `view`: its twin, or the view itself.
pub fn sampled(view: vk::ImageView) -> vk::ImageView {
    if !on() {
        return view;
    }
    TWINS.read().as_ref().map_or(view, |twins| twins.of(view))
}

/// Takes the twin of a view about to be destroyed; the caller destroys both.
pub(super) fn forget(view: vk::ImageView) -> Option<vk::ImageView> {
    if !on() {
        return None;
    }
    TWINS.write().as_mut()?.take(view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_asks_for_twins() {
        let ask = |arrays: Option<&'static str>, heap: Option<&'static str>| {
            asked(|name| if name == "VICTORY_DESC_HEAP" { heap } else { arrays })
        };
        assert!(ask(Some("1"), None) && ask(Some(" 1 "), Some("0")));
        assert!(!ask(Some("0"), None) && !ask(Some(""), None) && !ask(None, None));
        assert!(!ask(Some("1"), Some("1")), "the descriptor heap holds plain views");
    }

    #[test]
    fn a_twin_differs_from_its_view_in_the_type_alone() {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .base_mip_level(2)
            .level_count(3)
            .base_array_layer(5)
            .layer_count(1);
        let info = vk::ImageViewCreateInfo::default()
            .image(vk::Image::from_raw(7))
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .subresource_range(range);
        let twin = info_of(&info).expect("a 2D view has a twin");
        assert_eq!(twin.view_type, vk::ImageViewType::TYPE_2D_ARRAY);
        assert_eq!((twin.image, twin.format, twin.p_next), (info.image, info.format, info.p_next));
        let r = twin.subresource_range;
        assert_eq!((r.aspect_mask, r.base_mip_level, r.level_count), (range.aspect_mask, 2, 3));
        assert_eq!((r.base_array_layer, r.layer_count), (5, 1));
        for other in [vk::ImageViewType::TYPE_1D, vk::ImageViewType::TYPE_3D, vk::ImageViewType::TYPE_2D_ARRAY] {
            assert!(info_of(&info.view_type(other)).is_none());
        }
    }

    #[test]
    fn a_view_without_a_twin_is_itself_and_a_forgotten_one_too() {
        let (view, twin) = (vk::ImageView::from_raw(1), vk::ImageView::from_raw(2));
        let mut twins = Twins::default();
        assert_eq!(twins.of(view), view);
        twins.0.insert(1, 2);
        assert_eq!(twins.of(view), twin);
        assert_eq!(twins.take(view), Some(twin));
        assert_eq!((twins.of(view), twins.take(view)), (view, None));
    }
}
