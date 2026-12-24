//! The create info of every image view, kept while `VICTORY_DESC_HEAP` is on:
//! a heap descriptor is written from a `VkImageViewCreateInfo`, and the
//! descriptor-buffer path only ever has the view handle.

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::RwLock;

use crate::descriptor::fx::FxHashMap;

/// What the descriptor needs of a view.
#[derive(Clone, Copy)]
pub struct Stored {
    image: u64,
    view_type: vk::ImageViewType,
    format: vk::Format,
    components: vk::ComponentMapping,
    range: vk::ImageSubresourceRange,
    usage: Option<vk::ImageUsageFlags>,
    min_lod: Option<f32>,
}

impl Stored {
    /// Runs `body` with the create info (and its `p_next` chain) rebuilt.
    pub fn with_info<T>(&self, body: impl FnOnce(&vk::ImageViewCreateInfo<'_>) -> T) -> T {
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(self.usage.unwrap_or_default());
        let mut lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(self.min_lod.unwrap_or(0.0));
        let mut info = vk::ImageViewCreateInfo::default()
            .image(vk::Image::from_raw(self.image))
            .view_type(self.view_type)
            .format(self.format)
            .components(self.components)
            .subresource_range(self.range);
        if self.min_lod.is_some() {
            if self.usage.is_some() {
                lod.p_next = std::ptr::from_mut(&mut usage).cast();
            }
            info.p_next = std::ptr::from_mut(&mut lod).cast();
        } else if self.usage.is_some() {
            info.p_next = std::ptr::from_mut(&mut usage).cast();
        }
        body(&info)
    }
}

fn table() -> &'static RwLock<FxHashMap<u64, Stored>> {
    static T: std::sync::OnceLock<RwLock<FxHashMap<u64, Stored>>> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

/// Records the view `raw` made from `info` (a no-op unless the heap is asked
/// for).
pub fn note(raw: vk::ImageView, info: &vk::ImageViewCreateInfo<'_>) {
    if !super::asked_once() {
        return;
    }
    let mut usage = None;
    let mut min_lod = None;
    let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
    // SAFETY: the chain is the caller's live create info.
    while let Some(node) = unsafe { next.as_ref() } {
        match node.s_type {
            vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO => {
                usage = Some(unsafe { (*next.cast::<vk::ImageViewUsageCreateInfo<'_>>()).usage });
            }
            vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT => {
                min_lod = Some(unsafe { (*next.cast::<vk::ImageViewMinLodCreateInfoEXT<'_>>()).min_lod });
            }
            _ => {}
        }
        next = node.p_next;
    }
    table().write().insert(
        raw.as_raw(),
        Stored {
            image: info.image.as_raw(),
            view_type: info.view_type,
            format: info.format,
            components: info.components,
            range: info.subresource_range,
            usage,
            min_lod,
        },
    );
}

/// Forgets a destroyed view (its handle may be reused).
pub fn forget(raw: vk::ImageView) {
    if super::asked_once() {
        table().write().remove(&raw.as_raw());
    }
}

/// The stored create info of view `raw`.
pub fn lookup(raw: u64) -> Option<Stored> {
    table().read().get(&raw).copied()
}
