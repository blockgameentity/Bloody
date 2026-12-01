//! A title texture on this target's Vulkan device: the first half of the
//! native render-target path.
//!
//! On Windows a title's texture has a D3D12 copy made on the host device by
//! `host.rs`. There is no such device here: this crate records the title's
//! stream (`record.rs`) and replays it through `victory_vulkan`, which owns a
//! real `Device`, and that device is the only thing a `vk::Image` can come
//! from. So the image is made here, from the same
//! [`ResourceDesc::vulkan_image`] translation the Windows path uses
//! (`victory_vulkan::translate::Content`), against the device the recording
//! already has.
//!
//! What this deliberately is not, yet: nothing binds a render target to a
//! draw. `OMSetRenderTargets` reaches [`crate::list`] with a handle that names
//! a resource ([`crate::descriptor::rtv_record`]), and the view a rendering
//! pass needs is made from that resource's image — that wiring, and the
//! pipeline that goes with it, is the next step. This module is what makes
//! the image exist to wire up, so that step has something to point at
//! instead of a second translation of the same description.

use std::collections::HashMap;

use parking_lot::Mutex;

use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};

use crate::object::This;
use crate::resource::ResourceDesc;

/// One title resource's image on this device, and its whole-resource view.
pub(crate) struct Target {
    /// The image itself. Its description is the one `vulkan_image` gave, so
    /// a pass that opens on it names the format it was made with.
    pub(crate) image: Image,
    /// A view of every mip and layer, in the image's own format: what a
    /// rendering pass's attachment names.
    pub(crate) view: ImageView,
}

/// The images made so far, by the title resource they stand for.
static TARGETS: Mutex<Option<HashMap<usize, Target>>> = Mutex::new(None);

/// How many were made and how many could not be, for a run's report: a
/// texture Vulkan cannot express is refused by
/// [`ResourceDesc::vulkan_image`] and this is where that shows.
static COUNTS: [std::sync::atomic::AtomicU64; 2] = [
    const { std::sync::atomic::AtomicU64::new(0) };
    2
];

/// The image standing in for `resource`, made on `device` if it is not there
/// yet.
///
/// `None` where Vulkan cannot express the description (a 3D or 1D texture, a
/// multisampled one, a format [`victory_vulkan::format::from_console`] does
/// not know) or the device refused it. The reason is logged once per shape,
/// because a title makes thousands of textures and one reason is the answer.
pub(crate) fn image(device: &Device, resource: This, desc: &ResourceDesc) -> Option<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    if let Some(targets) = TARGETS.lock().as_ref() {
        // The title's resource outlives its image here: a released resource
        // frees it with the image (`Drop`), so a key that is present is live.
        if targets.contains_key(&key) {
            return Some(());
        }
    }
    let description = match desc.vulkan_image() {
        Ok(description) => description,
        Err(why) => {
            if COUNTS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(%why, "a title texture has no Vulkan image");
            }
            return None;
        }
    };
    let image = match Image::new(device, description) {
        Ok(image) => image,
        Err(why) => {
            if COUNTS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(%why, "vkCreateImage refused a title texture");
            }
            return None;
        }
    };
    // The aspect is the image's own (`Image::whole` derives it from the
    // format), so a depth target gets a depth view here exactly as on the
    // Windows path.
    let range = image.whole();
    let view = match ImageView::with_range(device, &image, range, description.format) {
        Ok(view) => view,
        Err(why) => {
            if COUNTS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(%why, "vkCreateImageView refused a title texture");
            }
            return None;
        }
    };
    let made = COUNTS[0].fetch_add(1, Relaxed) + 1;
    tracing::info!(
        resources = made,
        width = description.width,
        height = description.height,
        format = ?description.format,
        "a title texture is now a Vulkan image"
    );
    TARGETS.lock().get_or_insert_with(HashMap::new).insert(key, Target { image, view });
    Some(())
}

/// The handles a rendering pass names for `resource`, with its format and
/// size: `(image, view, format, width, height)`, all of them numbers so this
/// crate keeps its distance from `ash`.
pub(crate) fn handles(resource: This) -> Option<(u64, u64, i32, u32, u32)> {
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&(resource as usize))?;
    let description = target.image.description();
    Some((
        target.image.raw(),
        target.view.raw(),
        target.image.format_bits(),
        description.width,
        description.height,
    ))
}

/// The colour and depth formats the last `OMSetRenderTargets` named.
///
/// A pipeline is created with the formats of the pass it is drawn in -- a
/// mismatch under dynamic rendering is a validation error rather than a
/// wrong colour -- and a title binds its pipeline *after* it sets its
/// targets, so the targets that are set when the bind arrives are the pass
/// the pipeline is for. Kept as numbers for the same reason as [`handles`].
static FORMATS: Mutex<Option<(Vec<i32>, Option<i32>)>> = Mutex::new(None);

/// Records the formats of the pass a new target set opens.
pub(crate) fn set_formats(color: Vec<i32>, depth: Option<i32>) {
    *FORMATS.lock() = Some((color, depth));
}

/// `(colour formats, depth format)` of the pass the title last set, if any.
pub(crate) fn formats() -> Option<(Vec<i32>, Option<i32>)> {
    FORMATS.lock().clone()
}

/// Whether `resource` has an image: the view a rendering pass will name is
/// made from it, and this is the question that needs no `vk` type in the
/// answer (`victory-gpu` has no `ash` dependency, deliberately).
pub(crate) fn has(resource: This) -> bool {
    TARGETS
        .lock()
        .as_ref()
        .is_some_and(|targets| targets.contains_key(&(resource as usize)))
}

/// `(images made, descriptions Vulkan could not express)`.
pub(crate) fn counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed))
}

/// A target handle that named no resource: a target set whose view we never
/// saw created, or one the title made before this runtime recorded it.
static MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts one, and the first few say what the handle held instead: a
/// handle that names no record is either a view made before this runtime
/// started recording (there is nowhere it could be) or a slot whose record
/// this target never writes, and the two want different fixes.
pub(crate) fn missed(handle: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let seen = MISSED.fetch_add(1, Relaxed) + 1;
    if seen <= 4 {
        let mut words = [0u32; 8];
        // SAFETY: the handle is a descriptor slot the title passed back, and
        // a slot is at least 128 bytes; the read is its first 32.
        if handle != 0 {
            unsafe { std::ptr::copy_nonoverlapping(handle as *const u32, words.as_mut_ptr(), 8) };
        }
        tracing::warn!(
            handle = format_args!("{handle:x}"),
            words = format_args!("{words:x?}"),
            "a target handle names no view record"
        );
    }
}

/// How many target handles resolved to no view record at all.
pub(crate) fn missed_count() -> u64 {
    MISSED.load(std::sync::atomic::Ordering::Relaxed)
}

