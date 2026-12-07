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
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};

use crate::object::This;
use crate::resource::ResourceDesc;

pub(crate) mod gpu_detile;

/// One title resource's image on this device, and its whole-resource view.
pub(crate) struct Target {
    /// The image itself. Wrapped in `Arc` so upload/readback paths can clone a
    /// handle and drop `TARGETS` before touching the staging ring or driver.
    pub(crate) image: std::sync::Arc<Image>,
    /// Tracks unique `VkImage` ownership across physically aliased targets.
    pub(crate) _tracked: std::sync::Arc<phys_cache::TrackedImage>,
    /// A view of every mip and layer, in the image's own format: what a
    /// rendering pass's attachment names.
    pub(crate) view: ImageView,
    /// Views that start at a later mip, by that mip: what a streamed
    /// texture's view names (`placed::sampled_placed_view`).
    pub(crate) firsts: Vec<(u32, ImageView)>,
    /// The first level whose content came from memory; the ones before it
    /// hold nothing (a streamed texture made before they were resident).
    pub(crate) from: u32,
    /// O14 mip shift applied when allocating the host Vulkan image (0 normally,
    /// or `base` when a read-only placed texture starts at console mip `base`).
    pub(crate) mip_shift: u32,
    /// Last frame index that sampled or created this target (for P6 LRU eviction).
    pub(crate) last_used_frame: AtomicU64,
    /// Estimated VRAM footprint in bytes (for P6 LRU eviction).
    pub(crate) vram_bytes: u64,
    /// Set 1 descriptor slots that point to views of this target.
    pub(crate) bound_slots: Vec<u32>,
}

/// The images made so far, by the title resource they stand for.
static TARGETS: Mutex<Option<HashMap<usize, Target>>> = Mutex::new(None);

/// The description each image was made for. A resource handle can be reused
/// for another texture: answering with the old image then binds the wrong
/// shape and leaves the new one leaking on every bind.
static DESCRIPTIONS: Mutex<Option<HashMap<usize, ResourceDesc>>> = Mutex::new(None);

/// Descriptions Vulkan cannot express, by resource. These cannot become
/// valid on a later call, and retrying millions of them dominated world-load
/// CPU and memory growth.
static UNSUPPORTED: Mutex<Option<std::collections::HashSet<ResourceDesc>>> = Mutex::new(None);

/// The images whose content came from title memory ([`sampled_view`],
/// [`sampled_placed_view`]), by the same key: only these may be refreshed
/// from it ([`refresh`]). A render target's content is the GPU's, and copying
/// memory over it would undo what was drawn.
static UPLOADED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

mod keep;
#[cfg(not(windows))]
mod level;
mod made;
mod mapped;
mod phys_cache;
mod placed;
mod probe;
pub(crate) use probe::probe_dump;
mod refused;
pub(crate) mod residency;
mod shown;
pub(crate) mod warm_list;
#[cfg(not(windows))]
pub(crate) use level::{Level, refresh as refresh_level};
use made::{linear_mip0, span, uploaded_with_phys};
pub(crate) use made::{
    memory_changed, memory_changed_kind, note_bound_slot, retire, retire_resource, stale, touch,
};
pub(crate) use mapped::{note_mapped, refresh_mapped};
#[cfg(test)]
pub(crate) fn test_mark_uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    made::uploaded(key, start, len, desc);
}

pub(crate) use shown::{
    key_of_image, last_pass_area, set_last_color, source as shown_source, write_png, write_png_of,
};

/// How many were made and how many could not be, for a run's report: a
/// texture Vulkan cannot express is refused by
/// [`ResourceDesc::vulkan_image`] and this is where that shows.
static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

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
    let current = TARGETS
        .lock()
        .as_ref()
        .is_some_and(|targets| targets.contains_key(&key));
    if current {
        let same = DESCRIPTIONS
            .lock()
            .as_ref()
            .and_then(|descriptions| descriptions.get(&key))
            == Some(desc);
        if same {
            touch(key);
            return Some(());
        }
        made::retire(key);
    }
    if UNSUPPORTED
        .lock()
        .as_ref()
        .is_some_and(|refused| refused.contains(desc))
    {
        return None;
    }
    let mut description = match desc.vulkan_image() {
        Ok(description) => description,
        Err(why) => {
            UNSUPPORTED
                .lock()
                .get_or_insert_with(Default::default)
                .insert(*desc);
            let refused = COUNTS[1].fetch_add(1, Relaxed) + 1;
            if refused::first_time(&format!("{desc:?}")) {
                tracing::warn!(%why, shape = ?desc, refused, "a title texture has no Vulkan image");
            }
            return None;
        }
    };
    if !desc.gpu_writable()
        && gpu_detile::enabled()
        && victory_vulkan::image::block_view_format(description.format).is_some()
    {
        description.block_view_compatible = true;
    }
    let create = crate::counters::time(crate::counters::Stage::ImageCreate);
    let image = Image::new(device, description);
    create.done();
    let image = match image {
        Ok(image) => image,
        Err(why) => {
            COUNTS[1].fetch_add(1, Relaxed);
            if refused::first_time(&why) {
                let (w, h, format) = (description.width, description.height, description.format);
                tracing::warn!(%why, w, h, ?format, refused = COUNTS[1].load(Relaxed), "vkCreateImage refused a title texture");
            }
            return None;
        }
    };
    // The aspect is the image's own (`Image::whole` derives it from the
    // format), so a depth target gets a depth view here exactly as on the
    // Windows path.
    let range = image.whole();
    let made_view = crate::counters::time(crate::counters::Stage::ImageView);
    let view = ImageView::with_range(device, &image, range, description.format);
    made_view.done();
    let view = match view {
        Ok(view) => view,
        Err(why) => {
            if COUNTS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(%why, "vkCreateImageView refused a title texture");
            }
            return None;
        }
    };
    let made = COUNTS[0].fetch_add(1, Relaxed) + 1;
    let (format, width, height) = (description.format, description.width, description.height);
    let mip0_bytes = victory_vulkan::upload::byte_size(format, width, height).unwrap_or(0);
    let tracked = phys_cache::TrackedImage::new(image, mip0_bytes);
    let vram_bytes = tracked.vram_bytes;
    if made <= 16 || made.is_power_of_two() || made % 1000 == 0 {
        tracing::info!(
            resources = made,
            key = format_args!("{key:#x}"),
            gpu_writable = desc.gpu_writable(),
            width = description.width,
            height = description.height,
            format = ?description.format,
            "a title texture is now a Vulkan image"
        );
    }
    // A second thread may have made the same key while this one was in the
    // driver: the first image stays (its staged copy may be on the queue),
    // and the loser is dropped here, before any list can name it.
    if let Some(target) = keep::keep_first(
        TARGETS.lock().get_or_insert_with(HashMap::new),
        key,
        Target {
            image: std::sync::Arc::clone(&tracked.image),
            _tracked: tracked,
            view,
            firsts: Vec::new(),
            from: 0,
            mip_shift: 0,
            last_used_frame: AtomicU64::new(crate::frame::current()),
            vram_bytes,
            bound_slots: Vec::new(),
        },
    ) {
        drop(target);
    } else {
        DESCRIPTIONS
            .lock()
            .get_or_insert_with(HashMap::new)
            .insert(key, *desc);
    }
    Some(())
}

/// Returns `(view_raw, shader_read_only)` for sampling `resource` in Set 1.
///
/// If `resource` is already a Vulkan render target, returns its view in
/// `GENERAL` layout (`shader_read_only = false`). Otherwise, if `resource` is
/// a CPU-backed texture (`resource::texture_memory`), creates its Vulkan image
/// and uploads its mip-0 texels via Vulkan 1.4 `hostImageCopy` (`upload::upload`),
/// returning its view in `SHADER_READ_ONLY_OPTIMAL` (`shader_read_only = true`).
pub(crate) fn sampled_view(device: &Device, resource: This) -> Option<(u64, bool)> {
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    if let Some(targets) = TARGETS.lock().as_ref()
        && let Some(target) = targets.get(&key)
    {
        target.last_used_frame.store(crate::frame::current(), Ordering::Relaxed);
        return Some((target.view.raw(), false));
    }
    let (ptr, desc) = crate::resource::texture_memory(resource)?;
    if ptr.is_null() {
        return None;
    }
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    image(device, resource, &desc)?;
    let (img, raw, img_desc) = {
        let targets = TARGETS.lock();
        let target = targets.as_ref()?.get(&key)?;
        (
            std::sync::Arc::clone(&target.image),
            target.view.raw(),
            target.image.description(),
        )
    };
    let needed =
        victory_vulkan::upload::byte_size(img_desc.format, img_desc.width, img_desc.height)?;
    // The driver reads `needed` bytes from `ptr` on the host, so a texture
    // whose memory is not readable that far faults inside the driver
    // (libnvidia-glcore), where our handler cannot name it. Such a texture is
    // one the title never touches from the CPU (a GPU-only target): it gets
    // a zeroed image, so its view still exists for the draws that sample it.
    let end = crate::resource::readable_end(ptr as u64);
    let readable = end.is_some_and(|end| (ptr as u64).saturating_add(needed) <= end);
    let gpu_detiled = readable && gpu_detile::try_detile_gpu(device, &img, ptr as u64, &desc, 0, 0);
    if !gpu_detiled {
        let zeros;
        let detiled = readable
            .then(|| {
                let _t = crate::counters::time(crate::counters::Stage::Detile);
                linear_mip0(ptr, &desc, needed)
            })
            .flatten();
        let bytes = if readable {
            // SAFETY: `ptr..ptr+needed` was just checked to lie in readable
            // mappings, and `needed` is the tightly-packed mip-0 byte size.
            unsafe { std::slice::from_raw_parts(ptr, needed as usize) }
        } else {
            tracing::info!(
                resource = format_args!("{key:#x}"),
                at = format_args!("{:#x}", ptr as u64),
                needed,
                readable = end.map(|e| e.saturating_sub(ptr as u64)),
                format = ?img_desc.format,
                width = img_desc.width,
                height = img_desc.height,
                "a texture's memory is not readable for its mip 0: uploading zeros"
            );
            zeros = vec![0u8; needed as usize];
            &zeros[..]
        };
        if readable && detiled.is_none() {
            crate::counters::memory::read(
                crate::counters::memory::Reader::Upload,
                ptr as u64,
                needed,
            );
        }
        let bytes = detiled.as_deref().unwrap_or(bytes);
        let uploading = crate::counters::time(crate::counters::Stage::Upload);
        let sent = victory_vulkan::upload::upload(device, &img, bytes);
        uploading.done();
        if let Err(why) = sent {
            tracing::warn!(resource = format_args!("{key:#x}"), %why, "hostImageCopy texture upload failed");
            return None;
        }
    }
    crate::counters::memory::texture_made(ptr as u64, span(&desc, needed));
    uploaded_with_phys(key, ptr as u64, span(&desc, needed), &desc, None, false);
    Some((raw, true))
}

/// Returns `(view_raw, true)` for a `View::Placed` 2D texture at `addr`,
/// creating its Vulkan image and uploading mip-0 texels on first use.
pub(crate) use placed::sampled_placed_view;

/// The handles a rendering pass names for `resource`, with its format and
/// size: `(image, view, format, width, height)`, all of them numbers so this
/// crate keeps its distance from `ash`.
pub(crate) fn handles(resource: This) -> Option<(u64, u64, i32, u32, u32)> {
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&(resource as usize))?;
    target.last_used_frame.store(crate::frame::current(), Ordering::Relaxed);
    let description = target.image.description();
    Some((
        target.image.raw(),
        target.view.raw(),
        target.image.format_bits(),
        description.width,
        description.height,
    ))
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

/// After a copy wrote texels `(x, y, width, height)` of mip 0 into a
/// texture's memory at `mip0`, copies that rectangle into its image, if the
/// image exists and was filled from memory ([`UPLOADED`]). An image made
/// later reads the memory whole, so it needs nothing. Keys are tried in
/// order (the resource, then its address for a placed view).
///
/// # Safety
///
/// `mip0` must be readable for the image's whole mip 0.
pub(crate) unsafe fn refresh(
    device: &Device,
    keys: &[usize],
    mip0: *const u8,
    rect: (u32, u32, u32, u32),
) -> Option<Result<(), String>> {
    let uploaded = UPLOADED.lock();
    let key = keys
        .iter()
        .copied()
        .find(|k| uploaded.as_ref().is_some_and(|set| set.contains(k)))?;
    drop(uploaded);
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    if target.mip_shift != 0 {
        return None;
    }
    // SAFETY: the caller vouches for `mip0`.
    Some(unsafe { victory_vulkan::upload::refresh_region(device, &target.image, mip0, rect) })
}

/// Whether the image kept for `resource` was made from title memory (a
/// sampled bind did): its content is a copy of what the memory held, not what
/// the GPU drew.
#[cfg(not(windows))]
pub(crate) fn made_from_memory(resource: This) -> bool {
    UPLOADED
        .lock()
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)))
}
