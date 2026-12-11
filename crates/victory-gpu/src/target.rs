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

pub(crate) mod detile;
pub(crate) mod gpu_detile;

/// One title resource's image on this device, and its whole-resource view.
pub(crate) struct Target {
    /// The image itself. Wrapped in `Arc` so upload/readback paths can clone a
    /// handle and drop `TARGETS` before touching the staging ring or driver.
    pub(crate) image: std::sync::Arc<Image>,
    /// Tracks unique `VkImage` ownership across physically aliased targets.
    pub(crate) _tracked: std::sync::Arc<phys_cache::TrackedImage>,
    /// A view of every mip and layer, in the image's own format: what a
    /// rendering pass's attachment names (`DEPTH | STENCIL` for combined targets).
    pub(crate) view: ImageView,
    /// Depth-only sampled view (`VK_IMAGE_ASPECT_DEPTH_BIT`) for combined depth-stencil targets.
    pub(crate) depth_view: Option<ImageView>,
    /// Stencil-only sampled view (`VK_IMAGE_ASPECT_STENCIL_BIT`, `g: R`) for combined depth-stencil targets.
    pub(crate) stencil_view: Option<ImageView>,
    /// Views that start at a later mip, by `(mip, plane)`: what a streamed
    /// texture's view names (`placed::sampled_placed_view`).
    pub(crate) firsts: Vec<(u32, Plane, ImageView)>,
    /// Format-cast views for typeless color targets, by `(rel_mip, storage, view_dxgi)`.
    pub(crate) format_views: Vec<(u32, bool, u32, ImageView)>,
    /// Array and cube views (`shaped::shaped_view`), by `ShapedKey`.
    pub(crate) shaped: Vec<(shaped::ShapedKey, ImageView)>,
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
    /// Set 2 (`STORAGE_IMAGE`) descriptor slots that point to views of this target.
    pub(crate) bound_storage_slots: Vec<u32>,
    /// Lazily created companion colour storage twin when a depth target is bound as a UAV.
    pub(crate) depth_uav_twin: Option<depth_twin::DepthUavTwin>,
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

mod describe;
pub(crate) use describe::{Candidate, candidates, describe, image_of_key};
#[cfg(test)]
pub(crate) use describe::TwinParts;
mod depth_twin;
pub(crate) mod feedback;
pub(crate) mod footprint;
pub(crate) use depth_twin::{
    cross_format_depth_copy, depth_uav_twin_copy, has_any_depth_uav_twin, has_depth_uav_twin,
    note_compute_bound, note_twin_barrier,
};
mod keep;
mod level;
mod made;
mod mapped;
mod phys_cache;
mod placed;
mod plane;
pub(crate) use plane::Plane;
mod probe;
pub(crate) use probe::probe_dump;
mod refused;
mod shaped;
pub(crate) mod residency;
pub(crate) mod shown;
mod storage;
pub(crate) mod texsrc;
pub(crate) use storage::{storage_placed_view, storage_view};
pub(crate) mod warm_list;
pub(crate) use level::{Level, refresh as refresh_level};
use made::{linear_mip0, span, track_writable_phys, uploaded_with_phys};
pub(crate) use made::{
    memory_changed, memory_changed_kind, missed, missed_count, note_bound_slot,
    note_bound_storage_slot, retire, retire_resource, stale, touch,
};
pub(crate) use phys_cache::invalidate_written_range as invalidate_written_phys;
pub(crate) use mapped::{note_mapped, refresh_mapped};
#[cfg(test)]
pub(crate) fn test_mark_uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    made::uploaded(key, start, len, desc);
}

pub(crate) use shown::{
    RgbaSummary, format_name, key_of_image, last_pass_area, set_last_color,
    source as shown_source, write_pass_png_summary, write_png, write_png_of, write_png_summary,
};

/// How many were made and how many could not be, for a run's report: a
/// texture Vulkan cannot express is refused by
/// [`ResourceDesc::vulkan_image`] and this is where that shows.
static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn resolve_phys_key(
    resource: This,
    desc: &ResourceDesc,
    mip0_bytes: u64,
) -> Option<(u64, u64, phys_cache::PhysKey)> {
    if !crate::resource::at_title_address(resource) {
        return None;
    }
    let (ptr, _) = crate::resource::texture_memory(resource)?;
    let addr = ptr as u64;
    if addr < 0x10000 {
        return None;
    }
    let span_bytes = span(desc, mip0_bytes);
    let backing = crate::phys::backing_of(addr, span_bytes)?;
    Some((
        addr,
        span_bytes,
        phys_cache::PhysKey {
            backing,
            desc: phys_cache::PhysDescKey::from_desc(desc),
        },
    ))
}

fn insert_reused_target(
    device: &Device,
    key: usize,
    desc: &ResourceDesc,
    tracked: &std::sync::Arc<phys_cache::TrackedImage>,
    frame: u64,
) -> Option<bool> {
    let img_desc = tracked.image.description();
    let view = ImageView::with_range(device, &tracked.image, tracked.image.whole(), img_desc.format).ok()?;
    let (depth_view, stencil_view) = plane::plane_views(device, &tracked.image);
    let candidate = Target {
        image: std::sync::Arc::clone(&tracked.image),
        _tracked: std::sync::Arc::clone(tracked),
        view,
        depth_view,
        stencil_view,
        firsts: Vec::new(),
        format_views: Vec::new(),
        shaped: Vec::new(),
        from: 0,
        mip_shift: 0,
        last_used_frame: AtomicU64::new(frame),
        vram_bytes: tracked.vram_bytes,
        bound_slots: Vec::new(),
        bound_storage_slots: Vec::new(),
        depth_uav_twin: None,
    };
    if let Some(loser) = keep::keep_first(
        TARGETS.lock().get_or_insert_with(HashMap::new),
        key,
        candidate,
    ) {
        drop(loser);
        return Some(false);
    }
    DESCRIPTIONS
        .lock()
        .get_or_insert_with(HashMap::new)
        .insert(key, *desc);
    Some(true)
}

/// The image standing in for `resource`, made on `device` (or reused from
/// `phys_cache` when an aliased `at_title_address` backing matches) if it is not
/// there yet.
pub(crate) fn image(device: &Device, resource: This, desc: &ResourceDesc) -> Option<()> {
    image_or_reuse(device, resource, desc, Some(false)).map(|_| ())
}

fn image_or_reuse(
    device: &Device,
    resource: This,
    desc: &ResourceDesc,
    want_read_only: Option<bool>,
) -> Option<(bool, bool, Option<(u64, u64, phys_cache::PhysKey)>)> {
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
            return Some((true, false, None));
        }
        crate::hazard::retiring(key, crate::hazard::Reason::DescChanged);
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
    let mip0_bytes = victory_vulkan::upload::byte_size_3d(
        description.format,
        description.width,
        description.height,
        description.depth,
    )
    .unwrap_or(0);
    let frame = crate::frame::current();
    let phys_info = resolve_phys_key(resource, desc, mip0_bytes);
    if let Some((ptr, span_bytes, ref pk)) = phys_info
        && let Some((tracked, _, _, sro)) = phys_cache::lookup(pk, 0, want_read_only, key)
        && let Some(won) = insert_reused_target(device, key, desc, &tracked, frame)
    {
        if won {
            phys_cache::note_hit(false, &tracked, pk);
            if desc.gpu_writable() {
                track_writable_phys(key, ptr, span_bytes, pk.clone());
            }
        }
        return Some((true, sro, phys_info));
    }
    if !desc.gpu_writable()
        && description.is_2d()
        && gpu_detile::enabled()
        && victory_vulkan::image::detile_view_format(description.format).is_some()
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
    let (depth_view, stencil_view) = plane::plane_views(device, &image);
    let made = COUNTS[0].fetch_add(1, Relaxed) + 1;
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
    if let Some(target) = keep::keep_first(
        TARGETS.lock().get_or_insert_with(HashMap::new),
        key,
        Target {
            image: std::sync::Arc::clone(&tracked.image),
            _tracked: std::sync::Arc::clone(&tracked),
            view,
            depth_view,
            stencil_view,
            firsts: Vec::new(),
            format_views: Vec::new(),
            shaped: Vec::new(),
            from: 0,
            mip_shift: 0,
            last_used_frame: AtomicU64::new(frame),
            vram_bytes,
            bound_slots: Vec::new(),
            bound_storage_slots: Vec::new(),
            depth_uav_twin: None,
        },
    ) {
        drop(target);
    } else {
        DESCRIPTIONS
            .lock()
            .get_or_insert_with(HashMap::new)
            .insert(key, *desc);
        if desc.gpu_writable()
            && want_read_only == Some(false)
            && let Some((ptr, span_bytes, ref pk)) = phys_info
        {
            phys_cache::record(pk.clone(), &tracked, 0, 0, key, false, span_bytes);
            track_writable_phys(key, ptr, span_bytes, pk.clone());
        }
    }
    Some((false, true, phys_info))
}

/// Returns `(view_raw, shader_read_only)` for sampling `resource` in Set 1.
///
/// If `resource` is already a Vulkan render target, returns its view in
/// `GENERAL` layout (`shader_read_only = false`). Otherwise, if `resource` is
/// a CPU-backed texture (`resource::texture_memory`), creates its Vulkan image
/// and uploads its mip-0 texels via Vulkan 1.4 `hostImageCopy` (`upload::upload`),
/// returning its view in `SHADER_READ_ONLY_OPTIMAL` (`shader_read_only = true`).
pub(crate) fn sampled_view(
    device: &Device,
    resource: This,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: victory_vulkan::view_shape::ViewShape,
) -> Option<(u64, bool)> {
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    if let Some((ptr, desc)) = crate::resource::texture_memory(resource) {
        crate::hazard::note_bind(crate::hazard::Side::Sampled, key, ptr as u64, &desc, "srv_committed");
    }
    if let Some(targets) = TARGETS.lock().as_mut()
        && let Some(target) = targets.get_mut(&key)
    {
        target.last_used_frame.store(crate::frame::current(), Ordering::Relaxed);
        let rel = first.saturating_sub(target.mip_shift);
        let raw = if !shape.is_plain() {
            shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape)?
        } else if plane == Plane::Default && (view_dxgi != 0 || rel > 0) {
            storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape)?
        } else {
            target.view_for_plane(plane)
        };
        let sro = !target.image.is_general()
            && UPLOADED.lock().as_ref().is_some_and(|u| u.contains(&key));
        return Some((raw, sro));
    }
    let (ptr, desc) = crate::resource::texture_memory(resource)?;
    if ptr.is_null() {
        return None;
    }
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let (reused, sro, phys_info) = image_or_reuse(device, resource, &desc, None)?;
    let (img, raw, img_desc, tracked) = {
        let mut targets = TARGETS.lock();
        let target = targets.as_mut()?.get_mut(&key)?;
        let rel = first.saturating_sub(target.mip_shift);
        let raw = if !shape.is_plain() {
            shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape)?
        } else if plane == Plane::Default && (view_dxgi != 0 || rel > 0) {
            storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape)?
        } else {
            target.view_for_plane(plane)
        };
        (
            std::sync::Arc::clone(&target.image),
            raw,
            target.image.description(),
            std::sync::Arc::clone(&target._tracked),
        )
    };
    let needed = victory_vulkan::upload::byte_size_3d(
        img_desc.format, img_desc.width, img_desc.height, img_desc.depth,
    )?;
    if reused {
        if !desc.gpu_writable() {
            let span_bytes = span(&desc, needed);
            uploaded_with_phys(
                key,
                ptr as u64,
                span_bytes,
                &desc,
                phys_info.map(|(_, _, pk)| pk),
                false,
            );
        }
        return Some((raw, sro));
    }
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
        let pulled;
        let bytes = if let Some(d) = detiled.as_deref() {
            d
        } else if readable {
            crate::counters::memory::read(crate::counters::memory::Reader::Upload, ptr as u64, needed);
            // SAFETY: `ptr..ptr+needed` lies in readable mappings (checked above).
            let raw = unsafe { std::slice::from_raw_parts(ptr, needed as usize) };
            pulled = detile::pull_if_wc(ptr as u64, raw);
            pulled.as_ref()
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
        let uploading = crate::counters::time(crate::counters::Stage::Upload);
        let sent = victory_vulkan::upload::upload_with_layout(device, &img, bytes, desc.gpu_writable());
        uploading.done();
        if let Err(why) = sent {
            tracing::warn!(resource = format_args!("{key:#x}"), %why, "hostImageCopy texture upload failed");
            return None;
        }
    } else if desc.gpu_writable() {
        let _ = victory_vulkan::upload::transition_to_general(device, &img);
    }
    let span_bytes = span(&desc, needed);
    crate::counters::memory::texture_made(ptr as u64, span_bytes);
    if !desc.gpu_writable() {
        uploaded_with_phys(
            key,
            ptr as u64,
            span_bytes,
            &desc,
            phys_info.as_ref().map(|(_, _, pk)| pk.clone()),
            false,
        );
        if let Some((_, cached_span, pk)) = phys_info {
            phys_cache::record(pk, &tracked, 0, 0, key, true, cached_span);
        }
    }
    Some((raw, !img.is_general()))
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
pub(crate) fn made_from_memory(resource: This) -> bool {
    UPLOADED
        .lock()
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)))
}
