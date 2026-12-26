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

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use rustc_hash::FxHashSet;

use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};

use crate::object::This;
use crate::resource::ResourceDesc;

pub(crate) mod attach;
pub(crate) mod counted;
pub(crate) mod detile;
pub(crate) mod gpu_detile;
mod meta_shards;
mod shards;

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
    /// Pass attachment views of one mip and slice, by `(mip, slice)` (`attach::attachment`).
    pub(crate) attach: Vec<(u32, u32, bool, ImageView)>,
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
    /// Colour storage twins of a depth target bound as a UAV: depth plane, stencil plane.
    pub(crate) depth_uav_twin: Option<depth_twin::DepthUavTwin>,
    pub(crate) stencil_uav_twin: Option<depth_twin::DepthUavTwin>,
}

impl Target {
    /// Updates `last_used_frame` only when it differs from `frame`, avoiding
    /// cache-line invalidation across concurrent reader threads.
    #[inline]
    pub(crate) fn touch_frame(&self, frame: u64) {
        touch_frame_atomic(&self.last_used_frame, frame);
    }
}

/// Shared helper for [`Target::touch_frame`]: skips the store when unchanged.
#[inline]
pub(super) fn touch_frame_atomic(slot: &AtomicU64, frame: u64) {
    if slot.load(Ordering::Relaxed) != frame {
        slot.store(frame, Ordering::Relaxed);
    }
}

/// The images made so far, by the title resource they stand for (256-shard map).
static TARGETS: shards::ShardedTargets = shards::ShardedTargets::new("targets");

/// The description each image was made for (64-shard RwLock map). A resource
/// handle can be reused for another texture: answering with the old image then
/// binds the wrong shape and leaves the new one leaking on every bind.
static DESCRIPTIONS: meta_shards::ShardedDescs = meta_shards::ShardedDescs::new("descs");

/// Descriptions Vulkan cannot express, by resource. These cannot become
/// valid on a later call, and retrying millions of them dominated world-load
/// CPU and memory growth.
static UNSUPPORTED: RwLock<Option<FxHashSet<ResourceDesc>>> = RwLock::new(None);

/// The images whose content came from title memory ([`sampled_view`],
/// [`sampled_placed_view`]), by the same key (64-shard RwLock set): only these
/// may be refreshed from it ([`refresh`]) or evicted as read-only textures. A
/// render target's content is the GPU's, and copying memory over it would undo
/// what was drawn.
static UPLOADED: meta_shards::ShardedKeys = meta_shards::ShardedKeys::new("uploaded");

pub(crate) mod copied;
mod describe;
pub(crate) use describe::{Candidate, ImageInfo, candidates, describe, image_of_key, info_of_key, twin_info_of_key};
#[cfg(test)]
pub(crate) use describe::TwinParts;
mod depth_twin;
pub(crate) mod twin_stencil;
pub(crate) mod twin_window;
pub(crate) mod feedback;
pub(crate) mod footprint;
pub(crate) use depth_twin::{
    BOTH_PLANES, barrier_planes, cross_format_depth_copy, depth_uav_twin_copy, has_any_depth_uav_twin, has_depth_uav_twin,
    note_compute_bound, note_twin_barrier,
};
mod keep;
mod level;
mod inplace;
pub(crate) use inplace::{
    enabled as remake_in_place_enabled, is_pending as is_remake_pending, is_running as is_remake_running,
    mark_pending as mark_remake_pending, mark_rewritten as mark_remake_rewritten, remake as remake_in_place,
    take_pending as take_remake_pending,
};
mod content_hash;
mod dirty;
/// Benches: marks `keys` dirty / forgets them, and picks the filter mode (`dirty::TEST_MODE`).
#[cfg(test)]
pub(crate) mod dirty_bench {
    use std::sync::atomic::Ordering::Relaxed;
    pub(crate) fn mark(keys: &[usize]) {
        super::dirty::mark_at(keys.iter().copied(), 1, super::dirty::now_ms());
    }
    pub(crate) fn forget(keys: &[usize]) {
        keys.iter().for_each(|&k| super::dirty::forget(k));
    }
    pub(crate) fn mode(m: u8) {
        super::dirty::TEST_MODE.store(m, Relaxed);
    }
}
mod made;
mod mapped;
mod phys_cache;
mod placed;
mod readonly_cap;
pub(crate) mod reopen_dead;
pub(crate) mod prep;
mod sampled;
mod texture_source;
pub(crate) use sampled::sampled_view;
mod plane;
pub(crate) use plane::Plane;
mod probe;
pub(crate) use probe::probe_dump;
mod refused;
mod shaped;
pub(crate) mod shared_bytes;
pub(crate) mod residency;
pub(crate) mod shown;
pub(crate) mod shown_async;
mod stand_in;
mod storage;
pub(crate) mod texsrc;
pub(crate) mod tex_modes;
#[cfg(test)]
mod read_probe_tests;
#[cfg(test)]
mod xor_tests;
pub(crate) use storage::{storage_placed_view, storage_read_view, storage_view};
pub(crate) mod warm_list;
pub(crate) use level::{Level, refresh as refresh_level};
use made::{linear_mip0, span, track_writable_phys};
pub(crate) use made::{
    memory_changed, memory_changed_kind, missed, missed_count, note_bound_slot,
    dirty_snapshot, is_dirty, note_bound_storage_slot, prefetch_dirty, retire, retire_resource, stale, touch,
};
pub(crate) use phys_cache::invalidate_written_range as invalidate_written_phys;
pub(crate) use mapped::{forget_shadow as gpu_owns_mapped, gpu_writes as gpu_writes_image, is_mapped, note_map, refresh_mapped};
#[cfg(test)]
pub(crate) use mapped::note_mapped;
#[cfg(test)]
pub(crate) fn test_mark_uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    made::uploaded(key, start, len, desc);
}

pub(crate) use shown::{
    RgbaSummary, format_name, key_of_image, last_pass_area, set_last_color, set_last_color_sub,
    source as shown_source,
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
    from: u32,
    mip_shift: u32,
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
        attach: Vec::new(),
        from,
        mip_shift,
        last_used_frame: AtomicU64::new(frame),
        vram_bytes: tracked.vram_bytes,
        bound_slots: Vec::new(),
        bound_storage_slots: Vec::new(),
        depth_uav_twin: None,
        stencil_uav_twin: None,
    };
    if let Some(loser) = TARGETS.insert_first(key, candidate) {
        drop(loser);
        return Some(false);
    }
    DESCRIPTIONS.insert(key, *desc);
    Some(true)
}

/// Newly inserted target handles returned to `placed::sampled_placed_view` so it
/// can skip redundant `TARGETS.with_ref` lookups immediately after creation.
pub(super) struct CreatedTarget {
    pub(super) tracked: std::sync::Arc<phys_cache::TrackedImage>,
    pub(super) img_desc: victory_vulkan::image::Description,
    pub(super) view_raw: u64,
}

/// The image standing in for `resource`, made on `device` (or reused from
/// `phys_cache` when an aliased `at_title_address` backing matches) if it is not
/// there yet.
pub(crate) fn image(device: &Device, resource: This, desc: &ResourceDesc) -> Option<()> {
    image_or_reuse(device, resource, desc, Some(false)).map(|_| ())
}

/// Creates (or reuses from `phys_cache`) an image for a `View::Placed` texture
/// keyed directly by its GPU virtual address `addr`. Unlike [`image`], this
/// never treats `addr` as a `Box<Resource>` pointer.
#[allow(clippy::too_many_arguments)]
pub(super) fn image_placed(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
    phys_info: Option<(u64, u64, phys_cache::PhysKey)>,
    precomputed: Option<(victory_vulkan::image::Description, u64)>,
    want_read_only: Option<bool>,
    from: u32,
    mip_shift: u32,
    check_existing_desc: bool,
) -> Option<Option<CreatedTarget>> {
    create_or_reuse_image(
        device,
        addr as usize,
        desc,
        want_read_only,
        phys_info,
        precomputed,
        from,
        mip_shift,
        check_existing_desc,
    )
    .map(|(_, _, _, created)| created)
}

fn image_or_reuse(
    device: &Device,
    resource: This,
    desc: &ResourceDesc,
    want_read_only: Option<bool>,
) -> Option<(bool, bool, Option<(u64, u64, phys_cache::PhysKey)>)> {
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    let (phys_info, precomputed) = if !TARGETS.contains(key) && crate::resource::at_title_address(resource) {
        let pre = desc.vulkan_image().ok().map(|mut d| {
            stand_in::apply(device, desc, &mut d);
            let mip0 = victory_vulkan::upload::byte_size_3d(d.format, d.width, d.height, d.depth)
                .unwrap_or(0);
            (d, mip0)
        });
        let info = pre
            .as_ref()
            .and_then(|(_, mip0)| resolve_phys_key(resource, desc, *mip0));
        (info, pre)
    } else {
        (None, None)
    };
    create_or_reuse_image(device, key, desc, want_read_only, phys_info, precomputed, 0, 0, true)
        .map(|(reused, sro, info, _)| (reused, sro, info))
}

#[allow(clippy::too_many_arguments)]
fn create_or_reuse_image(
    device: &Device,
    key: usize,
    desc: &ResourceDesc,
    want_read_only: Option<bool>,
    phys_info: Option<(u64, u64, phys_cache::PhysKey)>,
    precomputed: Option<(victory_vulkan::image::Description, u64)>,
    from: u32,
    mip_shift: u32,
    check_existing_desc: bool,
) -> Option<(bool, bool, Option<(u64, u64, phys_cache::PhysKey)>, Option<CreatedTarget>)> {
    use std::sync::atomic::Ordering::Relaxed;
    if key == 0 {
        return None;
    }
    if check_existing_desc && TARGETS.contains(key) {
        let same = DESCRIPTIONS.get(key).as_ref() == Some(desc);
        if same {
            touch(key);
            return Some((true, false, None, None));
        }
        crate::hazard::retiring(key, crate::hazard::Reason::DescChanged);
        made::retire(key);
    }
    if UNSUPPORTED
        .read()
        .as_ref()
        .is_some_and(|refused| refused.contains(desc))
    {
        return None;
    }
    let (mut description, mip0_bytes) = match precomputed {
        Some(pair) => pair,
        None => match desc.vulkan_image() {
            Ok(mut description) => {
                stand_in::apply(device, desc, &mut description);
                let mip0 = victory_vulkan::upload::byte_size_3d(
                    description.format,
                    description.width,
                    description.height,
                    description.depth,
                )
                .unwrap_or(0);
                (description, mip0)
            }
            Err(why) => {
                UNSUPPORTED
                    .write()
                    .get_or_insert_with(FxHashSet::default)
                    .insert(*desc);
                let refused = COUNTS[1].fetch_add(1, Relaxed) + 1;
                if refused::first_time(&format!("{desc:?}")) {
                    tracing::warn!(%why, shape = ?desc, refused, "a title texture has no Vulkan image");
                }
                return None;
            }
        },
    };
    let frame = crate::frame::current();
    if let Some((ptr, span_bytes, ref pk)) = phys_info
        && let Some((tracked, cached_from, cached_shift, sro)) =
            phys_cache::lookup_for(pk, from, want_read_only, key, false)
    {
        gpu_detile::wait_if_pending_image(tracked.image.raw());
        if let Some(won) =
            insert_reused_target(device, key, desc, &tracked, frame, cached_from, cached_shift)
        {
            if won {
                phys_cache::note_hit(false, &tracked, pk);
                if desc.gpu_writable() {
                    track_writable_phys(key, ptr, span_bytes, pk.clone());
                }
            }
            return Some((true, sro, phys_info, None));
        }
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
    let img_desc = image.description();
    let (depth_view, stencil_view) = plane::plane_views(device, &image);
    let view_raw = depth_view.as_ref().unwrap_or(&view).raw();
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
    let created = if let Some(target) = TARGETS.insert_first(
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
            attach: Vec::new(),
            from,
            mip_shift,
            last_used_frame: AtomicU64::new(frame),
            vram_bytes,
            bound_slots: Vec::new(),
            bound_storage_slots: Vec::new(),
            depth_uav_twin: None,
            stencil_uav_twin: None,
        },
    ) {
        drop(target);
        None
    } else {
        DESCRIPTIONS.insert(key, *desc);
        if desc.gpu_writable()
            && want_read_only == Some(false)
            && let Some((ptr, span_bytes, ref pk)) = phys_info
        {
            phys_cache::record(pk.clone(), &tracked, 0, 0, key, false, span_bytes);
            track_writable_phys(key, ptr, span_bytes, pk.clone());
        }
        Some(CreatedTarget {
            tracked,
            img_desc,
            view_raw,
        })
    };
    Some((false, true, phys_info, created))
}

/// Returns `(view_raw, true)` for a `View::Placed` 2D texture at `addr`,
/// creating its Vulkan image and uploading mip-0 texels on first use.
pub(crate) use placed::{sampled_placed_view, view_for_existing as view_for_placed_existing};

/// The handles a rendering pass names for `resource`, with its format and
/// size: `(image, view, format, width, height)`, all of them numbers so this
/// crate keeps its distance from `ash`.
pub(crate) fn handles(resource: This) -> Option<(u64, u64, i32, u32, u32)> {
    let frame = crate::frame::current();
    TARGETS.with_ref(resource as usize, |target| {
        target.touch_frame(frame);
        let description = target.image.description();
        (
            target.image.raw(),
            target.view.raw(),
            target.image.format_bits(),
            description.width,
            description.height,
        )
    })
}

/// Whether `resource` has an image: the view a rendering pass will name is
/// made from it, and this is the question that needs no `vk` type in the
/// answer (`victory-gpu` has no `ash` dependency, deliberately).
pub(crate) fn has(resource: This) -> bool {
    TARGETS.contains(resource as usize)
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
    let key = keys.iter().copied().find(|&k| UPLOADED.contains(k))?;
    let image = TARGETS.with_ref(key, |target| {
        (target.mip_shift == 0).then(|| std::sync::Arc::clone(&target.image))
    })??;
    // SAFETY: the caller vouches for `mip0`.
    Some(unsafe { victory_vulkan::upload::refresh_region(device, &image, mip0, rect) })
}

/// Whether the image kept for `resource` was made from title memory (a
/// sampled bind did): its content is a copy of what the memory held, not what
/// the GPU drew.
pub(crate) fn made_from_memory(resource: This) -> bool {
    UPLOADED.contains(resource as usize)
}
