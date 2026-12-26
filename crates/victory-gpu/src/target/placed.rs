//! The placed-texture path of `target`: a `View::Placed` texture's image,
//! made and uploaded on first use (split out of `target.rs` for the line cap).
//!
//! **Every level, from the view's first.** The image has the description's
//! whole mip chain and array and the sampler picks a level by distance, so a
//! level left unwritten shows whatever its image block held before (another
//! texture's blocks decoded as this format). Two ways that happened:
//!
//! * only mip 0 was uploaded: every decal seen at a distance was rainbow BC7
//!   noise (the `renai-async-final` status frame);
//! * a *streamed* texture's view starts at mip `first` (the title has memory
//!   for the small levels only and another texture right behind them), but its
//!   image was made from mip 0's bytes -- another texture's -- and sampled
//!   there up close.
//!
//! So the image is filled from level [`crate::resource::read_from`]`(first)`
//! on. The view still starts at the requested mip inside a packed tail. For read-only textures
//! with `base > 0`, the `VkImage` itself starts at mip `base` so unmapped
//! higher mips take zero VRAM.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;
use victory_vulkan::view_shape::ViewShape;

use super::made::{detach_if_rewritten, filled_with_phys, filling, reused_with_phys};
use super::phys_cache::{self, PhysDescKey, PhysKey};
use super::plane::{Plane, plane_views};
use super::{DESCRIPTIONS, TARGETS, Target};
use crate::resource::ResourceDesc;

use super::detile::{TextureLayout, fast_mip_range, mip_range, mip_shift_for};
#[cfg(test)]
pub(super) use super::detile::fast_mip_range_with;

/// Inserts a `Target` backed by an already-uploaded physical `TrackedImage`.
fn insert_aliased_target(
    device: &Device,
    key: usize,
    desc: &ResourceDesc,
    tracked: std::sync::Arc<phys_cache::TrackedImage>,
    from: u32,
    mip_shift: u32,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
    frame: u64,
) -> Option<u64> {
    // If a sibling worker already inserted this exact `TrackedImage` at `key`,
    // reuse its views instead of creating and immediately destroying duplicates.
    let already_same = TARGETS.with_ref(key, |target| {
        if !std::sync::Arc::ptr_eq(&target._tracked, &tracked) {
            return None;
        }
        target.touch_frame(frame);
        Some(cached_view_from(target, first, plane, view_dxgi, shape))
    });
    if let Some(Some(probed)) = already_same {
        if let Some(hit) = probed {
            return hit;
        }
        let reused = TARGETS.with_mut(key, |target| {
            if !std::sync::Arc::ptr_eq(&target._tracked, &tracked) {
                return None;
            }
            target.touch_frame(frame);
            Some(view_from(device, target, first, plane, view_dxgi, shape))
        });
        if let Some(Some(hit)) = reused {
            return hit;
        }
    }
    let img_desc = tracked.image.description();
    let view = ImageView::with_range(device, &tracked.image, tracked.image.whole(), img_desc.format).ok()?;
    let created_view_raw = view.raw();
    let (depth_view, stencil_view) = plane_views(device, &tracked.image);
    let vram_bytes = tracked.vram_bytes;
    let candidate = Target {
        image: std::sync::Arc::clone(&tracked.image),
        _tracked: tracked,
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
    };
    let loser = TARGETS.insert_first(key, candidate);
    if let Some(loser) = loser {
        drop(loser);
    } else {
        DESCRIPTIONS.insert(key, *desc);
        if first.saturating_sub(mip_shift) == 0
            && plane == Plane::Default
            && view_dxgi == 0
            && !shape.own_view()
        {
            return Some(created_view_raw);
        }
    }
    let probed = TARGETS.with_ref(key, |target| {
        target.touch_frame(frame);
        cached_view_from(target, first, plane, view_dxgi, shape)
    })?;
    if let Some(hit) = probed {
        return hit;
    }
    TARGETS.with_mut(key, |target| {
        target.touch_frame(frame);
        view_from(device, target, first, plane, view_dxgi, shape)
    })?
}

/// Shared read-first control flow for placed-view lookups where `target.from > base`
/// must return `Err(())` so the caller can retire and recreate from an earlier mip.
#[inline]
pub(super) fn resolve_placed_hit_with<R>(
    read_probe: impl FnOnce() -> Option<Result<Option<R>, ()>>,
    write_fallback: impl FnOnce() -> Option<Result<R, ()>>,
) -> Option<Result<R, ()>> {
    match read_probe()? {
        Ok(Some(res)) => Some(Ok(res)),
        Err(()) => Some(Err(())),
        Ok(None) => write_fallback(),
    }
}

/// Looks up `(view_raw, sro)` for an existing target at `key` using a shared
/// read lock first, falling back to a write lock only when a sub-view or
/// format-cast view must be created.
fn read_first_alias_view(
    device: &Device,
    key: usize,
    frame: u64,
    check_base: Option<u32>,
    view_first: u32,
    plane: Plane,
    view_dxgi: u32,
    resource_dxgi: u32,
    shape: ViewShape,
) -> Option<Result<Option<(u64, bool)>, ()>> {
    let quiet_dxgi = alias_view_dxgi_quiet(view_dxgi, resource_dxgi, plane);
    resolve_placed_hit_with(
        || {
            TARGETS.with_ref(key, |target| {
                if check_base.is_some_and(|base| target.from > base) {
                    return Err(());
                }
                target.touch_frame(frame);
                let sro = !target.image.is_general();
                Ok(cached_view_from(target, view_first, plane, quiet_dxgi, shape)
                    .map(|opt| opt.map(|raw| (raw, sro))))
            })
        },
        || {
            let dxgi = alias_view_dxgi(view_dxgi, resource_dxgi, plane);
            TARGETS.with_mut(key, |target| {
                if check_base.is_some_and(|base| target.from > base) {
                    return Err(());
                }
                target.touch_frame(frame);
                let sro = !target.image.is_general();
                Ok(view_from(device, target, view_first, plane, dxgi, shape).map(|raw| (raw, sro)))
            })
        },
    )
}

/// Resolves and caches a secondary `(first, plane, view_dxgi, shape)` view
/// on an already-live placed `Target` at `owner` without rebuilding the image
/// or bouncing through `tex_lazy` workers.
pub(crate) fn view_for_existing(
    device: &Device,
    owner: usize,
    written_alias: bool,
    desc: &ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<(u64, bool)> {
    super::gpu_detile::wait_if_pending_owner(owner);
    let frame = crate::frame::current();
    let (base, view_first) = if written_alias {
        (first, first)
    } else if let Some(fast) = fast_mip_range(first) {
        fast
    } else {
        let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
        mip_range(desc, first, texture.as_ref().map(|t| &t.planes[0].layout))
    };
    let check_base = (!written_alias).then_some(base);
    read_first_alias_view(
        device,
        owner,
        frame,
        check_base,
        view_first,
        plane,
        view_dxgi,
        desc.shape_summary().1,
        shape,
    )?
    .ok()
    .flatten()
}

// Where a placed texture's time goes outside the stage timers (`dur.placed_*` in `counters-*.json`):
// everything before its image exists, the image (`image`: phys-cache key, `vkCreateImage`, views,
// target insert) and everything after the pixels are queued (view, phys cache, warm list).
static PLACED_PRELUDE: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_prelude");
static PLACED_IMAGE: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_image");
static PLACED_POST: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_post");

/// Returns `(view_raw, shader_read_only)` for a `View::Placed` 2D texture at
/// `addr` whose view starts at mip `first`, creating its Vulkan image and
/// uploading its levels through the staging ring on first use. `uploaded` is set
/// when this call reads the title's memory into the image (not when it reuses one).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sampled_placed_view(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
    uploaded: &mut bool,
) -> Option<(u64, bool)> {
    if addr < 0x10000 {
        return None;
    }
    let prelude = PLACED_PRELUDE.time();
    let frame = crate::frame::current();
    let resource_dxgi = desc.shape_summary().1;
    // The texels here are a GPU-written image's (a committed UAV over this
    // memory): show that image, never a copy made from memory nobody wrote.
    if let Some(owner) = crate::hazard::written_alias(addr, desc) {
        super::gpu_detile::wait_if_pending_owner(owner);
        if let Some(Ok(Some(hit))) = read_first_alias_view(
            device,
            owner,
            frame,
            None,
            first,
            plane,
            view_dxgi,
            resource_dxgi,
            shape,
        ) {
            return Some(hit);
        }
    }
    let key = addr as usize;
    super::gpu_detile::wait_if_pending_owner(key);
    let layout = TextureLayout::new(desc);
    let (base, view_first) = if let Some(fast) = fast_mip_range(first) {
        fast
    } else {
        mip_range(desc, first, layout.get().map(|t| &t.planes[0].layout))
    };
    // A target already under this address may have been made from another resource's
    // description (a placed `R32_UINT` UAV that packs `R9G9B9E5`/`R11G11B10`, made by
    // `storage_placed_view`, which `hazard::written_alias` need not recognise): a null-desc
    // SRV must view it as *this* resource's format, as the written-alias branch does, or the
    // float sample reads the packed bits in red and 0 in green and blue.
    if let Some(hit) = read_first_alias_view(
        device,
        key,
        frame,
        Some(base),
        view_first,
        plane,
        view_dxgi,
        resource_dxgi,
        shape,
    ) {
        match hit {
            Ok(Some(res)) => {
                crate::hazard::note_bind_with_span(
                    crate::hazard::Side::Sampled,
                    key,
                    addr,
                    desc,
                    None,
                    "srv_placed",
                );
                return Some(res);
            }
            Ok(None) => return None,
            Err(()) => {
                // Made from a later level than this view reads: make it again.
                crate::hazard::retiring(key, crate::hazard::Reason::MipBase);
                super::made::retire(key);
            }
        }
    }
    let texture = layout.get();
    let mip_shift = mip_shift_for(desc, texture.is_some(), base);
    let vk_desc = desc.vulkan_image().ok()?;
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let needed = victory_vulkan::upload::byte_size_3d(
        vk_desc.format,
        vk_desc.width,
        vk_desc.height,
        vk_desc.depth,
    )?;
    let reads = match texture {
        Some(t) if base > 0 => t.planes[0].layout.bytes_from(base),
        _ => needed,
    };
    let span = match texture {
        Some(_) if base > 0 => reads,
        Some(t) => t.size.max(needed),
        None => needed,
    };
    let mut source = super::texture_source::Source::new(addr, span);
    if !source.can_try_gpu(reads) {
        return None;
    }
    let phys_key = (!desc.gpu_writable())
        .then(|| crate::phys::backing_of(addr, span))
        .flatten()
        .map(|backing| PhysKey {
            backing,
            desc: PhysDescKey::from_desc(desc),
        });
    if let Some(ref pk) = phys_key
        && let Some((tracked, cached_from, cached_shift, _)) =
            phys_cache::lookup_for(pk, base, Some(true), key, true)
    {
        if let Some(owner) = crate::hazard::written_alias(addr, desc) {
            super::gpu_detile::wait_if_pending_owner(owner);
            if let Some(Ok(Some(hit))) = read_first_alias_view(
                device,
                owner,
                frame,
                None,
                first,
                plane,
                view_dxgi,
                resource_dxgi,
                shape,
            ) {
                return Some(hit);
            }
        }
        super::gpu_detile::wait_if_pending_image(tracked.image.raw());
        if let Some(raw) = insert_aliased_target(
            device,
            key,
            desc,
            std::sync::Arc::clone(&tracked),
            cached_from,
            cached_shift,
            view_first,
            plane,
            view_dxgi,
            shape,
            frame,
        ) {
            crate::hazard::note_bind_with_span(
                crate::hazard::Side::Sampled,
                key,
                addr,
                desc,
                Some(span),
                "srv_placed",
            );
            phys_cache::note_hit(true, &tracked, pk);
            reused_with_phys(key, addr, span, desc, Some(pk.clone()), true, || phys_cache::names(pk, &tracked));
            return Some((raw, true));
        }
    }
    drop(prelude);
    super::residency::maintain(frame);
    let alloc_desc = desc.mip_shifted(mip_shift);
    let precomputed = (mip_shift == 0).then_some((vk_desc, needed));
    let made_image = PLACED_IMAGE.time();
    let created = super::image_placed(device, addr, &alloc_desc, None, precomputed, Some(true), base, mip_shift, true)?;
    drop(made_image);
    let (tracked, img_desc, created_view_raw) = match created {
        Some(c) => (c.tracked, c.img_desc, Some(c.view_raw)),
        None => {
            let (t, d) = TARGETS.with_ref(key, |t| {
                (std::sync::Arc::clone(&t._tracked), t.image.description())
            })?;
            (t, d, None)
        }
    };
    // Before anything reads the memory; dropped on the ways out until `done`.
    let fill = filling(key, addr, span, desc, phys_key.as_ref(), true);
    let batching = super::gpu_detile::in_batch();
    let image_raw = tracked.image.raw();
    if batching {
        super::gpu_detile::mark_pending_owner(key, image_raw);
    }
    *uploaded = true;
    let gpu_detiled = super::gpu_detile::try_detile_layout(
        device, &tracked.image, addr, &layout, base, mip_shift, false,
    );
    if !gpu_detiled {
        if batching {
            super::gpu_detile::unmark_pending_owner(key, image_raw);
        }
        if !source.prepare_host() || !source.covers(reads) {
            *uploaded = false;
            super::made::retire(key);
            return None;
        }
        let detiling = crate::counters::time(crate::counters::Stage::Detile);
        let cpu = super::detile::detile_placed_with_layout(addr, &layout, img_desc, needed, base, mip_shift);
        detiling.done();
        let mut levels: smallvec::SmallVec<[((u32, u32), &[u8]); 16]> = smallvec::SmallVec::with_capacity(1 + cpu.rest.len());
        if let Some(detiled) = &cpu.mip0 {
            if detiled.is_none() {
                crate::counters::memory::read(crate::counters::memory::Reader::Upload, addr, needed);
            }
            let mip0_slice = if let Some(det) = detiled.as_deref() {
                det
            } else if let Some(pulled) = cpu.raw_mip0.as_deref() {
                pulled
            } else {
                // SAFETY: `addr..addr+needed` was just checked to lie in readable mappings.
                unsafe { std::slice::from_raw_parts(addr as *const u8, needed as usize) }
            };
            levels.push(((0, 0), mip0_slice));
        } else if cpu.rest.is_empty() {
            *uploaded = false;
            super::made::retire(key);
            return None;
        }
        levels.extend(cpu.rest.iter().map(|(sub, rows)| (*sub, rows.as_slice())));
        let uploading = crate::counters::time(crate::counters::Stage::Upload);
        let sent = victory_vulkan::upload::upload_levels_with_layout(
            device,
            &tracked.image,
            &levels,
            desc.gpu_writable(),
        );
        uploading.done();
        if let Err(why) = sent {
            tracing::warn!(addr = format_args!("{addr:#x}"), %why, "placed texture upload failed");
            *uploaded = false;
            super::made::retire(key);
            return None;
        }
    } else if desc.gpu_writable() {
        if batching {
            let _ = super::gpu_detile::flush_batch_and_clear(device);
        }
        let _ = victory_vulkan::upload::transition_to_general(device, &tracked.image);
    }
    fill.done();
    let _post = PLACED_POST.time();
    if let Some(owner) = crate::hazard::written_alias(addr, desc)
        && owner != key
    {
        if batching {
            super::gpu_detile::unmark_pending_owner(key, image_raw);
        }
        *uploaded = false;
        super::made::retire(key);
        super::gpu_detile::wait_if_pending_owner(owner);
        if let Some(Ok(Some(hit))) = read_first_alias_view(
            device,
            owner,
            frame,
            None,
            first,
            plane,
            view_dxgi,
            resource_dxgi,
            shape,
        ) {
            return Some(hit);
        }
        return None;
    }
    let (raw, sro) = if let Some(raw) = created_view_raw
        && view_first.saturating_sub(mip_shift) == 0
        && plane == Plane::Default
        && view_dxgi == 0
        && !shape.own_view()
    {
        if !TARGETS.contains(key) {
            return None;
        }
        (raw, !tracked.image.is_general())
    } else {
        let probed = TARGETS.with_ref(key, |target| {
            if target.from > base || target.mip_shift != mip_shift {
                return None;
            }
            let sro = !target.image.is_general();
            cached_view_from(target, view_first, plane, view_dxgi, shape)
                .map(|opt| opt.map(|raw| (raw, sro)))
        })?;
        match probed {
            Some(res) => res?,
            None => TARGETS
                .with_mut(key, |target| {
                    target.from = base;
                    target.mip_shift = mip_shift;
                    let sro = !target.image.is_general();
                    view_from(device, target, view_first, plane, view_dxgi, shape).map(|raw| (raw, sro))
                })
                .flatten()?,
        }
    };
    crate::hazard::note_bind_with_span(
        crate::hazard::Side::Sampled,
        key,
        addr,
        desc,
        Some(span),
        "srv_placed",
    );
    if let Some(ref pk) = phys_key {
        phys_cache::record(pk.clone(), &tracked, base, mip_shift, key, true, span);
        detach_if_rewritten(key, pk, &tracked);
    }
    crate::counters::memory::texture_made(addr, span);
    super::tex_modes::made(desc);
    super::warm_list::record(super::warm_list::WarmEntry {
        addr,
        width: img_desc.width,
        height: img_desc.height,
        format: victory_vulkan::format::to_console(img_desc.format).unwrap_or(0),
        mips: img_desc.mips as u16,
        layers: img_desc.layers as u16,
    });
    filled_with_phys(key, addr, span, desc, phys_key, true);
    Some((raw, sro))
}

#[cold]
fn init_alias_inherit(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_ALIAS_INHERIT").map_or(true, |v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// The view format to ask of a GPU-written alias image for a placed SRV whose view format is
/// `view_dxgi` (`0` = the SRV's own resource format, `resource_dxgi`). "Inherit" means the placed
/// resource's format, not the alias owner's: a null-desc SRV of a placed `R9G9B9E5_SHAREDEXP` texture
/// over memory an `R32_UINT` UAV writes must be a cast view (`MUTABLE_FORMAT`, 0e46f07d), or the float
/// sample of the `R32_UINT` view gives the packed bits in red and 0 in green and blue (red-only lit
/// target, b13 at-120). `VICTORY_ALIAS_INHERIT=0` = old (the owner's own format).
#[inline]
fn alias_inherit_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_alias_inherit(&ON),
    }
}

/// Lock-free / counter-free version of [`alias_view_dxgi`] for shared read hits.
#[inline]
fn alias_view_dxgi_quiet(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane)
}

fn alias_view_dxgi(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    let dxgi = alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane);
    if dxgi != view_dxgi {
        // First 16, then powers of two: which formats a null-desc alias SRV inherited.
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(n, resource_dxgi, "alias SRV with no view format inherits the placed resource's format (cast view of the GPU-written image)");
        }
    }
    dxgi
}

fn alias_view_dxgi_with(on: bool, view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    if on && view_dxgi == 0 && plane == Plane::Default { resource_dxgi } else { view_dxgi }
}

/// Read-only probe for [`view_from`]:
/// - `Some(Some(raw))` = cached/default view hit under a shared read lock.
/// - `Some(None)` = guaranteed `None` (e.g. `rel >= d.mips`) without creating a view.
/// - `None` = cache miss; caller must fall back to `TARGETS.with_mut(...)` + [`view_from`].
pub(super) fn cached_view_from(
    target: &Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<Option<u64>> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::shaped::cached_shaped_view(target, rel, plane, view_dxgi, false, shape)
            .map(Some);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::storage::cached_cast_or_default_view(target, rel, view_dxgi, false, shape);
    }
    cached_view_from_rel(target, rel, plane)
}

/// Read-only probe for [`view_from_rel`].
pub(super) fn cached_view_from_rel(target: &Target, rel: u32, plane: Plane) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(target.view_for_plane(plane)));
    }
    cached_view_from_rel_iter(
        target.image.description().mips,
        0,
        target.firsts.iter().map(|(b, p, v)| (*b, *p, v.raw())),
        rel,
        plane,
    )
}

/// Shared non-zero-mip read-only lookup for [`cached_view_from_rel`] and unit tests.
pub(super) fn cached_view_from_rel_iter(
    mips: u32,
    default_raw: u64,
    mut firsts: impl Iterator<Item = (u32, Plane, u64)>,
    rel: u32,
    plane: Plane,
) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(default_raw));
    }
    if let Some((_, _, raw)) = firsts.find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(Some(raw));
    }
    if rel >= mips {
        return Some(None);
    }
    None
}

/// The view of `target` that starts at mip `base` for `(plane, view_dxgi)`.
pub(super) fn view_from(
    device: &Device,
    target: &mut Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape);
    }
    view_from_rel(device, target, rel, plane)
}

/// The view of `target` starting at already-shifted mip `rel` for `plane`.
pub(super) fn view_from_rel(
    device: &Device,
    target: &mut Target,
    rel: u32,
    plane: Plane,
) -> Option<u64> {
    if rel == 0 {
        return Some(target.view_for_plane(plane));
    }
    if let Some((_, _, view)) = target.firsts.iter().find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(view.raw());
    }
    let d = target.image.description();
    if rel >= d.mips {
        return None;
    }
    let view = if victory_vulkan::format::has_depth_and_stencil(d.format) {
        match plane {
            Plane::Stencil => ImageView::stencil_from_mip(device, &target.image, rel).ok()?,
            Plane::Depth | Plane::Default => {
                ImageView::depth_from_mip(device, &target.image, rel).ok()?
            }
        }
    } else {
        let range = target.image.whole().base_mip_level(rel).level_count(d.mips - rel);
        ImageView::with_range(device, &target.image, range, d.format).ok()?
    };
    let raw = view.raw();
    target.firsts.push((rel, plane, view));
    Some(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A null-desc SRV (view format 0) of a placed R9G9B9E5 texture over an R32_UINT UAV's memory asks
    /// the alias owner for DXGI 67, so `cast_or_default_view` casts; it used to fall to the owner's
    /// R32_UINT view with no "cast was refused" line (b13). Explicit formats and other planes stay.
    #[test]
    fn an_inherited_view_of_a_written_alias_is_the_placed_resources_format() {
        assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Default), 67);
        assert_eq!(alias_view_dxgi_with(true, 26, 67, Plane::Default), 26, "explicit SRV format kept");
        assert_eq!(alias_view_dxgi_with(false, 0, 67, Plane::Default), 0, "VICTORY_ALIAS_INHERIT=0 = old");
        assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Stencil), 0, "planes keep their own view");
        let e5 = victory_vulkan::format::from_console(67).expect("DXGI 67");
        let r32 = victory_vulkan::format::from_console(42).expect("DXGI 42");
        assert!(victory_vulkan::format::view_format_compatible(r32, e5), "castable on a MUTABLE R32_UINT UAV");
    }
}
