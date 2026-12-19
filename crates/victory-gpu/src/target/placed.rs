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

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;
use victory_vulkan::view_shape::ViewShape;

use super::made::uploaded_with_phys;
use super::phys_cache::{self, PhysDescKey, PhysKey};
use super::plane::{Plane, plane_views};
use super::{DESCRIPTIONS, TARGETS, Target, This, image};
use crate::resource::ResourceDesc;

/// O14 (opt-in VRAM saver, `VICTORY_MIP_CLAMP=1`): `1` for large (`>= 1024`) read-only placed
/// textures with at least 3 mips so the host `VkImage` skips mip 0 (75% less VRAM, 4x less detile
/// work). **Off by default**: mip 0 is resident and the world is shown at the title's full
/// resolution; the clamp halves it for every eligible texture (it was on by default before).
fn mip_clamp_shift(desc: &ResourceDesc, has_layout: bool) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| clamp_enabled(std::env::var("VICTORY_MIP_CLAMP").ok().as_deref()));
    clamp_shift(enabled, desc, has_layout)
}

fn clamp_enabled(var: Option<&str>) -> bool {
    var == Some("1")
}

fn clamp_shift(enabled: bool, desc: &ResourceDesc, has_layout: bool) -> u32 {
    u32::from(enabled && has_layout && desc.mip_clamp_eligible())
}

/// Selects the host `VkImage` mip shift: read-only placed textures with a
/// known layout drop all unmapped mips `0..base` directly (even when `base >= 2`);
/// writable textures or missing layouts cap at O14's `wanted_shift`.
fn mip_shift_for(desc: &ResourceDesc, has_layout: bool, base: u32) -> u32 {
    let wanted_shift = mip_clamp_shift(desc, has_layout);
    if !desc.gpu_writable() && has_layout {
        base
    } else {
        wanted_shift.min(base)
    }
}

/// Packed levels share upload blocks. The shader still sees the requested
/// level at LOD zero, even when the upload must start at the top of the chain.
fn mip_range(
    desc: &ResourceDesc,
    first: u32,
    layout: Option<&victory_formats::texture::Layout>,
) -> (u32, u32) {
    let view = first.max(mip_clamp_shift(desc, layout.is_some()));
    let upload = layout.filter(|_| view > 0).map_or(0, |l| crate::resource::read_from(l, view));
    (upload, view)
}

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
    let img_desc = tracked.image.description();
    let view = ImageView::with_range(device, &tracked.image, tracked.image.whole(), img_desc.format).ok()?;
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
        DESCRIPTIONS
            .lock()
            .get_or_insert_with(HashMap::new)
            .insert(key, *desc);
    }
    TARGETS.with_mut(key, |target| {
        target.last_used_frame.store(frame, Ordering::Relaxed);
        view_from(device, target, first, plane, view_dxgi, shape)
    })?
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
    } else {
        let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
        mip_range(desc, first, texture.as_ref().map(|t| &t.planes[0].layout))
    };
    TARGETS
        .with_mut(owner, |target| {
            if !written_alias && target.from > base {
                return None;
            }
            target.last_used_frame.store(frame, Ordering::Relaxed);
            let sro = !target.image.is_general();
            let dxgi = alias_view_dxgi(view_dxgi, desc.shape_summary().1, plane);
            view_from(device, target, view_first, plane, dxgi, shape).map(|raw| (raw, sro))
        })?
}

// Where a placed texture's time goes outside the stage timers (`dur.placed_*` in `counters-*.json`):
// everything before its image exists, the image (`image`: phys-cache key, `vkCreateImage`, views,
// target insert) and everything after the pixels are queued (view, phys cache, warm list).
static PLACED_PRELUDE: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_prelude");
static PLACED_IMAGE: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_image");
static PLACED_POST: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("placed_post");

/// Returns `(view_raw, shader_read_only)` for a `View::Placed` 2D texture at
/// `addr` whose view starts at mip `first`, creating its Vulkan image and
/// uploading its levels through the staging ring on first use.
pub(crate) fn sampled_placed_view(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<(u64, bool)> {
    if addr < 0x10000 {
        return None;
    }
    let prelude = PLACED_PRELUDE.time();
    let frame = crate::frame::current();
    // The texels here are a GPU-written image's (a committed UAV over this
    // memory): show that image, never a copy made from memory nobody wrote.
    if let Some(owner) = crate::hazard::written_alias(addr, desc) {
        super::gpu_detile::wait_if_pending_owner(owner);
        if let Some(hit) = TARGETS
            .with_mut(owner, |target| {
                target.last_used_frame.store(frame, Ordering::Relaxed);
                let sro = !target.image.is_general();
                let dxgi = alias_view_dxgi(view_dxgi, desc.shape_summary().1, plane);
                view_from(device, target, first, plane, dxgi, shape).map(|raw| (raw, sro))
            })
            .flatten()
        {
            return Some(hit);
        }
    }
    crate::hazard::note_bind(crate::hazard::Side::Sampled, addr as usize, addr, desc, "srv_placed");
    let key = addr as usize;
    super::gpu_detile::wait_if_pending_owner(key);
    let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
    let (base, view_first) = mip_range(desc, first, texture.as_ref().map(|t| &t.planes[0].layout));
    let mip_shift = mip_shift_for(desc, texture.is_some(), base);
    if let Some(hit) = TARGETS.with_mut(key, |target| {
        if target.from <= base {
            target.last_used_frame.store(frame, Ordering::Relaxed);
            let sro = !target.image.is_general();
            // A target already under this address may have been made from another resource's
            // description (a placed `R32_UINT` UAV that packs `R9G9B9E5`/`R11G11B10`, made by
            // `storage_placed_view`, which `hazard::written_alias` need not recognise): a null-desc
            // SRV must view it as *this* resource's format, as the written-alias branch does, or the
            // float sample reads the packed bits in red and 0 in green and blue.
            let dxgi = alias_view_dxgi(view_dxgi, desc.shape_summary().1, plane);
            Ok(view_from(device, target, view_first, plane, dxgi, shape).map(|raw| (raw, sro)))
        } else {
            Err(())
        }
    }) {
        match hit {
            Ok(Some(res)) => return Some(res),
            Ok(None) => return None,
            Err(()) => {
                // Made from a later level than this view reads: make it again.
                crate::hazard::retiring(key, crate::hazard::Reason::MipBase);
                super::made::retire(key);
            }
        }
    }
    let vk_desc = desc.vulkan_image().ok()?;
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let needed = victory_vulkan::upload::byte_size_3d(
        vk_desc.format,
        vk_desc.width,
        vk_desc.height,
        vk_desc.depth,
    )?;
    let reads = match &texture {
        Some(t) if base > 0 => t.planes[0].layout.bytes_from(base),
        _ => needed,
    };
    let span = match &texture {
        Some(_) if base > 0 => reads,
        Some(t) => t.size.max(needed),
        None => needed,
    };
    let mut source = super::texture_source::Source::new(addr, span);
    if !source.can_try_gpu(reads) {
        return None;
    }
    super::residency::maintain(frame);
    let phys_key = crate::phys::backing_of(addr, span)
        .filter(|_| !desc.gpu_writable())
        .map(|backing| PhysKey {
            backing,
            desc: PhysDescKey::from_desc(desc),
        });
    if let Some(ref pk) = phys_key
        && let Some((tracked, cached_from, cached_shift, _)) =
            phys_cache::lookup(pk, base, Some(true), key)
    {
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
            phys_cache::note_hit(true, &tracked, pk);
            uploaded_with_phys(key, addr, span, desc, Some(pk.clone()), true);
            return Some((raw, true));
        }
    }
    drop(prelude);
    let alloc_desc = desc.mip_shifted(mip_shift);
    let made_image = PLACED_IMAGE.time();
    image(device, key as This, &alloc_desc)?;
    drop(made_image);
    let (tracked, img_desc) = TARGETS.with_ref(key, |t| {
        (std::sync::Arc::clone(&t._tracked), t.image.description())
    })?;
    let batching = super::gpu_detile::in_batch();
    let image_raw = tracked.image.raw();
    if batching {
        super::gpu_detile::mark_pending_owner(key, image_raw);
    }
    let gpu_detiled = super::gpu_detile::try_detile_gpu(device, &tracked.image, addr, desc, base, mip_shift);
    if !gpu_detiled {
        if batching {
            super::gpu_detile::unmark_pending_owner(key, image_raw);
        }
        if !source.prepare_host() || !source.covers(reads) {
            super::made::retire(key);
            return None;
        }
        let detiling = crate::counters::time(crate::counters::Stage::Detile);
        let cpu = super::detile::detile_placed_cpu(addr, desc, img_desc, needed, base, mip_shift);
        detiling.done();
        let mut levels: Vec<((u32, u32), &[u8])> = Vec::with_capacity(1 + cpu.rest.len());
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
            super::made::retire(key);
            return None;
        }
    } else if desc.gpu_writable() {
        if batching {
            let _ = super::gpu_detile::flush_batch_and_clear(device);
        }
        let _ = victory_vulkan::upload::transition_to_general(device, &tracked.image);
    }
    let _post = PLACED_POST.time();
    let (raw, sro) = TARGETS
        .with_mut(key, |target| {
            target.from = base;
            target.mip_shift = mip_shift;
            let sro = !target.image.is_general();
            view_from(device, target, view_first, plane, view_dxgi, shape).map(|raw| (raw, sro))
        })
        .flatten()?;
    if let Some(ref pk) = phys_key {
        phys_cache::record(pk.clone(), &tracked, base, mip_shift, key, true, span);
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
    uploaded_with_phys(key, addr, span, desc, phys_key, true);
    Some((raw, sro))
}

/// The view format to ask of a GPU-written alias image for a placed SRV whose view format is
/// `view_dxgi` (`0` = the SRV's own resource format, `resource_dxgi`). "Inherit" means the placed
/// resource's format, not the alias owner's: a null-desc SRV of a placed `R9G9B9E5_SHAREDEXP` texture
/// over memory an `R32_UINT` UAV writes must be a cast view (`MUTABLE_FORMAT`, 0e46f07d), or the float
/// sample of the `R32_UINT` view gives the packed bits in red and 0 in green and blue (red-only lit
/// target, b13 at-120). `VICTORY_ALIAS_INHERIT=0` = old (the owner's own format).
fn alias_view_dxgi(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_INHERIT").map_or(true, |v| v != "0"));
    let dxgi = alias_view_dxgi_with(on, view_dxgi, resource_dxgi, plane);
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

    #[test]
    fn lighting_srv_keeps_its_level_inside_a_packed_mip_tail() {
        let _serial = crate::test_serial::lock();
        // b72 TL_PS_PBR_MATERIAL_STANDARD, table 0 slot 46. Exercise a
        // last-level SRV on that BC5 chain (the dump omits MostDetailedMip).
        let desc = ResourceDesc::sampled(83, 1024, 1024).with_mips_and_flags(9, 0x300000);
        let texture = crate::resource::texture_layout(&desc).expect("BC5 mip chain");
        let layout = &texture.planes[0].layout;
        let (base, first) = mip_range(&desc, 8, Some(layout));
        assert!(base < 8, "last mip shares an upload block");
        assert_eq!(first, 8);
        assert_eq!(mip_range(&desc, 4, None), (0, 4));
        assert_eq!(mip_range(&desc, 0, Some(layout)), (0, 0));
    }

    /// Full resolution by default: a 2048x2048 read-only BC7 with 12 mips and mip 0 resident keeps mip 0.
    #[test]
    fn the_o14_clamp_is_opt_in_and_a_default_load_keeps_mip_zero() {
        let _serial = crate::test_serial::lock();
        let big = ResourceDesc::sampled(78, 2048, 2048).with_mips_and_flags(12, 0);
        assert!(big.mip_clamp_eligible());
        assert!(!clamp_enabled(None));
        assert!(!clamp_enabled(Some("0")));
        assert!(clamp_enabled(Some("1")));
        assert_eq!(clamp_shift(clamp_enabled(None), &big, true), 0);
        assert_eq!(mip_shift_for(&big, true, 0), 0, "nothing unmapped: nothing dropped");
        assert_eq!(clamp_shift(clamp_enabled(Some("1")), &big, true), 1, "the opt-in still clamps");
    }

    #[test]
    fn mip_shift_for_drops_unmapped_high_mips_for_readonly_streamed_textures() {
        let _serial = crate::test_serial::lock();
        let ro = ResourceDesc::sampled(71, 2048, 2048).with_mips_and_flags(12, 0);
        assert_eq!(mip_shift_for(&ro, true, 3), 3);
        assert_eq!(mip_shift_for(&ro, true, 0), 0);
        // Without a layout, fall back cleanly to 0 (no mip shift).
        assert_eq!(mip_shift_for(&ro, false, 3), 0);
        // GPU-writable textures stay capped at O14's <= 1 shift (0 for writable).
        let rw = ro.with_mips_and_flags(12, 0x4); // ALLOW_UNORDERED_ACCESS
        assert_eq!(mip_shift_for(&rw, true, 4), 0);
    }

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
