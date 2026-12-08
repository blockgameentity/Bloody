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
//! on, and the view handed out starts there (and for read-only placed textures
//! with `base > 0`, the `VkImage` itself starts at mip `base` so unmapped
//! higher mips take zero VRAM).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;

use super::made::{linear_mip0, uploaded_with_phys};
use super::phys_cache::{self, PhysDescKey, PhysKey};
use super::plane::{Plane, plane_views};
use super::{DESCRIPTIONS, TARGETS, Target, This, image};
use crate::resource::ResourceDesc;

/// O14: Returns `1` for large (`>= 1024`) read-only placed textures with at
/// least 3 mips so the host `VkImage` skips mip 0 (75% less VRAM, 4x less
/// detile work). Enabled by default; `VICTORY_MIP_CLAMP=0` opts out.
fn mip_clamp_shift(desc: &ResourceDesc, has_layout: bool) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| !std::env::var_os("VICTORY_MIP_CLAMP").is_some_and(|v| v == "0"));
    if enabled && has_layout && desc.mip_clamp_eligible() {
        1
    } else {
        0
    }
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

/// Inserts a `Target` backed by an already-uploaded physical `TrackedImage`.
fn insert_aliased_target(
    device: &Device,
    key: usize,
    desc: &ResourceDesc,
    tracked: std::sync::Arc<phys_cache::TrackedImage>,
    from: u32,
    mip_shift: u32,
    base: u32,
    plane: Plane,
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
        from,
        mip_shift,
        last_used_frame: AtomicU64::new(frame),
        vram_bytes,
        bound_slots: Vec::new(),
        bound_storage_slots: Vec::new(),
    };
    let loser = super::keep::keep_first(
        TARGETS.lock().get_or_insert_with(HashMap::new),
        key,
        candidate,
    );
    if let Some(loser) = loser {
        drop(loser);
    } else {
        DESCRIPTIONS
            .lock()
            .get_or_insert_with(HashMap::new)
            .insert(key, *desc);
    }
    let mut targets = TARGETS.lock();
    let target = targets.as_mut()?.get_mut(&key)?;
    target.last_used_frame.store(frame, Ordering::Relaxed);
    view_from(device, target, base, plane, 0)
}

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
) -> Option<(u64, bool)> {
    if addr < 0x10000 {
        return None;
    }
    let key = addr as usize;
    let frame = crate::frame::current();
    let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
    let eff_first = first.max(mip_clamp_shift(desc, texture.is_some()));
    let base = match &texture {
        Some(t) if eff_first > 0 => crate::resource::read_from(&t.planes[0].layout, eff_first),
        _ => 0,
    };
    let mip_shift = mip_shift_for(desc, texture.is_some(), base);
    {
        let mut targets = TARGETS.lock();
        if let Some(target) = targets.as_mut().and_then(|t| t.get_mut(&key)) {
            if target.from <= base {
                target.last_used_frame.store(frame, Ordering::Relaxed);
                let sro = !target.image.is_general();
                return view_from(device, target, base, plane, view_dxgi).map(|raw| (raw, sro));
            }
            // Made from a later level than this view reads: make it again.
            drop(targets);
            super::made::retire(key);
        }
    }
    let vk_desc = desc.vulkan_image().ok()?;
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let needed = victory_vulkan::upload::byte_size(vk_desc.format, vk_desc.width, vk_desc.height)?;
    let reads = match &texture {
        Some(t) if base > 0 => t.planes[0].layout.bytes_from(base),
        _ => needed,
    };
    let end = crate::resource::readable_end(addr)?;
    if addr.saturating_add(reads) > end {
        return None;
    }
    super::residency::maintain(frame);
    let span = match &texture {
        Some(_) if base > 0 => reads,
        Some(t) => t.size.max(needed),
        None => needed,
    };
    let phys_key = crate::phys::backing_of(addr, span)
        .filter(|_| !desc.gpu_writable())
        .map(|backing| PhysKey {
            backing,
            desc: PhysDescKey::from_desc(desc),
        });
    if let Some(ref pk) = phys_key
        && let Some((tracked, cached_from, cached_shift, _)) =
            phys_cache::lookup(pk, base, Some(true), key)
        && let Some(raw) = insert_aliased_target(
            device,
            key,
            desc,
            std::sync::Arc::clone(&tracked),
            cached_from,
            cached_shift,
            base,
            plane,
            frame,
        )
    {
        phys_cache::note_hit(true, &tracked, pk);
        uploaded_with_phys(key, addr, span, desc, Some(pk.clone()), true);
        return Some((raw, true));
    }
    let alloc_desc = desc.mip_shifted(mip_shift);
    image(device, key as This, &alloc_desc)?;
    let (tracked, img_desc) = {
        let targets = TARGETS.lock();
        let t = targets.as_ref()?.get(&key)?;
        (std::sync::Arc::clone(&t._tracked), t.image.description())
    };
    let gpu_detiled = super::gpu_detile::try_detile_gpu(device, &tracked.image, addr, desc, base, mip_shift);
    if !gpu_detiled {
        let detiling = crate::counters::time(crate::counters::Stage::Detile);
        let has_rest = base > 0 || img_desc.mips + mip_shift > 1 || img_desc.layers > 1;
        let (mip0, rest) = if base == 0 && has_rest && needed >= 64 * 1024 {
            rayon::join(
                || Some(linear_mip0(addr as *const u8, desc, needed)),
                || levels(addr, desc, img_desc, base, mip_shift),
            )
        } else {
            let mip0 = (base == 0).then(|| linear_mip0(addr as *const u8, desc, needed));
            let rest = levels(addr, desc, img_desc, base, mip_shift);
            (mip0, rest)
        };
        detiling.done();
        let mut levels: Vec<((u32, u32), &[u8])> = Vec::with_capacity(1 + rest.len());
        if let Some(detiled) = &mip0 {
            if detiled.is_none() {
                crate::counters::memory::read(crate::counters::memory::Reader::Upload, addr, needed);
            }
            // SAFETY: `addr..addr+needed` was just checked to lie in readable mappings.
            let raw = unsafe { std::slice::from_raw_parts(addr as *const u8, needed as usize) };
            levels.push(((0, 0), detiled.as_deref().unwrap_or(raw)));
        } else if rest.is_empty() {
            super::made::retire(key);
            return None;
        }
        levels.extend(rest.iter().map(|(sub, rows)| (*sub, rows.as_slice())));
        let uploading = crate::counters::time(crate::counters::Stage::Upload);
        let sent = victory_vulkan::upload::upload_levels(device, &tracked.image, &levels);
        uploading.done();
        if let Err(why) = sent {
            tracing::warn!(addr = format_args!("{addr:#x}"), %why, "placed texture upload failed");
            super::made::retire(key);
            return None;
        }
    }
    if desc.gpu_writable() {
        let _ = victory_vulkan::upload::transition_to_general(device, &tracked.image);
    }
    let (raw, sro) = {
        let mut targets = TARGETS.lock();
        let target = targets.as_mut()?.get_mut(&key)?;
        target.from = base;
        target.mip_shift = mip_shift;
        let sro = !target.image.is_general();
        (view_from(device, target, base, plane, view_dxgi)?, sro)
    };
    if let Some(ref pk) = phys_key {
        phys_cache::record(pk.clone(), &tracked, base, mip_shift, key, true, span);
    }
    crate::counters::memory::texture_made(addr, span);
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

/// The view of `target` that starts at mip `base` for `(plane, view_dxgi)`.
fn view_from(
    device: &Device,
    target: &mut Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
) -> Option<u64> {
    let rel = base.saturating_sub(target.mip_shift);
    if plane == Plane::Default && view_dxgi != 0 {
        return super::storage::cast_or_default_view(device, target, rel, view_dxgi, false);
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

/// Every level from mip `base` on (all layers), detiled from the texture's
/// memory, as `((mip - mip_shift, layer), tight rows)`; without mip 0 of layer
/// 0, which the caller has. Empty when there are none or they cannot be read.
fn levels(addr: u64, desc: &ResourceDesc, d: victory_vulkan::image::Description, base: u32, mip_shift: u32) -> Vec<((u32, u32), Vec<u8>)> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LEVELS: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let orig_mips = d.mips + mip_shift;
    if base == 0 && orig_mips <= 1 && d.layers <= 1 {
        return Vec::new();
    }
    let fail = |why: &str| {
        let n = FAILED.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                why,
                failed = n,
                mips = orig_mips,
                layers = d.layers,
                base,
                "a placed texture's levels were not uploaded: they show what the image's memory held"
            );
        }
        Vec::new()
    };
    let Some(texture) = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return fail("no layout");
    };
    let layout = &texture.planes[0].layout;
    let reads = if base > 0 { layout.bytes_from(base) } else { texture.size };
    match crate::resource::readable_end(addr) {
        Some(end) if addr.saturating_add(reads) <= end => {}
        _ => return fail("layout not readable"),
    }
    crate::counters::memory::read(crate::counters::memory::Reader::Detile, addr, reads);
    // SAFETY: those bytes lie in readable memory (checked).
    let tiled = unsafe { std::slice::from_raw_parts(addr as *const u8, reads as usize) };
    let element = layout.desc.element_bytes as usize;
    let mut specs = Vec::with_capacity((d.mips * d.layers) as usize);
    let mut total_bytes = 0usize;
    for layer in 0..d.layers {
        for mip in base..orig_mips {
            if (mip, layer) == (0, 0) {
                continue;
            }
            let Some(m) = layout.mips.get(mip as usize) else {
                return fail("mip outside the layout");
            };
            let row = m.width as usize * element;
            let len = row * m.height as usize;
            total_bytes = total_bytes.saturating_add(len);
            specs.push((mip, layer, row, len));
        }
    }
    let detile_one = |(mip, layer, row, len): (u32, u32, usize, usize)| {
        let mut rows = vec![0u8; len];
        layout
            .detile(tiled, mip, layer, &mut rows, row, len)
            .map(|()| ((mip - mip_shift, layer), rows))
    };
    let out: Vec<((u32, u32), Vec<u8>)> = if specs.len() > 1 && total_bytes >= 256 * 1024 {
        use rayon::prelude::*;
        let Ok(res) = specs
            .into_par_iter()
            .map(detile_one)
            .collect::<Result<Vec<_>, _>>()
        else {
            return fail("detile refused");
        };
        res
    } else {
        let Ok(res) = specs
            .into_iter()
            .map(detile_one)
            .collect::<Result<Vec<_>, _>>()
        else {
            return fail("detile refused");
        };
        res
    };
    let n = LEVELS.fetch_add(out.len() as u64, Relaxed) + out.len() as u64;
    let before = n - out.len() as u64;
    if before == 0 || before.leading_zeros() != n.leading_zeros() {
        tracing::info!(levels = n, base, "placed textures: levels past mip 0 uploaded");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_shift_for_drops_unmapped_high_mips_for_readonly_streamed_textures() {
        let ro = ResourceDesc::sampled(71, 2048, 2048).with_mips_and_flags(12, 0);
        assert_eq!(mip_shift_for(&ro, true, 3), 3);
        assert_eq!(mip_shift_for(&ro, true, 0), 0);
        // Without a layout, fall back cleanly to 0 (no mip shift).
        assert_eq!(mip_shift_for(&ro, false, 3), 0);
        // GPU-writable textures stay capped at O14's <= 1 shift (0 for writable).
        let rw = ro.with_mips_and_flags(12, 0x4); // ALLOW_UNORDERED_ACCESS
        assert_eq!(mip_shift_for(&rw, true, 4), 0);
    }
}
