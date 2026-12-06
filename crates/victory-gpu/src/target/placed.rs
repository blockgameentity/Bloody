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
//! on, and the view handed out starts there.

use victory_vulkan::device::Device;
use victory_vulkan::image::ImageView;

use super::made::{linear_mip0, uploaded};
use super::{TARGETS, Target, This, image};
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

/// Returns `(view_raw, true)` for a `View::Placed` 2D texture at `addr` whose
/// view starts at mip `first`, creating its Vulkan image and uploading its
/// levels through the staging ring on first use.
pub(crate) fn sampled_placed_view(device: &Device, addr: u64, desc: &ResourceDesc, first: u32) -> Option<(u64, bool)> {
    if addr < 0x10000 {
        return None;
    }
    let key = addr as usize;
    let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
    let wanted_shift = mip_clamp_shift(desc, texture.is_some());
    let eff_first = first.max(wanted_shift);
    let base = match &texture {
        Some(t) if eff_first > 0 => crate::resource::read_from(&t.planes[0].layout, eff_first),
        _ => 0,
    };
    let mip_shift = wanted_shift.min(base);
    {
        let mut targets = TARGETS.lock();
        if let Some(target) = targets.as_mut().and_then(|t| t.get_mut(&key)) {
            if target.from <= base {
                target.last_used_frame = crate::frame::current();
                return view_from(device, target, base).map(|raw| (raw, true));
            }
            // Made from a later level than this view reads: make it again.
            drop(targets);
            super::made::retire(key);
        }
    }
    let vk_desc = desc.vulkan_image().ok()?;
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let needed = victory_vulkan::upload::byte_size(vk_desc.format, vk_desc.width, vk_desc.height)?;
    // The bytes the image is read from: mip 0's (and the whole layout for the
    // rest, checked in `levels`), or the levels from `base` on. A mapping that
    // merely *contains* the range is not enough: a `PROT_NONE` reservation
    // faulted the copy inside libnvidia-glcore. Unreadable memory is not
    // turned into an image yet; a later bind, once it is mapped, makes it.
    let reads = match &texture {
        Some(t) if base > 0 => t.planes[0].layout.bytes_from(base),
        _ => needed,
    };
    let end = crate::resource::readable_end(addr)?;
    if addr.saturating_add(reads) > end {
        return None;
    }
    let frame = crate::frame::current();
    super::residency::evict_lru_if_over_budget(frame);
    let alloc_desc = desc.mip_shifted(mip_shift);
    image(device, key as This, &alloc_desc)?;
    let (img, img_desc) = {
        let targets = TARGETS.lock();
        let img = std::sync::Arc::clone(&targets.as_ref()?.get(&key)?.image);
        let d = img.description();
        (img, d)
    };
    let gpu_detiled = super::gpu_detile::try_detile_gpu(device, &img, addr, desc, base, mip_shift);
    if !gpu_detiled {
        let detiling = crate::counters::time(crate::counters::Stage::Detile);
        let mip0 = (base == 0).then(|| linear_mip0(addr as *const u8, desc, needed));
        let rest = levels(addr, desc, img_desc, base, mip_shift);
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
            return None;
        }
        levels.extend(rest.iter().map(|(sub, rows)| (*sub, rows.as_slice())));
        let uploading = crate::counters::time(crate::counters::Stage::Upload);
        let sent = victory_vulkan::upload::upload_levels(device, &img, &levels);
        uploading.done();
        if let Err(why) = sent {
            tracing::warn!(addr = format_args!("{addr:#x}"), %why, "placed texture upload failed");
            return None;
        }
    }
    let raw = {
        let mut targets = TARGETS.lock();
        let target = targets.as_mut()?.get_mut(&key)?;
        target.from = base;
        target.mip_shift = mip_shift;
        view_from(device, target, base)?
    };
    let span = match &texture {
        Some(_) if base > 0 => reads,
        Some(t) => t.size.max(needed),
        None => needed,
    };
    crate::counters::memory::texture_made(addr, span);
    super::warm_list::record(super::warm_list::WarmEntry {
        addr,
        width: img_desc.width,
        height: img_desc.height,
        format: victory_vulkan::format::to_console(img_desc.format).unwrap_or(0),
        mips: img_desc.mips as u16,
        layers: img_desc.layers as u16,
    });
    uploaded(key, addr, span, desc);
    Some((raw, true))
}

/// The view of `target` that starts at mip `base`: the whole one for 0 (or
/// `base <= target.mip_shift`), else one made for it (kept with the target).
fn view_from(device: &Device, target: &mut Target, base: u32) -> Option<u64> {
    let rel = base.saturating_sub(target.mip_shift);
    if rel == 0 {
        return Some(target.view.raw());
    }
    if let Some((_, view)) = target.firsts.iter().find(|(b, _)| *b == rel) {
        return Some(view.raw());
    }
    let d = target.image.description();
    if rel >= d.mips {
        return None;
    }
    let range = target.image.whole().base_mip_level(rel).level_count(d.mips - rel);
    let view = ImageView::with_range(device, &target.image, range, d.format).ok()?;
    let raw = view.raw();
    target.firsts.push((rel, view));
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
    let mut out = Vec::with_capacity((d.mips * d.layers) as usize);
    for layer in 0..d.layers {
        for mip in base..orig_mips {
            if (mip, layer) == (0, 0) {
                continue;
            }
            let Some(m) = layout.mips.get(mip as usize) else {
                return fail("mip outside the layout");
            };
            let row = m.width as usize * element;
            let mut rows = vec![0u8; row * m.height as usize];
            let len = rows.len();
            if layout.detile(tiled, mip, layer, &mut rows, row, len).is_err() {
                return fail("detile refused");
            }
            out.push(((mip - mip_shift, layer), rows));
        }
    }
    let n = LEVELS.fetch_add(out.len() as u64, Relaxed) + out.len() as u64;
    let before = n - out.len() as u64;
    if before == 0 || before.leading_zeros() != n.leading_zeros() {
        tracing::info!(levels = n, base, "placed textures: levels past mip 0 uploaded");
    }
    out
}
