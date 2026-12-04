//! The placed-texture path of `target`: a `View::Placed` texture's image,
//! made and uploaded on first use (split out of `target.rs` for the line cap).

use victory_vulkan::device::Device;

use super::made::{linear_mip0, span, uploaded};
use super::{TARGETS, This, image};
use crate::resource::ResourceDesc;

/// Returns `(view_raw, true)` for a `View::Placed` 2D texture at `addr`,
/// creating its Vulkan image and uploading mip-0 texels via Vulkan 1.4
/// the staging ring on first use.
pub(crate) fn sampled_placed_view(
    device: &Device,
    addr: u64,
    desc: &ResourceDesc,
) -> Option<(u64, bool)> {
    if addr < 0x10000 {
        return None;
    }
    let key = addr as usize;
    if let Some(targets) = TARGETS.lock().as_ref()
        && let Some(target) = targets.get(&key)
    {
        return Some((target.view.raw(), true));
    }
    let vk_desc = desc.vulkan_image().ok()?;
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let needed = victory_vulkan::upload::byte_size(vk_desc.format, vk_desc.width, vk_desc.height)?;
    // The driver reads `addr..addr+needed` on the host. A mapping that merely
    // *contains* the range is not enough: a `PROT_NONE` reservation (memory
    // the title has reserved and not yet backed with pages) faulted the copy
    // inside libnvidia-glcore. Unreadable memory is not turned into an image
    // yet, so a later bind, after the title has mapped its pages, uploads it.
    let end = crate::resource::readable_end(addr)?;
    if addr.saturating_add(needed) > end {
        return None;
    }
    image(device, key as This, desc)?;
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    // SAFETY: `addr..addr+needed` was just checked to lie in readable mappings.
    let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, needed as usize) };
    let detiling = crate::counters::time(crate::counters::Stage::Detile);
    let detiled = linear_mip0(addr as *const u8, desc, needed);
    detiling.done();
    if detiled.is_none() {
        crate::counters::memory::read(crate::counters::memory::Reader::Upload, addr, needed);
    }
    let bytes = detiled.as_deref().unwrap_or(bytes);
    let uploading = crate::counters::time(crate::counters::Stage::Upload);
    let sent = victory_vulkan::upload::upload(device, &target.image, bytes);
    uploading.done();
    if let Err(why) = sent {
        tracing::warn!(addr = format_args!("{addr:#x}"), %why, "placed texture upload failed");
        return None;
    }
    crate::counters::memory::texture_made(addr, span(desc, needed));
    uploaded(key, addr, span(desc, needed), desc);
    Some((target.view.raw(), true))
}
