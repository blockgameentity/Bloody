//! A committed texture's sampled view ([`sampled_view`]), made from its
//! memory on first use, and the readiness rules around it (`prep`): no thread
//! is handed an image another thread is still making, and an image made ahead
//! of its first stamp (`prep` workers) is checked against the memory before
//! anyone samples it.

use std::sync::atomic::Ordering;

use victory_vulkan::device::Device;
use victory_vulkan::view_shape::ViewShape;

use super::{
    Plane, TARGETS, UPLOADED, Target, detile, gpu_detile, image_or_reuse, linear_mip0, phys_cache,
    prep, shaped, span, storage, uploaded_with_phys,
};
use crate::object::This;

/// Returns `(view_raw, shader_read_only)` for sampling `resource` in Set 1.
///
/// If `resource` is already a Vulkan render target, returns its view in
/// `GENERAL` layout (`shader_read_only = false`). Otherwise, if `resource` is
/// a CPU-backed texture (`resource::texture_memory`), creates its Vulkan image
/// and uploads its mip-0 texels via Vulkan 1.4 `hostImageCopy` (`upload::upload`),
/// returning its view in `SHADER_READ_ONLY_OPTIMAL` (`shader_read_only = true`).
///
/// Readiness (`prep`): an image is put in `TARGETS` before its upload ends, so
/// the thread making it holds a claim on the resource until it has. A caller
/// that finds it claimed waits (bounded), then looks again; one that finds an
/// image made ahead by a `tex-prep-N` worker has it compared with the memory
/// first (`prep::settle`), and a stale one is made again here.
pub(crate) fn sampled_view(
    device: &Device,
    resource: This,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<(u64, bool)> {
    let key = resource as usize;
    if key == 0 {
        return None;
    }
    if let Some((ptr, desc)) = crate::resource::texture_memory(resource) {
        crate::hazard::note_bind(crate::hazard::Side::Sampled, key, ptr as u64, &desc, "srv_committed");
    }
    let mut tries = 0u32;
    loop {
        tries += 1;
        let settled = prep::settle(key);
        if let Some(hit) = cached_view(device, key, first, plane, view_dxgi, shape) {
            // Another thread began making it (or a worker finished one) after
            // `settle` looked: wait for it / check it, unless the wait already
            // ran out (then this is what the code before claims gave).
            if prep::quiet(key) || !settled || tries > 3 {
                return hit;
            }
            continue;
        }
        match prep::claim(key) {
            prep::Claim::Waited => continue,
            prep::Claim::Mine(_held) => return make(device, resource, first, plane, view_dxgi, shape),
            prep::Claim::Unclaimed => return make(device, resource, first, plane, view_dxgi, shape),
        }
    }
}

/// The view of an image already made for `key`, if there is one.
fn cached_view(
    device: &Device,
    key: usize,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<Option<(u64, bool)>> {
    let hit = TARGETS.with_mut(key, |target| {
        target
            .last_used_frame
            .store(crate::frame::current(), Ordering::Relaxed);
        let raw = view_of(device, target, first, plane, view_dxgi, shape)?;
        Some((raw, target.image.is_general()))
    })?;
    let Some((raw, is_general)) = hit else {
        return Some(None);
    };
    let sro = !is_general && UPLOADED.lock().as_ref().is_some_and(|u| u.contains(&key));
    Some(Some((raw, sro)))
}

fn view_of(
    device: &Device,
    target: &mut Target,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let rel = first.saturating_sub(target.mip_shift);
    Some(if shape.own_view() {
        shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape)?
    } else if plane == Plane::Default && (view_dxgi != 0 || rel > 0) {
        storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape)?
    } else {
        target.view_for_plane(plane)
    })
}

/// Makes `resource`'s image from its memory and returns its view: the caller
/// holds the claim (or there is none to hold).
pub(super) fn make(
    device: &Device,
    resource: This,
    first: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<(u64, bool)> {
    let key = resource as usize;
    let (ptr, desc) = crate::resource::texture_memory(resource)?;
    if ptr.is_null() {
        return None;
    }
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    let (reused, sro, phys_info) = image_or_reuse(device, resource, &desc, None)?;
    let (img, raw, img_desc, tracked) = TARGETS
        .with_mut(key, |target| {
            let raw = view_of(device, target, first, plane, view_dxgi, shape)?;
            Some((
                std::sync::Arc::clone(&target.image),
                raw,
                target.image.description(),
                std::sync::Arc::clone(&target._tracked),
            ))
        })
        .flatten()?;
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
    super::tex_modes::made(&desc);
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
