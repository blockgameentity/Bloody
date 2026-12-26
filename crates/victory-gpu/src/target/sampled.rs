//! A committed texture's sampled view ([`sampled_view`]), made from its
//! memory on first use, and the readiness rules around it (`prep`): no thread
//! is handed an image another thread is still making, and an image made ahead
//! of its first stamp (`prep` workers) is checked against the memory before
//! anyone samples it.

use victory_vulkan::device::Device;
use victory_vulkan::view_shape::ViewShape;

use super::{
    Plane, TARGETS, UPLOADED, detile, gpu_detile, image_or_reuse, linear_mip0, made, phys_cache,
    placed::{cached_view_from, view_from}, prep, span,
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
    let own = own_view(device, resource, first, plane, view_dxgi, shape)?;
    // `VICTORY_STENCIL_LAZY`: the image exists now, and its stencil may live in its twin (in `GENERAL`).
    if plane == Plane::Stencil
        && super::twin_stencil::on()
        && let Some(raw) = super::twin_stencil::serve(device, resource, shape)
    {
        return Some((raw, false));
    }
    Some(own)
}

/// [`sampled_view`] of the texture's own image.
fn own_view(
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
        match prep::claim_after_miss(key, || TARGETS.contains(key)) {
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
    let frame = crate::frame::current();
    let probed = TARGETS.with_ref(key, |target| {
        target.touch_frame(frame);
        cached_view_from(target, first, plane, view_dxgi, shape)
            .map(|opt| opt.map(|raw| (raw, target.image.is_general())))
    })?;
    let hit = match probed {
        Some(hit) => hit,
        None => TARGETS.with_mut(key, |target| {
            target.touch_frame(frame);
            let raw = view_from(device, target, first, plane, view_dxgi, shape)?;
            Some((raw, target.image.is_general()))
        })?,
    };
    let Some((raw, is_general)) = hit else {
        return Some(None);
    };
    let sro = !is_general && UPLOADED.contains(key);
    Some(Some((raw, sro)))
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
    let probed = TARGETS.with_ref(key, |target| {
        cached_view_from(target, first, plane, view_dxgi, shape).map(|opt| {
            opt.map(|raw| {
                (
                    std::sync::Arc::clone(&target.image),
                    raw,
                    target.image.description(),
                    std::sync::Arc::clone(&target._tracked),
                )
            })
        })
    })?;
    let (img, raw, img_desc, tracked) = match probed {
        Some(res) => res?,
        None => TARGETS
            .with_mut(key, |target| {
                let raw = view_from(device, target, first, plane, view_dxgi, shape)?;
                Some((
                    std::sync::Arc::clone(&target.image),
                    raw,
                    target.image.description(),
                    std::sync::Arc::clone(&target._tracked),
                ))
            })
            .flatten()?,
    };
    let needed = victory_vulkan::upload::byte_size_3d(
        img_desc.format, img_desc.width, img_desc.height, img_desc.depth,
    )?;
    if reused {
        if !desc.gpu_writable() {
            let span_bytes = span(&desc, needed);
            let phys = phys_info.map(|(_, _, pk)| pk);
            // No key: the image was this resource's already, not one the cache handed out.
            made::reused_with_phys(key, ptr as u64, span_bytes, &desc, phys.clone(), false, || {
                phys.as_ref().is_none_or(|pk| phys_cache::names(pk, &tracked))
            });
        }
        return Some((raw, sro));
    }
    // The driver reads `needed` bytes from `ptr` on the host, so a texture
    // whose memory is not readable that far faults inside the driver
    // (libnvidia-glcore), where our handler cannot name it. Such a texture is
    // one the title never touches from the CPU (a GPU-only target): it gets
    // a zeroed image, so its view still exists for the draws that sample it.
    let span_bytes = span(&desc, needed);
    let mut source = super::texture_source::Source::new(ptr as u64, span_bytes);
    // Before anything reads the memory; dropped on the ways out until `done`.
    let fill = made::filling(key, ptr as u64, span_bytes, &desc, phys_info.as_ref().map(|(_, _, pk)| pk), false);
    // A stand-in's texels are wider than the title's: it starts as zeros.
    let stands_in = super::stand_in::stands_in(desc.console_format(), img_desc.format);
    // A mapped texture is uploaded from the copy its shadow keeps, not from a second read.
    let copy = if stands_in { None } else { fill.copy(needed) };
    let gpu_detiled = !stands_in
        && copy.is_none()
        && source.can_try_gpu(needed)
        && gpu_detile::try_detile_gpu(device, &img, ptr as u64, &desc, 0, 0);
    if !gpu_detiled {
        if !stands_in && copy.is_none() && !source.prepare_host() {
            super::made::retire(key);
            return None;
        }
        let readable = !stands_in && source.covers(needed);
        let zeros;
        let detiled = (readable && copy.is_none())
            .then(|| {
                let _t = crate::counters::time(crate::counters::Stage::Detile);
                linear_mip0(ptr, &desc, needed)
            })
            .flatten();
        let pulled;
        let bytes = if let Some(copy) = copy {
            copy
        } else if let Some(d) = detiled.as_deref() {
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
                stands_in,
                at = format_args!("{:#x}", ptr as u64),
                needed,
                readable = source.available(),
                format = ?img_desc.format,
                width = img_desc.width,
                height = img_desc.height,
                "a texture's memory is not readable for its mip 0, or not laid out as its image: uploading zeros"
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
    fill.done();
    crate::counters::memory::texture_made(ptr as u64, span_bytes);
    super::tex_modes::made(&desc);
    if !desc.gpu_writable() {
        made::filled_with_phys(
            key,
            ptr as u64,
            span_bytes,
            &desc,
            phys_info.as_ref().map(|(_, _, pk)| pk.clone()),
            false,
        );
        if let Some((_, cached_span, pk)) = phys_info {
            phys_cache::record(pk.clone(), &tracked, 0, 0, key, true, cached_span);
            made::detach_if_rewritten(key, &pk, &tracked);
        }
    }
    Some((raw, !img.is_general()))
}
