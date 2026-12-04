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

use parking_lot::Mutex;

use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};

use crate::object::This;
use crate::resource::ResourceDesc;

/// One title resource's image on this device, and its whole-resource view.
pub(crate) struct Target {
    /// The image itself. Its description is the one `vulkan_image` gave, so
    /// a pass that opens on it names the format it was made with.
    pub(crate) image: Image,
    /// A view of every mip and layer, in the image's own format: what a
    /// rendering pass's attachment names.
    pub(crate) view: ImageView,
}

/// The images made so far, by the title resource they stand for.
static TARGETS: Mutex<Option<HashMap<usize, Target>>> = Mutex::new(None);

/// The images whose content came from title memory ([`sampled_view`],
/// [`sampled_placed_view`]), by the same key: only these may be refreshed
/// from it ([`refresh`]). A render target's content is the GPU's, and copying
/// memory over it would undo what was drawn.
static UPLOADED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

#[cfg(not(windows))]
mod level;
mod made;
mod refused;
mod shown;
#[cfg(not(windows))]
pub(crate) use level::{Level, refresh as refresh_level};
pub(crate) use shown::source as shown_source;
pub(crate) use made::{memory_changed, note_mapped, refresh_mapped, retire, stale};
use made::{linear_mip0, span, uploaded};

/// How many were made and how many could not be, for a run's report: a
/// texture Vulkan cannot express is refused by
/// [`ResourceDesc::vulkan_image`] and this is where that shows.
static COUNTS: [std::sync::atomic::AtomicU64; 2] = [
    const { std::sync::atomic::AtomicU64::new(0) };
    2
];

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
    if let Some(targets) = TARGETS.lock().as_ref() {
        // The title's resource outlives its image here: a released resource
        // frees it with the image (`Drop`), so a key that is present is live.
        if targets.contains_key(&key) {
            return Some(());
        }
    }
    let description = match desc.vulkan_image() {
        Ok(description) => description,
        Err(why) => {
            if COUNTS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(%why, "a title texture has no Vulkan image");
            }
            return None;
        }
    };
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
    crate::counters::image_made(victory_vulkan::upload::byte_size(format, width, height).unwrap_or(0));
    tracing::info!(
        resources = made,
        key = format_args!("{key:#x}"),
        gpu_writable = desc.gpu_writable(),
        width = description.width,
        height = description.height,
        format = ?description.format,
        "a title texture is now a Vulkan image"
    );
    TARGETS.lock().get_or_insert_with(HashMap::new).insert(key, Target { image, view });
    Some(())
}

/// The colour target the title last opened a pass on: what a `Present`
/// shows.
static LAST_COLOR: Mutex<Option<usize>> = Mutex::new(None);

/// Remembers `resource` as the frame's colour target, called when a pass
/// opens on it.
pub(crate) fn set_last_color(resource: This) {
    let key = resource as usize;
    if key != 0 {
        *LAST_COLOR.lock() = Some(key);
        PASSED
            .lock()
            .get_or_insert_with(std::collections::HashSet::new)
            .insert(key);
    }
}

/// Every resource a rendering pass has opened on.
///
/// A screenshot asks one question a run cannot answer from a frame count:
/// was the texture the title presented one a pass ever drew into? The
/// presented resource and the last colour target are different resources in
/// a title that composites into one texture and presents another, and a
/// picture of the first is a clear and nothing else.
static PASSED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Returns the title resource key that owns `image_raw`, if any.
pub(crate) fn key_of_image(image_raw: u64) -> Option<usize> {
    let targets = TARGETS.lock();
    targets.as_ref()?.iter().find_map(|(&key, target)| {
        let raw = victory_vulkan::stream::handles::image_raw(target.image.handle());
        (raw == image_raw).then_some(key)
    })
}

/// Writes the frame the title last drew into `png`, if it drew into one.
///
/// This is the title's own present: there is no swapchain in this path (the
/// console's `Present` is a queue method and the images are the title's), so
/// the picture is the last colour target a pass opened on, read back from the
/// device. `png` is a path, not a folder -- a later frame of the same name
/// replaces it, which is what `current.png` means.
///
/// The form is `RGBA8`, which is what `write_png` takes; a target in any
/// other format is refused by name rather than decoded as if it were pixels.
pub(crate) fn write_png(device: &Device, png: &std::path::Path) -> Result<(u32, u32), String> {
    write_png_of(device, png, None)
}

/// [`write_png`], for a caller that knows which title resource the frame is.
///
/// `shown` is the resource the title's `Present` named. The last colour
/// target a pass opened on is only a guess at it -- a title that composites
/// into one texture and presents another shows the second, and the first is
/// what the guess reads, which is a black picture of a pass that cleared and
/// nothing else. A resource the present names but no pass ever opened on has
/// no image, and then the guess is what is left.
pub(crate) fn write_png_of(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
) -> Result<(u32, u32), String> {
    // A presented resource only stands in for the frame when a pass drew into
    // it *and* it has an image here: the title presents a resource our
    // runtime never saw a pass on for its first frames, and reading that name
    // is reading nothing.
    let presented = shown.filter(|key| {
        PASSED.lock().as_ref().is_some_and(|all| all.contains(key)) && has(*key as This)
    });
    let key = presented
        .or_else(|| *LAST_COLOR.lock())
        .ok_or_else(|| "no pass has opened on a title target, so there is nothing to screenshot".to_owned())?;
    tracing::info!(
        shown = shown.map_or_else(|| "none".to_owned(), |key| format!("{key:#x}")),
        read = format_args!("{key:#x}"),
        presented = presented.is_some(),
        "a screenshot reads the frame"
    );
    let targets = TARGETS.lock();
    let target = targets
        .as_ref()
        .and_then(|all| all.get(&key))
        .ok_or_else(|| "the last colour target has no image".to_owned())?;
    let _description = target.image.description();
    // The layout the pass left it in. `read_image_rgba` assumes `GENERAL`,
    // and a barrier that claims the wrong source layout is undefined
    // behaviour, not an error -- the device is simply lost, which is what the
    // first screenshot attempt did.
    // No `vkDeviceWaitIdle` here, and that is a correction rather than an
    // optimisation: idle waits for *every* queue and every submission the
    // process has made, which the readback does not need (it submits on the
    // same queue, so the queue's own ordering already puts it after this
    // frame's work) and which changes the run being measured. Measured on this
    // tree: a 20 s soak without `--screenshot` presents 518 frames and reports
    // no lost device; the same soak with `--screenshot 3` reports 1105 failed
    // submissions from frame 3. An instrument that only sees the fault when it
    // is on is measuring its own wait.
    //
    // What still has to be waited for is the readback's own copy, and
    // `read_image_rgba_in` does that with a fence on its submission.
    // `VICTORY_READBACK_TEST=skip` answers a blank frame of the right size
    // without submitting anything: the experiment that says whether the
    // readback's own transition-copy-transition is what loses the device, when
    // the picture is a known black and the fault only appears with a capture
    // (measured: a run without `--screenshot` never reports a loss at all).
    if std::env::var_os("VICTORY_READBACK_TEST").is_some_and(|v| v == "skip") {
        let extent = target.image.extent();
        tracing::warn!(
            width = extent.width,
            height = extent.height,
            "the readback is skipped (VICTORY_READBACK_TEST=skip): the picture is a blank frame of \
             this size, and the device is not asked to copy anything"
        );
        return Ok((extent.width, extent.height));
    }
    let (width, height, rgba) = victory_vulkan::readback::read_image_rgba(device, &target.image)
        .map_err(|why| format!("read back {key:#x}: {why}"))?;
    if let Some(parent) = png.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|why| format!("cannot make {}: {why}", parent.display()))?;
    }
    // What the frame holds, counted: a picture of one flat colour and a picture
    // of a scene are both "written", and only the colours say which. Every
    // 64th pixel is sampled (an image the size of the target is not walked),
    // and the count of distinct colours plus the two most common are enough to
    // tell a clear from content.
    {
        let mut seen: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let pixels = rgba.chunks_exact(4).step_by(64);
        let mut sampled = 0u32;
        for px in pixels {
            // Keyed in RGBA order, which is how the harness prints a picture
            // (`#rrggbbaa`). `u32::from_le_bytes` would key the same bytes as
            // `#aabbggrr`, and one run reading its own log that way is enough
            // to invert red and black -- measured: a probe exporting black was
            // read as red, and a correct finding was withdrawn because of it.
            let at = u32::from_be_bytes([px[0], px[1], px[2], px[3]]);
            *seen.entry(at).or_insert(0) += 1;
            sampled += 1;
        }
        let mut counts: Vec<(u32, u32)> = seen.into_iter().collect();
        counts.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let top: Vec<String> = counts
            .iter()
            .take(3)
            .map(|(at, n)| format!("#{at:08x}x{n}"))
            .collect();
        // The first bytes as they are, not only the arithmetic that summarises
        // them: a channel order or an alpha the reader dropped is invisible in
        // "colours=1", and every conclusion drawn from a picture depends on
        // this being the target's own bytes.
        let head: Vec<String> = rgba.chunks_exact(4).take(4).map(|p| format!("{p:02x?}")).collect();
        tracing::info!(
            key = format_args!("{key:#x}"),
            width,
            height,
            colours = counts.len(),
            sampled,
            top = ?top,
            head = ?head,
            "the frame read back"
        );
    }
    std::fs::write(png, victory_vulkan::png::rgba_png(width, height, &rgba))
        .map_err(|why| format!("cannot write {}: {why}", png.display()))?;
    Ok((width, height))
}

/// The area of the last pass a title target opened, `(width, height)`.
///
/// A draw into a zero-area pass covers nothing, and that looks exactly like a
/// draw whose shader writes nothing -- so the number is worth a line at the
/// draw.
pub(crate) fn last_pass_area() -> Option<(u32, u32)> {
    let key = (*LAST_COLOR.lock())?;
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    let extent = target.image.extent();
    Some((extent.width, extent.height))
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
        return Some((target.view.raw(), false));
    }
    let (ptr, desc) = crate::resource::texture_memory(resource)?;
    if ptr.is_null() {
        return None;
    }
    let _texture = crate::counters::time(crate::counters::Stage::Texture);
    image(device, resource, &desc)?;
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    let img_desc = target.image.description();
    let needed = victory_vulkan::upload::byte_size(img_desc.format, img_desc.width, img_desc.height)?;
    // The driver reads `needed` bytes from `ptr` on the host, so a texture
    // whose memory is not readable that far faults inside the driver
    // (libnvidia-glcore), where our handler cannot name it. Such a texture is
    // one the title never touches from the CPU (a GPU-only target): it gets
    // a zeroed image, so its view still exists for the draws that sample it.
    let end = crate::resource::readable_end(ptr as u64);
    let readable = end.is_some_and(|end| (ptr as u64).saturating_add(needed) <= end);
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
        crate::counters::memory::read(crate::counters::memory::Reader::Upload, ptr as u64, needed);
    }
    let bytes = detiled.as_deref().unwrap_or(bytes);
    let uploading = crate::counters::time(crate::counters::Stage::Upload);
    let sent = victory_vulkan::upload::upload(device, &target.image, bytes);
    uploading.done();
    if let Err(why) = sent {
        tracing::warn!(resource = format_args!("{key:#x}"), %why, "hostImageCopy texture upload failed");
        return None;
    }
    crate::counters::memory::texture_made(ptr as u64, span(&desc, needed));
    uploaded(key, ptr as u64, span(&desc, needed), &desc);
    Some((target.view.raw(), true))
}

/// Returns `(view_raw, true)` for a `View::Placed` 2D texture at `addr`,
/// creating its Vulkan image and uploading mip-0 texels via Vulkan 1.4
/// `hostImageCopy` on first use.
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
        tracing::warn!(addr = format_args!("{addr:#x}"), %why, "hostImageCopy placed texture upload failed");
        return None;
    }
    crate::counters::memory::texture_made(addr, span(desc, needed));
    uploaded(key, addr, span(desc, needed), desc);
    Some((target.view.raw(), true))
}

/// The handles a rendering pass names for `resource`, with its format and
/// size: `(image, view, format, width, height)`, all of them numbers so this
/// crate keeps its distance from `ash`.
pub(crate) fn handles(resource: This) -> Option<(u64, u64, i32, u32, u32)> {
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&(resource as usize))?;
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
    // SAFETY: the caller vouches for `mip0`.
    Some(unsafe { victory_vulkan::upload::refresh_region(device, &target.image, mip0, rect) })
}

/// `VICTORY_TEXTURE_DUMP=<resource hex>:<dir>`: once that texture is bound,
/// writes its mip 0 memory to `<dir>/<n>.bin` every 3 s (a probe).
pub(crate) fn probe_dump(resource: usize) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static STARTED: AtomicBool = AtomicBool::new(false);
    let Ok(spec) = std::env::var("VICTORY_TEXTURE_DUMP") else {
        return;
    };
    let Some((which, dir)) = spec.split_once(':') else {
        return;
    };
    let a8 = crate::resource::texture_memory(resource as This)
        .and_then(|(_, d)| d.vulkan_image().ok())
        .is_some_and(|i| format!("{:?}", i.format) == "A8_UNORM");
    // "ramp": every 256x1 and 2x2 float texture, each in its own file (`<dir>/<resource>-<n>.bin`).
    let ramp = which == "ramp"
        && crate::resource::texture_memory(resource as This)
            .and_then(|(_, d)| d.vulkan_image().ok())
            .is_some_and(|i| (i.width == 256 && i.height == 1 || i.width == 2 && i.height == 2) && format!("{:?}", i.format) == "R32G32B32A32_SFLOAT");
    let named = usize::from_str_radix(which.trim_start_matches("0x"), 16).ok() == Some(resource);
    if !(named || ramp || (which == "a8" && a8)) || (!ramp && STARTED.swap(true, Relaxed)) {
        return;
    }
    let dir = dir.to_owned();
    std::thread::spawn(move || {
        for n in 0.. {
            let Some((ptr, desc)) = crate::resource::texture_memory(resource as This) else {
                return;
            };
            let Ok(image) = desc.vulkan_image() else {
                return;
            };
            let Some(needed) =
                victory_vulkan::upload::byte_size(image.format, image.width, image.height)
            else {
                return;
            };
            // SAFETY: a probe on a texture this backend already uploaded whole.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, needed as usize) };
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(format!("{dir}/{}{n:04}.bin", if ramp { format!("{resource:x}-") } else { String::new() }), bytes);
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
    });
}


/// Whether the image kept for `resource` was made from title memory (a
/// sampled bind did): its content is a copy of what the memory held, not what
/// the GPU drew.
#[cfg(not(windows))]
pub(crate) fn made_from_memory(resource: This) -> bool {
    UPLOADED.lock().as_ref().is_some_and(|set| set.contains(&(resource as usize)))
}
