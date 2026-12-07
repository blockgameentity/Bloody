//! The frame a title's `Present` shows, as a window or screenshot wants it.
//!
//! The console's `Present` is a queue method and the images are the title's,
//! so a window has nothing to swap: it takes the shown target's raw handles and
//! blits them. Which target that is follows the same rule a screenshot uses
//! ([`write_png_of`]): the resource the present named when a pass drew into it
//! and it has an image, else the last colour target a pass opened on.

use std::collections::{HashMap, HashSet};

use parking_lot::Mutex;
use victory_vulkan::device::Device;
use victory_vulkan::presenter::Source;

use super::{TARGETS, This, has};

/// The colour target the title last opened a pass on: what a `Present`
/// shows.
static LAST_COLOR: Mutex<Option<usize>> = Mutex::new(None);

/// Every resource a rendering pass has opened on.
///
/// A screenshot asks one question a run cannot answer from a frame count:
/// was the texture the title presented one a pass ever drew into? The
/// presented resource and the last colour target are different resources in
/// a title that composites into one texture and presents another, and a
/// picture of the first is a clear and nothing else.
static PASSED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Remembers `resource` as the frame's colour target, called when a pass
/// opens on it.
pub(crate) fn set_last_color(resource: This) {
    let key = resource as usize;
    if key != 0 {
        *LAST_COLOR.lock() = Some(key);
        PASSED.lock().get_or_insert_with(HashSet::new).insert(key);
    }
}

/// Clears colour-target tracking when a resource is destroyed.
pub(super) fn forget(key: usize) {
    if let Some(passed) = PASSED.lock().as_mut() {
        passed.remove(&key);
    }
    let mut last = LAST_COLOR.lock();
    if *last == Some(key) {
        *last = None;
    }
}

/// The image to show for a present that named `shown`, or `None` before any
/// pass has drawn.
///
/// Only raw handles leave: the image stays the title's, and the caller uses it
/// within the present call that asked, on the title's own thread.
pub(crate) fn source(shown: Option<usize>) -> Option<Source> {
    let named = shown.filter(|key| {
        PASSED.lock().as_ref().is_some_and(|all| all.contains(key)) && has(*key as This)
    });
    let key = named.or_else(|| *LAST_COLOR.lock())?;
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    let image = target.image.handle();
    Some(Source {
        image,
        format: target.image.format(),
        extent: target.image.extent(),
        layout: victory_vulkan::target_layout::get(image),
    })
}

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

/// Pixel statistics across an RGBA8 readback buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RgbaSummary {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) non_zero_px: u64,
    pub(crate) min: [u8; 4],
    pub(crate) max: [u8; 4],
}

impl RgbaSummary {
    pub(crate) fn non_zero_pct(&self) -> f64 {
        let total = u64::from(self.width).saturating_mul(u64::from(self.height));
        if total == 0 {
            0.0
        } else {
            (self.non_zero_px as f64 * 100.0) / total as f64
        }
    }
}

/// Summarizes non-zero RGB pixel counts and per-channel `[min..max]` bounds
/// across an RGBA8 buffer without allocating.
pub(crate) fn summarize_rgba(width: u32, height: u32, rgba: &[u8]) -> RgbaSummary {
    let mut chunks = rgba.chunks_exact(4);
    let Some(first) = chunks.next() else {
        return RgbaSummary {
            width,
            height,
            non_zero_px: 0,
            min: [0; 4],
            max: [0; 4],
        };
    };
    let mut min = [first[0], first[1], first[2], first[3]];
    let mut max = min;
    let mut non_zero_px = u64::from((first[0] | first[1] | first[2]) != 0);
    for px in chunks {
        for c in 0..4 {
            min[c] = min[c].min(px[c]);
            max[c] = max[c].max(px[c]);
        }
        if (px[0] | px[1] | px[2]) != 0 {
            non_zero_px += 1;
        }
    }
    RgbaSummary {
        width,
        height,
        non_zero_px,
        min,
        max,
    }
}

/// [`write_png`], for a caller that knows which title resource the frame is.
pub(crate) fn write_png_of(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
) -> Result<(u32, u32), String> {
    write_png_summary(device, png, shown).map(|s| (s.width, s.height))
}

/// [`write_png_of`], returning full-target pixel statistics (`RgbaSummary`) for
/// pass-target non-blank diagnostics.
pub(crate) fn write_png_summary(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
) -> Result<RgbaSummary, String> {
    // A presented resource only stands in for the frame when a pass drew into
    // it *and* it has an image here: the title presents a resource our
    // runtime never saw a pass on for its first frames, and reading that name
    // is reading nothing.
    let presented = shown.filter(|key| {
        PASSED.lock().as_ref().is_some_and(|all| all.contains(key)) && has(*key as This)
    });
    let key = presented.or_else(|| *LAST_COLOR.lock()).ok_or_else(|| {
        "no pass has opened on a title target, so there is nothing to screenshot".to_owned()
    })?;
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
        return Ok(RgbaSummary {
            width: extent.width,
            height: extent.height,
            non_zero_px: 0,
            min: [0; 4],
            max: [0; 4],
        });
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
        let mut seen: HashMap<u32, u32> = HashMap::new();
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
        let head: Vec<String> = rgba
            .chunks_exact(4)
            .take(4)
            .map(|p| format!("{p:02x?}"))
            .collect();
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
    Ok(summarize_rgba(width, height, &rgba))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_rgba_tracks_nonzero_rgb_and_channel_bounds() {
        let cleared = [0, 0, 0, 255, 0, 0, 0, 255];
        let s0 = summarize_rgba(2, 1, &cleared);
        assert_eq!(s0.non_zero_px, 0);
        assert_eq!(s0.min, [0, 0, 0, 255]);
        assert_eq!(s0.max, [0, 0, 0, 255]);
        assert_eq!(s0.non_zero_pct(), 0.0);

        let mixed = [0, 0, 0, 0, 12, 40, 200, 128, 255, 10, 0, 255, 0, 0, 0, 255];
        let s1 = summarize_rgba(2, 2, &mixed);
        assert_eq!(s1.non_zero_px, 2);
        assert_eq!(s1.min, [0, 0, 0, 0]);
        assert_eq!(s1.max, [255, 40, 200, 255]);
        assert!((s1.non_zero_pct() - 50.0).abs() < 1e-6);
    }
}
