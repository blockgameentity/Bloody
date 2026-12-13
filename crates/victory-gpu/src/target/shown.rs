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
use victory_vulkan::readback::FloatStats;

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

/// The `(mip, slice)` of each resource the last pass over it drew into (absent = `(0, 0)`): what a
/// screenshot or pass dump of that resource reads back.
static SUBS: Mutex<Option<HashMap<usize, (u32, u32)>>> = Mutex::new(None);

/// [`set_last_color`], for a pass over one mip/slice of `resource` (`target::attach`).
pub(crate) fn set_last_color_sub(resource: This, sub: (u32, u32)) {
    set_last_color(resource);
    let mut subs = SUBS.lock();
    let subs = subs.get_or_insert_with(HashMap::new);
    if sub == (0, 0) {
        subs.remove(&(resource as usize));
    } else {
        subs.insert(resource as usize, sub);
    }
}

/// The subresource a readback of `key` reads.
pub(crate) fn sub_of(key: usize) -> (u32, u32) {
    SUBS.lock().as_ref().and_then(|m| m.get(&key).copied()).unwrap_or((0, 0))
}

/// Clears colour-target tracking when a resource is destroyed.
pub(super) fn forget(key: usize) {
    if let Some(subs) = SUBS.lock().as_mut() {
        subs.remove(&key);
    }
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

/// Pixel statistics across an RGBA8 readback buffer (plus optional float diagnostics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RgbaSummary {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format_bits: i32,
    pub(crate) non_zero_px: u64,
    pub(crate) nan_px: u64,
    pub(crate) inf_px: u64,
    pub(crate) neg_px: u64,
    pub(crate) min: [u8; 4],
    pub(crate) max: [u8; 4],
    pub(crate) min_luma: f32,
    pub(crate) max_luma: f32,
    /// Per-channel sums of the 8-bit values (R, G, B, A): the means of `passes.md`.
    pub(crate) sum: [u64; 4],
    /// Pixels whose alpha is non-zero (`non_zero_px` counts RGB only).
    pub(crate) alpha_px: u64,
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

    /// Mean of each 8-bit channel (R, G, B, A).
    pub(crate) fn mean(&self) -> [f64; 4] {
        let total = u64::from(self.width).saturating_mul(u64::from(self.height)).max(1) as f64;
        self.sum.map(|s| s as f64 / total)
    }

    /// Share of pixels with a non-zero alpha, in percent.
    pub(crate) fn alpha_pct(&self) -> f64 {
        let total = u64::from(self.width).saturating_mul(u64::from(self.height));
        if total == 0 { 0.0 } else { (self.alpha_px as f64 * 100.0) / total as f64 }
    }

    pub(crate) fn is_float_format(&self) -> bool {
        matches!(self.format_bits, 76 | 83 | 90 | 97 | 100 | 103 | 106 | 109 | 122)
    }
}

/// Human-readable name for common Vulkan image format codes (`vk::Format::as_raw()`).
pub(crate) fn format_name(bits: i32) -> String {
    match bits {
        37 => "R8G8B8A8_UNORM".into(),
        43 => "R8G8B8A8_SRGB".into(),
        44 => "B8G8R8A8_UNORM".into(),
        50 => "B8G8R8A8_SRGB".into(),
        64 => "A2B10G10R10_UNORM".into(),
        76 => "R16_SFLOAT".into(),
        83 => "R16G16_SFLOAT".into(),
        97 => "R16G16B16A16_SFLOAT".into(),
        100 => "R32_SFLOAT".into(),
        103 => "R32G32_SFLOAT".into(),
        109 => "R32G32B32A32_SFLOAT".into(),
        122 => "B10G11R11_UFLOAT".into(),
        126 => "D32_SFLOAT".into(),
        129 => "D24_UNORM_S8_UINT".into(),
        130 => "D32_SFLOAT_S8_UINT".into(),
        other => format!("vk:{other}"),
    }
}

/// Scans decoded RGBA `f32` quad pixels for NaN, Inf, negative channels, and
/// min/max Rec.709 luminance.
#[cfg(test)]
pub(crate) fn scan_float_rgba(rgba_f32: &[f32]) -> (u64, u64, u64, f32, f32) {
    let mut nan_px = 0u64;
    let mut inf_px = 0u64;
    let mut neg_px = 0u64;
    let mut min_luma = f32::INFINITY;
    let mut max_luma = f32::NEG_INFINITY;
    for px in rgba_f32.chunks_exact(4) {
        if px.iter().any(|v| v.is_nan()) {
            nan_px += 1;
            continue;
        }
        if px.iter().any(|v| v.is_infinite()) {
            inf_px += 1;
            continue;
        }
        if px.iter().any(|&v| v < 0.0) {
            neg_px += 1;
        }
        let luma = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
        if luma.is_finite() {
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
        }
    }
    if min_luma.is_infinite() {
        min_luma = 0.0;
        max_luma = 0.0;
    }
    (nan_px, inf_px, neg_px, min_luma, max_luma)
}

/// Summarizes non-zero RGB pixel counts, per-channel `[min..max]` bounds, and
/// normalized Rec.709 luminance range across an RGBA8 buffer without allocating.
pub(crate) fn summarize_rgba_with_format(
    width: u32,
    height: u32,
    format_bits: i32,
    rgba: &[u8],
    float_stats: FloatStats,
) -> RgbaSummary {
    let mut chunks = rgba.chunks_exact(4);
    let Some(first) = chunks.next() else {
        return RgbaSummary {
            width,
            height,
            format_bits,
            non_zero_px: 0,
            nan_px: float_stats.nan_px,
            inf_px: float_stats.inf_px,
            neg_px: float_stats.neg_px,
            min: [0; 4],
            max: [0; 4],
            min_luma: 0.0,
            max_luma: 0.0,
            sum: [0; 4],
            alpha_px: 0,
        };
    };
    let luma_of = |px: &[u8]| -> f32 {
        (0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]))
            / 255.0
    };
    let mut min = [first[0], first[1], first[2], first[3]];
    let mut max = min;
    let first_luma = luma_of(first);
    let mut min_luma = first_luma;
    let mut max_luma = first_luma;
    let mut non_zero_px = u64::from((first[0] | first[1] | first[2]) != 0);
    let mut sum = [first[0], first[1], first[2], first[3]].map(u64::from);
    let mut alpha_px = u64::from(first[3] != 0);
    for px in chunks {
        for c in 0..4 {
            min[c] = min[c].min(px[c]);
            max[c] = max[c].max(px[c]);
            sum[c] += u64::from(px[c]);
        }
        alpha_px += u64::from(px[3] != 0);
        if (px[0] | px[1] | px[2]) != 0 {
            non_zero_px += 1;
        }
        let l = luma_of(px);
        min_luma = min_luma.min(l);
        max_luma = max_luma.max(l);
    }
    RgbaSummary {
        width,
        height,
        format_bits,
        non_zero_px,
        nan_px: float_stats.nan_px,
        inf_px: float_stats.inf_px,
        neg_px: float_stats.neg_px,
        min,
        max,
        min_luma,
        max_luma,
        sum,
        alpha_px,
    }
}

#[cfg(test)]
pub(crate) fn summarize_rgba(width: u32, height: u32, rgba: &[u8]) -> RgbaSummary {
    summarize_rgba_with_format(width, height, 37, rgba, FloatStats::default())
}

/// [`write_png`], for a caller that knows which title resource the frame is.
pub(crate) fn write_png_of(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
) -> Result<(u32, u32), String> {
    write_png_summary(device, png, shown).map(|s| (s.width, s.height))
}

fn resolve_target_key(shown: Option<usize>, allow_fallback: bool) -> Result<(usize, bool), String> {
    let presented = shown.filter(|key| {
        PASSED.lock().as_ref().is_some_and(|all| all.contains(key)) && has(*key as This)
    });
    if allow_fallback {
        let key = presented.or_else(|| *LAST_COLOR.lock()).ok_or_else(|| {
            "no pass has opened on a title target, so there is nothing to screenshot".to_owned()
        })?;
        Ok((key, presented.is_some()))
    } else {
        let key = presented.ok_or_else(|| {
            "pass target is no longer live or has not opened a pass".to_owned()
        })?;
        Ok((key, true))
    }
}

/// [`write_png_of`], returning full-target pixel statistics (`RgbaSummary`) for
/// pass-target non-blank diagnostics. Falls back to `LAST_COLOR` when `shown`
/// has not yet opened a pass.
pub(crate) fn write_png_summary(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
) -> Result<RgbaSummary, String> {
    write_png_summary_inner(device, png, shown, true)
}

/// [`write_png_summary`] for an explicit offscreen pass target (`VICTORY_PASS_TARGETS=1`),
/// never falling back to `LAST_COLOR` if the target was retired.
pub(crate) fn write_pass_png_summary(
    device: &Device,
    png: &std::path::Path,
    key: usize,
) -> Result<RgbaSummary, String> {
    write_png_summary_inner(device, png, Some(key), false)
}

fn write_png_summary_inner(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
    allow_fallback: bool,
) -> Result<RgbaSummary, String> {
    let (key, was_presented) = resolve_target_key(shown, allow_fallback)?;
    tracing::info!(
        shown = shown.map_or_else(|| "none".to_owned(), |key| format!("{key:#x}")),
        read = format_args!("{key:#x}"),
        presented = was_presented,
        "a screenshot reads the frame"
    );
    // Clone the `Arc<Image>` and drop `TARGETS` immediately so texture uploads
    // and retirements do not stall behind GPU fence waits or PNG encoding.
    let image = {
        let targets = TARGETS.lock();
        let target = targets
            .as_ref()
            .and_then(|all| all.get(&key))
            .ok_or_else(|| "the last colour target has no image".to_owned())?;
        std::sync::Arc::clone(&target.image)
    };
    let format_bits = image.format_bits();
    if std::env::var_os("VICTORY_READBACK_TEST").is_some_and(|v| v == "skip") {
        let extent = image.extent();
        tracing::warn!(
            width = extent.width,
            height = extent.height,
            "the readback is skipped (VICTORY_READBACK_TEST=skip): the picture is a blank frame of \
             this size, and the device is not asked to copy anything"
        );
        return Ok(RgbaSummary {
            width: extent.width,
            height: extent.height,
            format_bits,
            non_zero_px: 0,
            nan_px: 0,
            inf_px: 0,
            neg_px: 0,
            min: [0; 4],
            max: [0; 4],
            min_luma: 0.0,
            max_luma: 0.0,
            sum: [0; 4],
            alpha_px: 0,
        });
    }
    // Serialize layout lookup and readback submission against `execute_streams`
    // so concurrent queues cannot transition the target mid-readback.
    let (width, height, rgba, float_stats) = {
        let _submitting = crate::record::SUBMITTING.lock();
        let (mip, layer) = sub_of(key);
        if !allow_fallback && victory_vulkan::readback_grid::enabled() {
            let e = image.extent();
            victory_vulkan::readback_grid::request((e.width >> mip).max(1), (e.height >> mip).max(1));
        }
        victory_vulkan::readback::with_subresource(mip, layer, || {
            victory_vulkan::readback::read_image_rgba_tracked_stats(device, &image)
        })
        .map_err(|why| format!("read back {key:#x}: {why}"))?
    };
    // Raw floats per cell of an HDR pass target: its PNG is clamped and sRGB encoded.
    let cells = victory_vulkan::readback_grid::take();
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
    if let Some(grid) = cells {
        let _ = std::fs::write(png.with_extension("cells.txt"), grid.report());
    }
    Ok(summarize_rgba_with_format(
        width,
        height,
        format_bits,
        &rgba,
        float_stats,
    ))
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
        let _serial = crate::test_serial::lock();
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
        // Alpha-blind: the 4th pixel is opaque black and counts for alpha only.
        assert_eq!(s1.alpha_px, 3);
        assert!((s1.alpha_pct() - 75.0).abs() < 1e-6);
        assert_eq!(s1.sum, [267, 50, 200, 638]);
        assert!((s1.mean()[0] - 66.75).abs() < 1e-9);
        assert!(s1.max_luma > 0.2 && s1.min_luma == 0.0);

        let f32s = [
            f32::NAN, 0.0, 0.0, 1.0,
            f32::INFINITY, 1.0, 0.0, 1.0,
            -0.5, 1.0, 0.0, 1.0,
            0.25, 0.5, 0.1, 1.0,
        ];
        let (nan_px, inf_px, neg_px, min_l, max_l) = scan_float_rgba(&f32s);
        assert_eq!((nan_px, inf_px, neg_px), (1, 1, 1));
        assert!(min_l < max_l);
    }

    #[test]
    fn resolve_target_key_never_falls_back_for_explicit_pass_targets() {
        let _serial = crate::test_serial::lock();
        let prev = *LAST_COLOR.lock();
        *LAST_COLOR.lock() = Some(0xDEAD_0001);
        let err = resolve_target_key(Some(0xBEEF_0002), false).unwrap_err();
        assert!(err.contains("no longer live"));
        assert_eq!(resolve_target_key(Some(0xBEEF_0002), true), Ok((0xDEAD_0001, false)));
        *LAST_COLOR.lock() = prev;
    }

    #[test]
    fn float_readback_stats_flow_into_rgba_summary() {
        let _serial = crate::test_serial::lock();
        // 4 RGBA32F pixels: NaN, +Inf, negative, and valid positive.
        let mut f32_bytes = Vec::new();
        for px in [
            [f32::NAN, 0.0, 0.0, 1.0],
            [f32::INFINITY, 0.5, 0.0, 1.0],
            [-0.25, 0.5, 0.1, 1.0],
            [0.5, 0.25, 0.1, 1.0],
        ] {
            for c in px {
                f32_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let (rgba, stats) =
            victory_vulkan::readback::float_rgba(ash::vk::Format::R32G32B32A32_SFLOAT, &f32_bytes);
        let s = summarize_rgba_with_format(2, 2, 109, &rgba, stats);
        assert_eq!((s.nan_px, s.inf_px, s.neg_px), (1, 1, 1));
        assert!(s.non_zero_px >= 2);

        // 3 RGBA16F pixels: qNaN (0x7e00), -Inf (0xfc00), -1.0 (0xbc00).
        let mut f16_bytes = Vec::new();
        for px in [
            [0x7e00u16, 0x0000, 0x0000, 0x3c00],
            [0xfc00, 0x3c00, 0x0000, 0x3c00],
            [0xbc00, 0x3800, 0x0000, 0x3c00],
        ] {
            for h in px {
                f16_bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        let (rgba16, stats16) =
            victory_vulkan::readback::float_rgba(ash::vk::Format::R16G16B16A16_SFLOAT, &f16_bytes);
        let s16 = summarize_rgba_with_format(3, 1, 97, &rgba16, stats16);
        assert_eq!((s16.nan_px, s16.inf_px, s16.neg_px), (1, 1, 1));
    }
}
