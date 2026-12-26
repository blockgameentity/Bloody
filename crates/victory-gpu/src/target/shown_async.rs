//! A screenshot / pass-target readback split in two: [`begin_png`] records and submits the
//! copy (bounded: a few ms for the queue lock, no GPU wait), [`PendingPng::finish`] reads
//! it back once the GPU has passed it, on whatever thread the caller chooses.
//!
//! The old path took `SUBMITTING` and ran `vkQueueWaitIdle` under it on the title's present
//! thread. In `target/loop/b17/1-vram_pool-0` that wait never returned after
//! `a screenshot reads the frame 0x2003d852000` (08:13:09.65), and 30 s later the title's hang
//! watchdog fired (`+0x23cf683`). Nothing here waits for the GPU on the submitting thread.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use victory_vulkan::device::Device;
use victory_vulkan::image::Image;
use victory_vulkan::readback::FloatStats;
use victory_vulkan::readback_async::Pending;

use super::shown::{RgbaSummary, resolve_target_key, sub_of, summarize_rgba_with_format};
use super::TARGETS;

/// How long a dump may wait for the queue lock on the title's thread before it gives up.
pub(crate) const LOCK_BUDGET: Duration = Duration::from_millis(5);

/// [`LOCK_BUDGET`], or long enough not to miss the frame when the title's clock is locked and held (`VICTORY_FRAME_CLOCK`).
fn lock_budget() -> Duration {
    if victory_core::world_clock::locked() { Duration::from_millis(500) } else { LOCK_BUDGET }
}

/// How long a worker waits for the copy before it leaks the staging memory and gives up.
const COPY_CEILING: Duration = Duration::from_secs(10);

/// A submitted readback of one target, not yet read.
pub(crate) struct PendingPng {
    key: usize,
    png: std::path::PathBuf,
    /// Keeps the image alive until the copy has run.
    _image: Arc<Image>,
    format: ash::vk::Format,
    format_bits: i32,
    grid: Option<(u32, u32)>,
    copy: Option<(Option<Pending>, u32, u32)>,
    /// The host bytes of the copy's buffer, booked under `VICTORY_DUMP_MEM_MIB` until it is read and freed.
    _mem: Option<crate::dump_mem::Reservation>,
}

/// What a refused dump buffer says (a dump over its host budget is skipped, not queued).
pub(crate) const BUDGET_REFUSED: &str = "dump budget";

/// The bytes of the host buffer a dump of target `key` needs, if it has an image.
pub(crate) fn dump_bytes(key: usize) -> Option<u64> {
    let key = resolve_target_key(Some(key), false).ok()?.0;
    TARGETS.with_ref(key, |t| victory_vulkan::readback::rgba_plan(&t.image).ok().map(|p| p.size)).flatten()
}

/// Runs `f` under [`crate::record::SUBMITTING`], or answers `None` if it is not free within
/// `budget` (the title's own submitter is busy: skip the dump instead of queueing behind it).
pub(crate) fn with_submitting_bounded<R>(budget: Duration, f: impl FnOnce() -> R) -> Option<R> {
    let guard = crate::record::SUBMITTING.try_lock_for(budget)?;
    let out = f();
    drop(guard);
    Some(out)
}

/// Records and submits the readback of the target; never waits for the GPU.
pub(crate) fn begin_png(
    device: &Device,
    png: &std::path::Path,
    shown: Option<usize>,
    allow_fallback: bool,
) -> Result<PendingPng, String> {
    let (key, was_presented) = resolve_target_key(shown, allow_fallback)?;
    // An exact offscreen read also resolves to the requested key. It says
    // nothing about which resource the swapchain presented.
    if allow_fallback {
        tracing::info!(
            shown = shown.map_or_else(|| "none".to_owned(), |key| format!("{key:#x}")),
            read = format_args!("{key:#x}"),
            presented = was_presented,
            "a screenshot reads the frame"
        );
    }
    // Clone the `Arc<Image>` from its shard and drop the lock at once: uploads and retirements must not stall.
    let image = TARGETS
        .with_ref(key, |target| Arc::clone(&target.image))
        .ok_or_else(|| "the last colour target has no image".to_owned())?;
    let format_bits = image.format_bits();
    let format = image.format();
    // A dump (not a screenshot, which is the run's verdict) holds its host buffer under the dump budget.
    let mem = if allow_fallback {
        None
    } else {
        let size = victory_vulkan::readback::rgba_plan(&image).map_or(0, |p| p.size);
        Some(crate::dump_mem::host().reserve(size).map_err(|why| format!("read back {key:#x}: {BUDGET_REFUSED}: {why}"))?)
    };
    let skip = std::env::var_os("VICTORY_READBACK_TEST").is_some_and(|v| v == "skip");
    let mut out = PendingPng { key, png: png.to_owned(), _image: Arc::clone(&image), format, format_bits, grid: None, copy: None, _mem: mem };
    if skip {
        let e = image.extent();
        tracing::warn!(width = e.width, height = e.height, "the readback is skipped (VICTORY_READBACK_TEST=skip): a blank frame");
        out.copy = Some((None, e.width, e.height));
        return Ok(out);
    }
    let (mip, layer) = sub_of(key);
    // The layout lookup and the copy's submission must not interleave with `execute_streams`.
    let submitted = with_submitting_bounded(lock_budget(), || {
        victory_vulkan::readback::with_subresource(mip, layer, || {
            let current = victory_vulkan::target_layout::get(image.handle());
            if current == ash::vk::ImageLayout::UNDEFINED {
                return Err("target layout is still UNDEFINED (not yet rendered)".to_owned());
            }
            victory_vulkan::readback::begin_rgba(device, &image, current)
        })
    })
    .ok_or_else(|| format!("read back {key:#x}: the submit lock was busy for {:?}, dump skipped", lock_budget()))?;
    let (pending, plan) = submitted.map_err(|why| format!("read back {key:#x}: {why}"))?;
    if !allow_fallback && victory_vulkan::readback_grid::enabled() {
        out.grid = Some((plan.width, plan.height));
    }
    out.copy = Some((Some(pending), plan.width, plan.height));
    Ok(out)
}


impl PendingPng {

    /// Waits (polling) for the copy, then decodes, summarises and writes the PNG.
    /// Call off the title's threads, or with a copy known to be [`ready`](Self::ready).
    pub(crate) fn finish(self) -> Result<RgbaSummary, String> {
        self.write_png(false)
    }

    /// The window presents RGB opaquely. Alpha in the game's final target is
    /// still useful in the corresponding raw pass dump.
    pub(crate) fn finish_presented(self) -> Result<RgbaSummary, String> {
        self.write_png(true)
    }

    /// Writes the picture as shown, at half the size, and nothing else (`VICTORY_SHOTS`).
    pub(crate) fn finish_half(mut self) -> Result<(), String> {
        let (pending, width, height) = self.copy.take().ok_or("readback already finished")?;
        let copied = pending.ok_or("the readback is skipped")?.wait_bounded(COPY_CEILING).map_err(|why| why.to_string())?;
        let (rgba, _) = victory_vulkan::readback::decode_copied(self.format, copied)?;
        let _ = victory_vulkan::readback_grid::take();
        let (w, h, half) = half_size(width as usize, height as usize, &rgba);
        std::fs::write(&self.png, victory_vulkan::png::rgb_png(w as u32, h as u32, &half)).map_err(|why| format!("cannot write {}: {why}", self.png.display()))
    }

    fn write_png(mut self, presented: bool) -> Result<RgbaSummary, String> {
        let key = self.key;
        let (pending, width, height) = self.copy.take().ok_or("readback already finished")?;
        let copied = match pending {
            Some(p) => p.wait_bounded(COPY_CEILING).map_err(|why| format!("read back {key:#x}: {why}"))?,
            None => Vec::new(),
        };
        if let Some((w, h)) = self.grid {
            victory_vulkan::readback_grid::request(w, h);
        }
        let (mut rgba, float_stats) = if copied.is_empty() {
            (vec![0u8; width as usize * height as usize * 4], FloatStats::default())
        } else {
            victory_vulkan::readback::decode_copied(self.format, copied)?
        };
        let cells = victory_vulkan::readback_grid::take();
        if let Some(parent) = self.png.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|why| format!("cannot make {}: {why}", parent.display()))?;
        }
        log_colours(key, width, height, &rgba);
        let summary = summarize_rgba_with_format(width, height, self.format_bits, &rgba, float_stats);
        if presented {
            opaque_rgb(&mut rgba);
        }
        std::fs::write(&self.png, victory_vulkan::png::rgba_png(width, height, &rgba))
            .map_err(|why| format!("cannot write {}: {why}", self.png.display()))?;
        if let Some(grid) = cells {
            let _ = std::fs::write(self.png.with_extension("cells.txt"), grid.report());
        }
        Ok(summary)
    }
}

/// What the frame holds, counted: every 64th pixel sampled, distinct colours and the top three.
fn log_colours(key: usize, width: u32, height: u32, rgba: &[u8]) {
    let mut seen: HashMap<u32, u32> = HashMap::new();
    let mut sampled = 0u32;
    for px in rgba.chunks_exact(4).step_by(64) {
        // Keyed in RGBA order (`#rrggbbaa`), the order the harness prints a picture in.
        *seen.entry(u32::from_be_bytes([px[0], px[1], px[2], px[3]])).or_insert(0) += 1;
        sampled += 1;
    }
    let mut counts: Vec<(u32, u32)> = seen.into_iter().collect();
    counts.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let top: Vec<String> = counts.iter().take(3).map(|(at, n)| format!("#{at:08x}x{n}")).collect();
    // The first bytes as they are: a channel order the reader dropped is invisible in "colours=1".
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


/// RGBA to RGB of half the size, each pixel the mean of four; an odd last row or column is left out.
fn half_size(width: usize, height: usize, rgba: &[u8]) -> (usize, usize, Vec<u8>) {
    let (w, h) = (width / 2, height / 2);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let (a, b) = (&rgba[2 * y * width * 4..], &rgba[(2 * y + 1) * width * 4..]);
        for x in 0..w {
            for c in 0..3 {
                let i = x * 8 + c;
                let sum = u16::from(a[i]) + u16::from(a[i + 4]) + u16::from(b[i]) + u16::from(b[i + 4]);
                out.push(((sum + 2) / 4) as u8);
            }
        }
    }
    (w, h, out)
}

#[test]
fn half_a_picture_is_the_mean_of_four_pixels_without_alpha() {
    // 3x2: the third column has no partner.
    let row = |v: [u8; 3]| v.into_iter().flat_map(|v| [v, 0, 255 - v, 9]).collect::<Vec<u8>>();
    let rgba = [row([10, 20, 99]), row([30, 40, 99])].concat();
    assert_eq!(half_size(3, 2, &rgba), (1, 1, vec![25, 0, 230]));
}

fn opaque_rgb(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
}

#[test]
fn presentation_ignores_alpha_without_premultiplying_rgb() {
    let mut pixels = [0, 0, 0, 0, 137, 33, 1, 9, 0, 0, 230, 255];
    opaque_rgb(&mut pixels);
    assert_eq!(pixels, [0, 0, 0, 255, 137, 33, 1, 255, 0, 0, 230, 255]);
}
