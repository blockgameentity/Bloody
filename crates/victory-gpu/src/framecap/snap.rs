//! Reading image contents out of the running title: before the captured frame
//! (render targets and UAVs, the history a frame loads) and after it (the
//! textures it samples).

use std::collections::HashMap;

/// Contents read at one moment: image raw -> (layout raw, bytes).
#[derive(Default)]
pub(crate) struct Contents {
    pub images: HashMap<u64, (i32, Vec<u8>)>,
    /// `(image raw, why)` for images that could not be read.
    pub refused: Vec<(u64, String)>,
    pub bytes: u64,
}

/// How many frames back "recently used" reaches (`VICTORY_CAPTURE_RECENT_FRAMES`, default 2).
pub(crate) fn recent_frames() -> u64 {
    std::env::var("VICTORY_CAPTURE_RECENT_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
}

/// Waits until the queues have run everything issued so far.
fn quiesce(shared: &crate::record::Shared) {
    let v = shared.lock().last_issued();
    if let Err(e) = shared.lock().wait(v) {
        tracing::warn!(%e, "capture: waiting for the graphics queue failed");
    }
    if let Some(c) = shared.lock_compute() {
        let v = c.last_issued();
        if let Err(e) = c.wait(v) {
            tracing::warn!(%e, "capture: waiting for the compute queue failed");
        }
    }
}

/// Reads the candidates `pick` selects, within `budget` raw bytes. The title's
/// submissions are held off while it reads.
pub(crate) fn read(
    min_frame: u64,
    budget: u64,
    pick: impl Fn(&crate::target::Candidate) -> bool,
) -> Contents {
    let mut out = Contents::default();
    let Some(shared) = crate::record::shared_if_open() else { return out };
    let _g = crate::record::SUBMITTING.lock();
    let _c = crate::record::COMPUTE_SUBMITTING.lock();
    quiesce(shared);
    let mut chosen: Vec<crate::target::Candidate> =
        crate::target::candidates(min_frame).into_iter().filter(|c| pick(c)).collect();
    chosen.sort_by_key(|c| c.raw);
    // Whole images are taken in address order until the budget is spent.
    let mut left = budget;
    let mut take = Vec::new();
    for c in chosen {
        let need = victory_vulkan::capture::readback::layout_of(&c.image).1;
        if need > left {
            out.refused.push((c.raw, format!("{} MiB did not fit the capture bound", need >> 20)));
            continue;
        }
        left -= need;
        take.push(c);
    }
    let layouts: Vec<i32> = take.iter().map(|c| victory_vulkan::capture::readback::tracked_layout(&c.image)).collect();
    let pairs: Vec<(&victory_vulkan::image::Image, i32)> =
        take.iter().zip(&layouts).map(|(c, l)| (&*c.image, *l)).collect();
    for ((c, layout), res) in take.iter().zip(&layouts).zip(victory_vulkan::capture::readback::read_images_raw(shared.device(), &pairs)) {
        match res {
            Ok(bytes) if bytes.is_empty() => {} // never written: nothing to keep
            Ok(bytes) => {
                out.bytes += bytes.len() as u64;
                out.images.insert(c.raw, (*layout, bytes));
            }
            Err(why) => out.refused.push((c.raw, why)),
        }
    }
    out
}
