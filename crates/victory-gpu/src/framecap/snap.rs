//! Reading image contents out of the running title without stopping it.
//!
//! [`begin`] runs on a title thread with its submit locks held, and only
//! *enqueues* GPU copies into staging buffers (bounded by
//! `VICTORY_CAPTURE_STAGING_MIB`, default 3072; a world frame needed ~2 GiB): it never waits for the GPU. The
//! copies are ordered on the queue behind everything the title submitted before,
//! and wait on the compute queue's timeline on the GPU. [`Reading::finish`] runs
//! on the capture's own thread: it waits on the fences and reads the staging.

use std::collections::HashMap;
use std::time::Instant;

use victory_vulkan::capture::readback::{self, Enqueued};

/// Contents read at one moment: image raw -> (layout raw, bytes).
#[derive(Default)]
pub(crate) struct Contents {
    pub images: HashMap<u64, (i32, Vec<u8>)>,
    /// `(image raw, why)` for images that could not be read.
    pub refused: Vec<(u64, String)>,
}

/// Copies enqueued and not yet read.
#[derive(Default)]
pub(crate) struct Reading {
    raws: Vec<u64>,
    layouts: Vec<i32>,
    /// `(first image index, copies)` per chunk, each enqueued under its own short lock hold.
    chunks: Vec<(usize, Enqueued)>,
}

/// Microseconds the title's submit path was held off by capture work (all phases).
pub(crate) static TITLE_STALL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Images per lock hold (`VICTORY_CAPTURE_CHUNK`, default 48): the title runs between chunks.
fn chunk_images() -> usize {
    std::env::var("VICTORY_CAPTURE_CHUNK").ok().and_then(|v| v.trim().parse().ok()).filter(|n| *n > 0).unwrap_or(48)
}

/// How many frames back "recently used" reaches (`VICTORY_CAPTURE_RECENT_FRAMES`, default 2).
pub(crate) fn recent_frames() -> u64 {
    std::env::var("VICTORY_CAPTURE_RECENT_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
}

/// Staging bytes one phase may hold at once.
pub(crate) fn staging_budget() -> u64 {
    std::env::var("VICTORY_CAPTURE_STAGING_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(3072) << 20
}

/// Enqueues copies of the candidates `pick` selects, in chunks of [`chunk_images`] images. The
/// title's submissions are held off only while one chunk records and submits (the locks are
/// dropped and the thread yields between chunks, so the title's own submits interleave); the
/// summed hold is logged and added to [`TITLE_STALL_US`]. Images of different chunks are read at
/// slightly different moments: a title that rewrote an image between chunks shows the later bytes.
pub(crate) fn begin(phase: &str, min_frame: u64, pick: impl Fn(&crate::target::Candidate) -> bool) -> Reading {
    let Some(shared) = crate::record::shared_if_open() else { return Reading::default() };
    let mut chosen: Vec<crate::target::Candidate> =
        crate::target::candidates(min_frame).into_iter().filter(|c| pick(c)).collect();
    chosen.sort_by_key(|c| c.raw);
    let (mut held_total, mut wait_total, mut max_hold) = (0.0f64, 0.0f64, 0.0f64);
    let mut used = 0u64;
    let mut chunks = Vec::new();
    let mut layouts: Vec<i32> = Vec::with_capacity(chosen.len());
    let step = chunk_images();
    for (ci, group) in chosen.chunks(step).enumerate() {
        if ci > 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let waited = Instant::now();
        let _g = crate::record::SUBMITTING.lock();
        let _c = crate::record::COMPUTE_SUBMITTING.lock();
        let held = Instant::now();
        let compute_wait = shared
            .lock_compute()
            .and_then(|c| shared.wait_sem(crate::record::QueueLane::Compute, c.last_issued()));
        let ls: Vec<i32> = group.iter().map(|c| readback::tracked_layout(&c.image)).collect();
        let pairs: Vec<(&victory_vulkan::image::Image, i32)> = group.iter().zip(&ls).map(|(c, l)| (&*c.image, *l)).collect();
        let waits: Vec<_> = compute_wait.into_iter().collect();
        let enq = readback::enqueue(shared.device(), &pairs, staging_budget().saturating_sub(used), &waits);
        used += enq.staging;
        let ms = held.elapsed().as_secs_f64() * 1e3;
        held_total += ms;
        max_hold = max_hold.max(ms);
        wait_total += (held - waited).as_secs_f64() * 1e3;
        layouts.extend(ls);
        chunks.push((ci * step, enq));
    }
    TITLE_STALL_US.fetch_add((held_total * 1e3) as u64, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        phase,
        images = chosen.len(),
        chunks = chunks.len(),
        batches = chunks.iter().map(|c| c.1.pending.len()).sum::<usize>(),
        staging_mib = used >> 20,
        lock_wait_ms = wait_total,
        lock_held_ms = held_total,
        longest_hold_ms = max_hold,
        "VICTORY_CAPTURE: title-visible stall (submit locks held, summed over chunks)"
    );
    Reading { raws: chosen.iter().map(|c| c.raw).collect(), layouts, chunks }
}

impl Reading {
    /// The images these copies are of.
    pub(crate) fn raws(&self) -> impl Iterator<Item = u64> + '_ {
        self.raws.iter().copied()
    }

    /// Waits for the copies and reads them (the capture thread's work).
    pub(crate) fn finish(self) -> Contents {
        let Reading { raws, layouts, chunks } = self;
        let mut out = Contents::default();
        let mut answers = Vec::new();
        for (base, enq) in chunks {
            answers.extend(enq.immediate.into_iter().map(|(i, r)| (base + i, r)));
            for p in enq.pending {
                answers.extend(p.finish().into_iter().map(|(i, r)| (base + i, r)));
            }
        }
        for (i, res) in answers {
            match res {
                Ok(bytes) if bytes.is_empty() => {} // never written: nothing to keep
                Ok(bytes) => {
                    out.images.insert(raws[i], (layouts[i], bytes));
                }
                Err(why) => out.refused.push((raws[i], why)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn chunks_cover_every_image_once() {
        let chosen: Vec<u64> = (0..130).collect();
        let seen: Vec<u64> = chosen.chunks(48).enumerate().flat_map(|(ci, g)| g.iter().enumerate().map(move |(i, v)| { assert_eq!(*v, (ci * 48 + i) as u64); *v })).collect();
        assert_eq!(seen, chosen);
    }
}
