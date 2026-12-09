//! Reading image contents out of the running title without stopping it.
//!
//! [`begin`] runs on a title thread with its submit locks held, and only
//! *enqueues* GPU copies into staging buffers (bounded by
//! `VICTORY_CAPTURE_STAGING_MIB`, default 2048): it never waits for the GPU. The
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
    enq: Enqueued,
}

/// How many frames back "recently used" reaches (`VICTORY_CAPTURE_RECENT_FRAMES`, default 2).
pub(crate) fn recent_frames() -> u64 {
    std::env::var("VICTORY_CAPTURE_RECENT_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
}

/// Staging bytes one phase may hold at once.
pub(crate) fn staging_budget() -> u64 {
    std::env::var("VICTORY_CAPTURE_STAGING_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2048) << 20
}

/// Enqueues copies of the candidates `pick` selects. The title's submissions
/// are held off only while this records and submits; the time is logged.
pub(crate) fn begin(phase: &str, min_frame: u64, pick: impl Fn(&crate::target::Candidate) -> bool) -> Reading {
    let Some(shared) = crate::record::shared_if_open() else { return Reading::default() };
    let mut chosen: Vec<crate::target::Candidate> =
        crate::target::candidates(min_frame).into_iter().filter(|c| pick(c)).collect();
    chosen.sort_by_key(|c| c.raw);
    let waited = Instant::now();
    let _g = crate::record::SUBMITTING.lock();
    let _c = crate::record::COMPUTE_SUBMITTING.lock();
    let held = Instant::now();
    let compute_wait = shared
        .lock_compute()
        .and_then(|c| shared.wait_sem(crate::record::QueueLane::Compute, c.last_issued()));
    let layouts: Vec<i32> = chosen.iter().map(|c| readback::tracked_layout(&c.image)).collect();
    let pairs: Vec<(&victory_vulkan::image::Image, i32)> = chosen.iter().zip(&layouts).map(|(c, l)| (&*c.image, *l)).collect();
    let waits: Vec<_> = compute_wait.into_iter().collect();
    let enq = readback::enqueue(shared.device(), &pairs, staging_budget(), &waits);
    let held_ms = held.elapsed().as_secs_f64() * 1e3;
    tracing::info!(
        phase,
        images = chosen.len(),
        batches = enq.pending.len(),
        staging_mib = enq.staging >> 20,
        lock_wait_ms = (held - waited).as_secs_f64() * 1e3,
        lock_held_ms = held_ms,
        "VICTORY_CAPTURE: title-visible stall (submit locks held)"
    );
    Reading { raws: chosen.iter().map(|c| c.raw).collect(), layouts, enq }
}

impl Reading {
    /// The images these copies are of.
    pub(crate) fn raws(&self) -> impl Iterator<Item = u64> + '_ {
        self.raws.iter().copied()
    }

    /// Waits for the copies and reads them (the capture thread's work).
    pub(crate) fn finish(self) -> Contents {
        let Reading { raws, layouts, enq } = self;
        let mut out = Contents::default();
        let mut answers = enq.immediate;
        for p in enq.pending {
            answers.extend(p.finish());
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
