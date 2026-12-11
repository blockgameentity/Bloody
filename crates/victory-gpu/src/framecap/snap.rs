//! Reading image contents out of the running title without stopping it.
//!
//! [`begin`] runs on a title thread and *enqueues* GPU copies into staging buffers in chunks, each
//! under its own short hold of the submit locks (ordered on the queue behind everything the title
//! submitted before). A `capture-drain` thread waits on each batch's fence, moves the bytes to a
//! disk [`Spill`](super::spill::Spill) and frees the staging; `begin` waits between chunks (locks
//! free) while more than `VICTORY_CAPTURE_STAGING_MIB` (default: half of `VICTORY_CAPTURE_RAM_MIB`,
//! 512) is in flight. So the capture's RAM is bounded and the image data is bounded by disk.


use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use victory_vulkan::capture::readback::{self, Enqueued};

use super::spill::{self, Spill};

/// Copies enqueued whose bytes a drain thread moves to the [`Spill`] as the GPU finishes them.
#[derive(Default)]
pub(crate) struct Reading {
    raws: Vec<u64>,
    spill: Option<Arc<Spill>>,
    drain: Option<std::thread::JoinHandle<()>>,
}

/// Microseconds the title's submit path was held off by capture work (all phases).
pub(crate) static TITLE_STALL_US: AtomicU64 = AtomicU64::new(0);

/// Images per lock hold (`VICTORY_CAPTURE_CHUNK`, default 48): the title runs between chunks.
fn chunk_images() -> usize {
    std::env::var("VICTORY_CAPTURE_CHUNK").ok().and_then(|v| v.trim().parse().ok()).filter(|n| *n > 0).unwrap_or(48)
}

/// How many frames back "recently used" reaches (`VICTORY_CAPTURE_RECENT_FRAMES`, default 2).
pub(crate) fn recent_frames() -> u64 {
    std::env::var("VICTORY_CAPTURE_RECENT_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
}

/// Staging bytes in flight at once: what the capture holds of the GPU's copies at any moment. The
/// total is bounded by the disk, not by this (`VICTORY_CAPTURE_STAGING_MIB` overrides, else the RAM budget / 2).
pub(crate) fn staging_budget() -> u64 {
    std::env::var("VICTORY_CAPTURE_STAGING_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(spill::ram_budget() / 2, |m| m << 20)
}

/// Splits `sizes` (staging bytes per image) into runs of at most `step` images and `limit` bytes
/// (an image bigger than `limit` is a run of its own).
pub(crate) fn runs(sizes: &[u64], step: usize, limit: u64) -> Vec<std::ops::Range<usize>> {
    let (mut out, mut start, mut sum) = (Vec::new(), 0usize, 0u64);
    for (i, s) in sizes.iter().enumerate() {
        if i > start && (i - start >= step || sum + s > limit) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum += s;
    }
    if start < sizes.len() {
        out.push(start..sizes.len());
    }
    out
}

type Msg = (Vec<u64>, Vec<i32>, Enqueued);

/// Waits for each chunk's copies, moves the bytes to the spill and frees the staging.
fn drain(rx: std::sync::mpsc::Receiver<Msg>, spill: Arc<Spill>, inflight: Arc<AtomicU64>) {
    for (raws, layouts, enq) in rx {
        for (i, r) in enq.immediate {
            match r {
                Ok(b) if b.is_empty() => {} // never written: nothing to keep
                Ok(b) => spill.put_image(raws[i], layouts[i], &b),
                Err(why) => spill.refuse(raws[i], why),
            }
        }
        for p in enq.pending {
            let held = p.staging_bytes();
            p.finish_each(|i, r| match r {
                Ok(b) if b.is_empty() => {}
                Ok(b) => spill.put_image(raws[i], layouts[i], &b),
                Err(why) => spill.refuse(raws[i], why),
            });
            inflight.fetch_sub(held, Ordering::AcqRel);
        }
    }
}

/// Enqueues copies of the candidates `pick` selects, in chunks of at most [`chunk_images`] images
/// and half the staging budget. The title's submissions are held off only while one chunk records
/// and submits (the locks are dropped between chunks, and a chunk waits there, locks free, until
/// the drain thread has freed enough staging: at most [`staging_budget`] bytes are ever in flight,
/// the rest of the contents go to `spill`). The summed hold is logged and added to
/// [`TITLE_STALL_US`]. Images of different chunks are read at slightly different moments.
pub(crate) fn begin(phase: &str, min_frame: u64, spill: Arc<Spill>, pick: impl Fn(&crate::target::Candidate) -> bool) -> Reading {
    let Some(shared) = crate::record::shared_if_open() else { return Reading::default() };
    let mut chosen: Vec<crate::target::Candidate> =
        crate::target::candidates(min_frame).into_iter().filter(|c| pick(c)).collect();
    chosen.sort_by_key(|c| c.raw);
    let (mut held_total, mut wait_total, mut max_hold, mut stalled) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let budget = staging_budget();
    let sizes: Vec<u64> = chosen.iter().map(|c| readback::layout_of(&c.image).1).collect();
    let inflight = Arc::new(AtomicU64::new(0));
    let (tx, rx) = std::sync::mpsc::channel::<Msg>();
    let drain_handle = {
        let (spill, inflight) = (spill.clone(), inflight.clone());
        std::thread::Builder::new().name("capture-drain".into()).spawn(move || drain(rx, spill, inflight)).ok()
    };
    let mut total = 0u64;
    let mut batches = 0usize;
    let mut chunks = 0usize;
    for (ci, run) in runs(&sizes, chunk_images(), budget / 2).into_iter().enumerate() {
        let need: u64 = sizes[run.clone()].iter().sum();
        let waited_for_gpu = Instant::now();
        while inflight.load(Ordering::Acquire) > 0
            && inflight.load(Ordering::Acquire) + need > budget
            && waited_for_gpu.elapsed() < Duration::from_secs(120)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        stalled += waited_for_gpu.elapsed().as_secs_f64() * 1e3;
        if ci > 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
        let group = &chosen[run];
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
        let enq = readback::enqueue(shared.device(), &pairs, budget, &waits);
        let staged: u64 = enq.pending.iter().map(|p| p.staging_bytes()).sum();
        inflight.fetch_add(staged, Ordering::AcqRel);
        total += staged;
        batches += enq.pending.len();
        chunks += 1;
        let ms = held.elapsed().as_secs_f64() * 1e3;
        held_total += ms;
        max_hold = max_hold.max(ms);
        wait_total += (held - waited).as_secs_f64() * 1e3;
        let _ = tx.send((group.iter().map(|c| c.raw).collect(), ls, enq));
    }
    drop(tx);
    TITLE_STALL_US.fetch_add(((held_total + stalled) * 1e3) as u64, Ordering::Relaxed);
    tracing::info!(
        phase,
        images = chosen.len(),
        chunks,
        batches,
        staging_total_mib = total >> 20,
        staging_in_flight_limit_mib = budget >> 20,
        gpu_wait_ms = stalled,
        lock_wait_ms = wait_total,
        lock_held_ms = held_total,
        longest_hold_ms = max_hold,
        "VICTORY_CAPTURE: title-visible stall (submit locks held, summed over chunks; staging drained to disk as it completes)"
    );
    Reading { raws: chosen.iter().map(|c| c.raw).collect(), spill: Some(spill), drain: drain_handle }
}

impl Reading {
    /// The images these copies are of.
    pub(crate) fn raws(&self) -> impl Iterator<Item = u64> + '_ {
        self.raws.iter().copied()
    }

    /// Waits for the drain thread (the capture thread's work): every copy is on the spill after it.
    pub(crate) fn wait(self) {
        if let Some(h) = self.drain {
            let _ = h.join();
        }
    }

    pub(crate) fn spill(&self) -> Option<Arc<Spill>> {
        self.spill.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::runs;

    #[test]
    fn runs_cover_every_image_once_and_respect_both_limits() {
        let _serial = crate::test_serial::lock();
        let sizes: Vec<u64> = (0..130).map(|i| if i == 5 { 900 } else { 10 }).collect();
        let r = runs(&sizes, 48, 100);
        let flat: Vec<usize> = r.iter().flat_map(|x| x.clone()).collect();
        assert_eq!(flat, (0..130).collect::<Vec<_>>());
        for x in &r {
            let sum: u64 = sizes[x.clone()].iter().sum();
            assert!(x.len() <= 48 && (sum <= 100 || x.len() == 1), "{x:?} {sum}");
        }
    }
}

/// A finished reading over an existing spill (tests).
#[cfg(test)]
pub(crate) fn with_spill(spill: Arc<Spill>) -> Reading {
    Reading { raws: Vec::new(), spill: Some(spill), drain: None }
}
