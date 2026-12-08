//! Title memory whose pages change under what the GPU was given of it.
//!
//! Two things here are made from title memory once and then kept:
//!
//! * **imports** (`resource::import_at`): a `VkBuffer` over a 16 MiB window
//!   of the title's mapping. Importing pins the pages mapped *then*; when the
//!   title maps other physical pages there (`XMemMapPhysicalPages`, a
//!   `CopyPageMappingsBatchX` alias), every later GPU read through the import
//!   still sees the old pages.
//! * **sampled images** (`target`): uploaded from memory on first bind and
//!   found again by key, so new bytes at the same place were never seen.
//!
//! [`memory_remapped`] and [`memory_written`] are how the memory side says
//! so. A remap retires the imports over the range (the next view of those
//! bytes imports them again, over the new pages) and marks the images made
//! from it; a write only marks the images. A marked image is made again on
//! its next bind, in a slot of its own.
//!
//! Nothing retired is freed at once: a list recorded before the remap may
//! still name the buffer or the image. [`retire`] holds each thing until the
//! queue has reached [`MARGIN`] submissions past the last one issued when it
//! was retired ([`release`], from the submission path).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

/// Submissions a retired thing outlives the last one issued when it was
/// retired: lists recorded before a remap may sit through bursts of compute or
/// copy submissions before `ExecuteCommandLists`, so keep a 256-submission margin.
const MARGIN: u64 = 256;

/// The last timeline value the primary graphics queue issued ([`note_issued`]).
static ISSUED: AtomicU64 = AtomicU64::new(0);

/// The last timeline value the async compute queue issued ([`note_compute_issued`]).
static COMPUTE_ISSUED: AtomicU64 = AtomicU64::new(0);

/// Retired things, with the `(graphics, compute)` timeline values that must be
/// reached before they go.
static RETIRED: Mutex<Vec<(u64, u64, Box<dyn Send>)>> = Mutex::new(Vec::new());

/// Counts for the log: imports retired, images marked, things released,
/// remaps reported, writes reported.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts one report of kind `at` (3 remap, 4 write), logged at powers of two.
fn reported(at: usize) {
    let n = COUNTS[at].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let (imports, images, released) = (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed));
        let (remaps, writes) = (COUNTS[3].load(Relaxed), COUNTS[4].load(Relaxed));
        tracing::info!(remaps, writes, imports, images, released, "title memory changes reported so far");
    }
}

/// The pages behind `[start, start + len)` are other pages now.
pub fn memory_remapped(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    reported(3);
    let retired = crate::resource::retire_imports(start, start.saturating_add(len));
    if retired > 0 {
        let n = COUNTS[0].fetch_add(retired, Relaxed) + retired;
        if n == retired || n.is_power_of_two() {
            tracing::info!(imports = n, "imports retired by remaps so far");
        }
    }
    images(start, len, false);
}

/// The bytes at `[start, start + len)` changed without a GPU command doing it
/// (a DirectStorage read into mapped pages).
pub fn memory_written(start: u64, len: u64) {
    reported(4);
    crate::target::invalidate_written_phys(start, start.saturating_add(len));
    images(start, len, true);
}

/// Marks the images made from `[start, start + len)`.
fn images(start: u64, len: u64, content_changed: bool) {
    let marked = crate::target::memory_changed_kind(start, start.saturating_add(len), content_changed);
    if marked > 0 {
        let n = COUNTS[1].fetch_add(marked, Relaxed) + marked;
        if n == marked || n.is_power_of_two() {
            tracing::info!(images = n, "images marked for a new upload so far");
        }
    }
}

/// Keeps `thing` until the graphics queue is [`MARGIN`] submissions past now
/// and all in-flight async compute submissions have completed.
pub(crate) fn retire(thing: Box<dyn Send>) {
    let due_gfx = ISSUED.load(Relaxed) + MARGIN;
    let due_compute = COMPUTE_ISSUED.load(Relaxed);
    RETIRED.lock().push((due_gfx, due_compute, thing));
}

/// Records the value the primary graphics queue just issued.
pub(crate) fn note_issued(value: u64) {
    ISSUED.fetch_max(value, Relaxed);
}

/// Records the value the async compute queue just issued.
pub(crate) fn note_compute_issued(value: u64) {
    COMPUTE_ISSUED.fetch_max(value, Relaxed);
}

/// Frees what the GPU is past: everything due at or below `completed`
/// (assuming compute has no pending work).
#[cfg(test)]
pub(crate) fn release(completed: u64) {
    release_with_compute(completed, u64::MAX);
}

/// Frees what both the graphics queue (`graphics_done`) and async compute
/// queue (`compute_done`) are past.
pub(crate) fn release_with_compute(graphics_done: u64, compute_done: u64) {
    let gone: Vec<Box<dyn Send>> = {
        let mut retired = RETIRED.lock();
        if retired.is_empty() {
            return;
        }
        let (due, kept): (Vec<_>, Vec<_>) = retired
            .drain(..)
            .partition(|(at_gfx, at_comp, _)| *at_gfx <= graphics_done && *at_comp <= compute_done);
        *retired = kept;
        due.into_iter().map(|(_, _, thing)| thing).collect()
    };
    if !gone.is_empty() {
        COUNTS[2].fetch_add(gone.len() as u64, Relaxed);
    }
    drop(gone);
}

/// `(imports retired, images marked, things released)` so far.
pub fn counts() -> (u64, u64, u64) {
    (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// A retired thing outlives the submissions in flight when it was
    /// retired, and goes once the queue is past them.
    #[test]
    fn a_retired_thing_waits_for_the_queue() {
        note_issued(100);
        let dropped_a = Arc::new(AtomicBool::new(false));
        let dropped_b = Arc::new(AtomicBool::new(false));
        retire(Box::new(Flag(Arc::clone(&dropped_a))));
        note_issued(150);
        retire(Box::new(Flag(Arc::clone(&dropped_b))));
        release(100 + MARGIN - 1);
        assert!(!dropped_a.load(Relaxed), "a still in flight");
        assert!(!dropped_b.load(Relaxed), "b still in flight");
        release(100 + MARGIN);
        assert!(dropped_a.load(Relaxed), "a released");
        assert!(!dropped_b.load(Relaxed), "b waits for its own margin");
        release(150 + MARGIN);
        assert!(dropped_b.load(Relaxed), "b released");
    }
}
