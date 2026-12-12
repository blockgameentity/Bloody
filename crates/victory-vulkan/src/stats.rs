//! What the hand-made rings and descriptor slots cost, counted: the numbers
//! `docs/vulkan-1.4.md` step 1 asks for.
//!
//! Three questions, none answerable from a log line: does a recorded draw's
//! Set 1 slot get rebound before the submission that carries it has run
//! (`slot_reuse_inflight`), does the 4,096-slice root-parameter ring wrap onto
//! a slice a submission in flight still reads (`slice_overwrites_inflight`),
//! and how big is a submission (slices, texture binds, barriers, pass opens).
//!
//! "In flight" needs two numbers the recorder owns: the timeline value the
//! *next* submission will carry ([`issued`], bumped by the queue) and the value
//! the GPU has reached ([`watch`] registers the timeline). A draw recorded now
//! is carried by `issued + 1`; what it named is safe to overwrite once the GPU
//! has reached that value.
//!
//! The harness ends a run with SIGKILL, so with `VICTORY_GPU_STATS=<file>`
//! the totals are rewritten (at most every 200 ms, at a submission) beside and
//! renamed over the old file: exact to within 200 ms whenever the run ends.
//! A flat JSON object of numbers, read back by `victory-harness`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::pipeline::PARAMETERS_SLICES;
use crate::sync::Timeline;

static ISSUED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static TIMELINE: Mutex<Option<Arc<Timeline>>> = Mutex::new(None);

static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

/// Per-submission accumulator: the total, and the largest single submission.
struct Gauge {
    now: AtomicU64,
    max: AtomicU64,
    total: AtomicU64,
}

impl Gauge {
    const fn new() -> Gauge {
        Gauge {
            now: AtomicU64::new(0),
            max: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }
    fn add(&self, n: u64) {
        self.now.fetch_add(n, Relaxed);
        self.total.fetch_add(n, Relaxed);
    }
    /// Closes the submission: its size joins the maximum.
    fn close(&self) {
        self.max.fetch_max(self.now.swap(0, Relaxed), Relaxed);
    }
}

static SLICES: Gauge = Gauge::new();
static BINDS: Gauge = Gauge::new();
static BARRIERS: Gauge = Gauge::new();
static PASSES: Gauge = Gauge::new();

static SLICE_OVERWRITES_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static SLICE_STAMPS: [AtomicU64; PARAMETERS_SLICES as usize] =
    [const { AtomicU64::new(0) }; PARAMETERS_SLICES as usize];

static SLOT_REBINDS: AtomicU64 = AtomicU64::new(0);
static SLOT_REUSE_INFLIGHT: AtomicU64 = AtomicU64::new(0);
/// Per slot: the value of the submission that last carried a draw naming it.
static SLOT_NAMED: std::sync::OnceLock<Box<[AtomicU64]>> = std::sync::OnceLock::new();

static HOST_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static HOST_COPIES: AtomicU64 = AtomicU64::new(0);

static STARTED: Mutex<Option<Instant>> = Mutex::new(None);
static LAST_WRITE: Mutex<Option<Instant>> = Mutex::new(None);

/// Registers the timeline the GPU's progress is read from.
pub fn watch(timeline: Arc<Timeline>) {
    *TIMELINE.lock() = Some(timeline);
    STARTED.lock().get_or_insert_with(Instant::now);
}

/// The value a draw recorded now is carried by.
fn carrier() -> u64 {
    ISSUED.load(Relaxed) + 1
}

/// Whether the GPU has reached `value`, reading the timeline only when the
/// cached answer says no.
fn reached(value: u64) -> bool {
    if value <= DONE.load(Relaxed) {
        return true;
    }
    let now = TIMELINE.lock().as_ref().and_then(|t| t.value().ok());
    if let Some(now) = now {
        DONE.fetch_max(now, Relaxed);
    }
    value <= DONE.load(Relaxed)
}

/// A submission with timeline `value` went to the queue: closes the
/// per-submission gauges and, at most every 200 ms, rewrites the file.
pub fn issued(value: u64) {
    ISSUED.fetch_max(value, Relaxed);
    SUBMISSIONS.fetch_add(1, Relaxed);
    for gauge in [&SLICES, &BINDS, &BARRIERS, &PASSES] {
        gauge.close();
    }
    publish();
}

/// Blocks until the GPU has run everything that named root-parameter slice
/// `idx`, when `lap` says the ring has come round to it at least once.
///
/// A slice is reused only after the GPU has executed the submission that last
/// carried a draw reading it. Rewriting it earlier hands that draw another
/// draw's root arguments -- wrong device addresses and wrong descriptors, which
/// on this driver is a hang rather than a validation message (the 60 s run:
/// 39,547 slices overwritten in flight, then Xid 109 CTX SWITCH TIMEOUT). The
/// first lap is free: every slice is still untouched.
pub fn await_slice(idx: u64, lap: u64) {
    if lap == 0 {
        return;
    }
    let then = SLICE_STAMPS[idx as usize].load(Relaxed);
    if then == 0 || reached(then) {
        return;
    }
    let deadline = Instant::now() + SLICE_WAIT;
    let Some(timeline) = TIMELINE.lock().as_ref().cloned() else {
        return;
    };
    loop {
        SLICE_WAITS.fetch_add(1, Relaxed);
        match timeline.wait_up_to(
            then,
            SLICE_WAIT.min(
                deadline
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(1)),
            ),
        ) {
            Ok(true) => {
                DONE.fetch_max(then, Relaxed);
                return;
            }
            Ok(false) if Instant::now() >= deadline => return,
            Ok(false) => {}
            Err(_) => return,
        }
    }
}

/// How long [`await_slice`] lets the GPU take before giving up and writing
/// anyway. A hung device must not stall the title forever.
const SLICE_WAIT: Duration = Duration::from_millis(2000);

static SLICE_WAITS: AtomicU64 = AtomicU64::new(0);

/// A root-parameter slice `idx` was written for a draw: counts it, and notes
/// when it overwrites a slice a submission that has not run still reads.
pub fn slice_written(idx: u64) {
    SLICES.add(1);
    let then = SLICE_STAMPS[idx as usize].swap(carrier(), Relaxed);
    if then != 0 && !reached(then) {
        SLICE_OVERWRITES_INFLIGHT.fetch_add(1, Relaxed);
    }
}

/// A draw names Set 1 `slot` (a bind or a cache hit). Lock-free: every
/// placed-texture stamp hit names its slot, from every recording thread, and
/// one `Mutex<Vec>` for all of them was a point every one of them queued on.
pub fn slot_named(slot: u32) {
    if let Some(cell) = slot_named_cells().get(slot as usize) {
        cell.store(carrier(), Relaxed);
    }
}

fn slot_named_cells() -> &'static [AtomicU64] {
    SLOT_NAMED.get_or_init(|| (0..crate::pipeline::SAMPLED_COUNT).map(|_| AtomicU64::new(0)).collect())
}

/// `slot` is about to hold another view. It was occupied if a draw ever named it:
/// counts a rebind, and one the carrying submission has not run for.
pub fn slot_rebound(slot: u32) {
    BINDS.add(1);
    let then = slot_named_cells().get(slot as usize).map_or(0, |c| c.load(Relaxed));
    if then != 0 {
        SLOT_REBINDS.fetch_add(1, Relaxed);
        if !reached(then) {
            SLOT_REUSE_INFLIGHT.fetch_add(1, Relaxed);
        }
    }
    slot_named(slot);
}

/// One `vkCmdPipelineBarrier2` was recorded.
pub fn barrier() {
    BARRIERS.add(1);
}

/// One `vkCmdBeginRendering` was recorded (a `BeginTarget` or a reopen).
pub fn pass_opened() {
    PASSES.add(1);
}

/// One `vkCmdBindResourceHeapEXT` + `vkCmdBindSamplerHeapEXT` pair was
/// recorded (P1). Counted so a run can prove the mirror was bound rather than
/// inferring it from the counters around it.
pub fn heaps_bound() {
    HEAPS_BOUND.fetch_add(1, Relaxed);
}

static HEAPS_BOUND: AtomicU64 = AtomicU64::new(0);

/// The `VICTORY_PTR_CHECK` range table was published (or republished): once
/// at start-up, then whenever an import retires. Counted so a run can prove
/// the guard had a table to read rather than inferring it from a clean frame.
pub fn pointer_table_published(entries: usize) {
    POINTER_TABLE.store(entries as u64, Relaxed);
    POINTER_PUBLISHES.fetch_add(1, Relaxed);
}

static POINTER_PUBLISHES: AtomicU64 = AtomicU64::new(0);
static POINTER_TABLE: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_PTR_PAGEDIR` staged form: one prologue copied `bytes` of directory words.
pub fn pagedir_copied(bytes: u64) {
    PAGEDIR_COPIES.fetch_add(1, Relaxed);
    PAGEDIR_COPIED.fetch_add(bytes, Relaxed);
}

static PAGEDIR_COPIES: AtomicU64 = AtomicU64::new(0);
static PAGEDIR_COPIED: AtomicU64 = AtomicU64::new(0);

/// `bytes` went to an image by `vkCopyMemoryToImage`.
pub fn host_copy(bytes: u64) {
    HOST_COPIES.fetch_add(1, Relaxed);
    HOST_COPY_BYTES.fetch_add(bytes, Relaxed);
}

fn json() -> String {
    let uptime = STARTED.lock().map_or(0, |t| t.elapsed().as_millis() as u64);
    let mut fields: Vec<(&str, u64)> = vec![
        ("uptime_ms", uptime),
        ("submissions", SUBMISSIONS.load(Relaxed)),
        ("slices_total", SLICES.total.load(Relaxed)),
        ("slices_max_per_submission", SLICES.max.load(Relaxed)),
        ("slice_ring", PARAMETERS_SLICES),
        (
            "slice_overwrites_inflight",
            SLICE_OVERWRITES_INFLIGHT.load(Relaxed),
        ),
        ("slice_waits", SLICE_WAITS.load(Relaxed)),
        ("texture_binds", BINDS.total.load(Relaxed)),
        ("texture_binds_max_per_submission", BINDS.max.load(Relaxed)),
        ("slot_rebinds", SLOT_REBINDS.load(Relaxed)),
        ("slot_reuse_inflight", SLOT_REUSE_INFLIGHT.load(Relaxed)),
        ("barriers_total", BARRIERS.total.load(Relaxed)),
        ("barriers_max_per_submission", BARRIERS.max.load(Relaxed)),
        ("passes_total", PASSES.total.load(Relaxed)),
        ("passes_max_per_submission", PASSES.max.load(Relaxed)),
        ("descriptor_heaps_bound", HEAPS_BOUND.load(Relaxed)),
        ("pointer_table_publishes", POINTER_PUBLISHES.load(Relaxed)),
        ("pagedir_copies", PAGEDIR_COPIES.load(Relaxed)),
        ("pagedir_copied_bytes", PAGEDIR_COPIED.load(Relaxed)),
        ("pointer_table_entries", POINTER_TABLE.load(Relaxed)),
        // The guard's own tally, read from the table's mapping: how many
        // accesses `VICTORY_PTR_CHECK` refused since the last publish.
        (
            "pointer_refused",
            crate::sanitize::refused().map_or(0, u64::from),
        ),
        ("host_copies", HOST_COPIES.load(Relaxed)),
        ("host_copy_bytes", HOST_COPY_BYTES.load(Relaxed)),
        ("issued", ISSUED.load(Relaxed)),
    ];
    fields.extend(crate::budget::fields());
    fields.extend(crate::indirect_clamp::fields());
    fields.extend(crate::staging::fields());
    let body: Vec<String> = fields.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
    format!("{{{}}}", body.join(","))
}

fn publish() {
    let Some(path) = std::env::var_os("VICTORY_GPU_STATS") else {
        return;
    };
    {
        let mut last = LAST_WRITE.lock();
        if last.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
            return;
        }
        *last = Some(Instant::now());
    }
    let path = std::path::PathBuf::from(path);
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, json()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_totals_are_a_flat_object_of_numbers() {
        let text = json();
        assert!(text.starts_with("{\"uptime_ms\":") && text.ends_with('}'));
        assert!(!text.contains('['));
    }

    #[test]
    fn a_gauge_keeps_the_largest_submission() {
        let g = Gauge::new();
        g.add(3);
        g.close();
        g.add(2);
        g.close();
        assert_eq!(g.max.load(Relaxed), 3);
        assert_eq!(g.total.load(Relaxed), 5);
    }
}
