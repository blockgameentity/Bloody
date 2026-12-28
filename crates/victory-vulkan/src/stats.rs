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

use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::pipeline::PARAMETERS_SLICES;
use crate::sync::Timeline;

#[repr(align(64))]
struct CacheAligned<T>(T);

static ISSUED: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(0));
static DONE: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(0));
static TIMELINE: Mutex<Option<Weak<Timeline>>> = Mutex::new(None);
/// The async compute lane's timeline and its cached completed value.
static COMPUTE_TIMELINE: Mutex<Option<Weak<Timeline>>> = Mutex::new(None);
static COMPUTE_DONE: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(0));

static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

/// Per-submission accumulator: the total, and the largest single submission.
#[repr(align(64))]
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

thread_local! {
    /// Per-thread batched slice count when `VICTORY_ROOT_DISPATCH_FAST=1`, avoiding two contended
    /// atomic `fetch_add`s on the shared `SLICES` cache line on every parameter-slice publish.
    static SLICES_LOCAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline]
fn add_slice_fast() {
    SLICES_LOCAL.with(|c| {
        let n = c.get() + 1;
        if n >= 64 {
            SLICES.add(u64::from(n));
            c.set(0);
        } else {
            c.set(n);
        }
    });
}

static SLICE_OVERWRITES_INFLIGHT: AtomicU64 = AtomicU64::new(0);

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
    *TIMELINE.lock() = Some(Arc::downgrade(&timeline));
    STARTED.lock().get_or_insert_with(Instant::now);
}

/// Registers the async compute lane's timeline (the root-parameter ring waits
/// on it for slices a compute-lane submission carried).
pub fn watch_compute(timeline: Arc<Timeline>) {
    *COMPUTE_TIMELINE.lock() = Some(Arc::downgrade(&timeline));
}

/// The value a draw recorded now is carried by.
fn carrier() -> u64 {
    ISSUED.0.load(Relaxed) + 1
}

/// Whether the GPU has reached `value`, reading the timeline only when the
/// cached answer says no.
fn reached(value: u64) -> bool {
    if value <= DONE.0.load(Relaxed) {
        return true;
    }
    let now = TIMELINE.lock().as_ref().and_then(Weak::upgrade).and_then(|t| t.value().ok());
    if let Some(now) = now {
        return value <= DONE.0.fetch_max(now, Relaxed).max(now);
    }
    value <= DONE.0.load(Relaxed)
}

/// A submission with timeline `value` went to the queue: closes the
/// per-submission gauges and, at most every 200 ms, rewrites the file.
pub fn issued(value: u64) {
    ISSUED.0.fetch_max(value, Relaxed);
    SUBMISSIONS.fetch_add(1, Relaxed);
    for gauge in [&SLICES, &BINDS, &BARRIERS, &PASSES] {
        gauge.close();
    }
    publish();
}

/// Whether a writer in ring lap `lap` may reuse root-parameter slice `idx`
/// (`false`: skip it and take the next one), after waiting, when it must, for
/// the GPU to finish what carried it ([`crate::slice_carry`]).
///
/// A slice is reused only after the GPU has executed every submission that
/// carried a draw reading it. Rewriting it earlier hands that draw another
/// draw's root arguments -- wrong device addresses and wrong descriptors, which
/// on this driver is a hang rather than a validation message (the 60 s run:
/// 39,547 slices overwritten in flight, then Xid 109 CTX SWITCH TIMEOUT). The
/// first lap is free: every slice is still untouched. Carriers are stamped at
/// issue with their own lane and value, so a list on the async compute lane or
/// held behind a title `Wait` is waited for on the timeline that runs it.
pub fn claim_slice(idx: u64, lap: u64) -> bool {
    claim_slice_fast(idx, lap).0
}

/// Like [`claim_slice`], also returning whether the slot is already known free/abandoned so
/// [`slice_written_fast`] can skip a redundant `stamps(idx)` + `done_on` re-read.
#[inline]
pub fn claim_slice_fast(idx: u64, lap: u64) -> (bool, bool) {
    use crate::slice_carry::{ABANDONED, Claim, PENDING, SKIPS, claim, stamps};
    if lap == 0 {
        return (true, true);
    }
    let stamps = stamps(idx as usize);
    let done = if stamps[0] & PENDING != 0 {
        // Pending slices ignore completed timeline values in `claim()`.
        [0, 0]
    } else {
        [done_on(0, stamps[0]), done_on(1, stamps[1])]
    };
    match claim(stamps, lap, done) {
        Claim::Free => (true, true),
        Claim::Abandoned => {
            ABANDONED.fetch_add(1, Relaxed);
            (true, true)
        }
        Claim::Skip => {
            SKIPS.fetch_add(1, Relaxed);
            (false, false)
        }
        Claim::Wait(need) => {
            let deadline = Instant::now() + SLICE_WAIT;
            for (lane, &value) in need.iter().enumerate() {
                if value != 0 {
                    wait_lane(lane, value, deadline);
                }
            }
            (true, false)
        }
    }
}

#[inline(always)]
fn should_query_done(want: u64, cached: u64) -> bool {
    want != 0 && want & crate::slice_carry::PENDING == 0 && want > cached
}

/// The value `lane` (0 graphics, 1 compute) has completed, read from its
/// timeline only when `want` is carried and above the cached answer.
#[inline]
fn done_on(lane: usize, want: u64) -> u64 {
    if want == 0 || want & crate::slice_carry::PENDING != 0 {
        return 0;
    }
    let cache = if lane == 0 { &DONE.0 } else { &COMPUTE_DONE.0 };
    let cached = cache.load(Relaxed);
    if !should_query_done(want, cached) {
        return cached;
    }
    let source = if lane == 0 { &TIMELINE } else { &COMPUTE_TIMELINE };
    if let Some(now) = source.lock().as_ref().and_then(Weak::upgrade).and_then(|t| t.value().ok()) {
        return cache.fetch_max(now, Relaxed).max(now);
    }
    cached
}

/// Waits (bounded by `deadline`) until `lane` reaches `then`.
fn wait_lane(lane: usize, then: u64, deadline: Instant) {
    let source = if lane == 0 { &TIMELINE } else { &COMPUTE_TIMELINE };
    let Some(timeline) = source.lock().as_ref().and_then(Weak::upgrade) else {
        return;
    };
    let cache = if lane == 0 { &DONE.0 } else { &COMPUTE_DONE.0 };
    loop {
        SLICE_WAITS.fetch_add(1, Relaxed);
        let left = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
        match timeline.wait_up_to(then, SLICE_WAIT.min(left)) {
            Ok(true) => {
                cache.fetch_max(then, Relaxed);
                return;
            }
            Ok(false) if Instant::now() >= deadline => return,
            Ok(false) => {}
            Err(_) => return,
        }
    }
}

/// How long [`claim_slice`] lets the GPU take before giving up and writing
/// anyway. A hung device must not stall the title forever.
const SLICE_WAIT: Duration = Duration::from_millis(2000);

static SLICE_WAITS: AtomicU64 = AtomicU64::new(0);

/// A root-parameter slice `idx` was written for a draw in ring lap `lap`:
/// counts it, notes when it overwrites a slice whose carrier has not run, and
/// stamps it pending until a submission carries it.
pub fn slice_written(idx: u64, lap: u64) {
    SLICES.add(1);
    if lap != 0 {
        let [g, c] = crate::slice_carry::stamps(idx as usize);
        let carried = g & crate::slice_carry::PENDING == 0;
        if carried && ((g != 0 && done_on(0, g) < g) || (c != 0 && done_on(1, c) < c)) {
            SLICE_OVERWRITES_INFLIGHT.fetch_add(1, Relaxed);
        }
    }
    crate::slice_carry::written(idx as usize, lap);
}

/// Fast-path counterpart to [`slice_written`] (`VICTORY_ROOT_DISPATCH_FAST=1`): batches the
/// shared `SLICES` gauge per thread and skips re-loading `stamps(idx)` when [`claim_slice_fast`]
/// just proved the slice free or abandoned.
#[inline]
pub fn slice_written_fast(idx: u64, lap: u64, skip_recheck: bool) {
    add_slice_fast();
    if lap != 0 && !skip_recheck {
        let [g, c] = crate::slice_carry::stamps(idx as usize);
        let carried = g & crate::slice_carry::PENDING == 0;
        if carried && ((g != 0 && done_on(0, g) < g) || (c != 0 && done_on(1, c) < c)) {
            SLICE_OVERWRITES_INFLIGHT.fetch_add(1, Relaxed);
        }
    }
    crate::slice_carry::written(idx as usize, lap);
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

/// The title presented a frame: closes the per-frame barrier count (`barrier_per_frame_*`).
pub fn frame_presented() {
    crate::barrier_census::frame();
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
        ("slice_skips_pending", crate::slice_carry::counts().0),
        ("slice_abandoned", crate::slice_carry::counts().1),
        ("slice_carried_stale", crate::slice_carry::counts().2),
        ("slice_forced_pending", crate::slice_carry::counts().3),
        // `VICTORY_SLICE_LINES`: lines / writes = lines of 16 a slice costs.
        ("slice_lines_writes", crate::pipeline::slice_line_counts().0),
        ("slice_lines_copied", crate::pipeline::slice_line_counts().1),
        ("slice_lines_overtaken", crate::pipeline::slice_line_counts().2),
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
        ("issued", ISSUED.0.load(Relaxed)),
    ];
    fields.extend(crate::budget::fields());
    fields.extend(crate::indirect_clamp::fields());
    fields.extend(crate::staging::fields());
    fields.extend(crate::wg_fold::fields());
    let mut body: Vec<String> = fields.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
    body.extend(crate::barrier_census::fields().iter().map(|(n, v)| format!("\"{n}\":{v}")));
    body.extend(crate::null_census::fields().iter().map(|(n, v)| format!("\"{n}\":{v}")));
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

    #[test]
    fn hot_atomics_and_gauges_are_cache_line_aligned() {
        assert!(std::mem::align_of::<CacheAligned<AtomicU64>>() >= 64);
        assert!(std::mem::align_of::<Gauge>() >= 64);
    }

    #[test]
    fn done_on_skips_zero_and_pending_and_already_reached() {
        let pending = crate::slice_carry::pending(2);
        assert!(!should_query_done(0, 0));
        assert!(!should_query_done(pending, 0));
        assert!(!should_query_done(5, 5));
        assert!(!should_query_done(4, 5));
        assert!(should_query_done(6, 5));
        assert_eq!(done_on(0, 0), 0);
        assert_eq!(done_on(1, 0), 0);
        assert_eq!(done_on(0, pending), 0);
        assert_eq!(done_on(1, pending), 0);
    }

    #[test]
    fn claim_slice_skips_timeline_on_pending_and_slice_written_handles_lap_zero() {
        let idx = (PARAMETERS_SLICES - 1) as usize;
        crate::slice_carry::written(idx, 1);
        assert!(!claim_slice(idx as u64, 2), "pending from previous lap is skipped");
        assert!(claim_slice(idx as u64, 3), "pending from older lap is abandoned");

        let before = SLICES.total.load(Relaxed);
        slice_written(0, 0);
        assert_eq!(SLICES.total.load(Relaxed), before + 1);
        assert_eq!(crate::slice_carry::stamps(0)[0], crate::slice_carry::pending(0));
    }
}
