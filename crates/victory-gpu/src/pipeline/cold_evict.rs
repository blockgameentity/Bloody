//! Cold eviction of live binary-store-backed `VkPipeline`s and counters for
//! Wave 19-D pipeline memory reclamation.
//!
//! When `VICTORY_PIPELINE_STORE=binary` is active, a live compute or linked
//! graphics pipeline whose backing binary is already in the store can be
//! evicted from NVIDIA driver host memory after staying unbound for
//! `VICTORY_PIPELINE_COLD_EVICT_FRAMES` frames (default `600`; `0` disables)
//! and at least `MIN_IDLE_MS` wall milliseconds. Eviction NEVER calls
//! `vkDestroyPipeline` synchronously: the handle is retired through
//! [`crate::remap::retire`], which holds it until the graphics queue is
//! `MARGIN` submissions past the retire point and async compute has drained.
//! If the title binds the pipeline again, the normal cache-miss path reloads
//! it from the binary store.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use victory_vulkan::pipeline::Pipeline;

/// Slot lifecycle states for evictable pipeline slots (compute and graphics).
pub(super) const STATE_EMPTY: u8 = 0;
pub(super) const STATE_READY: u8 = 1;
pub(super) const STATE_REFUSED: u8 = 2;
pub(super) const STATE_EVICTING: u8 = 3;

/// Default frame idle threshold before a binary-store-backed pipeline is evicted.
pub(super) const DEFAULT_EVICT_FRAMES: u64 = 600;
/// Minimum wall-clock idle duration (ms) so fast 800 FPS boot/loading screens
/// (~20-25 s) never evict primed gameplay pipelines right before world entry.
pub(super) const MIN_IDLE_MS: u64 = 30_000;
/// Minimum frame gap between global eviction sweeps.
const SWEEP_EVERY_FRAMES: u64 = 60;

static EVICTED_COMPUTE: AtomicU64 = AtomicU64::new(0);
static EVICTED_GRAPHICS: AtomicU64 = AtomicU64::new(0);
static PARTS_EVICTED: AtomicU64 = AtomicU64::new(0);
static RELOADED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);

static NEXT_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);

fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("pipeline.cold_evicted_compute".to_owned(), EVICTED_COMPUTE.load(Relaxed)));
    out.push(("pipeline.cold_evicted_graphics".to_owned(), EVICTED_GRAPHICS.load(Relaxed)));
    out.push(("pipeline.parts_evicted".to_owned(), PARTS_EVICTED.load(Relaxed)));
    out.push(("pipeline.cold_reloaded".to_owned(), RELOADED.load(Relaxed)));
    out.push(("pipeline.cold_destroyed".to_owned(), DESTROYED.load(Relaxed)));
}

#[inline]
pub(super) fn evict_frames_from(raw: Option<&str>) -> u64 {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_EVICT_FRAMES,
        Some(v) => v.parse::<u64>().unwrap_or(DEFAULT_EVICT_FRAMES),
    }
}

/// `VICTORY_PIPELINE_COLD_EVICT_FRAMES` (default `600`, `0` disables).
#[inline]
pub(super) fn evict_frames() -> u64 {
    static N: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = N.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    init_evict_frames(&N)
}

#[cold]
fn init_evict_frames(cell: &AtomicU64) -> u64 {
    register_counters();
    let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_FRAMES").ok();
    let v = evict_frames_from(raw.as_deref());
    cell.store(v, Relaxed);
    v
}

/// Monotonic milliseconds since first call, plus 1 (0 means "never stamped").
#[inline]
pub(super) fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether a pipeline last bound at `(last_frame, last_ms)` is cold at `(now_frame, now_ms)`.
#[inline]
pub(super) fn is_cold(
    now_frame: u64,
    last_frame: u64,
    max_idle_frames: u64,
    now_ms: u64,
    last_ms: u64,
    min_idle_ms: u64,
) -> bool {
    max_idle_frames != 0
        && now_frame.saturating_sub(last_frame) >= max_idle_frames
        && now_ms.saturating_sub(last_ms) >= min_idle_ms
}

/// Records that a compute pipeline was cold-evicted and retired.
#[inline]
pub(super) fn note_evicted_compute(n: u64) {
    register_counters();
    if n > 0 {
        EVICTED_COMPUTE.fetch_add(n, Relaxed);
    }
}

/// Records that a graphics pipeline was cold-evicted and retired.
#[inline]
pub(super) fn note_evicted_graphics(n: u64) {
    register_counters();
    if n > 0 {
        EVICTED_GRAPHICS.fetch_add(n, Relaxed);
    }
}

/// Records that a GPL library part was evicted and retired.
#[inline]
pub(super) fn note_part_evicted() {
    register_counters();
    PARTS_EVICTED.fetch_add(1, Relaxed);
}

/// Records that a cold-evicted pipeline was reloaded upon re-bind.
#[inline]
pub(super) fn note_reloaded() {
    register_counters();
    RELOADED.fetch_add(1, Relaxed);
}

/// Deferred destructor wrapper sent to [`crate::remap::retire`].
/// Dropping the last `Arc<Pipeline>` here calls `vkDestroyPipeline` only after
/// the graphics queue is past `MARGIN` submissions and async compute drained.
struct RetiredPipeline(#[allow(dead_code)] Arc<Pipeline>);

impl Drop for RetiredPipeline {
    fn drop(&mut self) {
        DESTROYED.fetch_add(1, Relaxed);
    }
}

/// Retires an evicted `Pipeline` through the timeline-safe deferred destroy queue.
pub(super) fn retire_pipeline(pipeline: Arc<Pipeline>) {
    crate::remap::retire(Box::new(RetiredPipeline(pipeline)));
}

/// Whether the live device has the binary pipeline store active (cached once true/false).
pub(super) fn binary_store_active() -> bool {
    static STATE: AtomicUsize = AtomicUsize::new(0); // 0 = unknown, 1 = off, 2 = active
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let Some(queue) = crate::record::shared() else {
                return false;
            };
            let on = victory_vulkan::pipeline_binary::active(queue.device());
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Called from hot bind paths when `frame` advances; at most one thread sweeps
/// every [`SWEEP_EVERY_FRAMES`] frames once `now_frame >= max_idle`.
#[inline]
pub(super) fn maybe_sweep(now_frame: u64) {
    let max_idle = evict_frames();
    if max_idle == 0 || now_frame < max_idle {
        return;
    }
    let next = NEXT_SWEEP_FRAME.load(Relaxed);
    if now_frame < next {
        return;
    }
    sweep_cold(now_frame, next, max_idle);
}

#[cold]
fn sweep_cold(now_frame: u64, observed_next: u64, max_idle: u64) {
    if !binary_store_active() {
        return;
    }
    let target = now_frame.saturating_add(SWEEP_EVERY_FRAMES);
    if NEXT_SWEEP_FRAME
        .compare_exchange(observed_next, target, std::sync::atomic::Ordering::AcqRel, Relaxed)
        .is_err()
    {
        return;
    }
    let ms = now_ms();
    let compute = super::compute::evict_cold(now_frame, max_idle, ms, MIN_IDLE_MS);
    let graphics = super::vulkan::evict_cold(now_frame, max_idle, ms, MIN_IDLE_MS);
    if compute > 0 || graphics > 0 {
        tracing::info!(
            frame = now_frame,
            compute,
            graphics,
            max_idle,
            total_compute = EVICTED_COMPUTE.load(Relaxed),
            total_graphics = EVICTED_GRAPHICS.load(Relaxed),
            reloaded = RELOADED.load(Relaxed),
            "cold-evicted binary-store-backed pipelines to deferred retire queue"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evict_frames_defaults_to_600_and_zero_disables() {
        assert_eq!(evict_frames_from(None), DEFAULT_EVICT_FRAMES);
        assert_eq!(evict_frames_from(Some("")), DEFAULT_EVICT_FRAMES);
        assert_eq!(evict_frames_from(Some("bogus")), DEFAULT_EVICT_FRAMES);
        assert_eq!(evict_frames_from(Some("0")), 0);
        assert_eq!(evict_frames_from(Some(" 1200 ")), 1200);
    }

    #[test]
    fn is_cold_requires_both_frame_and_wall_time_idle() {
        assert!(!is_cold(1000, 100, 0, 20_000, 1_000, 5_000), "disabled");
        assert!(!is_cold(699, 100, 600, 20_000, 1_000, 5_000), "too few frames");
        assert!(!is_cold(700, 100, 600, 5_999, 1_000, 5_000), "fast loading screen: too little wall time");
        assert!(is_cold(700, 100, 600, 6_000, 1_000, 5_000), "both thresholds met");
        assert!(!is_cold(50, 100, 600, 20_000, 1_000, 5_000), "saturating sub prevents underflow");
    }

    #[test]
    fn counters_report_expected_names() {
        let mut out = Vec::new();
        fields(&mut out);
        let names: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
        assert!(names.contains(&"pipeline.cold_evicted_compute"));
        assert!(names.contains(&"pipeline.cold_evicted_graphics"));
        assert!(names.contains(&"pipeline.parts_evicted"));
        assert!(names.contains(&"pipeline.cold_reloaded"));
    }
}
