//! Fast-path batching, minimal-lock slot verification, and non-blocking urgent
//! heap preparation for submission issue/execute (`VICTORY_SUBMIT_FAST_V2=1`,
//! default OFF; accepts `1|on|true`, case-insensitive, cached `AtomicU8`).
//!
//! Root causes targeted from `r200-native4k-3200/report.txt`:
//! - `submit hook issue` (#2 crit: 4.76 ms/f, 4.05 ms/f blocked in `__futex_wait`,
//!   12 stalls >= 50 ms totaling 1,517.4 ms, max 271 ms): `queue_issue::issue`
//!   called blocking `heap_roots::flush_urgent()` unconditionally before checking
//!   `slot_wait` (and `record::execute` called `flush_urgent()` a second time
//!   before `vkQueueSubmit`). With `VICTORY_SUBMIT_FAST_V2=1`, `issue` runs the
//!   non-blocking `flush_urgent_ready()` so ready slots still overlap `slot_wait`
//!   without ever stalling on another thread's tile-gate slot in `__futex_wait`;
//!   `record::execute` retains the authoritative `flush_urgent()` before submit.
//! - `submit hook execute` (#3 crit: 4.63 ms/f, 2.94 ms run + 1.54 ms blocked;
//!   17.34 ms/f total across 33.8 submits/f):
//!   1. All-empty `Stream` slices (not just `streams.is_empty()`) skip turn,
//!      lock, ring bank, `flush_urgent`, `seam_flush`, `sparse_flush`, and empty
//!      `vkQueueSubmit` when no waits/diagnostics require them.
//!   2. Mixed submissions containing empty `Stream`s compact them out (zero
//!      `Stream` clones, exact `LayoutMap` seed remapping) when breadcrumbs and
//!      isolator are inactive, avoiding empty CB begin/end, ring slots, and
//!      timestamp slots.
//!   3. `slot_wait_verified` passes the verified timeline counter across the
//!      continuously held `Recorder` lock (and after `wait_direct`) so
//!      `execute_streams_with_waits` skips the duplicate
//!      `vkGetSemaphoreCounterValue` driver call (`exec_phase.bank_wait`).
//!   4. Enables the single-lock `slot_wait` fast path and defers `queue_timeline`
//!      + `say_submitted` past `_submitting` and `_turn` even when
//!      `VICTORY_SMOOTH_PACING_V2` is not set separately.
//!
//! Interaction with `VICTORY_SUBMIT_FUSE` and `VICTORY_SMOOTH_PACING_V2`:
//! - `VICTORY_SUBMIT_FUSE` (default ON) is silently bypassed whenever
//!   `VICTORY_FRAME_DUMP_AFTER` is active (`fuse.rs::enabled`), which is why
//!   `r200-native4k-3200` showed `submit_fuse.enabled=1` with `submits=0`.
//! - When `VICTORY_SUBMIT_FUSE` is active (e.g. `r200-w5-base`), it fuses
//!   cross-submit work on `xqueue-release`, cutting `slot_wait` 16.64->0.1 ms/f
//!   and `lane_turn` 2.61->0.0 ms/f; `VICTORY_SUBMIT_FAST_V2` stacks cleanly on
//!   top by eliminating the double blocking `flush_urgent`, stripping empty
//!   streams inside fused batches, and eliminating duplicate bank-wait polling.
//! - When `VICTORY_SMOOTH_PACING_V2=1` is also set, the single-lock `slot_wait`
//!   and deferred post-turn logging simply share the same code path.

use std::sync::Once;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;
use victory_vulkan::stream::Stream;

static EMPTY_SKIPPED: AtomicU64 = AtomicU64::new(0);
static EMPTY_STREAMS_DROPPED: AtomicU64 = AtomicU64::new(0);
static SLOT_WAIT_REUSED: AtomicU64 = AtomicU64::new(0);
static URGENT_READY_CALLS: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_SUBMIT_FAST_V2`: default OFF; `1|on|true` (trimmed,
/// case-insensitive) enables.
pub(crate) fn setting(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Whether `VICTORY_SUBMIT_FAST_V2` is enabled (cached `AtomicU8`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_on(&ON),
    }
}

#[cold]
fn init_on(slot: &AtomicU8) -> bool {
    let on = setting(std::env::var("VICTORY_SUBMIT_FAST_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        register_counters();
    }
    on
}

#[cold]
fn register_counters() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("submit_fast_v2.enabled".to_owned(), u64::from(on())));
    out.push(("submit_fast_v2.empty_skipped".to_owned(), EMPTY_SKIPPED.load(Relaxed)));
    out.push((
        "submit_fast_v2.empty_streams_dropped".to_owned(),
        EMPTY_STREAMS_DROPPED.load(Relaxed),
    ));
    out.push(("submit_fast_v2.slot_wait_reused".to_owned(), SLOT_WAIT_REUSED.load(Relaxed)));
    out.push(("submit_fast_v2.urgent_ready_calls".to_owned(), URGENT_READY_CALLS.load(Relaxed)));
}

#[inline]
pub(crate) fn note_empty_skipped() {
    EMPTY_SKIPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_empty_streams_dropped(n: usize) {
    if n != 0 {
        EMPTY_STREAMS_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

#[inline]
pub(crate) fn note_slot_wait_reused() {
    SLOT_WAIT_REUSED.fetch_add(1, Relaxed);
}

/// True when `streams` holds zero commands across all elements.
#[inline]
pub(crate) fn streams_all_empty(streams: &[Stream]) -> bool {
    streams.is_empty() || streams.iter().all(Stream::is_empty)
}

/// Parses `VICTORY_SUBMIT_FAST_V2_URGENT_READY` (default ON when `fast_v2` is
/// enabled; `0|off|false` restores blocking `flush_urgent()` before `slot_wait`).
pub(crate) fn urgent_ready_setting(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[inline]
pub(crate) fn urgent_ready_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = urgent_ready_setting(
                std::env::var("VICTORY_SUBMIT_FAST_V2_URGENT_READY").ok().as_deref(),
            );
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Pure policy check for whether pre-`slot_wait` urgent restamping may use the
/// non-blocking `flush_urgent_ready()` fast path.
///
/// Must stay blocking (`flush_urgent()`) whenever `dxr_needed` is true (because
/// `dxr_record::submit::prepare` reads the descriptor heap before
/// `record::execute`'s authoritative `flush_urgent()`) or when `table_mirror`
/// is active (so `revalidate` sees finalized heap slots), and also prevents
/// moving `tile_gate` waits inside the recorder lock.
#[inline]
pub(crate) fn should_use_urgent_ready(
    fast_v2: bool,
    urgent_ready_opt: bool,
    dxr_needed: bool,
    table_mirror_active: bool,
) -> bool {
    fast_v2 && urgent_ready_opt && !dxr_needed && !table_mirror_active
}

/// Runs urgent heap restamp preparation before `slot_wait`:
/// - `fast_v2` (non-DXR, no `table_mirror`, sub-toggle ON): non-blocking
///   `flush_urgent_ready()` (`record::execute` runs authoritative
///   `flush_urgent()` before `vkQueueSubmit2`).
/// - DXR / `table_mirror` / legacy: blocking `flush_urgent()` outside the
///   recorder lock so downstream preparation reads finalized slots and waits
///   overlap GPU work instead of stalling inside the recorder lock.
#[inline]
pub(crate) fn prepare_pre_urgent(fast_v2: bool, dxr_needed: bool) {
    if should_use_urgent_ready(
        fast_v2,
        fast_v2 && urgent_ready_enabled(),
        dxr_needed,
        crate::list::table_mirror::active(),
    ) {
        URGENT_READY_CALLS.fetch_add(1, Relaxed);
        crate::list::heap_roots::flush_urgent_ready();
    } else {
        crate::list::heap_roots::flush_urgent();
    }
}

/// Pure eligibility test for skipping an empty submission in `queue_issue::issue`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn can_skip_empty(
    streams: &[Stream],
    fast_v2: bool,
    skip_compute_empty: bool,
    skip_fuse_empty: bool,
    skip_fast_v2_empty: bool,
    recorded_none: bool,
    skin_empty: bool,
    tile_writes_none: bool,
    stamp_ticket: u64,
    heap_writes_empty: bool,
    writes_empty: bool,
) -> bool {
    if !(skip_compute_empty || skip_fuse_empty || skip_fast_v2_empty) {
        return false;
    }
    let no_cmds = if fast_v2 {
        streams_all_empty(streams)
    } else {
        streams.is_empty()
    };
    let fast_v2_extra = !skip_fast_v2_empty || (heap_writes_empty && writes_empty);
    no_cmds && recorded_none && skin_empty && tile_writes_none && stamp_ticket == 0 && fast_v2_extra
}

/// Compacts out empty streams without cloning any `Stream`, returning the kept
/// references and their original indices (for exact `LayoutMap` seed alignment).
///
/// Returns `(kept, indices)` only when at least one stream was dropped; returns
/// `None` when nothing needed compaction.
#[inline]
pub(crate) fn compact_non_empty<'a>(
    streams: &[&'a Stream],
) -> Option<(SmallVec<[&'a Stream; 8]>, SmallVec<[usize; 8]>)> {
    if !streams.iter().any(|s| s.is_empty()) {
        return None;
    }
    let mut kept = SmallVec::with_capacity(streams.len());
    let mut indices = SmallVec::with_capacity(streams.len());
    for (idx, &s) in streams.iter().enumerate() {
        if !s.is_empty() {
            kept.push(s);
            indices.push(idx);
        }
    }
    Some((kept, indices))
}

/// Selects the `LayoutMap` seeds corresponding to `kept_indices`, preserving
/// exact 1:1 ordering with compacted streams.
#[inline]
pub(crate) fn remap_seeds<T: Default>(
    mut seeds: Vec<T>,
    kept_indices: Option<&[usize]>,
) -> SmallVec<[T; 8]> {
    match kept_indices {
        None => seeds.into_iter().collect(),
        Some(indices) => {
            let mut out = SmallVec::with_capacity(indices.len());
            for &idx in indices {
                let seed = seeds.get_mut(idx).map(std::mem::take).unwrap_or_default();
                out.push(seed);
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use victory_vulkan::stream::Command;

    fn non_empty_stream() -> Stream {
        let mut s = Stream::new();
        s.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        s
    }

    #[test]
    fn fast_v2_defaults_off_and_accepts_truthy_values() {
        assert!(!setting(None));
        assert!(!setting(Some("")));
        assert!(!setting(Some("0")));
        assert!(!setting(Some("off")));
        assert!(!setting(Some("false")));
        assert!(!setting(Some("yes")));
        assert!(setting(Some("1")));
        assert!(setting(Some(" 1 ")));
        assert!(setting(Some("on")));
        assert!(setting(Some("ON")));
        assert!(setting(Some("true")));
        assert!(setting(Some(" True ")));
    }

    #[test]
    fn skip_empty_distinguishes_all_empty_streams_under_fast_v2() {
        let empties = [Stream::new(), Stream::new()];
        let non_empty = [Stream::new(), non_empty_stream()];

        assert!(!can_skip_empty(&empties, false, false, true, false, true, true, true, 0, true, true));
        assert!(can_skip_empty(&empties, true, false, false, true, true, true, true, 0, true, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, true, true, true, 0, false, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, true, true, true, 0, true, false));
        assert!(!can_skip_empty(&non_empty, true, false, false, true, true, true, true, 0, true, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, false, true, true, 0, true, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, true, false, true, 0, true, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, true, true, false, 0, true, true));
        assert!(!can_skip_empty(&empties, true, false, false, true, true, true, true, 1, true, true));
    }

    #[test]
    fn urgent_ready_policy_blocks_for_dxr_table_mirror_and_sub_toggle() {
        assert!(urgent_ready_setting(None));
        assert!(urgent_ready_setting(Some("1")));
        assert!(!urgent_ready_setting(Some("0")));
        assert!(!urgent_ready_setting(Some(" off ")));
        assert!(!urgent_ready_setting(Some("FALSE")));

        assert!(should_use_urgent_ready(true, true, false, false));
        assert!(!should_use_urgent_ready(false, true, false, false));
        assert!(!should_use_urgent_ready(true, false, false, false));
        assert!(!should_use_urgent_ready(true, true, true, false), "DXR must use blocking flush_urgent");
        assert!(!should_use_urgent_ready(true, true, false, true), "table_mirror must use blocking flush_urgent");
    }

    #[test]
    fn compact_non_empty_preserves_order_and_remaps_layout_seeds() {
        let e0 = Stream::new();
        let s1 = non_empty_stream();
        let e2 = Stream::new();
        let s3 = non_empty_stream();
        let e4 = Stream::new();
        let refs = [&e0, &s1, &e2, &s3, &e4];

        let (kept, idx) = compact_non_empty(&refs).expect("should compact empties");
        assert_eq!(idx.as_slice(), &[1, 3]);
        assert_eq!(kept.len(), 2);
        assert!(std::ptr::eq(kept[0], &s1));
        assert!(std::ptr::eq(kept[1], &s3));

        let seeds = vec![10u32, 20, 30, 40, 50];
        let remapped = remap_seeds(seeds, Some(&idx));
        assert_eq!(remapped.as_slice(), &[20, 40]);

        let all_empty = [&e0, &e2, &e4];
        let (kept_empty, idx_empty) = compact_non_empty(&all_empty).expect("should compact all");
        assert!(kept_empty.is_empty());
        assert!(idx_empty.is_empty());

        let dense = [&s1, &s3];
        assert!(compact_non_empty(&dense).is_none());
    }

    #[test]
    #[ignore = "CPU microbench; run with --release --run-ignored only"]
    fn bench_submit_fast_v2_compaction_and_empty_check() {
        let mut batch: Vec<Stream> = Vec::with_capacity(16);
        for i in 0..16 {
            batch.push(if i % 2 == 0 { Stream::new() } else { non_empty_stream() });
        }
        let refs: Vec<&Stream> = batch.iter().collect();
        let iters = 200_000u64;

        let t0 = Instant::now();
        let mut kept_total = 0usize;
        for _ in 0..iters {
            if let Some((kept, idx)) = compact_non_empty(&refs) {
                let seeds = vec![1u32; batch.len()];
                let remapped = remap_seeds(seeds, Some(&idx));
                kept_total = kept_total.wrapping_add(kept.len() + remapped.len());
            }
        }
        let compact_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        std::hint::black_box(kept_total);

        let all_empty = [Stream::new(), Stream::new(), Stream::new(), Stream::new()];
        let t1 = Instant::now();
        let mut skipped = 0u64;
        for _ in 0..iters {
            if can_skip_empty(&all_empty, true, false, false, true, true, true, true, 0, true, true) {
                skipped += 1;
            }
        }
        let skip_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(skipped, iters);
        println!("bench_submit_fast_v2: compact+remap={compact_ns:.1} ns/op skip_check={skip_ns:.1} ns/op");
    }
}
