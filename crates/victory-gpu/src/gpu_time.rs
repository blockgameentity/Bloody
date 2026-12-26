//! GPU time by pipeline (`VICTORY_GPU_TIMESTAMPS=1`): which shaders the card
//! spends its time in.
//!
//! The recorder gives each ring slot a [`TimestampPool`]
//! (`victory_vulkan::timestamps`), records its streams with marks at every
//! pipeline bind, and reads the slot's marks back when the slot is reused --
//! after the submission that used it has been waited for, so reading back
//! never stalls. Every [`WINDOW`] the busiest pipelines of the window are
//! logged (`GPU time by pipeline`), named by their shaders
//! (`frame_dump::write_label`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::timestamps::{self, TimestampPool};

use crate::ab::frames::Called;

/// How often the busiest pipelines are logged.
const WINDOW: Duration = Duration::from_secs(5);

/// Pipelines listed per window; `VICTORY_GPU_TIME_TOP=<n>` changes it (40 covers the world's tail).
fn top_n() -> usize {
    if crate::gpu_time_all::enabled() {
        return usize::MAX;
    }
    std::env::var("VICTORY_GPU_TIME_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(40)
}

/// One pool per ring slot, and whether its marks are still to be read.
#[derive(Default)]
pub(crate) struct Slots {
    pools: Vec<Option<TimestampPool>>,
    // Resolution is sequential, even when recording uses multiple workers.
    ticks: Vec<u64>,
    pending: Vec<bool>,
    /// The submission value each slot was last submitted with ([`Slots::submitted`]).
    values: Vec<u64>,
    /// The frame each slot was last recorded in (`crate::ab` pairs intervals by it).
    frames: Vec<u64>,
    /// When the title called for what each slot was last recorded with.
    calls: Vec<Called>,
    /// The same of the submission being recorded; `None` for one of our own, which goes with the title's next.
    pub(crate) called: Option<Called>,
    /// The async compute queue's slots, for the queue timeline's lane.
    pub(crate) compute: bool,
}

impl Slots {
    /// The pool to record `slot` with, after charging what it measured last
    /// time. `None` when timestamps are off or no pool can be made. The
    /// caller has waited for the submission that last used `slot`.
    pub(crate) fn take(&mut self, device: &victory_vulkan::device::Device, slot: usize) -> Option<&mut TimestampPool> {
        if !timestamps::enabled() {
            return None;
        }
        if self.pools.len() <= slot {
            self.pools.resize_with(slot + 1, || None);
            self.pending.resize(slot + 1, false);
            self.values.resize(slot + 1, 0);
            self.frames.resize(slot + 1, 0);
            self.calls.resize(slot + 1, Called::default());
        }
        if std::mem::take(&mut self.pending[slot])
            && let Some(pool) = &self.pools[slot]
        {
            charge(pool, &mut self.ticks, self.compute, self.values[slot], slot, self.frames[slot], self.calls[slot]);
        }
        if self.pools[slot].is_none() {
            match TimestampPool::new(device) {
                Ok(pool) => self.pools[slot] = Some(pool),
                Err(why) => {
                    tracing::warn!(%why, "GPU timestamps: no query pool");
                    return None;
                }
            }
        }
        self.pending[slot] = true;
        self.frames[slot] = crate::frame::current();
        self.calls[slot] = self.called.unwrap_or_else(crate::ab::frames::called);
        let pool = self.pools[slot].as_mut()?;
        pool.sample_draws(self.frames[slot]);
        Some(pool)
    }

    /// Prepares the timestamp pools of `range` sequentially (resolving any
    /// pending marks from prior uses) so parallel stream recording can write
    /// into disjoint slots without locking.
    pub(crate) fn prepare_many(
        &mut self,
        device: &victory_vulkan::device::Device,
        range: std::ops::Range<usize>,
    ) -> Option<&mut [Option<TimestampPool>]> {
        if !timestamps::enabled() {
            return None;
        }
        let count = range.end;
        if self.pools.len() < count {
            self.pools.resize_with(count, || None);
            self.pending.resize(count, false);
            self.values.resize(count, 0);
            self.frames.resize(count, 0);
            self.calls.resize(count, Called::default());
        }
        for slot in range.clone() {
            if std::mem::take(&mut self.pending[slot])
                && let Some(pool) = &self.pools[slot]
            {
                charge(pool, &mut self.ticks, self.compute, self.values[slot], slot, self.frames[slot], self.calls[slot]);
            }
            if self.pools[slot].is_none() {
                match TimestampPool::new(device) {
                    Ok(pool) => self.pools[slot] = Some(pool),
                    Err(why) => {
                        tracing::warn!(%why, "GPU timestamps: no query pool");
                        return None;
                    }
                }
            }
            self.pending[slot] = true;
            self.frames[slot] = crate::frame::current();
            self.calls[slot] = self.called.unwrap_or_else(crate::ab::frames::called);
            if let Some(pool) = &mut self.pools[slot] {
                pool.sample_draws(self.frames[slot]);
            }
        }
        Some(&mut self.pools[range])
    }

    /// `slot` is submitted with `pool`'s marks, recorded elsewhere, after charging what its own measured
    /// last time: `pool` is the slot's own then. As for [`Self::take`], that submission is over.
    pub(crate) fn swap(&mut self, device: &victory_vulkan::device::Device, slot: usize, pool: &mut Option<TimestampPool>) {
        if self.take(device, slot).is_some() {
            std::mem::swap(&mut self.pools[slot], pool);
        }
    }

    /// Names the submission `value` that the slots of `range` were just
    /// submitted with, so their marks can be told apart on the queue timeline.
    pub(crate) fn submitted(&mut self, range: std::ops::Range<usize>, value: u64) {
        for v in self.values.iter_mut().take(range.end).skip(range.start) {
            *v = value;
        }
    }
}

struct Window {
    began: Instant,
    by_pipeline: HashMap<u64, (f64, u64)>,
    overflow: u64,
    /// Every interval of the window by length ([`crate::gpu_time_all`]).
    hist: crate::gpu_time_all::Hist,
    index: u64,
    /// Per-lane `(first, last)` GPU nanosecond spans in `Mode::PerBuffer`,
    /// sorted and union-merged at window flush so out-of-order slot resolution
    /// never clamps older submissions to 0.
    per_buffer_spans: [Vec<(u64, u64)>; 2],
}

impl Window {
    fn new(index: u64) -> Self {
        Self {
            began: Instant::now(),
            by_pipeline: HashMap::new(),
            overflow: 0,
            hist: Default::default(),
            index,
            per_buffer_spans: [Vec::new(), Vec::new()],
        }
    }

    fn record_per_buffer(&mut self, compute: bool, first: u64, last: u64) {
        self.per_buffer_spans[usize::from(compute)].push((first, last));
    }

    /// Adds to `by_pipeline[START].0` the exact sorted-and-merged union GPU time across both lanes for all
    /// `PerBuffer` intervals collected in this window. Only buffers marked at every bind have added to it before
    /// (an in-run A/B of `VICTORY_GPU_TIMESTAMPS`). Once a window.
    fn finalize_per_buffer(&mut self) -> Option<f64> {
        if self.per_buffer_spans[0].is_empty() && self.per_buffer_spans[1].is_empty() {
            return None;
        }
        let gfx_ns = union_merged_ns(&mut self.per_buffer_spans[0]);
        let cmp_ns = union_merged_ns(&mut self.per_buffer_spans[1]);
        let union_ms = (gfx_ns.saturating_add(cmp_ns)) as f64 * 1e-6;
        self.by_pipeline.entry(timestamps::START).or_default().0 += union_ms;
        Some(union_ms)
    }
}

/// Exact union duration (ns) of possibly out-of-order, overlapping `(first, last)` intervals.
pub(crate) fn union_merged_ns(spans: &mut [(u64, u64)]) -> u64 {
    if spans.is_empty() {
        return 0;
    }
    spans.sort_unstable_by_key(|&(first, last)| (first, last));
    let mut total = 0u64;
    let mut end = 0u64;
    let mut have_active = false;
    for &(first, last) in spans.iter() {
        if last <= first {
            continue;
        }
        if !have_active || first >= end {
            total = total.saturating_add(last - first);
            end = last;
            have_active = true;
        } else if last > end {
            total = total.saturating_add(last - end);
            end = last;
        }
    }
    total
}

static WINDOW_NOW: Mutex<Option<Window>> = Mutex::new(None);
static WINDOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds a completed buffer's intervals to the window, and logs the window
/// once it is [`WINDOW`] old.
fn charge(pool: &TimestampPool, ticks: &mut Vec<u64>, compute: bool, value: u64, slot: usize, frame: u64, called: Called) {
    let Some((intervals, span)) = pool.resolve_into(ticks) else {
        return;
    };
    // The buffer's own way: an in-run A/B may have changed it since.
    let per_buffer = pool.per_buffer();
    let own_span_ns = span.map(|(first, last)| last.saturating_sub(first));
    let mut guard = WINDOW_NOW.lock();
    let window = guard.get_or_insert_with(|| {
        Window::new(WINDOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    });
    if per_buffer
        && let Some((first, last)) = span
    {
        window.record_per_buffer(compute, first, last);
    }
    let mut timed_ms = 0.0;
    let arms = crate::ab::variants::on();
    for (label, ms) in intervals {
        let ms = if per_buffer { own_span_ns.map_or(ms, |ns| ns as f64 * 1e-6) } else { ms };
        if arms {
            crate::ab::variants::interval(label, ms, frame);
        }
        timed_ms += ms;
        let entry = window.by_pipeline.entry(label).or_default();
        if !per_buffer {
            entry.0 += ms;
        }
        entry.1 += 1;
        window.hist.add(ms);
    }
    window.overflow += pool.overflow();
    let done = if window.began.elapsed() >= WINDOW { guard.take() } else { None };
    drop(guard);
    if crate::gpu_marks::enabled() {
        crate::gpu_marks::write(pool.marks(ticks), label_text);
    }
    if let Some((spans, lost)) = pool.draw_spans(ticks) {
        crate::draw_stats::add(frame, &spans, lost);
    }
    if let Some((first, last)) = span {
        if arms && !compute {
            crate::ab::frames::span(called, first, last);
        }
        let duration_us = if per_buffer {
            last.saturating_sub(first) / 1000
        } else {
            (timed_ms * 1000.0) as u64
        };
        crate::queue_timeline::gpu_span(compute, value, slot, first, last, duration_us);
    }
    if let Some(mut done) = done {
        log(&mut done);
        if crate::draw_stats::enabled() {
            crate::draw_stats::flush(done.began.elapsed().as_secs_f64());
        }
    }
}

/// What a mark stands for: the pipeline, or why there is none.
fn label_text(out: &mut String, label: u64) {
    match label {
        timestamps::START => out.push_str("(before the first bind / after the last)"),
        timestamps::GROUP => out.push_str("(tail group)"),
        0 => out.push_str("(no pipeline bound)"),
        _ if let Some(kind) = victory_vulkan::mark_kinds::name(label) => out.push_str(kind),
        _ => {
            let (part, pipeline) = victory_vulkan::repeat_probe::split(label);
            if let Some(part) = part {
                out.push_str(part);
                out.push(' ');
            }
            crate::frame_dump::write_label(out, pipeline);
        }
    }
}

fn log(window: &mut Window) {
    let secs = window.began.elapsed().as_secs_f64();
    let _ = window.finalize_per_buffer();
    let total: f64 = window.by_pipeline.values().map(|(ms, _)| ms).sum();
    let mut busiest: Vec<_> = window.by_pipeline.iter().collect();
    busiest.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let mut top = String::new();
    let shown = top_n();
    let intervals: u64 = window.hist.0.iter().map(|c| c.0).sum();
    tracing::info!(
        window_s = format_args!("{secs:.6}"),
        pipelines = window.by_pipeline.len(),
        intervals,
        hist = %window.hist.cells(),
        "GPU time intervals:"
    );
    if crate::gpu_time_all::enabled() {
        let rows: Vec<(String, f64, u64)> = busiest
            .iter()
            .map(|&(&label, &(ms, n))| {
                let mut text = String::new();
                label_text(&mut text, label);
                (text, ms, n)
            })
            .collect();
        crate::gpu_time_all::append(window.index, secs, &rows);
    }
    if let Some(n) = crate::frame_dump::views_top::asked() {
        let labels = busiest.iter().take(n).filter_map(|(raw, _)| crate::frame_dump::pipeline_label(**raw));
        crate::frame_dump::views_top::publish(labels, n);
    }
    retune_hot(window.index, &busiest);
    for (&label, &(ms, n)) in busiest.into_iter().take(shown) {
        use std::fmt::Write;
        let _ = write!(top, "\n    {ms:9.1} ms {:5.1}% x{n:<6} ", 100.0 * ms / total.max(1e-9));
        match label {
            timestamps::START => top.push_str("(before the first bind / after the last)"),
            timestamps::GROUP => top.push_str("(tail group: binds outside the hot set share one mark, VICTORY_GPU_TS_HOT)"),
            0 => top.push_str("(no pipeline bound)"),
            _ => crate::frame_dump::write_label(&mut top, label),
        }
    }
    tracing::info!(
        window_s = format_args!("{secs:.6}"),
        gpu_ms = format_args!("{total:.3}"),
        busy = format_args!("{:.0}%", 100.0 * total / (secs * 1e3)),
        unmarked_binds = window.overflow,
        "GPU time by pipeline:{top}"
    );
}

/// Every this many windows one runs unfolded, so a pipeline that became heavy (the world after the
/// loading screen) is seen and joins the hot set (`VICTORY_GPU_TS_HOT_REFRESH`, default 4).
fn refresh_every() -> u64 {
    std::env::var("VICTORY_GPU_TS_HOT_REFRESH").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(2)
}

/// `VICTORY_GPU_TS_HOT=<n>`: sets which pipelines the next window marks on their own.
fn retune_hot(index: u64, busiest: &[(&u64, &(f64, u64))]) {
    let n = timestamps::hot_top();
    if n == 0 {
        return;
    }
    if (index + 1) % refresh_every() == 0 {
        timestamps::clear_hot();
        return;
    }
    let skip = |l: u64| matches!(l, timestamps::START | timestamps::GROUP | 0);
    timestamps::set_hot(busiest.iter().map(|(l, _)| **l).filter(|l| !skip(*l)).take(n).chain(crate::ab::variants::handles()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_buffer_union_handles_out_of_order_resolution() {
        // Mirrors w241: submission 106018 resolves before older recycled slots
        // 105799, 105579, 105376. Streaming LAST_END clamps all three older slots to 0.
        let mut spans = vec![
            (40_000_000, 54_000_000), // 106018 (14 ms, arrives first)
            (26_000_000, 40_000_000), // 105799 (14 ms, arrives second)
            (13_000_000, 26_000_000), // 105579 (13 ms, arrives third)
            (0, 13_000_000),          // 105376 (13 ms, arrives fourth)
        ];
        let mut last_end = 0u64;
        let streamed_old: u64 = spans
            .iter()
            .map(|&(a, b)| timestamps::union_ns(&mut last_end, a, b))
            .sum();
        assert_eq!(streamed_old, 14_000_000, "old streaming union clamps older slots to 0");
        assert_eq!(union_merged_ns(&mut spans), 54_000_000, "exact union recovers all 54 ms");
    }

    #[test]
    fn per_buffer_union_merges_overlapping_and_nested_intervals() {
        let mut spans = vec![
            (500, 600), // disjoint
            (100, 300), // overlaps [200, 400]
            (150, 250), // nested inside [100, 300]
            (200, 400), // extends [100, 300] to 400
            (350, 350), // zero-length ignored
            (800, 700), // inverted ignored
        ];
        // Covered: [100, 400) = 300, [500, 600) = 100 -> total 400.
        assert_eq!(union_merged_ns(&mut spans), 400);
        assert_eq!(union_merged_ns(&mut []), 0);
    }

    #[test]
    fn a_window_of_both_kinds_of_buffers_counts_both() {
        let mut w = Window::new(0);
        // Marked at every bind: 1 ms before the first bind, 4 ms of a pipeline.
        w.by_pipeline.insert(timestamps::START, (1.0, 1));
        w.by_pipeline.insert(0xA, (4.0, 1));
        w.record_per_buffer(false, 10_000_000, 12_000_000);
        w.finalize_per_buffer();
        assert_eq!(w.by_pipeline.values().map(|v| v.0).sum::<f64>(), 7.0);
    }

    #[test]
    fn window_finalize_per_buffer_keeps_lanes_separate_and_sums_unions() {
        let mut w = Window::new(0);
        // Graphics lane: 10 ms + 15 ms (out-of-order, overlapping by 5 ms) = 20 ms.
        w.record_per_buffer(false, 15_000_000, 30_000_000);
        w.record_per_buffer(false, 10_000_000, 20_000_000);
        // Compute lane: 8 ms overlapping in wall time with graphics lane.
        w.record_per_buffer(true, 12_000_000, 20_000_000);
        let union_ms = w.finalize_per_buffer().expect("has per-buffer spans");
        assert!((union_ms - 28.0).abs() < 1e-6, "got {union_ms}");
        assert!((w.by_pipeline[&timestamps::START].0 - 28.0).abs() < 1e-6);
    }
}
