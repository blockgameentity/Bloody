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
        }
        if std::mem::take(&mut self.pending[slot])
            && let Some(pool) = &self.pools[slot]
        {
            charge(pool, &mut self.ticks, self.compute, self.values[slot], slot, self.frames[slot]);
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
        self.pools[slot].as_mut()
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
        }
        for slot in range.clone() {
            if std::mem::take(&mut self.pending[slot])
                && let Some(pool) = &self.pools[slot]
            {
                charge(pool, &mut self.ticks, self.compute, self.values[slot], slot, self.frames[slot]);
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
        }
        Some(&mut self.pools[range])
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
}

static WINDOW_NOW: Mutex<Option<Window>> = Mutex::new(None);
static WINDOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Where each lane's last timed buffer ended (GPU ns), for `VICTORY_GPU_TIMESTAMPS=submit`.
static LAST_END: Mutex<[u64; 2]> = Mutex::new([0; 2]);

/// Adds a completed buffer's intervals to the window, and logs the window
/// once it is [`WINDOW`] old.
fn charge(pool: &TimestampPool, ticks: &mut Vec<u64>, compute: bool, value: u64, slot: usize, frame: u64) {
    let Some((intervals, span)) = pool.resolve_into(ticks) else {
        return;
    };
    // One interval per buffer in per-buffer mode: keep only what the previous buffers did not cover.
    let mut covered = None;
    if timestamps::mode() == timestamps::Mode::PerBuffer
        && let Some((first, last)) = span
    {
        let ns = timestamps::union_ns(&mut LAST_END.lock()[usize::from(compute)], first, last);
        covered = Some(ns as f64 * 1e-6);
    }
    let mut guard = WINDOW_NOW.lock();
    let window = guard.get_or_insert_with(|| Window {
        began: Instant::now(),
        by_pipeline: HashMap::new(),
        overflow: 0,
        hist: Default::default(),
        index: WINDOWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    });
    let mut timed_ms = 0.0;
    let arms = crate::ab::variants::on();
    for (label, ms) in intervals {
        let ms = covered.unwrap_or(ms);
        if arms {
            crate::ab::variants::interval(label, ms, frame);
        }
        timed_ms += ms;
        let entry = window.by_pipeline.entry(label).or_default();
        entry.0 += ms;
        entry.1 += 1;
        window.hist.add(ms);
    }
    window.overflow += pool.overflow();
    let done = if window.began.elapsed() >= WINDOW { guard.take() } else { None };
    drop(guard);
    if let Some((first, last)) = span {
        crate::queue_timeline::gpu_span(compute, value, slot, first, last, (timed_ms * 1000.0) as u64);
    }
    if let Some(done) = done {
        log(&done);
    }
}

fn log(window: &Window) {
    let secs = window.began.elapsed().as_secs_f64();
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
                match label {
                    timestamps::START => text.push_str("(before the first bind / after the last)"),
                    timestamps::GROUP => text.push_str("(tail group)"),
                    0 => text.push_str("(no pipeline bound)"),
                    _ => crate::frame_dump::write_label(&mut text, label),
                }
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
