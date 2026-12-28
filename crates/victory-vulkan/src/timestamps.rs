//! GPU time per pipeline (`VICTORY_GPU_TIMESTAMPS=1`).
//!
//! One `VK_QUERY_TYPE_TIMESTAMP` pool per command buffer. [`Stream::record_with`]
//! (crate::stream::Stream::record_with) writes a mark at the start of the
//! buffer, before every pipeline bind and at the end; the time between two
//! marks is when the GPU finished the commands in between (`ALL_COMMANDS`),
//! and it is charged to the pipeline bound at the first of them. That covers
//! every draw, dispatch, barrier and pass load/store without pass bookkeeping
//! and fits in [`POOL_SLOTS`] marks per buffer (the rest are counted, not
//! timed). The owner reads the pool back once the submission has completed.

use std::sync::OnceLock;

use ash::vk;

use crate::device::Device;

/// Number of timestamp slots per pool: marks per command buffer.
pub const POOL_SLOTS: u32 = 8192;

/// The label of the interval before the buffer's first bind.
pub const START: u64 = u64::MAX - 1;

/// The label of an interval that holds consecutive binds of pipelines outside the hot set
/// (`VICTORY_GPU_TS_HOT`): they share one mark, so there is one mark per hot/tail transition
/// instead of one per bind.
pub const GROUP: u64 = u64::MAX - 2;

/// `VICTORY_GPU_TS_HOT=<n>` (0 = off, the default): after the first window only the `n` busiest pipelines
/// of the previous windows get a mark of their own; runs of other binds are one `GROUP` interval. This
/// removes most marks (`report.txt` `timestamp marks N/frame`, and `perf tail`'s marks/frame) while the
/// heavy kernels keep their exact times; the tail is measured as one lump, and its size is the question.
/// A mark costs far less than the drain its stage name suggests ([`mark_stage`]).
pub fn hot_top() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_GPU_TS_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

static HOT: parking_lot::RwLock<Option<std::collections::HashSet<u64>>> = parking_lot::RwLock::new(None);

/// Replaces the hot set (the busiest labels of the window just logged).
pub fn set_hot(labels: impl IntoIterator<Item = u64>) {
    *HOT.write() = Some(labels.into_iter().collect());
}

/// Back to marking every bind (the next window is a full-resolution one).
pub fn clear_hot() {
    *HOT.write() = None;
}

/// The label a mark is written with: itself, or [`GROUP`] when the hot set is known and does not hold it.
/// [`START`] and the first window (no set yet) always keep their own label.
pub fn folded(label: u64) -> u64 {
    if hot_top() == 0 {
        return label;
    }
    fold_with(HOT.read().as_ref(), label, true)
}

fn fold_with(hot: Option<&std::collections::HashSet<u64>>, label: u64, on: bool) -> u64 {
    match hot {
        Some(set) if on && label != START && !set.contains(&label) => GROUP,
        _ => label,
    }
}

/// What `VICTORY_GPU_TIMESTAMPS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// No marks.
    Off,
    /// `1`: a mark before every pipeline bind, to say which pipeline the time goes to. Each is an
    /// `ALL_COMMANDS` write: later work does not wait for it, but overlapped work is charged to whichever
    /// job finishes last. About 0-0.3 ms a frame in all (w308/w309 against w314).
    PerBind,
    /// `submit`: two marks per command buffer (`TOP_OF_PIPE` first, `BOTTOM_OF_PIPE` last) and
    /// nothing between, so nothing inside the buffer waits for the profiler. The GPU frame of a plain
    /// load: the time of each buffer, with overlap between consecutive buffers counted once
    /// ([`union_ns`]). No time by pipeline.
    PerBuffer,
}

/// [`Mode`] of one `VICTORY_GPU_TIMESTAMPS` value (`None` = unset).
pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::PerBind,
        Some("submit") => Mode::PerBuffer,
        _ => Mode::Off,
    }
}

/// The mode of this process.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_GPU_TIMESTAMPS").ok().as_deref()))
}

/// How a command buffer that begins now is marked: [`mode`], or the other of its two ways in an arm of the in-run A/B
/// (which cannot turn marks on or off).
fn recording_mode() -> Mode {
    use victory_core::ab::live::{self, Live};
    match (mode(), live::number(Live::GpuTimestamps)) {
        (Mode::Off, _) => Mode::Off,
        (own, None) => own,
        (_, Some(live::MARKS_PER_BUFFER)) => Mode::PerBuffer,
        (_, Some(_)) => Mode::PerBind,
    }
}

/// Whether GPU timestamps are enabled.
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// The nanoseconds of the span `first..last` not already covered by an earlier one that ended at
/// `*end`, which moves to the later of the two. Spans must arrive in the order they started
/// (one queue's command buffers, read back in submission order).
pub fn union_ns(end: &mut u64, first: u64, last: u64) -> u64 {
    let new = last.saturating_sub(first.max(*end));
    *end = (*end).max(last);
    new
}

/// The stage a mark is written at (`VICTORY_GPU_TIMESTAMP_STAGE`): `all` (default) is
/// `ALL_COMMANDS`: the value is written once every earlier command has finished. A timestamp write
/// makes no later command wait, and `BOTTOM_OF_PIPE` means the same first scope in synchronization2.
/// `top` is `TOP_OF_PIPE` (the mark waits for nothing, so an interval is the time the command
/// processor took to reach the next bind, not the time the work took).
/// Measured on the RTX 4090 with five real kernels (gate G22, 2026-12-20): a mark per dispatch adds
/// 0.04 us at `ALL_COMMANDS` or `BOTTOM_OF_PIPE` and 2.61 us at `TOP_OF_PIPE`, so the default is
/// both the cheapest and the accurate one.
pub fn mark_stage() -> vk::PipelineStageFlags2 {
    static STAGE: OnceLock<vk::PipelineStageFlags2> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_GPU_TIMESTAMP_STAGE").as_deref().map(str::trim) {
        Ok("top") => vk::PipelineStageFlags2::TOP_OF_PIPE,
        Ok("bottom") => vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        _ => vk::PipelineStageFlags2::ALL_COMMANDS,
    })
}

/// Converts a pair of raw GPU timestamp ticks and `timestamp_period` (ns/tick)
/// into elapsed milliseconds.
pub fn ticks_to_ms(start: u64, end: u64, period_ns: f32) -> f64 {
    let delta = end.saturating_sub(start) as f64;
    (delta * f64::from(period_ns)) * 1e-6
}

/// The intervals between consecutive marks, each charged to the label of the
/// mark that opened it: `(label, ms)`.
pub fn intervals(labels: &[u64], ticks: &[u64], period_ns: f32) -> Vec<(u64, f64)> {
    interval_iter(labels, ticks, period_ns).collect()
}

fn interval_iter<'a>(
    labels: &'a [u64],
    ticks: &'a [u64],
    period_ns: f32,
) -> impl Iterator<Item = (u64, f64)> + 'a {
    labels
        .iter()
        .zip(ticks.windows(2))
        .map(move |(&label, pair)| (label, ticks_to_ms(pair[0], pair[1], period_ns)))
}

fn span_ns(ticks: &[u64], period_ns: f32) -> Option<(u64, u64)> {
    let [first, .., last] = ticks else { return None };
    let ns = |t: u64| (t as f64 * f64::from(period_ns)) as u64;
    Some((ns(*first), ns(*last)))
}

/// The device was made with `hostQueryReset` (set at its creation).
pub(crate) static HOST_RESET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Owned `VkQueryPool` of marks for one command buffer.
pub struct TimestampPool {
    device: crate::device::DeviceTable,
    pool: vk::QueryPool,
    period_ns: f32,
    /// What each written mark opens: a pipeline handle, or [`START`].
    labels: Vec<u64>,
    /// Marks that did not fit in this buffer's pool.
    overflow: u64,
    /// Queries of the pool that may hold a value: what the next reset has to clear.
    dirty: u32,
    /// How the last recording was marked, settled at its [`reset`](Self::reset).
    per_buffer: bool,
    /// `VICTORY_DRAW_STATS`: the draw queries of the same command buffer.
    pub(crate) draws: Option<Box<crate::draw_stats::pools::DrawStats>>,
}

impl TimestampPool {
    /// Creates a `POOL_SLOTS` timestamp query pool on `device`.
    pub fn new(device: &Device) -> Result<Self, String> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(POOL_SLOTS);
        // SAFETY: valid create info on live device.
        let pool = unsafe { device.device().create_query_pool(&info, None) }
            .map_err(|e| format!("vkCreateQueryPool (timestamps): {e}"))?;
        // SAFETY: `physical()` belongs to `instance()`.
        let props = unsafe { device.instance().get_physical_device_properties(device.physical()) };
        Ok(Self {
            device: crate::device::DeviceTable::of(device.device()),
            pool,
            period_ns: props.limits.timestamp_period,
            labels: Vec::new(),
            overflow: 0,
            dirty: POOL_SLOTS,
            per_buffer: false,
            draws: None,
        })
    }

    pub(crate) fn raw_device(&self) -> &ash::Device {
        &self.device
    }

    pub(crate) fn period_ns(&self) -> f32 {
        self.period_ns
    }

    /// Whether the last recording has only its first and last mark ([`Mode::PerBuffer`]).
    pub fn per_buffer(&self) -> bool {
        self.per_buffer
    }

    /// How many marks the last recording wrote.
    pub(crate) fn marks_len(&self) -> usize {
        self.labels.len()
    }

    /// [`Self::mark`], and the mark that now holds what follows; `None` when it did not fit.
    pub(crate) fn mark_at(&mut self, cb: vk::CommandBuffer, label: u64) -> Option<u32> {
        self.mark(cb, label);
        (self.labels.last() == Some(&label)).then(|| self.labels.len() as u32 - 1)
    }

    /// The last recording is not submitted: a reset it held has not run, so the next one clears everything.
    pub(crate) fn discarded(&mut self) {
        self.labels.clear();
        self.dirty = POOL_SLOTS;
    }

    /// Resets the pool at the start of a command buffer and writes the first
    /// mark.
    pub fn reset(&mut self, cb: vk::CommandBuffer) {
        let written = std::mem::replace(&mut self.dirty, 0).max(self.labels.len() as u32);
        self.labels.clear();
        self.overflow = 0;
        self.per_buffer = recording_mode() == Mode::PerBuffer;
        // Only what the last use wrote, and on the CPU where it can: every command buffer cleared all 8,192 queries on the GPU,
        // which showed as idle time between command buffers (G28).
        if HOST_RESET.load(std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: `hostQueryReset` is enabled, and the pool's last command buffer has completed: its slot is recorded again.
            unsafe { self.device.reset_query_pool(self.pool, 0, written) };
        } else {
            // SAFETY: `cb` is recording and outside a render pass.
            unsafe { self.device.cmd_reset_query_pool(cb, self.pool, 0, written) };
        }
        self.mark(cb, START);
    }

    /// Writes a mark: the commands recorded after it, up to the next mark, are
    /// charged to `label`. Allowed inside a rendering pass.
    pub fn mark(&mut self, cb: vk::CommandBuffer, label: u64) {
        let per_buffer = self.per_buffer;
        if per_buffer && label != START {
            return;
        }
        let label = folded(label);
        if label != START && self.labels.last().copied() == Some(label) {
            return;
        }
        let q = self.labels.len() as u32;
        if q >= POOL_SLOTS {
            self.overflow += 1;
            return;
        }
        crate::barrier_census::timestamp_mark();
        let stage = match (per_buffer, q) {
            (false, _) => mark_stage(),
            // Nothing waits for either: the first is written as the buffer is reached, the last
            // once the buffer's work has finished.
            (true, 0) => vk::PipelineStageFlags2::TOP_OF_PIPE,
            (true, _) => vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        };
        // SAFETY: `cb` is recording and `q < POOL_SLOTS`.
        unsafe {
            self.device.cmd_write_timestamp2(cb, stage, self.pool, q);
        }
        self.labels.push(label);
    }

    /// Closes the last interval: the buffer's final mark.
    pub fn finish(&mut self, cb: vk::CommandBuffer) {
        self.mark(cb, START);
    }

    /// Marks that did not fit.
    pub fn overflow(&self) -> u64 {
        self.overflow
    }

    /// Reads the marks back once the submission has completed: `(label, ms)`
    /// per interval, or `None` while any is not available (a buffer whose
    /// recording failed part way, or one not yet run). Never waits.
    pub fn resolve(&self) -> Option<Vec<(u64, f64)>> {
        self.resolve_span().map(|(v, _)| v)
    }

    /// [`resolve`](Self::resolve), plus the buffer's first and last mark in
    /// GPU nanoseconds (`None` with fewer than two marks): what the queue
    /// timeline (`victory-gpu::queue_timeline`) compares across submissions.
    #[allow(clippy::type_complexity)]
    pub fn resolve_span(&self) -> Option<(Vec<(u64, f64)>, Option<(u64, u64)>)> {
        let mut scratch = Vec::new();
        let (times, span) = self.resolve_into(&mut scratch)?;
        Some((times.collect(), span))
    }

    /// Reads into caller-owned storage shared across sequential pool reads.
    /// Only the written prefix contributes intervals, even after a larger buffer.
    #[allow(clippy::type_complexity)]
    pub fn resolve_into<'a>(
        &'a self,
        scratch: &'a mut Vec<u64>,
    ) -> Option<(impl Iterator<Item = (u64, f64)> + 'a, Option<(u64, u64)>)> {
        let n = self.labels.len();
        let raw = if n < 2 {
            &[][..]
        } else {
            if scratch.len() < n {
                scratch.resize(n, 0);
            }
            let raw = &mut scratch[..n];
            // SAFETY: exactly n query slots are read, and n <= POOL_SLOTS.
            unsafe {
                self.device.get_query_pool_results(self.pool, 0, raw, vk::QueryResultFlags::TYPE_64)
            }.ok()?;
            &raw[..]
        };
        Some((interval_iter(&self.labels, raw, self.period_ns), span_ns(raw, self.period_ns)))
    }

    /// Every mark as `(GPU nanoseconds, label)`, from the ticks [`Self::resolve_into`] just read into `ticks`.
    pub fn marks<'a>(&'a self, ticks: &'a [u64]) -> impl Iterator<Item = (u64, u64)> + 'a {
        let n = if self.labels.len() < 2 { 0 } else { self.labels.len() };
        // An `f64` holds today's nanoseconds only to 256 ns: a 1 ns tick stays an integer.
        let ns = move |t: u64| if self.period_ns == 1.0 { t } else { (t as f64 * f64::from(self.period_ns)) as u64 };
        ticks.iter().take(n).zip(&self.labels).map(move |(&t, &label)| (ns(t), label))
    }
}

impl Drop for TimestampPool {
    fn drop(&mut self) {
        // SAFETY: this struct owns `pool` on `device`.
        unsafe { self.device.destroy_query_pool(self.pool, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_timestamp_ticks_to_ms() {
        // 1 ns/tick, 1_500_000 ticks = 1.5 ms
        assert!((ticks_to_ms(100, 1_500_100, 1.0) - 1.5).abs() < 1e-6);
        assert_eq!(ticks_to_ms(500, 100, 1.0), 0.0);
    }

    #[test]
    fn span_and_intervals_exclude_stale_tail_and_final_label() {
        let scratch = [8, 24, 20, 900_000];
        let ticks = &scratch[..3];
        assert_eq!(span_ns(&[], 0.5), None);
        assert_eq!(span_ns(&ticks[..1], 0.5), None);
        assert_eq!(span_ns(ticks, 0.5), Some((4, 10)));
        let times: Vec<_> = interval_iter(&[START, 123, START], ticks, 0.5).collect();
        assert_eq!(times, [(START, 8e-6), (123, 0.0)]);
    }

    #[test]
    fn a_tail_bind_shares_one_mark_with_its_neighbours_only_when_the_switch_is_on() {
        // The switch is read once per process: this test runs with it off, so folding is the identity;
        // the folding rule itself is checked through `fold_with`.
        assert_eq!(folded(0xA), 0xA);
        let hot: std::collections::HashSet<u64> = [1, 2].into_iter().collect();
        assert_eq!(fold_with(Some(&hot), 3, true), GROUP);
        assert_eq!(fold_with(Some(&hot), 1, true), 1);
        assert_eq!(fold_with(Some(&hot), START, true), START);
        assert_eq!(fold_with(None, 3, true), 3, "the first window marks everything");
        assert_eq!(fold_with(Some(&hot), 3, false), 3, "off");
        // binds 1, 3, 4, 0 (a null bind), 2: marks at 1, GROUP (once), 2.
        let labels: Vec<u64> = [1, 3, 4, 0, 2].iter().map(|&l| fold_with(Some(&hot), l, true)).collect();
        let mut written = Vec::new();
        for l in labels {
            if written.last() != Some(&l) {
                written.push(l);
            }
        }
        assert_eq!(written, [1, GROUP, 2]);
    }

    #[test]
    fn an_arm_changes_how_buffers_are_marked_but_never_whether() {
        use victory_core::ab::live::{self, Live};
        // The variable is not set in tests: an arm turns nothing on.
        if mode() == Mode::Off {
            let _guard = crate::command::attach_general::test_guard();
            struct ResetLive;
            impl Drop for ResetLive {
                fn drop(&mut self) {
                    live::set(Live::GpuTimestamps, None);
                    live::latch();
                }
            }
            let _reset = ResetLive;
            live::set(Live::GpuTimestamps, Some(live::MARKS_PER_BIND));
            live::latch();
            assert_eq!(recording_mode(), Mode::Off);
        }
    }

    #[test]
    fn overlapping_buffers_are_counted_once_and_gaps_not_at_all() {
        assert_eq!(parse_mode(Some("1")), Mode::PerBind);
        assert_eq!(parse_mode(Some("submit")), Mode::PerBuffer);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(None), Mode::Off);
        let mut end = 0;
        let got: Vec<u64> = [(100, 200), (150, 260), (170, 190), (300, 310)]
            .iter()
            .map(|&(a, b)| union_ns(&mut end, a, b))
            .collect();
        assert_eq!(got, [100, 60, 0, 10]);
    }

    #[test]
    fn each_interval_is_charged_to_the_mark_that_opened_it() {
        // start, bind A, bind B, end: three intervals.
        let got = intervals(&[START, 0xA, 0xB], &[0, 1_000_000, 4_000_000, 4_500_000], 1.0);
        assert_eq!(got, vec![(START, 1.0), (0xA, 3.0), (0xB, 0.5)]);
    }
}
