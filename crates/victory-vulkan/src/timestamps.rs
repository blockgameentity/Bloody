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
pub const POOL_SLOTS: u32 = 2048;

/// The label of the interval before the buffer's first bind.
pub const START: u64 = u64::MAX - 1;

/// Whether GPU timestamps are enabled (`VICTORY_GPU_TIMESTAMPS=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMESTAMPS").is_some_and(|v| v == "1"))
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
    labels
        .iter()
        .zip(ticks.windows(2))
        .map(|(&label, pair)| (label, ticks_to_ms(pair[0], pair[1], period_ns)))
        .collect()
}

/// Owned `VkQueryPool` of marks for one command buffer.
pub struct TimestampPool {
    device: ash::Device,
    pool: vk::QueryPool,
    period_ns: f32,
    /// What each written mark opens: a pipeline handle, or [`START`].
    labels: Vec<u64>,
    /// Marks that did not fit in this buffer's pool.
    overflow: u64,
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
            device: device.device().clone(),
            pool,
            period_ns: props.limits.timestamp_period,
            labels: Vec::new(),
            overflow: 0,
        })
    }

    /// Resets the pool at the start of a command buffer and writes the first
    /// mark.
    pub fn reset(&mut self, cb: vk::CommandBuffer) {
        self.labels.clear();
        self.overflow = 0;
        // SAFETY: `cb` is recording and outside a render pass.
        unsafe { self.device.cmd_reset_query_pool(cb, self.pool, 0, POOL_SLOTS) };
        self.mark(cb, START);
    }

    /// Writes a mark: the commands recorded after it, up to the next mark, are
    /// charged to `label`. Allowed inside a rendering pass.
    pub fn mark(&mut self, cb: vk::CommandBuffer, label: u64) {
        let q = self.labels.len() as u32;
        if q >= POOL_SLOTS {
            self.overflow += 1;
            return;
        }
        // SAFETY: `cb` is recording and `q < POOL_SLOTS`.
        unsafe {
            self.device
                .cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, q);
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
    pub fn resolve_span(&self) -> Option<(Vec<(u64, f64)>, Option<(u64, u64)>)> {
        let n = self.labels.len();
        if n < 2 {
            return Some((Vec::new(), None));
        }
        let mut raw = vec![0u64; n];
        // SAFETY: `raw` holds `n` u64s and `n <= POOL_SLOTS`.
        unsafe { self.device.get_query_pool_results(self.pool, 0, &mut raw, vk::QueryResultFlags::TYPE_64) }.ok()?;
        let ns = |t: u64| (t as f64 * f64::from(self.period_ns)) as u64;
        let span = Some((ns(raw[0]), ns(raw[n - 1])));
        Some((intervals(&self.labels[..n - 1], &raw, self.period_ns), span))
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
    fn each_interval_is_charged_to_the_mark_that_opened_it() {
        // start, bind A, bind B, end: three intervals.
        let got = intervals(&[START, 0xA, 0xB], &[0, 1_000_000, 4_000_000, 4_500_000], 1.0);
        assert_eq!(got, vec![(START, 1.0), (0xA, 3.0), (0xB, 0.5)]);
    }
}
