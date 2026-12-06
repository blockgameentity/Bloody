//! O0.1: Per-submission GPU timestamp query pool (`VICTORY_GPU_TIMESTAMPS=1`).
//!
//! Allocates a 2048-slot `VK_QUERY_TYPE_TIMESTAMP` pool for recording GPU
//! pass/dispatch/detile start+end ticks via `vkCmdWriteTimestamp2` and
//! resolving elapsed milliseconds using `limits.timestamp_period`.

use std::sync::OnceLock;

use ash::vk;

use crate::device::Device;

/// Number of timestamp slots per pool (1024 paired start/end spans).
pub const POOL_SLOTS: u32 = 2048;

/// Whether O0.1 GPU timestamps are enabled (`VICTORY_GPU_TIMESTAMPS=1`).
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

/// Owned `VkQueryPool` for GPU timestamps.
pub struct TimestampPool {
    device: ash::Device,
    pool: vk::QueryPool,
    period_ns: f32,
    next: u32,
    spans: Vec<(&'static str, u32, u32)>,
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
        let props = unsafe {
            device
                .instance()
                .get_physical_device_properties(device.physical())
        };
        Ok(Self {
            device: device.device().clone(),
            pool,
            period_ns: props.limits.timestamp_period,
            next: 0,
            spans: Vec::new(),
        })
    }

    /// Resets the pool at the start of a command buffer.
    pub fn reset(&mut self, cb: vk::CommandBuffer) {
        self.next = 0;
        self.spans.clear();
        // SAFETY: `cb` is recording and outside a render pass.
        unsafe { self.device.cmd_reset_query_pool(cb, self.pool, 0, POOL_SLOTS) };
    }

    /// Writes a `TOP_OF_PIPE` start timestamp and returns its query index.
    pub fn begin_span(&mut self, cb: vk::CommandBuffer) -> Option<u32> {
        if self.next + 2 > POOL_SLOTS {
            return None;
        }
        let q = self.next;
        self.next += 1;
        // SAFETY: `cb` is recording and `q < POOL_SLOTS`.
        unsafe {
            self.device
                .cmd_write_timestamp2(cb, vk::PipelineStageFlags2::TOP_OF_PIPE, self.pool, q);
        }
        Some(q)
    }

    /// Writes a `BOTTOM_OF_PIPE` end timestamp paired with `start_q`.
    pub fn end_span(&mut self, cb: vk::CommandBuffer, label: &'static str, start_q: u32) {
        if self.next >= POOL_SLOTS {
            return;
        }
        let end_q = self.next;
        self.next += 1;
        // SAFETY: `cb` is recording and `end_q < POOL_SLOTS`.
        unsafe {
            self.device.cmd_write_timestamp2(
                cb,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.pool,
                end_q,
            );
        }
        self.spans.push((label, start_q, end_q));
    }

    /// Resolves all recorded spans after the submission has completed on GPU.
    pub fn resolve(&self) -> Result<Vec<(&'static str, f64)>, String> {
        if self.next == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u64; self.next as usize];
        // SAFETY: `raw` holds `self.next` u64s and `self.next <= POOL_SLOTS`.
        unsafe {
            self.device.get_query_pool_results(
                self.pool,
                0,
                &mut raw,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| format!("vkGetQueryPoolResults (timestamps): {e}"))?;
        Ok(self
            .spans
            .iter()
            .map(|&(label, s, e)| (label, ticks_to_ms(raw[s as usize], raw[e as usize], self.period_ns)))
            .collect())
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
}
