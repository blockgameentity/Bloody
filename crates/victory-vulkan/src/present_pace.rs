//! O15: Low-Latency Swapchain Frame Pacing (`VK_KHR_present_wait` / `VK_KHR_present_id`).
//!
//! Bounds frames in flight to 1–2 on windowed runs by waiting for `present_id - max_in_flight`
//! via `vkWaitForPresentKHR` when supported (`VICTORY_LOW_LATENCY=0` opts out).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;

/// Whether O15 low-latency frame pacing is enabled (default ON;
/// `VICTORY_LOW_LATENCY=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LOW_LATENCY").is_some_and(|v| v == "0"))
}

/// Tracks monotonically increasing `present_id`s and paces frames in flight.
pub struct PresentPacer {
    next_id: AtomicU64,
    max_in_flight: u64,
}

impl PresentPacer {
    /// Creates a pacer bounding queued presents to `max_in_flight` (clamped 1..=3).
    pub const fn new(max_in_flight: u64) -> Self {
        let clamped = if max_in_flight == 0 {
            1
        } else if max_in_flight > 3 {
            3
        } else {
            max_in_flight
        };
        Self {
            next_id: AtomicU64::new(1),
            max_in_flight: clamped,
        }
    }

    /// Allocates the next non-zero `present_id` for `VkPresentIdKHR`.
    pub fn next_present_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns the `present_id` that must complete before starting `current_id`,
    /// or `None` while still within `max_in_flight`.
    pub fn wait_target(&self, current_id: u64) -> Option<u64> {
        current_id.checked_sub(self.max_in_flight).filter(|&id| id > 0)
    }

    /// Waits on `VK_KHR_present_wait` for `wait_target(current_id)` if enabled.
    pub fn wait_if_needed(
        &self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        current_id: u64,
        timeout_ns: u64,
    ) -> Result<(), String> {
        if !enabled() {
            return Ok(());
        }
        let Some(target) = self.wait_target(current_id) else {
            return Ok(());
        };
        let ext = ash::khr::present_wait::Device::load(device.instance(), device.device());
        // SAFETY: caller ensures `VK_KHR_present_wait` is enabled on `device`
        // and `swapchain` is live.
        unsafe { ext.wait_for_present(swapchain, target, timeout_ns) }
            .map_err(|e| format!("vkWaitForPresentKHR: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_bounded_present_wait_targets() {
        let p = PresentPacer::new(2);
        assert_eq!(p.wait_target(1), None);
        assert_eq!(p.wait_target(2), None);
        assert_eq!(p.wait_target(3), Some(1));
        assert_eq!(p.wait_target(10), Some(8));
    }
}
