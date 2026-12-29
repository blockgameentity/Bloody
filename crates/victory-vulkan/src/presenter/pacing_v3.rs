//! High-refresh-rate (`144 / 240 / 300+ FPS`) 4K presentation helpers behind
//! default-OFF `VICTORY_PRESENT_144_V3=1` (`1|on|true`, cached `AtomicU8`, no
//! shader cache key change).
//!
//! Covers:
//! - Refresh-rate frame budget math with no 60 Hz / 16.67 ms clamp
//! - Mode-aware `vkAcquireNextImageKHR` hang-guard timeouts
//! - Present backlog caps for `MAILBOX`/`IMMEDIATE` vs `FIFO`/`FIFO_LATEST_READY`
//! - 1:1 matching-format `vkCmdCopyImage` fast-path gating
//! - Fixed-capacity rolling window size for present `Stats` to eliminate 1 Hz
//!   sort hitches and unbounded growth at 144–300+ FPS

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk;

/// Maximum samples retained per series in `Stats` when `VICTORY_PRESENT_144_V3=1`
/// (~13.6 s at 300 FPS, ~28.4 s at 144 FPS; constant 48 KiB total).
pub(super) const STATS_WINDOW_CAP: usize = 4096;

/// Default hang-guard acquire timeout when display refresh is unknown (250 ms).
pub(super) const DEFAULT_ACQUIRE_TIMEOUT_NS: u64 = 250_000_000;

/// Lower bound for scaled FIFO acquire hang-guard timeouts (25 ms).
const MIN_FIFO_ACQUIRE_TIMEOUT_NS: u64 = 25_000_000;

/// Whether `VICTORY_PRESENT_144_V3` is enabled (default OFF; `1|on|true` enables).
#[inline]
pub fn present_144_v3_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_present_144_v3(&ON),
    }
}

#[cold]
fn init_present_144_v3(slot: &AtomicU8) -> bool {
    let on = present_144_v3_setting(std::env::var("VICTORY_PRESENT_144_V3").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            "VICTORY_PRESENT_144_V3=1: split dst barrier, direct copy fast-path, and bounded stats window enabled"
        );
    }
    on
}

pub(crate) fn present_144_v3_setting(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Target frame interval in nanoseconds for `refresh_hz`.
///
/// Returns `0` for uncapped (`refresh_hz == 0`). Never clamps to 60 Hz / 16.67 ms:
/// - 60 Hz -> `16_666_666` ns
/// - 144 Hz -> `6_944_444` ns
/// - 240 Hz -> `4_166_666` ns
/// - 300 Hz -> `3_333_333` ns
/// - 360 Hz -> `2_777_777` ns
#[inline]
pub const fn target_frame_interval_ns(refresh_hz: u32) -> u64 {
    if refresh_hz == 0 {
        0
    } else {
        1_000_000_000 / refresh_hz as u64
    }
}

/// `vkAcquireNextImageKHR` hang-guard timeout in nanoseconds for `mode` and `refresh_hz`.
///
/// Under `v3`:
/// - `MAILBOX` / `IMMEDIATE` are strictly non-blocking (`0` ns).
/// - `FIFO` / `FIFO_LATEST_READY` / `FIFO_RELAXED` scale to `4 * interval`, clamped
///   to `[25 ms, 250 ms]` when `refresh_hz > 0`, else `250 ms`.
#[inline]
pub const fn acquire_timeout_ns(mode: vk::PresentModeKHR, refresh_hz: u32, v3: bool) -> u64 {
    if !v3 {
        return DEFAULT_ACQUIRE_TIMEOUT_NS;
    }
    if matches!(
        mode,
        vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE
    ) {
        return 0;
    }
    let interval = target_frame_interval_ns(refresh_hz);
    if interval == 0 {
        return DEFAULT_ACQUIRE_TIMEOUT_NS;
    }
    let scaled = interval.saturating_mul(4);
    if scaled < MIN_FIFO_ACQUIRE_TIMEOUT_NS {
        MIN_FIFO_ACQUIRE_TIMEOUT_NS
    } else if scaled > DEFAULT_ACQUIRE_TIMEOUT_NS {
        DEFAULT_ACQUIRE_TIMEOUT_NS
    } else {
        scaled
    }
}

/// Maximum queued (not-yet-started) presents allowed before dropping stale frames.
///
/// - `MAILBOX` / `IMMEDIATE`: `1` (minimum latency, newest frame wins).
/// - `FIFO` / `FIFO_LATEST_READY` / `FIFO_RELAXED`: `swapchain_images - 1`, clamped to `1..=2`.
#[inline]
pub const fn backlog_cap(mode: vk::PresentModeKHR, swapchain_images: usize) -> usize {
    if matches!(
        mode,
        vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE
    ) {
        return 1;
    }
    let avail = swapchain_images.saturating_sub(1);
    if avail < 1 {
        1
    } else if avail > 2 {
        2
    } else {
        avail
    }
}

/// Returns `true` when presenting `source` into `dst` can use `vkCmdCopyImage`
/// instead of `vkCmdBlitImage`: unwarped, matching format, and 1:1 full-frame fit.
#[inline]
pub const fn can_direct_copy(
    src_format: vk::Format,
    dst_format: vk::Format,
    src_extent: vk::Extent2D,
    dst_rect: (u32, u32, u32, u32),
    dst_extent: vk::Extent2D,
    warped: bool,
) -> bool {
    !warped
        && src_format.as_raw() == dst_format.as_raw()
        && src_extent.width > 0
        && src_extent.height > 0
        && dst_rect.0 == 0
        && dst_rect.1 == 0
        && dst_rect.2 == src_extent.width
        && dst_rect.3 == src_extent.height
        && dst_extent.width == src_extent.width
        && dst_extent.height == src_extent.height
}

/// Appends `value` into `buf` with bounded capacity `cap` using overwrite-in-place
/// once full (O(1), zero allocation, zero memmove).
#[inline]
pub(super) fn push_rolling(buf: &mut Vec<f32>, value: f32, cursor: usize, cap: usize) {
    if buf.len() < cap {
        buf.push(value);
    } else if cap > 0 {
        buf[cursor % cap] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_144_v3_defaults_off_and_accepts_truthy_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert!(!present_144_v3_setting(off));
        }
        for on in [
            Some("1"),
            Some(" 1 "),
            Some("on"),
            Some("ON"),
            Some("true"),
            Some("True"),
        ] {
            assert!(present_144_v3_setting(on));
        }
    }

    #[test]
    fn frame_interval_supports_high_refresh_rates_with_no_60hz_clamp() {
        assert_eq!(target_frame_interval_ns(0), 0);
        let ns_60 = target_frame_interval_ns(60);
        let ns_144 = target_frame_interval_ns(144);
        let ns_240 = target_frame_interval_ns(240);
        let ns_300 = target_frame_interval_ns(300);
        let ns_360 = target_frame_interval_ns(360);
        assert_eq!(ns_60, 16_666_666);
        assert_eq!(ns_144, 6_944_444);
        assert_eq!(ns_240, 4_166_666);
        assert_eq!(ns_300, 3_333_333);
        assert_eq!(ns_360, 2_777_777);
        assert!(ns_144 < ns_60);
        assert!(ns_240 < ns_144);
        assert!(ns_300 < ns_240);
        assert!(ns_360 < ns_300);
    }

    #[test]
    fn acquire_timeout_is_zero_for_vrr_nonblocking_and_scaled_for_fifo() {
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::IMMEDIATE, 144, false),
            DEFAULT_ACQUIRE_TIMEOUT_NS
        );
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::IMMEDIATE, 144, true),
            0
        );
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::MAILBOX, 240, true),
            0
        );
        // 144 Hz FIFO: 4 * 6.94 ms = 27.78 ms (far below 250 ms).
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::FIFO, 144, true),
            6_944_444 * 4
        );
        // 300 Hz FIFO: 4 * 3.33 ms = 13.33 ms, clamped to 25 ms hang guard.
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::FIFO, 300, true),
            MIN_FIFO_ACQUIRE_TIMEOUT_NS
        );
        // Unknown refresh rate retains safe 250 ms fallback.
        assert_eq!(
            acquire_timeout_ns(vk::PresentModeKHR::FIFO, 0, true),
            DEFAULT_ACQUIRE_TIMEOUT_NS
        );
    }

    #[test]
    fn backlog_cap_minimizes_latency_for_immediate_and_mailbox() {
        assert_eq!(backlog_cap(vk::PresentModeKHR::IMMEDIATE, 4), 1);
        assert_eq!(backlog_cap(vk::PresentModeKHR::MAILBOX, 3), 1);
        assert_eq!(backlog_cap(vk::PresentModeKHR::FIFO, 2), 1);
        assert_eq!(backlog_cap(vk::PresentModeKHR::FIFO, 3), 2);
        assert_eq!(backlog_cap(vk::PresentModeKHR::FIFO_LATEST_READY, 4), 2);
    }

    #[test]
    fn direct_copy_matches_only_unwarped_full_frame_same_format_4k() {
        let ext_4k = vk::Extent2D {
            width: 3840,
            height: 2160,
        };
        let ext_1080 = vk::Extent2D {
            width: 1920,
            height: 1080,
        };
        assert!(can_direct_copy(
            vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::Format::A2B10G10R10_UNORM_PACK32,
            ext_4k,
            (0, 0, 3840, 2160),
            ext_4k,
            false
        ));
        assert!(can_direct_copy(
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_SFLOAT,
            ext_4k,
            (0, 0, 3840, 2160),
            ext_4k,
            false
        ));
        // Warped frame must use compute output path.
        assert!(!can_direct_copy(
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_UNORM,
            ext_4k,
            (0, 0, 3840, 2160),
            ext_4k,
            true
        ));
        // Format conversion or scaling requires blit.
        assert!(!can_direct_copy(
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::A2B10G10R10_UNORM_PACK32,
            ext_4k,
            (0, 0, 3840, 2160),
            ext_4k,
            false
        ));
        assert!(!can_direct_copy(
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_UNORM,
            ext_1080,
            (0, 0, 3840, 2160),
            ext_4k,
            false
        ));
        // Letterboxed rect requires blit.
        assert!(!can_direct_copy(
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_UNORM,
            ext_4k,
            (100, 0, 3640, 2160),
            ext_4k,
            false
        ));
    }

    #[test]
    fn rolling_push_stays_bounded_with_constant_memory() {
        let mut buf = Vec::new();
        for i in 0..10_000usize {
            push_rolling(&mut buf, i as f32, i, STATS_WINDOW_CAP);
        }
        assert_eq!(buf.len(), STATS_WINDOW_CAP);
        assert_eq!(buf[0], (STATS_WINDOW_CAP * 2) as f32);
    }
}
