//! NVIDIA Reflex 2 (`VK_NV_low_latency2` + Frame Warp) presenter integration.
//!
//! Manages live Reflex mode (`Off | On | Boost | Reflex2 | Reflex2Boost`),
//! Frame Warp mode (`Off | Auto | On`), the `VK_NV_low_latency2` timeline
//! sleep semaphore, per-frame `vkLatencySleepNV`, full `VkLatencyMarkerNV`
//! lifecycle (including out-of-band Frame Warp submit/present markers), and
//! `vkGetLatencyTimingsNV` PC-latency telemetry.
//!
//! Non-NVIDIA GPUs skip `VK_NV_low_latency2` cleanly with zero driver calls
//! while still supporting the portable Vulkan compute Frame Warp pass when
//! requested.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;
use ash::vk::Handle as _;

use crate::device::Device;

/// User-facing Reflex 2 mode (`VICTORY_REFLEX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ReflexMode {
    #[default]
    Off = 0,
    On = 1,
    Boost = 2,
    Reflex2 = 3,
    Reflex2Boost = 4,
}

impl ReflexMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => Some(Self::Off),
            "1" | "on" | "true" | "low_latency" => Some(Self::On),
            "boost" | "on+boost" | "on_boost" => Some(Self::Boost),
            "2" | "reflex2" | "framewarp" | "frame_warp" => Some(Self::Reflex2),
            "reflex2_boost" | "reflex2+boost" | "2_boost" => Some(Self::Reflex2Boost),
            _ => None,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::On,
            2 => Self::Boost,
            3 => Self::Reflex2,
            4 => Self::Reflex2Boost,
            _ => Self::Off,
        }
    }

    pub const fn low_latency(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn boost(self) -> bool {
        matches!(self, Self::Boost | Self::Reflex2Boost)
    }

    pub const fn implies_frame_warp(self) -> bool {
        matches!(self, Self::Reflex2 | Self::Reflex2Boost)
    }
}

/// User-facing Frame Warp backend preference (`VICTORY_FRAME_WARP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FrameWarpMode {
    #[default]
    Auto = 0,
    Off = 1,
    On = 2,
}

impl FrameWarpMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" | "latewarp" => Some(Self::Auto),
            "0" | "off" | "false" => Some(Self::Off),
            "1" | "on" | "true" | "vulkan" => Some(Self::On),
            _ => None,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Off,
            2 => Self::On,
            _ => Self::Auto,
        }
    }
}

static REFLEX_MODE: AtomicU8 = AtomicU8::new(0);
static FRAME_WARP_MODE: AtomicU8 = AtomicU8::new(0);
static ENV_INIT: OnceLock<()> = OnceLock::new();

static SLEEPS: AtomicU64 = AtomicU64::new(0);
static MARKERS: AtomicU64 = AtomicU64::new(0);
static LAST_LATENCY_US: AtomicU64 = AtomicU64::new(0);
static LOW_LATENCY2_ACTIVE: AtomicU8 = AtomicU8::new(0);

/// Initializes Reflex 2 & Frame Warp live switches from `VICTORY_REFLEX` and
/// `VICTORY_FRAME_WARP` environment variables (idempotent).
pub fn init_from_env() {
    ENV_INIT.get_or_init(|| {
        if let Ok(raw) = std::env::var("VICTORY_REFLEX")
            && let Some(m) = ReflexMode::from_name(&raw)
        {
            REFLEX_MODE.store(m as u8, Relaxed);
        }
        if let Ok(raw) = std::env::var("VICTORY_FRAME_WARP")
            && let Some(m) = FrameWarpMode::from_name(&raw)
        {
            FRAME_WARP_MODE.store(m as u8, Relaxed);
        }
        let r = ReflexMode::from_u8(REFLEX_MODE.load(Relaxed));
        let fw = match FrameWarpMode::from_u8(FRAME_WARP_MODE.load(Relaxed)) {
            FrameWarpMode::On => true,
            FrameWarpMode::Auto => r.implies_frame_warp(),
            FrameWarpMode::Off => false,
        };
        if r.low_latency() || fw {
            tracing::info!(reflex = ?r, frame_warp = fw, "NVIDIA Reflex 2 configured from env");
        }
    });
}

/// Live-updates `VICTORY_REFLEX` from settings UI or runtime config.
pub fn set_reflex_mode_name(name: &str) {
    init_from_env();
    if let Some(m) = ReflexMode::from_name(name) {
        REFLEX_MODE.store(m as u8, Relaxed);
    }
}

/// Live-updates `VICTORY_FRAME_WARP` from settings UI or runtime config.
pub fn set_frame_warp_mode_name(name: &str) {
    init_from_env();
    if let Some(m) = FrameWarpMode::from_name(name) {
        FRAME_WARP_MODE.store(m as u8, Relaxed);
    }
}

#[inline]
pub fn reflex_mode() -> ReflexMode {
    init_from_env();
    ReflexMode::from_u8(REFLEX_MODE.load(Relaxed))
}

#[inline]
pub fn frame_warp_mode() -> FrameWarpMode {
    init_from_env();
    FrameWarpMode::from_u8(FRAME_WARP_MODE.load(Relaxed))
}

/// True whenever Frame Warp should run on presented frames:
/// - `VICTORY_FRAME_WARP=on`, OR
/// - `VICTORY_FRAME_WARP=auto` (default) with `VICTORY_REFLEX=reflex2|reflex2_boost`.
#[inline]
pub fn frame_warp_active() -> bool {
    match frame_warp_mode() {
        FrameWarpMode::On => true,
        FrameWarpMode::Auto => reflex_mode().implies_frame_warp(),
        FrameWarpMode::Off => false,
    }
}

/// Telemetry snapshot for diagnostics/counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReflexTelemetry {
    pub mode: ReflexMode,
    pub frame_warp_active: bool,
    pub low_latency2_active: bool,
    pub sleeps: u64,
    pub markers: u64,
    pub last_pc_latency_us: u64,
}

pub fn telemetry() -> ReflexTelemetry {
    ReflexTelemetry {
        mode: reflex_mode(),
        frame_warp_active: frame_warp_active(),
        low_latency2_active: LOW_LATENCY2_ACTIVE.load(Relaxed) != 0,
        sleeps: SLEEPS.load(Relaxed),
        markers: MARKERS.load(Relaxed),
        last_pc_latency_us: LAST_LATENCY_US.load(Relaxed),
    }
}

/// `VkLatencyMarkerNV` integer values from `VK_NV_low_latency2`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    SimulationStart = 0,
    SimulationEnd = 1,
    RenderSubmitStart = 2,
    RenderSubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
    InputSample = 6,
    OutOfBandRenderSubmitStart = 8,
    OutOfBandRenderSubmitEnd = 9,
    OutOfBandPresentStart = 10,
    OutOfBandPresentEnd = 11,
}

/// Per-`Presenter` Reflex 2 state owning the timeline sleep semaphore.
pub(super) struct ReflexState {
    sleep_sem: vk::Semaphore,
    sleep_value: u64,
    present_id: u64,
    applied_swapchain: u64,
    applied_mode: Option<ReflexMode>,
}

impl Default for ReflexState {
    fn default() -> Self {
        Self {
            sleep_sem: vk::Semaphore::null(),
            sleep_value: 0,
            present_id: 0,
            applied_swapchain: 0,
            applied_mode: None,
        }
    }
}

impl ReflexState {
    /// Applies any changed Reflex mode to `swapchain` and runs `vkLatencySleepNV`
    /// plus `SIMULATION_START` / `INPUT_SAMPLE` markers for the new frame.
    pub(super) fn begin_frame(&mut self, device: &Device, swapchain: vk::SwapchainKHR) -> u64 {
        let mode = reflex_mode();
        let sc_raw = swapchain.as_raw();
        let ll2 = device.low_latency2_enabled() && sc_raw != 0;
        LOW_LATENCY2_ACTIVE.store(u8::from(ll2 && mode.low_latency()), Relaxed);
        if !ll2 {
            return 0;
        }
        if self.applied_swapchain != sc_raw || self.applied_mode != Some(mode) {
            match device.set_latency_sleep_mode_nv(sc_raw, mode.low_latency(), mode.boost(), 0) {
                Ok(()) => {
                    tracing::info!(
                        mode = ?mode,
                        low_latency = mode.low_latency(),
                        boost = mode.boost(),
                        frame_warp = frame_warp_active(),
                        "VK_NV_low_latency2 sleep mode applied"
                    );
                }
                Err(why) => {
                    tracing::warn!(%why, "vkSetLatencySleepModeNV failed");
                }
            }
            self.applied_swapchain = sc_raw;
            self.applied_mode = Some(mode);
        }
        if !mode.low_latency() {
            return 0;
        }
        if self.sleep_sem == vk::Semaphore::null() {
            let mut ty =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let info = vk::SemaphoreCreateInfo {
                p_next: std::ptr::from_mut(&mut ty).cast(),
                ..Default::default()
            };
            // SAFETY: valid device and p_next chain.
            match unsafe { device.device().create_semaphore(&info, None) } {
                Ok(sem) => self.sleep_sem = sem,
                Err(e) => {
                    tracing::warn!(%e, "reflex timeline semaphore creation failed");
                    return 0;
                }
            }
        }
        self.sleep_value += 1;
        let val = self.sleep_value;
        if let Err(why) = device.latency_sleep_nv(sc_raw, self.sleep_sem.as_raw(), val) {
            tracing::debug!(%why, "vkLatencySleepNV skipped");
        } else {
            // Wait for the driver's sleep signal (bounded at 100 ms so a driver quirk never hangs).
            let sems = [self.sleep_sem];
            let vals = [val];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: `sleep_sem` is a live timeline semaphore owned by `self`.
            let _ = unsafe { device.device().wait_semaphores(&wait, 100_000_000) };
            SLEEPS.fetch_add(1, Relaxed);
        }
        self.present_id += 1;
        let pid = self.present_id;
        self.mark(device, swapchain, pid, Marker::SimulationStart);
        self.mark(device, swapchain, pid, Marker::InputSample);
        pid
    }

    pub(super) fn mark(
        &self,
        device: &Device,
        swapchain: vk::SwapchainKHR,
        present_id: u64,
        marker: Marker,
    ) {
        mark_present(device, swapchain, present_id, marker);
    }

    /// Samples latest driver-reported PC latency timings periodically.
    pub(super) fn poll_timings(&self, device: &Device, swapchain: vk::SwapchainKHR, present_id: u64) {
        if present_id == 0 || !present_id.is_multiple_of(30) || !device.low_latency2_enabled() {
            return;
        }
        if let Some((_pid, latency_us)) = device.latest_latency_us_nv(swapchain.as_raw()) {
            LAST_LATENCY_US.store(latency_us, Relaxed);
        }
    }

    pub(super) fn destroy(&mut self, device: &Device) {
        if self.sleep_sem != vk::Semaphore::null() {
            // SAFETY: presenter drains queue/presents before drop.
            unsafe { device.device().destroy_semaphore(self.sleep_sem, None) };
            self.sleep_sem = vk::Semaphore::null();
        }
        self.applied_swapchain = 0;
        self.applied_mode = None;
    }
}

/// Emits a `VK_NV_low_latency2` marker when `present_id != 0` and the device enabled the extension.
#[inline]
pub(super) fn mark_present(
    device: &Device,
    swapchain: vk::SwapchainKHR,
    present_id: u64,
    marker: Marker,
) {
    if present_id == 0 || !device.low_latency2_enabled() {
        return;
    }
    device.set_latency_marker_nv(swapchain.as_raw(), present_id, marker as i32);
    MARKERS.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_reflex2_and_frame_warp_modes() {
        assert_eq!(ReflexMode::from_name("off"), Some(ReflexMode::Off));
        assert_eq!(ReflexMode::from_name("on"), Some(ReflexMode::On));
        assert_eq!(ReflexMode::from_name("boost"), Some(ReflexMode::Boost));
        assert_eq!(ReflexMode::from_name("reflex2"), Some(ReflexMode::Reflex2));
        assert_eq!(
            ReflexMode::from_name("reflex2_boost"),
            Some(ReflexMode::Reflex2Boost)
        );
        assert!(ReflexMode::Reflex2.implies_frame_warp());
        assert!(ReflexMode::Reflex2Boost.implies_frame_warp());
        assert!(ReflexMode::Reflex2Boost.boost());
        assert!(!ReflexMode::On.implies_frame_warp());

        assert_eq!(FrameWarpMode::from_name("off"), Some(FrameWarpMode::Off));
        assert_eq!(FrameWarpMode::from_name("auto"), Some(FrameWarpMode::Auto));
        assert_eq!(FrameWarpMode::from_name("on"), Some(FrameWarpMode::On));
        assert_eq!(FrameWarpMode::from_name("invalid"), None);
    }

    #[test]
    fn reflex2_mode_activates_frame_warp_unless_explicitly_disabled() {
        FRAME_WARP_MODE.store(FrameWarpMode::Auto as u8, Relaxed);
        REFLEX_MODE.store(ReflexMode::Off as u8, Relaxed);
        assert!(!frame_warp_active());

        REFLEX_MODE.store(ReflexMode::Reflex2 as u8, Relaxed);
        assert!(frame_warp_active());

        set_frame_warp_mode_name("off");
        assert!(!frame_warp_active());

        set_frame_warp_mode_name("auto");
        assert!(frame_warp_active());

        set_reflex_mode_name("off");
        assert!(!frame_warp_active());
        set_frame_warp_mode_name("on");
        assert!(frame_warp_active());

        // Reset to defaults so other tests see clean state.
        REFLEX_MODE.store(ReflexMode::Off as u8, Relaxed);
        FRAME_WARP_MODE.store(FrameWarpMode::Auto as u8, Relaxed);
    }
}
