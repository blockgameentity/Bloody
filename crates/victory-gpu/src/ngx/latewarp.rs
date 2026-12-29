//! NVIDIA Reflex 2 & Frame Warp (Latewarp) capability probing and backend
//! selection (`victory-gpu::ngx::latewarp`).
//!
//! Coordinates NVIDIA `VK_NV_low_latency2` (`victory-vulkan::presenter::reflex`),
//! optional NVIDIA NGX Feature 15 (`NGX_FEATURE_LATEWARP`) / Streamline
//! `FEATURE_LATEWARP`, and the portable Vulkan compute Frame Warp pass
//! (`victory-vulkan::frame_warp`).

use victory_vulkan::presenter::reflex::{self, FrameWarpMode, ReflexMode};

use super::loader::{LoadError, NGX_FEATURE_LATEWARP};
use super::{Capability, NVIDIA_VENDOR_ID};

/// Active Frame Warp execution backend selected for the current host and mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameWarpBackend {
    /// Frame Warp disabled.
    Off,
    /// Native NVIDIA Latewarp plugin (`NGX_FEATURE_LATEWARP` / `sl.latewarp`).
    NvidiaLatewarp,
    /// Portable Vulkan compute Frame Warp pass (`frame_warp.comp`).
    VulkanCompute,
}

/// Combined Reflex 2 + Frame Warp runtime status snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reflex2Status {
    pub mode: ReflexMode,
    pub frame_warp_mode: FrameWarpMode,
    pub backend: FrameWarpBackend,
    pub low_latency2_active: bool,
    pub sleeps: u64,
    pub markers: u64,
    pub last_pc_latency_us: u64,
    pub warp_passes: u64,
}

/// Evaluates whether hardware `VK_NV_low_latency2` (Reflex) is available.
pub fn probe_reflex_capability(vendor_id: u32, low_latency2_enabled: bool) -> Capability {
    if vendor_id != NVIDIA_VENDOR_ID {
        return Capability::Disabled("Requires an NVIDIA GPU (VK_NV_low_latency2)");
    }
    if !low_latency2_enabled {
        return Capability::Disabled("Driver does not advertise VK_NV_low_latency2");
    }
    Capability::Ready
}

/// Evaluates Frame Warp capability: always available via the portable Vulkan
/// compute pass (and automatically upgraded to NVIDIA Latewarp when NGX
/// Feature 15 / `sl.latewarp` is present).
pub fn probe_frame_warp_capability(
    vendor_id: u32,
    ngx_extensions_enabled: bool,
    ngx_load_error: Option<&LoadError>,
) -> (Capability, FrameWarpBackend) {
    let nvidia_latewarp =
        vendor_id == NVIDIA_VENDOR_ID && ngx_extensions_enabled && ngx_load_error.is_none();
    let backend = if nvidia_latewarp {
        FrameWarpBackend::NvidiaLatewarp
    } else {
        FrameWarpBackend::VulkanCompute
    };
    let _ = NGX_FEATURE_LATEWARP;
    (Capability::Ready, backend)
}

/// Selects the effective Frame Warp backend for the current settings and host.
pub fn select_backend(
    mode: ReflexMode,
    fw_mode: FrameWarpMode,
    frame_warp_active: bool,
    nvidia_latewarp_ready: bool,
) -> FrameWarpBackend {
    if !frame_warp_active && !mode.implies_frame_warp() {
        return FrameWarpBackend::Off;
    }
    if !frame_warp_active {
        return FrameWarpBackend::Off;
    }
    match fw_mode {
        FrameWarpMode::On => FrameWarpBackend::VulkanCompute,
        FrameWarpMode::Auto | FrameWarpMode::Off => {
            if nvidia_latewarp_ready {
                FrameWarpBackend::NvidiaLatewarp
            } else {
                FrameWarpBackend::VulkanCompute
            }
        }
    }
}

/// Live-updates `VICTORY_REFLEX` (`off | on | boost | reflex2 | reflex2_boost`).
pub fn set_reflex_mode_name(name: &str) {
    reflex::set_reflex_mode_name(name);
}

/// Live-updates `VICTORY_FRAME_WARP` (`off | auto | on`).
pub fn set_frame_warp_mode_name(name: &str) {
    reflex::set_frame_warp_mode_name(name);
}

/// Returns the live Reflex 2 + Frame Warp runtime status.
pub fn status(nvidia_latewarp_ready: bool) -> Reflex2Status {
    let tel = reflex::telemetry();
    let fw_mode = reflex::frame_warp_mode();
    let warp_stats = victory_vulkan::frame_warp::stats();
    let backend = select_backend(
        tel.mode,
        fw_mode,
        tel.frame_warp_active,
        nvidia_latewarp_ready,
    );
    Reflex2Status {
        mode: tel.mode,
        frame_warp_mode: fw_mode,
        backend,
        low_latency2_active: tel.low_latency2_active,
        sleeps: tel.sleeps,
        markers: tel.markers,
        last_pc_latency_us: tel.last_pc_latency_us,
        warp_passes: warp_stats.passes_dispatched,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflex_requires_nvidia_low_latency2_while_frame_warp_works_everywhere() {
        assert!(!probe_reflex_capability(0x1002, false).is_ready());
        assert!(!probe_reflex_capability(NVIDIA_VENDOR_ID, false).is_ready());
        assert!(probe_reflex_capability(NVIDIA_VENDOR_ID, true).is_ready());

        let (amd_cap, amd_backend) = probe_frame_warp_capability(0x1002, false, None);
        assert!(amd_cap.is_ready());
        assert_eq!(amd_backend, FrameWarpBackend::VulkanCompute);

        let (nv_cap, nv_backend) = probe_frame_warp_capability(NVIDIA_VENDOR_ID, true, None);
        assert!(nv_cap.is_ready());
        assert_eq!(nv_backend, FrameWarpBackend::NvidiaLatewarp);
    }

    #[test]
    fn backend_selection_honors_explicit_vulkan_on_and_auto_fallback() {
        assert_eq!(
            select_backend(ReflexMode::Off, FrameWarpMode::Off, false, true),
            FrameWarpBackend::Off
        );
        assert_eq!(
            select_backend(ReflexMode::Reflex2, FrameWarpMode::Auto, true, true),
            FrameWarpBackend::NvidiaLatewarp
        );
        assert_eq!(
            select_backend(ReflexMode::Reflex2, FrameWarpMode::Auto, true, false),
            FrameWarpBackend::VulkanCompute
        );
        assert_eq!(
            select_backend(ReflexMode::Reflex2Boost, FrameWarpMode::On, true, true),
            FrameWarpBackend::VulkanCompute
        );
    }
}
