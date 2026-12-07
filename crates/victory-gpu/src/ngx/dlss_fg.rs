//! NVIDIA `VK_NV_low_latency2` (Reflex) + DLSS-G 2x Frame Generation (D4).
//!
//! Provides `VK_NV_low_latency2` sleep/marker helpers over `victory_vulkan::Device`,
//! honest RTX 40+ capability checks (`needs an RTX 40 or newer`), and pre-overlay
//! 3D-plane frame generation input capture/validation from D2's `UpscaleDispatch`.

use crate::streamline::plan::{Camera, UpscaleDispatch};
use victory_vulkan::device::Device;

use super::dlss_sr::{is_color_vk_format, is_depth_vk_format, is_motion_vector_vk_format};
use super::loader::LoadError;
use super::{Capability, ImageInputDesc, NVIDIA_VENDOR_ID};

/// Latency markers mirroring `VkLatencyMarkerNV` in `VK_NV_low_latency2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum LatencyMarker {
    SimulationStart = 0,
    SimulationEnd = 1,
    RenderSubmitStart = 2,
    RenderSubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
    InputSample = 6,
    TriggerFlash = 7,
    OutOfBandRenderSubmitStart = 8,
    OutOfBandRenderSubmitEnd = 9,
    OutOfBandPresentStart = 10,
    OutOfBandPresentEnd = 11,
}

/// Thin `VK_NV_low_latency2` Reflex sleep and marker controller.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReflexController {
    sleep_enabled: bool,
    boost: bool,
    min_interval_us: u32,
}

impl ReflexController {
    pub fn configure(&mut self, low_latency_mode: bool, boost: bool, min_interval_us: u32) {
        self.sleep_enabled = low_latency_mode;
        self.boost = boost;
        self.min_interval_us = min_interval_us;
    }

    pub fn apply_sleep_mode(&self, device: &Device, swapchain_raw: u64) -> Result<(), String> {
        device.set_latency_sleep_mode_nv(
            swapchain_raw,
            self.sleep_enabled,
            self.boost,
            self.min_interval_us,
        )
    }

    pub fn sleep(
        &self,
        device: &Device,
        swapchain_raw: u64,
        semaphore_raw: u64,
        value: u64,
    ) -> Result<(), String> {
        if !self.sleep_enabled {
            return Ok(());
        }
        device.latency_sleep_nv(swapchain_raw, semaphore_raw, value)
    }

    pub fn mark(&self, device: &Device, swapchain_raw: u64, present_id: u64, marker: LatencyMarker) {
        device.set_latency_marker_nv(swapchain_raw, present_id, marker as i32);
    }
}

/// Captured pre-overlay 3D-plane frame inputs handed from D2 to DLSS-G 2x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameGenInputs {
    pub frame_id: u64,
    pub hudless_color: ImageInputDesc,
    pub depth: ImageInputDesc,
    pub motion_vectors: ImageInputDesc,
    pub camera: Camera,
    pub pre_exposure: f32,
    pub frame_time_ms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FgValidationError {
    MissingHandle(&'static str),
    InvalidFormat(&'static str),
    ExtentMismatch(&'static str),
    NonFiniteCamera,
}

impl FgValidationError {
    pub fn reason(self) -> &'static str {
        match self {
            Self::MissingHandle(_) => "frame generation input texture is missing",
            Self::InvalidFormat(_) => "frame generation input has an incompatible Vulkan format",
            Self::ExtentMismatch(_) => "frame generation input extent mismatch",
            Self::NonFiniteCamera => "non-finite frame generation camera parameter",
        }
    }
}

/// Checks whether a Vulkan adapter name denotes RTX 40-series (Ada) or newer (RTX 50/Blackwell).
pub fn is_rtx_40_or_newer_name(adapter_name: &str) -> bool {
    let upper = adapter_name.to_ascii_uppercase();
    for pat in ["RTX ", "PRO ", "A"] {
        let mut search = upper.as_str();
        while let Some(pos) = search.find(pat) {
            let rest = &search[pos + pat.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(num) = digits.parse::<u32>() {
                if pat == "RTX " && num >= 4000 {
                    return true;
                }
                if pat == "PRO " && num >= 4000 {
                    return true;
                }
            }
            search = &search[pos + pat.len()..];
        }
    }
    upper.contains("ADA") || upper.contains("BLACKWELL") || upper.contains("L40") || upper.contains("L4")
}

/// Evaluates honest DLSS-G 2x capability status (requires RTX 40+ NVIDIA + NGX + Reflex + present_id/wait).
pub fn probe_fg_capability(
    vendor_id: u32,
    adapter_name: &str,
    ngx_extensions_enabled: bool,
    low_latency2_enabled: bool,
    present_id_wait_enabled: bool,
    ngx_load_error: Option<&LoadError>,
) -> Capability {
    if vendor_id != NVIDIA_VENDOR_ID {
        return Capability::Disabled("needs an NVIDIA RTX card");
    }
    if !is_rtx_40_or_newer_name(adapter_name) {
        return Capability::Disabled("needs an RTX 40 or newer");
    }
    if let Some(err) = ngx_load_error {
        return Capability::Disabled(err.disabled_reason());
    }
    if !ngx_extensions_enabled || !low_latency2_enabled || !present_id_wait_enabled {
        return Capability::Disabled("reinstall");
    }
    Capability::Ready
}

/// Validates pre-overlay 3D color, depth, motion vectors, and camera constants for DLSS-G 2x.
pub fn validate_fg_inputs(inputs: &FrameGenInputs) -> Result<(), FgValidationError> {
    for (label, img) in [
        ("hudless_color", inputs.hudless_color),
        ("depth", inputs.depth),
        ("motion_vectors", inputs.motion_vectors),
    ] {
        if !img.is_valid_handle() {
            return Err(FgValidationError::MissingHandle(label));
        }
    }
    if !is_color_vk_format(inputs.hudless_color.format) {
        return Err(FgValidationError::InvalidFormat("hudless_color"));
    }
    if !is_depth_vk_format(inputs.depth.format) {
        return Err(FgValidationError::InvalidFormat("depth"));
    }
    if !is_motion_vector_vk_format(inputs.motion_vectors.format) {
        return Err(FgValidationError::InvalidFormat("motion_vectors"));
    }
    if inputs.hudless_color.extent != inputs.camera.output {
        return Err(FgValidationError::ExtentMismatch("hudless_color"));
    }
    if inputs.depth.extent != inputs.camera.render {
        return Err(FgValidationError::ExtentMismatch("depth"));
    }
    if inputs.motion_vectors.extent != inputs.camera.motion_size() {
        return Err(FgValidationError::ExtentMismatch("motion_vectors"));
    }
    if !inputs.camera.near.is_finite()
        || !inputs.camera.far.is_finite()
        || !inputs.camera.fov_y.is_finite()
        || !inputs.camera.jitter[0].is_finite()
        || !inputs.camera.jitter[1].is_finite()
    {
        return Err(FgValidationError::NonFiniteCamera);
    }
    Ok(())
}

/// Tracks the latest pre-overlay 3D frame captured from D2 for 2x interpolation.
#[derive(Default)]
pub struct DlssFgContext {
    enabled: bool,
    last_frame: Option<FrameGenInputs>,
    interpolated_frames: u64,
}

impl DlssFgContext {
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.last_frame = None;
        }
    }

    pub fn capture_from_dispatch(
        &mut self,
        frame_id: u64,
        dispatch: &UpscaleDispatch,
        hudless_color: ImageInputDesc,
        depth: ImageInputDesc,
        motion_vectors: ImageInputDesc,
    ) -> Result<(), FgValidationError> {
        let inputs = FrameGenInputs {
            frame_id,
            hudless_color,
            depth,
            motion_vectors,
            camera: dispatch.camera.planes_in_order(),
            pre_exposure: dispatch.pre_exposure,
            frame_time_ms: dispatch.frame_ms,
        };
        validate_fg_inputs(&inputs)?;
        self.last_frame = Some(inputs);
        Ok(())
    }

    pub fn last_captured(&self) -> Option<&FrameGenInputs> {
        self.last_frame.as_ref()
    }

    pub fn note_interpolated(&mut self) {
        self.interpolated_frames += 1;
    }

    pub fn interpolated_count(&self) -> u64 {
        self.interpolated_frames
    }
}
