//! NVIDIA `VK_NV_low_latency2` (Reflex) + Native Multi-Frame Generation
//! (MFG Unlocker: 2x / 3x / 4x / Dynamic) (`D4`).
//!
//! Unlocks 2x/3x/4x/Dynamic MFG on any NVIDIA RTX GPU (RTX 20/30/40/50) with
//! `libnvidia-ngx.so.1` (+ `libnvidia-ngx-dlssg.so` when present), sets
//! `MultiFrameCount = multiplier - 1`, dynamically adapts generated frames
//! with hysteresis against target FPS (`120 | 144 | 165 | 240`), and computes
//! evenly-spaced sub-frame presentation intervals for `VK_KHR_present_id`/wait.

use crate::streamline::plan::{Camera, UpscaleDispatch};
use victory_vulkan::device::Device;

use super::dlss_sr::{is_color_vk_format, is_depth_vk_format, is_motion_vector_vk_format};
use super::loader::LoadError;
use super::{Capability, ImageInputDesc, NVIDIA_VENDOR_ID};

/// Multi-Frame Generation mode (`VICTORY_FRAMEGEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FrameGenMode {
    #[default]
    Off,
    X2,
    X3,
    X4,
    Dynamic,
}

impl FrameGenMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => Some(Self::Off),
            "1" | "2x" | "on" | "true" => Some(Self::X2),
            "3x" => Some(Self::X3),
            "4x" => Some(Self::X4),
            "dynamic" | "auto" => Some(Self::Dynamic),
            _ => None,
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Fixed display multiplier (`1` when off, `2..=4` when fixed; `Dynamic` picks `2..=4`).
    pub const fn fixed_multiplier(self) -> u32 {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X3 => 3,
            Self::X4 => 4,
            Self::Dynamic => 2,
        }
    }

    /// NGX `MultiFrameCount` (`multiplier - 1`: `1` for 2x, `2` for 3x, `3` for 4x).
    pub const fn multi_frame_count(multiplier: u32) -> u32 {
        let count = multiplier.saturating_sub(1);
        if count > 3 { 3 } else { count }
    }
}

/// Target display frame rate for `FrameGenMode::Dynamic` (`VICTORY_FRAMEGEN_TARGET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DynamicFgTarget {
    Fps120 = 120,
    #[default]
    Fps144 = 144,
    Fps165 = 165,
    Fps240 = 240,
}

impl DynamicFgTarget {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().trim_end_matches("fps").trim() {
            "120" => Some(Self::Fps120),
            "144" => Some(Self::Fps144),
            "165" => Some(Self::Fps165),
            "240" => Some(Self::Fps240),
            _ => None,
        }
    }

    pub fn target_display_ms(self) -> f32 {
        1000.0 / (self as u32 as f32)
    }
}

const HYSTERESIS_COOLDOWN: u32 = 12;

/// Hysteresis-guarded dynamic frame-generation multiplier controller (`1..=3` generated frames).
#[derive(Clone, Copy, Debug)]
pub struct DynamicFgController {
    pub target: DynamicFgTarget,
    generated: u32,
    ema_base_ms: f32,
    cooldown: u32,
}

impl Default for DynamicFgController {
    fn default() -> Self {
        Self {
            target: DynamicFgTarget::Fps144,
            generated: 1, // starts at 2x
            ema_base_ms: 0.0,
            cooldown: 0,
        }
    }
}

impl DynamicFgController {
    /// Updates EMA of measured render frame time (`base_frame_ms`) and returns
    /// current generated frame count (`1..=3` corresponding to `2x..=4x`).
    pub fn update(&mut self, base_frame_ms: f32) -> u32 {
        if !base_frame_ms.is_finite() || base_frame_ms <= 0.1 {
            return self.generated;
        }
        self.ema_base_ms = if self.ema_base_ms == 0.0 {
            base_frame_ms
        } else {
            self.ema_base_ms * 0.8 + base_frame_ms * 0.2
        };
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return self.generated;
        }
        let target_ms = self.target.target_display_ms();
        let current_eff_ms = self.ema_base_ms / ((self.generated + 1) as f32);
        // Step up if even with current FG we miss target by >10%; step down only if
        // stepping down still stays safely under 85% of target budget (hysteresis deadband).
        if current_eff_ms > target_ms * 1.10 && self.generated < 3 {
            self.generated += 1;
            self.cooldown = HYSTERESIS_COOLDOWN;
        } else if self.generated > 1 {
            let lower_eff_ms = self.ema_base_ms / (self.generated as f32);
            if lower_eff_ms < target_ms * 0.85 {
                self.generated -= 1;
                self.cooldown = HYSTERESIS_COOLDOWN;
            }
        }
        self.generated
    }

    pub fn generated_count(&self) -> u32 {
        self.generated
    }
}

/// Computes evenly spaced presentation time offsets (`ms`) within one rendered
/// frame interval for `multiplier` frames (`1` real + `multiplier - 1` generated),
/// ensuring smooth UI/overlay pacing on every generated frame.
pub fn subframe_present_intervals(base_frame_ms: f32, multiplier: u32) -> Vec<f32> {
    let total = multiplier.clamp(1, 4);
    let base = if base_frame_ms.is_finite() && base_frame_ms > 0.0 {
        base_frame_ms
    } else {
        16.666_666
    };
    let step = base / (total as f32);
    (0..total).map(|i| step * (i as f32)).collect()
}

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

/// Captured pre-overlay 3D-plane frame inputs handed from D2 to DLSS-G.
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

/// Native MFG Unlocker: detects NVIDIA RTX GPUs (RTX 20 / 30 / 40 / 50 series)
/// without artificial Ada/Blackwell-only lockouts.
pub fn is_rtx_card_name(adapter_name: &str) -> bool {
    let upper = adapter_name.to_ascii_uppercase();
    upper.contains("RTX")
        || upper.contains("QUADRO RTX")
        || upper.contains("TITAN RTX")
        || upper.contains("BLACKWELL")
        || upper.contains("ADA")
        || upper.contains("AMPERE")
        || upper.contains("TURING")
}

/// Evaluates honest MFG capability across RTX 20 / 30 / 40 / 50 GPUs.
pub fn probe_fg_capability(
    vendor_id: u32,
    adapter_name: &str,
    ngx_extensions_enabled: bool,
    low_latency2_enabled: bool,
    present_id_wait_enabled: bool,
    ngx_load_error: Option<&LoadError>,
) -> Capability {
    if vendor_id != NVIDIA_VENDOR_ID || !is_rtx_card_name(adapter_name) {
        return Capability::Disabled("needs an NVIDIA RTX card");
    }
    if let Some(err) = ngx_load_error {
        return Capability::Disabled(err.disabled_reason());
    }
    if !ngx_extensions_enabled || !low_latency2_enabled || !present_id_wait_enabled {
        return Capability::Disabled("reinstall");
    }
    Capability::Ready
}

/// Validates pre-overlay 3D color, depth, motion vectors, and camera constants for MFG.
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

/// Tracks MFG mode (Off/2x/3x/4x/Dynamic), dynamic controller, and latest 3D frame.
#[derive(Default)]
pub struct DlssFgContext {
    mode: FrameGenMode,
    dynamic: DynamicFgController,
    last_frame: Option<FrameGenInputs>,
    interpolated_frames: u64,
}

impl DlssFgContext {
    pub fn mode(&self) -> FrameGenMode {
        self.mode
    }

    pub fn is_enabled(&self) -> bool {
        self.mode.is_enabled()
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.set_mode(if enabled {
            FrameGenMode::X2
        } else {
            FrameGenMode::Off
        });
    }

    pub fn set_mode(&mut self, mode: FrameGenMode) {
        self.mode = mode;
        if !mode.is_enabled() {
            self.last_frame = None;
        }
    }

    pub fn set_dynamic_target(&mut self, target: DynamicFgTarget) {
        self.dynamic.target = target;
    }

    /// Returns `MultiFrameCount` (`0` when off, `1` for 2x, `2` for 3x, `3` for 4x).
    pub fn active_multi_frame_count(&mut self, base_frame_ms: f32) -> u32 {
        match self.mode {
            FrameGenMode::Off => 0,
            FrameGenMode::X2 => FrameGenMode::multi_frame_count(2),
            FrameGenMode::X3 => FrameGenMode::multi_frame_count(3),
            FrameGenMode::X4 => FrameGenMode::multi_frame_count(4),
            FrameGenMode::Dynamic => self.dynamic.update(base_frame_ms),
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
        let _ = self.active_multi_frame_count(dispatch.frame_ms);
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
