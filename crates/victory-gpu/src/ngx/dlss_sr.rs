//! Linux NGX DLSS Super Resolution state machine & CPU validation (D3).
//!
//! Owns lazy feature creation on first valid upscale dispatch, automatic
//! recreation when render/output resolution or quality changes, live On/Off and
//! preset switching, and thorough CPU-side image format/storage/extent checks
//! plus typed NGX parameter block generation prior to calling NGX.

use crate::streamline::plan::{self, Camera, Mode};

use super::loader::{NGX_FEATURE_SUPER_SAMPLING, NgxHandle, NgxLibrary};
use super::{Capability, ImageInputDesc, NVIDIA_VENDOR_ID};

pub const VK_IMAGE_USAGE_STORAGE_BIT: u32 = 0x0000_0008;

/// DLSS Super Resolution neural model preset (`VICTORY_DLSS_PRESET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DlssPreset {
    #[default]
    Default = 0,
    E = 5,
    F = 6,
    J = 10,
    K = 11,
    L = 12,
    M = 13,
}

impl DlssPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "auto" {
            return Some(Self::Default);
        }
        Some(match plan::preset(&lower)? {
            0 => Self::Default,
            5 => Self::E,
            6 => Self::F,
            10 => Self::J,
            11 => Self::K,
            12 => Self::L,
            13 => Self::M,
            _ => return None,
        })
    }

    pub fn raw(self) -> u32 {
        self as u32
    }
}

/// DLSS Super Resolution settings: `enabled` and `preset` apply live;
/// `mode` (render scale) is restart-only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DlssSrConfig {
    pub enabled: bool,
    pub mode: Mode,
    pub preset: DlssPreset,
    pub sharpness: f32,
    pub jitter_multiplier: [f32; 2],
    pub mvec_multiplier: [f32; 2],
}

impl Default for DlssSrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: Mode::Quality,
            preset: DlssPreset::Default,
            sharpness: 0.0,
            jitter_multiplier: [1.0, 1.0],
            mvec_multiplier: [1.0, 1.0],
        }
    }
}

/// Validated image bindings for one DLSS Super Resolution dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrEvalInputs {
    pub colour: ImageInputDesc,
    pub depth: ImageInputDesc,
    pub motion_vectors: ImageInputDesc,
    pub exposure: Option<ImageInputDesc>,
    pub output: ImageInputDesc,
    pub camera: Camera,
    pub pre_exposure: f32,
}

/// Complete typed NGX parameter block built on CPU before calling `EvaluateFeature`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrParameterBlock {
    pub render_size: [u32; 2],
    pub output_size: [u32; 2],
    pub perf_quality_value: i32,
    pub render_preset: u32,
    pub feature_create_flags: u32,
    pub jitter_offset: [f32; 2],
    pub mv_scale: [f32; 2],
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub reset: bool,
    pub depth_inverted: bool,
    pub is_hdr: bool,
    pub auto_exposure: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationError {
    EmptyDimensions,
    RenderExceedsOutput,
    MissingRequiredHandle(&'static str),
    OutputMissingStorageUsage,
    InvalidDepthFormat(i32),
    InvalidColorFormat(&'static str, i32),
    InvalidMotionVectorFormat(i32),
    ExtentMismatch(&'static str),
    NonFiniteCameraParam(&'static str),
}

impl ValidationError {
    pub fn reason(self) -> &'static str {
        match self {
            Self::EmptyDimensions => "an empty render or output size",
            Self::RenderExceedsOutput => "render size exceeds output size",
            Self::MissingRequiredHandle(_) => {
                "a required texture (colour, depth, motion vectors, output) is missing"
            }
            Self::OutputMissingStorageUsage => "DLSS output image lacks VK_IMAGE_USAGE_STORAGE_BIT",
            Self::InvalidDepthFormat(_) => "DLSS depth image does not have a depth Vulkan format",
            Self::InvalidColorFormat(_, _) => "DLSS colour/output image has an incompatible format",
            Self::InvalidMotionVectorFormat(_) => {
                "DLSS motion vector image has an incompatible format"
            }
            Self::ExtentMismatch(_) => "DLSS texture extent does not match render/output size",
            Self::NonFiniteCameraParam(_) => "non-finite DLSS camera or jitter parameter",
        }
    }
}

/// Returns true for standard Vulkan depth formats (`D16_UNORM..D32_SFLOAT_S8_UINT`).
pub fn is_depth_vk_format(format: i32) -> bool {
    matches!(format, 124..=130)
}

/// Returns true for valid Vulkan colour/HDR render formats (excluding undefined and depth).
pub fn is_color_vk_format(format: i32) -> bool {
    format > 0 && !is_depth_vk_format(format)
}

/// Returns true for 2- or 4-component float/snorm motion vector formats (`R16G16_SFLOAT`,
/// `R32G32_SFLOAT`, `R16G16B16A16_SFLOAT`, `R16G16_SNORM`, `R32G32B32A32_SFLOAT`).
pub fn is_motion_vector_vk_format(format: i32) -> bool {
    matches!(format, 79 | 83 | 97 | 103 | 109)
}

/// Maps `Mode` to NGX `NVSDK_NGX_PerfQuality_Value`.
pub fn perf_quality_value(mode: Mode) -> i32 {
    match mode {
        Mode::Performance => 0,      // MaxPerf
        Mode::Balanced => 1,         // Balanced
        Mode::Quality => 2,          // MaxQuality
        Mode::UltraPerformance => 3, // UltraPerformance
        Mode::Dlaa => 5,             // DLAA
    }
}

/// Validates DLSS SR image descriptors, formats, storage usage, sizes, and
/// builds the CPU-side `SrParameterBlock` before any NGX C call runs.
pub fn validate_and_build_params(
    inputs: &SrEvalInputs,
    cfg: &DlssSrConfig,
) -> Result<SrParameterBlock, ValidationError> {
    let r = inputs.camera.render;
    let o = inputs.camera.output;
    if r[0] == 0 || r[1] == 0 || o[0] == 0 || o[1] == 0 {
        return Err(ValidationError::EmptyDimensions);
    }
    if r[0] > o[0] || r[1] > o[1] {
        return Err(ValidationError::RenderExceedsOutput);
    }
    for (label, img) in [
        ("colour", inputs.colour),
        ("depth", inputs.depth),
        ("motion_vectors", inputs.motion_vectors),
        ("output", inputs.output),
    ] {
        if !img.is_valid_handle() {
            return Err(ValidationError::MissingRequiredHandle(label));
        }
    }
    if inputs.output.usage & VK_IMAGE_USAGE_STORAGE_BIT == 0 {
        return Err(ValidationError::OutputMissingStorageUsage);
    }
    if !is_color_vk_format(inputs.colour.format) {
        return Err(ValidationError::InvalidColorFormat(
            "colour",
            inputs.colour.format,
        ));
    }
    if !is_color_vk_format(inputs.output.format) {
        return Err(ValidationError::InvalidColorFormat(
            "output",
            inputs.output.format,
        ));
    }
    if !is_depth_vk_format(inputs.depth.format) {
        return Err(ValidationError::InvalidDepthFormat(inputs.depth.format));
    }
    if !is_motion_vector_vk_format(inputs.motion_vectors.format) {
        return Err(ValidationError::InvalidMotionVectorFormat(
            inputs.motion_vectors.format,
        ));
    }
    if inputs.colour.extent != r {
        return Err(ValidationError::ExtentMismatch("colour"));
    }
    if inputs.depth.extent != r {
        return Err(ValidationError::ExtentMismatch("depth"));
    }
    if inputs.output.extent != o {
        return Err(ValidationError::ExtentMismatch("output"));
    }
    let expected_mv = inputs.camera.motion_size();
    if inputs.motion_vectors.extent != expected_mv {
        return Err(ValidationError::ExtentMismatch("motion_vectors"));
    }
    if !inputs.camera.jitter[0].is_finite() || !inputs.camera.jitter[1].is_finite() {
        return Err(ValidationError::NonFiniteCameraParam("jitter"));
    }
    if !inputs.camera.motion_scale[0].is_finite() || !inputs.camera.motion_scale[1].is_finite() {
        return Err(ValidationError::NonFiniteCameraParam("motion_scale"));
    }
    if !inputs.pre_exposure.is_finite() || !cfg.sharpness.is_finite() {
        return Err(ValidationError::NonFiniteCameraParam("exposure_or_sharpness"));
    }

    let is_hdr = inputs.camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0;
    let auto_exposure =
        inputs.exposure.is_none() || (inputs.camera.flags & plan::FFX_AUTO_EXPOSURE != 0);
    let mut create_flags: u32 = 1 << 0; // NVSDK_NGX_DLSS_Feature_Flags_IsHDR when HDR set below
    if !is_hdr {
        create_flags = 0;
    }
    if inputs.camera.display_motion_vectors() {
        create_flags |= 1 << 1; // MVLowRes == 0 vs high-res MVs
    }
    if inputs.camera.depth_inverted() {
        create_flags |= 1 << 2;
    }
    if auto_exposure {
        create_flags |= 1 << 4;
    }

    let jitter_offset = [
        inputs.camera.jitter[0] * cfg.jitter_multiplier[0],
        inputs.camera.jitter[1] * cfg.jitter_multiplier[1],
    ];
    let mv_scale = inputs.camera.mvec_scale(cfg.mvec_multiplier);

    Ok(SrParameterBlock {
        render_size: r,
        output_size: o,
        perf_quality_value: perf_quality_value(cfg.mode),
        render_preset: cfg.preset.raw(),
        feature_create_flags: create_flags,
        jitter_offset,
        mv_scale,
        sharpness: cfg.sharpness,
        pre_exposure: inputs.pre_exposure,
        reset: inputs.camera.reset,
        depth_inverted: inputs.camera.depth_inverted(),
        is_hdr,
        auto_exposure,
    })
}

/// Evaluates honest DLSS Super Resolution capability status.
pub fn probe_capability(
    vendor_id: u32,
    ngx_extensions_enabled: bool,
    ngx_load_error: Option<&super::loader::LoadError>,
) -> Capability {
    if vendor_id != NVIDIA_VENDOR_ID || !ngx_extensions_enabled {
        return Capability::Disabled("needs an NVIDIA RTX card");
    }
    if let Some(err) = ngx_load_error {
        return Capability::Disabled(err.disabled_reason());
    }
    Capability::Ready
}

/// Active feature key used to detect resolution/quality changes requiring feature recreation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSpec {
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub perf_quality: i32,
}

impl FeatureSpec {
    pub fn from_block(block: &SrParameterBlock) -> Self {
        Self {
            render: block.render_size,
            output: block.output_size,
            perf_quality: block.perf_quality_value,
        }
    }
}

/// Stateful lazy DLSS Super Resolution lifecycle controller.
#[derive(Default)]
pub struct DlssSrContext {
    spec: Option<FeatureSpec>,
    handle: Option<*mut NgxHandle>,
    evaluations: u64,
    recreations: u64,
}

// SAFETY: `NgxHandle` is owned exclusively behind `parking_lot::Mutex` and only freed via NGX.
unsafe impl Send for DlssSrContext {}

impl DlssSrContext {
    pub fn has_feature(&self) -> bool {
        self.handle.is_some()
    }

    pub fn active_spec(&self) -> Option<FeatureSpec> {
        self.spec
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.evaluations, self.recreations)
    }

    /// Updates active feature tracking on CPU (lazy creation & size-change recreation).
    /// Returns `(created_new, recreated)` for diagnostics & tests.
    pub fn prepare_for_block(&mut self, block: &SrParameterBlock) -> (bool, bool) {
        let wanted = FeatureSpec::from_block(block);
        let Some(prev) = self.spec else {
            self.spec = Some(wanted);
            return (true, false);
        };
        if prev != wanted {
            self.spec = Some(wanted);
            self.recreations += 1;
            return (true, true);
        }
        (false, false)
    }

    pub fn note_evaluation(&mut self) {
        self.evaluations += 1;
    }

    /// Releases an active NGX DLSS SR feature handle if created.
    pub fn release(&mut self, lib: Option<&NgxLibrary>) {
        if let (Some(ngx), Some(handle)) = (lib, self.handle.take()) {
            // SAFETY: caller ensures GPU submissions referencing `handle` are idle.
            let _ = unsafe { (ngx.release_feature)(handle) };
        }
        self.handle = None;
        self.spec = None;
    }

    /// Releases and forgets the C feature ID constant when resetting.
    pub fn feature_id() -> i32 {
        NGX_FEATURE_SUPER_SAMPLING
    }
}
