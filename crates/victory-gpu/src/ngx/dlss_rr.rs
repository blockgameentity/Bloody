//! Native NVIDIA DLSS Ray Reconstruction (`NVSDK_NGX_Feature_RayReconstruction`)
//! (`feature_id = 13`, `libnvidia-ngx-dlssd.so.*`).
//!
//! Validates required GBuffer + albedo + normal + roughness + storage output
//! images on CPU prior to NGX invocation, manages lazy feature creation & resize
//! recreation, and exposes honest disabled reasons (`needs Ray Tracing On`,
//! `needs an NVIDIA RTX card`, `not installed — Get`).

use std::path::Path;
use std::sync::OnceLock;

use crate::streamline::plan::{self, Camera};

use super::dlss_sr::{
    VK_IMAGE_USAGE_STORAGE_BIT, is_color_vk_format, is_depth_vk_format, is_motion_vector_vk_format,
};
use super::loader::{LoadError, NgxHandle, NgxLibrary};
use super::{Capability, ImageInputDesc, NVIDIA_VENDOR_ID};

pub const NGX_FEATURE_RAY_RECONSTRUCTION: i32 = 13;

/// Ray Reconstruction model preset (`VICTORY_DLSS_PRESET` / RR-specific presets).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum RrPreset {
    #[default]
    Auto = 0,
    Default = 1,
    D = 4,
    E = 5,
}

impl RrPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Self::Auto,
            "default" => Self::Default,
            "d" => Self::D,
            "e" => Self::E,
            _ => return None,
        })
    }

    pub fn raw(self) -> u32 {
        self as u32
    }
}

/// DLSS Ray Reconstruction live configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DlssRrConfig {
    pub enabled: bool,
    pub ray_tracing_enabled: bool,
    pub preset: RrPreset,
    pub sharpness: f32,
    pub jitter_multiplier: [f32; 2],
    pub mvec_multiplier: [f32; 2],
}

impl Default for DlssRrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ray_tracing_enabled: true,
            preset: RrPreset::Auto,
            sharpness: 0.0,
            jitter_multiplier: [1.0, 1.0],
            mvec_multiplier: [1.0, 1.0],
        }
    }
}

/// Full input resource set required by DLSS Ray Reconstruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RrEvalInputs {
    pub colour: ImageInputDesc,
    pub depth: ImageInputDesc,
    pub motion_vectors: ImageInputDesc,
    pub exposure: Option<ImageInputDesc>,
    pub diffuse_albedo: ImageInputDesc,
    pub specular_albedo: ImageInputDesc,
    pub normals: ImageInputDesc,
    pub roughness: ImageInputDesc,
    pub output: ImageInputDesc,
    pub camera: Camera,
    pub pre_exposure: f32,
}

/// Complete typed parameter block built on CPU before calling NGX RR.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RrParameterBlock {
    pub feature_id: i32,
    pub render_size: [u32; 2],
    pub output_size: [u32; 2],
    pub rr_preset: u32,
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
pub enum RrValidationError {
    RayTracingDisabled,
    EmptyDimensions,
    RenderExceedsOutput,
    MissingRequiredHandle(&'static str),
    OutputMissingStorageUsage,
    InvalidFormat(&'static str, i32),
    ExtentMismatch(&'static str),
    NonFiniteCameraParam(&'static str),
}

impl RrValidationError {
    pub fn reason(self) -> &'static str {
        match self {
            Self::RayTracingDisabled => "needs Ray Tracing On",
            Self::EmptyDimensions => "empty render or output size for DLSS-RR",
            Self::RenderExceedsOutput => "DLSS-RR render size exceeds output size",
            Self::MissingRequiredHandle(_) => "missing required DLSS-RR GBuffer/albedo/output image",
            Self::OutputMissingStorageUsage => "DLSS-RR output image lacks VK_IMAGE_USAGE_STORAGE_BIT",
            Self::InvalidFormat(_, _) => "incompatible Vulkan format for DLSS-RR input",
            Self::ExtentMismatch(_) => "DLSS-RR texture extent mismatch",
            Self::NonFiniteCameraParam(_) => "non-finite DLSS-RR camera or jitter parameter",
        }
    }
}

/// Probes whether `libnvidia-ngx-dlssd.so` / `libnvidia-ngx-dlssd.so.1` exists
/// on the host library search paths (never statically linked).
pub fn dlssd_library_present() -> bool {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    *PRESENT.get_or_init(|| {
        for name in [
            "libnvidia-ngx-dlssd.so.1",
            "libnvidia-ngx-dlssd.so",
            "libnvidia-ngx-builtin-dlssd.so",
        ] {
            if probe_dlssd_path(Path::new(name)) {
                return true;
            }
        }
        false
    })
}

pub(crate) fn probe_dlssd_path(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe { libloading::Library::new(path) }.is_ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Honest capability gate for DLSS Ray Reconstruction.
pub fn probe_rr_capability(
    ray_tracing_enabled: bool,
    vendor_id: u32,
    ngx_extensions_enabled: bool,
    ngx_load_error: Option<&LoadError>,
    dlssd_present: bool,
) -> Capability {
    if !ray_tracing_enabled {
        return Capability::Disabled("needs Ray Tracing On");
    }
    if vendor_id != NVIDIA_VENDOR_ID || !ngx_extensions_enabled {
        return Capability::Disabled("needs an NVIDIA RTX card");
    }
    if let Some(err) = ngx_load_error {
        return Capability::Disabled(err.disabled_reason());
    }
    if !dlssd_present {
        return Capability::Disabled("not installed — Get");
    }
    Capability::Ready
}

/// Validates DLSS-RR GBuffer, albedo, normal, roughness, and output images and
/// builds `RrParameterBlock` cleanly on CPU.
pub fn validate_and_build_rr_params(
    inputs: &RrEvalInputs,
    cfg: &DlssRrConfig,
) -> Result<RrParameterBlock, RrValidationError> {
    if !cfg.ray_tracing_enabled {
        return Err(RrValidationError::RayTracingDisabled);
    }
    let r = inputs.camera.render;
    let o = inputs.camera.output;
    if r[0] == 0 || r[1] == 0 || o[0] == 0 || o[1] == 0 {
        return Err(RrValidationError::EmptyDimensions);
    }
    if r[0] > o[0] || r[1] > o[1] {
        return Err(RrValidationError::RenderExceedsOutput);
    }
    for (label, img) in [
        ("colour", inputs.colour),
        ("depth", inputs.depth),
        ("motion_vectors", inputs.motion_vectors),
        ("diffuse_albedo", inputs.diffuse_albedo),
        ("specular_albedo", inputs.specular_albedo),
        ("normals", inputs.normals),
        ("roughness", inputs.roughness),
        ("output", inputs.output),
    ] {
        if !img.is_valid_handle() {
            return Err(RrValidationError::MissingRequiredHandle(label));
        }
    }
    if inputs.output.usage & VK_IMAGE_USAGE_STORAGE_BIT == 0 {
        return Err(RrValidationError::OutputMissingStorageUsage);
    }
    for (label, img) in [
        ("colour", inputs.colour),
        ("diffuse_albedo", inputs.diffuse_albedo),
        ("specular_albedo", inputs.specular_albedo),
        ("normals", inputs.normals),
        ("roughness", inputs.roughness),
        ("output", inputs.output),
    ] {
        if !is_color_vk_format(img.format) {
            return Err(RrValidationError::InvalidFormat(label, img.format));
        }
    }
    if !is_depth_vk_format(inputs.depth.format) {
        return Err(RrValidationError::InvalidFormat("depth", inputs.depth.format));
    }
    if !is_motion_vector_vk_format(inputs.motion_vectors.format) {
        return Err(RrValidationError::InvalidFormat(
            "motion_vectors",
            inputs.motion_vectors.format,
        ));
    }
    for (label, img) in [
        ("colour", inputs.colour),
        ("depth", inputs.depth),
        ("diffuse_albedo", inputs.diffuse_albedo),
        ("specular_albedo", inputs.specular_albedo),
        ("normals", inputs.normals),
        ("roughness", inputs.roughness),
    ] {
        if img.extent != r {
            return Err(RrValidationError::ExtentMismatch(label));
        }
    }
    if inputs.output.extent != o {
        return Err(RrValidationError::ExtentMismatch("output"));
    }
    if inputs.motion_vectors.extent != inputs.camera.motion_size() {
        return Err(RrValidationError::ExtentMismatch("motion_vectors"));
    }
    if !inputs.camera.jitter[0].is_finite()
        || !inputs.camera.jitter[1].is_finite()
        || !inputs.camera.motion_scale[0].is_finite()
        || !inputs.camera.motion_scale[1].is_finite()
        || !inputs.pre_exposure.is_finite()
        || !cfg.sharpness.is_finite()
    {
        return Err(RrValidationError::NonFiniteCameraParam("camera"));
    }

    let is_hdr = inputs.camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0;
    let auto_exposure =
        inputs.exposure.is_none() || (inputs.camera.flags & plan::FFX_AUTO_EXPOSURE != 0);
    let mut create_flags: u32 = if is_hdr { 1 << 0 } else { 0 };
    if inputs.camera.display_motion_vectors() {
        create_flags |= 1 << 1;
    }
    if inputs.camera.depth_inverted() {
        create_flags |= 1 << 2;
    }
    if auto_exposure {
        create_flags |= 1 << 4;
    }

    Ok(RrParameterBlock {
        feature_id: NGX_FEATURE_RAY_RECONSTRUCTION,
        render_size: r,
        output_size: o,
        rr_preset: cfg.preset.raw(),
        feature_create_flags: create_flags,
        jitter_offset: [
            inputs.camera.jitter[0] * cfg.jitter_multiplier[0],
            inputs.camera.jitter[1] * cfg.jitter_multiplier[1],
        ],
        mv_scale: inputs.camera.mvec_scale(cfg.mvec_multiplier),
        sharpness: cfg.sharpness,
        pre_exposure: inputs.pre_exposure,
        reset: inputs.camera.reset,
        depth_inverted: inputs.camera.depth_inverted(),
        is_hdr,
        auto_exposure,
    })
}

/// Active DLSS-RR size & preset key for lazy create + resize recreation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrFeatureSpec {
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub preset: u32,
}

#[derive(Default)]
pub struct DlssRrContext {
    spec: Option<RrFeatureSpec>,
    handle: Option<*mut NgxHandle>,
    evaluations: u64,
    recreations: u64,
}

// SAFETY: `NgxHandle` is protected exclusively behind `parking_lot::Mutex`.
unsafe impl Send for DlssRrContext {}

impl DlssRrContext {
    pub fn prepare_for_block(&mut self, block: &RrParameterBlock) -> (bool, bool) {
        let wanted = RrFeatureSpec {
            render: block.render_size,
            output: block.output_size,
            preset: block.rr_preset,
        };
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

    pub fn stats(&self) -> (u64, u64) {
        (self.evaluations, self.recreations)
    }

    pub fn release(&mut self, lib: Option<&NgxLibrary>) {
        if let (Some(ngx), Some(handle)) = (lib, self.handle.take()) {
            // SAFETY: caller ensures GPU idle before releasing feature.
            let _ = unsafe { (ngx.release_feature)(handle) };
        }
        self.handle = None;
        self.spec = None;
    }
}
