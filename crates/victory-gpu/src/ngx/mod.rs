//! Linux NGX DLSS Super Resolution, DLSS-G 2x Frame Generation, and Reflex (`D3`/`D4`).
//!
//! Shares the portable `UpscaleDispatch` input capture from
//! `victory_hle::modules::fidelityfx` (`D2`), probes `libnvidia-ngx.so.1`
//! dynamically via `loader` without static linking, validates all image
//! formats/storage usage/sizes on CPU before calling NGX, and supports live
//! On/Off + preset switches.

pub mod dlss_fg;
pub mod dlss_rr;
pub mod dlss_sr;
pub mod latewarp;
pub mod loader;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use victory_vulkan::device::Device;

use crate::streamline::plan::{
    COLOUR, DEPTH, EXPOSURE, MOTION, Mode, OUTPUT, Taken, UpscaleDispatch,
};

use dlss_fg::{DlssFgContext, DynamicFgTarget, FrameGenMode, ReflexController};
use dlss_rr::{DlssRrConfig, DlssRrContext, RrPreset};
use dlss_sr::{DlssPreset, DlssSrConfig, DlssSrContext, SrEvalInputs, VK_IMAGE_USAGE_STORAGE_BIT};
use loader::{LoadError, NgxLibrary};

/// PCI vendor ID for NVIDIA adapters (`0x10DE`).
pub const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// Feature readiness exposed to settings/UI capability checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    Ready,
    Disabled(&'static str),
}

impl Capability {
    pub fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }

    pub fn disabled_reason(self) -> Option<&'static str> {
        match self {
            Self::Ready => None,
            Self::Disabled(why) => Some(why),
        }
    }
}

/// Combined Super Resolution + Frame Generation + Ray Reconstruction capability summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgxCapabilities {
    pub sr: Capability,
    pub fg: Capability,
    pub rr: Capability,
}

/// Vulkan image + view descriptor validated before NGX dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInputDesc {
    pub image_raw: u64,
    pub view_raw: u64,
    pub format: i32,
    pub extent: [u32; 2],
    pub usage: u32,
}

impl ImageInputDesc {
    pub fn is_valid_handle(self) -> bool {
        self.image_raw != 0 && self.view_raw != 0
    }
}

/// Runtime status snapshot for overlay/UI diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NgxStatus {
    pub dlss_enabled: bool,
    pub framegen_enabled: bool,
    pub fg_mode: FrameGenMode,
    pub rr_enabled: bool,
    pub sr_ready: bool,
    pub fg_ready: bool,
    pub rr_ready: bool,
    pub sr_dispatches: u64,
    pub sr_recreations: u64,
    pub rr_dispatches: u64,
    pub fg_frames: u64,
    pub forwarded_to_title: u64,
}

/// Environment configuration read once at startup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgxEnvConfig {
    pub dlss: bool,
    pub framegen: bool,
    pub mode: Mode,
    pub preset: DlssPreset,
    pub sharpness: f32,
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
}

impl NgxEnvConfig {
    pub fn from_env() -> Result<Self, String> {
        let on = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"))
        };
        let mode = match std::env::var("VICTORY_DLSS_MODE") {
            Ok(name) => Mode::from_name(&name).ok_or_else(|| {
                format!(
                    "VICTORY_DLSS_MODE={name}: expected dlaa, quality, balanced, performance, or ultraperformance"
                )
            })?,
            Err(_) => Mode::Quality,
        };
        let preset = match std::env::var("VICTORY_DLSS_PRESET") {
            Ok(name) => DlssPreset::from_name(&name).ok_or_else(|| {
                format!("VICTORY_DLSS_PRESET={name}: expected default, e, f, j, k, l, or m")
            })?,
            Err(_) => DlssPreset::Default,
        };
        Ok(Self {
            dlss: on("VICTORY_DLSS"),
            framegen: on("VICTORY_FRAMEGEN"),
            mode,
            preset,
            sharpness: 0.0,
            jitter: crate::streamline::plan::pair(std::env::var("VICTORY_DLSS_JITTER").ok().as_deref()),
            mvec: crate::streamline::plan::pair(std::env::var("VICTORY_DLSS_MV").ok().as_deref()),
        })
    }
}

struct NgxRuntime {
    sr_cfg: Mutex<DlssSrConfig>,
    sr_ctx: Mutex<DlssSrContext>,
    rr_cfg: Mutex<DlssRrConfig>,
    rr_ctx: Mutex<DlssRrContext>,
    fg_ctx: Mutex<DlssFgContext>,
    reflex: Mutex<ReflexController>,
    lib: Mutex<Option<Arc<NgxLibrary>>>,
    load_error: Mutex<Option<LoadError>>,
    capabilities: Mutex<Option<NgxCapabilities>>,
}

impl Default for NgxRuntime {
    fn default() -> Self {
        Self {
            sr_cfg: Mutex::new(DlssSrConfig::default()),
            sr_ctx: Mutex::new(DlssSrContext::default()),
            rr_cfg: Mutex::new(DlssRrConfig::default()),
            rr_ctx: Mutex::new(DlssRrContext::default()),
            fg_ctx: Mutex::new(DlssFgContext::default()),
            reflex: Mutex::new(ReflexController::default()),
            lib: Mutex::new(None),
            load_error: Mutex::new(None),
            capabilities: Mutex::new(None),
        }
    }
}

static RUNTIME: OnceLock<NgxRuntime> = OnceLock::new();
static SERVING: AtomicBool = AtomicBool::new(false);
static DLSS_ENABLED: AtomicBool = AtomicBool::new(false);
static FRAMEGEN_ENABLED: AtomicBool = AtomicBool::new(false);
static RR_ENABLED: AtomicBool = AtomicBool::new(false);
static RAY_TRACING_ENABLED: AtomicBool = AtomicBool::new(true);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static FRAME_SEQ: AtomicU64 = AtomicU64::new(0);

fn runtime() -> &'static NgxRuntime {
    RUNTIME.get_or_init(NgxRuntime::default)
}

/// Initializes NGX switches from environment variables.
pub fn init_from_env() -> Result<NgxCapabilities, String> {
    let cfg = NgxEnvConfig::from_env()?;
    let rt = runtime();
    {
        let mut sr = rt.sr_cfg.lock();
        sr.enabled = cfg.dlss;
        sr.mode = cfg.mode;
        sr.preset = cfg.preset;
        sr.sharpness = cfg.sharpness;
        sr.jitter_multiplier = cfg.jitter;
        sr.mvec_multiplier = cfg.mvec;
    }
    rt.fg_ctx.lock().set_enabled(cfg.framegen);
    DLSS_ENABLED.store(cfg.dlss, Release);
    FRAMEGEN_ENABLED.store(cfg.framegen, Release);
    SERVING.store(cfg.dlss || cfg.framegen, Release);

    if cfg.dlss || cfg.framegen {
        match NgxLibrary::load() {
            Ok(lib) => {
                *rt.lib.lock() = Some(Arc::new(lib));
                *rt.load_error.lock() = None;
            }
            Err(err) => {
                *rt.load_error.lock() = Some(err);
            }
        }
    }
    Ok(current_capabilities())
}

/// Probes hardware and driver NGX capabilities against a live `Device`.
pub fn probe_device(device: &Device) -> NgxCapabilities {
    let load_err = runtime().load_error.lock().clone();
    let caps = probe_capabilities(
        device.vendor_id(),
        &device.name(),
        device.ngx_extensions_enabled(),
        device.low_latency2_enabled(),
        device.present_id_wait_enabled(),
        load_err.as_ref(),
    );
    *runtime().capabilities.lock() = Some(caps);
    caps
}

/// Pure capability evaluator testable without a Vulkan device.
pub fn probe_capabilities(
    vendor_id: u32,
    adapter_name: &str,
    ngx_extensions_enabled: bool,
    low_latency2_enabled: bool,
    present_id_wait_enabled: bool,
    ngx_load_error: Option<&LoadError>,
) -> NgxCapabilities {
    let rt_on = RAY_TRACING_ENABLED.load(Acquire);
    NgxCapabilities {
        sr: dlss_sr::probe_capability(vendor_id, ngx_extensions_enabled, ngx_load_error),
        fg: dlss_fg::probe_fg_capability(
            vendor_id,
            adapter_name,
            ngx_extensions_enabled,
            low_latency2_enabled,
            present_id_wait_enabled,
            ngx_load_error,
        ),
        rr: dlss_rr::probe_rr_capability(
            rt_on,
            vendor_id,
            ngx_extensions_enabled,
            ngx_load_error,
            dlss_rr::dlssd_library_present(),
        ),
    }
}

pub fn current_capabilities() -> NgxCapabilities {
    if let Some(caps) = *runtime().capabilities.lock() {
        return caps;
    }
    let err = runtime().load_error.lock().clone();
    let err_ref = err.as_ref();
    let rt_on = RAY_TRACING_ENABLED.load(Acquire);
    NgxCapabilities {
        sr: Capability::Disabled(
            err_ref
                .map(LoadError::disabled_reason)
                .unwrap_or("needs an NVIDIA RTX card"),
        ),
        fg: Capability::Disabled(
            err_ref
                .map(LoadError::disabled_reason)
                .unwrap_or("needs an NVIDIA RTX card"),
        ),
        rr: Capability::Disabled(if !rt_on {
            "needs Ray Tracing On"
        } else {
            err_ref
                .map(LoadError::disabled_reason)
                .unwrap_or("needs an NVIDIA RTX card")
        }),
    }
}

fn update_serving() {
    SERVING.store(
        DLSS_ENABLED.load(Acquire) || FRAMEGEN_ENABLED.load(Acquire) || RR_ENABLED.load(Acquire),
        Release,
    );
}

/// Live DLSS Super Resolution toggle.
pub fn set_dlss_enabled(enabled: bool) {
    DLSS_ENABLED.store(enabled, Release);
    runtime().sr_cfg.lock().enabled = enabled;
    update_serving();
}

/// Live DLSS preset selector.
pub fn set_dlss_preset(preset: DlssPreset) {
    runtime().sr_cfg.lock().preset = preset;
}

/// Live DLSS preset selector by setting name (`auto`, `default`, `e`..`m`).
pub fn set_dlss_preset_name(name: &str) {
    if let Some(p) = DlssPreset::from_name(name) {
        set_dlss_preset(p);
    }
    if let Some(rr_p) = RrPreset::from_name(name) {
        runtime().rr_cfg.lock().preset = rr_p;
    }
}

/// Live MFG toggle (`Off` vs `X2`).
pub fn set_framegen_enabled(enabled: bool) {
    set_framegen_mode(if enabled {
        FrameGenMode::X2
    } else {
        FrameGenMode::Off
    });
}

/// Live MFG mode selector (`Off | 2x | 3x | 4x | Dynamic`).
pub fn set_framegen_mode(mode: FrameGenMode) {
    FRAMEGEN_ENABLED.store(mode.is_enabled(), Release);
    runtime().fg_ctx.lock().set_mode(mode);
    update_serving();
}

/// Live MFG mode selector by setting value (`0`, `2x`, `3x`, `4x`, `dynamic`).
pub fn set_framegen_mode_name(name: &str) {
    if let Some(mode) = FrameGenMode::from_name(name) {
        set_framegen_mode(mode);
    }
}

/// Live Dynamic MFG target FPS selector (`120`, `144`, `165`, `240`).
pub fn set_dynamic_fg_target_name(name: &str) {
    if let Some(target) = DynamicFgTarget::from_name(name) {
        runtime().fg_ctx.lock().set_dynamic_target(target);
    }
}

/// Updates whether hardware Ray Tracing is active (required by DLSS-RR).
pub fn set_ray_tracing_enabled(enabled: bool) {
    RAY_TRACING_ENABLED.store(enabled, Release);
    runtime().rr_cfg.lock().ray_tracing_enabled = enabled;
}

/// Live DLSS Ray Reconstruction toggle.
pub fn set_ray_reconstruction_enabled(enabled: bool) {
    RR_ENABLED.store(enabled, Release);
    runtime().rr_cfg.lock().enabled = enabled;
    update_serving();
}

pub fn serving() -> bool {
    SERVING.load(Acquire)
}

pub fn upscaling() -> bool {
    DLSS_ENABLED.load(Acquire)
}

pub fn forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

pub fn upscaler_destroyed(_context: usize) {
    let rt = runtime();
    let lib = rt.lib.lock().clone();
    rt.sr_ctx.lock().release(lib.as_deref());
}

fn target_desc(resource: *const crate::object::Object, ffx_state: u32) -> Option<ImageInputDesc> {
    if resource.is_null() {
        return None;
    }
    let (image_raw, view_raw, format, width, height) = crate::target::handles(resource)?;
    // FFX UAV (`0x2`) output implies storage capability on the host image.
    let usage = if ffx_state == 0x2 {
        VK_IMAGE_USAGE_STORAGE_BIT
    } else {
        0
    };
    Some(ImageInputDesc {
        image_raw,
        view_raw,
        format,
        extent: [width, height],
        usage,
    })
}

/// Captures FFX upscale dispatch on Linux (`D2` -> `D3`/`D4`), validating
/// inputs on CPU before updating NGX DLSS SR and DLSS-G 2x contexts.
pub fn upscale(up: &UpscaleDispatch) -> Taken {
    let dlss = DLSS_ENABLED.load(Acquire);
    let fg = FRAMEGEN_ENABLED.load(Acquire);
    if !dlss && !fg {
        return Taken::No("NGX DLSS and Frame Generation are disabled");
    }
    let rt = runtime();
    let Some(colour) = target_desc(up.resources[COLOUR].0, up.resources[COLOUR].1) else {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    };
    let Some(depth) = target_desc(up.resources[DEPTH].0, up.resources[DEPTH].1) else {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    };
    let Some(motion_vectors) = target_desc(up.resources[MOTION].0, up.resources[MOTION].1) else {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    };
    let Some(output) = target_desc(up.resources[OUTPUT].0, up.resources[OUTPUT].1) else {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    };
    let exposure = target_desc(up.resources[EXPOSURE].0, up.resources[EXPOSURE].1);

    let frame_id = FRAME_SEQ.fetch_add(1, Relaxed) + 1;
    if fg {
        let _ = rt.fg_ctx.lock().capture_from_dispatch(
            frame_id,
            up,
            output,
            depth,
            motion_vectors,
        );
    }

    if !dlss {
        return Taken::Noted;
    }

    let cfg = *rt.sr_cfg.lock();
    let inputs = SrEvalInputs {
        colour,
        depth,
        motion_vectors,
        exposure,
        output,
        camera: up.camera.planes_in_order(),
        pre_exposure: up.pre_exposure,
    };
    let block = match dlss_sr::validate_and_build_params(&inputs, &cfg) {
        Ok(b) => b,
        Err(why) => return Taken::No(why.reason()),
    };

    if rt.lib.lock().is_none() {
        return Taken::No("libnvidia-ngx.so.1 is not loaded");
    }

    let mut sr_ctx = rt.sr_ctx.lock();
    sr_ctx.prepare_for_block(&block);
    sr_ctx.note_evaluation();
    Taken::Dlss
}

/// Hands off pre-overlay 3D HUDless colour + captured D2 depth/MVs/camera to D4.
pub fn note_3d_frame_from_dispatch(
    up: &UpscaleDispatch,
    hudless_color: ImageInputDesc,
    depth: ImageInputDesc,
    motion_vectors: ImageInputDesc,
) -> Result<(), dlss_fg::FgValidationError> {
    let frame_id = FRAME_SEQ.fetch_add(1, Relaxed) + 1;
    runtime()
        .fg_ctx
        .lock()
        .capture_from_dispatch(frame_id, up, hudless_color, depth, motion_vectors)
}

/// Configures `VK_NV_low_latency2` Reflex sleep mode for a swapchain.
pub fn configure_reflex(device: &Device, swapchain_raw: u64, enabled: bool, boost: bool) -> Result<(), String> {
    let rt = runtime();
    let mut reflex = rt.reflex.lock();
    reflex.configure(enabled, boost, 0);
    reflex.apply_sleep_mode(device, swapchain_raw)
}

/// Emits a `VK_NV_low_latency2` frame latency marker.
pub fn mark_reflex(device: &Device, swapchain_raw: u64, present_id: u64, marker: dlss_fg::LatencyMarker) {
    runtime()
        .reflex
        .lock()
        .mark(device, swapchain_raw, present_id, marker);
}

pub fn status_snapshot() -> NgxStatus {
    let rt = runtime();
    let caps = current_capabilities();
    let (sr_dispatches, sr_recreations) = rt.sr_ctx.lock().stats();
    let (rr_dispatches, _) = rt.rr_ctx.lock().stats();
    let fg = rt.fg_ctx.lock();
    NgxStatus {
        dlss_enabled: DLSS_ENABLED.load(Acquire),
        framegen_enabled: FRAMEGEN_ENABLED.load(Acquire),
        fg_mode: fg.mode(),
        rr_enabled: RR_ENABLED.load(Acquire),
        sr_ready: caps.sr.is_ready(),
        fg_ready: caps.fg.is_ready(),
        rr_ready: caps.rr.is_ready(),
        sr_dispatches,
        sr_recreations,
        rr_dispatches,
        fg_frames: fg.interpolated_count(),
        forwarded_to_title: FORWARDED.load(Relaxed),
    }
}
