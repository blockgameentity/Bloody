//! CPU unit tests for Linux NGX loader, DLSS SR validation/lifecycle, and DLSS-G 2x (`D1`–`D4`).

use std::path::Path;

use crate::object::Object;
use crate::streamline::plan::{
    Camera, FFX_AUTO_EXPOSURE, FFX_DEPTH_INVERTED, FFX_DISPLAY_RESOLUTION_MOTION_VECTORS,
    FFX_HIGH_DYNAMIC_RANGE, Mode, UpscaleDispatch,
};

use super::dlss_fg::{
    DlssFgContext, DynamicFgController, DynamicFgTarget, FgValidationError, FrameGenMode,
    is_rtx_card_name, probe_fg_capability, subframe_present_intervals,
};
use super::dlss_rr::{
    DlssRrConfig, DlssRrContext, NGX_FEATURE_RAY_RECONSTRUCTION, RrEvalInputs, RrPreset,
    RrValidationError, probe_rr_capability, validate_and_build_rr_params,
};
use super::dlss_sr::{
    DlssPreset, DlssSrConfig, DlssSrContext, FeatureSpec, SrEvalInputs, VK_IMAGE_USAGE_STORAGE_BIT,
    ValidationError, is_color_vk_format, is_depth_vk_format, is_motion_vector_vk_format,
    probe_capability, validate_and_build_params,
};
use super::loader::{LoadError, NGX_LIB_NAME, NGX_RESULT_FAIL, NGX_RESULT_SUCCESS, NgxLibrary};
use super::{Capability, ImageInputDesc, NVIDIA_VENDOR_ID};

const VK_FMT_R16G16B16A16_SFLOAT: i32 = 97;
const VK_FMT_D32_SFLOAT: i32 = 126;
const VK_FMT_R16G16_SFLOAT: i32 = 79;

fn img(handle: u64, format: i32, extent: [u32; 2], usage: u32) -> ImageInputDesc {
    ImageInputDesc {
        image_raw: handle,
        view_raw: handle + 1,
        format,
        extent,
        usage,
    }
}

fn sample_camera(render: [u32; 2], output: [u32; 2], flags: u32) -> Camera {
    Camera {
        jitter: [0.25, -0.5],
        motion_scale: [-1.0, 1.0],
        render,
        output,
        near: 0.15,
        far: 10_000.0,
        fov_y: 1.1,
        reset: false,
        flags,
    }
}

fn sample_sr_inputs(render: [u32; 2], output: [u32; 2]) -> SrEvalInputs {
    SrEvalInputs {
        colour: img(0x100, VK_FMT_R16G16B16A16_SFLOAT, render, 0),
        depth: img(0x200, VK_FMT_D32_SFLOAT, render, 0),
        motion_vectors: img(0x300, VK_FMT_R16G16_SFLOAT, render, 0),
        exposure: None,
        output: img(
            0x400,
            VK_FMT_R16G16B16A16_SFLOAT,
            output,
            VK_IMAGE_USAGE_STORAGE_BIT,
        ),
        camera: sample_camera(render, output, FFX_HIGH_DYNAMIC_RANGE | FFX_DEPTH_INVERTED),
        pre_exposure: 1.0,
    }
}

#[test]
fn honest_capability_reasons_for_sr_and_fg() {
    let _serial = crate::test_serial::lock();
    // Non-NVIDIA GPU -> needs an NVIDIA RTX card
    assert_eq!(
        probe_capability(0x1002, false, None),
        Capability::Disabled("needs an NVIDIA RTX card")
    );
    assert_eq!(
        probe_fg_capability(0x1002, "AMD Radeon RX 7900 XTX", false, false, false, None),
        Capability::Disabled("needs an NVIDIA RTX card")
    );

    // Missing libnvidia-ngx.so.1 -> not installed — Get
    let missing = LoadError::MissingLibrary("not found".to_owned());
    assert_eq!(
        probe_capability(NVIDIA_VENDOR_ID, true, Some(&missing)),
        Capability::Disabled("not installed — Get")
    );
    assert_eq!(
        probe_fg_capability(
            NVIDIA_VENDOR_ID,
            "NVIDIA GeForce RTX 4090",
            true,
            true,
            true,
            Some(&missing),
        ),
        Capability::Disabled("not installed — Get")
    );

    // Corrupt/missing NGX symbol -> reinstall
    let corrupt = LoadError::MissingSymbol("NVSDK_NGX_VULKAN_Init");
    assert_eq!(
        probe_capability(NVIDIA_VENDOR_ID, true, Some(&corrupt)),
        Capability::Disabled("reinstall")
    );

    // Native MFG Unlocker: RTX 20 / 30 / 40 / 50 all unlock cleanly; GTX / non-NVIDIA fall back honestly!
    assert_eq!(probe_capability(NVIDIA_VENDOR_ID, true, None), Capability::Ready);
    for rtx_card in [
        "NVIDIA GeForce RTX 2070 SUPER",
        "NVIDIA GeForce RTX 3080",
        "NVIDIA GeForce RTX 4090",
        "NVIDIA GeForce RTX 5090",
    ] {
        assert_eq!(
            probe_fg_capability(NVIDIA_VENDOR_ID, rtx_card, true, true, true, None),
            Capability::Ready,
            "expected MFG unlocked on {rtx_card}"
        );
    }
    assert_eq!(
        probe_fg_capability(
            NVIDIA_VENDOR_ID,
            "NVIDIA GeForce GTX 1660 Ti",
            true,
            true,
            true,
            None,
        ),
        Capability::Disabled("needs an NVIDIA RTX card")
    );
    assert!(is_rtx_card_name("NVIDIA GeForce RTX 2080 Ti"));
    assert!(!is_rtx_card_name("NVIDIA GeForce GTX 1080"));
}

#[test]
fn mfg_multi_frame_counts_dynamic_hysteresis_and_subframe_pacing() {
    let _serial = crate::test_serial::lock();
    assert_eq!(FrameGenMode::multi_frame_count(2), 1);
    assert_eq!(FrameGenMode::multi_frame_count(3), 2);
    assert_eq!(FrameGenMode::multi_frame_count(4), 3);
    assert_eq!(FrameGenMode::from_name("3x"), Some(FrameGenMode::X3));
    assert_eq!(FrameGenMode::from_name("4x"), Some(FrameGenMode::X4));
    assert_eq!(FrameGenMode::from_name("dynamic"), Some(FrameGenMode::Dynamic));

    // Evenly spaced sub-frame intervals across 1..=4x
    let intervals_4x = subframe_present_intervals(16.0, 4);
    assert_eq!(intervals_4x.len(), 4);
    assert!((intervals_4x[0] - 0.0).abs() < 1e-4);
    assert!((intervals_4x[1] - 4.0).abs() < 1e-4);
    assert!((intervals_4x[2] - 8.0).abs() < 1e-4);
    assert!((intervals_4x[3] - 12.0).abs() < 1e-4);

    // Dynamic MFG with 144 FPS target (~6.94 ms display budget):
    let mut dyn_ctrl = DynamicFgController::default();
    dyn_ctrl.target = DynamicFgTarget::Fps144;
    // 25 ms render time misses 6.94 ms even at 2x (12.5 ms) -> escalates to 3x, then 4x after cooldown!
    assert_eq!(dyn_ctrl.update(25.0), 2);
    for _ in 0..12 {
        assert_eq!(dyn_ctrl.update(25.0), 2, "hysteresis must hold during cooldown");
    }
    assert_eq!(dyn_ctrl.update(25.0), 3);

    // Once render drops to 4.5 ms (< 0.85 * 6.94 ms even at 1x/2x), steps back down after cooldown.
    for _ in 0..30 {
        dyn_ctrl.update(4.5);
    }
    assert_eq!(dyn_ctrl.generated_count(), 1);
}

#[test]
fn dlss_ray_reconstruction_validates_inputs_and_requires_ray_tracing() {
    let _serial = crate::test_serial::lock();
    let missing = LoadError::MissingLibrary("missing".to_owned());
    assert_eq!(
        probe_rr_capability(false, NVIDIA_VENDOR_ID, true, None, true),
        Capability::Disabled("needs Ray Tracing On")
    );
    assert_eq!(
        probe_rr_capability(true, 0x1002, false, None, true),
        Capability::Disabled("needs an NVIDIA RTX card")
    );
    assert_eq!(
        probe_rr_capability(true, NVIDIA_VENDOR_ID, true, Some(&missing), false),
        Capability::Disabled("not installed — Get")
    );
    assert_eq!(
        probe_rr_capability(true, NVIDIA_VENDOR_ID, true, None, true),
        Capability::Ready
    );

    let r = [1706, 960];
    let o = [2560, 1440];
    let inputs = RrEvalInputs {
        colour: img(0x10, VK_FMT_R16G16B16A16_SFLOAT, r, 0),
        depth: img(0x20, VK_FMT_D32_SFLOAT, r, 0),
        motion_vectors: img(0x30, VK_FMT_R16G16_SFLOAT, r, 0),
        exposure: None,
        diffuse_albedo: img(0x40, VK_FMT_R16G16B16A16_SFLOAT, r, 0),
        specular_albedo: img(0x50, VK_FMT_R16G16B16A16_SFLOAT, r, 0),
        normals: img(0x60, VK_FMT_R16G16B16A16_SFLOAT, r, 0),
        roughness: img(0x70, VK_FMT_R16G16B16A16_SFLOAT, r, 0),
        output: img(0x80, VK_FMT_R16G16B16A16_SFLOAT, o, VK_IMAGE_USAGE_STORAGE_BIT),
        camera: sample_camera(r, o, FFX_HIGH_DYNAMIC_RANGE | FFX_DEPTH_INVERTED),
        pre_exposure: 1.0,
    };
    let mut cfg = DlssRrConfig {
        enabled: true,
        ray_tracing_enabled: false,
        preset: RrPreset::D,
        ..DlssRrConfig::default()
    };
    assert_eq!(
        validate_and_build_rr_params(&inputs, &cfg),
        Err(RrValidationError::RayTracingDisabled)
    );
    cfg.ray_tracing_enabled = true;
    let block = validate_and_build_rr_params(&inputs, &cfg).expect("valid RR inputs");
    assert_eq!(block.feature_id, NGX_FEATURE_RAY_RECONSTRUCTION);
    assert_eq!(block.rr_preset, RrPreset::D.raw());

    let mut no_storage = inputs;
    no_storage.output.usage = 0;
    assert_eq!(
        validate_and_build_rr_params(&no_storage, &cfg),
        Err(RrValidationError::OutputMissingStorageUsage)
    );

    let mut rr_ctx = DlssRrContext::default();
    assert_eq!(rr_ctx.prepare_for_block(&block), (true, false));
    assert_eq!(rr_ctx.prepare_for_block(&block), (false, false));
    rr_ctx.note_evaluation();
    assert_eq!(rr_ctx.stats(), (1, 0));
}

#[test]
fn dlss_sr_validates_formats_storage_usage_and_extents() {
    let _serial = crate::test_serial::lock();
    let cfg = DlssSrConfig {
        enabled: true,
        mode: Mode::Quality,
        preset: DlssPreset::K,
        sharpness: 0.25,
        jitter_multiplier: [1.0, -1.0],
        mvec_multiplier: [1.0, 1.0],
    };
    let good = sample_sr_inputs([1706, 960], [2560, 1440]);
    let block = validate_and_build_params(&good, &cfg).expect("valid inputs build params");
    assert_eq!(block.render_size, [1706, 960]);
    assert_eq!(block.output_size, [2560, 1440]);
    assert_eq!(block.perf_quality_value, 2); // Quality
    assert_eq!(block.render_preset, 11); // Preset K
    assert_eq!(block.jitter_offset, [0.25, 0.5]);
    assert!(block.is_hdr);
    assert!(block.depth_inverted);
    assert!(block.auto_exposure);

    // Output missing VK_IMAGE_USAGE_STORAGE_BIT
    let mut no_storage = good;
    no_storage.output.usage = 0;
    assert_eq!(
        validate_and_build_params(&no_storage, &cfg),
        Err(ValidationError::OutputMissingStorageUsage)
    );

    // Depth has a color format instead of depth format
    let mut bad_depth = good;
    bad_depth.depth.format = VK_FMT_R16G16B16A16_SFLOAT;
    assert_eq!(
        validate_and_build_params(&bad_depth, &cfg),
        Err(ValidationError::InvalidDepthFormat(VK_FMT_R16G16B16A16_SFLOAT))
    );

    // Colour has depth format
    let mut bad_colour = good;
    bad_colour.colour.format = VK_FMT_D32_SFLOAT;
    assert_eq!(
        validate_and_build_params(&bad_colour, &cfg),
        Err(ValidationError::InvalidColorFormat("colour", VK_FMT_D32_SFLOAT))
    );

    // Motion vectors with wrong extent vs FFX_DISPLAY_RESOLUTION_MOTION_VECTORS
    let mut display_mv = good;
    display_mv.camera.flags |= FFX_DISPLAY_RESOLUTION_MOTION_VECTORS | FFX_AUTO_EXPOSURE;
    assert_eq!(
        validate_and_build_params(&display_mv, &cfg),
        Err(ValidationError::ExtentMismatch("motion_vectors"))
    );
    display_mv.motion_vectors.extent = [2560, 1440];
    assert!(validate_and_build_params(&display_mv, &cfg).is_ok());

    // Render larger than output rejected
    let bad_dims = sample_sr_inputs([2561, 1440], [2560, 1440]);
    assert_eq!(
        validate_and_build_params(&bad_dims, &cfg),
        Err(ValidationError::RenderExceedsOutput)
    );

    // Non-finite jitter rejected
    let mut nan_jitter = good;
    nan_jitter.camera.jitter[0] = f32::NAN;
    assert_eq!(
        validate_and_build_params(&nan_jitter, &cfg),
        Err(ValidationError::NonFiniteCameraParam("jitter"))
    );
}

#[test]
fn dlss_sr_lazy_feature_creation_and_resize_recreation() {
    let _serial = crate::test_serial::lock();
    let mut ctx = DlssSrContext::default();
    assert!(!ctx.has_feature());
    assert_eq!(ctx.active_spec(), None);

    let cfg = DlssSrConfig {
        enabled: true,
        mode: Mode::Quality,
        preset: DlssPreset::K,
        ..DlssSrConfig::default()
    };
    let b1 = validate_and_build_params(&sample_sr_inputs([1706, 960], [2560, 1440]), &cfg).unwrap();
    // First dispatch lazily allocates feature spec
    assert_eq!(ctx.prepare_for_block(&b1), (true, false));
    assert_eq!(
        ctx.active_spec(),
        Some(FeatureSpec {
            render: [1706, 960],
            output: [2560, 1440],
            perf_quality: 2,
        })
    );

    // Subsequent dispatch at same size reuses without recreation
    assert_eq!(ctx.prepare_for_block(&b1), (false, false));

    // Render/output resize triggers recreation
    let b2 = validate_and_build_params(&sample_sr_inputs([2560, 1440], [3840, 2160]), &cfg).unwrap();
    assert_eq!(ctx.prepare_for_block(&b2), (true, true));
    ctx.note_evaluation();
    assert_eq!(ctx.stats(), (1, 1));

    ctx.release(None);
    assert_eq!(ctx.active_spec(), None);
}

#[test]
fn dlss_fg_captures_pre_overlay_3d_plane_from_d2_dispatch() {
    let _serial = crate::test_serial::lock();
    let mut fg = DlssFgContext::default();
    assert!(!fg.is_enabled());
    fg.set_enabled(true);
    assert!(fg.is_enabled());

    let mut cam = sample_camera([1706, 960], [2560, 1440], FFX_DEPTH_INVERTED);
    // Title swaps near/far when depth is inverted; capture must normalize plane order.
    (cam.near, cam.far) = (10_000.0, 0.15);
    let dispatch = UpscaleDispatch {
        context: 0xdeadbeef,
        list: std::ptr::null::<Object>(),
        resources: [(std::ptr::null::<Object>(), 0); 7],
        camera: cam,
        pre_exposure: 1.25,
        frame_ms: 16.6,
    };

    let hudless = img(0x1000, VK_FMT_R16G16B16A16_SFLOAT, [2560, 1440], 0);
    let depth = img(0x2000, VK_FMT_D32_SFLOAT, [1706, 960], 0);
    let mvs = img(0x3000, VK_FMT_R16G16_SFLOAT, [1706, 960], 0);

    fg.capture_from_dispatch(42, &dispatch, hudless, depth, mvs)
        .expect("3d plane inputs valid");
    let captured = fg.last_captured().expect("captured present");
    assert_eq!(captured.frame_id, 42);
    assert_eq!((captured.camera.near, captured.camera.far), (0.15, 10_000.0));
    assert_eq!(captured.hudless_color.image_raw, 0x1000);

    // Reject hudless image with wrong extent
    let bad_hudless = img(0x1000, VK_FMT_R16G16B16A16_SFLOAT, [1280, 720], 0);
    assert_eq!(
        fg.capture_from_dispatch(43, &dispatch, bad_hudless, depth, mvs),
        Err(FgValidationError::ExtentMismatch("hudless_color"))
    );

    // Disabling live drops captured frame cleanly
    fg.set_enabled(false);
    assert!(fg.last_captured().is_none());
}

#[test]
fn loader_gracefully_handles_missing_and_present_ngx_shared_object() {
    let _serial = crate::test_serial::lock();
    assert!(!NgxLibrary::is_success(NGX_RESULT_FAIL));
    assert!(NgxLibrary::is_success(NGX_RESULT_SUCCESS));

    let err = NgxLibrary::load_path(Path::new("/nonexistent/dir/libnvidia-ngx.so.1"))
        .err()
        .expect("nonexistent path must fail cleanly");
    assert_eq!(err.disabled_reason(), "not installed — Get");

    // When NVIDIA's runtime library is installed on the host, verify real symbol resolution!
    let host_ngx = Path::new("/run/opengl-driver/lib").join(NGX_LIB_NAME);
    if host_ngx.exists() {
        let lib = NgxLibrary::load_path(&host_ngx)
            .expect("host libnvidia-ngx.so.1 should resolve all NGX_VULKAN entry points");
        assert!(lib.get_feature_requirements.is_some());
        assert!(lib.get_device_ext_reqs.is_some());
    }

    assert!(is_depth_vk_format(VK_FMT_D32_SFLOAT));
    assert!(!is_color_vk_format(VK_FMT_D32_SFLOAT));
    assert!(is_motion_vector_vk_format(VK_FMT_R16G16_SFLOAT));
}
