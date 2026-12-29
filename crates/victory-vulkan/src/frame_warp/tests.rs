use super::*;

#[test]
fn spv_header_is_valid_spirv_magic_and_word_aligned() {
    assert!(spv::COMP_SPV.len() > 32);
    assert_eq!(spv::COMP_SPV[0], 0x0723_0203);
}

#[test]
fn push_constants_layout_matches_glsl_std430_block() {
    assert_eq!(std::mem::size_of::<PushConstants>(), 32);
    assert_eq!(std::mem::offset_of!(PushConstants, shift_uv), 0);
    assert_eq!(std::mem::offset_of!(PushConstants, extent), 8);
    assert_eq!(std::mem::offset_of!(PushConstants, edge_feather), 16);
    assert_eq!(std::mem::offset_of!(PushConstants, sharpen), 20);
    assert_eq!(std::mem::offset_of!(PushConstants, frame_idx), 24);
    assert_eq!(std::mem::offset_of!(PushConstants, flags), 28);
}

#[test]
fn mouse_and_stick_deltas_accumulate_clamp_and_agree_on_y_sign() {
    clear_pending_delta();
    set_gains(0.5, 0.5);
    push_mouse_motion(100.0, -50.0);
    push_mouse_motion(100.0, 0.0);
    let ext = vk::Extent2D {
        width: 2000,
        height: 1000,
    };
    let uv = sample_and_consume_uv(ext);
    assert!((uv[0] - 0.05).abs() < 1e-4, "got {}", uv[0]);
    assert!((uv[1] - (-0.025)).abs() < 1e-4, "got {}", uv[1]);
    // Second read after consume must be zero.
    assert_eq!(sample_and_consume_uv(ext), [0.0, 0.0]);

    // Non-finite mouse inputs are ignored.
    push_mouse_motion(f64::NAN, 10.0);
    push_mouse_motion(10.0, f64::INFINITY);
    assert_eq!(sample_and_consume_uv(ext), [0.0, 0.0]);

    // Extreme flick clamps to MAX_UV_SHIFT on both axes.
    push_mouse_motion(4000.0, -4000.0);
    let clamped = sample_and_consume_uv(ext);
    assert!((clamped[0] - input::MAX_UV_SHIFT).abs() < 1e-6);
    assert!((clamped[1] + input::MAX_UV_SHIFT).abs() < 1e-6);

    // Right-stick deadzone ignores drift.
    push_stick_look(0.05, 0.05, 16.0, (1920, 1080));
    assert_eq!(sample_and_consume_uv(ext), [0.0, 0.0]);

    // Right-stick right (+rx) yields positive du; stick UP (+ry) yields
    // negative dv (matching mouse UP = -dy).
    push_stick_look(1.0, 0.0, 16.0, (2000, 1000));
    let stick_x = sample_and_consume_uv(ext);
    assert!(stick_x[0] > 0.001 && stick_x[0] <= input::MAX_UV_SHIFT);
    assert!(stick_x[1].abs() < 1e-5);

    push_stick_look(0.0, 1.0, 16.0, (2000, 1000));
    let stick_y = sample_and_consume_uv(ext);
    assert!(stick_y[0].abs() < 1e-5);
    assert!(
        stick_y[1] < -0.001 && stick_y[1] >= -input::MAX_UV_SHIFT,
        "got {}",
        stick_y[1]
    );
    set_gains(0.35, 0.45);
}

#[test]
fn zero_delta_is_exact_texel_center_at_4k_and_720p() {
    for ext in [[3840, 2160], [1280, 720], [3440, 1440]] {
        for p in [
            [0, 0],
            [ext[0] - 1, 0],
            [0, ext[1] - 1],
            [ext[0] / 2, ext[1] / 2],
            [ext[0] - 1, ext[1] - 1],
        ] {
            let (uv, out_dist) = input::warp_sample_uv(p, ext, [0.0, 0.0]);
            let expected = [
                (p[0] as f32 + 0.5) * (1.0 / ext[0] as f32),
                (p[1] as f32 + 0.5) * (1.0 / ext[1] as f32),
            ];
            let exact_div = [
                (p[0] as f32 + 0.5) / ext[0] as f32,
                (p[1] as f32 + 0.5) / ext[1] as f32,
            ];
            assert_eq!(uv, expected, "ext={ext:?} p={p:?}");
            // Note: at 3840, (3839.5 * (1/3840)) differs from (3839.5 / 3840) by 1 ULP
            // (~5.96e-8), which is why frame_warp.comp uses texelFetch for shift_uv == 0.
            assert!((uv[0] - exact_div[0]).abs() < 1e-6, "ext={ext:?} p={p:?}");
            assert!((uv[1] - exact_div[1]).abs() < 1e-6, "ext={ext:?} p={p:?}");
            assert_eq!(out_dist, 0.0, "ext={ext:?} p={p:?}");
        }
    }
}

#[test]
fn positive_shift_samples_ahead_so_turning_right_shifts_world_left() {
    let ext = [3840, 2160];
    let center = [1920, 1080];
    let (uv_zero, _) = input::warp_sample_uv(center, ext, [0.0, 0.0]);
    let (uv_right, dist_r) = input::warp_sample_uv(center, ext, [0.01, 0.0]);
    assert_eq!(dist_r, 0.0);
    assert!((uv_right[0] - (uv_zero[0] + 0.01)).abs() < 1e-6);
    assert!((uv_right[1] - uv_zero[1]).abs() < 1e-6);

    let (uv_down, dist_d) = input::warp_sample_uv(center, ext, [0.0, 0.01]);
    assert_eq!(dist_d, 0.0);
    assert!((uv_down[0] - uv_zero[0]).abs() < 1e-6);
    assert!((uv_down[1] - (uv_zero[1] + 0.01)).abs() < 1e-6);
}

#[test]
fn border_clamping_and_disocclusion_fade_are_continuous_at_4k() {
    let ext = [3840, 2160];
    let half_x = 0.5 / ext[0] as f32;
    let half_y = 0.5 / ext[1] as f32;

    // Right edge with positive shift enters disocclusion smoothly from t=0.
    let right = [ext[0] - 1, ext[1] / 2];
    let (uv_in, dist_in) = input::warp_sample_uv(right, ext, [0.0, 0.0]);
    assert_eq!(dist_in, 0.0);
    assert!((uv_in[0] - (1.0 - half_x)).abs() < 1e-6);

    let (uv_tiny, dist_tiny) = input::warp_sample_uv(right, ext, [1e-5, 0.0]);
    assert!((uv_tiny[0] - (1.0 - half_x)).abs() < 1e-6);
    assert!(dist_tiny > 0.0 && dist_tiny < 2e-5);
    assert!(
        input::border_blend_t(dist_tiny, input::DEFAULT_EDGE_FEATHER) < 1e-5,
        "tiny overshoot must not jump into border blur"
    );

    // Extreme shift clamps strictly inside [half_px, 1 - half_px].
    let (uv_far, dist_far) = input::warp_sample_uv([0, 0], ext, [-0.06, -0.06]);
    assert_eq!(uv_far, [half_x, half_y]);
    assert!(dist_far > 0.06);
    assert_eq!(
        input::border_blend_t(dist_far, input::DEFAULT_EDGE_FEATHER),
        1.0
    );

    // Mirror UV stays strictly in [0, 1] and reflects continuously.
    for v in [-0.06f32, -0.01, 0.0, 0.5, 1.0, 1.01, 1.06, 2.3] {
        let m = input::mirror_uv([v, 0.5]);
        assert!((0.0..=1.0).contains(&m[0]), "v={v} -> {}", m[0]);
        assert!((m[1] - 0.5).abs() < 1e-6);
    }
    assert!((input::mirror_uv([-0.02, 1.02])[0] - 0.02).abs() < 1e-6);
    assert!((input::mirror_uv([-0.02, 1.02])[1] - 0.98).abs() < 1e-6);
}

#[test]
fn sharpen_ramps_smoothly_with_subpixel_shift_and_ignores_non_finite() {
    let ext = [3840, 2160];
    assert_eq!(input::sharpen_for_shift([0.0, 0.0], ext), 0.0);
    assert_eq!(input::sharpen_for_shift([f32::NAN, 0.0], ext), 0.0);
    assert_eq!(input::sharpen_for_shift([0.0, f32::INFINITY], ext), 0.0);
    // Tiny 0.04 px shift at 4K stays near zero (no popping).
    let tiny = input::sharpen_for_shift([0.04 / 3840.0, 0.0], ext);
    assert!(tiny > 0.0 && tiny < 0.01, "tiny={tiny}");
    // Quarter-pixel shift is halfway up the smoothstep ramp.
    let quarter = input::sharpen_for_shift([0.25 / 3840.0, 0.0], ext);
    assert!((quarter - 0.5 * input::MAX_SHARPEN).abs() < 1e-5, "quarter={quarter}");
    // >= 0.5 px reaches full sharpen.
    let full = input::sharpen_for_shift([1.0 / 3840.0, 0.0], ext);
    assert!((full - input::MAX_SHARPEN).abs() < 1e-6);
}
