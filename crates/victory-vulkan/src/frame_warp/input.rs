//! Lock-free late look-delta input accumulation and pure coordinate math for
//! NVIDIA Reflex 2 Frame Warp (`frame_warp.comp`).

use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};

use ash::vk;

/// Fixed-point scale for atomic micro-unit accumulation (`1e6` per unit).
const MICRO: f64 = 1_000_000.0;
/// Maximum UV shift per axis (`6%` of viewport width/height) to keep edge
/// inpainting clean on extreme camera flicks.
pub(super) const MAX_UV_SHIFT: f32 = 0.06;
/// Per-event relative motion clamp in physical pixels. Set to `16_384` so
/// `push_stick_look` at native 4K (`3840x2160`) with minimum `mouse_gain`
/// (`0.05`) never clips prematurely before `MAX_UV_SHIFT` (`4608` px), while
/// staying >500M max events below `i64::MAX`.
pub(super) const MAX_EVENT_PX: f64 = 16_384.0;
/// Minimum UV shift magnitude considered non-zero for dispatching Frame Warp.
pub(super) const MIN_SHIFT_MAG: f32 = 1e-6;
/// Peak RCAS-style local-extrema-clamped sharpening strength during motion.
pub(super) const MAX_SHARPEN: f32 = 0.18;
/// Sub-pixel shift distance (in output pixels) over which sharpening ramps in.
const SHARPEN_RAMP_PX: f32 = 0.5;
/// Default UV-space feather width for disoccluded border inpainting.
pub(super) const DEFAULT_EDGE_FEATHER: f32 = 0.015;

static DELTA_X_MICRO: AtomicI64 = AtomicI64::new(0);
static DELTA_Y_MICRO: AtomicI64 = AtomicI64::new(0);
/// Pixels-to-UV gain (defaults to `0.35`, tuned for standard desktop mouse DPI).
static MOUSE_GAIN_BITS: AtomicU32 = AtomicU32::new(0.35_f32.to_bits());
/// Stick angular rate in UV-fraction per second at full deflection (`0.45`).
static STICK_GAIN_BITS: AtomicU32 = AtomicU32::new(0.45_f32.to_bits());
static INPUT_SAMPLES: AtomicU64 = AtomicU64::new(0);
pub(super) static PASS_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static BYPASS_COUNT: AtomicU64 = AtomicU64::new(0);

/// Records raw relative mouse motion (`dx`, `dy` in physical pixels) from the
/// window event loop for late pre-present Frame Warp reprojection.
///
/// Sign convention: `+dx` is right, `+dy` is down (Vulkan top-left screen coords).
#[inline]
pub fn push_mouse_motion(dx: f64, dy: f64) {
    if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
        return;
    }
    let mx = (dx.clamp(-MAX_EVENT_PX, MAX_EVENT_PX) * MICRO).round() as i64;
    let my = (dy.clamp(-MAX_EVENT_PX, MAX_EVENT_PX) * MICRO).round() as i64;
    DELTA_X_MICRO.fetch_add(mx, Relaxed);
    DELTA_Y_MICRO.fetch_add(my, Relaxed);
    INPUT_SAMPLES.fetch_add(1, Relaxed);
}

/// Records late right-stick look velocity (`rx`, `ry` in `-1.0..=1.0`, where
/// `+rx` is right and `+ry` is up per XInput/gilrs) over `dt_ms` milliseconds
/// so gamepad players get Reflex 2 Frame Warp too.
#[inline]
pub fn push_stick_look(rx: f32, ry: f32, dt_ms: f64, viewport: (u32, u32)) {
    const DEADZONE: f32 = 0.12;
    let mag = rx.hypot(ry);
    if !mag.is_finite() || mag <= DEADZONE || !dt_ms.is_finite() || dt_ms <= 0.0 {
        return;
    }
    let scale = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0) / mag;
    let gain = f64::from(f32::from_bits(STICK_GAIN_BITS.load(Relaxed)));
    let dt_s = (dt_ms * 0.001).clamp(0.0, 0.05);
    let px_x = f64::from(rx * scale) * gain * dt_s * f64::from(viewport.0.max(1));
    // Negate Y: stick +ry is UP, whereas screen/mouse +dy is DOWN.
    let px_y = -f64::from(ry * scale) * gain * dt_s * f64::from(viewport.1.max(1));
    // Invert mouse gain so `sample_and_consume_uv` recovers exact stick UV shift.
    let inv_mouse = 1.0 / f64::from(f32::from_bits(MOUSE_GAIN_BITS.load(Relaxed)).max(0.01));
    push_mouse_motion(px_x * inv_mouse, px_y * inv_mouse);
}

/// Adjusts Frame Warp mouse and stick reprojection sensitivity live.
pub fn set_gains(mouse_gain: f32, stick_gain: f32) {
    if mouse_gain.is_finite() && mouse_gain > 0.0 {
        MOUSE_GAIN_BITS.store(mouse_gain.clamp(0.05, 4.0).to_bits(), Relaxed);
    }
    if stick_gain.is_finite() && stick_gain > 0.0 {
        STICK_GAIN_BITS.store(stick_gain.clamp(0.05, 4.0).to_bits(), Relaxed);
    }
}

/// Sanitizes a late-sampled UV shift: rejects non-finite (`NaN`/`Inf`) pairs to
/// `[0.0, 0.0]`, flushes subnormal values and `-0.0` to `+0.0`, and clamps both
/// axes to `[-MAX_UV_SHIFT, MAX_UV_SHIFT]`.
#[inline]
pub fn sanitize_shift_uv(shift_uv: [f32; 2]) -> [f32; 2] {
    if !shift_uv[0].is_finite() || !shift_uv[1].is_finite() {
        return [0.0, 0.0];
    }
    let clean = |v: f32| {
        if v.abs() < f32::MIN_POSITIVE {
            0.0
        } else {
            v.clamp(-MAX_UV_SHIFT, MAX_UV_SHIFT)
        }
    };
    [clean(shift_uv[0]), clean(shift_uv[1])]
}

/// Atomically drains accumulated late look delta and converts it to a clamped
/// screen-space UV shift `[du, dv]` for the upcoming frame warp dispatch.
pub fn sample_and_consume_uv(extent: vk::Extent2D) -> [f32; 2] {
    let raw_x = DELTA_X_MICRO.swap(0, Relaxed);
    let raw_y = DELTA_Y_MICRO.swap(0, Relaxed);
    if raw_x == 0 && raw_y == 0 {
        return [0.0, 0.0];
    }
    let w = extent.width.max(1) as f64;
    let h = extent.height.max(1) as f64;
    let gain = f64::from(f32::from_bits(MOUSE_GAIN_BITS.load(Relaxed)));
    let du = ((raw_x as f64 / MICRO) * gain / w) as f32;
    let dv = ((raw_y as f64 / MICRO) * gain / h) as f32;
    sanitize_shift_uv([du, dv])
}

/// Clears any pending late look delta (e.g. when entering menus or losing focus).
pub fn clear_pending_delta() {
    DELTA_X_MICRO.store(0, Relaxed);
    DELTA_Y_MICRO.store(0, Relaxed);
}

/// Telemetry counters published alongside presenter/reflex stats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameWarpStats {
    pub input_samples: u64,
    pub passes_dispatched: u64,
    pub passes_bypassed: u64,
}

pub fn stats() -> FrameWarpStats {
    FrameWarpStats {
        input_samples: INPUT_SAMPLES.load(Relaxed),
        passes_dispatched: PASS_COUNT.load(Relaxed),
        passes_bypassed: BYPASS_COUNT.load(Relaxed),
    }
}

/// Diagnostic switch `VICTORY_FRAME_WARP_FORCE=1`: forces dispatch even when
/// look delta is zero so soak/CI runs can verify the compute pass end-to-end.
pub fn force_dispatch_on() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("VICTORY_FRAME_WARP_FORCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// Smoothly ramps sharpening strength from `0.0` (zero delta) to
/// [`MAX_SHARPEN`] over `0.0..=SHARPEN_RAMP_PX` pixels so slow mouse drift
/// never pops sharpening on or off discontinuously.
#[inline]
pub(super) fn sharpen_for_shift(shift_uv: [f32; 2], extent: [u32; 2]) -> f32 {
    if !shift_uv[0].is_finite() || !shift_uv[1].is_finite() {
        return 0.0;
    }
    let px = (shift_uv[0] * extent[0].max(1) as f32).hypot(shift_uv[1] * extent[1].max(1) as f32);
    let t = (px / SHARPEN_RAMP_PX).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    MAX_SHARPEN * smooth
}

/// Reference mirror-repeat UV helper matching `mirror_uv()` in `frame_warp.comp`.
#[cfg(test)]
pub(super) fn mirror_uv(uv: [f32; 2]) -> [f32; 2] {
    let m = |v: f32| {
        let f = v.abs().rem_euclid(2.0);
        if f > 1.0 { 2.0 - f } else { f }
    };
    [m(uv[0]), m(uv[1])]
}

/// Reference warp coordinate calculation matching `frame_warp.comp`.
///
/// Returns `(clamped_uv, out_dist)`, where `out_dist == 0.0` inside the
/// `[half_px, 1 - half_px]` texel-center domain.
#[cfg(test)]
pub(super) fn warp_sample_uv(pixel: [u32; 2], extent: [u32; 2], shift_uv: [f32; 2]) -> ([f32; 2], f32) {
    let inv_x = 1.0 / extent[0].max(1) as f32;
    let inv_y = 1.0 / extent[1].max(1) as f32;
    let u = (pixel[0] as f32 + 0.5) * inv_x;
    let v = (pixel[1] as f32 + 0.5) * inv_y;
    if shift_uv == [0.0, 0.0] {
        return ([u, v], 0.0);
    }
    let wx = u + shift_uv[0];
    let wy = v + shift_uv[1];
    let hx = 0.5 * inv_x;
    let hy = 0.5 * inv_y;
    let cx = wx.clamp(hx, 1.0 - hx);
    let cy = wy.clamp(hy, 1.0 - hy);
    ([cx, cy], (wx - cx).hypot(wy - cy))
}

/// Reference disocclusion blend factor matching `frame_warp.comp`.
#[cfg(test)]
pub(super) fn border_blend_t(out_dist: f32, edge_feather: f32) -> f32 {
    let feather = edge_feather.max(0.002);
    let x = (out_dist / feather).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}
