//! Configuration parsing and CPU reference math for `VICTORY_AMBIENT`.
//!
//! Pure, platform-independent, GPU-free so unit tests verify every bound and
//! switch edge case directly on the CPU.

/// Maximum allowed `VICTORY_AMBIENT` share or constant floor.
pub const MAX_LEVEL: f32 = 2.0;
/// Maximum allowed crease AO strength (`VICTORY_AMBIENT_SHADE`).
pub const MAX_SHADE_STRENGTH: f32 = 4.0;
/// Maximum allowed crease AO radius in metres (`VICTORY_AMBIENT_SHADE`).
pub const MAX_SHADE_RADIUS: f32 = 10.0;
/// Maximum allowed volumetric air cap multiple (`VICTORY_AMBIENT_AIR`).
pub const MAX_AIR_MULTIPLE: f32 = 64.0;
/// Default crease AO `(strength, radius_metres)`.
pub const DEFAULT_SHADE: [f32; 2] = [1.0, 0.6];
/// Default slow temporal mean blend factor per frame.
pub const DEFAULT_FOLLOW: f32 = 0.04;
/// Default upper bound multiplier on title probe radiance relative to estimate.
pub const DEFAULT_MOST: f32 = 4.0;
/// Default near plane (metres) and vertical half-FOV tangent for GTA VI.
pub const DEFAULT_NEAR: f32 = 0.1;
pub const DEFAULT_TAN_Y: f32 = 0.45;
/// Push-constant flag bit: preserve sky pixels (`d <= 1e-7`) untouched.
pub const FLAG_SKY_PRESERVE: u32 = 1;

/// Rec. 709 luminance weights.
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Parsed `VICTORY_AMBIENT` mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Off,
    /// Dynamic screen-space irradiance estimate scaled by `share` in `(0.0, 2.0]`.
    Estimate(f32),
    /// Uniform warm-neutral floor scaled by `level` in `(0.0, 2.0]`, shaded by creases.
    Constant(f32),
}

/// Complete resolved configuration for `VICTORY_AMBIENT*`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    /// Crease occlusion `(strength, radius_metres)`.
    pub shade: [f32; 2],
    /// Volumetric air scatter cap multiple (`0.0` = disabled).
    pub air: f32,
    /// Opt-in acid-green / electric-cyan stale-probe scrub.
    pub chroma_scrub: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::Off,
            shade: DEFAULT_SHADE,
            air: 0.0,
            chroma_scrub: false,
        }
    }
}

impl Config {
    /// Whether any ambient pass is active.
    pub fn is_enabled(self) -> bool {
        self.mode != Mode::Off
    }

    /// Build push-constant parameters for one dispatch.
    pub fn params(self, width: u32, height: u32) -> AmbientParams {
        let (level, constant_level) = match self.mode {
            Mode::Off => (0.0, 0.0),
            Mode::Estimate(v) => (v, 0.0),
            Mode::Constant(v) => (0.0, v),
        };
        AmbientParams {
            level,
            constant_level,
            strength: self.shade[0],
            radius: self.shade[1],
            near_plane: DEFAULT_NEAR,
            tan_y: DEFAULT_TAN_Y,
            width,
            height,
            follow: DEFAULT_FOLLOW,
            most: DEFAULT_MOST,
            air_multiple: self.air,
            chroma_scrub: u32::from(self.chroma_scrub),
            flags: FLAG_SKY_PRESERVE,
        }
    }
}

/// Push-constant layout matching all six GLSL shaders (`std430`, 52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AmbientParams {
    pub level: f32,
    pub constant_level: f32,
    pub strength: f32,
    pub radius: f32,
    pub near_plane: f32,
    pub tan_y: f32,
    pub width: u32,
    pub height: u32,
    pub follow: f32,
    pub most: f32,
    pub air_multiple: f32,
    pub chroma_scrub: u32,
    pub flags: u32,
}

impl AmbientParams {
    /// Push constant words (`13 * u32 = 52` bytes).
    pub fn as_words(&self) -> [u32; 13] {
        [
            self.level.to_bits(),
            self.constant_level.to_bits(),
            self.strength.to_bits(),
            self.radius.to_bits(),
            self.near_plane.to_bits(),
            self.tan_y.to_bits(),
            self.width,
            self.height,
            self.follow.to_bits(),
            self.most.to_bits(),
            self.air_multiple.to_bits(),
            self.chroma_scrub,
            self.flags,
        ]
    }

    /// Little-endian push constant bytes (52 bytes).
    pub fn as_bytes(&self) -> [u8; 52] {
        let mut out = [0u8; 52];
        for (i, w) in self.as_words().iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Parse `VICTORY_AMBIENT` value.
///
/// - unset / empty / `0` / `off` / `false` / non-positive / NaN / Inf => `Mode::Off`
/// - `1` / `on` / `true` => `Mode::Estimate(1.0)`
/// - `<float>` => `Mode::Estimate(v.min(2.0))`
/// - `constant:<level>` => `Mode::Constant(v.min(2.0))`
pub fn parse_mode(raw: &str) -> Mode {
    let s = raw.trim();
    if s.is_empty()
        || s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
    {
        return Mode::Off;
    }
    if s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") {
        return Mode::Estimate(1.0);
    }
    let pos = |t: &str| {
        t.trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.min(MAX_LEVEL))
    };
    if let Some(level) = s.strip_prefix("constant:").or_else(|| s.strip_prefix("CONSTANT:")) {
        return pos(level).map_or(Mode::Off, Mode::Constant);
    }
    pos(s).map_or(Mode::Off, Mode::Estimate)
}

/// Parse `VICTORY_AMBIENT_SHADE=<strength>,<metres>` (default `[1.0, 0.6]`).
pub fn parse_shade(raw: &str) -> [f32; 2] {
    let mut out = DEFAULT_SHADE;
    let s = raw.trim();
    if s.is_empty() {
        return out;
    }
    if s.eq_ignore_ascii_case("off") {
        return [0.0, DEFAULT_SHADE[1]];
    }
    let bounds = [MAX_SHADE_STRENGTH, MAX_SHADE_RADIUS];
    for (i, part) in s.split(',').take(2).enumerate() {
        if let Ok(v) = part.trim().parse::<f32>()
            && v.is_finite()
            && v >= 0.0
        {
            out[i] = v.min(bounds[i]);
        }
    }
    out
}

/// Parse `VICTORY_AMBIENT_AIR=<multiple>` (default `0.0` = disabled).
pub fn parse_air(raw: &str) -> f32 {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return 0.0;
    }
    s.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(MAX_AIR_MULTIPLE))
}

/// Parse all `VICTORY_AMBIENT*` variables from an env lookup closure.
pub fn parse_config(ambient: &str, shade: &str, air: &str, chroma_scrub: &str) -> Config {
    Config {
        mode: parse_mode(ambient),
        shade: parse_shade(shade),
        air: parse_air(air),
        chroma_scrub: matches!(chroma_scrub.trim(), "1" | "on" | "true" | "TRUE" | "ON"),
    }
}

/// Dot product with Rec. 709 luminance weights.
pub fn luma(rgb: [f32; 3]) -> f32 {
    rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2]
}

/// Replace NaN, Inf, and negative channels with `0.0`.
pub fn scrub_rgb(rgb: [f32; 3]) -> [f32; 3] {
    if rgb.iter().any(|c| !c.is_finite()) {
        [0.0; 3]
    } else {
        rgb.map(|c| c.max(0.0))
    }
}

/// Pack linear RGB into `R9G9B9E5_SHAREDEXP` (matching `raise.comp`).
pub fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    let c = scrub_rgb(rgb).map(|v| v.clamp(0.0, 65408.0));
    let top = c[0].max(c[1]).max(c[2]);
    let mut e = ((top.max(1e-9).log2().floor() as i32) + 16).clamp(0, 31);
    let mut scale = (24 - e) as f32;
    scale = scale.exp2();
    if top * scale >= 511.5 {
        e = (e + 1).min(31);
        scale = ((24 - e) as f32).exp2();
    }
    let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
    m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
}

/// Unpack `R9G9B9E5_SHAREDEXP` into linear RGB (matching `raise.comp`).
pub fn unpack_rgb9e5(v: u32) -> [f32; 3] {
    let scale = ((v >> 27) as f32 - 24.0).exp2();
    [
        (v & 511) as f32 * scale,
        ((v >> 9) & 511) as f32 * scale,
        ((v >> 18) & 511) as f32 * scale,
    ]
}

/// Drop stale-probe garbage hues (matching `raise.comp`).
pub fn scrub_probe_color(mut was: [f32; 3], chroma_scrub: bool) -> [f32; 3] {
    was = scrub_rgb(was);
    if was[1] < 0.5 * was[0].min(was[2]) && was[0].max(was[2]) > 0.02 {
        return [0.0; 3];
    }
    if was[2] > 2.5 * was[1] && was[2] > was[0] && was[2] > 0.02 {
        return [0.0; 3];
    }
    if chroma_scrub {
        if was[1] > 2.5 * was[0].max(was[2]) && was[1] > 0.02 {
            return [0.0; 3];
        }
        if was[0] < 0.35 * was[1].min(was[2]) && was[1].max(was[2]) > 0.02 {
            return [0.0; 3];
        }
    }
    was
}

/// CPU reference for the final `raise` blend step (matching `raise.comp`).
///
/// Returns `None` when a sky pixel is preserved unchanged (`d_center <= 1e-7`).
pub fn eval_raise_pixel(
    was_raw: [f32; 3],
    estimate: [f32; 3],
    mean_rgb: [f32; 3],
    depth_ndc: f32,
    open_factor: f32,
    cfg: Config,
) -> Option<[f32; 3]> {
    if !depth_ndc.is_finite() || depth_ndc <= 1e-7 {
        return None;
    }
    let open = open_factor.clamp(0.0, 1.0);
    match cfg.mode {
        Mode::Off => Some(scrub_rgb(was_raw)),
        Mode::Constant(level) => {
            Some(scrub_rgb([1.0 * level * open, 0.98 * level * open, 0.94 * level * open]))
        }
        Mode::Estimate(level) => {
            let est = scrub_rgb(estimate);
            let mean = scrub_rgb(mean_rgb);
            let found = scrub_rgb([
                (est[0] * 0.8 + mean[0] * 0.2) * level * open,
                (est[1] * 0.8 + mean[1] * 0.2) * level * open,
                (est[2] * 0.8 + mean[2] * 0.2) * level * open,
            ]);
            let mut was = scrub_probe_color(was_raw, cfg.chroma_scrub);
            let top = (luma(found) * DEFAULT_MOST).max(1e-6);
            let has = luma(was);
            let scale = (top / has.max(1e-6)).min(1.0);
            was = was.map(|c| c * scale);
            Some([was[0].max(found[0]), was[1].max(found[1]), was[2].max(found[2])])
        }
    }
}

/// CPU reference for the `air` scatter cap step (matching `air.comp`).
pub fn eval_air_cap(
    scattered: [f32; 3],
    mean_rgb: [f32; 3],
    seen_rgb: [f32; 3],
    far: f32,
    air_multiple: f32,
) -> [f32; 3] {
    let mut c = scrub_rgb(scattered);
    if !air_multiple.is_finite() || air_multiple <= 0.0 {
        return c;
    }
    let t = far.clamp(0.0, 1.0);
    let mean_l = luma(scrub_rgb(mean_rgb)).max(0.0);
    let seen_l = luma(scrub_rgb(seen_rgb)).max(0.0);
    let cap = air_multiple * (mean_l * (1.0 - t) + seen_l * t);
    let has = luma(c);
    if has > cap && has > 1e-6 {
        let s = cap / has;
        c = c.map(|v| v * s);
    }
    c
}
