//! Channel balance of a pass target: alpha-blind coverage, per-channel max and
//! mean, and the degenerate shapes a picture check flags (`RED-ONLY`,
//! `ALPHA-ONLY`, `CONSTANT`, `NAN`, `INF`).
//!
//! A `passes.md` written since the channel columns (`RGB % / A % | max R/G/B/A |
//! mean R/G/B/A | flags`, after `PNG`) carries them; an older one is filled from
//! its pass PNGs (8-bit RGBA, sRGB-encoded for float targets, alpha kept), so a
//! re-report of an old run gives the same numbers. The rules here are the twins
//! of `victory_gpu::screenshot::pass_flags`.

use std::path::Path;

use crate::blocker_parse::Row;

/// A single colour counts as `CONSTANT` only on a frame-sized target (1280x720 and up): small
/// maps (a 512x512 neutral wind-ripple map at 0.498) are flat by design.
fn frame_sized(w: u64, h: u64) -> bool {
    w >= 1280 && h >= 720
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Channels {
    /// Pixels with any of R, G, B non-zero (alpha ignored), in percent.
    pub rgb_pct: f64,
    /// Pixels with a non-zero alpha, in percent.
    pub alpha_pct: f64,
    /// 8-bit maxima, R G B A.
    pub max: [u8; 4],
    /// 8-bit means, R G B A.
    pub mean: [f64; 4],
    /// Every pixel holds the same RGBA.
    pub constant: bool,
    /// Alpha takes more than one value.
    pub alpha_varies: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    RedOnly,
    AlphaOnly,
    Constant,
    Nan,
    Inf,
}

impl Defect {
    pub fn name(self) -> &'static str {
        match self {
            Defect::RedOnly => "RED-ONLY",
            Defect::AlphaOnly => "ALPHA-ONLY",
            Defect::Constant => "CONSTANT",
            Defect::Nan => "NAN",
            Defect::Inf => "INF",
        }
    }

    fn of_name(s: &str) -> Option<Defect> {
        [Defect::RedOnly, Defect::AlphaOnly, Defect::Constant, Defect::Nan, Defect::Inf].into_iter().find(|d| d.name() == s)
    }
}

impl Channels {
    /// Statistics of decoded 8-bit RGBA pixels.
    pub fn of_rgba(rgba: &[u8]) -> Channels {
        let mut px = rgba.as_chunks::<4>().0.iter();
        let Some(first) = px.next() else { return Channels::default() };
        let (mut min, mut max) = ([first[0], first[1], first[2], first[3]], [first[0], first[1], first[2], first[3]]);
        let mut sum = min.map(u64::from);
        let (mut rgb, mut alpha) = (u64::from((first[0] | first[1] | first[2]) != 0), u64::from(first[3] != 0));
        let mut n = 1u64;
        for p in px {
            for c in 0..4 {
                min[c] = min[c].min(p[c]);
                max[c] = max[c].max(p[c]);
                sum[c] += u64::from(p[c]);
            }
            rgb += u64::from((p[0] | p[1] | p[2]) != 0);
            alpha += u64::from(p[3] != 0);
            n += 1;
        }
        let pct = |v: u64| v as f64 * 100.0 / n as f64;
        Channels {
            rgb_pct: pct(rgb),
            alpha_pct: pct(alpha),
            max,
            mean: sum.map(|s| s as f64 / n as f64),
            constant: min == max,
            alpha_varies: min[3] != max[3],
        }
    }

    /// The channel cells of a new `passes.md` row (`c` = the row split on `|`, `c[10..=13]`),
    /// with the flags the writer chose.
    pub fn parse_cells(c: &[&str]) -> Option<(Channels, Vec<Defect>)> {
        let (rgb, alpha) = c.get(10)?.split_once('/')?;
        let pct = |s: &str| s.trim().trim_end_matches('%').parse::<f64>().ok();
        let nums = |s: &str| -> Option<Vec<f64>> { s.split('/').map(|v| v.trim().parse::<f64>().ok()).collect() };
        let max = nums(c.get(11)?)?;
        let mean = nums(c.get(12)?)?;
        if max.len() != 4 || mean.len() != 4 {
            return None;
        }
        let flags: Vec<Defect> = c.get(13)?.split_whitespace().filter_map(Defect::of_name).collect();
        let max = [0, 1, 2, 3].map(|i| max[i].clamp(0.0, 255.0) as u8);
        let constant = flags.contains(&Defect::Constant);
        let ch = Channels {
            rgb_pct: pct(rgb)?,
            alpha_pct: pct(alpha)?,
            max,
            mean: [mean[0], mean[1], mean[2], mean[3]],
            constant,
            // A mean strictly between 0 and the max means more than one value.
            alpha_varies: mean[3] > 0.0 && mean[3] < f64::from(max[3]) - 0.05,
        };
        Some((ch, flags))
    }

    /// `RGB max 1/0/0` (8-bit maxima as fractions of 255), or `RGB max 0/0/0 A 1` when
    /// only alpha holds data.
    pub fn balance(&self) -> String {
        let f = |v: u8| frac(f64::from(v) / 255.0);
        let rgb = format!("RGB max {}/{}/{}", f(self.max[0]), f(self.max[1]), f(self.max[2]));
        if self.max[..3].iter().all(|&v| v == 0) && self.max[3] > 0 { format!("{rgb} A {}", f(self.max[3])) } else { rgb }
    }
}

/// `1`, `0`, `0.21`: two decimals, trailing zeros dropped; a value under 0.01 keeps three
/// (`0.004` = 1/255), so a written channel never reads as `0`.
fn frac(v: f64) -> String {
    let s = if v > 0.0 && v < 0.01 { format!("{v:.3}") } else { format!("{v:.2}") };
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() { "0".to_owned() } else { s.to_owned() }
}

/// Whether a format names a blue and an alpha channel.
fn names_blue_alpha(format: &str) -> (bool, bool) {
    let b = format.as_bytes();
    let has = |c: u8| b.windows(2).any(|w| w[0] == c && w[1].is_ascii_digit());
    (has(b'B'), has(b'A'))
}

/// Alpha coverage below which an RGB-black target is bars or a mask, not a lost colour.
const ALPHA_ONLY_MIN_PCT: f64 = 25.0;
/// Mean alpha above this fraction of the peak means a mostly opaque black target (b14 #108/#109,
/// `PS_GaussianPyramidAnalysis` of a black input: mean alpha 245 of 255): empty, not alpha-only.
const ALPHA_ONLY_MAX_MEAN: f64 = 0.9;

/// The defects of one row from its channels and its NaN/Inf counts.
pub fn defects(row: &Row) -> Vec<Defect> {
    let mut out = Vec::new();
    if let Some(ch) = &row.channels {
        let (blue, alpha) = names_blue_alpha(&row.format);
        let [r, g, b, a] = ch.max;
        if blue && r > 0 && g == 0 && b == 0 {
            out.push(Defect::RedOnly);
        }
        // A pass that only draws opaque black bars (b13 #108 `PS_BlitDiffuse`: letterbox quads,
        // vertex colour 0/0/0/1, alpha on 11 % of the frame) is right, not alpha-only.
        if alpha && (r | g | b) == 0 && a > 0 && ch.alpha_varies
            && ch.alpha_pct >= ALPHA_ONLY_MIN_PCT
            && ch.mean[3] <= ALPHA_ONLY_MAX_MEAN * f64::from(a)
        {
            out.push(Defect::AlphaOnly);
        }
        if frame_sized(row.w, row.h) && ch.constant && (r | g | b) != 0 {
            out.push(Defect::Constant);
        }
    }
    if row.nan > 0 {
        out.push(Defect::Nan);
    }
    if row.inf > 0 {
        out.push(Defect::Inf);
    }
    out
}

/// `RED-ONLY` / `RED-ONLY NAN` / empty.
pub fn names(d: &[Defect]) -> String {
    d.iter().map(|d| d.name()).collect::<Vec<_>>().join(" ")
}

/// Fills `channels` of the rows that have none from their PNGs in `dir` (`pass-N-ADDR.png`),
/// for the rows `want` picks. A PNG that is missing or does not decode leaves the row as it was.
pub fn fill_from_pngs(dir: &Path, rows: &mut [Row], want: impl Fn(&Row) -> bool) {
    for r in rows.iter_mut().filter(|r| r.channels.is_none() && !r.png.is_empty()) {
        if !want(r) {
            continue;
        }
        let Ok(bytes) = std::fs::read(dir.join(&r.png)) else { continue };
        if let Ok((_, _, rgba)) = crate::picture::decode_rgba(&bytes) {
            r.channels = Some(Channels::of_rgba(&rgba));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(format: &str, ch: Option<Channels>) -> Row {
        Row { idx: 72, addr: String::new(), w: 2560, h: 1440, format: format.into(), shaders: "-".into(), nonzero: 7.0, nan: 0, inf: 0, png: String::new(), channels: ch }
    }

    #[test]
    fn red_only_alpha_only_and_constant_are_found() {
        // Lit HDR of `dl1` at-105: red in some pixels, G and B zero everywhere.
        let red = Channels::of_rgba(&[0, 0, 0, 255, 255, 0, 0, 255, 54, 0, 0, 255, 0, 0, 0, 255]);
        assert_eq!(red.max, [255, 0, 0, 255]);
        assert!((red.rgb_pct - 50.0).abs() < 1e-9 && (red.alpha_pct - 100.0).abs() < 1e-9);
        assert!((red.mean[0] - 77.25).abs() < 1e-9);
        assert_eq!(red.balance(), "RGB max 1/0/0");
        assert_eq!(defects(&row("R16G16B16A16_SFLOAT", Some(red))), vec![Defect::RedOnly]);
        // A single-channel target has no G/B to lose.
        assert!(defects(&row("R16_SFLOAT", Some(red))).is_empty());
        // Data only in alpha (a transparent target that looks white in a viewer).
        let alpha = Channels::of_rgba(&[0, 0, 0, 0, 0, 0, 0, 200]);
        assert_eq!(defects(&row("R8G8B8A8_UNORM", Some(alpha))), vec![Defect::AlphaOnly]);
        assert_eq!(alpha.balance(), "RGB max 0/0/0 A 0.78");
        // Letterbox bars: black quads on 1 pixel of 8 (12.5 %) are not alpha-only.
        let mut bars = vec![0u8; 8 * 4];
        bars[3] = 255;
        assert!(defects(&row("R8G8B8A8_UNORM", Some(Channels::of_rgba(&bars)))).is_empty());
        // Black with alpha 255 on 96 % of pixels (2-bit alpha steps) is opaque black.
        let mut mostly = vec![0u8; 100 * 4];
        for i in 0..100 {
            mostly[i * 4 + 3] = if i < 4 { 170 } else { 255 };
        }
        assert!(defects(&row("A2B10G10R10_UNORM", Some(Channels::of_rgba(&mostly)))).is_empty());
        // Opaque black is empty, not alpha-only.
        let black = Channels::of_rgba(&[0, 0, 0, 255, 0, 0, 0, 255]);
        assert!(defects(&row("R8G8B8A8_UNORM", Some(black))).is_empty());
        let flat = Channels::of_rgba(&[127, 127, 127, 255, 127, 127, 127, 255]);
        assert_eq!(defects(&row("R8G8B8A8_UNORM", Some(flat))), vec![Defect::Constant]);
        let mut small = row("R8G8B8A8_UNORM", Some(flat));
        (small.w, small.h) = (1, 1);
        assert!(defects(&small).is_empty());
        let mut nan = row("R16G16B16A16_SFLOAT", None);
        nan.nan = 4;
        assert_eq!(names(&defects(&nan)), "NAN");
    }

    #[test]
    fn new_passes_md_cells_parse_back() {
        let line = "| #72 | `0x1` | 2560x1440 | `R16G16B16A16_SFLOAT` | - | 7.04% | 0.000..0.213 | 0 / 0 / 0 | `p.png` | 7.04% / 100.00% | 255/0/0/255 | 3.1/0.0/0.0/255.0 | RED-ONLY |";
        let c: Vec<&str> = line.split('|').map(str::trim).collect();
        let (ch, flags) = Channels::parse_cells(&c).unwrap();
        assert_eq!(ch.max, [255, 0, 0, 255]);
        assert!((ch.alpha_pct - 100.0).abs() < 1e-9 && !ch.alpha_varies && !ch.constant);
        assert_eq!(flags, vec![Defect::RedOnly]);
        let old = "| #72 | `0x1` | 2560x1440 | `F` | - | 7.04% | 0.000..0.213 | 0 / 0 / 0 | `p.png` |";
        assert!(Channels::parse_cells(&old.split('|').map(str::trim).collect::<Vec<_>>()).is_none());
        assert_eq!(frac(0.2118), "0.21");
        assert_eq!(frac(1.0), "1");
        assert_eq!(frac(0.0), "0");
        assert_eq!(frac(1.0 / 255.0), "0.004");
    }
}
