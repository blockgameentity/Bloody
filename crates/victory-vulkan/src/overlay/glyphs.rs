//! Crisp vector-stroke & quadratic-curve glyph rasterizer for the overlay atlas.
//!
//! Covers all 95 printable ASCII characters (`0x20..=0x7E`) using a compact
//! proportional geometric sans-serif stroke table rasterized with 2x2
//! supersampled capsule coverage, plus a self-contained TrueType (`glyf`
//! quadratic Bézier) outline loader when a `.ttf` font file is provided via
//! `VICTORY_OVERLAY_FONT`.

/// One rendered glyph bitmap (8-bit alpha coverage) and its metrics in pixels.
#[derive(Clone, Debug)]
pub struct RasterizedGlyph {
    pub width: u32,
    pub height: u32,
    pub bearing_x: f32,
    pub bearing_y: f32,
    pub advance: f32,
    pub pixels: Vec<u8>,
}

/// Segment in normalized glyph space (`x` in `0..advance`, `y` in `0..10` top-down,
/// cap-height `1..9`, baseline `9`).
#[derive(Clone, Copy)]
struct Seg(f32, f32, f32, f32);

/// Evaluates squared distance from point `(px, py)` to segment `(x0, y0)-(x1, y1)`.
fn dist_sq_seg(px: f32, py: f32, s: Seg) -> f32 {
    let dx = s.2 - s.0;
    let dy = s.3 - s.1;
    let len_sq = dx * dx + dy * dy;
    let t = if len_sq <= 1e-6 {
        0.0
    } else {
        (((px - s.0) * dx + (py - s.1) * dy) / len_sq).clamp(0.0, 1.0)
    };
    let cx = s.0 + t * dx;
    let cy = s.1 + t * dy;
    (px - cx) * (px - cx) + (py - cy) * (py - cy)
}

/// Evaluates a quadratic Bézier curve `B(t)` for `t in [0, 1]`.
pub(crate) fn quad_bezier(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), t: f32) -> (f32, f32) {
    let u = 1.0 - t;
    (
        u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0,
        u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1,
    )
}

/// Rasterizes a closed polygon / quadratic-Bézier contour list with 4x supersampled
/// non-zero winding rule into an 8-bit coverage bitmap (used for TTF `glyf` outlines).
pub(crate) fn rasterize_contours(
    contours: &[Vec<(f32, f32)>],
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (width * height) as usize];
    if width == 0 || height == 0 || contours.is_empty() {
        return out;
    }
    const OFF: [f32; 4] = [0.125, 0.375, 0.625, 0.875];
    for py in 0..height {
        for px in 0..width {
            let mut hits = 0u32;
            for &oy in &OFF {
                let sy = py as f32 + oy;
                for &ox in &OFF {
                    let sx = px as f32 + ox;
                    let mut winding = 0i32;
                    for c in contours {
                        if c.len() < 2 {
                            continue;
                        }
                        for i in 0..c.len() {
                            let (x0, y0) = c[i];
                            let (x1, y1) = c[(i + 1) % c.len()];
                            if y0 <= sy {
                                if y1 > sy && (x1 - x0) * (sy - y0) - (sx - x0) * (y1 - y0) > 0.0 {
                                    winding += 1;
                                }
                            } else if y1 <= sy
                                && (x1 - x0) * (sy - y0) - (sx - x0) * (y1 - y0) < 0.0
                            {
                                winding -= 1;
                            }
                        }
                    }
                    if winding != 0 {
                        hits += 1;
                    }
                }
            }
            out[(py * width + px) as usize] = ((hits * 255 + 8) / 16) as u8;
        }
    }
    out
}

/// Rasterizes one built-in geometric sans-serif ASCII character at `pixel_height`.
pub fn rasterize_builtin(ch: char, pixel_height: u32) -> RasterizedGlyph {
    let scale = pixel_height as f32 / 12.0;
    if ch == ' ' {
        return RasterizedGlyph {
            width: 0,
            height: 0,
            bearing_x: 0.0,
            bearing_y: 0.0,
            advance: (4.4 * scale).round(),
            pixels: Vec::new(),
        };
    }
    let (adv_u, segs) = glyph_strokes(ch);
    let pad = 1.2 * scale;
    let w = (adv_u * scale + pad * 2.0).ceil().max(1.0) as u32;
    let h = (12.0 * scale + pad).ceil().max(1.0) as u32;
    let radius = (0.58 * scale).max(0.75);
    let mut pixels = vec![0u8; (w * h) as usize];
    const SUB: [f32; 2] = [0.25, 0.75];
    for py in 0..h {
        for px in 0..w {
            let mut acc = 0.0f32;
            for &sy in &SUB {
                for &sx in &SUB {
                    let gx = (px as f32 + sx - pad) / scale;
                    let gy = (py as f32 + sy - pad * 0.5) / scale;
                    let mut min_d2 = f32::MAX;
                    for &seg in &segs {
                        let d2 = dist_sq_seg(gx, gy, seg);
                        if d2 < min_d2 {
                            min_d2 = d2;
                        }
                    }
                    let d = min_d2.sqrt() * scale;
                    let cov = (radius + 0.55 - d).clamp(0.0, 1.0);
                    acc += cov;
                }
            }
            pixels[(py * w + px) as usize] = ((acc * 0.25 * 255.0).round() as u32).min(255) as u8;
        }
    }
    RasterizedGlyph {
        width: w,
        height: h,
        bearing_x: -pad * 0.5,
        bearing_y: 9.0 * scale + pad * 0.5,
        advance: ((adv_u + 1.4) * scale).round(),
        pixels,
    }
}

/// Compact polyline helper: appends segments connecting consecutive points.
fn poly(out: &mut Vec<Seg>, pts: &[(f32, f32)]) {
    for w in pts.windows(2) {
        out.push(Seg(w[0].0, w[0].1, w[1].0, w[1].1));
    }
}

/// Appends a quadratic Bézier curve flattened into 6 line segments.
fn curve(out: &mut Vec<Seg>, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) {
    let mut prev = p0;
    for i in 1..=6 {
        let cur = quad_bezier(p0, p1, p2, i as f32 / 6.0);
        out.push(Seg(prev.0, prev.1, cur.0, cur.1));
        prev = cur;
    }
}

/// Appends an ellipse centered at `(cx, cy)` with radii `(rx, ry)`.
fn oval(out: &mut Vec<Seg>, cx: f32, cy: f32, rx: f32, ry: f32) {
    curve(out, (cx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy));
    curve(out, (cx + rx, cy), (cx + rx, cy + ry), (cx, cy + ry));
    curve(out, (cx, cy + ry), (cx - rx, cy + ry), (cx - rx, cy));
    curve(out, (cx - rx, cy), (cx - rx, cy - ry), (cx, cy - ry));
}

/// Proportional vector strokes for printable ASCII (`0x21..=0x7E`).
/// Coordinates: `x` in `[0, adv]`, `y=1` cap top, `y=3.8` x-height, `y=9` baseline, `y=11` descender.
fn glyph_strokes(ch: char) -> (f32, Vec<Seg>) {
    let mut s = Vec::new();
    let adv = match ch {
        '!' => { poly(&mut s, &[(1.2, 1.0), (1.2, 6.6)]); poly(&mut s, &[(1.2, 8.6), (1.2, 9.0)]); 2.4 }
        '"' => { poly(&mut s, &[(1.0, 1.0), (1.0, 3.2)]); poly(&mut s, &[(3.0, 1.0), (3.0, 3.2)]); 4.0 }
        '#' => { poly(&mut s, &[(2.0, 1.2), (1.2, 8.8)]); poly(&mut s, &[(4.8, 1.2), (4.0, 8.8)]); poly(&mut s, &[(0.4, 3.6), (5.6, 3.6)]); poly(&mut s, &[(0.2, 6.4), (5.4, 6.4)]); 6.0 }
        '$' => { curve(&mut s, (4.8, 2.2), (2.6, 0.8), (1.0, 2.8)); curve(&mut s, (1.0, 2.8), (0.8, 4.8), (3.0, 5.2)); curve(&mut s, (3.0, 5.2), (5.2, 5.8), (4.8, 7.6)); curve(&mut s, (4.8, 7.6), (2.8, 9.4), (0.8, 7.8)); poly(&mut s, &[(2.9, 0.4), (2.9, 9.6)]); 5.8 }
        '%' => { oval(&mut s, 1.4, 2.4, 1.1, 1.2); oval(&mut s, 5.0, 7.6, 1.1, 1.2); poly(&mut s, &[(5.4, 1.2), (1.0, 8.8)]); 6.4 }
        '&' => { poly(&mut s, &[(5.6, 8.8), (1.4, 3.8)]); curve(&mut s, (1.4, 3.8), (1.0, 1.0), (3.0, 1.0)); curve(&mut s, (3.0, 1.0), (4.8, 1.0), (3.4, 3.8)); curve(&mut s, (3.4, 3.8), (0.2, 6.0), (1.0, 8.0)); curve(&mut s, (1.0, 8.0), (3.0, 9.6), (5.4, 5.6)); 6.0 }
        '\'' => { poly(&mut s, &[(1.0, 1.0), (1.0, 3.2)]); 2.0 }
        '(' => { curve(&mut s, (3.0, 0.8), (0.6, 5.0), (3.0, 9.6)); 3.4 }
        ')' => { curve(&mut s, (0.6, 0.8), (3.0, 5.0), (0.6, 9.6)); 3.4 }
        '*' => { poly(&mut s, &[(2.5, 1.4), (2.5, 5.4)]); poly(&mut s, &[(0.8, 2.4), (4.2, 4.4)]); poly(&mut s, &[(4.2, 2.4), (0.8, 4.4)]); 5.0 }
        '+' => { poly(&mut s, &[(2.8, 2.6), (2.8, 7.6)]); poly(&mut s, &[(0.4, 5.1), (5.2, 5.1)]); 5.6 }
        ',' => { poly(&mut s, &[(1.4, 8.4), (0.8, 10.2)]); 2.4 }
        '-' => { poly(&mut s, &[(0.6, 5.2), (4.2, 5.2)]); 4.8 }
        '.' => { poly(&mut s, &[(1.2, 8.6), (1.2, 9.0)]); 2.4 }
        '/' => { poly(&mut s, &[(4.4, 1.0), (0.6, 9.2)]); 5.0 }
        '0' => { oval(&mut s, 2.9, 5.0, 2.3, 4.0); poly(&mut s, &[(1.4, 7.6), (4.4, 2.4)]); 5.8 }
        '1' => { poly(&mut s, &[(1.0, 2.4), (2.8, 1.0), (2.8, 9.0)]); poly(&mut s, &[(1.0, 9.0), (4.6, 9.0)]); 5.6 }
        '2' => { curve(&mut s, (0.8, 2.8), (2.8, 0.2), (4.8, 2.6)); curve(&mut s, (4.8, 2.6), (5.0, 4.8), (0.6, 9.0)); poly(&mut s, &[(0.6, 9.0), (5.2, 9.0)]); 5.8 }
        '3' => { curve(&mut s, (0.8, 2.2), (3.0, 0.2), (4.8, 2.4)); curve(&mut s, (4.8, 2.4), (4.8, 4.6), (2.2, 4.9)); curve(&mut s, (2.2, 4.9), (5.2, 5.2), (5.0, 7.4)); curve(&mut s, (5.0, 7.4), (3.0, 9.6), (0.6, 7.8)); 5.8 }
        '4' => { poly(&mut s, &[(4.2, 9.0), (4.2, 1.0), (0.4, 6.4), (5.4, 6.4)]); 5.8 }
        '5' => { poly(&mut s, &[(4.8, 1.0), (1.0, 1.0), (0.8, 4.6)]); curve(&mut s, (0.8, 4.6), (4.8, 3.6), (5.0, 6.6)); curve(&mut s, (5.0, 6.6), (4.4, 9.4), (0.6, 8.2)); 5.8 }
        '6' => { curve(&mut s, (4.8, 1.8), (2.0, 0.4), (0.8, 4.8)); oval(&mut s, 2.9, 6.8, 2.1, 2.2); 5.8 }
        '7' => { poly(&mut s, &[(0.6, 1.0), (5.2, 1.0), (2.0, 9.0)]); 5.8 }
        '8' => { oval(&mut s, 2.9, 2.9, 1.9, 1.9); oval(&mut s, 2.9, 6.9, 2.2, 2.1); 5.8 }
        '9' => { oval(&mut s, 2.9, 3.2, 2.1, 2.2); curve(&mut s, (5.0, 3.6), (4.8, 9.0), (1.0, 8.6)); 5.8 }
        ':' => { poly(&mut s, &[(1.2, 4.0), (1.2, 4.4)]); poly(&mut s, &[(1.2, 8.6), (1.2, 9.0)]); 2.4 }
        ';' => { poly(&mut s, &[(1.2, 4.0), (1.2, 4.4)]); poly(&mut s, &[(1.2, 8.4), (0.6, 10.2)]); 2.4 }
        '<' => { poly(&mut s, &[(4.8, 2.4), (0.6, 5.2), (4.8, 8.0)]); 5.4 }
        '=' => { poly(&mut s, &[(0.6, 3.8), (5.0, 3.8)]); poly(&mut s, &[(0.6, 6.4), (5.0, 6.4)]); 5.6 }
        '>' => { poly(&mut s, &[(0.6, 2.4), (4.8, 5.2), (0.6, 8.0)]); 5.4 }
        '?' => { curve(&mut s, (0.8, 2.6), (2.8, 0.2), (4.8, 2.4)); curve(&mut s, (4.8, 2.4), (4.8, 4.6), (2.8, 5.4)); poly(&mut s, &[(2.8, 5.4), (2.8, 6.6)]); poly(&mut s, &[(2.8, 8.6), (2.8, 9.0)]); 5.6 }
        '@' => { oval(&mut s, 3.6, 5.4, 1.4, 1.6); curve(&mut s, (5.0, 3.8), (5.2, 7.6), (6.2, 6.8)); curve(&mut s, (6.2, 6.8), (6.8, 1.0), (3.4, 1.0)); curve(&mut s, (3.4, 1.0), (0.2, 1.2), (0.4, 5.4)); curve(&mut s, (0.4, 5.4), (0.6, 9.4), (5.2, 9.0)); 6.8 }
        'A' => { poly(&mut s, &[(0.4, 9.0), (3.2, 1.0), (6.0, 9.0)]); poly(&mut s, &[(1.5, 6.2), (4.9, 6.2)]); 6.4 }
        'B' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(0.8, 1.0), (3.6, 1.0)]); curve(&mut s, (3.6, 1.0), (5.4, 2.8), (3.6, 4.8)); poly(&mut s, &[(0.8, 4.8), (3.8, 4.8)]); curve(&mut s, (3.8, 4.8), (5.8, 6.9), (3.8, 9.0)); poly(&mut s, &[(0.8, 9.0), (3.8, 9.0)]); 6.0 }
        'C' => { curve(&mut s, (5.4, 2.4), (3.2, 0.4), (1.0, 2.4)); curve(&mut s, (1.0, 2.4), (0.2, 5.0), (1.0, 7.6)); curve(&mut s, (1.0, 7.6), (3.2, 9.6), (5.4, 7.6)); 6.0 }
        'D' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(0.8, 1.0), (3.2, 1.0)]); curve(&mut s, (3.2, 1.0), (5.8, 2.6), (5.6, 5.0)); curve(&mut s, (5.6, 5.0), (5.8, 7.4), (3.2, 9.0)); poly(&mut s, &[(0.8, 9.0), (3.2, 9.0)]); 6.2 }
        'E' => { poly(&mut s, &[(5.0, 1.0), (0.8, 1.0), (0.8, 9.0), (5.2, 9.0)]); poly(&mut s, &[(0.8, 4.9), (4.4, 4.9)]); 5.6 }
        'F' => { poly(&mut s, &[(5.0, 1.0), (0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(0.8, 4.9), (4.4, 4.9)]); 5.4 }
        'G' => { curve(&mut s, (5.4, 2.4), (3.2, 0.4), (1.0, 2.4)); curve(&mut s, (1.0, 2.4), (0.2, 5.0), (1.0, 7.6)); curve(&mut s, (1.0, 7.6), (3.2, 9.6), (5.4, 7.8)); poly(&mut s, &[(5.4, 7.8), (5.4, 5.2), (3.2, 5.2)]); 6.2 }
        'H' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(5.2, 1.0), (5.2, 9.0)]); poly(&mut s, &[(0.8, 4.9), (5.2, 4.9)]); 6.0 }
        'I' => { poly(&mut s, &[(1.4, 1.0), (1.4, 9.0)]); 2.8 }
        'J' => { poly(&mut s, &[(4.2, 1.0), (4.2, 7.0)]); curve(&mut s, (4.2, 7.0), (3.8, 9.4), (0.8, 8.2)); 5.2 }
        'K' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(5.4, 1.0), (1.0, 5.2), (5.6, 9.0)]); 6.0 }
        'L' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0), (5.0, 9.0)]); 5.4 }
        'M' => { poly(&mut s, &[(0.8, 9.0), (0.8, 1.0), (3.8, 6.2), (6.8, 1.0), (6.8, 9.0)]); 7.6 }
        'N' => { poly(&mut s, &[(0.8, 9.0), (0.8, 1.0), (5.4, 9.0), (5.4, 1.0)]); 6.2 }
        'O' => { oval(&mut s, 3.2, 5.0, 2.6, 4.0); 6.4 }
        'P' => { poly(&mut s, &[(0.8, 9.0), (0.8, 1.0), (3.6, 1.0)]); curve(&mut s, (3.6, 1.0), (5.6, 3.0), (3.6, 5.2)); poly(&mut s, &[(0.8, 5.2), (3.6, 5.2)]); 5.8 }
        'Q' => { oval(&mut s, 3.2, 5.0, 2.6, 4.0); poly(&mut s, &[(3.8, 6.8), (6.0, 9.4)]); 6.4 }
        'R' => { poly(&mut s, &[(0.8, 9.0), (0.8, 1.0), (3.6, 1.0)]); curve(&mut s, (3.6, 1.0), (5.6, 3.0), (3.6, 5.2)); poly(&mut s, &[(0.8, 5.2), (3.6, 5.2)]); poly(&mut s, &[(3.2, 5.2), (5.6, 9.0)]); 6.0 }
        'S' => { curve(&mut s, (5.0, 2.2), (2.8, 0.4), (0.8, 2.4)); curve(&mut s, (0.8, 2.4), (0.6, 4.6), (3.0, 5.0)); curve(&mut s, (3.0, 5.0), (5.4, 5.4), (5.2, 7.6)); curve(&mut s, (5.2, 7.6), (3.0, 9.6), (0.6, 7.8)); 5.8 }
        'T' => { poly(&mut s, &[(0.4, 1.0), (5.6, 1.0)]); poly(&mut s, &[(3.0, 1.0), (3.0, 9.0)]); 6.0 }
        'U' => { poly(&mut s, &[(0.8, 1.0), (0.8, 6.6)]); curve(&mut s, (0.8, 6.6), (3.0, 9.8), (5.2, 6.6)); poly(&mut s, &[(5.2, 6.6), (5.2, 1.0)]); 6.0 }
        'V' => { poly(&mut s, &[(0.4, 1.0), (3.1, 9.0), (5.8, 1.0)]); 6.2 }
        'W' => { poly(&mut s, &[(0.4, 1.0), (1.8, 9.0), (3.8, 3.6), (5.8, 9.0), (7.2, 1.0)]); 7.6 }
        'X' => { poly(&mut s, &[(0.6, 1.0), (5.4, 9.0)]); poly(&mut s, &[(5.4, 1.0), (0.6, 9.0)]); 6.0 }
        'Y' => { poly(&mut s, &[(0.4, 1.0), (3.0, 5.2), (5.6, 1.0)]); poly(&mut s, &[(3.0, 5.2), (3.0, 9.0)]); 6.0 }
        'Z' => { poly(&mut s, &[(0.6, 1.0), (5.4, 1.0), (0.6, 9.0), (5.4, 9.0)]); 6.0 }
        '[' => { poly(&mut s, &[(3.0, 0.8), (1.0, 0.8), (1.0, 9.6), (3.0, 9.6)]); 3.6 }
        '\\' => { poly(&mut s, &[(0.6, 1.0), (4.4, 9.2)]); 5.0 }
        ']' => { poly(&mut s, &[(0.6, 0.8), (2.6, 0.8), (2.6, 9.6), (0.6, 9.6)]); 3.6 }
        '^' => { poly(&mut s, &[(0.8, 4.0), (2.8, 1.2), (4.8, 4.0)]); 5.6 }
        '_' => { poly(&mut s, &[(0.2, 9.6), (5.4, 9.6)]); 5.6 }
        '`' => { poly(&mut s, &[(0.8, 1.0), (2.2, 2.4)]); 3.0 }
        'a' => { curve(&mut s, (0.8, 4.2), (2.8, 2.8), (4.6, 4.4)); poly(&mut s, &[(4.6, 4.4), (4.6, 9.0)]); curve(&mut s, (4.6, 6.0), (0.6, 5.6), (0.6, 7.6)); curve(&mut s, (0.6, 7.6), (1.6, 9.6), (4.6, 8.2)); 5.4 }
        'b' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); oval(&mut s, 2.9, 6.4, 2.1, 2.6); 5.6 }
        'c' => { curve(&mut s, (4.6, 4.6), (2.8, 3.0), (1.0, 4.6)); curve(&mut s, (1.0, 4.6), (0.4, 6.4), (1.0, 8.2)); curve(&mut s, (1.0, 8.2), (2.8, 9.6), (4.6, 8.0)); 5.2 }
        'd' => { poly(&mut s, &[(4.8, 1.0), (4.8, 9.0)]); oval(&mut s, 2.7, 6.4, 2.1, 2.6); 5.6 }
        'e' => { poly(&mut s, &[(0.6, 6.2), (4.8, 6.2)]); curve(&mut s, (4.8, 6.2), (4.6, 3.6), (2.7, 3.6)); curve(&mut s, (2.7, 3.6), (0.4, 3.8), (0.6, 6.4)); curve(&mut s, (0.6, 6.4), (1.0, 9.4), (4.6, 8.4)); 5.4 }
        'f' => { curve(&mut s, (3.8, 1.2), (1.8, 0.6), (1.8, 3.0)); poly(&mut s, &[(1.8, 3.0), (1.8, 9.0)]); poly(&mut s, &[(0.4, 4.0), (3.6, 4.0)]); 4.0 }
        'g' => { oval(&mut s, 2.7, 6.2, 2.1, 2.5); poly(&mut s, &[(4.8, 3.8), (4.8, 9.6)]); curve(&mut s, (4.8, 9.6), (3.2, 11.4), (0.8, 10.4)); 5.6 }
        'h' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); curve(&mut s, (0.8, 5.2), (2.8, 3.0), (4.6, 5.2)); poly(&mut s, &[(4.6, 5.2), (4.6, 9.0)]); 5.4 }
        'i' => { poly(&mut s, &[(1.2, 1.4), (1.2, 1.8)]); poly(&mut s, &[(1.2, 3.8), (1.2, 9.0)]); 2.4 }
        'j' => { poly(&mut s, &[(2.4, 1.4), (2.4, 1.8)]); poly(&mut s, &[(2.4, 3.8), (2.4, 9.8)]); curve(&mut s, (2.4, 9.8), (1.8, 11.2), (0.4, 10.6)); 3.2 }
        'k' => { poly(&mut s, &[(0.8, 1.0), (0.8, 9.0)]); poly(&mut s, &[(4.6, 3.8), (1.0, 6.4), (4.8, 9.0)]); 5.2 }
        'l' => { poly(&mut s, &[(1.2, 1.0), (1.2, 9.0)]); 2.4 }
        'm' => { poly(&mut s, &[(0.8, 3.8), (0.8, 9.0)]); curve(&mut s, (0.8, 5.0), (2.2, 3.2), (3.8, 5.0)); poly(&mut s, &[(3.8, 5.0), (3.8, 9.0)]); curve(&mut s, (3.8, 5.0), (5.2, 3.2), (6.8, 5.0)); poly(&mut s, &[(6.8, 5.0), (6.8, 9.0)]); 7.6 }
        'n' => { poly(&mut s, &[(0.8, 3.8), (0.8, 9.0)]); curve(&mut s, (0.8, 5.2), (2.8, 3.0), (4.6, 5.2)); poly(&mut s, &[(4.6, 5.2), (4.6, 9.0)]); 5.4 }
        'o' => { oval(&mut s, 2.8, 6.4, 2.2, 2.6); 5.6 }
        'p' => { poly(&mut s, &[(0.8, 3.8), (0.8, 11.0)]); oval(&mut s, 2.9, 6.4, 2.1, 2.6); 5.6 }
        'q' => { poly(&mut s, &[(4.8, 3.8), (4.8, 11.0)]); oval(&mut s, 2.7, 6.4, 2.1, 2.6); 5.6 }
        'r' => { poly(&mut s, &[(0.8, 3.8), (0.8, 9.0)]); curve(&mut s, (0.8, 5.2), (2.0, 3.4), (3.6, 4.0)); 4.0 }
        's' => { curve(&mut s, (4.4, 4.6), (2.4, 3.2), (0.8, 4.8)); curve(&mut s, (0.8, 4.8), (1.0, 6.2), (2.8, 6.4)); curve(&mut s, (2.8, 6.4), (4.8, 6.8), (4.4, 8.2)); curve(&mut s, (4.4, 8.2), (2.4, 9.6), (0.6, 8.2)); 5.0 }
        't' => { poly(&mut s, &[(1.8, 1.6), (1.8, 8.0)]); curve(&mut s, (1.8, 8.0), (2.2, 9.4), (3.8, 8.8)); poly(&mut s, &[(0.4, 3.8), (3.6, 3.8)]); 4.2 }
        'u' => { poly(&mut s, &[(0.8, 3.8), (0.8, 7.6)]); curve(&mut s, (0.8, 7.6), (2.6, 9.6), (4.6, 7.4)); poly(&mut s, &[(4.6, 3.8), (4.6, 9.0)]); 5.4 }
        'v' => { poly(&mut s, &[(0.4, 3.8), (2.6, 9.0), (4.8, 3.8)]); 5.2 }
        'w' => { poly(&mut s, &[(0.4, 3.8), (1.8, 9.0), (3.4, 5.0), (5.0, 9.0), (6.4, 3.8)]); 6.8 }
        'x' => { poly(&mut s, &[(0.6, 3.8), (4.6, 9.0)]); poly(&mut s, &[(4.6, 3.8), (0.6, 9.0)]); 5.2 }
        'y' => { poly(&mut s, &[(0.4, 3.8), (2.6, 8.8)]); poly(&mut s, &[(4.8, 3.8), (1.6, 11.0)]); 5.2 }
        'z' => { poly(&mut s, &[(0.6, 3.8), (4.6, 3.8), (0.6, 9.0), (4.6, 9.0)]); 5.2 }
        '{' => { curve(&mut s, (3.2, 0.8), (1.6, 1.0), (1.6, 3.4)); curve(&mut s, (1.6, 3.4), (1.6, 5.0), (0.4, 5.2)); curve(&mut s, (0.4, 5.2), (1.6, 5.4), (1.6, 7.0)); curve(&mut s, (1.6, 7.0), (1.6, 9.4), (3.2, 9.6)); 3.8 }
        '|' => { poly(&mut s, &[(1.2, 0.6), (1.2, 9.8)]); 2.4 }
        '}' => { curve(&mut s, (0.6, 0.8), (2.2, 1.0), (2.2, 3.4)); curve(&mut s, (2.2, 3.4), (2.2, 5.0), (3.4, 5.2)); curve(&mut s, (3.4, 5.2), (2.2, 5.4), (2.2, 7.0)); curve(&mut s, (2.2, 7.0), (2.2, 9.4), (0.6, 9.6)); 3.8 }
        '~' => { curve(&mut s, (0.4, 5.6), (1.8, 3.8), (3.0, 5.2)); curve(&mut s, (3.0, 5.2), (4.2, 6.6), (5.6, 4.8)); 6.0 }
        _ => { poly(&mut s, &[(0.8, 1.2), (4.6, 1.2), (4.6, 8.8), (0.8, 8.8), (0.8, 1.2)]); 5.4 }
    };
    (adv, s)
}
