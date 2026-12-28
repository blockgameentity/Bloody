//! Builds a [`GlyphAtlas`] from a TrueType font file (`glyf` outlines), so the
//! overlay's one typeface can be swapped by pointing at another file
//! (`VICTORY_UI_FONT`, or the title's own face once it is in the cache).
//!
//! Self-contained and dependency-free: `head`/`maxp`/`hhea`/`hmtx`/`loca`/
//! `glyf`/`cmap` (format 4) are read, simple and composite glyphs are
//! flattened to polylines and rasterised with `glyphs::rasterize_contours`.
//! Atlas geometry follows the built-in atlas, so `push_text` works unchanged:
//! the quad's top is the line box's top, and `bearing_y` encodes that offset.

use std::path::Path;

use super::atlas::{FIRST_CHAR, GLYPH_COUNT, GlyphAtlas, GlyphMetrics, FontSource};
use super::glyphs::rasterize_contours;

const ATLAS_W: u32 = 512;
const ATLAS_H: u32 = 512;

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_be_bytes(d.get(o..o + 2)?.try_into().ok()?))
}

fn i16_at(d: &[u8], o: usize) -> Option<i16> {
    u16_at(d, o).map(|v| v as i16)
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?))
}

struct Font<'a> {
    d: &'a [u8],
    glyf: usize,
    loca: usize,
    hmtx: usize,
    cmap4: usize,
    upem: f32,
    long_loca: bool,
    n_hm: usize,
    ascent: f32,
    descent: f32,
}

fn table(d: &[u8], tag: &[u8; 4]) -> Option<usize> {
    let n = u16_at(d, 4)? as usize;
    (0..n).find_map(|i| {
        let r = 12 + i * 16;
        (d.get(r..r + 4)? == tag).then(|| u32_at(d, r + 8).map(|o| o as usize))?
    })
}

impl<'a> Font<'a> {
    fn parse(d: &'a [u8]) -> Option<Self> {
        let head = table(d, b"head")?;
        let hhea = table(d, b"hhea")?;
        let cmap = table(d, b"cmap")?;
        let n_sub = u16_at(d, cmap + 2)? as usize;
        let cmap4 = (0..n_sub).find_map(|i| {
            let r = cmap + 4 + i * 8;
            let (plat, enc) = (u16_at(d, r)?, u16_at(d, r + 2)?);
            let off = cmap + u32_at(d, r + 4)? as usize;
            ((plat == 3 && enc == 1 || plat == 0) && u16_at(d, off)? == 4).then_some(off)
        })?;
        Some(Self {
            d,
            glyf: table(d, b"glyf")?,
            loca: table(d, b"loca")?,
            hmtx: table(d, b"hmtx")?,
            cmap4,
            upem: f32::from(u16_at(d, head + 18)?),
            long_loca: i16_at(d, head + 50)? != 0,
            n_hm: u16_at(d, hhea + 34)? as usize,
            ascent: f32::from(i16_at(d, hhea + 4)?),
            descent: -f32::from(i16_at(d, hhea + 6)?),
        })
    }

    fn glyph_index(&self, ch: u16) -> u16 {
        let (d, t) = (self.d, self.cmap4);
        let seg2 = u16_at(d, t + 6).unwrap_or(0) as usize;
        let (ends, starts) = (t + 14, t + 16 + seg2);
        let (deltas, ranges) = (starts + seg2, starts + seg2 * 2);
        for i in 0..seg2 / 2 {
            let end = u16_at(d, ends + i * 2).unwrap_or(0);
            if ch > end {
                continue;
            }
            let start = u16_at(d, starts + i * 2).unwrap_or(0xFFFF);
            if ch < start {
                return 0;
            }
            let delta = u16_at(d, deltas + i * 2).unwrap_or(0);
            let ro = u16_at(d, ranges + i * 2).unwrap_or(0) as usize;
            if ro == 0 {
                return ch.wrapping_add(delta);
            }
            let at = ranges + i * 2 + ro + (ch - start) as usize * 2;
            return match u16_at(d, at) {
                Some(0) | None => 0,
                Some(g) => g.wrapping_add(delta),
            };
        }
        0
    }

    fn advance(&self, g: u16) -> f32 {
        let i = (g as usize).min(self.n_hm.saturating_sub(1));
        f32::from(u16_at(self.d, self.hmtx + i * 4).unwrap_or(0))
    }

    /// Outline of glyph `g` in font units (y up), as closed polylines.
    fn outline(&self, g: u16, depth: u32) -> Vec<Vec<(f32, f32)>> {
        let (d, g) = (self.d, g as usize);
        let at = |i: usize| -> Option<usize> {
            Some(if self.long_loca {
                u32_at(d, self.loca + i * 4)? as usize
            } else {
                u16_at(d, self.loca + i * 2)? as usize * 2
            })
        };
        let (Some(a), Some(b)) = (at(g), at(g + 1)) else { return Vec::new() };
        if a >= b || depth > 3 {
            return Vec::new();
        }
        let p = self.glyf + a;
        let n = i16_at(d, p).unwrap_or(0);
        if n < 0 { self.composite(p + 10, depth) } else { self.simple(p, n as usize).unwrap_or_default() }
    }

    fn simple(&self, p: usize, n: usize) -> Option<Vec<Vec<(f32, f32)>>> {
        let d = self.d;
        let ends: Vec<usize> = (0..n).map(|i| u16_at(d, p + 10 + i * 2).map(usize::from)).collect::<Option<_>>()?;
        let pts = ends.last().map_or(0, |e| e + 1);
        let mut o = p + 10 + n * 2;
        o += 2 + u16_at(d, o)? as usize;
        let mut flags = Vec::with_capacity(pts);
        while flags.len() < pts {
            let f = *d.get(o)?;
            o += 1;
            flags.push(f);
            if f & 8 != 0 {
                for _ in 0..*d.get(o)? {
                    flags.push(f);
                }
                o += 1;
            }
        }
        flags.truncate(pts);
        let coord = |short: u8, same: u8, o: &mut usize| -> Option<Vec<f32>> {
            let (mut v, mut out) = (0i32, Vec::with_capacity(pts));
            for &f in &flags {
                if f & short != 0 {
                    let b = i32::from(*d.get(*o)?);
                    *o += 1;
                    v += if f & same != 0 { b } else { -b };
                } else if f & same == 0 {
                    v += i32::from(i16_at(d, *o)?);
                    *o += 2;
                }
                out.push(v as f32);
            }
            Some(out)
        };
        let xs = coord(2, 16, &mut o)?;
        let ys = coord(4, 32, &mut o)?;
        let mut out = Vec::new();
        let mut start = 0;
        for &e in &ends {
            let pts: Vec<(f32, f32, bool)> = (start..=e).map(|i| (xs[i], ys[i], flags[i] & 1 != 0)).collect();
            out.push(flatten(&pts));
            start = e + 1;
        }
        Some(out)
    }

    fn composite(&self, mut o: usize, depth: u32) -> Vec<Vec<(f32, f32)>> {
        let d = self.d;
        let mut out = Vec::new();
        while let (Some(fl), Some(gi)) = (u16_at(d, o), u16_at(d, o + 2)) {
            o += 4;
            let (dx, dy) = if fl & 1 != 0 {
                let v = (i16_at(d, o).unwrap_or(0), i16_at(d, o + 2).unwrap_or(0));
                o += 4;
                v
            } else {
                let v = (i16::from(*d.get(o).unwrap_or(&0) as i8), i16::from(*d.get(o + 1).unwrap_or(&0) as i8));
                o += 2;
                v
            };
            let f2 = |o: usize| f32::from(i16_at(d, o).unwrap_or(0)) / 16384.0;
            let m = if fl & 8 != 0 {
                o += 2;
                [f2(o - 2), 0.0, 0.0, f2(o - 2)]
            } else if fl & 0x40 != 0 {
                o += 4;
                [f2(o - 4), 0.0, 0.0, f2(o - 2)]
            } else if fl & 0x80 != 0 {
                o += 8;
                [f2(o - 8), f2(o - 6), f2(o - 4), f2(o - 2)]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            let (dx, dy) = if fl & 2 != 0 { (f32::from(dx), f32::from(dy)) } else { (0.0, 0.0) };
            for c in self.outline(gi, depth + 1) {
                out.push(c.into_iter().map(|(x, y)| (m[0] * x + m[2] * y + dx, m[1] * x + m[3] * y + dy)).collect());
            }
            if fl & 0x20 == 0 {
                break;
            }
        }
        out
    }
}

/// Quadratic TrueType contour (on/off-curve points) to a polyline.
fn flatten(pts: &[(f32, f32, bool)]) -> Vec<(f32, f32)> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    let mid = |a: (f32, f32, bool), b: (f32, f32, bool)| ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5, true);
    // Start at an on-curve point (or the midpoint of two off-curve ones).
    let first = pts.iter().position(|p| p.2);
    type ContourSeq = ((f32, f32), Vec<(f32, f32, bool)>);
    let (start, seq): ContourSeq = match first {
        Some(i) => ((pts[i].0, pts[i].1), (1..=n).map(|k| pts[(i + k) % n]).collect()),
        None => {
            let m = mid(pts[0], pts[n - 1]);
            ((m.0, m.1), (0..n).map(|k| pts[k]).chain(std::iter::once((m.0, m.1, true))).collect())
        }
    };
    let mut out = vec![start];
    let mut cur = start;
    let mut ctrl: Option<(f32, f32)> = None;
    for p in seq {
        match (ctrl, p.2) {
            (None, true) => {
                cur = (p.0, p.1);
                out.push(cur);
            }
            (None, false) => ctrl = Some((p.0, p.1)),
            (Some(c), on) => {
                let end = if on { (p.0, p.1) } else { ((c.0 + p.0) * 0.5, (c.1 + p.1) * 0.5) };
                for k in 1..=6 {
                    let t = k as f32 / 6.0;
                    let u = 1.0 - t;
                    out.push((u * u * cur.0 + 2.0 * u * t * c.0 + t * t * end.0, u * u * cur.1 + 2.0 * u * t * c.1 + t * t * end.1));
                }
                cur = end;
                ctrl = if on { None } else { Some((p.0, p.1)) };
            }
        }
    }
    out
}

/// Atlas of printable ASCII from the TrueType file at `path` at `pixel_height`
/// (the em height in atlas pixels). `None` when the file is unreadable or not
/// a plain TrueType (`glyf`) font.
pub fn build_atlas(path: &Path, pixel_height: u32) -> Option<GlyphAtlas> {
    let data = std::fs::read(path).ok()?;
    build_from_bytes(&data, pixel_height)
}

pub fn build_from_bytes(data: &[u8], pixel_height: u32) -> Option<GlyphAtlas> {
    let font = Font::parse(data)?;
    let px = pixel_height as f32 / font.upem;
    let line_height = (pixel_height as f32 * 1.25).round();
    // Baseline inside the line box: ascender plus half the leftover leading.
    let baseline = font.ascent * px + (line_height - (font.ascent + font.descent) * px) * 0.5;
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    for y in 1..5 {
        for x in 1..5 {
            pixels[(y * ATLAS_W + x) as usize] = 255;
        }
    }
    let mut glyphs = [GlyphMetrics::default(); GLYPH_COUNT];
    let (mut cx, mut cy, mut row_h) = (8u32, 2u32, 0u32);
    for (idx, slot) in glyphs.iter_mut().enumerate() {
        let ch = u16::from(FIRST_CHAR) + idx as u16;
        let g = font.glyph_index(ch);
        slot.advance = (font.advance(g) * px).round();
        let mut contours = font.outline(g, 0);
        if contours.is_empty() {
            continue;
        }
        for c in &mut contours {
            for p in c.iter_mut() {
                *p = (p.0 * px, -p.1 * px);
            }
        }
        let pts = || contours.iter().flatten();
        let (x0, x1) = pts().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0)));
        let (y0, y1) = pts().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
        let (ox, oy) = (x0.floor() - 1.0, y0.floor() - 1.0);
        let (w, h) = ((x1.ceil() - ox + 1.0) as u32, (y1.ceil() - oy + 1.0) as u32);
        for c in &mut contours {
            for p in c.iter_mut() {
                *p = (p.0 - ox, p.1 - oy);
            }
        }
        let bits = rasterize_contours(&contours, w, h);
        if cx + w + 2 > ATLAS_W {
            cx = 2;
            cy += row_h + 2;
            row_h = 0;
        }
        if cy + h + 2 > ATLAS_H {
            continue;
        }
        for gy in 0..h {
            let dst = ((cy + gy) * ATLAS_W + cx) as usize;
            pixels[dst..dst + w as usize].copy_from_slice(&bits[(gy * w) as usize..((gy + 1) * w) as usize]);
        }
        // Top of the bitmap relative to the line box's top, in atlas pixels;
        // `push_text` places it at `(line_height - bearing_y) / 4`.
        let top = baseline + oy;
        *slot = GlyphMetrics {
            u0: cx as f32 / ATLAS_W as f32,
            v0: cy as f32 / ATLAS_H as f32,
            u1: (cx + w) as f32 / ATLAS_W as f32,
            v1: (cy + h) as f32 / ATLAS_H as f32,
            width: w as f32,
            height: h as f32,
            bearing_x: ox,
            bearing_y: line_height - 4.0 * top,
            advance: slot.advance,
        };
        cx += w + 2;
        row_h = row_h.max(h);
    }
    Some(GlyphAtlas {
        width: ATLAS_W,
        height: ATLAS_H,
        pixel_height,
        line_height,
        white_uv: (3.0 / ATLAS_W as f32, 3.0 / ATLAS_H as f32),
        glyphs,
        pixels,
        source: FontSource::BuiltInSans,
        body: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system_font() -> Option<Vec<u8>> {
        let p = std::env::var("VICTORY_UI_FONT").ok()?;
        std::fs::read(p).ok()
    }

    #[test]
    fn rejects_garbage() {
        assert!(build_from_bytes(&[0u8; 64], 28).is_none());
    }

    #[test]
    fn a_real_font_gives_ink_widths_and_a_baseline_when_one_is_provided() {
        let Some(data) = system_font() else { return };
        let a = build_from_bytes(&data, 28).expect("font parses");
        let g = a.glyph('H');
        assert!(g.width > 5.0 && g.height > 10.0 && g.advance > 8.0, "{g:?}");
        assert!(a.measure_width("HELLO", 1.0) > a.measure_width("hello", 1.0) * 0.9);
        let ink: u32 = a.pixels.iter().map(|&p| u32::from(p)).sum();
        assert!(ink > 50_000);
        // The cap top of 'H' sits below the line top and above the baseline.
        let top = (a.line_height - g.bearing_y) / 4.0;
        assert!(top > 0.0 && top < a.line_height * 0.5, "top {top}");
    }
}
