//! Rasterises one SWF font glyph into an overlay atlas glyph.

use super::glyphs::{RasterizedGlyph, quad_bezier, rasterize_contours};
use super::swf_font::{Font, Seg};

/// EM size in pixels as a fraction of the atlas `pixel_height`: matches the built-in
/// face's cap height (the title's caps are ~0.7 EM).
const EM_PER_HEIGHT: f32 = 1.0;
/// The baseline's distance below the top of the line box, as a fraction of `pixel_height`,
/// where the built-in glyphs put theirs (the overlay draws a glyph at
/// `y + (line_height - bearing_y) * 0.25 * scale`).
const BASELINE: f32 = 0.9125;

fn flatten(segs: &[Seg], s: f32) -> Vec<Vec<(f32, f32)>> {
    let mut contours: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    let mut at = (0.0f32, 0.0f32);
    for seg in segs {
        match *seg {
            Seg::Move(x, y) => {
                if cur.len() > 2 {
                    contours.push(std::mem::take(&mut cur));
                }
                cur.clear();
                at = (x * s, y * s);
                cur.push(at);
            }
            Seg::Line(x, y) => {
                at = (x * s, y * s);
                cur.push(at);
            }
            Seg::Quad(cx, cy, x, y) => {
                let (c, e) = ((cx * s, cy * s), (x * s, y * s));
                let n = 8;
                for i in 1..=n {
                    cur.push(quad_bezier(at, c, e, i as f32 / n as f32));
                }
                at = e;
            }
        }
    }
    if cur.len() > 2 {
        contours.push(cur);
    }
    contours
}

/// The glyph for `ch` at `pixel_height`; an absent glyph is an empty advance-only one.
pub fn rasterize(font: &Font, ch: char, pixel_height: u32) -> RasterizedGlyph {
    let ph = pixel_height as f32;
    let s = ph * EM_PER_HEIGHT / font.em;
    let empty = |advance: f32| RasterizedGlyph {
        width: 0,
        height: 0,
        bearing_x: 0.0,
        bearing_y: 0.0,
        advance,
        pixels: Vec::new(),
    };
    let Some(g) = font.glyphs.get(&(ch as u16)) else {
        return empty((ph * 0.5).round());
    };
    let mut contours = flatten(&g.segs, s);
    if contours.is_empty() {
        let adv = if g.advance > 0.0 {
            g.advance * s
        } else {
            ph * 0.3
        };
        return empty(adv.round());
    }
    let pts = contours.iter().flatten();
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in pts {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let pad = 2.0;
    let (ox, oy) = (x0.floor() - pad, y0.floor() - pad);
    let w = (x1.ceil() + pad - ox).max(1.0) as u32;
    let h = (y1.ceil() + pad - oy).max(1.0) as u32;
    for c in &mut contours {
        for p in c.iter_mut() {
            *p = (p.0 - ox, p.1 - oy);
        }
    }
    let pixels = rasterize_contours(&contours, w, h);
    let above = -oy; // pixels from the glyph box top down to the baseline
    let line_height = (ph * 1.25).round();
    let advance = if g.advance > 0.0 {
        g.advance * s
    } else {
        x1 + 1.0
    };
    RasterizedGlyph {
        width: w,
        height: h,
        bearing_x: ox,
        bearing_y: line_height - 4.0 * (ph * BASELINE - above),
        advance: advance.round(),
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::super::swf_font::{Glyph, Seg};
    use super::*;

    fn font() -> Font {
        let mut f = Font {
            em: 1000.0,
            ..Font::default()
        };
        f.glyphs.insert(
            b'I' as u16,
            Glyph {
                code: 73,
                advance: 400.0,
                // A bar from x 100..300, y -700..0 (above the baseline).
                segs: vec![
                    Seg::Move(100.0, -700.0),
                    Seg::Line(300.0, -700.0),
                    Seg::Line(300.0, 0.0),
                    Seg::Line(100.0, 0.0),
                    Seg::Line(100.0, -700.0),
                ],
            },
        );
        f
    }

    #[test]
    fn bar_glyph_is_filled_inside_and_empty_outside() {
        let g = rasterize(&font(), 'I', 100);
        assert!(g.width > 15 && g.height > 65);
        let mid = (g.height / 2 * g.width + g.width / 2) as usize;
        assert_eq!(g.pixels[mid], 255);
        assert_eq!(g.pixels[0], 0);
        assert_eq!(g.advance, 40.0);
        // Absent glyphs advance without ink.
        let none = rasterize(&font(), 'x', 100);
        assert_eq!((none.width, none.height), (0, 0));
    }
}
