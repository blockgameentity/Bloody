//! Vector shapes for the overlay, built from axis-aligned quads: polygons are
//! filled by scanlines (even-odd, so a second contour punches a hole), which
//! also gives discs, rings, rounded rectangles and thick lines. Strips tile
//! exactly, so translucent colours do not double up at seams.

use super::{Color, GlyphAtlas, OverlayDrawList};

/// Points of a circle (clockwise on screen).
pub fn circle_pts(cx: f32, cy: f32, r: f32, n: usize) -> Vec<(f32, f32)> {
    (0..n)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            (cx + r * a.cos(), cy + r * a.sin())
        })
        .collect()
}

/// Rounded rectangle outline.
pub fn round_rect_pts(x: f32, y: f32, w: f32, h: f32, r: f32) -> Vec<(f32, f32)> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let mut out = Vec::new();
    let steps = ((r * 0.8) as usize).clamp(2, 12);
    for (cx, cy, a0) in [
        (x + w - r, y + r, -std::f32::consts::FRAC_PI_2),
        (x + w - r, y + h - r, 0.0),
        (x + r, y + h - r, std::f32::consts::FRAC_PI_2),
        (x + r, y + r, std::f32::consts::PI),
    ] {
        for k in 0..=steps {
            let a = a0 + std::f32::consts::FRAC_PI_2 * k as f32 / steps as f32;
            out.push((cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    out
}

/// Chaikin corner cutting: smooths a closed polygon of control points.
pub fn chaikin(pts: &[(f32, f32)], rounds: usize) -> Vec<(f32, f32)> {
    let mut cur = pts.to_vec();
    for _ in 0..rounds {
        let n = cur.len();
        let mut next = Vec::with_capacity(n * 2);
        for i in 0..n {
            let (a, b) = (cur[i], cur[(i + 1) % n]);
            next.push((a.0 * 0.75 + b.0 * 0.25, a.1 * 0.75 + b.1 * 0.25));
            next.push((a.0 * 0.25 + b.0 * 0.75, a.1 * 0.25 + b.1 * 0.75));
        }
        cur = next;
    }
    cur
}

/// A thick line as a polygon.
pub fn line_pts(x0: f32, y0: f32, x1: f32, y1: f32, thick: f32) -> Vec<(f32, f32)> {
    let (dx, dy) = (x1 - x0, y1 - y0);
    let len = (dx * dx + dy * dy).sqrt().max(1e-3);
    let (nx, ny) = (-dy / len * thick * 0.5, dx / len * thick * 0.5);
    vec![(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
}

impl OverlayDrawList {
    /// Fills `contours` (even-odd) with `color`.
    pub fn push_polygon(&mut self, atlas: &GlyphAtlas, contours: &[Vec<(f32, f32)>], color: Color) {
        let pts = || contours.iter().flatten();
        let (y0, y1) = pts().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
        if y0 >= y1 || color.a <= 0.0 {
            return;
        }
        let top = y0.floor();
        let rows = (y1.ceil() - top) as usize;
        let mut xs: Vec<f32> = Vec::new();
        // Spans of one row that equal the previous row's are merged into one quad.
        let mut open: Vec<(f32, f32, f32)> = Vec::new(); // (x0, x1, first row y)
        let flush = |list: &mut Self, open: &mut Vec<(f32, f32, f32)>, until: f32, keep: &[(f32, f32)]| {
            let mut still = Vec::new();
            for &(a, b, y) in open.iter() {
                if keep.iter().any(|&(ka, kb)| (ka - a).abs() < 0.5 && (kb - b).abs() < 0.5) {
                    still.push((a, b, y));
                } else {
                    list.push_rect(atlas, a, y, b - a, until - y, color);
                }
            }
            *open = still;
        };
        for r in 0..=rows {
            let spans: Vec<(f32, f32)> = if r == rows {
                Vec::new()
            } else {
                let sy = top + r as f32 + 0.5;
                xs.clear();
                for c in contours {
                    for i in 0..c.len() {
                        let (a, b) = (c[i], c[(i + 1) % c.len()]);
                        if (a.1 <= sy) != (b.1 <= sy) {
                            xs.push(a.0 + (sy - a.1) / (b.1 - a.1) * (b.0 - a.0));
                        }
                    }
                }
                xs.sort_by(|a, b| a.total_cmp(b));
                xs.as_chunks::<2>().0.iter().map(|&[a, b]| (a, b)).filter(|p| p.1 - p.0 > 0.01).collect()
            };
            let y = top + r as f32;
            flush(self, &mut open, y, &spans);
            for &(a, b) in &spans {
                if !open.iter().any(|&(oa, ob, _)| (oa - a).abs() < 0.5 && (ob - b).abs() < 0.5) {
                    open.push((a, b, y));
                }
            }
        }
    }

    pub fn push_disc(&mut self, atlas: &GlyphAtlas, cx: f32, cy: f32, r: f32, color: Color) {
        let n = ((r * 2.0) as usize).clamp(12, 72);
        self.push_polygon(atlas, &[circle_pts(cx, cy, r, n)], color);
    }

    /// Ring between radii `r - thick` and `r`.
    pub fn push_ring(&mut self, atlas: &GlyphAtlas, cx: f32, cy: f32, r: f32, thick: f32, color: Color) {
        let n = ((r * 2.0) as usize).clamp(12, 72);
        let mut inner = circle_pts(cx, cy, (r - thick).max(0.0), n);
        inner.reverse();
        self.push_polygon(atlas, &[circle_pts(cx, cy, r, n), inner], color);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_round_rect(&mut self, atlas: &GlyphAtlas, x: f32, y: f32, w: f32, h: f32, r: f32, color: Color) {
        self.push_polygon(atlas, &[round_rect_pts(x, y, w, h, r)], color);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_line(&mut self, atlas: &GlyphAtlas, x0: f32, y0: f32, x1: f32, y1: f32, thick: f32, color: Color) {
        self.push_polygon(atlas, &[line_pts(x0, y0, x1, y1, thick)], color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(list: &OverlayDrawList) -> f32 {
        list.quads.iter().map(|q| q.w * q.h).sum()
    }

    #[test]
    fn disc_and_ring_cover_their_areas_without_overlap() {
        let atlas = GlyphAtlas::build_default();
        let mut d = OverlayDrawList::new();
        d.push_disc(&atlas, 50.0, 50.0, 20.0, Color::TEXT);
        let want = std::f32::consts::PI * 400.0;
        assert!((area(&d) - want).abs() < want * 0.05, "{} vs {want}", area(&d));
        let mut r = OverlayDrawList::new();
        r.push_ring(&atlas, 50.0, 50.0, 20.0, 5.0, Color::TEXT);
        let want = std::f32::consts::PI * (400.0 - 225.0);
        assert!((area(&r) - want).abs() < want * 0.06, "{} vs {want}", area(&r));
    }

    #[test]
    fn a_rectangle_merges_into_one_quad_and_lines_have_thickness() {
        let atlas = GlyphAtlas::build_default();
        let mut l = OverlayDrawList::new();
        l.push_polygon(&atlas, &[vec![(10.0, 10.0), (60.0, 10.0), (60.0, 40.0), (10.0, 40.0)]], Color::TEXT);
        assert_eq!(l.quads.len(), 1);
        let q = l.quads[0];
        assert_eq!((q.x, q.y, q.w, q.h), (10.0, 10.0, 50.0, 30.0));
        let mut s = OverlayDrawList::new();
        s.push_line(&atlas, 0.0, 0.0, 100.0, 0.0, 4.0, Color::TEXT);
        assert!((area(&s) - 400.0).abs() < 30.0);
    }
}
