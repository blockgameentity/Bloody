//! Draws a SWF library symbol (shapes, nested sprites, masks, static text)
//! into a straight-alpha RGBA image on the CPU, anti-aliased.
//!
//! Used for the title's own controller glyphs (`input_icons.gfx`): rendered
//! once at the overlay's size and packed into the sprite sheet.

use super::swf_bits::{Cxform, Matrix};
use super::swf_movie::{Character, Movie};
use super::swf_shape::{Fill, Seg, Shape, Stop};

/// Vertical samples per pixel row (horizontal coverage is exact).
const SUB: usize = 5;

/// A straight-alpha RGBA image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Premultiplied float canvas.
struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[f32; 4]>,
}

type Edge = (f32, f32, f32, f32);

fn flatten(segs: &[Seg], m: &Matrix, out: &mut Vec<Edge>, reverse: bool) {
    let mut at = (0.0, 0.0);
    let mut push = |a: (f32, f32), b: (f32, f32)| {
        if reverse {
            out.push((b.0, b.1, a.0, a.1));
        } else {
            out.push((a.0, a.1, b.0, b.1));
        }
    };
    for s in segs {
        match *s {
            Seg::Move(x, y) => at = m.apply(x, y),
            Seg::Line(x, y) => {
                let b = m.apply(x, y);
                push(at, b);
                at = b;
            }
            Seg::Quad(cx, cy, x, y) => {
                let (c, e) = (m.apply(cx, cy), m.apply(x, y));
                let len = (c.0 - at.0).hypot(c.1 - at.1) + (e.0 - c.0).hypot(e.1 - c.1);
                let n = (len / 2.0).ceil().clamp(2.0, 32.0) as usize;
                let mut prev = at;
                for i in 1..=n {
                    let t = i as f32 / n as f32;
                    let u = 1.0 - t;
                    let p = (u * u * at.0 + 2.0 * u * t * c.0 + t * t * e.0, u * u * at.1 + 2.0 * u * t * c.1 + t * t * e.1);
                    push(prev, p);
                    prev = p;
                }
                at = e;
            }
        }
    }
}

/// Non-zero coverage (0..1) of `edges` per pixel of a `w x h` grid.
pub(crate) fn coverage(edges: &[Edge], w: usize, h: usize) -> Vec<f32> {
    let mut cov = vec![0.0f32; w * h];
    let mut xs: Vec<(f32, i32)> = Vec::new();
    let wt = 1.0 / SUB as f32;
    for py in 0..h {
        for s in 0..SUB {
            let sy = py as f32 + (s as f32 + 0.5) * wt;
            xs.clear();
            for &(x0, y0, x1, y1) in edges {
                if (y0 <= sy) != (y1 <= sy) {
                    let x = x0 + (sy - y0) / (y1 - y0) * (x1 - x0);
                    xs.push((x, if y1 > y0 { 1 } else { -1 }));
                }
            }
            xs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let row = &mut cov[py * w..(py + 1) * w];
            let mut wind = 0;
            for i in 0..xs.len() {
                let before = wind;
                wind += xs[i].1;
                if before == 0 && wind != 0 {
                    // span starts at xs[i]; find where it ends
                    let a = xs[i].0;
                    let mut j = i + 1;
                    let mut ww = wind;
                    while j < xs.len() {
                        ww += xs[j].1;
                        if ww == 0 {
                            break;
                        }
                        j += 1;
                    }
                    let b = xs.get(j).map_or(w as f32, |e| e.0);
                    span(row, a, b, wt);
                }
            }
        }
    }
    cov
}

fn span(row: &mut [f32], a: f32, b: f32, wt: f32) {
    let (a, b) = (a.max(0.0), b.min(row.len() as f32));
    if b <= a {
        return;
    }
    let (ia, ib) = (a.floor() as usize, (b.ceil() as usize).min(row.len()));
    for (x, c) in row.iter_mut().enumerate().take(ib).skip(ia) {
        let lo = a.max(x as f32);
        let hi = b.min(x as f32 + 1.0);
        if hi > lo {
            *c += (hi - lo) * wt;
        }
    }
}

fn ramp(stops: &[Stop], t: f32) -> [f32; 4] {
    let f = |c: [u8; 4]| c.map(|v| f32::from(v) / 255.0);
    let t = (t * 255.0).clamp(0.0, 255.0);
    let Some(first) = stops.first() else { return [0.0; 4] };
    if t <= f32::from(first.ratio) {
        return f(first.color);
    }
    for w in stops.windows(2) {
        let (r0, r1) = (f32::from(w[0].ratio), f32::from(w[1].ratio));
        if t <= r1 {
            let k = if r1 > r0 { (t - r0) / (r1 - r0) } else { 1.0 };
            let (a, b) = (f(w[0].color), f(w[1].color));
            return std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k);
        }
    }
    f(stops[stops.len() - 1].color)
}

/// The fill's straight colour at pixel centre `(x, y)` given `to_px` (shape -> pixels).
fn paint(fill: &Fill, to_px: &Matrix, x: f32, y: f32) -> [f32; 4] {
    let grad = |m: &Matrix| to_px.then(m).invert().map(|inv| inv.apply(x, y));
    match fill {
        Fill::Solid(c) => c.map(|v| f32::from(v) / 255.0),
        Fill::Linear { matrix, stops } => grad(matrix).map_or([0.0; 4], |(gx, _)| ramp(stops, (gx + 16384.0) / 32768.0)),
        Fill::Radial { matrix, stops, .. } => grad(matrix).map_or([0.0; 4], |(gx, gy)| ramp(stops, gx.hypot(gy) / 16384.0)),
        Fill::Bitmap { .. } => [0.5, 0.5, 0.5, 1.0],
    }
}

impl Canvas {
    fn blend(&mut self, cov: &[f32], mask: Option<&[f32]>, mut color: impl FnMut(usize, usize) -> [f32; 4]) {
        for (i, &c) in cov.iter().enumerate() {
            let c = c.min(1.0) * mask.map_or(1.0, |m| m[i]);
            if c <= 0.0 {
                continue;
            }
            let (x, y) = (i % self.w, i / self.w);
            let s = color(x, y);
            let a = s[3] * c;
            let d = &mut self.px[i];
            for k in 0..3 {
                d[k] = s[k] * a + d[k] * (1.0 - a);
            }
            d[3] = a + d[3] * (1.0 - a);
        }
    }

    fn shape(&mut self, s: &Shape, m: &Matrix, cx: &Cxform, mask: Option<&[f32]>) {
        for (k, fill) in s.fills.iter().enumerate() {
            let mut edges = Vec::new();
            for p in &s.paths {
                if p.fill1 == k + 1 {
                    flatten(&p.segs, m, &mut edges, false);
                }
                if p.fill0 == k + 1 {
                    flatten(&p.segs, m, &mut edges, true);
                }
            }
            if edges.is_empty() {
                continue;
            }
            let cov = coverage(&edges, self.w, self.h);
            self.blend(&cov, mask, |x, y| cx.apply(paint(fill, m, x as f32 + 0.5, y as f32 + 0.5)));
        }
        for (k, line) in s.lines.iter().enumerate() {
            let mut centre = Vec::new();
            for p in s.paths.iter().filter(|p| p.line == k + 1) {
                flatten(&p.segs, m, &mut centre, false);
            }
            let scale = (m.a * m.d - m.b * m.c).abs().sqrt();
            let half = (line.width * scale * 0.5).max(0.5);
            let mut edges = Vec::new();
            for &(x0, y0, x1, y1) in &centre {
                stroke(&mut edges, x0, y0, x1, y1, half);
            }
            let cov = coverage(&edges, self.w, self.h);
            self.blend(&cov, mask, |x, y| cx.apply(paint(&line.fill, m, x as f32 + 0.5, y as f32 + 0.5)));
        }
    }

    /// Draws character `id` of `movie` through `m` and `cx`.
    fn character(&mut self, movie: &Movie, id: u16, m: &Matrix, cx: &Cxform, mask: Option<&[f32]>, depth: u32) {
        if depth > 16 {
            return;
        }
        match movie.characters.get(&id) {
            Some(Character::Shape(s)) => self.shape(s, m, cx, mask),
            Some(Character::Sprite(sp)) => {
                let Some(frame) = sp.frames.first() else { return };
                let mut clips: Vec<(u16, Vec<f32>)> = Vec::new();
                for (&d, p) in frame {
                    clips.retain(|(until, _)| d <= *until);
                    let pm = m.then(&p.matrix);
                    let pc = cx.then(&p.cxform);
                    if let Some(until) = p.clip_depth {
                        let mut sub = Canvas { w: self.w, h: self.h, px: vec![[0.0; 4]; self.w * self.h] };
                        sub.character(movie, p.id, &pm, &Cxform::default(), None, depth + 1);
                        clips.push((until, sub.px.iter().map(|c| c[3]).collect()));
                        continue;
                    }
                    let combined: Option<Vec<f32>> = match (mask, clips.last()) {
                        (None, None) => None,
                        (Some(a), None) => Some(a.to_vec()),
                        (None, Some((_, b))) => Some(b.clone()),
                        (Some(a), Some((_, b))) => Some(a.iter().zip(b).map(|(x, y)| x * y).collect()),
                    };
                    self.character(movie, p.id, &pm, &pc, combined.as_deref(), depth + 1);
                }
            }
            Some(Character::Text(t)) => {
                let tm = m.then(&t.matrix);
                for run in &t.runs {
                    let Some(font) = movie.fonts.get(&run.font) else { continue };
                    let k = run.height / font.em;
                    let mut x = run.x;
                    for &(gi, adv) in &run.glyphs {
                        let code = font.codes.get(gi as usize).copied();
                        if let Some(g) = code.and_then(|c| font.glyphs.get(&c)) {
                            let gm = tm.then(&Matrix { a: k, d: k, tx: x, ty: run.y, ..Matrix::IDENTITY });
                            let mut edges = Vec::new();
                            flatten(&g.segs, &gm, &mut edges, false);
                            let cov = coverage(&edges, self.w, self.h);
                            let col = cx.apply(run.color.map(|v| f32::from(v) / 255.0));
                            self.blend(&cov, mask, |_, _| col);
                        }
                        x += adv;
                    }
                }
            }
            None => {}
        }
    }
}

fn stroke(out: &mut Vec<Edge>, x0: f32, y0: f32, x1: f32, y1: f32, half: f32) {
    let (dx, dy) = (x1 - x0, y1 - y0);
    let len = dx.hypot(dy);
    if len < 1e-4 {
        return;
    }
    let (nx, ny) = (-dy / len * half, dx / len * half);
    let q = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)];
    // Orient every quad the same way so overlapping segments union under non-zero.
    let area: f32 = (0..4).map(|i| q[i].0 * q[(i + 1) % 4].1 - q[(i + 1) % 4].0 * q[i].1).sum();
    let order: [usize; 4] = if area > 0.0 { [0, 1, 2, 3] } else { [3, 2, 1, 0] };
    for i in 0..4 {
        let (a, b) = (q[order[i]], q[order[(i + 1) % 4]]);
        out.push((a.0, a.1, b.0, b.1));
    }
    // Round joint at the end point.
    let n = 10;
    let pts: Vec<(f32, f32)> = (0..n)
        .map(|i| {
            let t = i as f32 / n as f32 * std::f32::consts::TAU;
            (x1 + half * t.cos(), y1 + half * t.sin())
        })
        .collect();
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        out.push((a.0, a.1, b.0, b.1));
    }
}

/// Bounds in twips of character `id` through `m`: `(x0, y0, x1, y1)`.
pub fn bounds(movie: &Movie, id: u16, m: &Matrix) -> Option<[f32; 4]> {
    let mut acc: Option<[f32; 4]> = None;
    let mut add = |x: f32, y: f32| {
        let b = acc.get_or_insert([x, y, x, y]);
        *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    };
    let mut rect = |r: [i32; 4], m: &Matrix| {
        for (x, y) in [(r[0], r[2]), (r[1], r[2]), (r[0], r[3]), (r[1], r[3])] {
            let p = m.apply(x as f32, y as f32);
            add(p.0, p.1);
        }
    };
    match movie.characters.get(&id)? {
        Character::Shape(s) => rect(s.bounds, m),
        Character::Text(t) => rect(t.bounds, &m.then(&t.matrix)),
        Character::Sprite(sp) => {
            for p in sp.frames.first()?.values() {
                if let Some(b) = bounds(movie, p.id, &m.then(&p.matrix)) {
                    rect([b[0] as i32, b[2] as i32, b[1] as i32, b[3] as i32], &Matrix::IDENTITY);
                }
            }
        }
    }
    acc
}

/// Renders character `id` fitted (aspect kept, `pad` px around) into a box
/// whose longer side is `size` px.
pub fn render(movie: &Movie, id: u16, size: u32, pad: u32) -> Option<Image> {
    let b = bounds(movie, id, &Matrix::IDENTITY)?;
    let (bw, bh) = ((b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0));
    let inner = size.saturating_sub(2 * pad).max(1) as f32;
    let k = inner / bw.max(bh);
    let (w, h) = ((bw * k).ceil() as usize + 2 * pad as usize, (bh * k).ceil() as usize + 2 * pad as usize);
    let m = Matrix { a: k, d: k, tx: -b[0] * k + pad as f32, ty: -b[1] * k + pad as f32, ..Matrix::IDENTITY };
    let mut c = Canvas { w, h, px: vec![[0.0; 4]; w * h] };
    c.character(movie, id, &m, &Cxform::default(), None, 0);
    let rgba = c
        .px
        .iter()
        .flat_map(|p| {
            let a = p[3].clamp(0.0, 1.0);
            let un = |v: f32| if a > 0.0 { (v / a * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
            [un(p[0]), un(p[1]), un(p[2]), (a * 255.0).round() as u8]
        })
        .collect();
    Some(Image { width: w as u32, height: h as u32, rgba })
}

#[cfg(test)]
#[path = "swf_render_tests.rs"]
mod tests;
