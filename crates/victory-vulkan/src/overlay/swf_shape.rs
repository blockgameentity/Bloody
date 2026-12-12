//! SWF `DefineShape` 1-4: fill and line styles and the edge paths that use them.
//!
//! Coordinates stay in twips (1/20 px). Each path is a run of edges sharing
//! one (fill0, fill1, line) style triple; style indices are global to the
//! shape (a `NewStyles` record appends to the style tables and the following
//! indices are offset past the earlier styles).

use super::swf_bits::{Bits, Matrix, Rd};
pub use super::swf_font::Seg;

/// One gradient stop: ratio 0..255, straight RGBA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub ratio: u8,
    pub color: [u8; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub enum Fill {
    Solid([u8; 4]),
    /// Gradient square -16384..16384 (twips) mapped through `matrix`.
    Linear { matrix: Matrix, stops: Vec<Stop> },
    Radial { matrix: Matrix, stops: Vec<Stop>, focal: f32 },
    /// A bitmap fill; drawn as its average stand-in colour (none of the
    /// overlay's symbols use one).
    Bitmap { id: u16, matrix: Matrix },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Width in twips.
    pub width: f32,
    pub fill: Fill,
}

/// A run of edges with one style triple; indices are 1-based into the
/// shape's tables, 0 = none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    pub fill0: usize,
    pub fill1: usize,
    pub line: usize,
    /// Starts with a `Move`; coordinates in twips.
    pub segs: Vec<Seg>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub id: u16,
    /// `(xmin, xmax, ymin, ymax)` in twips.
    pub bounds: [i32; 4],
    pub fills: Vec<Fill>,
    pub lines: Vec<Line>,
    pub paths: Vec<Path>,
}

fn gradient(r: &mut Rd<'_>, alpha: bool, focal: bool) -> Option<(Vec<Stop>, f32)> {
    let head = r.u8()?;
    let n = head & 15;
    let mut stops = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let ratio = r.u8()?;
        let color = if alpha { r.rgba()? } else { r.rgb()? };
        stops.push(Stop { ratio, color });
    }
    let f = if focal { f32::from(r.i16()?) / 256.0 } else { 0.0 };
    Some((stops, f))
}

fn fill_style(r: &mut Rd<'_>, version: u8) -> Option<Fill> {
    let alpha = version >= 3;
    let kind = r.u8()?;
    Some(match kind {
        0x00 => Fill::Solid(if alpha { r.rgba()? } else { r.rgb()? }),
        0x10 => {
            let matrix = r.matrix()?;
            let (stops, _) = gradient(r, alpha, false)?;
            Fill::Linear { matrix, stops }
        }
        0x12 | 0x13 => {
            let matrix = r.matrix()?;
            let (stops, focal) = gradient(r, alpha, kind == 0x13)?;
            Fill::Radial { matrix, stops, focal }
        }
        0x40..=0x43 => {
            let id = r.u16()?;
            Fill::Bitmap { id, matrix: r.matrix()? }
        }
        _ => return None,
    })
}

fn count(r: &mut Rd<'_>, version: u8) -> Option<usize> {
    let n = r.u8()?;
    Some(if n == 0xff && version >= 2 { r.u16()? as usize } else { n as usize })
}

fn styles(r: &mut Rd<'_>, version: u8, shape: &mut Shape) -> Option<()> {
    for _ in 0..count(r, version)? {
        shape.fills.push(fill_style(r, version)?);
    }
    for _ in 0..count(r, version)? {
        let width = f32::from(r.u16()?);
        let fill = if version >= 4 {
            let f1 = r.u8()?;
            let f2 = r.u8()?;
            if (f1 >> 4) & 3 == 2 {
                r.u16()?; // miter limit
            }
            let _ = f2;
            if f1 & 0x08 != 0 { fill_style(r, version)? } else { Fill::Solid(r.rgba()?) }
        } else {
            Fill::Solid(if version >= 3 { r.rgba()? } else { r.rgb()? })
        };
        shape.lines.push(Line { width, fill });
    }
    Some(())
}

/// Parses the SHAPEWITHSTYLE records at `r` into `shape`.
fn records(r: &mut Rd<'_>, version: u8, shape: &mut Shape) -> Option<()> {
    styles(r, version, shape)?;
    let nb = r.u8()?;
    let (mut fill_bits, mut line_bits) = (u32::from(nb >> 4), u32::from(nb & 15));
    let (mut fill_base, mut line_base) = (0usize, 0usize);
    let mut b = Bits::new(r.d, r.p);
    let (mut x, mut y) = (0i32, 0i32);
    let mut cur = Path::default();
    let flush = |cur: &mut Path, shape: &mut Shape, x: i32, y: i32| {
        let next = Path { fill0: cur.fill0, fill1: cur.fill1, line: cur.line, segs: vec![Seg::Move(x as f32, y as f32)] };
        let done = std::mem::replace(cur, next);
        if done.segs.len() > 1 {
            shape.paths.push(done);
        }
    };
    cur.segs.push(Seg::Move(0.0, 0.0));
    loop {
        if b.flag()? {
            if b.flag()? {
                let n = b.u(4)? + 2;
                if b.flag()? {
                    x += b.s(n)?;
                    y += b.s(n)?;
                } else if b.flag()? {
                    y += b.s(n)?;
                } else {
                    x += b.s(n)?;
                }
                cur.segs.push(Seg::Line(x as f32, y as f32));
            } else {
                let n = b.u(4)? + 2;
                let cx = x + b.s(n)?;
                let cy = y + b.s(n)?;
                x = cx + b.s(n)?;
                y = cy + b.s(n)?;
                cur.segs.push(Seg::Quad(cx as f32, cy as f32, x as f32, y as f32));
            }
            continue;
        }
        let flags = b.u(5)?;
        if flags == 0 {
            flush(&mut cur, shape, x, y);
            r.p = b.byte();
            return Some(());
        }
        if flags & 1 != 0 {
            let n = b.u(5)?;
            x = b.s(n)?;
            y = b.s(n)?;
        }
        let pick = |v: u32, base: usize| if v == 0 { 0 } else { v as usize + base };
        let (mut f0, mut f1, mut ln) = (cur.fill0, cur.fill1, cur.line);
        if flags & 2 != 0 {
            f0 = pick(b.u(fill_bits)?, fill_base);
        }
        if flags & 4 != 0 {
            f1 = pick(b.u(fill_bits)?, fill_base);
        }
        if flags & 8 != 0 {
            ln = pick(b.u(line_bits)?, line_base);
        }
        flush(&mut cur, shape, x, y);
        (cur.fill0, cur.fill1, cur.line) = (f0, f1, ln);
        if flags & 16 != 0 && version >= 2 {
            let mut rr = Rd::new(r.d, b.align());
            fill_base = shape.fills.len();
            line_base = shape.lines.len();
            styles(&mut rr, version, shape)?;
            let nb = rr.u8()?;
            (fill_bits, line_bits) = (u32::from(nb >> 4), u32::from(nb & 15));
            b = Bits::new(r.d, rr.p);
            (cur.fill0, cur.fill1, cur.line) = (0, 0, 0);
        }
    }
}

/// A `DefineShape` (code 2), `2` (22), `3` (32) or `4` (83) tag body.
pub fn parse(code: u16, body: &[u8]) -> Option<Shape> {
    let version = match code {
        2 => 1,
        22 => 2,
        32 => 3,
        83 => 4,
        _ => return None,
    };
    let mut r = Rd::new(body, 0);
    let mut shape = Shape { id: r.u16()?, bounds: r.rect()?, ..Shape::default() };
    if version == 4 {
        r.rect()?; // edge bounds
        r.u8()?; // flags
    }
    records(&mut r, version, &mut shape)?;
    Some(shape)
}

/// The shape records of a glyph (`SHAPE`: no style tables) as one filled path.
pub fn glyph_paths(d: &[u8]) -> Option<Vec<Path>> {
    let mut shape = Shape { fills: vec![Fill::Solid([255; 4])], ..Shape::default() };
    let mut body = vec![0u8, 0u8]; // empty fill and line style arrays
    body.extend_from_slice(d);
    records(&mut Rd::new(&body, 0), 1, &mut shape)?;
    // Glyph outlines name fill style 1 on one side only; whichever.
    for p in &mut shape.paths {
        if p.fill0 == 0 && p.fill1 == 0 {
            p.fill1 = 1;
        }
    }
    Some(shape.paths)
}

#[cfg(test)]
mod tests {
    use super::super::swf_font::test_util::*;
    use super::*;

    #[test]
    fn a_definefont_square_reads_as_one_closed_path() {
        let paths = glyph_paths(&square_shape(400, false)).unwrap();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].fill0, 1);
        assert_eq!(paths[0].segs.len(), 5);
        assert_eq!(paths[0].segs[2], Seg::Line(400.0, 400.0));
    }

    #[test]
    fn a_shape3_with_a_solid_fill_and_a_gradient_parses() {
        // id, rect(nbits=5: 0..100 twips), fills: solid red, linear 2 stops; no lines.
        let mut body = vec![1, 0];
        let mut w = BitW::default();
        w.u(8, 5);
        for v in [0, 100, 0, 100] {
            w.s(v, 8);
        }
        body.extend(w.bytes);
        body.push(2); // fill count
        body.extend([0x00, 255, 0, 0, 255]);
        body.push(0x10);
        body.push(0); // identity matrix: no scale, no rotate, 0-bit translate
        body.extend([2, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255]);
        body.push(0); // line count
        let mut w = BitW::default();
        w.u(0x10, 8); // 1 fill bit, 0 line bits
        w.u(0, 1);
        w.u(0b00101, 5); // move + fill1
        w.u(8, 5);
        w.s(10, 8);
        w.s(10, 8);
        w.u(1, 1); // fill1 = 1
        for (dx, dy) in [(50, 0), (0, 50), (-50, 0), (0, -50)] {
            w.u(1, 1);
            w.u(1, 1);
            w.u(6, 4);
            w.u(1, 1);
            w.s(dx, 8);
            w.s(dy, 8);
        }
        w.u(0, 6);
        body.extend(w.bytes);
        let s = parse(32, &body).unwrap();
        assert_eq!(s.bounds, [0, 100, 0, 100]);
        assert_eq!(s.fills[0], Fill::Solid([255, 0, 0, 255]));
        assert!(matches!(&s.fills[1], Fill::Linear { stops, .. } if stops.len() == 2));
        assert_eq!(s.paths.len(), 1);
        assert_eq!((s.paths[0].fill0, s.paths[0].fill1), (0, 1));
        assert_eq!(s.paths[0].segs[0], Seg::Move(10.0, 10.0));
        assert_eq!(s.paths[0].segs[4], Seg::Line(10.0, 10.0));
    }
}
