//! SWF/GFx `DefineFont`/`DefineFont2`/`DefineFont3` reader: glyph outlines, advances, kerning.
//!
//! Input is an uncompressed movie (`FWS`/`GFX`); `CWS`/`CFX` are inflated first. Shapes
//! are the SWF `SHAPE` record stream (move, line, quadratic curve), coordinates in the
//! font's EM square: 1024 units for `DefineFont`/`DefineFont2`, 20480 for `DefineFont3`.

use std::collections::BTreeMap;

/// One outline segment, in EM units, y down (SWF convention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seg {
    Move(f32, f32),
    Line(f32, f32),
    Quad(f32, f32, f32, f32),
}

#[derive(Clone, Debug, Default)]
pub struct Glyph {
    pub code: u16,
    pub segs: Vec<Seg>,
    /// Advance in EM units (0 when the font has no layout block).
    pub advance: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Font {
    pub name: String,
    pub bold: bool,
    pub italic: bool,
    /// EM square size in the units of `Glyph::segs`.
    pub em: f32,
    pub ascent: f32,
    pub descent: f32,
    pub leading: f32,
    pub glyphs: BTreeMap<u16, Glyph>,
    /// Glyph codes in file order (static text names glyphs by this index).
    pub codes: Vec<u16>,
    pub kerning: BTreeMap<(u16, u16), f32>,
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn new(d: &'a [u8], byte: usize) -> Self {
        Self { d, pos: byte * 8 }
    }
    fn u(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.d.get(self.pos / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(v)
    }
    fn s(&mut self, n: u32) -> Option<i32> {
        if n == 0 {
            return Some(0);
        }
        let v = self.u(n)?;
        let shift = 32 - n;
        Some(((v << shift) as i32) >> shift)
    }
}

fn parse_shape(d: &[u8]) -> Option<Vec<Seg>> {
    let mut b = Bits::new(d, 0);
    let fill_bits = b.u(4)?;
    let line_bits = b.u(4)?;
    let (mut x, mut y) = (0i32, 0i32);
    let mut out = Vec::new();
    loop {
        if b.u(1)? == 1 {
            if b.u(1)? == 1 {
                let n = b.u(4)? + 2;
                if b.u(1)? == 1 {
                    x += b.s(n)?;
                    y += b.s(n)?;
                } else if b.u(1)? == 1 {
                    y += b.s(n)?;
                } else {
                    x += b.s(n)?;
                }
                out.push(Seg::Line(x as f32, y as f32));
            } else {
                let n = b.u(4)? + 2;
                let cx = x + b.s(n)?;
                let cy = y + b.s(n)?;
                x = cx + b.s(n)?;
                y = cy + b.s(n)?;
                out.push(Seg::Quad(cx as f32, cy as f32, x as f32, y as f32));
            }
        } else {
            let flags = b.u(5)?;
            if flags == 0 {
                return Some(out);
            }
            if flags & 1 != 0 {
                let n = b.u(5)?;
                x = b.s(n)?;
                y = b.s(n)?;
                out.push(Seg::Move(x as f32, y as f32));
            }
            if flags & 2 != 0 {
                b.u(fill_bits)?;
            }
            if flags & 4 != 0 {
                b.u(fill_bits)?;
            }
            if flags & 8 != 0 {
                b.u(line_bits)?;
            }
            if flags & 16 != 0 {
                return Some(out); // new styles never occur in glyph shapes
            }
        }
    }
}

struct Rd<'a> {
    d: &'a [u8],
    p: usize,
}

impl Rd<'_> {
    fn u8(&mut self) -> Option<u8> {
        let v = *self.d.get(self.p)?;
        self.p += 1;
        Some(v)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from(self.u8()?) | u16::from(self.u8()?) << 8)
    }
    fn i16(&mut self) -> Option<i16> {
        self.u16().map(|v| v as i16)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from(self.u16()?) | u32::from(self.u16()?) << 16)
    }
}

fn parse_font2(body: &[u8], v3: bool) -> Option<Font> {
    let mut r = Rd { d: body, p: 2 };
    let flags = r.u8()?;
    r.u8()?; // language
    let nlen = r.u8()? as usize;
    let name = String::from_utf8_lossy(body.get(r.p..r.p + nlen)?)
        .trim_end_matches('\0')
        .to_string();
    r.p += nlen;
    let n = r.u16()? as usize;
    let (wide_off, wide_codes, layout) = (flags & 8 != 0, flags & 4 != 0, flags & 0x80 != 0);
    let table = r.p;
    let mut offs = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        offs.push(if wide_off {
            r.u32()?
        } else {
            u32::from(r.u16()?)
        } as usize);
    }
    let mut shapes = Vec::with_capacity(n);
    for i in 0..n {
        let s = body.get(table + offs[i]..table + offs[i + 1].max(offs[i]))?;
        shapes.push(parse_shape(s).unwrap_or_default());
    }
    r.p = table + offs[n];
    let mut codes = Vec::with_capacity(n);
    for _ in 0..n {
        codes.push(if wide_codes {
            r.u16()?
        } else {
            u16::from(r.u8()?)
        });
    }
    let mut font = Font {
        name,
        bold: flags & 1 != 0,
        italic: flags & 2 != 0,
        em: if v3 { 20480.0 } else { 1024.0 },
        ..Font::default()
    };
    let mut advances = vec![0.0f32; n];
    if layout {
        font.ascent = f32::from(r.i16()?);
        font.descent = f32::from(r.i16()?);
        font.leading = f32::from(r.i16()?);
        for a in &mut advances {
            *a = f32::from(r.i16()?);
        }
        for _ in 0..n {
            // bounds RECT
            let nb = (body.get(r.p)? >> 3) as usize;
            r.p += (5 + 4 * nb).div_ceil(8);
        }
        if let Some(k) = r.u16() {
            for _ in 0..k {
                let (a, b) = if wide_codes {
                    (r.u16()?, r.u16()?)
                } else {
                    (u16::from(r.u8()?), u16::from(r.u8()?))
                };
                let adj = f32::from(r.i16()?);
                font.kerning.insert((a, b), adj);
            }
        }
    }
    font.codes = codes.clone();
    for (i, shape) in shapes.into_iter().enumerate() {
        font.glyphs.insert(
            codes[i],
            Glyph {
                code: codes[i],
                segs: shape,
                advance: advances[i],
            },
        );
    }
    Some(font)
}

/// Every `DefineFont2`/`DefineFont3` of an uncompressed movie (DefineFont1 shapes have no
/// codes of their own and are skipped).
pub fn parse_movie(d: &[u8]) -> Vec<Font> {
    let mut out = Vec::new();
    if d.len() < 14 || !matches!(&d[..3], b"FWS" | b"GFX") {
        return out;
    }
    let nbits = (d[8] >> 3) as usize;
    let mut p = 8 + (5 + 4 * nbits).div_ceil(8) + 4;
    while p + 2 <= d.len() {
        let hd = u16::from_le_bytes([d[p], d[p + 1]]);
        let (code, mut l) = (hd >> 6, (hd & 63) as usize);
        p += 2;
        if l == 63 {
            let Some(b) = d.get(p..p + 4) else { break };
            l = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            p += 4;
        }
        let Some(body) = d.get(p..p + l) else { break };
        p += l;
        match code {
            48 | 75 => out.extend(parse_font2(body, code == 75)),
            0 => break,
            _ => {}
        }
    }
    out
}

/// Inflates `CWS`/`CFX` into an `FWS`/`GFX` image; plain movies are returned as they are.
pub fn plain_movie(d: &[u8]) -> Option<Vec<u8>> {
    match d.get(..3)? {
        b"FWS" | b"GFX" => Some(d.to_vec()),
        b"CWS" | b"CFX" => {
            let len = u32::from_le_bytes(d.get(4..8)?.try_into().ok()?) as usize;
            if len > 64 << 20 {
                return None;
            }
            let mut out = vec![0u8; len];
            out[..8].copy_from_slice(&d[..8]);
            let gfx = d[1] == b'F';
            out[..3].copy_from_slice(if gfx { b"GFX" } else { b"FWS" });
            let mut inf = zlib_rs::Inflate::new(true, 15);
            inf.decompress(&d[8..], &mut out[8..], zlib_rs::InflateFlush::Finish)
                .ok()?;
            Some(out)
        }
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    /// Writes bits MSB first.
    #[derive(Default)]
    pub struct BitW {
        pub bytes: Vec<u8>,
        n: usize,
    }
    impl BitW {
        pub fn u(&mut self, v: u32, bits: u32) {
            for i in (0..bits).rev() {
                if self.n % 8 == 0 {
                    self.bytes.push(0);
                }
                let bit = ((v >> i) & 1) as u8;
                *self.bytes.last_mut().unwrap() |= bit << (7 - self.n % 8);
                self.n += 1;
            }
        }
        pub fn s(&mut self, v: i32, bits: u32) {
            self.u((v as u32) & ((1u64 << bits) - 1) as u32, bits);
        }
    }

    /// A square (move, 3 lines, close) of side `side` plus one curved bump, EM 1024 style.
    pub fn square_shape(side: i32, curve: bool) -> Vec<u8> {
        let mut w = BitW::default();
        w.u(1, 4); // fill bits
        w.u(0, 4);
        w.u(0, 1);
        w.u(0b00011, 5); // move + fillstyle0
        w.u(12, 5);
        w.s(0, 12);
        w.s(0, 12);
        w.u(1, 1); // fill style 0 = 1
        let line = |w: &mut BitW, dx: i32, dy: i32| {
            w.u(1, 1);
            w.u(1, 1);
            w.u(10, 4); // 12 bits
            w.u(1, 1); // general
            w.s(dx, 12);
            w.s(dy, 12);
        };
        line(&mut w, side, 0);
        if curve {
            w.u(1, 1);
            w.u(0, 1);
            w.u(10, 4);
            w.s(0, 12);
            w.s(side / 2, 12);
            w.s(0, 12);
            w.s(side / 2, 12);
        } else {
            line(&mut w, 0, side);
        }
        line(&mut w, -side, 0);
        line(&mut w, 0, -side);
        w.u(0, 1);
        w.u(0, 5);
        w.bytes
    }

    /// A DefineFont2 tag body with glyphs 'A' (square) and 'B' (curved), layout + kerning.
    pub fn font2_body() -> Vec<u8> {
        let shapes = [square_shape(400, false), square_shape(400, true)];
        let mut b = vec![7, 0]; // font id
        b.push(0x80 | 0x04 | 0x08); // layout, wide codes, wide offsets
        b.push(0);
        let name = b"TestSans";
        b.push(name.len() as u8);
        b.extend_from_slice(name);
        b.extend_from_slice(&2u16.to_le_bytes());
        let table = 2 * 4 + 4;
        let mut off = table as u32;
        for s in &shapes {
            b.extend_from_slice(&off.to_le_bytes());
            off += s.len() as u32;
        }
        b.extend_from_slice(&off.to_le_bytes()); // code table offset
        for s in &shapes {
            b.extend_from_slice(s);
        }
        for c in [65u16, 66] {
            b.extend_from_slice(&c.to_le_bytes());
        }
        for v in [800i16, 200, 100] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for a in [500i16, 520] {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for _ in 0..2 {
            b.push(0); // empty RECT
        }
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&65u16.to_le_bytes());
        b.extend_from_slice(&66u16.to_le_bytes());
        b.extend_from_slice(&(-40i16).to_le_bytes());
        b
    }

    pub fn movie_with(body: &[u8], code: u16) -> Vec<u8> {
        let mut v = b"GFX\x09".to_vec();
        v.extend_from_slice(&[0; 4]);
        v.extend_from_slice(&[0x00, 0, 12, 1, 0]);
        v.extend_from_slice(&((code << 6) | 63).to_le_bytes());
        v.extend_from_slice(&(body.len() as u32).to_le_bytes());
        v.extend_from_slice(body);
        v.extend_from_slice(&[0, 0]);
        let n = v.len() as u32;
        v[4..8].copy_from_slice(&n.to_le_bytes());
        v
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;

    #[test]
    fn parses_a_synthetic_definefont2() {
        let movie = movie_with(&font2_body(), 48);
        let fonts = parse_movie(&movie);
        assert_eq!(fonts.len(), 1);
        let f = &fonts[0];
        assert_eq!(f.name, "TestSans");
        assert_eq!((f.em, f.ascent, f.descent), (1024.0, 800.0, 200.0));
        assert_eq!(f.glyphs[&65].advance, 500.0);
        assert_eq!(f.glyphs[&66].advance, 520.0);
        assert_eq!(f.kerning[&(65, 66)], -40.0);
        assert_eq!(
            f.glyphs[&65].segs,
            vec![
                Seg::Move(0.0, 0.0),
                Seg::Line(400.0, 0.0),
                Seg::Line(400.0, 400.0),
                Seg::Line(0.0, 400.0),
                Seg::Line(0.0, 0.0)
            ]
        );
        assert!(matches!(
            f.glyphs[&66].segs[2],
            Seg::Quad(400.0, 200.0, 400.0, 400.0)
        ));
    }

    #[test]
    fn definefont3_uses_the_larger_em_and_garbage_is_empty() {
        let fonts = parse_movie(&movie_with(&font2_body(), 75));
        assert_eq!(fonts[0].em, 20480.0);
        assert!(parse_movie(b"not a movie at all").is_empty());
        let mut cut = movie_with(&font2_body(), 48);
        cut.truncate(40);
        let _ = parse_movie(&cut);
    }
}
