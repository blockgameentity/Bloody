//! Bit and byte readers for SWF records, plus the matrix, colour and colour
//! transform records every display tag shares.

/// MSB-first bit reader over a byte slice.
pub struct Bits<'a> {
    pub d: &'a [u8],
    pub pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(d: &'a [u8], byte: usize) -> Self {
        Self { d, pos: byte * 8 }
    }
    pub fn u(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.d.get(self.pos / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(v)
    }
    pub fn s(&mut self, n: u32) -> Option<i32> {
        if n == 0 {
            return Some(0);
        }
        let v = self.u(n)?;
        let shift = 32 - n;
        Some(((v << shift) as i32) >> shift)
    }
    pub fn flag(&mut self) -> Option<bool> {
        self.u(1).map(|v| v == 1)
    }
    /// Skips to the next byte boundary; returns the byte offset.
    pub fn align(&mut self) -> usize {
        self.pos = self.pos.div_ceil(8) * 8;
        self.pos / 8
    }
    pub fn byte(&self) -> usize {
        self.pos.div_ceil(8)
    }
}

/// Little-endian byte reader.
pub struct Rd<'a> {
    pub d: &'a [u8],
    pub p: usize,
}

impl<'a> Rd<'a> {
    pub fn new(d: &'a [u8], p: usize) -> Self {
        Self { d, p }
    }
    pub fn u8(&mut self) -> Option<u8> {
        let v = *self.d.get(self.p)?;
        self.p += 1;
        Some(v)
    }
    pub fn u16(&mut self) -> Option<u16> {
        Some(u16::from(self.u8()?) | u16::from(self.u8()?) << 8)
    }
    pub fn i16(&mut self) -> Option<i16> {
        self.u16().map(|v| v as i16)
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from(self.u16()?) | u32::from(self.u16()?) << 16)
    }
    /// A NUL-terminated string.
    pub fn cstr(&mut self) -> Option<String> {
        let rest = self.d.get(self.p..)?;
        let n = rest.iter().position(|&b| b == 0)?;
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.p += n + 1;
        Some(s)
    }
    pub fn rgb(&mut self) -> Option<[u8; 4]> {
        Some([self.u8()?, self.u8()?, self.u8()?, 255])
    }
    pub fn rgba(&mut self) -> Option<[u8; 4]> {
        Some([self.u8()?, self.u8()?, self.u8()?, self.u8()?])
    }
    /// A bit-packed record read with `f`, then byte-aligned.
    pub fn bits<T>(&mut self, f: impl FnOnce(&mut Bits<'a>) -> Option<T>) -> Option<T> {
        let mut b = Bits::new(self.d, self.p);
        let v = f(&mut b)?;
        self.p = b.byte();
        Some(v)
    }
    /// A `RECT`, in twips: `(xmin, xmax, ymin, ymax)`.
    pub fn rect(&mut self) -> Option<[i32; 4]> {
        self.bits(|b| {
            let n = b.u(5)?;
            Some([b.s(n)?, b.s(n)?, b.s(n)?, b.s(n)?])
        })
    }
    pub fn matrix(&mut self) -> Option<Matrix> {
        self.bits(read_matrix)
    }
    pub fn cxform(&mut self, alpha: bool) -> Option<Cxform> {
        self.bits(|b| read_cxform(b, alpha))
    }
}

/// A 2D affine transform `x' = a*x + c*y + tx`, `y' = b*x + d*y + ty` (twips).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Default for Matrix {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Matrix {
    pub const IDENTITY: Self = Self { a: 1.0, b: 0.0, c: 0.0, d: 1.0, tx: 0.0, ty: 0.0 };

    pub fn scale(s: f32) -> Self {
        Self { a: s, d: s, ..Self::IDENTITY }
    }

    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.c * y + self.tx, self.b * x + self.d * y + self.ty)
    }

    /// `self` after `inner`: points go through `inner` first.
    pub fn then(&self, inner: &Self) -> Self {
        Self {
            a: self.a * inner.a + self.c * inner.b,
            b: self.b * inner.a + self.d * inner.b,
            c: self.a * inner.c + self.c * inner.d,
            d: self.b * inner.c + self.d * inner.d,
            tx: self.a * inner.tx + self.c * inner.ty + self.tx,
            ty: self.b * inner.tx + self.d * inner.ty + self.ty,
        }
    }

    pub fn invert(&self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-12 {
            return None;
        }
        let (a, b, c, d) = (self.d / det, -self.b / det, -self.c / det, self.a / det);
        Some(Self { a, b, c, d, tx: -(a * self.tx + c * self.ty), ty: -(b * self.tx + d * self.ty) })
    }
}

fn read_matrix(b: &mut Bits<'_>) -> Option<Matrix> {
    let mut m = Matrix::IDENTITY;
    let fixed = |v: i32| v as f32 / 65536.0;
    if b.flag()? {
        let n = b.u(5)?;
        m.a = fixed(b.s(n)?);
        m.d = fixed(b.s(n)?);
    }
    if b.flag()? {
        let n = b.u(5)?;
        m.b = fixed(b.s(n)?);
        m.c = fixed(b.s(n)?);
    }
    let n = b.u(5)?;
    m.tx = b.s(n)? as f32;
    m.ty = b.s(n)? as f32;
    Some(m)
}

/// A colour transform: `out = in * mul + add`, channels 0..1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cxform {
    pub mul: [f32; 4],
    pub add: [f32; 4],
}

impl Default for Cxform {
    fn default() -> Self {
        Self { mul: [1.0; 4], add: [0.0; 4] }
    }
}

impl Cxform {
    /// `self` applied after `inner`.
    pub fn then(&self, inner: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..4 {
            out.mul[i] = inner.mul[i] * self.mul[i];
            out.add[i] = inner.add[i] * self.mul[i] + self.add[i];
        }
        out
    }

    pub fn apply(&self, c: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|i| (c[i] * self.mul[i] + self.add[i]).clamp(0.0, 1.0))
    }
}

fn read_cxform(b: &mut Bits<'_>, alpha: bool) -> Option<Cxform> {
    let has_add = b.flag()?;
    let has_mul = b.flag()?;
    let n = b.u(4)?;
    let k = if alpha { 4 } else { 3 };
    let mut cx = Cxform::default();
    if has_mul {
        for slot in cx.mul.iter_mut().take(k) {
            *slot = b.s(n)? as f32 / 256.0;
        }
    }
    if has_add {
        for slot in cx.add.iter_mut().take(k) {
            *slot = b.s(n)? as f32 / 255.0;
        }
    }
    Some(cx)
}

/// Every tag of a tag stream: `(code, body)`, stopping at `End`.
pub fn tags(d: &[u8], mut p: usize) -> Vec<(u16, &[u8])> {
    let mut out = Vec::new();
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
        if code == 0 {
            break;
        }
        out.push((code, body));
    }
    out
}

/// Offset of the first tag of an uncompressed movie (after the header and frame rect).
pub fn first_tag(d: &[u8]) -> Option<usize> {
    if d.len() < 14 || !matches!(&d[..3], b"FWS" | b"GFX") {
        return None;
    }
    let nbits = (d[8] >> 3) as usize;
    Some(8 + (5 + 4 * nbits).div_ceil(8) + 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrices_compose_and_invert() {
        let s = Matrix { a: 2.0, d: 3.0, tx: 10.0, ..Matrix::IDENTITY };
        let t = Matrix { tx: 5.0, ty: -1.0, ..Matrix::IDENTITY };
        let st = s.then(&t);
        assert_eq!(st.apply(1.0, 1.0), s.apply(6.0, 0.0));
        let inv = st.invert().unwrap();
        let (x, y) = inv.apply(st.apply(3.0, 4.0).0, st.apply(3.0, 4.0).1);
        assert!((x - 3.0).abs() < 1e-4 && (y - 4.0).abs() < 1e-4);
    }

    #[test]
    fn cxform_chains_multiply_then_add() {
        let inner = Cxform { mul: [0.5; 4], add: [0.1, 0.0, 0.0, 0.0] };
        let outer = Cxform { mul: [2.0, 1.0, 1.0, 1.0], add: [0.0; 4] };
        let c = outer.then(&inner).apply([1.0, 1.0, 1.0, 1.0]);
        assert!((c[0] - 1.0).abs() < 1e-6 && (c[1] - 0.5).abs() < 1e-6);
    }
}
