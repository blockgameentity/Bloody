//! The `ISG1` / `OSG1` / `PSG1` parts: a shader's input, output and
//! per-primitive signatures, as the DXBC container lists them.
//!
//! ```text
//! u32 element count, u32 offset of the first element (8)
//! element (32 B, the `SG1` shape with a stream): u32 stream, u32 name offset,
//!   u32 semantic index, u32 system value, u32 component type (1 uint,
//!   2 sint, 3 float), u32 register, u8 mask, u8 never-writes/always-reads,
//!   u16 pad, u32 minimum precision
//! names: NUL-terminated strings; offsets are from the start of the part
//! ```
//!
//! The older `ISGN`/`OSGN` shape (24 B, no stream or precision) is read too.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::u32_at;

/// A signature component type (`D3D_REGISTER_COMPONENT_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SigType {
    Unknown,
    Uint,
    Sint,
    Float,
}

impl SigType {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Uint,
            2 => Self::Sint,
            3 => Self::Float,
            _ => Self::Unknown,
        }
    }

    /// An integer type: not interpolated, not a float.
    pub fn is_integer(self) -> bool {
        matches!(self, Self::Uint | Self::Sint)
    }
}

/// One signature row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigElement {
    pub stream: u32,
    pub name: String,
    pub index: u32,
    /// `D3D_NAME`: 0 for an ordinary semantic, 1 position, 2 clip distance,
    /// 3 cull distance, 4 render target array index, 5 viewport array index,
    /// 6 vertex id, 7 primitive id, 8 instance id, 9 is front face,
    /// 10 sample index, 11-16 tessellation factors, 17 barycentrics,
    /// 18 shading rate, 19 cull primitive; target 64, depth 65 ...
    pub system_value: u32,
    pub ty: SigType,
    pub register: u32,
    /// Bit k = channel k is part of the row.
    pub mask: u8,
    /// For an input: channels the shader always reads; for an output: the
    /// channels it never writes (`NeverWrites_AlwaysReads`).
    pub rw_mask: u8,
    pub min_precision: u32,
}

impl SigElement {
    pub fn channels(&self) -> u32 {
        self.mask.count_ones()
    }
}

/// A parsed signature part.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Signature {
    pub elements: Vec<SigElement>,
}

impl Signature {
    /// Parse a signature part. `with_stream` is true for `ISG1`/`OSG1`/`PSG1`
    /// (32 B rows) and false for `ISGN`/`OSGN`/`PSGN` (24 B rows).
    pub fn parse(data: &[u8], with_stream: bool) -> Result<Self, ShaderError> {
        let count = u32_at(data, 0)? as usize;
        let first = u32_at(data, 4)? as usize;
        if count > 4096 {
            return Err(Malformed("implausible signature size"));
        }
        let size = if with_stream { 32 } else { 24 };
        let mut elements = Vec::with_capacity(count);
        for i in 0..count {
            let mut f = first + i * size;
            let mut next = || {
                let v = u32_at(data, f);
                f += 4;
                v
            };
            let stream = if with_stream { next()? } else { 0 };
            let name_at = next()? as usize;
            let index = next()?;
            let system_value = next()?;
            let ty = SigType::from_raw(next()?);
            let register = next()?;
            let masks = next()?;
            let min_precision = if with_stream { next()? } else { 0 };
            let tail = data.get(name_at..).ok_or(Malformed("signature name out of bounds"))?;
            let end = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or(Malformed("unterminated signature name"))?;
            elements.push(SigElement {
                stream,
                name: String::from_utf8_lossy(&tail[..end]).into_owned(),
                index,
                system_value,
                ty,
                register,
                mask: masks as u8,
                rw_mask: (masks >> 8) as u8,
                min_precision,
            });
        }
        Ok(Signature { elements })
    }

    /// The elements at a register (packed rows share one).
    pub fn at_register(&self, register: u32) -> impl Iterator<Item = &SigElement> {
        self.elements.iter().filter(move |e| e.register == register)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `ISG1` of a vertex shader reading `SV_VertexID` (from the archive).
    pub(crate) const ISG1_VERTEX_ID: [u8; 52] = [
        1, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0x28, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, b'S', b'V', b'_', b'V', b'e', b'r', b't', b'e', b'x',
        b'I', b'D', 0,
    ];

    #[test]
    fn reads_vertex_id() {
        let s = Signature::parse(&ISG1_VERTEX_ID, true).unwrap();
        assert_eq!(s.elements.len(), 1);
        let e = &s.elements[0];
        assert_eq!(e.name, "SV_VertexID");
        assert_eq!((e.system_value, e.ty, e.register, e.mask), (6, SigType::Uint, 0, 1));
        assert!(e.ty.is_integer());
    }

    #[test]
    fn refuses_truncated() {
        assert!(Signature::parse(&ISG1_VERTEX_ID[..30], true).is_err());
        assert!(Signature::parse(&[1, 0, 0, 0], true).is_err());
    }
}
