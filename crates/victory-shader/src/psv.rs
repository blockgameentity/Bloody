//! The `PSV0` part: pipeline state validation data.
//!
//! The layout is DirectXShaderCompiler's `DxilPipelineStateValidation.h`
//! (the Xbox containers use it unchanged, version 3 = 52-byte runtime info):
//!
//! ```text
//! u32 runtime-info size (24 v0, 36 v1, 48 v2, 52 v3), then that many bytes:
//!   +0   16 B stage union (VS: output position present; PS: depth-out,
//!        sample-frequency; GS/MS: counts)
//!   +16  u32 min wave lanes, u32 max wave lanes
//!   +24  (v1) u8 stage (0 PS, 1 VS, 2 GS, 3 HS, 4 DS, 5 CS, 6 LIB, 7 MS,
//!        8 AS), u8 uses view id, u16 max vertex count / patch vectors,
//!        u8 input elements, u8 output elements, u8 patch elements,
//!        u8 input vectors, u8 output vectors[4]
//!   +36  (v2) u32 threads x, y, z
//!   +48  (v3) u32 entry name (string table offset)
//! u32 resource count; if non-zero u32 binding size (16 v0, 24 v2), then each:
//!   u32 type, space, lower bound, upper bound, (v2) kind, flags
//! u32 string table size, the table; u32 semantic index table length, the
//!   table (u32 each)
//! (v1) u32 signature element size (16); input, output, patch-constant rows:
//!   u32 name (string table), u32 indexes (index table), u8 rows, u8 start
//!   row, u8 cols | start col << 4 | allocated << 6, u8 semantic kind,
//!   u8 component type, u8 interpolation, u8 dynamic mask | stream << 4, u8 pad
//! ```
//!
//! The view-id and input-to-output dependency tables after the rows are not
//! read.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::u32_at;

/// A PSV resource class (`PSVResourceType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsvResourceType {
    Invalid,
    Sampler,
    Cbv,
    SrvTyped,
    SrvRaw,
    SrvStructured,
    UavTyped,
    UavRaw,
    UavStructured,
    UavStructuredWithCounter,
}

impl PsvResourceType {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Sampler,
            2 => Self::Cbv,
            3 => Self::SrvTyped,
            4 => Self::SrvRaw,
            5 => Self::SrvStructured,
            6 => Self::UavTyped,
            7 => Self::UavRaw,
            8 => Self::UavStructured,
            9 => Self::UavStructuredWithCounter,
            _ => Self::Invalid,
        }
    }

    pub fn is_uav(self) -> bool {
        matches!(
            self,
            Self::UavTyped | Self::UavRaw | Self::UavStructured | Self::UavStructuredWithCounter
        )
    }
}

/// A resource's dimension (`DXIL::ResourceKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResKind {
    Invalid,
    Texture1D,
    Texture2D,
    Texture2DMS,
    Texture3D,
    TextureCube,
    Texture1DArray,
    Texture2DArray,
    Texture2DMSArray,
    TextureCubeArray,
    TypedBuffer,
    RawBuffer,
    StructuredBuffer,
    CBuffer,
    Sampler,
    TBuffer,
    RtAccelerationStructure,
    FeedbackTexture2D,
    FeedbackTexture2DArray,
    StructuredBufferWithCounter,
    SamplerComparison,
}

impl ResKind {
    fn from_raw(v: u32) -> Self {
        use ResKind::*;
        const ALL: [ResKind; 21] = [
            Invalid,
            Texture1D,
            Texture2D,
            Texture2DMS,
            Texture3D,
            TextureCube,
            Texture1DArray,
            Texture2DArray,
            Texture2DMSArray,
            TextureCubeArray,
            TypedBuffer,
            RawBuffer,
            StructuredBuffer,
            CBuffer,
            Sampler,
            TBuffer,
            RtAccelerationStructure,
            FeedbackTexture2D,
            FeedbackTexture2DArray,
            StructuredBufferWithCounter,
            SamplerComparison,
        ];
        ALL.get(v as usize).copied().unwrap_or(Invalid)
    }

    pub fn is_texture(self) -> bool {
        use ResKind::*;
        matches!(
            self,
            Texture1D
                | Texture2D
                | Texture2DMS
                | Texture3D
                | TextureCube
                | Texture1DArray
                | Texture2DArray
                | Texture2DMSArray
                | TextureCubeArray
                | FeedbackTexture2D
                | FeedbackTexture2DArray
        )
    }
}

/// One bound resource range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsvResource {
    pub ty: PsvResourceType,
    pub space: u32,
    pub lower: u32,
    /// `u32::MAX` for an unbounded range.
    pub upper: u32,
    pub kind: ResKind,
    pub flags: u32,
}

/// A signature row's component type (`PSVComponentType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsvComponent {
    Invalid,
    U32,
    I32,
    F32,
    U16,
    I16,
    F16,
    U64,
    I64,
    F64,
}

impl PsvComponent {
    fn from_raw(v: u8) -> Self {
        use PsvComponent::*;
        [Invalid, U32, I32, F32, U16, I16, F16, U64, I64, F64]
            .get(v as usize)
            .copied()
            .unwrap_or(Invalid)
    }

    pub fn is_integer(self) -> bool {
        use PsvComponent::*;
        matches!(self, U32 | I32 | U16 | I16 | U64 | I64)
    }
}

/// An interpolation mode (`DXIL::InterpolationMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsvInterp {
    Undefined,
    /// `nointerpolation`: flat.
    Constant,
    Linear,
    LinearCentroid,
    LinearSample,
    LinearNoperspective,
    LinearNoperspectiveCentroid,
    LinearNoperspectiveSample,
    Other(u8),
}

impl PsvInterp {
    fn from_raw(v: u8) -> Self {
        match v {
            0 => Self::Undefined,
            1 => Self::Constant,
            2 => Self::Linear,
            3 => Self::LinearCentroid,
            4 => Self::LinearSample,
            5 => Self::LinearNoperspective,
            6 => Self::LinearNoperspectiveCentroid,
            7 => Self::LinearNoperspectiveSample,
            o => Self::Other(o),
        }
    }
}

/// One signature row of the PSV.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsvElement {
    pub name: String,
    pub semantic_index: u32,
    pub rows: u8,
    pub start_row: u8,
    pub cols: u8,
    pub start_col: u8,
    pub allocated: bool,
    /// `DXIL::SemanticKind` (0 arbitrary, 1 vertex id, 2 instance id,
    /// 3 position, ...).
    pub semantic_kind: u8,
    pub component: PsvComponent,
    pub interp: PsvInterp,
    pub dynamic_mask: u8,
    pub stream: u8,
}

/// The parsed `PSV0` part.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Psv {
    pub version_size: u32,
    pub min_wave: u32,
    pub max_wave: u32,
    pub stage: u8,
    pub uses_view_id: bool,
    pub input_vectors: u8,
    pub output_vectors: [u8; 4],
    pub threads: [u32; 3],
    pub entry: String,
    pub resources: Vec<PsvResource>,
    pub inputs: Vec<PsvElement>,
    pub outputs: Vec<PsvElement>,
    pub patch_or_primitive: Vec<PsvElement>,
}

fn byte(d: &[u8], at: usize) -> Result<u8, ShaderError> {
    d.get(at).copied().ok_or(Malformed("truncated PSV0"))
}

/// The elements whose rows include register `row`.
fn covering(list: &[PsvElement], row: u32) -> impl Iterator<Item = &PsvElement> {
    list.iter().filter(move |e| {
        let start = u32::from(e.start_row);
        start <= row && row < start + u32::from(e.rows.max(1))
    })
}

fn string_at(table: &[u8], at: u32) -> Result<String, ShaderError> {
    let tail = table.get(at as usize..).ok_or(Malformed("PSV0 string out of bounds"))?;
    let end = tail.iter().position(|&b| b == 0).ok_or(Malformed("PSV0 string unterminated"))?;
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

impl Psv {
    /// The input row that covers register `row`.
    pub fn input_at(&self, row: u32) -> Option<&PsvElement> {
        covering(&self.inputs, row).next()
    }

    /// Every input row that covers register `row` (packed rows share one).
    pub fn inputs_at(&self, row: u32) -> impl Iterator<Item = &PsvElement> {
        covering(&self.inputs, row)
    }

    /// Every output row that covers register `row`.
    pub fn outputs_at(&self, row: u32) -> impl Iterator<Item = &PsvElement> {
        covering(&self.outputs, row)
    }

    /// The output row that covers register `row`.
    pub fn output_at(&self, row: u32) -> Option<&PsvElement> {
        covering(&self.outputs, row).next()
    }

    /// Whether this part describes a program of hardware stage `stage`
    /// (`PSVShaderKind`: 0 pixel, 1 vertex, 5 compute, 7 mesh).
    pub fn is_stage(&self, stage: crate::native::HwStage) -> bool {
        use crate::native::HwStage::*;
        match stage {
            Ps => self.stage == 0,
            Vs => self.stage == 1,
            Cs => self.stage == 5,
            Ms => self.stage == 7,
            _ => false,
        }
    }

    pub fn parse(d: &[u8]) -> Result<Self, ShaderError> {
        let info = u32_at(d, 0)? as usize;
        if !matches!(info, 24 | 36 | 48 | 52) || d.len() < 4 + info {
            return Err(Malformed("unknown PSV0 runtime info size"));
        }
        let r = &d[4..4 + info];
        let mut p = Psv {
            version_size: info as u32,
            min_wave: u32_at(r, 16)?,
            max_wave: u32_at(r, 20)?,
            ..Psv::default()
        };
        let (mut n_in, mut n_out, mut n_pc) = (0, 0, 0);
        if info >= 36 {
            p.stage = byte(r, 24)?;
            p.uses_view_id = byte(r, 25)? != 0;
            n_in = byte(r, 28)? as usize;
            n_out = byte(r, 29)? as usize;
            n_pc = byte(r, 30)? as usize;
            p.input_vectors = byte(r, 31)?;
            for (i, ov) in p.output_vectors.iter_mut().enumerate() {
                *ov = byte(r, 32 + i)?;
            }
        }
        if info >= 48 {
            p.threads = [u32_at(r, 36)?, u32_at(r, 40)?, u32_at(r, 44)?];
        }
        let entry_at = if info >= 52 { u32_at(r, 48)? } else { 0 };
        let mut at = 4 + info;
        let count = u32_at(d, at)? as usize;
        at += 4;
        let mut raw = Vec::new();
        if count > 0 {
            let size = u32_at(d, at)? as usize;
            at += 4;
            if !matches!(size, 16 | 24) || count > 100_000 {
                return Err(Malformed("unknown PSV0 resource size"));
            }
            for _ in 0..count {
                let g = |o: usize| u32_at(d, at + o);
                let (kind, flags) = if size >= 24 { (g(16)?, g(20)?) } else { (0, 0) };
                raw.push(PsvResource {
                    ty: PsvResourceType::from_raw(g(0)?),
                    space: g(4)?,
                    lower: g(8)?,
                    upper: g(12)?,
                    kind: ResKind::from_raw(kind),
                    flags,
                });
                at += size;
            }
        }
        p.resources = raw;
        let strings_len = u32_at(d, at)? as usize;
        at += 4;
        let strings = d.get(at..at + strings_len).ok_or(Malformed("PSV0 string table"))?;
        at += strings_len;
        let index_len = u32_at(d, at)? as usize;
        at += 4;
        let index_bytes = d.get(at..at + 4 * index_len).ok_or(Malformed("PSV0 index table"))?;
        at += 4 * index_len;
        p.entry = string_at(strings, entry_at)?;
        if info >= 36 && n_in + n_out + n_pc > 0 {
            let esize = u32_at(d, at)? as usize;
            at += 4;
            if esize < 16 {
                return Err(Malformed("PSV0 signature element size"));
            }
            let mut read = |n: usize| -> Result<Vec<PsvElement>, ShaderError> {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    let row = d.get(at..at + esize).ok_or(Malformed("PSV0 signature rows"))?;
                    at += esize;
                    let name = string_at(strings, u32_at(row, 0)?)?;
                    let idx_at = u32_at(row, 4)? as usize;
                    let semantic_index = index_bytes
                        .get(4 * idx_at..4 * idx_at + 4)
                        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
                    let cols = byte(row, 10)?;
                    v.push(PsvElement {
                        name,
                        semantic_index,
                        rows: byte(row, 8)?,
                        start_row: byte(row, 9)?,
                        cols: cols & 0xf,
                        start_col: (cols >> 4) & 3,
                        allocated: cols & 0x40 != 0,
                        semantic_kind: byte(row, 11)?,
                        component: PsvComponent::from_raw(byte(row, 12)?),
                        interp: PsvInterp::from_raw(byte(row, 13)?),
                        dynamic_mask: byte(row, 14)? & 0xf,
                        stream: (byte(row, 14)? >> 4) & 3,
                    });
                }
                Ok(v)
            };
            p.inputs = read(n_in)?;
            p.outputs = read(n_out)?;
            p.patch_or_primitive = read(n_pc)?;
        }
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `PSV0` of `VS_AlphaTransmissionFullScreenTri` from `shaders.rpf`.
    const VS: [u8; 204] = [
        0x34, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff,
        0xff, 0xff, 1, 0, 0, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xa,
        0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0, 0, b'T', b'E', b'X', b'C', b'O', b'O', b'R', b'D', 0,
        b'V', b'S', b'_', b'A', b'l', b'p', b'h', b'a', b'T', b'r', b'a', b'n', b's', b'm', b'i',
        b's', b's', b'i', b'o', b'n', b'F', b'u', b'l', b'l', b'S', b'c', b'r', b'e', b'e', b'n',
        b'T', b'r', b'i', b'_', b'4', b'f', b'1', b'6', b'b', b'f', b'6', b'c', b'_', b'W', b'r',
        b'a', b'p', b'p', b'e', b'd', 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 0x41, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0x44, 3, 3, 4, 0,
        0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0x42, 0, 3, 2, 0, 0, 0x33, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
    ];

    #[test]
    fn reads_vertex_shader() {
        let p = Psv::parse(&VS).unwrap();
        assert_eq!((p.version_size, p.stage), (52, 1));
        assert_eq!(p.entry, "VS_AlphaTransmissionFullScreenTri_4f16bf6c_Wrapped");
        assert_eq!((p.inputs.len(), p.outputs.len()), (1, 2));
        assert_eq!(p.output_vectors[0], 2);
        let id = &p.inputs[0];
        assert_eq!((id.semantic_kind, id.component), (1, PsvComponent::U32));
        assert!(id.component.is_integer() && id.allocated && id.cols == 1);
        let tc = &p.outputs[1];
        assert_eq!(tc.name, "TEXCOORD");
        assert_eq!((tc.component, tc.interp, tc.cols, tc.start_row), (PsvComponent::F32, PsvInterp::Linear, 2, 1));
        assert!(p.resources.is_empty());
    }

    /// `PSV0` of `PS_SmhLocalShadow` from `shaders.rpf`: three resources, a
    /// position, a float row and an unsigned `nointerpolation` row.
    const PS: [u8; 276] = [
        0x34, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
        0x03, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00,
        0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xf4, 0x01, 0x00, 0x00, 0xf4, 0x01, 0x00, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x47, 0x00, 0x00, 0x00, 0x47, 0x00, 0x00, 0x00,
        0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x38, 0x00, 0x00, 0x00, 0x00, 0x54, 0x45, 0x58,
        0x43, 0x4f, 0x4f, 0x52, 0x44, 0x00, 0x54, 0x45, 0x58, 0x43, 0x4f, 0x4f, 0x52, 0x44, 0x00, 0x50,
        0x53, 0x5f, 0x53, 0x6d, 0x68, 0x4c, 0x6f, 0x63, 0x61, 0x6c, 0x53, 0x68, 0x61, 0x64, 0x6f, 0x77,
        0x5f, 0x35, 0x63, 0x31, 0x62, 0x63, 0x38, 0x39, 0x30, 0x5f, 0x57, 0x72, 0x61, 0x70, 0x70, 0x65,
        0x64, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
        0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x44, 0x03,
        0x03, 0x04, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x43, 0x00,
        0x03, 0x02, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x02, 0x41, 0x00,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x11,
        0x03, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn reads_pixel_shader_with_resources_and_flat_integer() {
        let p = Psv::parse(&PS).unwrap();
        assert_eq!(p.stage, 0);
        assert!(p.is_stage(crate::native::HwStage::Ps) && !p.is_stage(crate::native::HwStage::Vs));
        let r: Vec<_> = p.resources.iter().map(|r| (r.ty, r.space, r.lower, r.upper, r.kind)).collect();
        assert_eq!(
            r,
            [
                (PsvResourceType::Cbv, 1, 18, 18, ResKind::CBuffer),
                (PsvResourceType::Cbv, 0, 500, 500, ResKind::CBuffer),
                (PsvResourceType::SrvStructured, 0, 71, 71, ResKind::StructuredBuffer),
            ]
        );
        assert_eq!(p.inputs.len(), 3);
        assert_eq!((p.inputs[0].semantic_kind, p.inputs[0].interp), (3, PsvInterp::LinearSample));
        let flat = p.input_at(2).unwrap();
        assert_eq!((flat.name.as_str(), flat.semantic_index), ("TEXCOORD", 7));
        assert_eq!((flat.component, flat.interp), (PsvComponent::U32, PsvInterp::Constant));
        assert_eq!(p.inputs_at(1).count(), 1);
        assert!(p.input_at(3).is_none());
        // `SV_Depth`: the output signature's only row.
        assert_eq!((p.outputs.len(), p.outputs[0].semantic_kind), (1, 17));
    }

    #[test]
    fn refuses_garbage() {
        assert!(Psv::parse(&VS[..60]).is_err());
        assert!(Psv::parse(&[7, 0, 0, 0, 0]).is_err());
    }
}
