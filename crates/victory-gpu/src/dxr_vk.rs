//! The title's ray-tracing build descriptions as Vulkan acceleration-structure
//! builds: step 1 of `docs/rt-plan.md`, CPU only. Nothing here touches a
//! device; a later step records what [`plan`] says with
//! `vkCmdBuildAccelerationStructuresKHR`.
//!
//! The title hands `XboxBvhBuilder.dll` standard D3D12 build inputs
//! ([`crate::dxr`] parses the bytes) with two console-only formats in them:
//!
//! - **vertex format 16** (DXGI `R32G32_FLOAT` by number) is the console's
//!   *quantised position*: 8 bytes a vertex, decoded with a 32-byte header that
//!   lies before the vertex buffer ([`decode_quantised`]). The host builds
//!   from `R32G32B32_SFLOAT` positions at a stride of 12 that a pass of ours
//!   writes first ([`VertexSource::Quantised`]);
//! - **index format 53** (DXGI `R16_TYPELESS` by number) is the console's
//!   *packed* index buffer: blocks of 16-bit indices addressed by a dword per
//!   triangle ([`decode_packed`]), decoded to `UINT16` triangles first
//!   ([`IndexSource::Packed`]). Bit 15 of the geometry's stride word swaps
//!   corners 0 and 2 of every packed triangle.
//!
//! Everything else maps one to one: D3D12 and Vulkan share the geometry,
//! build and instance flag bits, the 3x4 row-major transform, and the 64-byte
//! instance record (`VkAccelerationStructureInstanceKHR` is laid out as
//! `D3D12_RAYTRACING_INSTANCE_DESC`, `FRONT_COUNTERCLOCKWISE` is
//! `TRIANGLE_FLIP_FACING`), so a top level needs only its bottom levels'
//! addresses replaced ([`patch_instance`]).
//!
//! The formats, the decoders and the instance rule are ported from vodka
//! (<https://github.com/skuza-oss/vodka>, GPL-3.0 like this project):
//! `crates/larp-gpu/src/rt.rs` (`describe`, `component`, `vertex_bytes`, the
//! `DECODE`, `POSITIONS` and `INSTANCES` passes, `update_compatible`) and
//! `crates/larp-gpu/src/bvh.rs` (`packed_indices`).

use ash::vk;

use crate::dxr::{Geometry, Inputs};

/// D3D12's `PERFORM_UPDATE` build flag: Vulkan's update *mode*, not a flag.
const PERFORM_UPDATE: u32 = 0x20;
/// The D3D12 build flags (`ALLOW_UPDATE` .. `PERFORM_UPDATE`); the title sets
/// bits of its own above them.
const D3D12_BUILD_FLAGS: u32 = 0x3f;
/// Geometries one bottom level may have here (vodka's cap).
pub const MOST_GEOMETRIES: usize = 1 << 16;
/// Bytes of the quantised-position header before the vertex buffer.
pub const QUANTISED_HEADER: u64 = 32;
/// A coordinate's magnitude bits past 1e10: a quantised vertex that far out
/// is made a NaN, D3D12's (and Vulkan's) inactive triangle.
const FAR: u32 = 0x5015_02f9;

/// Why a description is not built (the title is told size 0 for it, its own
/// word for "no structure").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    VertexFormat(u32),
    IndexFormat(u32),
    /// A vertex stride that is not a multiple of the format's component.
    Stride,
    /// An AABB stride that is not a multiple of 8 (Vulkan's rule).
    AabbStride,
    TooManyGeometries,
    /// Triangles and AABBs in one bottom level (D3D12 and Vulkan refuse it).
    MixedGeometry,
    /// More than `u32::MAX` primitives.
    Count,
}

/// Where a triangle geometry's vertices come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexSource {
    /// Read in place from title memory, as the build's format.
    Direct,
    /// Format 16: decoded first into `R32G32B32_SFLOAT` at a stride of 12;
    /// `stride` is the title's.
    Quantised { stride: u64 },
}

/// Where a triangle geometry's indices come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexSource {
    None,
    /// Read in place (`UINT16` or `UINT32`).
    Direct,
    /// Format 53: decoded first into `UINT16` triangles.
    Packed { swap: bool },
}

/// One triangle geometry as Vulkan builds it. Addresses are title addresses:
/// the recorder maps them onto imports (or onto its decoded copies).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Triangles {
    pub flags: vk::GeometryFlagsKHR,
    pub vertex_format: vk::Format,
    pub vertex_stride: u64,
    /// `maxVertex`: the highest vertex index the build may read.
    pub max_vertex: u32,
    pub vertex_buffer: u64,
    pub vertex_source: VertexSource,
    /// The title bytes the vertices span (for a quantised one, with its header).
    pub vertex_bytes: u64,
    pub index_type: vk::IndexType,
    pub index_buffer: u64,
    pub index_source: IndexSource,
    /// The title's 3x4 transform (48 bytes; the recorder copies them at the
    /// call: the title writes a transform only when it makes the record).
    pub transform: Option<u64>,
    /// `primitiveCount` of the build range.
    pub primitives: u32,
}

/// One AABB geometry (`D3D12_RAYTRACING_GEOMETRY_AABBS_DESC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aabbs {
    pub flags: vk::GeometryFlagsKHR,
    pub data: u64,
    pub stride: u64,
    pub primitives: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryPlan {
    Triangles(Triangles),
    Aabbs(Aabbs),
}

impl GeometryPlan {
    pub fn primitives(&self) -> u32 {
        match self {
            Self::Triangles(t) => t.primitives,
            Self::Aabbs(a) => a.primitives,
        }
    }
}

/// How to treat `PREFER_FAST_TRACE` (vodka's `LARP_RT_FAST_TRACE`: forcing it
/// on bottom levels grew them ~1.47x on NVIDIA and overflowed the ranges the
/// title had sized from the prebuild).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastTrace {
    /// The title's flags as they are.
    AsAsked,
    /// Top levels prefer fast trace over fast build (vodka's default).
    TopLevels,
    /// Every level that is not updatable too.
    All,
}

/// What the device offers that changes a build's flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub fast_trace: FastTrace,
    /// `VK_KHR_ray_tracing_position_fetch`: bottom levels are built with
    /// `ALLOW_DATA_ACCESS`, so a ray query reads the hit triangle's vertices
    /// and no copy of positions is kept beside the structure.
    pub position_fetch: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { fast_trace: FastTrace::TopLevels, position_fetch: false }
    }
}

/// One structure of a build call, as Vulkan builds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildPlan {
    pub top: bool,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub mode: vk::BuildAccelerationStructureModeKHR,
    /// The title's D3D12 flags (its own bits dropped), for update checks.
    pub d3d12_flags: u32,
    /// Bottom level: its geometries, one build range each.
    pub geometries: Vec<GeometryPlan>,
    /// Top level: the instance count and the title address of the 64-byte
    /// records (Vulkan's `arrayOfPointers` false; an array of pointers is read
    /// by the caller into an array first).
    pub instances: u32,
    pub instance_descs: u64,
}

impl BuildPlan {
    /// Appends `pMaxPrimitiveCounts` / build-range `primitiveCount` into `out`
    /// without allocating a new `Vec` per structure.
    pub fn write_primitive_counts(&self, out: &mut Vec<u32>) {
        if self.top {
            out.push(self.instances);
        } else {
            out.extend(self.geometries.iter().map(GeometryPlan::primitives));
        }
    }

    /// `pMaxPrimitiveCounts` / the build ranges' `primitiveCount`, per geometry
    /// (a top level: one entry, its instances).
    pub fn primitive_counts(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(if self.top { 1 } else { self.geometries.len() });
        self.write_primitive_counts(&mut out);
        out
    }
}

/// A vertex format the build takes: (Vulkan format, component bytes, bytes
/// of one vertex read). Format 16 is the console's quantised position and is
/// answered as what it decodes to.
pub fn vertex_format(dxgi: u32) -> Option<(vk::Format, u64, u64)> {
    Some(match dxgi {
        6 => (vk::Format::R32G32B32_SFLOAT, 4, 12),
        16 => (vk::Format::R32G32B32_SFLOAT, 4, 12),
        10 => (vk::Format::R16G16B16A16_SFLOAT, 2, 8),
        34 => (vk::Format::R16G16_SFLOAT, 2, 4),
        13 => (vk::Format::R16G16B16A16_SNORM, 2, 8),
        37 => (vk::Format::R16G16_SNORM, 2, 4),
        11 => (vk::Format::R16G16B16A16_UNORM, 2, 8),
        35 => (vk::Format::R16G16_UNORM, 2, 4),
        24 => (vk::Format::A2B10G10R10_UNORM_PACK32, 4, 4),
        28 => (vk::Format::R8G8B8A8_UNORM, 1, 4),
        31 => (vk::Format::R8G8B8A8_SNORM, 1, 4),
        49 => (vk::Format::R8G8_UNORM, 1, 2),
        51 => (vk::Format::R8G8_SNORM, 1, 2),
        _ => return None,
    })
}

/// Whether Vulkan *requires* the build to take `format` (the spec's
/// mandatory `ACCELERATION_STRUCTURE_VERTEX_BUFFER` list); any other must be
/// asked of the device first, or decoded to `R32G32B32_SFLOAT` by a pass.
pub fn vertex_format_required(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32B32_SFLOAT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16_SNORM
            | vk::Format::R16G16B16A16_SNORM
    )
}

/// Parses `VICTORY_DXR_BUILD_FAST_V2` (`1|on|true`, trimmed ASCII case-insensitive).
pub fn parse_build_fast_v2(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Process-wide cached `VICTORY_DXR_BUILD_FAST_V2` state (`0` = unset, `1` = off, `2` = on).
static BUILD_FAST_V2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether dynamic acceleration structures prefer fast builds over fast traces
/// (`VICTORY_DXR_BUILD_FAST_V2=1`, default OFF). Runtime-only; no shader cache key change.
#[inline]
pub fn build_fast_v2() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match BUILD_FAST_V2.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_build_fast_v2(),
    }
}

#[cold]
fn init_build_fast_v2() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = parse_build_fast_v2(std::env::var("VICTORY_DXR_BUILD_FAST_V2").ok().as_deref());
    BUILD_FAST_V2.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            "VICTORY_DXR_BUILD_FAST_V2=1 enabled: dynamic TLAS/BLAS prefer PREFER_FAST_BUILD \
             instead of forcing PREFER_FAST_TRACE"
        );
    }
    on
}

/// Pure form of [`build_flags`] parameterized by `fast_v2` for unit tests.
///
/// When `fast_v2` is enabled under [`FastTrace::TopLevels`], dynamic structures
/// (any TLAS carrying `ALLOW_UPDATE` or `PREFER_FAST_BUILD`, and any BLAS
/// carrying `ALLOW_UPDATE`) prefer `PREFER_FAST_BUILD` instead of forcing
/// `PREFER_FAST_TRACE`, while static structures keep their existing flags.
pub fn build_flags_with(
    flags: u32,
    top: bool,
    options: &Options,
    fast_v2: bool,
) -> (vk::BuildAccelerationStructureFlagsKHR, vk::BuildAccelerationStructureModeKHR) {
    type F = vk::BuildAccelerationStructureFlagsKHR;
    let d3d = flags & D3D12_BUILD_FLAGS;
    // ALLOW_UPDATE 1, ALLOW_COMPACTION 2, PREFER_FAST_TRACE 4,
    // PREFER_FAST_BUILD 8, MINIMIZE_MEMORY 0x10: the same bits in Vulkan.
    let mut out = F::from_raw(d3d & 0x1f);
    let allow_update = d3d & 1 != 0;
    let asked_fast_build = d3d & 8 != 0;
    if fast_v2 && options.fast_trace == FastTrace::TopLevels && (allow_update || (top && asked_fast_build)) {
        out = (out & !F::PREFER_FAST_TRACE) | F::PREFER_FAST_BUILD;
    } else {
        let promote = match options.fast_trace {
            FastTrace::AsAsked => false,
            FastTrace::TopLevels => top,
            FastTrace::All => top || !allow_update,
        };
        if promote {
            out = (out & !F::PREFER_FAST_BUILD) | F::PREFER_FAST_TRACE;
        }
    }
    if !top && options.position_fetch {
        out |= F::ALLOW_DATA_ACCESS;
    }
    let mode = if d3d & PERFORM_UPDATE != 0 {
        vk::BuildAccelerationStructureModeKHR::UPDATE
    } else {
        vk::BuildAccelerationStructureModeKHR::BUILD
    };
    (out, mode)
}

/// The build flags and mode of D3D12 `flags` (the title's bits above the
/// D3D12 ones dropped).
pub fn build_flags(
    flags: u32,
    top: bool,
    options: &Options,
) -> (vk::BuildAccelerationStructureFlagsKHR, vk::BuildAccelerationStructureModeKHR) {
    build_flags_with(flags, top, options, build_fast_v2())
}

fn primitives(count: u64) -> Result<u32, Refusal> {
    u32::try_from(count).map_err(|_| Refusal::Count)
}

/// One geometry description in Vulkan's terms.
pub fn geometry(g: &Geometry) -> Result<GeometryPlan, Refusal> {
    match *g {
        Geometry::Triangles {
            flags,
            transform,
            index_format,
            vertex_format: format,
            indices,
            vertices,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } => {
            let (vk_format, component, read) = vertex_format(format).ok_or(Refusal::VertexFormat(format))?;
            // The console's stride is the low 15 bits; bit 15 is the packed
            // buffer's corner swap.
            let stride = vertex_stride & 0x7fff;
            let swap = vertex_stride & 0x8000 != 0;
            if vertices > 0 && !stride.is_multiple_of(component) {
                return Err(Refusal::Stride);
            }
            let quantised = format == 16;
            let span = if vertices > 0 { u64::from(vertices - 1) * stride + if quantised { 8 } else { read } } else { 0 };
            let (vertex_source, vertex_stride, vertex_bytes) = if quantised {
                (VertexSource::Quantised { stride }, 12, span + QUANTISED_HEADER)
            } else {
                (VertexSource::Direct, stride, span)
            };
            let (index_type, index_source, count) = match index_format {
                0 => (vk::IndexType::NONE_KHR, IndexSource::None, vertices),
                57 => (vk::IndexType::UINT16, IndexSource::Direct, indices),
                42 => (vk::IndexType::UINT32, IndexSource::Direct, indices),
                53 => (vk::IndexType::UINT16, IndexSource::Packed { swap }, indices),
                other => return Err(Refusal::IndexFormat(other)),
            };
            Ok(GeometryPlan::Triangles(Triangles {
                flags: vk::GeometryFlagsKHR::from_raw(flags & 3),
                vertex_format: vk_format,
                vertex_stride,
                max_vertex: vertices.saturating_sub(1),
                vertex_buffer,
                vertex_source,
                vertex_bytes,
                index_type,
                index_buffer: if index_format == 0 { 0 } else { index_buffer },
                index_source,
                transform: (transform != 0).then_some(transform),
                primitives: count / 3,
            }))
        }
        Geometry::Boxes { flags, count, boxes, stride } => {
            if !stride.is_multiple_of(8) {
                return Err(Refusal::AabbStride);
            }
            Ok(GeometryPlan::Aabbs(Aabbs {
                flags: vk::GeometryFlagsKHR::from_raw(flags & 3),
                data: boxes,
                stride,
                primitives: primitives(count)?,
            }))
        }
    }
}

/// The Vulkan build of one structure: `inputs` and, for a bottom level, its
/// geometry descriptions (read by [`crate::dxr`], in order).
pub fn plan(inputs: &Inputs, geometries: &[Geometry], options: &Options) -> Result<BuildPlan, Refusal> {
    let (flags, mode) = build_flags(inputs.flags, inputs.top, options);
    let mut out = BuildPlan {
        top: inputs.top,
        flags,
        mode,
        d3d12_flags: inputs.flags & D3D12_BUILD_FLAGS,
        geometries: Vec::new(),
        instances: 0,
        instance_descs: 0,
    };
    if inputs.top {
        out.instances = inputs.count;
        out.instance_descs = if inputs.count > 0 { inputs.descs } else { 0 };
        return Ok(out);
    }
    if geometries.len() > MOST_GEOMETRIES {
        return Err(Refusal::TooManyGeometries);
    }
    out.geometries = geometries.iter().map(geometry).collect::<Result<_, _>>()?;
    let boxes = out.geometries.iter().filter(|g| matches!(g, GeometryPlan::Aabbs(_))).count();
    if boxes != 0 && boxes != out.geometries.len() {
        return Err(Refusal::MixedGeometry);
    }
    Ok(out)
}

/// Whether `next` may update the structure `prev` built in place (Vulkan:
/// the source was built with `ALLOW_UPDATE` and the update's geometry,
/// formats, counts and flags are the build's); else the recorder builds it in
/// full. Compaction is left out of the comparison: an update drops it (vodka:
/// NVIDIA hung on post-build queries of updates) and keeps the source's.
pub fn update_compatible(prev: &BuildPlan, next: &BuildPlan) -> bool {
    let mask = !(PERFORM_UPDATE | 2);
    let same_geometry = prev.geometries.len() == next.geometries.len()
        && prev.geometries.iter().zip(&next.geometries).all(|(a, b)| match (a, b) {
            (GeometryPlan::Triangles(a), GeometryPlan::Triangles(b)) => {
                a.flags == b.flags
                    && a.vertex_format == b.vertex_format
                    && a.max_vertex == b.max_vertex
                    && a.index_type == b.index_type
                    && a.primitives == b.primitives
                    && a.transform.is_some() == b.transform.is_some()
            }
            (GeometryPlan::Aabbs(a), GeometryPlan::Aabbs(b)) => a.flags == b.flags && a.primitives == b.primitives,
            _ => false,
        });
    prev.top == next.top
        && prev.d3d12_flags & 1 != 0
        && prev.d3d12_flags & mask == next.d3d12_flags & mask
        && prev.instances == next.instances
        && same_geometry
}

pub use victory_vulkan::accel_passes::{Instance, patch_instance};

/// One quantised vertex (dwords `d0`, `d1`) with its geometry's header (8
/// dwords: offset xyz, mode, scale xyz, unused): the components are
/// a = d0 31:8, b = d1 15:0 << 8 | d0 7:0, c = d1 31:16, scaled and offset,
/// then ordered by the mode (0: c b a, 1: b c a, else a b c). A coordinate
/// that is not finite or lies past 1e10 makes the vertex a NaN (inactive).
pub fn decode_quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f32; 3] {
    let q = [d0 >> 8, ((d1 & 0xffff) << 8) | (d0 & 0xff), d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|i| q[i] as f32 * f32::from_bits(header[4 + i]) + f32::from_bits(header[i]));
    let o = match header[3] {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    };
    if o.iter().any(|c| c.to_bits() & 0x7fff_ffff > FAR) {
        return [f32::NAN; 3];
    }
    o
}

fn dword(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The bytes of a packed index buffer from its first 12 bytes and its block
/// records (`blocks` x 16 bytes after them): how much title memory a decode
/// reads. Header dword 0 bits 16:0 count the block records, dword 1 the
/// triangle dwords; a block's base index is record dword 0 bit 14 << 16 |
/// dword 1 bits 15:0, and a corner reaches 127 indices past it.
pub fn packed_index_bytes(head: &[u8]) -> Option<u64> {
    let blocks = u64::from(dword(head, 0)? & 0x1_ffff);
    let words = u64::from(dword(head, 4)?);
    let indices = 12 + 16 * blocks + 4 * words;
    let mut furthest = 0u64;
    let b_count = blocks as usize;
    let block_bytes = b_count.checked_mul(16)?;
    let body = head.get(12..12usize.checked_add(block_bytes)?)?;
    if b_count >= 32 && victory_blood::dxr_fast::enabled() {
        furthest = victory_blood::dxr_fast::packed_index_max_base(body, b_count)?;
    } else {
        for b in 0..b_count {
            let (x, y) = (dword(body, 16 * b)?, dword(body, 16 * b + 4)?);
            furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xffff)));
        }
    }
    // vodka's slack: 127 corners of 2 bytes, rounded up, and a dword.
    Some(indices + 2 * furthest + 256 + 4)
}

/// A packed index buffer's first `triangles` triangles as 16-bit indices, as
/// the console's builder reads them: a dword per triangle (corners in bits
/// 6:0, 13:7, 20:14, block in 31:21) after the block records, the indices
/// after the triangle dwords. A triangle that is not there, names a block or
/// an index past the buffer, or an index past `vertices`, is 0 0 0 (a
/// degenerate one, which the build skips).
pub fn decode_packed(ib: &[u8], triangles: u32, swap: bool, vertices: u32) -> Vec<[u16; 3]> {
    let blocks = dword(ib, 0).map_or(0, |d| d & 0x1_ffff) as usize;
    let words = dword(ib, 4).unwrap_or(0) as usize;
    let first = 12 + 16 * blocks;
    let at = first + 4 * words;
    let index = |o: usize| ib.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let corners = |t: usize| -> Option<[u16; 3]> {
        if t >= words || vertices == 0 {
            return None;
        }
        let tri = dword(ib, first + 4 * t)?;
        let block = (tri >> 21) as usize;
        if block >= blocks {
            return None;
        }
        let (x, y) = (dword(ib, 12 + 16 * block)?, dword(ib, 16 + 16 * block)?);
        let base = (((x >> 14) & 1) << 16 | (y & 0xffff)) as usize;
        let mut c = [tri & 0x7f, (tri >> 7) & 0x7f, (tri >> 14) & 0x7f];
        if swap {
            c.swap(0, 2);
        }
        let v = c.map(|c| index(at + 2 * (base + c as usize)));
        let v = [v[0]?, v[1]?, v[2]?];
        v.iter().all(|&i| u32::from(i) < vertices).then_some(v)
    };
    (0..triangles as usize).map(|t| corners(t).unwrap_or([0; 3])).collect()
}

#[cfg(test)]
#[path = "dxr_vk_tests.rs"]
mod tests;

#[cfg(test)]
mod fast_v2_tests {
    use super::*;

    type F = vk::BuildAccelerationStructureFlagsKHR;

    #[test]
    fn parse_build_fast_v2_switch() {
        assert!(!build_fast_v2(), "default OFF");
        for on in ["1", "on", "ON", "true", " True "] {
            assert!(parse_build_fast_v2(Some(on)), "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("yes")] {
            assert!(!parse_build_fast_v2(off), "{off:?}");
        }
    }

    #[test]
    fn fast_v2_prefers_fast_build_only_for_dynamic_structures() {
        let top = Options::default();
        // Legacy (fast_v2 = false): TLAS always promoted to PREFER_FAST_TRACE.
        assert_eq!(build_flags_with(0x1 | 0x8, true, &top, false).0, F::ALLOW_UPDATE | F::PREFER_FAST_TRACE);
        assert_eq!(build_flags_with(0x1 | 0x4, false, &top, false).0, F::ALLOW_UPDATE | F::PREFER_FAST_TRACE);

        // fast_v2 = true: dynamic TLAS (ALLOW_UPDATE or PREFER_FAST_BUILD) keeps PREFER_FAST_BUILD.
        assert_eq!(build_flags_with(0x1 | 0x4, true, &top, true).0, F::ALLOW_UPDATE | F::PREFER_FAST_BUILD);
        assert_eq!(build_flags_with(0x8, true, &top, true).0, F::PREFER_FAST_BUILD);
        // Static TLAS (neither ALLOW_UPDATE nor PREFER_FAST_BUILD) keeps PREFER_FAST_TRACE.
        assert_eq!(build_flags_with(0x4, true, &top, true).0, F::PREFER_FAST_TRACE);
        assert_eq!(build_flags_with(0x0, true, &top, true).0, F::PREFER_FAST_TRACE);
        // Dynamic BLAS (ALLOW_UPDATE) switches PREFER_FAST_TRACE -> PREFER_FAST_BUILD.
        assert_eq!(build_flags_with(0x1 | 0x4, false, &top, true).0, F::ALLOW_UPDATE | F::PREFER_FAST_BUILD);
        // Static BLAS is untouched.
        assert_eq!(build_flags_with(0x4, false, &top, true).0, F::PREFER_FAST_TRACE);
        assert_eq!(build_flags_with(0x2, false, &top, true).0, F::ALLOW_COMPACTION);
        // `AsAsked` and `All` policies stay untouched even with fast_v2 = true.
        let as_asked = Options { fast_trace: FastTrace::AsAsked, position_fetch: false };
        assert_eq!(build_flags_with(0x1 | 0x4, true, &as_asked, true).0, F::ALLOW_UPDATE | F::PREFER_FAST_TRACE);
    }
}
