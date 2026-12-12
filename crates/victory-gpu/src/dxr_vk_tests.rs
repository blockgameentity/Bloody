use super::*;
use crate::dxr::{ELEMENT_BYTES, Element, GEOMETRY_DESC_BYTES};

type F = vk::BuildAccelerationStructureFlagsKHR;

fn tris(index_format: u32, vertex_format: u32, indices: u32, vertices: u32, stride: u64) -> Geometry {
    Geometry::Triangles {
        flags: 1,
        transform: 0,
        index_format,
        vertex_format,
        indices,
        vertices,
        index_buffer: 0x2_0000_1000,
        vertex_buffer: 0x2_0000_8000,
        vertex_stride: stride,
    }
}

fn bottom(flags: u32, count: u32) -> Inputs {
    Inputs { top: false, flags, count, pointers: false, descs: 0x2_0000_0000 }
}

fn triangles_of(g: GeometryPlan) -> Triangles {
    match g {
        GeometryPlan::Triangles(t) => t,
        GeometryPlan::Aabbs(_) => panic!("not triangles"),
    }
}

#[test]
fn every_vertex_format_the_title_builds_from_has_a_vulkan_one() {
    for (dxgi, vk_format, component, read) in [
        (6, vk::Format::R32G32B32_SFLOAT, 4, 12),
        (10, vk::Format::R16G16B16A16_SFLOAT, 2, 8),
        (34, vk::Format::R16G16_SFLOAT, 2, 4),
        (13, vk::Format::R16G16B16A16_SNORM, 2, 8),
        (37, vk::Format::R16G16_SNORM, 2, 4),
        (11, vk::Format::R16G16B16A16_UNORM, 2, 8),
        (35, vk::Format::R16G16_UNORM, 2, 4),
        (24, vk::Format::A2B10G10R10_UNORM_PACK32, 4, 4),
        (28, vk::Format::R8G8B8A8_UNORM, 1, 4),
        (31, vk::Format::R8G8B8A8_SNORM, 1, 4),
        (49, vk::Format::R8G8_UNORM, 1, 2),
        (51, vk::Format::R8G8_SNORM, 1, 2),
    ] {
        assert_eq!(vertex_format(dxgi), Some((vk_format, component, read)), "DXGI {dxgi}");
    }
    // The quantised position is answered as what it decodes to.
    assert_eq!(vertex_format(16), Some((vk::Format::R32G32B32_SFLOAT, 4, 12)));
    assert_eq!(vertex_format(2), None);
    // What Vulkan must take and what a device may refuse.
    assert!(vertex_format_required(vk::Format::R32G32B32_SFLOAT));
    assert!(vertex_format_required(vk::Format::R16G16_SNORM));
    assert!(!vertex_format_required(vk::Format::R16G16B16A16_UNORM));
    assert!(!vertex_format_required(vk::Format::R8G8B8A8_UNORM));
}

#[test]
fn build_flags_are_the_d3d12_bits_and_an_update_is_a_mode() {
    let asked = Options { fast_trace: FastTrace::AsAsked, position_fetch: false };
    // Title bits above 0x3f are dropped; the five flags pass as they are.
    let (flags, mode) = build_flags(0x1f | 0x100, false, &asked);
    assert_eq!(flags, F::ALLOW_UPDATE | F::ALLOW_COMPACTION | F::PREFER_FAST_TRACE | F::PREFER_FAST_BUILD | F::LOW_MEMORY);
    assert_eq!(mode, vk::BuildAccelerationStructureModeKHR::BUILD);
    let (flags, mode) = build_flags(0x21, false, &asked);
    assert_eq!(flags, F::ALLOW_UPDATE);
    assert_eq!(mode, vk::BuildAccelerationStructureModeKHR::UPDATE);
}

#[test]
fn fast_trace_is_promoted_as_the_policy_says() {
    let top = Options::default();
    // Top levels: fast build becomes fast trace; bottom levels stay.
    assert_eq!(build_flags(0x8, true, &top).0, F::PREFER_FAST_TRACE);
    assert_eq!(build_flags(0x8, false, &top).0, F::PREFER_FAST_BUILD);
    let all = Options { fast_trace: FastTrace::All, position_fetch: false };
    assert_eq!(build_flags(0x8, false, &all).0, F::PREFER_FAST_TRACE);
    // An updatable bottom level keeps fast build (it is refitted every frame).
    assert_eq!(build_flags(0x9, false, &all).0, F::ALLOW_UPDATE | F::PREFER_FAST_BUILD);
}

#[test]
fn position_fetch_marks_bottom_levels_only() {
    let fetch = Options { fast_trace: FastTrace::AsAsked, position_fetch: true };
    assert_eq!(build_flags(0, false, &fetch).0, F::ALLOW_DATA_ACCESS);
    assert_eq!(build_flags(0, true, &fetch).0, F::empty());
}

#[test]
fn indexed_triangles_read_in_place() {
    let t = triangles_of(geometry(&tris(57, 6, 300, 120, 16)).unwrap());
    assert_eq!(t.vertex_format, vk::Format::R32G32B32_SFLOAT);
    assert_eq!((t.vertex_stride, t.max_vertex, t.primitives), (16, 119, 100));
    assert_eq!(t.vertex_bytes, 119 * 16 + 12);
    assert_eq!((t.index_type, t.index_source), (vk::IndexType::UINT16, IndexSource::Direct));
    assert_eq!((t.vertex_source, t.index_buffer, t.transform), (VertexSource::Direct, 0x2_0000_1000, None));
    assert_eq!(t.flags, vk::GeometryFlagsKHR::OPAQUE);
    let t = triangles_of(geometry(&tris(42, 6, 9, 4, 12)).unwrap());
    assert_eq!((t.index_type, t.primitives), (vk::IndexType::UINT32, 3));
}

#[test]
fn unindexed_triangles_count_vertices() {
    let t = triangles_of(geometry(&tris(0, 34, 0, 10, 4)).unwrap());
    assert_eq!((t.index_type, t.index_source, t.index_buffer), (vk::IndexType::NONE_KHR, IndexSource::None, 0));
    assert_eq!((t.primitives, t.max_vertex), (3, 9));
}

#[test]
fn the_console_formats_are_decoded_first() {
    // Format 53 with stride bit 15: packed, corners swapped, stride's low 15 bits.
    let t = triangles_of(geometry(&tris(53, 6, 30, 20, 0x8000 | 12)).unwrap());
    assert_eq!((t.index_type, t.index_source), (vk::IndexType::UINT16, IndexSource::Packed { swap: true }));
    assert_eq!((t.vertex_stride, t.primitives), (12, 10));
    // Format 16: R32G32B32 at 12 from a pass, the title's stride and header kept for it.
    let t = triangles_of(geometry(&tris(57, 16, 6, 4, 8)).unwrap());
    assert_eq!(t.vertex_format, vk::Format::R32G32B32_SFLOAT);
    assert_eq!((t.vertex_stride, t.vertex_source), (12, VertexSource::Quantised { stride: 8 }));
    assert_eq!(t.vertex_bytes, 3 * 8 + 8 + QUANTISED_HEADER);
}

#[test]
fn transforms_and_flags_are_kept() {
    let g = Geometry::Triangles {
        flags: 0x6,
        transform: 0x2_0000_0040,
        index_format: 57,
        vertex_format: 6,
        indices: 3,
        vertices: 3,
        index_buffer: 1,
        vertex_buffer: 2,
        vertex_stride: 12,
    };
    let t = triangles_of(geometry(&g).unwrap());
    assert_eq!(t.transform, Some(0x2_0000_0040));
    assert_eq!(t.flags, vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION);
}

#[test]
fn what_vulkan_cannot_build_is_refused() {
    assert_eq!(geometry(&tris(57, 2, 3, 3, 16)), Err(Refusal::VertexFormat(2)));
    assert_eq!(geometry(&tris(41, 6, 3, 3, 12)), Err(Refusal::IndexFormat(41)));
    assert_eq!(geometry(&tris(57, 6, 3, 3, 14)), Err(Refusal::Stride));
    let boxes = |stride| Geometry::Boxes { flags: 0, count: 4, boxes: 0x1000, stride };
    assert_eq!(geometry(&boxes(20)), Err(Refusal::AabbStride));
    let GeometryPlan::Aabbs(a) = geometry(&boxes(32)).unwrap() else { panic!() };
    assert_eq!((a.primitives, a.stride, a.data), (4, 32, 0x1000));
    let mixed = [tris(57, 6, 3, 3, 12), boxes(24)];
    assert_eq!(plan(&bottom(0, 2), &mixed, &Options::default()), Err(Refusal::MixedGeometry));
}

#[test]
fn a_top_level_is_its_instances() {
    let inputs = Inputs { top: true, flags: 0x4, count: 7, pointers: false, descs: 0x3_0000_0000 };
    let p = plan(&inputs, &[], &Options::default()).unwrap();
    assert_eq!((p.instances, p.instance_descs, p.primitive_counts()), (7, 0x3_0000_0000, vec![7]));
    assert!(p.geometries.is_empty());
    let empty = Inputs { count: 0, ..inputs };
    assert_eq!(plan(&empty, &[], &Options::default()).unwrap().instance_descs, 0);
}

#[test]
fn updates_need_the_same_shape() {
    let o = Options::default();
    let g = [tris(57, 6, 30, 20, 12), tris(0, 6, 0, 9, 12)];
    let built = plan(&bottom(0x1 | 0x2, 2), &g, &o).unwrap();
    assert_eq!(built.primitive_counts(), vec![10, 3]);
    let update = plan(&bottom(0x1 | 0x20, 2), &g, &o).unwrap();
    assert_eq!(update.mode, vk::BuildAccelerationStructureModeKHR::UPDATE);
    assert!(update_compatible(&built, &update), "compaction and the update bit are not compared");
    let fewer = plan(&bottom(0x21, 2), &[tris(57, 6, 27, 20, 12), g[1]], &o).unwrap();
    assert!(!update_compatible(&built, &fewer));
    let fixed = plan(&bottom(0x2, 2), &g, &o).unwrap();
    assert!(!update_compatible(&fixed, &update), "a structure built without ALLOW_UPDATE");
}

fn instance(id: u32, mask: u8, contribution: u32, flags: u8, blas: u64) -> [u8; 64] {
    let mut r = [0u8; 64];
    for (i, f) in [1.0f32, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0].iter().enumerate() {
        r[4 * i..4 * i + 4].copy_from_slice(&f.to_le_bytes());
    }
    r[48..52].copy_from_slice(&(id | u32::from(mask) << 24).to_le_bytes());
    r[52..56].copy_from_slice(&(contribution | u32::from(flags) << 24).to_le_bytes());
    r[56..64].copy_from_slice(&blas.to_le_bytes());
    r
}

#[test]
fn instances_name_host_structures() {
    let host = |title: u64| (title == 0x5_0000_0100).then_some(0xdead_0000_0100u64);
    let mut r = instance(0x12_3456, 0xd5, 0x42, 0xc0 | 0x5, 0x5_0000_0100);
    assert_eq!(patch_instance(&mut r, host), Instance::Resolved);
    assert_eq!(r, instance(0x12_3456, 0xd5, 0x42, 0x5, 0xdead_0000_0100));
    // No host structure: mask 0, no structure, the record keeps its place.
    let mut r = instance(7, 0xff, 1, 0x1, 0x6_0000_0000);
    assert_eq!(patch_instance(&mut r, host), Instance::Missed);
    assert_eq!(r, instance(7, 0, 1, 0x1, 0));
    let mut r = instance(7, 0xff, 1, 0xc2, 0);
    assert_eq!(patch_instance(&mut r, host), Instance::Empty);
    assert_eq!(r, instance(7, 0xff, 1, 0x2, 0));
}

#[test]
fn a_vulkan_instance_is_laid_out_as_the_d3d12_one() {
    assert_eq!(size_of::<vk::AccelerationStructureInstanceKHR>(), 64);
    assert_eq!(std::mem::offset_of!(vk::AccelerationStructureInstanceKHR, acceleration_structure_reference), 56);
    let flags = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE | vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE;
    let v = vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0] },
        instance_custom_index_and_mask: vk::Packed24_8::new(0x12_3456, 0xd5),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0x42, flags.as_raw() as u8),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: 0xdead_0000_0100 },
    };
    // SAFETY: a plain repr(C) record of 64 bytes.
    let bytes: [u8; 64] = unsafe { std::mem::transmute(v) };
    // D3D12: TRIANGLE_CULL_DISABLE 1, FRONT_COUNTERCLOCKWISE 2, FORCE_OPAQUE 4, FORCE_NON_OPAQUE 8.
    assert_eq!(bytes, instance(0x12_3456, 0xd5, 0x42, 0x1 | 0x4, 0xdead_0000_0100));
    assert_eq!(vk::GeometryInstanceFlagsKHR::TRIANGLE_FRONT_COUNTERCLOCKWISE.as_raw(), 0x2);
    assert_eq!(vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE.as_raw(), 0x8);
}

fn header(offset: [f32; 3], mode: u32, scale: [f32; 3]) -> [u32; 8] {
    let [o0, o1, o2] = offset.map(f32::to_bits);
    let [s0, s1, s2] = scale.map(f32::to_bits);
    [o0, o1, o2, mode, s0, s1, s2, 0]
}

#[test]
fn quantised_positions_decode_as_the_console_builder_does() {
    // a = 0x000123 (d0 31:8), b = 0x4567 << 8 | 0x89, c = 0x00ab.
    let (a, b, c) = (0x123u32, (0x4567u32 << 8) | 0x89, 0xabu32);
    let (d0, d1) = ((a << 8) | 0x89, (c << 16) | 0x4567);
    let h = |mode| header([1.0, 2.0, 3.0], mode, [0.5, 0.25, 2.0]);
    let p = [a as f32 * 0.5 + 1.0, b as f32 * 0.25 + 2.0, c as f32 * 2.0 + 3.0];
    assert_eq!(decode_quantised(&h(2), d0, d1), p);
    assert_eq!(decode_quantised(&h(0), d0, d1), [p[2], p[1], p[0]]);
    assert_eq!(decode_quantised(&h(1), d0, d1), [p[1], p[2], p[0]]);
    // Past 1e10 (or not finite): an inactive triangle's NaN.
    let far = header([0.0; 3], 2, [1e12, 1.0, 1.0]);
    assert!(decode_quantised(&far, 1 << 8, 0).iter().all(|c| c.is_nan()));
    assert!(decode_quantised(&far, 0, 0).iter().all(|c| c.is_finite()));
}

/// A packed buffer: block records (x, y), triangle dwords, then the indices.
fn packed(blocks: &[(u32, u32)], tris: &[u32], indices: &[u16]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend((blocks.len() as u32).to_le_bytes());
    b.extend((tris.len() as u32).to_le_bytes());
    b.extend(0u32.to_le_bytes());
    for &(x, y) in blocks {
        b.extend(x.to_le_bytes());
        b.extend(y.to_le_bytes());
        b.extend([0u8; 8]);
    }
    tris.iter().for_each(|t| b.extend(t.to_le_bytes()));
    indices.iter().for_each(|i| b.extend(i.to_le_bytes()));
    b
}

fn tri(c0: u32, c1: u32, c2: u32, block: u32) -> u32 {
    c0 | c1 << 7 | c2 << 14 | block << 21
}

#[test]
fn packed_indices_decode_by_block_and_corner() {
    let indices: Vec<u16> = (100..120).collect();
    let ib = packed(&[(0, 0), (0, 4)], &[tri(0, 1, 2, 0), tri(0, 2, 5, 1), tri(1, 1, 1, 2), tri(0, 0, 19, 0)], &indices);
    let out = decode_packed(&ib, 6, false, 200);
    assert_eq!(out[0], [100, 101, 102]);
    assert_eq!(out[1], [104, 106, 109], "block 1 starts 4 indices in");
    assert_eq!(out[2], [0; 3], "a block past the records");
    assert_eq!(out[3], [100, 100, 119]);
    assert_eq!(&out[4..], &[[0; 3]; 2], "past the triangle dwords");
    assert_eq!(decode_packed(&ib, 1, true, 200)[0], [102, 101, 100], "the stride's bit 15 swaps corners 0 and 2");
    assert_eq!(decode_packed(&ib, 4, false, 110)[3], [0; 3], "an index past the vertices");
    // A corner reaching past the buffer.
    let short = packed(&[(0, 0)], &[tri(0, 1, 40, 0)], &indices);
    assert_eq!(decode_packed(&short, 1, false, 200)[0], [0; 3]);
}

#[test]
fn a_block_record_bit_14_is_index_bit_16() {
    let mut indices = vec![0u16; 0x1_0000 + 8];
    indices[0x1_0002] = 7;
    indices[0x1_0003] = 8;
    indices[0x1_0004] = 9;
    let ib = packed(&[(1 << 14, 2)], &[tri(0, 1, 2, 0)], &indices);
    assert_eq!(decode_packed(&ib, 1, false, 10), vec![[7, 8, 9]]);
    let words = 12 + 16 + 4;
    assert_eq!(packed_index_bytes(&ib), Some(words + 2 * 0x1_0002 + 260));
    assert_eq!(packed_index_bytes(&ib[..18]), None, "the block records must be there");
}

/// A batched build element as the title writes it, through [`crate::dxr`]'s
/// parser, to a plan.
#[test]
fn a_title_element_becomes_a_plan() {
    let mut e = vec![0u8; ELEMENT_BYTES];
    e[0..8].copy_from_slice(&0x1_0000_0100u64.to_le_bytes());
    e[8..12].copy_from_slice(&1u32.to_le_bytes()); // bottom level
    e[12..16].copy_from_slice(&(0x2u32 | 0x40).to_le_bytes()); // compaction, a title bit
    e[16..20].copy_from_slice(&1u32.to_le_bytes());
    e[24..32].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
    let element = Element::parse(&e).unwrap();
    let mut g = vec![0u8; GEOMETRY_DESC_BYTES];
    g[4..8].copy_from_slice(&1u32.to_le_bytes());
    g[16..20].copy_from_slice(&53u32.to_le_bytes());
    g[20..24].copy_from_slice(&16u32.to_le_bytes());
    g[24..28].copy_from_slice(&36u32.to_le_bytes());
    g[28..32].copy_from_slice(&24u32.to_le_bytes());
    g[48..56].copy_from_slice(&(0x8000u64 | 8).to_le_bytes());
    let geometry = Geometry::parse(&g).unwrap();
    let options = Options { fast_trace: FastTrace::TopLevels, position_fetch: true };
    let p = plan(&element.desc.inputs, &[geometry], &options).unwrap();
    assert_eq!(p.flags, F::ALLOW_COMPACTION | F::ALLOW_DATA_ACCESS);
    assert_eq!(p.d3d12_flags, 0x2);
    let t = triangles_of(p.geometries[0]);
    assert_eq!((t.primitives, t.max_vertex), (12, 23));
    assert_eq!((t.index_source, t.vertex_source), (IndexSource::Packed { swap: true }, VertexSource::Quantised { stride: 8 }));
}
