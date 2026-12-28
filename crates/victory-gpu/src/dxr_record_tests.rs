//! The phase-A store on the CPU: placement, update policy, copies, lifetime.

use super::*;
use crate::dxr::{Geometry as Desc, Inputs};
use crate::dxr_vk::{plan, Options};

fn tri(vertices: u32, transform: u64) -> Desc {
    Desc::Triangles {
        flags: 1,
        transform,
        index_format: 57,
        vertex_format: 6,
        indices: 3 * vertices,
        vertices,
        index_buffer: 0x2_0000_1000,
        vertex_buffer: 0x2_0000_8000,
        vertex_stride: 12,
    }
}

fn job(dest: u64, flags: u32, vertices: u32, source: u64) -> Job {
    let inputs = Inputs { top: false, flags, count: 1, pointers: false, descs: 0x2_0000_0000 };
    let plan = plan(&inputs, &[tri(vertices, 0)], &Options::default()).expect("plans");
    Job { dest, plan, source, scratch: 0, rehydrate: false }
}

#[test]
fn stand_ins_keep_what_a_size_query_reads() {
    let inputs = Inputs { top: false, flags: 0, count: 2, pointers: false, descs: 0x2_0000_0000 };
    let p = plan(&inputs, &[tri(30, 0), tri(6, 0x2_0000_0030)], &Options::default()).unwrap();
    let (g, counts) = stand_in_geometries(&p);
    assert_eq!(counts, vec![30, 6]);
    let Geometry::Triangles { transform_data: t0, .. } = g[0] else { panic!() };
    let Geometry::Triangles { transform_data: t1, vertex_format, max_vertex, .. } = g[1] else { panic!() };
    assert_eq!((t0 == 0, t1 != 0), (true, true), "a transform's presence survives");
    assert_eq!((vertex_format, max_vertex), (vk::Format::R32G32B32_SFLOAT, 5));
    let top = plan(&Inputs { top: true, count: 9, ..inputs }, &[], &Options::default()).unwrap();
    let (g, counts) = stand_in_geometries(&top);
    assert_eq!(counts, vec![9]);
    assert!(matches!(g[..], [Geometry::Instances { .. }]));
}

#[test]
fn device_addresses_come_from_the_resolver() {
    let inputs = Inputs { top: false, flags: 0, count: 1, pointers: false, descs: 0x2_0000_0000 };
    let p = plan(&inputs, &[tri(3, 0x2_0000_0030)], &Options::default()).unwrap();
    let g = host_geometries(&p, |t| Some(t + 0x7000_0000_0000), 0);
    let Geometry::Triangles { vertex_data, index_data, transform_data, .. } = g[0] else { panic!() };
    assert_eq!(vertex_data, 0x7002_0000_8000);
    assert_eq!(index_data, 0x7002_0000_1000);
    assert_eq!(transform_data, 0x7002_0000_0030);
    // An address with no import is 0 (the recorder refuses such a build).
    let g = host_geometries(&p, |_| None, 0);
    assert!(matches!(g[0], Geometry::Triangles { vertex_data: 0, .. }));
}

#[test]
fn storage_is_256_aligned_in_4_mib_slabs_and_freed_after_retire() {
    let mut s = Store::default();
    let (k, a) = s.build(&job(0x1000_0000, 0, 3, 0), 1000, 5).unwrap();
    assert_eq!(k, BuildKind::Build);
    assert_eq!((a.slab, a.offset, a.size), (0, 0, 1024));
    let (_, b) = s.build(&job(0x1000_1000, 0, 3, 0), SLAB - 512, 5).unwrap();
    assert_eq!(b.slab, 1, "too big for what slab 0 has left");
    // A rebuild at the same title address replaces the record; its old
    // storage stays held until the timeline passes the last use.
    let (_, c) = s.build(&job(0x1000_0000, 0, 3, 0), 1000, 9).unwrap();
    assert_ne!(c.offset, a.offset);
    let held = s.used();
    s.retire(8);
    assert_eq!(s.used(), held, "still in flight at 8");
    s.retire(9);
    assert_eq!(s.used(), held - 1024);
    assert!(s.build(&job(0x2000_0000, 0, 3, 0), SLAB + 1, 1).is_none(), "larger than a slab");
}

#[test]
fn an_update_is_in_place_only_over_a_compatible_updatable_structure() {
    let mut s = Store::default();
    let dest = 0x1000_0000;
    s.build(&job(dest, 1, 30, 0), 4096, 1).unwrap();
    let before = s.structures[&dest].place;
    let (k, p) = s.build(&job(dest, 1 | 0x20, 30, dest), 4096, 2).unwrap();
    assert_eq!((k, p), (BuildKind::Update, before));
    // Another vertex count: a full build in new storage.
    let (k, p) = s.build(&job(dest, 1 | 0x20, 31, dest), 4096, 3).unwrap();
    assert_eq!(k, BuildKind::UpdateAsBuild);
    assert_ne!(p, before);
    // Not built updatable: full build.
    s.build(&job(0x3000_0000, 0, 30, 0), 4096, 4).unwrap();
    assert_eq!(s.build(&job(0x3000_0000, 0x20, 30, 0x3000_0000), 4096, 5).unwrap().0, BuildKind::UpdateAsBuild);
    // No structure there.
    assert_eq!(s.build(&job(0x4000_0000, 0x21, 30, 0x4000_0000), 4096, 6).unwrap().0, BuildKind::UpdateAsBuild);
    // The stored plan is a build, so the next update compares against it.
    assert_eq!(s.structures[&dest].plan.mode, vk::BuildAccelerationStructureModeKHR::BUILD);
}

#[test]
fn a_copy_compacts_only_a_compactable_structure_with_a_size_read_back() {
    let mut s = Store::default();
    let (src, dst) = (0x1000_0000, 0x5000_0000);
    s.build(&job(src, 2, 30, 0), 8192, 1).unwrap();
    // No compacted size read back yet: a clone.
    assert_eq!(s.copy(dst, src, CopyMode::Compact, 2).0, CopyKind::Clone { size: 8192 });
    s.structures.get_mut(&src).unwrap().compacted = Some(3000);
    let (k, p) = s.copy(dst, src, CopyMode::Compact, 3);
    assert_eq!(k, CopyKind::Compact { size: 3000 });
    assert_eq!(p.unwrap().size, 3072);
    assert!(!s.structures[&dst].compactable, "a compacted structure is not compacted again");
    // Not built with ALLOW_COMPACTION: a clone.
    s.build(&job(0x6000_0000, 0, 30, 0), 8192, 4).unwrap();
    s.structures.get_mut(&0x6000_0000).unwrap().compacted = Some(10);
    assert_eq!(s.copy(0x7000_0000, 0x6000_0000, CopyMode::Compact, 5).0, CopyKind::Clone { size: 8192 });
    // Another mode is a clone too.
    assert_eq!(s.copy(0x7100_0000, src, CopyMode::Other(3), 6).0, CopyKind::Clone { size: 8192 });
    // No source: the destination is forgotten.
    assert_eq!(s.copy(dst, 0x9999_0000, CopyMode::Clone, 7).0, CopyKind::Nothing);
    assert!(!s.structures.contains_key(&dst));
}

#[test]
fn top_level_lookup_keeps_the_device_address_through_updates_only() {
    let mut s = Store::default();
    let inputs = Inputs { top: true, flags: 1, count: 4, pointers: false, descs: 0x2_0000_0000 };
    let top = plan(&inputs, &[], &Options::default()).unwrap();
    let make = |mode| {
        let mut plan = top.clone();
        plan.mode = mode;
        Job { dest: 0x3000_0000, plan, source: 0, scratch: 0, rehydrate: false }
    };
    s.build(&make(vk::BuildAccelerationStructureModeKHR::BUILD), 4096, 1).unwrap();
    s.build(&job(0x3100_0000, 0, 3, 0), 1000, 1).unwrap();
    assert!(s.top_level(0x3100_0000).is_none(), "a bottom level is not a top level");
    assert_eq!(s.top_level(0x3000_0000).map(|t| t.device), Some(0), "no Vulkan object yet");
    s.structures.get_mut(&0x3000_0000).unwrap().device = 0xdead_0000;
    let (kind, _) = s.build(&make(vk::BuildAccelerationStructureModeKHR::UPDATE), 4096, 2).unwrap();
    assert_eq!(kind, BuildKind::Update);
    assert_eq!(s.top_level(0x3000_0000).map(|t| t.device), Some(0xdead_0000), "updated in place");
    s.build(&make(vk::BuildAccelerationStructureModeKHR::BUILD), 4096, 3).unwrap();
    assert_eq!(s.top_level(0x3000_0000).map(|t| t.device), Some(0), "a new build is a new object");
}

#[test]
fn releasing_title_ranges_defers_free_until_retire() {
    let mut s = Store::default();
    s.build(&job(0x1000_0000, 0, 3, 0), 1024, 3).unwrap();
    s.build(&job(0x1000_1000, 0, 3, 0), 2048, 5).unwrap();
    s.build(&job(0x1000_4000, 0, 3, 0), 512, 2).unwrap();
    assert_eq!(s.used(), 1024 + 2048 + 512);
    // Range is half-open: [0x1000_0000, 0x1000_4000) drops first two, keeps third.
    assert_eq!(s.release_range(0x1000_4000, 0x1000_4000, 10), 0);
    assert_eq!(s.release_range(0x1000_0000, 0x1000_4000, 4), 2);
    assert!(!s.structures.contains_key(&0x1000_0000));
    assert!(!s.structures.contains_key(&0x1000_1000));
    assert!(s.structures.contains_key(&0x1000_4000));
    // First used_at 3, released at 4 -> still held at 3, freed at 4.
    s.retire(3);
    assert_eq!(s.used(), 1024 + 2048 + 512);
    s.retire(4);
    assert_eq!(s.used(), 2048 + 512);
    // Second had used_at 5 > release at 4 -> freed only at 5.
    s.retire(5);
    assert_eq!(s.used(), 512);
    // Single release and stale sweep.
    assert!(!s.release(0x9999_0000, 6));
    assert_eq!(s.release_stale(|a| a == 0x1000_4000, 6), 0);
    assert_eq!(s.release_stale(|_| false, 7), 1);
    assert!(s.structures.is_empty());
    s.retire(7);
    assert_eq!(s.used(), 0);
}
