//! `dxr_host.rs` on title-shaped bytes: the four symbols, all or none, the
//! rehydrate element, copy modes and the prebuild answer.

use super::*;

const REAL_SYMBOLS: [&str; 4] = [
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_REHYDRATE_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@PEBQEBX@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
];

#[test]
fn the_switch_is_on_by_default_with_zero_rollback() {
    assert!(parse_enabled(None));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("on")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
}

#[test]
fn the_four_decorated_names_are_found_by_their_method() {
    for (k, name) in REAL_SYMBOLS.iter().enumerate() {
        assert_eq!(which(name), Some(k), "{name}");
    }
    assert_eq!(which("?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z"), None);
    assert_eq!(which("??0XboxBvhBuilder@@QEAA@PEAUID3D12Device@@@Z"), None);
}

#[test]
fn all_four_and_a_device_or_none() {
    assert_eq!(decide([true; 4], true, true), Mode::Host);
    for missing in 0..4 {
        let mut seen = [true; 4];
        seen[missing] = false;
        assert_eq!(decide(seen, true, true), Mode::MissingSymbol, "missing {missing}");
    }
    // Pascal, or `VICTORY_CAPS_MASK=ray_query`: ray tracing off.
    assert_eq!(decide([true; 4], true, false), Mode::NoDevice);
    assert_eq!(decide([true; 4], false, false), Mode::NoDevice);
}

fn le(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn a_rehydrate_element_is_dest_inputs_source() {
    // dest; inputs (bottom level, flags 2, 3 geometry descs, an array, descs);
    // the dehydrated source; a word not read.
    let inputs = [1u64 | 2 << 32, 3, 0x2_0000_4000];
    let mut bytes = le(&[0x2_1000_0000]);
    bytes.extend(le(&inputs));
    bytes.extend(le(&[0x2_2000_0000, 0xdead]));
    assert_eq!(bytes.len(), REHYDRATE_BYTES);
    let r = Rehydrate::parse(&bytes).expect("parses");
    assert_eq!(r.dest, 0x2_1000_0000);
    assert_eq!(r.source, 0x2_2000_0000);
    assert!(!r.inputs.top);
    assert_eq!((r.inputs.flags, r.inputs.count, r.inputs.pointers, r.inputs.descs), (2, 3, false, 0x2_0000_4000));
    assert_eq!(Rehydrate::parse(&bytes[..40]), None);
}

#[test]
fn copy_modes() {
    assert_eq!(CopyMode::of(0), CopyMode::Clone);
    assert_eq!(CopyMode::of(1), CopyMode::Compact);
    assert_eq!(CopyMode::of(4), CopyMode::Other(4));
}

#[test]
fn a_prebuild_is_the_hosts_sizes_and_scratch_at_least_256() {
    let inputs = Inputs { top: true, flags: 8, count: 12, pointers: false, descs: 0x2_0000_0000 };
    let sizes = |result, scratch| {
        move |_: &dxr_vk::BuildPlan| Some(victory_vulkan::accel::Sizes { result, scratch, update_scratch: 64 })
    };
    let o = Options::default();
    assert_eq!(prebuild_answer(&inputs, &[], &o, sizes(4096, 0)), Ok([4096, 256, 64]));
    assert_eq!(prebuild_answer(&inputs, &[], &o, sizes(4096, 1024)), Ok([4096, 1024, 64]));
    // A device that builds nothing: the title's "no structure".
    assert_eq!(prebuild_answer(&inputs, &[], &o, |_| None), Ok([0; 3]));
    // The plan the size is asked for prefers fast trace (a top level).
    let mut seen = None;
    let _ = prebuild_answer(&inputs, &[], &o, |p| {
        seen = Some((p.top, p.flags, p.instances));
        None
    });
    assert_eq!(seen, Some((true, ash::vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE, 12)));
    // A format the host cannot build is refused.
    let bad = dxr::Geometry::Triangles {
        flags: 0,
        transform: 0,
        index_format: 0,
        vertex_format: 2,
        indices: 0,
        vertices: 3,
        index_buffer: 0,
        vertex_buffer: 0x1000,
        vertex_stride: 16,
    };
    let bottom = Inputs { top: false, count: 1, ..inputs };
    assert_eq!(prebuild_answer(&bottom, &[bad], &o, sizes(1, 1)), Err(dxr_vk::Refusal::VertexFormat(2)));
}

#[test]
fn hooks_stay_unbound_without_the_switch() {
    // The test process does not set VICTORY_HOST_RT.
    if !enabled() {
        assert_eq!(hook(REAL_SYMBOLS[0], 0x1234), None);
    }
}

#[test]
fn compact_4k_promotes_static_blas_only_and_upgrades_clone_copies() {
    let static_blas = Inputs { top: false, flags: 4, count: 1, pointers: false, descs: 0x1000 };
    let updatable_blas = Inputs { top: false, flags: 1 | 4, count: 1, pointers: false, descs: 0x2000 };
    let top_level = Inputs { top: true, flags: 4, count: 4, pointers: false, descs: 0x3000 };

    // Disabled: untouched.
    assert_eq!(compact_flags(&static_blas, false), (static_blas, false));

    // Enabled: only static BLAS gains ALLOW_COMPACTION | MINIMIZE_MEMORY.
    let (promoted, changed) = compact_flags(&static_blas, true);
    assert!(changed);
    assert_eq!(promoted.flags, 4 | AS_FLAG_ALLOW_COMPACTION | AS_FLAG_MINIMIZE_MEMORY);
    assert_eq!(compact_flags(&promoted, true), (promoted, false), "idempotent");
    assert_eq!(compact_flags(&updatable_blas, true), (updatable_blas, false), "updatable untouched");
    assert_eq!(compact_flags(&top_level, true), (top_level, false), "TLAS untouched");

    // Copy upgrade tracking: only tracked static BLAS Clone -> Compact; rebuild as TLAS/updatable clears.
    let mut set = CompactSet::default();
    set.note_build(0xA000, &promoted);
    assert_eq!(set.resolve_copy(0xB000, 0xA000, CopyMode::Clone, false), (CopyMode::Clone, false));
    assert_eq!(set.resolve_copy(0xB000, 0xA000, CopyMode::Clone, true), (CopyMode::Compact, true));
    // Compacted destination is not re-compacted on a second copy.
    assert_eq!(set.resolve_copy(0xC000, 0xB000, CopyMode::Clone, true), (CopyMode::Clone, false));
    // Untracked source stays Clone.
    assert_eq!(set.resolve_copy(0xD000, 0x9999, CopyMode::Clone, true), (CopyMode::Clone, false));
    // Rebuilding 0xA000 as updatable removes it from the static compactable set.
    set.note_build(0xA000, &updatable_blas);
    assert_eq!(set.resolve_copy(0xE000, 0xA000, CopyMode::Clone, true), (CopyMode::Clone, false));
}
