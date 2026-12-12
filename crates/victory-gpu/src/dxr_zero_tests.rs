//! `dxr_zero.rs` on title-shaped bytes: which destinations a call names, that zeroing happens
//! only when nothing builds, and how many bytes it writes.

use super::*;
use crate::dxr::{BUILD_DESC_BYTES, ELEMENT_BYTES};

/// An 80-byte batched-build element: the 48-byte desc (dest, 24-byte inputs, source, scratch),
/// the post-build count and pointer, 16 bytes more.
fn element(dest: u64, top: bool, source: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(dest.to_le_bytes());
    b.extend(u32::from(!top).to_le_bytes()); // 0 top level, 1 bottom level
    b.extend(if source != 0 { 0x20u32 } else { 0 }.to_le_bytes()); // PERFORM_UPDATE with a source
    b.extend(3u32.to_le_bytes()); // count
    b.extend(0u32.to_le_bytes()); // an array
    b.extend(0x1_0000_0000u64.to_le_bytes()); // descs
    b.extend(source.to_le_bytes());
    b.extend(0x1_dc00_0000u64.to_le_bytes()); // scratch
    assert_eq!(b.len(), BUILD_DESC_BYTES);
    b.extend(1u64.to_le_bytes());
    b.extend(0x2_0000_0000u64.to_le_bytes());
    b.extend([0u8; 16]);
    assert_eq!(b.len(), ELEMENT_BYTES);
    b
}

/// A 48-byte rehydrate element: dest, the inputs at 8, the dehydrated source at 0x20.
fn rehydrate(dest: u64, source: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(dest.to_le_bytes());
    b.extend(1u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(2u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0x1_0000_0000u64.to_le_bytes());
    b.extend(source.to_le_bytes());
    b.extend([0u8; 8]);
    assert_eq!(b.len(), REHYDRATE_BYTES);
    b
}

#[test]
fn zeroing_only_when_nothing_builds() {
    // Unbuilt (the default: builder programs off): on unless `0`.
    assert!(parse(None, true));
    assert!(parse(Some("1"), true));
    assert!(parse(Some(" 1 "), true));
    assert!(!parse(Some("0"), true));
    assert!(!parse(Some(" 0 "), true));
    // The builder's programs run (`VICTORY_BVH_BUILDER=1`): never, whatever the switch says.
    assert!(!parse(None, false));
    assert!(!parse(Some("1"), false));
    assert!(!parse(Some("0"), false));
}

#[test]
fn a_batched_build_names_each_elements_destination_once() {
    let mut bytes = Vec::new();
    bytes.extend(element(0x1_2345_6700, true, 0)); // top level
    bytes.extend(element(0x1_0000_0100, false, 0)); // bottom level
    bytes.extend(element(0x1_0000_0100, false, 0x1_0000_0100)); // an update of it in place
    bytes.extend(element(0x100_0000_0000 + 0x100, false, 0)); // above 2^40: the DLL refuses it
    bytes.extend(element(0x1_0000_0180, false, 0)); // not on 256 bytes
    bytes.extend(element(0, false, 0));
    assert_eq!(build_dests(&bytes), [0x1_0000_0100, 0x1_2345_6700]);
    // An element the inputs do not parse as (a kind above 1) names nothing.
    let mut odd = element(0x1_0000_0200, false, 0);
    odd[8] = 7;
    assert!(build_dests(&odd).is_empty());
    // A short tail is not an element.
    assert!(build_dests(&bytes[..ELEMENT_BYTES - 1]).is_empty());
}

#[test]
fn a_batched_rehydrate_names_each_destination_in_place_or_not() {
    let mut bytes = Vec::new();
    bytes.extend(rehydrate(0x3_0000_0000, 0x3_0000_0000)); // in place: the packed bytes are the dest
    bytes.extend(rehydrate(0x3_0001_0000, 0x5_0000_0000));
    bytes.extend(rehydrate(0, 0x5_0000_0000));
    assert_eq!(rehydrate_dests(&bytes), [0x3_0000_0000, 0x3_0001_0000]);
}

#[test]
fn a_copy_zeroes_only_a_structure_it_makes() {
    assert_eq!(copy_dest(0x4_0000_0000, 0), Some(0x4_0000_0000)); // clone
    assert_eq!(copy_dest(0x4_0000_0000, 1), Some(0x4_0000_0000)); // compact
    assert_eq!(copy_dest(0x4_0000_0000, 4), Some(0x4_0000_0000)); // deserialize
    assert_eq!(copy_dest(0x4_0000_0000, 2), None); // visualization: a blob
    assert_eq!(copy_dest(0x4_0000_0000, 3), None); // serialize: a blob
    assert_eq!(copy_dest(0x4_0000_0010, 0), None);
    assert_eq!(copy_dest(0, 1), None);
}

#[test]
fn sixty_four_zero_bytes_a_destination() {
    let mut written = Vec::new();
    let z = zero_with(&[0x1000, 0x2000, 0x3000], |at, bytes| {
        written.push((at, bytes.len(), bytes.iter().all(|&b| b == 0)));
        at != 0x2000 // the second is not writable
    });
    assert_eq!(written, [(0x1000, 64, true), (0x2000, 64, true), (0x3000, 64, true)]);
    assert_eq!(z, Zeroed { structures: 2, bytes: 128, unwritable: 1 });
    // The header holds the root node pointer the traversal reads first (dword 12, +0x30).
    assert!(HEADER_BYTES > 0x30 + 8);
}

#[test]
fn the_header_of_real_memory_is_zeroed_and_nothing_past_it() {
    let mut structure = vec![0xabu8; 4 * HEADER_BYTES];
    let at = structure.as_mut_ptr() as u64;
    let z = zero_with(&[at], crate::host_os::write_own_memory);
    assert_eq!(z, Zeroed { structures: 1, bytes: 64, unwritable: 0 });
    assert!(structure[..HEADER_BYTES].iter().all(|&b| b == 0));
    assert!(structure[HEADER_BYTES..].iter().all(|&b| b == 0xab));
}

#[cfg(target_os = "linux")]
#[test]
fn a_page_that_is_not_writable_is_left_and_counted_without_a_fault() {
    // SAFETY: a fresh private page, unmapped below.
    let page = unsafe {
        libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    };
    assert_ne!(page, libc::MAP_FAILED);
    let none = unsafe {
        libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    };
    assert_ne!(none, libc::MAP_FAILED);
    let z = zero_with(&[page as u64, none as u64], crate::host_os::write_own_memory);
    assert_eq!(z, Zeroed { structures: 0, bytes: 0, unwritable: 2 });
    // SAFETY: the pages mapped above.
    unsafe {
        libc::munmap(page, 4096);
        libc::munmap(none, 4096);
    }
}

#[test]
fn rehydrate_and_copy_take_the_wrappers_here_and_nothing_else() {
    let names = [
        "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_REHYDRATE_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@PEBQEBX@Z",
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    ];
    assert_eq!(slot_of(names[0]), Some(REHYDRATE));
    assert_eq!(slot_of(names[1]), Some(COPY));
    assert_eq!(slot_of("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAX"), None);
    assert_eq!(slot_of("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAX"), None);
    assert_eq!(slot_of("?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z"), None);
}
