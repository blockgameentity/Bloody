//! Unit tests for `barrier_groups::read_enhanced_meta` and `is_strict_r2r_entry`.

use super::*;
use crate::object::{Iid, S_OK, guid};
use crate::resource::{ResourceDesc, create_at_address};

fn resource_release(this: This) {
    // SAFETY: `this` is a COM object whose vtable slot 2 is `IUnknown::Release`.
    unsafe {
        let vtbl = *this.cast::<*const usize>();
        let rel: extern "win64" fn(This) -> u32 = std::mem::transmute(*vtbl.add(2));
        rel(this);
    }
}

const RESOURCE_IID: Iid = guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct BufferBarrierRaw {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: This,
    offset: u64,
    size: u64,
}

const _: () = assert!(std::mem::size_of::<BufferBarrierRaw>() == 40);
const _: () = assert!(std::mem::offset_of!(BufferBarrierRaw, resource) == 16);
const _: () = assert!(std::mem::offset_of!(BufferBarrierRaw, offset) == 24);
const _: () = assert!(std::mem::offset_of!(BufferBarrierRaw, size) == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct TextureBarrierRaw {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    subresources: [u32; 6],
    flags: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<TextureBarrierRaw>() == 64);
const _: () = assert!(std::mem::offset_of!(TextureBarrierRaw, resource) == 24);
const _: () = assert!(std::mem::offset_of!(TextureBarrierRaw, subresources) == 32);
const _: () = assert!(std::mem::offset_of!(TextureBarrierRaw, flags) == 56);

fn make_buffer(addr: u64, len: u64) -> This {
    // ResourceDesc (56B = 14 u32 words):
    // 0: dimension, 1: pad, 2..4: alignment, 4..6: width, 6: height,
    // 7: (depth<<16)|mips? (mips<<16)|depth, 8: format, 9: sample_count,
    // 10: sample_quality, 11: layout, 12: flags, 13: pad.
    let desc = ResourceDesc::from_words([
        1, 0, 0, 0, len as u32, (len >> 32) as u32, 1, (1 << 16) | 1, 0, 1, 0, 1, 0, 0,
    ]);
    let mut out = std::ptr::null();
    let hr = create_at_address(
        std::ptr::null(),
        addr,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IID,
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

fn make_texture(addr: u64, w: u64, h: u32) -> This {
    let desc = ResourceDesc::sampled(28, w, h);
    let mut out = std::ptr::null();
    let hr = create_at_address(
        std::ptr::null(),
        addr,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IID,
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[test]
fn buffer_barrier_resolves_subrange_and_full_size() {
    let _serial = crate::test_serial::lock();
    let base = 0x7_8000_0000u64;
    let res = make_buffer(base, 0x1000);
    let b = [
        BufferBarrierRaw {
            sync_before: 0x80,
            sync_after: 0x80,
            access_before: 0x10,
            access_after: 0x10,
            resource: res,
            offset: 0x100,
            size: 0x200,
        },
        BufferBarrierRaw {
            sync_before: 0x80,
            sync_after: 0x80,
            access_before: 0x10,
            access_after: 0x80,
            resource: res,
            offset: 0x800,
            size: u64::MAX,
        },
    ];
    let group = Group { kind: 2, count: 2, barriers: b.as_ptr().cast() };
    // SAFETY: valid local arrays.
    let (meta, drop_r2r) = unsafe { read_enhanced_meta(std::ptr::from_ref(&group).cast(), 1, false) };
    assert!(!drop_r2r);
    let meta = meta.expect("buffer subranges must resolve");
    assert!(meta.buffer_only);
    assert!(!meta.has_zero_sync);
    assert_eq!(&*meta.ranges, &[(base + 0x100, 0x200), (base + 0x800, 0x800)]);

    // Out-of-bounds subrange must bail safely.
    let oob = BufferBarrierRaw { offset: 0xf00, size: 0x200, ..b[0] };
    let group_oob = Group { kind: 2, count: 1, barriers: std::ptr::from_ref(&oob).cast() };
    let (meta_oob, drop_oob) = unsafe { read_enhanced_meta(std::ptr::from_ref(&group_oob).cast(), 1, false) };
    assert!(meta_oob.is_none() && !drop_oob);

    resource_release(res);
}

#[test]
fn texture_barrier_bails_on_layout_change_and_flags_and_marks_non_buffer_only() {
    let _serial = crate::test_serial::lock();
    let base = 0x7_8100_0000u64;
    let tex = make_texture(base, 64, 64);
    let ok = TextureBarrierRaw {
        sync_before: 0x80,
        sync_after: 0x80,
        access_before: 0x10,
        access_after: 0x80,
        layout_before: 3,
        layout_after: 3,
        resource: tex,
        subresources: [0xffff_ffff, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let g_ok = Group { kind: 1, count: 1, barriers: std::ptr::from_ref(&ok).cast() };
    let (meta, drop_r2r) = unsafe { read_enhanced_meta(std::ptr::from_ref(&g_ok).cast(), 1, false) };
    assert!(!drop_r2r);
    let meta = meta.expect("same-layout texture barrier must resolve");
    assert!(!meta.buffer_only);
    assert_eq!(meta.ranges.len(), 1);
    assert_eq!(meta.ranges[0].0, base);
    assert!(meta.ranges[0].1 >= 64 * 64 * 4);

    // Layout change -> bail.
    let layout_chg = TextureBarrierRaw { layout_after: 5, ..ok };
    let g_chg = Group { kind: 1, count: 1, barriers: std::ptr::from_ref(&layout_chg).cast() };
    assert_eq!(unsafe { read_enhanced_meta(std::ptr::from_ref(&g_chg).cast(), 1, false) }, (None, false));

    // Flags != 0 (DISCARD) -> bail.
    let flagged = TextureBarrierRaw { flags: 1, ..ok };
    let g_flg = Group { kind: 1, count: 1, barriers: std::ptr::from_ref(&flagged).cast() };
    assert_eq!(unsafe { read_enhanced_meta(std::ptr::from_ref(&g_flg).cast(), 1, false) }, (None, false));

    // Mixed global + texture -> bail.
    let global_words = [0x80u32, 0x80, 0x10, 0x10];
    let groups = [
        Group { kind: 0, count: 1, barriers: global_words.as_ptr().cast() },
        g_ok,
    ];
    assert_eq!(unsafe { read_enhanced_meta(groups.as_ptr().cast(), 2, false) }, (None, false));

    resource_release(tex);
}

#[test]
fn pure_read_only_half_open_batch_is_dropped_and_unsafe_bits_are_kept() {
    let _serial = crate::test_serial::lock();
    let base = 0x7_8200_0000u64;
    let res = make_buffer(base, 0x1000);
    let entries = [
        BufferBarrierRaw {
            sync_before: 0x80,
            sync_after: 0,
            access_before: 0x80, // SRV
            access_after: 0x8000_0000, // NO_ACCESS
            resource: res,
            offset: 0,
            size: u64::MAX,
        },
        BufferBarrierRaw {
            sync_before: 0,
            sync_after: 0x10, // PIXEL_SHADING
            access_before: 0x8000_0000, // NO_ACCESS with SYNC_NONE
            access_after: 0x80, // SRV
            resource: res,
            offset: 0,
            size: u64::MAX,
        },
    ];
    let g = Group { kind: 2, count: 2, barriers: entries.as_ptr().cast() };
    assert_eq!(unsafe { read_enhanced_meta(std::ptr::from_ref(&g).cast(), 1, false) }, (None, true));

    // Strict R2R matrix.
    assert!(is_strict_r2r_entry([0x80, 0x10, 0x80, 0x80]));
    assert!(is_strict_r2r_entry([0, 0x80, 0x8000_0000, 0x80]));
    assert!(!is_strict_r2r_entry([0x80, 0x80, 0x8000_0000, 0x80]), "NO_ACCESS with non-zero sync_before");
    assert!(!is_strict_r2r_entry([0x80, 0x80, 0, 0x80]), "COMMON may be written");
    assert!(!is_strict_r2r_entry([0x80, 0x80, 0x40, 0x80]), "DS_READ closes depth pass");
    assert!(!is_strict_r2r_entry([0x80, 0x800, 0x80, 0x200]), "INDIRECT_ARGUMENT");
    assert!(!is_strict_r2r_entry([0x1, 0x80, 0x80, 0x80]), "SYNC_ALL");
    assert!(!is_strict_r2r_entry([0x80, 0x8000_0000, 0x80, 0x80]), "SYNC_SPLIT");

    resource_release(res);
}
