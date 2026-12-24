use super::*;

/// A 32-byte slot in a 48-byte buffer, 8-aligned, holding a record we made
/// (`+28` carries its seal) over `fill`.
fn owned_slot(mem: &mut [u8; 48], fill: u8) -> (u64, usize) {
    mem.fill(fill);
    let base = (mem.as_mut_ptr() as u64 + 7) & !7;
    let at = (base - mem.as_ptr() as u64) as usize;
    seal(base);
    (base, at)
}

#[test]
fn the_stamp_writes_the_size_address_and_slot_and_nothing_else() {
    let _serial = crate::test_serial::lock();
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0xA5);
    write_words(base, 0x0123_4567_89ab_cdef, 0x40, 9);
    let slot = &mem[at..at + 32];
    assert_eq!(&slot[12..16], &0x40u32.to_le_bytes());
    assert_eq!(&slot[16..24], &0x0123_4567_89ab_cdefu64.to_le_bytes());
    assert_eq!(&slot[24..28], &9u32.to_le_bytes());
    assert_eq!(&slot[28..32], &seal_for(base).to_le_bytes(), "the seal stays");
    assert!(slot[..12].iter().all(|b| *b == 0xA5), "the record is the title's");
}

#[test]
fn an_owed_slot_reads_the_stand_in_and_the_address_together() {
    let _serial = crate::test_serial::lock();
    // What `stamp_slot` leaves for an owed texture: address, then slot 0.
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0xFF);
    write_words(base, 0x7000_0000_1000, 0, 0);
    let slot = &mem[at..at + 32];
    assert_ne!(u64::from_le_bytes(slot[16..24].try_into().unwrap()), 0, "never published without an address");
    assert_eq!(u32::from_le_bytes(slot[24..28].try_into().unwrap()), 0, "the stand-in");
}

/// `+0x4e9b4b2`: the title reused a freed descriptor page and its
/// allocator's list node (`next = NULL`, then a pointer) now lies over
/// `+24..+40` of a slot whose stale record still reads as a view. No
/// stamp write may touch it: the texture slot used to land in `next`.
#[test]
fn a_slot_the_title_reused_for_a_list_node_is_left_alone() {
    let _serial = crate::test_serial::lock();
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0x5A);
    mem[at + 24..at + 32].copy_from_slice(&0u64.to_le_bytes()); // node.next = NULL
    let before = mem;
    write_words(base, 0x7000_0000_1000, 0x40, 4);
    tex_lazy::store_slot(base, 4);
    assert_eq!(mem, before, "a NULL list pointer is not an owed stand-in");
    mem[at + 16..at + 24].copy_from_slice(&0x0000_00f3_bad8_cdf8u64.to_le_bytes());
    mem[at + 24..at + 32].copy_from_slice(&0x0000_00f3_bad8_cdf8u64.to_le_bytes()); // node over +16
    let before = mem;
    assert!(!write_words(base, 0x7000_0000_1000, 0x40, 4), "refused, and says so");
    assert_eq!(mem, before, "a pointer's high half is not the mark");
    assert!(!owned(base), "note_stamped stays quiet on the title's data (b13: 34,615 false warnings)");
}

#[test]
fn a_slot_that_is_not_a_view_is_left_alone() {
    let _serial = crate::test_serial::lock();
    let mem = [0x11u8; 48];
    let base = (mem.as_ptr() as u64 + 7) & !7;
    assert_eq!(stamp_slot(base), Stamp::Nothing);
    assert!(mem.iter().all(|b| *b == 0x11));
}

#[test]
fn a_slot_whose_record_changed_before_stamp_is_left_alone() {
    let _serial = crate::test_serial::lock();
    let mut slot = [0x5Au8; 40];
    let base = (slot.as_mut_ptr() as u64 + 7) & !7;
    let at = (base - slot.as_ptr() as u64) as usize;
    // Write a view tag and inline constant descriptor at +0..+12, then pass
    // a different `expected` record to simulate a concurrent guest overwrite.
    let cbv = [0x4549_5676u32, 0x0010_0000, 0x4001_0000];
    slot[at..at + 12].copy_from_slice(bytemuck::cast_slice(&cbv));
    let expected = [0x4549_5676u32, 0x0020_0000, 0x4001_0000];
    assert_eq!(stamp_slot_with(base, Some(expected)), Stamp::Nothing);
    assert!(slot[at + 16..at + 28].iter().all(|&b| b == 0x5A));
}

#[test]
fn encode_tex_slot_flags_uint_formats_typeless_views_and_stencil_plane() {
    let _serial = crate::test_serial::lock();
    use crate::target::Plane;
    let bit = victory_vulkan::pipeline::UINT_IMAGE_BIT;
    let r32_uint = crate::resource::ResourceDesc::sampled(42, 240, 135);
    let r16_uint = crate::resource::ResourceDesc::sampled(57, 256, 256);
    let r8_uint = crate::resource::ResourceDesc::sampled(62, 64, 64);
    let rgba8_unorm = crate::resource::ResourceDesc::sampled(28, 256, 256);
    let r32_float = crate::resource::ResourceDesc::sampled(41, 256, 256);
    let r32_typeless = crate::resource::ResourceDesc::sampled(39, 240, 135).with_mips_and_flags(1, 0x4);
    let d32_s8 = crate::resource::ResourceDesc::sampled(19, 2560, 1440);
    assert_eq!(encode_tex_slot(0, Some(&r32_uint), Plane::Default, 0, ViewShape::PLAIN), 0);
    assert_eq!(encode_tex_slot(0, Some(&d32_s8), Plane::Stencil, 22, ViewShape::PLAIN), 0);
    assert_eq!(encode_tex_slot(17, Some(&r32_uint), Plane::Default, 0, ViewShape::PLAIN), 17 | bit);
    assert_eq!(encode_tex_slot(17, Some(&r16_uint), Plane::Default, 0, ViewShape::PLAIN), 17 | bit);
    assert_eq!(encode_tex_slot(17, Some(&r8_uint), Plane::Default, 0, ViewShape::PLAIN), 17 | bit);
    assert_eq!(encode_tex_slot(17, Some(&rgba8_unorm), Plane::Default, 0, ViewShape::PLAIN), 17);
    assert_eq!(encode_tex_slot(17, Some(&r32_float), Plane::Default, 0, ViewShape::PLAIN), 17);
    assert_eq!(encode_tex_slot(17, None, Plane::Default, 0, ViewShape::PLAIN), 17);
    // SINT images (a packed G-buffer target such as R32_SINT) are read raw like UINT ones: through
    // the float path they would return converted or undefined values, never the title's bits.
    let r32_sint = crate::resource::ResourceDesc::sampled(43, 240, 135);
    let r16g16_sint = crate::resource::ResourceDesc::sampled(38, 240, 135);
    assert_eq!(encode_tex_slot(17, Some(&r32_sint), Plane::Default, 0, ViewShape::PLAIN), 17 | bit);
    assert_eq!(encode_tex_slot(17, Some(&r16g16_sint), Plane::Default, 0, ViewShape::PLAIN), 17 | bit);
    assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 43, ViewShape::PLAIN), 19 | bit);
    // Typeless R32_TYPELESS (39) viewed as R32_UINT (42) sets UINT_IMAGE_BIT;
    // viewed as R32_FLOAT (41) or default (0) stays float.
    assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 42, ViewShape::PLAIN), 19 | bit);
    assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 41, ViewShape::PLAIN), 19);
    assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 0, ViewShape::PLAIN), 19);
    assert_eq!(encode_tex_slot(19, None, Plane::Default, 42, ViewShape::PLAIN), 19 | bit);
    // Combined D32S8 target: Depth SRV stays float (with DEPTH_IMAGE_BIT when sampler state is on),
    // Stencil SRV sets UINT_IMAGE_BIT.
    let depth_bit = if super::sampler_state_on() { victory_vulkan::pipeline::DEPTH_IMAGE_BIT } else { 0 };
    assert_eq!(encode_tex_slot(23, Some(&d32_s8), Plane::Depth, 21, ViewShape::PLAIN), 23 | depth_bit);
    assert_eq!(encode_tex_slot(24, Some(&d32_s8), Plane::Stencil, 22, ViewShape::PLAIN), 24 | bit);
    assert_eq!(encode_tex_slot(25, None, Plane::Stencil, 22, ViewShape::PLAIN), 25 | bit);
    // UAV MipSlice extraction for TEXTURE2D (4), TEXTURE2DARRAY (5), and TEXTURE3D (8).
    assert_eq!(uav_first_mip(&[42, 4, 3, 0]), 3);
    assert_eq!(uav_first_mip(&[42, 5, 2, 0]), 2);
    assert_eq!(uav_first_mip(&[42, 8, 4, 0]), 4);
    assert_eq!(uav_first_mip(&[42, 1, 7, 0]), 0);
    // 1D / 3D dimension tags in bits 29..=30 (2D = 0).
    let d1 = victory_vulkan::pipeline::IMAGE_DIM_1D;
    let d3 = victory_vulkan::pipeline::IMAGE_DIM_3D;
    let tex1d = rgba8_unorm.with_dimension(2);
    let tex3d = rgba8_unorm.with_dimension(4);
    let tex3d_u = r32_uint.with_dimension(4);
    assert_eq!(encode_tex_slot(31, Some(&tex1d), Plane::Default, 0, ViewShape::PLAIN), 31 | d1);
    assert_eq!(encode_tex_slot(32, Some(&tex3d), Plane::Default, 0, ViewShape::PLAIN), 32 | d3);
    assert_eq!(encode_tex_slot(33, Some(&tex3d_u), Plane::Default, 0, ViewShape::PLAIN), 33 | d3 | bit);
    assert_eq!(encode_tex_slot(0, Some(&tex3d), Plane::Default, 0, ViewShape::PLAIN), 0);
}

/// A UAV stamp word without the buffer-form tag (`TEXBUF_BIT` and the texel size, bits 24..28),
/// which the stamp adds by default to eligible 2D textures.
fn untagged(word: u32) -> u32 {
    word & !(victory_vulkan::pipeline::TEXBUF_BIT | (7 << victory_vulkan::pipeline::TEXBUF_DWORDS_SHIFT))
}

#[test]
fn stamp_slot_binds_unordered_placed_uav_and_typeless_srv_with_uint_bit() {
    let _serial = crate::test_serial::lock();
    use crate::descriptor::View;
    use crate::resource::{ResourceDesc, create_committed, readback_test_descriptions};
    use crate::target::Plane;

    let bit = victory_vulkan::pipeline::UINT_IMAGE_BIT;
    let (heap, _) = readback_test_descriptions();
    // R32_TYPELESS (39) with ALLOW_UNORDERED_ACCESS (0x4).
    let desc = ResourceDesc::sampled(39, 256, 256).with_mips_and_flags(1, 0x4);
    let mut tex: crate::object::This = std::ptr::null();
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &iid,
        &mut tex,
    );
    assert_eq!(hr, 0);
    let res = tex as usize;

    // 1. View::Unordered with uav_desc[0] == 42 (R32_UINT) -> Set 2 slot | UINT_IMAGE_BIT.
    crate::pipeline::vulkan::test_seed_storage_slot(res, 42, 77, Some(desc));
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0);
    let mut uav_desc = [0u32; 10];
    uav_desc[0] = 42;
    uav_desc[1] = 4; // TEXTURE2D
    crate::descriptor::test_record(base, View::Unordered(res, 0, Some(uav_desc)));
    assert_eq!(stamp_slot(base), Stamp::Done);
    let word6 = u32::from_le_bytes(mem[at + 24..at + 28].try_into().unwrap());
    assert_eq!(untagged(word6), 77 | bit);

    // 2. View::Shader with srv_desc[0] == 42 (R32_UINT) on R32_TYPELESS (39) -> Set 1 slot | UINT_IMAGE_BIT.
    let mem_key = crate::resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
    crate::pipeline::vulkan::test_seed_sampled_slot_with(res, Plane::Default, 42, 88, mem_key);
    let mut mem2 = [0u8; 48];
    let (base2, at2) = owned_slot(&mut mem2, 0);
    let mut srv_desc = [0u32; 10];
    srv_desc[0] = 42;
    srv_desc[1] = 4; // TEXTURE2D
    crate::descriptor::test_record(base2, View::Shader(res, Some(srv_desc)));
    assert_eq!(stamp_slot(base2), Stamp::Done);
    let word6_srv = u32::from_le_bytes(mem2[at2 + 24..at2 + 28].try_into().unwrap());
    assert_eq!(word6_srv, 88 | bit);

    // 3. View::Placed(true, ...) texture UAV with R32_UINT (42) on R32_TYPELESS (39).
    let placed_addr = 0x0000_5000_1000u64;
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let mut view_words = [0u32; 16];
    view_words[0] = 42; // R32_UINT
    view_words[1] = 4; // TEXTURE2D
    view_words[2] = 0; // MipSlice = 0
    view_words[10] = placed_addr as u32;
    view_words[11] = (placed_addr >> 32) as u32;
    let placed_slot = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 5;
    crate::pipeline::vulkan::test_seed_storage_placed_slot(placed_addr, 0, 42, placed_slot, desc);
    let mut mem3 = [0u8; 48];
    let (base3, at3) = owned_slot(&mut mem3, 0);
    crate::descriptor::test_record(base3, View::Placed(true, res_words, view_words));
    assert_eq!(stamp_slot(base3), Stamp::Done);
    let word6_placed = u32::from_le_bytes(mem3[at3 + 24..at3 + 28].try_into().unwrap());
    assert_eq!(untagged(word6_placed), placed_slot | bit);

    crate::pipeline::vulkan::forget_texture_slots(res);
    crate::pipeline::vulkan::forget_texture_slots(placed_addr as usize);
    let release: extern "win64" fn(crate::object::This) -> u32 = unsafe {
        let vtbl = *(tex as *const *const usize);
        std::mem::transmute(*vtbl.add(2))
    };
    release(tex);
}

#[test]
fn placed_texture_with_zero_dev_addr_owes_if_readable_and_retries_if_unmapped() {
    let _serial = crate::test_serial::lock();
    use crate::descriptor::View;
    use crate::resource::{ResourceDesc, hold_import, retire_imports};

    let desc = ResourceDesc::sampled(28, 64, 64);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };

    // 1. Valid CPU-readable host memory, forced to dev_addr == 0 via hold_import(..., 0, 0).
    let tex_bytes = vec![0x55u8; 4096];
    let readable_addr = tex_bytes.as_ptr() as u64;
    hold_import(readable_addr, 4096, 0, 0);
    let mut view_words = [0u32; 16];
    view_words[0] = 28;
    view_words[1] = 4; // TEXTURE2D
    view_words[10] = readable_addr as u32;
    view_words[11] = (readable_addr >> 32) as u32;
    let mut mem = [0u8; 48];
    let (base, _) = owned_slot(&mut mem, 0);
    crate::descriptor::test_record(base, View::Placed(false, res_words, view_words));
    let before = tex_lazy::refused_no_address();
    assert_eq!(stamp_slot(base), Stamp::Owed);
    assert_eq!(tex_lazy::refused_no_address(), before);
    tex_lazy::retire_range(base, base + 32);
    retire_imports(readable_addr, 4096);

    // 2. High unmapped address with dev_addr == 0 -> Stamp::Retry (bounded retry).
    let unmapped = 0x0000_7d00_dead_0000u64;
    hold_import(unmapped, 4096, 0, 0);
    view_words[10] = unmapped as u32;
    view_words[11] = (unmapped >> 32) as u32;
    let mut mem2 = [0u8; 48];
    let (base2, _) = owned_slot(&mut mem2, 0);
    crate::descriptor::test_record(base2, View::Placed(false, res_words, view_words));
    assert_eq!(stamp_slot(base2), Stamp::Retry);
    retire_imports(unmapped, 4096);
}

#[test]
fn encode_tex_slot_stamps_the_resolved_shape_and_resolved_shape_falls_back_without_layers() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::pipeline::IMAGE_DIM_2D_ARRAY;
    use crate::target::Plane;
    // A 2D texture of 6 slices and an SRV with ViewDimension CUBE (9).
    let mut cube_tex = crate::resource::ResourceDesc::sampled(71, 64, 64);
    cube_tex.set_array_size_for_test(6);
    let mut words = [0u32; 10];
    words[1] = 9;
    let shape = resolved_shape(false, Some(&words), Some(&cube_tex));
    assert_eq!((shape.tag, shape.first_layer, shape.layers), (IMAGE_DIM_2D_ARRAY, 0, 6));
    assert_eq!(encode_tex_slot(5, Some(&cube_tex), Plane::Default, 0, shape), 5 | IMAGE_DIM_2D_ARRAY);
    // The same view of a one-slice texture is the plain 2D view, tag 0.
    let flat = crate::resource::ResourceDesc::sampled(71, 64, 64);
    let shape = resolved_shape(false, Some(&words), Some(&flat));
    assert!(shape.is_plain());
    assert_eq!(encode_tex_slot(5, Some(&flat), Plane::Default, 0, shape), 5);
    // Multisampled views are never stamped.
    words[1] = 6;
    assert!(resolved_shape(false, Some(&words), Some(&cube_tex)).is_plain());
    // A plain 2D view is untouched.
    words[1] = 4;
    assert!(resolved_shape(false, Some(&words), Some(&cube_tex)).is_plain());
}

/// `hang-fix3`: a title list node at `slot+8..slot+32` leaves the tag, `i` and
/// the pad at `+28` alone and puts its `next` over the generation. The old
/// constant mark still matched and the stamp wrote over the node's `owner`.
#[test]
fn a_list_node_at_slot_plus_8_unseals_the_record() {
    let _serial = crate::test_serial::lock();
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0x5A);
    assert!(owned(base));
    mem[at + 8..at + 16].copy_from_slice(&0x0000_00f3_4000_1000u64.to_le_bytes()); // next
    mem[at + 16..at + 24].copy_from_slice(&0x0000_00f3_bad8_cdf8u64.to_le_bytes()); // owner
    mem[at + 24..at + 28].copy_from_slice(&0x18u32.to_le_bytes()); // size
    assert_eq!(&mem[at + 28..at + 32], &seal_for_bytes(0x5A5A_5A5A, 0x5A5A_5A5A));
    assert!(!owned(base), "the generation changed under the seal");
    let before = mem;
    write_words(base, 0x7000_0000_1000, 0x40, 4);
    tex_lazy::store_slot(base, 4);
    assert_eq!(mem, before, "the node is the title's");
}

fn seal_for_bytes(i: u32, generation: u32) -> [u8; 4] {
    seal_of(i, generation).to_le_bytes()
}

#[test]
fn a_copied_record_keeps_its_seal() {
    let _serial = crate::test_serial::lock();
    // The seal depends on the record's words, not its address, so a
    // `CopyDescriptors` of the whole 32 bytes stays owned.
    let mut a = [0u8; 48];
    let (base_a, at_a) = owned_slot(&mut a, 0x33);
    let mut b = [0u8; 48];
    b.fill(0);
    let base_b = (b.as_mut_ptr() as u64 + 7) & !7;
    let at_b = (base_b - b.as_ptr() as u64) as usize;
    b[at_b..at_b + 32].copy_from_slice(&a[at_a..at_a + 32]);
    assert!(owned(base_a) && owned(base_b));
}

/// The race behind `taint1`: a "title" thread rebuilds the slot as a 24-byte
/// list node at `slot+8` (next, owner, count: the order of `0x4e9b4e2..`) while
/// another thread stamps it. Once the node is complete, no byte of it may be
/// ours.
#[test]
fn stamping_never_clobbers_a_list_node_the_title_is_building() {
    let _serial = crate::test_serial::lock();
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
    #[repr(align(32))]
    struct Slot([AtomicU64; 4]);
    static SLOT: Slot = Slot([const { AtomicU64::new(0) }; 4]);
    const OWNER: u64 = 0x0000_00f3_beda_4780;
    let base = SLOT.0.as_ptr() as u64;
    let stop = AtomicBool::new(false);
    let stamped = AtomicU64::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut n = 0u32;
            while !stop.load(Relaxed) {
                n = n.wrapping_add(1);
                let (i, generation) = (n.wrapping_mul(0x9E37_79B1) | 1, 0x4001_0000 | (n & 0xffff));
                // A record we own: tag+i, generation+size, an old address, tex+seal.
                SLOT.0[0].store(u64::from(i) << 32 | u64::from(VIEW_TAG_FOR_TEST), Relaxed);
                SLOT.0[1].store(u64::from(generation), Relaxed);
                SLOT.0[2].store(0x1111, Relaxed);
                SLOT.0[3].store(u64::from(seal_of(i, generation)) << 32, Release);
                for _ in 0..(n % 64) {
                    std::hint::spin_loop();
                }
                // The title's node, in its order: next, owner, count (u32).
                SLOT.0[1].store(0, Release);
                SLOT.0[2].store(OWNER, Release);
                let w = SLOT.0[3].load(Relaxed);
                SLOT.0[3].store(w & !0xffff_ffff | 0x18, Release);
                for _ in 0..(n % 16) {
                    std::hint::spin_loop();
                }
                assert_eq!(SLOT.0[1].load(Acquire), 0, "next clobbered");
                assert_eq!(SLOT.0[2].load(Acquire), OWNER, "owner clobbered");
                assert_eq!(SLOT.0[3].load(Acquire) as u32, 0x18, "count clobbered");
            }
        });
        s.spawn(|| {
            for k in 0..3_000_000u64 {
                let a = 0x5000_0000_0000 + k;
                if stamp_cas::write_size_addr(base, a, 0x40) {
                    stamped.fetch_add(1, Relaxed);
                }
                stamp_cas::store_tex(base, k as u32 | 1, false);
            }
            stop.store(true, Relaxed);
        });
    });
    assert!(stamped.load(Relaxed) > 0, "the stamper never got in: the test proves nothing");
}

const VIEW_TAG_FOR_TEST: u32 = u32::from_le_bytes(*b"vVIE");

/// With `VICTORY_SAMPLER_STATE=1` a depth view is flagged for the comparison
/// guard; colour, stencil and the stand-in slot are not.
#[test]
fn depth_views_carry_the_depth_flag_only_with_the_sampler_switch() {
    let _serial = crate::test_serial::lock();
    use crate::target::Plane;
    super::SAMPLER_STATE_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    // Off again however the test ends (the lock is still held while this drops).
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            super::SAMPLER_STATE_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _off = Off;
    let bit = victory_vulkan::pipeline::DEPTH_IMAGE_BIT;
    let d32_s8 = crate::resource::ResourceDesc::sampled(19, 2560, 1440);
    let rgba8 = crate::resource::ResourceDesc::sampled(28, 256, 256);
    // Depth plane of D32S8 and a typed depth SRV (21 = R32_FLOAT_X8X24).
    assert_eq!(encode_tex_slot(23, Some(&d32_s8), Plane::Depth, 21, ViewShape::PLAIN), 23 | bit);
    assert_eq!(encode_tex_slot(24, Some(&d32_s8), Plane::Stencil, 22, ViewShape::PLAIN) & bit, 0);
    assert_eq!(encode_tex_slot(17, Some(&rgba8), Plane::Default, 0, ViewShape::PLAIN) & bit, 0);
    assert_eq!(encode_tex_slot(0, Some(&d32_s8), Plane::Depth, 21, ViewShape::PLAIN), 0);
    // The bit sits above the 18-bit slot and below the dimension tag.
    assert!(bit > victory_vulkan::pipeline::SAMPLED_COUNT - 1 && bit < victory_vulkan::pipeline::IMAGE_DIM_1D);
}

/// Every DXGI code that views a depth-stencil image: the stencil planes (22 = X32_TYPELESS_G8X24_UINT,
/// 47 = X24_TYPELESS_G8_UINT, 120 = X16_TYPELESS_G8_UINT) take the raw uint path and the depth planes
/// (20, 21 = R32_FLOAT_X8X24_TYPELESS, 40, 45, 46 = R24_UNORM_X8_TYPELESS, 55, 118, 119) stay float.
/// The lw5 census showed `view_dxgi=21 image_fmt=130 path=float`: that is the depth plane, correct.
#[test]
fn every_depth_stencil_view_format_takes_the_right_path() {
    let _serial = crate::test_serial::lock();
    use crate::target::Plane;
    let bit = victory_vulkan::pipeline::UINT_IMAGE_BIT;
    let d32_s8 = crate::resource::ResourceDesc::sampled(19, 2560, 1440);
    for dxgi in 0..=130u32 {
        let plane = Plane::from_dxgi(dxgi);
        let got = encode_tex_slot(9, Some(&d32_s8), plane, dxgi, ViewShape::PLAIN) & bit != 0;
        match dxgi {
            22 | 47 | 120 => assert!(got, "stencil plane dxgi {dxgi} must take the uint path"),
            20 | 21 | 40 | 45 | 46 | 55 | 118 | 119 => {
                assert_eq!(plane, Plane::Depth, "dxgi {dxgi}");
                assert!(!got, "depth plane dxgi {dxgi} must stay float");
            }
            _ => {}
        }
    }
}

#[test]
fn an_srv_mapping_rides_on_the_shape_only_when_on_and_never_on_a_uav() {
    let _serial = crate::test_serial::lock();
    use crate::target::Plane;
    let grey = 0x1000 | 5 << 9; // (R, R, R, 1)
    let srv = [61u32, 4, grey, 0, 0, 1, 0, 0];
    let plain = ViewShape::PLAIN;
    // Off (the default): nothing changes.
    assert_eq!(with_mapping(plain, false, Some(&srv), false), plain);
    // On: the SRV's mapping, keyed apart from the plain view; the tag stays the plain one.
    let mapped = with_mapping(plain, false, Some(&srv), true);
    assert_eq!(mapped.swizzle, victory_vulkan::component_mapping::code(grey));
    assert!(mapped.is_plain() && mapped.own_view());
    assert_ne!(mapped.key(61), plain.key(61));
    let tex = crate::resource::ResourceDesc::sampled(61, 64, 64);
    assert_eq!(
        encode_tex_slot(5, Some(&tex), Plane::Default, 61, mapped),
        encode_tex_slot(5, Some(&tex), Plane::Default, 61, plain),
        "a mapping does not change what is stamped"
    );
    // A cube keeps its range and takes the mapping too.
    let mut cube_tex = crate::resource::ResourceDesc::sampled(71, 64, 64);
    cube_tex.set_array_size_for_test(6);
    let cube = [71u32, 9, grey, 0, 0, 5, 0, 0];
    let shape = array_shape(false, Some(&cube), Some(&cube_tex));
    let both = with_mapping(shape, false, Some(&cube), true);
    assert_eq!((both.tag, both.first_layer, both.layers), (shape.tag, shape.first_layer, shape.layers));
    assert_ne!(both.key(71), shape.key(71));
    // The identity and a zeroed word leave the shape alone; a UAV never takes one.
    assert_eq!(with_mapping(plain, false, Some(&[61, 4, 0x1688, 0]), true), plain);
    assert_eq!(with_mapping(plain, false, Some(&[61, 4, 0, 0]), true), plain);
    assert_eq!(with_mapping(plain, false, None, true), plain);
    assert_eq!(with_mapping(plain, true, Some(&srv), true), plain);
}

/// b18: `CS_MaterialTilesInitial` reads its class table (a 768-byte constant buffer, 16 classes of
/// three float4s) with `buffer_load_dword ... idxen offset:4`, element `3 * class + 2`. The view was
/// stamped with stride 0, so the emitter scaled the index by 4 (the access width): class 0 read
/// `+0x0c` (1.0f) instead of `+0x24` (the integer 1). A constant-buffer view carries 16.
#[test]
fn a_constant_buffer_view_is_stamped_with_sixteen_byte_elements() {
    let _serial = crate::test_serial::lock();
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0);
    crate::descriptor::test_record(base, crate::descriptor::View::Constant(0x7000_0000_1000, 768));
    let _ = stamp_slot(base);
    let word6 = u32::from_le_bytes(mem[at + 24..at + 28].try_into().unwrap());
    let size = u32::from_le_bytes(mem[at + 12..at + 16].try_into().unwrap());
    assert_eq!(size, 768, "the length is the view's");
    assert_eq!(word6, crate::list::stamp_view::cbv_stride());
    assert_eq!(word6, 16);
}

#[test]
fn placed_texture_uav_with_dev_addr_is_not_texbuf_tagged() {
    let _serial = crate::test_serial::lock();
    use crate::descriptor::View;
    use crate::resource::{ResourceDesc, hold_import, retire_imports};

    let desc = ResourceDesc::sampled(28, 64, 64).with_mips_and_flags(1, 0x4);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let placed_addr = 0x0000_5100_0000u64;
    let total_sz = desc.buffer_byte_size();
    hold_import(placed_addr, u64::from(total_sz.max(4096)), 0, 0x0000_7000_0000);
    let mut view_words = [0u32; 16];
    view_words[0] = 28; // R8G8B8A8_UNORM
    view_words[1] = 4; // TEXTURE2D
    view_words[10] = placed_addr as u32;
    view_words[11] = (placed_addr >> 32) as u32;
    let placed_slot = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 19;
    crate::pipeline::vulkan::test_seed_storage_placed_slot(placed_addr, 0, 28, placed_slot, desc);
    let mut mem = [0u8; 48];
    let (base, at) = owned_slot(&mut mem, 0);
    crate::descriptor::test_record(base, View::Placed(true, res_words, view_words));
    assert_eq!(stamp_slot(base), Stamp::Done);
    let word3 = u32::from_le_bytes(mem[at + 12..at + 16].try_into().unwrap());
    let word6 = u32::from_le_bytes(mem[at + 24..at + 28].try_into().unwrap());
    assert_eq!(word6 & victory_vulkan::pipeline::TEXBUF_BIT, 0, "dev_addr != 0 must not set TEXBUF_BIT");
    assert_eq!(word6, placed_slot);
    assert_eq!(word3, total_sz);
    crate::pipeline::vulkan::forget_texture_slots(placed_addr as usize);
    retire_imports(placed_addr, u64::from(total_sz.max(4096)));
}

/// Sampler state on and, when asked, the backing rule off; both restored on drop.
struct DepthSwitches;
impl DepthSwitches {
    fn set(backing_off: bool) -> Self {
        super::SAMPLER_STATE_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        super::DEPTH_VIEW_BACKING_OFF_TEST.store(backing_off, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}
impl Drop for DepthSwitches {
    fn drop(&mut self) {
        super::SAMPLER_STATE_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
        super::DEPTH_VIEW_BACKING_OFF_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

fn flagged(desc: &crate::resource::ResourceDesc, view_dxgi: u32, used: ViewUse) -> bool {
    let plane = crate::target::Plane::from_dxgi(view_dxgi);
    let word = encode_tex_slot_for(9, Some(desc), plane, view_dxgi, ViewShape::PLAIN, used);
    word & victory_vulkan::pipeline::DEPTH_IMAGE_BIT != 0
}

fn tex(format: u32, flags: u32) -> crate::resource::ResourceDesc {
    crate::resource::ResourceDesc::sampled(format, 256, 256).with_mips_and_flags(1, flags)
}

fn depth_counter(name: &str) -> u64 {
    crate::counters::fields().into_iter().find_map(|(k, v)| (k == name).then_some(v)).unwrap_or(0)
}

#[test]
fn a_colour_spelled_srv_of_a_depth_image_carries_the_depth_flag() {
    let _serial = crate::test_serial::lock();
    let _on = DepthSwitches::set(false);
    let srv = ViewUse::Sampled(None);
    // `ALLOW_DEPTH_STENCIL` (0x2) makes the typeless families depth images.
    let shadow = [(tex(53, 2), 56), (tex(55, 2), 56), (tex(39, 2), 41), (tex(40, 2), 41), (tex(19, 2), 41), (tex(44, 2), 46)];
    let before = depth_counter("stamp.depth_view_from_backing");
    for (desc, view) in shadow {
        assert!(flagged(&desc, view, srv), "view {view}");
    }
    // All but the last (`R24_UNORM_X8`, a depth code) are flags the old rule missed.
    assert_eq!(depth_counter("stamp.depth_view_from_backing") - before, 5);
    assert!(depth_counter("stamp.depth_view_total") >= 6);
    for (desc, view) in [(tex(56, 0), 56), (tex(53, 0), 56), (tex(41, 0), 41), (tex(39, 4), 41), (tex(39, 0), 0)] {
        assert!(!flagged(&desc, view, srv), "colour image, view {view}");
    }
    // A depth code over a colour image is no depth view either.
    assert!(!flagged(&tex(39, 0), 40, srv));
    assert!(!flagged(&tex(19, 2), 22, srv), "stencil plane");
    let stencil = encode_tex_slot(9, Some(&tex(19, 2)), crate::target::Plane::Stencil, 0, ViewShape::PLAIN);
    assert_eq!(stencil & victory_vulkan::pipeline::DEPTH_IMAGE_BIT, 0);
}

#[test]
fn a_uav_of_a_depth_resource_is_its_colour_twin() {
    let _serial = crate::test_serial::lock();
    let _on = DepthSwitches::set(false);
    for view in [0, 41, 56] {
        assert!(!flagged(&tex(39, 2), view, ViewUse::Storage), "view {view}");
    }
}

/// The image's format decides, whatever the SRV's description says (a GPU-written alias).
#[test]
fn the_backing_image_and_the_red_mapping_decide_the_depth_flag() {
    use ash::vk::Format as F;
    use crate::target::Plane;
    for f in [F::D16_UNORM, F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, F::D24_UNORM_S8_UINT] {
        assert!(backing_is_depth(f, Plane::Default, 56, 0), "{f:?}");
        assert!(!backing_is_depth(f, Plane::Stencil, 0, 0), "{f:?}");
        assert!(!backing_is_depth(f, Plane::Default, 47, 0), "{f:?}");
    }
    for f in [F::R16_UNORM, F::R32_SFLOAT] {
        assert!(!backing_is_depth(f, Plane::Default, 56, 0));
        assert!(!backing_is_depth(f, Plane::Depth, 40, 0));
    }
    // Red from red (identity or explicit R) compares; red from G, zero or one does not.
    assert!(backing_is_depth(F::D32_SFLOAT, Plane::Default, 41, 1));
    for red in [2, 5, 6] {
        assert!(!backing_is_depth(F::D32_SFLOAT, Plane::Default, 41, red));
    }
}

#[test]
fn depth_view_backing_off_is_the_old_rule() {
    let _serial = crate::test_serial::lock();
    let _off = DepthSwitches::set(true);
    let srv = ViewUse::Sampled(None);
    assert!(!flagged(&tex(53, 2), 56, srv));
    assert!(!flagged(&tex(39, 2), 41, srv));
    // The old rule believes a depth code, and the description when the view names no format.
    assert!(flagged(&tex(39, 0), 40, srv));
    assert!(flagged(&tex(39, 2), 0, ViewUse::Storage));
    for off in ["0", "off", " FALSE "] {
        assert!(!depth_view_backing_from(Some(off)));
    }
    assert!(depth_view_backing_from(None) && depth_view_backing_from(Some("1")));
}
