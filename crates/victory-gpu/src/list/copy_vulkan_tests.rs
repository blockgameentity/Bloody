//! A copy into (and out of) memory whose pages a VRAM shadow holds is done, not left out.

use super::*;

/// `64x320 R32F`, the shape of the hair's width table.
fn table_copy() -> (CopyLocation, CopyLocation, This, This) {
    let tex = crate::resource::test_texture_2d(64, 320, 41);
    let buf = crate::resource::test_buffer(256 * 320);
    let footprint = crate::resource::PlacedFootprint::test_new;
    let dst = CopyLocation { resource: tex, kind: SUBRESOURCE, footprint: footprint(0, 0, 0, 0, 0, 0) };
    let src = CopyLocation { resource: buf, kind: FOOTPRINT, footprint: footprint(0, 41, 64, 320, 1, 256) };
    (dst, src, tex, buf)
}

#[test]
fn a_copy_into_pages_held_in_video_memory_is_done() {
    let _serial = crate::test_serial::lock();
    let (dst, src, tex, buf) = table_copy();
    let (to, desc) = crate::resource::texture_memory(tex).expect("texture memory");
    let (from, bytes) = crate::resource::buffer_bytes(buf).expect("buffer bytes");
    // SAFETY: the test's own buffer.
    unsafe { std::slice::from_raw_parts_mut(from.cast::<f32>(), bytes as usize / 4) }.fill(0.25);
    let size = crate::resource::texture_layout(&desc).expect("a layout").size;
    crate::phys::vram_shadow::publish_for_test(to as u64, size);
    crate::phys::vram_shadow::publish_for_test(from as u64, bytes as u64);
    let cut = crate::resource::readable_end(to as u64).unwrap_or(0);
    assert!(cut < to as u64 + size, "the shadow cuts the readable range: {cut:#x}");

    buffer_to_texture(&dst, (0, 0, 0), &src, None).expect("the copy is done");

    let texture = crate::resource::texture_layout(&desc).expect("a layout");
    for (x, y) in [(0, 0), (63, 0), (17, 160), (63, 319)] {
        let at = texture.planes[0].layout.offset(0, x, y, 0).expect("an element") as usize;
        // SAFETY: an element of the texture.
        assert_eq!(unsafe { to.add(at).cast::<f32>().read_unaligned() }, 0.25, "{x},{y}");
    }
    assert!(KINDS[TRAPPED].load(Relaxed) >= 3, "source, destination, and the destination again at the write");
}

#[test]
fn memory_nobody_mapped_is_still_refused() {
    // The first pages of the address space are never mapped.
    assert!(!cpu_may_touch(0x1000, 64));
}
