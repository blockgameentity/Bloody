//! The fill of a placed texture on the `heap-fresh` thread while the title takes its memory away: every CPU read is refused, none faults.

use super::content_hash::{BESIDE_TITLE, copy_beside_title};
use super::detile::{TextureLayout, detile_placed_cpu, detile_placed_with_layout};
use crate::resource::{ResourceDesc, texture_layout};

const LEN: usize = 1 << 20;

fn protect(p: *mut libc::c_void, how: i32) {
    // SAFETY: the test's own mapping.
    assert_eq!(unsafe { libc::mprotect(p, LEN, how) }, 0);
}

#[test]
fn a_fill_beside_the_title_reads_a_copy_or_nothing() {
    let _serial = crate::test_serial::lock();
    // SAFETY: a new mapping of our own, made before the first readability question.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    let addr = p as u64;
    // SAFETY: as above; `memory` is not used past the first `protect`.
    let memory = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), LEN) };
    for (i, b) in memory.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) ^ (i >> 9)) as u8;
    }
    // Tiled with a chain, tiled alone, and packed rows (mip 0 is then the memory itself).
    for (mips, layout) in [(5u16, None), (1, None), (1, Some(0x100u32))] {
        let mut desc = ResourceDesc::sampled(28, 256, 256).with_mips_and_flags(mips, 0);
        if let Some(l) = layout {
            desc = desc.with_layout(l);
        }
        let size = texture_layout(&desc).expect("a layout").size;
        assert!(size <= LEN as u64);
        let mut d = victory_vulkan::image::Description::sampled_2d(ash::vk::Format::R8G8B8A8_UNORM, 256, 256);
        d.mips = u32::from(mips);
        let needed = 256 * 256 * 4;
        let plain = detile_placed_cpu(addr, &desc, d, needed, 0, 0);
        // SAFETY: readable now, and dropped before it is not.
        let rows = plain.mip0.clone().flatten().unwrap_or_else(|| unsafe { std::slice::from_raw_parts(p.cast::<u8>(), needed as usize) }.to_vec());

        assert!(copy_beside_title(addr, size).is_none(), "any other thread reads the memory itself");
        BESIDE_TITLE.set(true);
        let copy = copy_beside_title(addr, size).flatten().expect("a copy");
        protect(p, libc::PROT_NONE);
        let beside = detile_placed_with_layout(addr, Some(&copy), &TextureLayout::new(&desc), d, needed, 0, 0);
        assert_eq!(copy_beside_title(addr, size), Some(None), "gone");
        // Hashes the memory of a small texture; `readable_end` still answers from its snapshot.
        crate::pipeline::placed_volatile::before(addr, &desc);
        BESIDE_TITLE.set(false);
        protect(p, libc::PROT_READ | libc::PROT_WRITE);

        let got = beside.mip0.flatten().or(beside.raw_mip0).expect("mip 0 never left to the memory");
        assert!(got == rows, "mip 0, {mips} mips, {layout:?}");
        assert!(beside.rest == plain.rest, "the levels, {mips} mips");
    }
    // SAFETY: as above.
    unsafe { libc::munmap(p, LEN) };
}
