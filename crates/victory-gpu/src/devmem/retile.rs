//! Re-tiling a texture's texels back into console memory (`VICTORY_DEVMEM_RELEASE_TEX=1`).
//!
//! A released texture's title pages are gone; its VRAM image holds the texels. Bringing the pages back is
//! `Layout::tile` of every level's rows (what the image reads back as: blocks for BC, texels otherwise,
//! tightly packed) into a fresh page set. That is only *byte exact* if the original pages contained
//! nothing but texels and zero padding, which [`TexPlan::verify_exact`] proves on the actual bytes before
//! a texture is offered for release (detile every level, tile into zeros, compare). A texture whose
//! padding or tail holds anything else is never released.
//!
//! The rows come from the image (`victory_vulkan::readback::read_image_level_raw`); the walk is the same
//! `Layout` code the CPU detile uses, so the CPU proof here covers the layout half of the GPU path.

use victory_formats::texture::{Layout, Swizzle};

/// A texture the release path may take: its layout and the levels the image holds.
pub(crate) struct TexPlan<'a> {
    pub layout: &'a Layout,
}

impl TexPlan<'_> {
    /// Every `(mip, slice)` the layout holds.
    pub fn levels(&self) -> Vec<(u32, u32)> {
        let l = self.layout;
        let mips = l.mips.len() as u32;
        let slices = if l.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { l.slices };
        (0..slices).flat_map(|s| (0..mips).map(move |m| (m, s))).collect()
    }

    /// Bytes of a level's tightly packed rows.
    pub fn rows_bytes(&self, mip: u32) -> usize {
        let l = self.layout;
        let m = &l.mips[mip as usize];
        let depth = if l.desc.dimension == victory_formats::texture::Dimension::Tex3d { m.depth as usize } else { 1 };
        m.width as usize * l.desc.element_bytes as usize * m.height as usize * depth
    }

    fn row(&self, mip: u32) -> usize {
        self.layout.mips[mip as usize].width as usize * self.layout.desc.element_bytes as usize
    }

    fn depth_pitch(&self, mip: u32) -> usize {
        self.row(mip) * self.layout.mips[mip as usize].height as usize
    }

    /// Whether the walk can address this layout at all (no MSAA, no unsupported swizzle).
    pub fn supported(&self) -> bool {
        let l = self.layout;
        l.addressable() && l.desc.samples == 1 && !l.thick && l.desc.swizzle != Swizzle::LINEAR
    }

    /// Rows of every level read out of `memory` (the texture's bytes, `layout.size` of them).
    pub fn rows_of(&self, memory: &[u8]) -> Result<Vec<((u32, u32), Vec<u8>)>, &'static str> {
        let mut out = Vec::new();
        for (mip, slice) in self.levels() {
            let mut rows = vec![0u8; self.rows_bytes(mip)];
            crate::target::detile::detile_into(
                self.layout,
                memory,
                mip,
                slice,
                &mut rows,
                self.row(mip),
                self.depth_pitch(mip),
            )
            .map_err(|_| "detile refused a level")?;
            out.push(((mip, slice), rows));
        }
        Ok(out)
    }

    /// Tiles `levels` into a zeroed `layout.size` buffer: the pages as they come back.
    pub fn restore(&self, levels: &[((u32, u32), Vec<u8>)]) -> Result<Vec<u8>, &'static str> {
        let mut memory = vec![0u8; self.layout.size as usize];
        for ((mip, slice), rows) in levels {
            if rows.len() != self.rows_bytes(*mip) {
                return Err("a level's rows have the wrong size");
            }
            self.layout
                .tile(&mut memory, *mip, *slice, rows, self.row(*mip), self.depth_pitch(*mip))
                .map_err(|_| "tile refused a level")?;
        }
        Ok(memory)
    }

    /// The release gate: `memory` re-tiles to itself, byte for byte.
    pub fn verify_exact(&self, memory: &[u8]) -> bool {
        if !self.supported() || memory.len() < self.layout.size as usize {
            return false;
        }
        let memory = &memory[..self.layout.size as usize];
        self.rows_of(memory).and_then(|rows| self.restore(&rows)).is_ok_and(|again| again == memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Dimension, Texture, TextureDesc};

    const RGBA8: u32 = 28;
    const BC1: u32 = 71;
    const BC7: u32 = 78;

    fn texture(format: u32, size: u32, mips: u32, swizzle: Swizzle) -> Texture {
        Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width: size, height: size, depth_or_array: 1, mips, format, samples: 1, swizzle })
            .expect("a layout")
    }

    /// A texture's memory as the title would hold it: random texels tiled level by level into zeros.
    fn memory_of(plan: &TexPlan, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        let levels: Vec<_> = plan
            .levels()
            .into_iter()
            .map(|lv| {
                let rows: Vec<u8> = (0..plan.rows_bytes(lv.0))
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x >> 8) as u8
                    })
                    .collect();
                (lv, rows)
            })
            .collect();
        plan.restore(&levels).expect("tiles")
    }

    #[test]
    fn rgba8_bc1_bc7_one_and_two_mip_chains_retile_to_the_same_bytes() {
        let _serial = crate::test_serial::lock();
        for (format, name) in [(RGBA8, "RGBA8"), (BC1, "BC1"), (BC7, "BC7")] {
            for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
                for (size, mips) in [(256u32, 1u32), (256, 2), (512, 2), (512, 10)] {
                    let t = texture(format, size, mips, swizzle);
                    let layout = &t.planes[0].layout;
                    let plan = TexPlan { layout };
                    if !plan.supported() {
                        continue;
                    }
                    let memory = memory_of(&plan, 0x9E37_79B9 ^ u64::from(format) ^ u64::from(size));
                    assert!(plan.verify_exact(&memory), "{name} {size} {mips} mips {swizzle:?}: the gate accepts its own tiling");
                    // The image's rows = what detile reads; restoring them gives the identical page bytes.
                    let rows = plan.rows_of(&memory).unwrap();
                    assert_eq!(plan.restore(&rows).unwrap(), memory, "{name} {size} {mips} mips {swizzle:?}");
                }
            }
        }
    }

    #[test]
    fn padding_that_is_not_zero_keeps_the_texture_on_the_host() {
        let _serial = crate::test_serial::lock();
        let t = texture(BC7, 256, 2, Swizzle::SW_4KB_S);
        let plan = TexPlan { layout: &t.planes[0].layout };
        let mut memory = memory_of(&plan, 7);
        assert!(plan.verify_exact(&memory));
        // Find a byte no level's texel uses (padding or tail slack) and dirty it.
        let used: std::collections::BTreeSet<u64> = plan
            .levels()
            .into_iter()
            .flat_map(|(m, s)| {
                let mi = plan.layout.mips[m as usize];
                (0..mi.height).flat_map(move |y| (0..mi.width).map(move |x| (m, s, x, y)))
            })
            .flat_map(|(m, s, x, y)| {
                let o = plan.layout.offset(m, x, y, s).unwrap();
                (o..o + u64::from(plan.layout.desc.element_bytes)).collect::<Vec<_>>()
            })
            .collect();
        match (0..plan.layout.size).find(|b| !used.contains(b)) {
            Some(b) => {
                memory[b as usize] = 0xA5;
                assert!(!plan.verify_exact(&memory), "a stray byte at {b}: not reproducible");
            }
            None => eprintln!("no padding in this layout; nothing to dirty"),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_whole_granule_set_comes_back_through_real_memfd_pages() {
        let _serial = crate::test_serial::lock();
        // The release in miniature: memfd pages hold the texture, are punched, and are rebuilt from the rows.
        let t = texture(BC7, 512, 2, Swizzle::SW_64KB_S);
        let plan = TexPlan { layout: &t.planes[0].layout };
        let memory = memory_of(&plan, 42);
        let rows = plan.rows_of(&memory).unwrap();
        let len = (memory.len() as u64).next_multiple_of(1 << 16) as usize;
        // SAFETY: a private memfd, mapped shared; every call is checked.
        unsafe {
            let fd = libc::memfd_create(c"retile".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) as *mut u8;
            assert_ne!(p as isize, -1);
            std::ptr::copy_nonoverlapping(memory.as_ptr(), p, memory.len());
            let blocks = |fd| {
                let mut st: libc::stat = std::mem::zeroed();
                libc::fstat(fd, &mut st);
                st.st_blocks as u64 * 512
            };
            assert!(blocks(fd) >= memory.len() as u64);
            assert_eq!(libc::fallocate(fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, 0, len as i64), 0);
            assert_eq!(blocks(fd), 0, "the texture's host pages are free");
            let back = plan.restore(&rows).unwrap();
            std::ptr::copy_nonoverlapping(back.as_ptr(), p, back.len());
            assert_eq!(std::slice::from_raw_parts(p, memory.len()), &memory[..], "byte exact after the fault-back");
            libc::munmap(p.cast(), len);
            libc::close(fd);
        }
    }
}
