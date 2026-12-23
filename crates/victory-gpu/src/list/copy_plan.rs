//! What a copy of one tiled texture's mip into another's is made of.
//!
//! The title's GPU texture compressor writes BC blocks as the texels of a
//! `R32G32B32A32_UINT` texture (the console's `256B_D` swizzle for it) and
//! copies each mip into a BC7 texture (`4KB_S`). The console lays a texture
//! out in *elements* (a 16-byte texel, a 16-byte block) by swizzle mode, so
//! the two hold the same rows of elements at different addresses: the copy is
//! the source mip detiled, then tiled into the destination, and when the
//! swizzle modes are the same a straight copy of the bytes would do, which
//! this does not special-case.
//!
//! [`plan`] says whether two subresources are the same rows of elements (one
//! element size, one size in elements) and how much of the source's memory a
//! snapshot of the mip needs; [`retile`] does the walk, on the host, from
//! such a snapshot. What is refused is named: a rectangle inside a larger mip
//! is not a mip, and `Layout::tile` moves mips.

use victory_formats::texture::{Dimension, Layout};

/// What the copy needs of the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Bytes from the start of the source texture's memory to snapshot: all
    /// the mip and the smaller ones that lie before it.
    pub snapshot: u64,
}

/// Whether mip `src_sub.0` of layer `src_sub.1` of `src` is the same rows of
/// elements as `dst`'s `dst_sub`; and what a snapshot of it takes.
pub(crate) fn plan(src: &Layout, src_sub: (u32, u32), dst: &Layout, dst_sub: (u32, u32)) -> Result<Plan, &'static str> {
    if src.desc.dimension != Dimension::Tex2d || dst.desc.dimension != Dimension::Tex2d {
        return Err("a texture that is not 2D");
    }
    if src.desc.samples != 1 || dst.desc.samples != 1 {
        return Err("a multisampled texture");
    }
    if src.desc.element_bytes != dst.desc.element_bytes {
        return Err("elements of different sizes");
    }
    if !src.addressable() || !dst.addressable() {
        return Err("a swizzle mode with no addressing");
    }
    let mip = |layout: &Layout, (mip, layer): (u32, u32)| {
        if layer >= layout.slices {
            return Err("a layer outside the texture");
        }
        layout.mips.get(mip as usize).copied().ok_or("a mip outside the texture")
    };
    let (s, d) = (mip(src, src_sub)?, mip(dst, dst_sub)?);
    if (s.width, s.height) != (d.width, d.height) {
        return Err("mips of different sizes in elements");
    }
    let snapshot = src.bytes_from(src_sub.0).min(src.size);
    Ok(Plan { snapshot })
}

/// Detiles `src_sub` out of `snapshot` (the first [`Plan::snapshot`] bytes of
/// the source texture) into rows of elements, tiles them into `dst_memory`
/// (the whole destination texture) as `dst_sub` when it is given, and
/// answers the rows: tightly packed, `width * element` bytes apiece.
pub(crate) fn retile(
    src: &Layout,
    snapshot: &[u8],
    src_sub: (u32, u32),
    dst: &Layout,
    dst_memory: Option<&mut [u8]>,
    dst_sub: (u32, u32),
) -> Result<Vec<u8>, &'static str> {
    let m = src.mips.get(src_sub.0 as usize).ok_or("a mip outside the texture")?;
    let row = m.width as usize * src.desc.element_bytes as usize;
    let mut rows = vec![0u8; row * m.height as usize];
    let whole = rows.len();
    crate::target::detile::detile_into(src, snapshot, src_sub.0, src_sub.1, &mut rows, row, whole)
        .map_err(|_| "the source layout refused the walk")?;
    if let Some(memory) = dst_memory {
        dst.tile(memory, dst_sub.0, dst_sub.1, &rows, row, whole)
            .map_err(|_| "the destination layout refused the walk")?;
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Swizzle, Texture, TextureDesc};

    const UINT4: u32 = 3; // R32G32B32A32_UINT
    const BC7: u32 = 78;
    const BC1: u32 = 71;
    const UINT4X16: u32 = 17; // R16G16B16A16_UINT

    fn layout(format: u32, size: u32, mips: u32, swizzle: Swizzle) -> Layout {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: size,
            height: size,
            depth_or_array: 1,
            mips,
            format,
            samples: 1,
            swizzle,
        })
        .expect("a layout");
        t.planes[0].layout.clone()
    }

    /// Rows of elements that name their own position: no two bytes alike.
    fn pattern(layout: &Layout, mip: u32) -> Vec<u8> {
        let m = &layout.mips[mip as usize];
        let n = m.width as usize * m.height as usize * layout.desc.element_bytes as usize;
        (0..n).map(|i| (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[2] ^ mip as u8).collect()
    }

    /// The compressor's pair, whole chain: a 512x512 `256B_D` texture of
    /// 16-byte texels written mip by mip, and the 2048x2048 `4KB_S` BC7 it is
    /// copied into. Every mip of the source arrives in the destination as the
    /// same rows, tail mips included, whatever the destination held.
    #[test]
    fn a_compressors_uint_texture_arrives_in_its_bc7_row_for_row() {
        let _serial = crate::test_serial::lock();
        let src = layout(UINT4, 512, 10, Swizzle::SW_256B_D);
        let dst = layout(BC7, 2048, 12, Swizzle::SW_4KB_S);
        let mut written = vec![0u8; src.size as usize];
        for mip in 0..10 {
            let rows = pattern(&src, mip);
            let row = src.mips[mip as usize].width as usize * 16;
            src.tile(&mut written, mip, 0, &rows, row, rows.len()).expect("the compressor's write");
        }
        let mut memory = vec![0xAAu8; dst.size as usize];
        for mip in 0..10 {
            let p = plan(&src, (mip, 0), &dst, (mip, 0)).unwrap_or_else(|e| panic!("mip {mip}: {e}"));
            assert!(p.snapshot as usize <= written.len());
            let rows = retile(&src, &written[..p.snapshot as usize], (mip, 0), &dst, Some(&mut memory), (mip, 0))
                .unwrap_or_else(|e| panic!("mip {mip}: {e}"));
            assert_eq!(rows, pattern(&src, mip), "mip {mip}: the rows read out of the source");
        }
        for mip in 0..10 {
            let m = &dst.mips[mip as usize];
            let row = m.width as usize * 16;
            let mut got = vec![0u8; row * m.height as usize];
            dst.detile(&memory, mip, 0, &mut got, row, row * m.height as usize).expect("the destination's rows");
            assert_eq!(got, pattern(&src, mip), "mip {mip}: the rows the destination holds");
        }
    }

    /// The same chain between two layouts of the *same* swizzle mode and
    /// between the console's other plain modes: the rows survive either way.
    #[test]
    fn rows_survive_any_pair_of_plain_modes() {
        let _serial = crate::test_serial::lock();
        let modes = [Swizzle::SW_256B_D, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D, Swizzle::LINEAR];
        for from in modes {
            for to in modes {
                let src = layout(UINT4X16, 64, 7, from);
                let dst = layout(BC1, 256, 9, to);
                let mut written = vec![0u8; src.size as usize];
                let mut memory = vec![0u8; dst.size as usize];
                for mip in 0..7 {
                    let rows = pattern(&src, mip);
                    let row = src.mips[mip as usize].width as usize * 8;
                    src.tile(&mut written, mip, 0, &rows, row, rows.len()).expect("write");
                    let p = plan(&src, (mip, 0), &dst, (mip, 0)).expect("plan");
                    retile(&src, &written[..p.snapshot as usize], (mip, 0), &dst, Some(&mut memory), (mip, 0)).expect("retile");
                }
                for mip in 0..7 {
                    let m = &dst.mips[mip as usize];
                    let row = m.width as usize * 8;
                    let mut got = vec![0u8; row * m.height as usize];
                    dst.detile(&memory, mip, 0, &mut got, row, row * m.height as usize).expect("detile");
                    assert_eq!(got, pattern(&src, mip), "{from:?} -> {to:?} mip {mip}");
                }
            }
        }
    }

    /// A snapshot is the bytes up to the end of the mip: the small mips lie
    /// before the large ones, so the last mip's is small and the first's is
    /// nearly the texture.
    #[test]
    fn a_snapshot_is_the_texture_up_to_the_mip() {
        let _serial = crate::test_serial::lock();
        let src = layout(UINT4, 512, 10, Swizzle::SW_4KB_S);
        let dst = layout(BC7, 2048, 12, Swizzle::SW_4KB_S);
        let first = plan(&src, (0, 0), &dst, (0, 0)).unwrap().snapshot;
        let last = plan(&src, (9, 0), &dst, (9, 0)).unwrap().snapshot;
        assert_eq!(first, src.size, "mip 0 ends the texture");
        assert!(last <= 4096, "the tail is one block: {last}");
    }

    /// What is refused is named: another element size, mips of another size
    /// (a rectangle inside an atlas is a larger mip), a mip or a layer
    /// outside the texture.
    #[test]
    fn what_is_not_the_same_rows_says_why() {
        let _serial = crate::test_serial::lock();
        let src = layout(UINT4, 512, 10, Swizzle::SW_4KB_S);
        let bc1 = layout(BC1, 2048, 12, Swizzle::SW_4KB_S);
        assert_eq!(plan(&src, (0, 0), &bc1, (0, 0)), Err("elements of different sizes"));
        let dst = layout(BC7, 2048, 12, Swizzle::SW_4KB_S);
        assert_eq!(plan(&src, (0, 0), &dst, (1, 0)), Err("mips of different sizes in elements"));
        assert_eq!(plan(&src, (10, 0), &dst, (10, 0)), Err("a mip outside the texture"));
        assert_eq!(plan(&src, (0, 1), &dst, (0, 1)), Err("a layer outside the texture"));
        let small = layout(UINT4X16, 330, 1, Swizzle::SW_4KB_S);
        let atlas = layout(BC1, 5808, 1, Swizzle::SW_4KB_S);
        assert_eq!(plan(&small, (0, 0), &atlas, (0, 0)), Err("mips of different sizes in elements"));
    }
}
