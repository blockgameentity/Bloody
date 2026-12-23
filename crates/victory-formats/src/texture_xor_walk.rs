//! [`Layout::walk_xor`](super::Layout) by tables: the XOR modes' address of
//! element `(x, y, z)` splits into a part of the column and a part of the row,
//! so neither is computed per element.
//!
//! `xor_address` is `base(slice) + m.offset + ((y'/bh * pitch/bw + x'/bw) << log2) +
//! xor_offset(x', y', z)` (`x' = x + tail.x`, `y' = y + tail.y`), and
//! `xor_offset` is linear over GF(2) in each coordinate: every address bit is
//! the parity of `x & px ^ y & py ^ z & pz`, so `xor_offset(x, y, z) =
//! xor_offset(x, 0, 0) ^ xor_offset(0, y, 0) ^ xor_offset(0, 0, z)`. A column
//! table holds `(x'/bw << log2, xor_offset(x', 0, 0))` for every x of the mip,
//! each row computes its own pair once, and an element costs one add and one
//! xor. The copy runs (elements whose addresses follow each other) are the
//! old walk's: `run` elements where the x bits land on consecutive address
//! bits, else one. Byte-exact against `xor_address` (tests below).
//!
//! The old walk evaluated `xor_offset` (16 address bits, three popcounts each)
//! per element: 250-670 MB/s single-threaded for the 4-16 byte elements of
//! BC7, BC1 and RGBA8 textures (`benches/detile.rs`).

use super::{Layout, Mip, XorPattern, copy_run, xor_offset};

/// The copy runs of one row, as `(x, elements)`: the same on every row.
fn runs(width: u32, tail_x: u32, run: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(width.div_ceil(run.max(1)) as usize + 1);
    let mut x = 0;
    while x < width {
        let len = if (x + tail_x).is_multiple_of(run) && x + run <= width {
            run
        } else {
            1
        };
        out.push((x, len));
        x += len;
    }
    out
}

/// One copy run, ready for a row: `(linear byte offset, column block bytes,
/// column xor bits, bytes)`.
type Run = (usize, u64, u64, usize);

/// A row's runs as chunks of one size, each a single load and store: the column
/// address parts (`block | xor`), and the row's copy. The last run may be shorter
/// and is then left out (`columns` ends before it).
struct Fixed {
    columns: Vec<u64>,
    copy: fn(&[u8], &mut [u8], &[u64], u64, u64),
    bytes: usize,
}

impl Fixed {
    /// `None` where the runs differ in size.
    fn new(runs: &[Run]) -> Option<Self> {
        let (&(.., last), body) = runs.split_last()?;
        let bytes = body.first().map_or(last, |r| r.3);
        if last > bytes || body.iter().any(|r| r.3 != bytes) {
            return None;
        }
        let copy = match bytes {
            4 => copy_fixed::<4>,
            8 => copy_fixed::<8>,
            16 => copy_fixed::<16>,
            32 => copy_fixed::<32>,
            64 => copy_fixed::<64>,
            _ => return None,
        };
        let whole = if last == bytes { runs } else { body };
        Some(Self { columns: whole.iter().map(|r| r.1 | r.2).collect(), copy, bytes })
    }
}

/// `row_xor` only has bits below the block's, so it flips a column's address inside its block.
fn copy_fixed<const N: usize>(src: &[u8], out: &mut [u8], columns: &[u64], base: u64, row_xor: u64) {
    for (out, &column) in out.as_chunks_mut::<N>().0.iter_mut().zip(columns) {
        let at = (base + (column ^ row_xor)) as usize;
        out.copy_from_slice(&src[at..at + N]);
    }
}

impl Layout {
    /// Elements per copy run: `2^k` where x bits `0..k` are each exactly one
    /// address bit (`element_log2 + i`) and appear in no other.
    pub(super) fn xor_run(&self, pattern: &XorPattern) -> u32 {
        let element_log2 = self.desc.element_bytes.trailing_zeros();
        let bits = self.alignment.trailing_zeros() as usize;
        let plain = |i: u32| {
            let at = (element_log2 + i) as usize;
            at < bits
                && pattern[..bits].iter().enumerate().all(|(b, &[px, py, pz])| {
                    let mine = (px >> i) & 1 != 0;
                    if b == at {
                        mine && px == 1 << i && py == 0 && pz == 0
                    } else {
                        !mine
                    }
                })
        };
        1u32 << (0..16).take_while(|&i| plain(i)).count()
    }

    /// Runs of a row of mip `m` with their column parts.
    fn xor_columns(&self, pattern: &XorPattern, m: &Mip) -> Vec<Run> {
        let n = self.desc.element_bytes as usize;
        let bits = self.alignment.trailing_zeros();
        let bw = self.block[0];
        let tail_x = m.tail.map_or(0, |t| t.x);
        runs(m.width, tail_x, self.xor_run(pattern))
            .into_iter()
            .map(|(x, len)| {
                let xs = x + tail_x;
                (
                    x as usize * n,
                    u64::from(xs / bw) << bits,
                    xor_offset(pattern, bits, xs, 0, 0),
                    len as usize * n,
                )
            })
            .collect()
    }

    /// The row's parts for row `y` of mip `m` at array (or depth) slice `z`:
    /// `(slice base + mip offset + row blocks, row and depth xor bits)`.
    fn xor_row(&self, pattern: &XorPattern, m: &Mip, y: u32, z: u32) -> (u64, u64) {
        let [bw, bh, _] = self.block;
        let bits = self.alignment.trailing_zeros();
        let ys = y + m.tail.map_or(0, |t| t.y);
        let (slice, _) = self.split(z);
        let blocks = u64::from(ys / bh) * u64::from(m.pitch / bw);
        let base = u64::from(slice) * self.slice_size + m.offset + (blocks << bits);
        let xor = xor_offset(pattern, bits, 0, ys, 0) ^ xor_offset(pattern, bits, 0, 0, z);
        (base, xor)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn walk_xor<const DETILE: bool>(
        &self,
        pattern: &XorPattern,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        let columns = self.xor_columns(pattern, m);
        let fixed = if DETILE { Fixed::new(&columns) } else { None };
        let copy_row = |dst: &mut [u8], y: u32, z: u32, linear_row: usize| {
            let (base, row_xor) = self.xor_row(pattern, m, y, first + z);
            let mut done = 0;
            if let Some(f) = &fixed {
                done = f.columns.len();
                let out = &mut dst[linear_row..][..done * f.bytes];
                (f.copy)(src, out, &f.columns, base, row_xor);
            }
            for &(at, block, xor, len) in &columns[done..] {
                let tiled = (base + block + (xor ^ row_xor)) as usize;
                copy_run::<DETILE>(src, dst, tiled, linear_row + at, len);
            }
        };
        let work_bytes = (m.width as usize)
            .saturating_mul(self.desc.element_bytes as usize)
            .saturating_mul(m.height as usize)
            .saturating_mul(m.depth as usize);
        if DETILE && crate::detile_parallel::worth_splitting(work_bytes) {
            if m.depth == 1 && m.height >= 16 {
                crate::detile_parallel::split_rows(m.height, row_pitch, dst, |y0, y1, band| {
                    for y in y0..y1 {
                        copy_row(band, y, 0, (y - y0) as usize * row_pitch);
                    }
                });
                return;
            } else if m.depth >= 2 {
                crate::detile_parallel::split_depth(m.depth, depth_pitch, dst, |z0, z1, band| {
                    for z in z0..z1 {
                        let slice_off = (z - z0) as usize * depth_pitch;
                        for y in 0..m.height {
                            copy_row(band, y, z, slice_off + y as usize * row_pitch);
                        }
                    }
                });
                return;
            }
        }
        for z in 0..m.depth {
            for y in 0..m.height {
                copy_row(dst, y, z, z as usize * depth_pitch + y as usize * row_pitch);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Desc, Dimension, PipeConfig, Swizzle};
    use super::*;

    /// Every element lands where `offset` (the per-element `xor_address`) says,
    /// for every XOR mode, both consoles, element sizes 1-16 bytes, every mip
    /// (tails included), arrays and 3D: the tables give the old walk's bytes.
    #[test]
    fn table_walk_matches_offset_for_every_xor_mode() {
        let modes = [
            (Swizzle::SW_4KB_S_X, Dimension::Tex2d),
            (Swizzle::SW_4KB_D_X, Dimension::Tex2d),
            (Swizzle::SW_64KB_S_X, Dimension::Tex2d),
            (Swizzle::SW_64KB_D_X, Dimension::Tex2d),
            (Swizzle::SW_64KB_R_X, Dimension::Tex2d),
            (Swizzle::SW_64KB_Z_X, Dimension::Tex2d),
            (Swizzle::SW_64KB_S_T, Dimension::Tex2d),
            (Swizzle::SW_64KB_S_X, Dimension::Tex3d),
            (Swizzle::SW_64KB_D_X, Dimension::Tex3d),
            (Swizzle::SW_4KB_S_X, Dimension::Tex3d),
        ];
        let mut checked = 0usize;
        for config in [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8] {
            for (swizzle, dimension) in modes {
                for bytes in [1u32, 2, 4, 8, 16] {
                    let (w, h, d) = if dimension == Dimension::Tex3d { (37u32, 21u32, 9u32) } else { (300, 77, 3) };
                    let mips = 32 - w.max(h).max(if dimension == Dimension::Tex3d { d } else { 1 }).leading_zeros();
                    let desc = Desc { dimension, width: w, height: h, depth: d, mips, element_bytes: bytes, block: 1, samples: 1, swizzle };
                    let Ok(mut layout) = Layout::new(&desc) else { continue };
                    layout.configure_xor(config);
                    if !layout.addressable() {
                        continue;
                    }
                    let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
                    let n = bytes as usize;
                    let slices = if dimension == Dimension::Tex3d { 1 } else { d };
                    for mip in 0..layout.mips.len() as u32 {
                        let m = layout.mips[mip as usize];
                        let row = m.width as usize * n + 3;
                        let depth_pitch = row * m.height as usize + 5;
                        for slice in 0..slices {
                            let mut got = vec![0xa5u8; depth_pitch * m.depth as usize];
                            layout.detile(&tiled, mip, slice, &mut got, row, depth_pitch).expect("detile");
                            for z in 0..m.depth {
                                let zz = if dimension == Dimension::Tex3d { z } else { slice };
                                for y in 0..m.height {
                                    for x in 0..m.width {
                                        let off = layout.offset(mip, x, y, zz).expect("offset") as usize;
                                        let at = z as usize * depth_pitch + y as usize * row + x as usize * n;
                                        assert_eq!(&got[at..at + n], &tiled[off..off + n], "{swizzle:?} {dimension:?} {config:?} bpe {bytes} mip {mip} ({x},{y},{zz})");
                                    }
                                    // Row padding untouched.
                                    let pad = z as usize * depth_pitch + y as usize * row + m.width as usize * n;
                                    assert!(got[pad..pad + 3].iter().all(|&b| b == 0xa5));
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 500, "only {checked} subresources checked");
    }

    /// Big enough to split into bands (rows and depth slices): the same bytes
    /// as an element-by-element read through `offset`.
    #[test]
    fn split_table_walk_matches_offset() {
        for (dimension, w, h, d) in [(Dimension::Tex2d, 512, 512, 1), (Dimension::Tex3d, 64, 64, 32)] {
            let desc = Desc { dimension, width: w, height: h, depth: d, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_R_X };
            let desc = if dimension == Dimension::Tex3d { Desc { swizzle: Swizzle::SW_64KB_S_X, ..desc } } else { desc };
            let mut layout = Layout::new(&desc).expect("layout");
            layout.configure_xor(PipeConfig::Pipes32Packers8);
            let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i ^ (i >> 9)) as u8).collect();
            let row = w as usize * 4;
            let mut got = vec![0u8; row * h as usize * d as usize];
            layout.detile(&tiled, 0, 0, &mut got, row, row * h as usize).expect("detile");
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        let off = layout.offset(0, x, y, z).unwrap() as usize;
                        let at = (z as usize * h as usize + y as usize) * row + x as usize * 4;
                        assert_eq!(&got[at..at + 4], &tiled[off..off + 4]);
                    }
                }
            }
        }
    }
}
