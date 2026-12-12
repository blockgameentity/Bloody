//! Parallel row/slice band splitting for large CPU texture detiles.
//!
//! Each row/slice in a detiled linear output buffer is strictly disjoint
//! (`row_pitch >= width_bytes` and `depth_pitch >= slice_bytes`), so splitting
//! `dst` via `split_at_mut` lets rayon workers copy independent bands in
//! parallel with zero `unsafe`.

use rayon::prelude::*;

/// Minimum linear output size (256 KiB) to engage multi-threaded detiling.
pub(crate) const PARALLEL_MIN_BYTES: usize = 256 * 1024;

/// Whether a detile of `work_bytes` is split into bands: big enough, and the
/// caller is not itself a rayon worker.
///
/// A worker of a busy pool (`victory-gpu`'s `heap-scan-N`, stamping hundreds
/// of descriptors as one `par_iter`) that splits its detile cannot hand the
/// bands to anyone (every worker is busy) and, while it waits for a stolen
/// one, runs other jobs of its pool, so its detile returns after them and the
/// stamp timers count each other. Measured (`nested::split_inside_a_busy_pool`,
/// 64 jobs of a 4 MiB copy + 3 ms wait on 8 threads): copy time sum 43 ms vs
/// 27 ms unsplit, worst copy 1.85 vs 0.77 ms. Outside a pool (`tex-make-N`,
/// the prep workers, tools) the bands still go to the global pool.
pub(crate) fn worth_splitting(work_bytes: usize) -> bool {
    work_bytes >= PARALLEL_MIN_BYTES && rayon::current_thread_index().is_none()
}

/// Splits `0..height` into disjoint mutable row bands of `dst` and executes
/// `f(y_start, y_end, band_dst)` across rayon workers.
pub(crate) fn split_rows<F>(height: u32, row_pitch: usize, dst: &mut [u8], f: F)
where
    F: Fn(u32, u32, &mut [u8]) + Sync,
{
    let workers = rayon::current_num_threads().clamp(2, 8);
    let rows_per_band = (height as usize).div_ceil(workers).max(16);
    let mut bands = Vec::with_capacity(workers);
    let mut rem = dst;
    let mut y = 0u32;
    while y < height {
        let next_y = (y as usize + rows_per_band).min(height as usize) as u32;
        let band_rows = (next_y - y) as usize;
        let take = band_rows.saturating_mul(row_pitch).min(rem.len());
        let (head, tail) = rem.split_at_mut(take);
        bands.push((y, next_y, head));
        rem = tail;
        y = next_y;
    }
    bands
        .into_par_iter()
        .for_each(|(y0, y1, band_dst)| f(y0, y1, band_dst));
}

/// Splits `0..depth` into disjoint mutable depth-slice bands of `dst` and
/// executes `f(z_start, z_end, band_dst)` across rayon workers.
pub(crate) fn split_depth<F>(depth: u32, depth_pitch: usize, dst: &mut [u8], f: F)
where
    F: Fn(u32, u32, &mut [u8]) + Sync,
{
    let workers = (depth as usize).min(rayon::current_num_threads().clamp(2, 8));
    let slices_per_band = (depth as usize).div_ceil(workers.max(1)).max(1);
    let mut bands = Vec::with_capacity(workers);
    let mut rem = dst;
    let mut z = 0u32;
    while z < depth {
        let next_z = (z as usize + slices_per_band).min(depth as usize) as u32;
        let band_slices = (next_z - z) as usize;
        let take = band_slices.saturating_mul(depth_pitch).min(rem.len());
        let (head, tail) = rem.split_at_mut(take);
        bands.push((z, next_z, head));
        rem = tail;
        z = next_z;
    }
    bands
        .into_par_iter()
        .for_each(|(z0, z1, band_dst)| f(z0, z1, band_dst));
}

#[cfg(test)]
mod tests {
    use crate::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

    #[test]
    fn parallel_detile_matches_element_address_2d_and_3d() {
        // 512x512 RGBA8 = 1 MiB (> 256 KiB threshold) with 4KB_S swizzle.
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle(5), // 4KB_S
        };
        let layout = Layout::new(&desc).expect("layout");
        let mut linear_in = vec![0u8; 512 * 512 * 4];
        for (i, b) in linear_in.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 7)) as u8;
        }
        let mut tiled = vec![0u8; layout.size as usize];
        layout
            .tile(&mut tiled, 0, 0, &linear_in, 512 * 4, 512 * 512 * 4)
            .expect("tile");
        let mut detiled = vec![0u8; linear_in.len()];
        layout
            .detile(&tiled, 0, 0, &mut detiled, 512 * 4, 512 * 512 * 4)
            .expect("detile");
        assert_eq!(detiled, linear_in);

        // 3D texture: 64x64x32 RGBA8 = 512 KiB (> 256 KiB threshold, depth > 1) with XOR swizzle.
        let desc3 = Desc {
            dimension: Dimension::Tex3d,
            width: 64,
            height: 64,
            depth: 32,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle(25), // 64KB_S_X
        };
        let mut layout3 = Layout::new(&desc3).expect("layout3");
        layout3.configure_xor(PipeConfig::Pipes32Packers8);
        let slice_bytes = 64 * 64 * 4;
        let linear3_in: Vec<u8> = (0usize..(slice_bytes * 32))
            .map(|i| (i.wrapping_mul(17) ^ (i >> 5)) as u8)
            .collect();
        let mut tiled3 = vec![0u8; layout3.size as usize];
        layout3
            .tile(&mut tiled3, 0, 0, &linear3_in, 64 * 4, slice_bytes)
            .expect("tile3");
        let mut detiled3 = vec![0u8; linear3_in.len()];
        layout3
            .detile(&tiled3, 0, 0, &mut detiled3, 64 * 4, slice_bytes)
            .expect("detile3");
        assert_eq!(detiled3, linear3_in);

        // 2D XOR swizzle: 512x512 RGBA8 = 1 MiB (> 256 KiB threshold, walk_xor split_rows).
        let desc2_xor = Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle(25), // 64KB_S_X
        };
        let mut layout2_xor = Layout::new(&desc2_xor).expect("layout2_xor");
        layout2_xor.configure_xor(PipeConfig::Pipes32Packers8);
        let mut tiled2_xor = vec![0u8; layout2_xor.size as usize];
        layout2_xor
            .tile(&mut tiled2_xor, 0, 0, &linear_in, 512 * 4, 512 * 512 * 4)
            .expect("tile2_xor");
        let mut detiled2_xor = vec![0u8; linear_in.len()];
        layout2_xor
            .detile(&tiled2_xor, 0, 0, &mut detiled2_xor, 512 * 4, 512 * 512 * 4)
            .expect("detile2_xor");
        assert_eq!(detiled2_xor, linear_in);
    }

    #[test]
    fn parallel_row_band_split_matches_non_multiple_pitch_bounds() {
        // Exact tight `dst` length where last row ends at `bytes` < `row_pitch`
        let height = 257u32;
        let row_pitch = 2048usize;
        let row_bytes = 1024usize;
        let len = (height as usize - 1) * row_pitch + row_bytes;
        let mut dst = vec![0u8; len];
        super::split_rows(height, row_pitch, &mut dst, |y0, y1, band| {
            for y in y0..y1 {
                let off = (y - y0) as usize * row_pitch;
                band[off..off + row_bytes].fill((y & 0xff) as u8);
            }
        });
        for y in 0..height {
            let off = y as usize * row_pitch;
            assert!(dst[off..off + row_bytes].iter().all(|&b| b == (y & 0xff) as u8));
        }
    }
}

#[cfg(test)]
mod nested {
    use rayon::prelude::*;
    use std::time::{Duration, Instant};

    /// Why a pool worker does not split (`worth_splitting`): 64 "stamp" jobs on
    /// an 8-thread pool, each a 4 MiB band copy and a 3 ms wait (an upload).
    /// Splitting inside the pool makes a job's copy return only after other
    /// jobs it ran while waiting for its bands. Prints both sums; `--ignored`.
    #[test]
    #[ignore = "a measurement, prints timings"]
    fn split_inside_a_busy_pool_holds_other_jobs() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        let src = vec![7u8; 4 << 20];
        for split in [true, false] {
            let start = Instant::now();
            let copies: Vec<Duration> = pool.install(|| {
                (0..64)
                    .into_par_iter()
                    .map(|_| {
                        let mut dst = vec![0u8; src.len()];
                        let t = Instant::now();
                        if split {
                            super::split_rows(1024, 4096, &mut dst, |y0, y1, band| {
                                band.copy_from_slice(&src[y0 as usize * 4096..y1 as usize * 4096]);
                            });
                        } else {
                            dst.copy_from_slice(&src);
                        }
                        let took = t.elapsed();
                        std::thread::sleep(Duration::from_millis(3));
                        took
                    })
                    .collect()
            });
            let sum: Duration = copies.iter().sum();
            let max = copies.iter().max().unwrap();
            eprintln!("split={split}: copy sum {sum:?} max {max:?} wall {:?}", start.elapsed());
        }
    }
}
