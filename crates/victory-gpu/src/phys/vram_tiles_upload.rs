//! The upload half of a tile batch: backing pages mapped, copied to staging and submitted (`phase.upload_*`).
//! Its steps are timed apart (`phase.upload_seek_us` hole probe, `upload_map_us` mmap, `upload_submit_us`
//! copy to staging + submit; wall, microseconds) so a slow batch names its step.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;


use super::phase::{UPLOAD_MAP_US, UPLOAD_SEEK_US, UPLOAD_SUBMIT_US};

pub(super) fn upload_and_init_batch(
    device: &victory_vulkan::device::Device,
    pool: &victory_vulkan::sparse_window::slabs::TileSlabPool,
    fd_raw: i32,
    items: &[(u64, victory_vulkan::sparse_window::slabs::TileSlot)],
) -> Option<u64> {
    upload_and_init_batch_with(device, pool, fd_raw, items, |dev, uploads| pool.init_tiles_batch(dev, uploads))
        .map(|((), copied)| copied)
}

/// Maps the backing's data for `items` (`(page start, slot)`, ascending) and hands the uploads to `submit`
/// (blocking `init_tiles_batch`, or the pipelined `submit_tiles_async`, which copies the bytes to staging
/// before it returns); the views are unmapped after it. `None`: a mapping or `submit` failed.
pub(super) fn upload_and_init_batch_with<R>(
    device: &victory_vulkan::device::Device,
    _pool: &victory_vulkan::sparse_window::slabs::TileSlabPool,
    fd_raw: i32,
    items: &[(u64, victory_vulkan::sparse_window::slabs::TileSlot)],
    submit: impl FnOnce(
        &victory_vulkan::device::Device,
        &[victory_vulkan::sparse_window::slabs::BatchTileUpload<'_>],
    ) -> Result<R, String>,
) -> Option<(R, u64)> {
    use victory_devmem::vram::upload_segments;
    use victory_vulkan::sparse_window::slabs::{BatchTileUpload, TILE_SIZE};

    let mut views_keep = Vec::new();
    let mut uploads: Vec<BatchTileUpload<'_>> = Vec::with_capacity(items.len());
    let mut copied_bytes = 0u64;
    let runs = super::fast::coalesce_contiguous_runs(items, TILE_SIZE, |&(ps, _)| ps);
    for (r_lo, r_hi) in runs {
        let run_start = items[r_lo].0;
        let run_len = (r_hi - r_lo) as u64 * TILE_SIZE;
        let t = Instant::now();
        let run_data = super::super::vram_host::data_ranges_tile_upload(fd_raw, run_start, run_len);
        let us = t.elapsed().as_micros() as u64;
        UPLOAD_SEEK_US.fetch_add(us, Relaxed);
        if super::kw::job() {
            super::kw::SEEK_US.fetch_add(us, Relaxed);
        }
        let mut has_data = Vec::with_capacity(r_hi - r_lo);
        for &(page_start, _) in &items[r_lo..r_hi] {
            let segs = upload_segments(&run_data, page_start, TILE_SIZE);
            if segs.is_empty() {
                has_data.push(false);
            } else {
                copied_bytes += segs.iter().map(|&(_, n)| n).sum::<u64>();
                has_data.push(true);
            }
        }
        let mut idx = 0;
        while idx < has_data.len() {
            if !has_data[idx] {
                uploads.push(BatchTileUpload { slot: items[r_lo + idx].1, data: None });
                idx += 1;
                continue;
            }
            let mut end_idx = idx + 1;
            while end_idx < has_data.len() && has_data[end_idx] {
                end_idx += 1;
            }
            let map_start = items[r_lo + idx].0;
            let map_len = (end_idx - idx) as u64 * TILE_SIZE;
            let page = map_start & !4095;
            let t = Instant::now();
            let view = crate::phys::map_view(fd_raw, page, (map_start - page) + map_len, 4096);
            UPLOAD_MAP_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            let view = view?;
            let base_ptr = unsafe { view.ptr.add((map_start - page) as usize) };
            views_keep.push(view);
            for k in idx..end_idx {
                let ptr = unsafe { base_ptr.add((k - idx) * TILE_SIZE as usize) };
                // SAFETY: `views_keep` stays alive until after `init_tiles_batch` waits on its fence.
                let slice = unsafe { std::slice::from_raw_parts(ptr, TILE_SIZE as usize) };
                uploads.push(BatchTileUpload { slot: items[r_lo + k].1, data: Some(slice) });
            }
            idx = end_idx;
        }
    }
    let t = Instant::now();
    let res = submit(device, &uploads);
    UPLOAD_SUBMIT_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    drop(uploads);
    drop(views_keep);
    res.ok().map(|r| (r, copied_bytes))
}
